"""Kol Studio server: Hebrew nikud -> speech (BlueV3), voice characters, stories, documents, reader, transcription.

Started by kol_studio.desktop (the app) or `python -m kol_studio.server` (development).
Everything stays on this computer (binds to 127.0.0.1 only).
"""
import contextlib
import difflib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import types
import uuid
from pathlib import Path

import av
import numpy as np
import soundfile as sf
import uvicorn
from blue_onnx import BlueTTS, load_voice_style
from blue_onnx.style import export_voice_style, style_from_payload
from blue_onnx.text_norm import prepare_text_for_synthesis
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from phonikud_onnx import Phonikud
from renikud_onnx import G2P
from scipy.signal import resample_poly

from . import api_providers as apis
from . import dicta, dub, dub_engine, online_subs
from . import subtitles as subs
from . import docs, fish_engine, latin, models_setup, paths, qwen_engine, sfx_engine, sfx_library, story
from . import settings as cfg

BUNDLE = paths.MODELS / "bluev3"
CHARS = paths.CHARS

PRESETS = {  # BlueV3 built-in voices (CC BY 4.0, LibriTTS-R speakers)
    "maya": "מאיה", "noa": "נועה", "lily": "לילי", "tamar": "תמר", "shira": "שירה",
    "yael": "יעל", "emma": "אמה", "sara": "שרה", "adam": "אדם", "daniel": "דניאל",
    "david": "דוד", "jonathan": "יונתן", "ethan": "איתן", "michael": "מיכאל", "ariel": "אריאל",
}
DEFAULT_CAST = ["noa", "adam", "maya", "daniel", "tamar", "david", "shira", "jonathan"]
CHAR_ID = re.compile(r"[0-9a-f]{10}")
REF_SECONDS = 9.0  # BlueV3 reads only the first ~9 s of a reference clip
PHONETIC_MARKS = re.compile("[ֽ֫֯|]")  # phonikud's stress / vocal-shva marks
NIKUD = re.compile(r"[֑-ׇ]")
UNSAFE_NAME = re.compile(r"[^\w֐-׿\- ]")
BAD_MEDIA = "לא הצלחתי לקרוא את הקובץ — ייתכן שהוא פגום או בפורמט שלא נתמך"

SETTINGS = cfg.load()


# ---------- folders ----------

def out_dir() -> Path:
    custom = SETTINGS["app"].get("output_dir", "").strip()
    d = Path(custom).expanduser() if custom else paths.OUTPUT_DEFAULT
    d.mkdir(parents=True, exist_ok=True)
    return d


EXPORT_DIRS: set[Path] = set()  # folders the user picked for exporting sound effects (may be opened)


def allowed_path(p: Path) -> bool:
    roots = {paths.OUTPUT_DEFAULT.resolve(), out_dir().resolve(), *EXPORT_DIRS}
    return any(p == r or r in p.parents for r in roots)


def safe_name(text: str, fallback: str, limit: int = 60) -> str:
    return UNSAFE_NAME.sub("", text).strip()[:limit] or fallback


def new_folder(title: str, fallback: str) -> Path:
    """A fresh output folder; never reuses one (two exports in the same minute get different names)."""
    base = out_dir() / f"{safe_name(title, fallback)} {time.strftime('%Y-%m-%d %H-%M')}"
    folder, n = base, 2
    while folder.exists():
        folder, n = base.with_name(f"{base.name} ({n})"), n + 1
    return folder


def clean_tmp(max_age_h: float = 24):
    for f in paths.TMP.glob("*"):
        with contextlib.suppress(OSError):
            if time.time() - f.stat().st_mtime > max_age_h * 3600:
                f.unlink()


# ---------- engines (load on first use, so the app can open and download models before they exist) ----------

def apply_threads():
    n = int(SETTINGS["app"].get("threads") or 0)
    if n > 0:
        os.environ["ORT_NUM_THREADS"] = str(n)
    else:
        os.environ.pop("ORT_NUM_THREADS", None)  # BlueTTS default: min(8, cores)


def load_tts(precision: str) -> BlueTTS:
    t = BlueTTS(onnx_dir=str(BUNDLE / "onnx"), style_json=str(BUNDLE / "voices/noa.json"), precision=precision)
    # Read the user's nikud as hard constraints instead of stripping it.
    t.tts.g2p.renikud = G2P(str(BUNDLE / "frontend/renikud/model.onnx"), niqqud="use")
    return t


tts = None
nakdan = None
_asr = None
_load_lock = threading.Lock()
_tts_lock = threading.Lock()
_asr_lock = threading.Lock()


def engines():
    global tts, nakdan
    if tts is None or nakdan is None:
        if not models_setup.ready():
            raise HTTPException(409, "המודלים עוד לא הורדו — פתח את מסך ההתקנה")
        with _load_lock:
            if tts is None:
                tts = load_tts(SETTINGS["models"]["tts_precision"])
            if nakdan is None:
                nakdan = Phonikud(str(paths.MODELS / models_setup.PACKS["nikud"].check))
    return tts, nakdan


def asr(force_cpu: bool = False) -> WhisperModel:
    global _asr
    with _asr_lock:
        if _asr is None or force_cpu:
            m = SETTINGS["models"]
            path = str(models_setup.asr_dir(m["asr"]))
            if not force_cpu and m["asr_device"] in ("auto", "gpu"):
                gpu = "mps" if sys.platform == "darwin" else "cuda"  # Apple GPU, or an NVIDIA card elsewhere
                with contextlib.suppress(Exception):
                    _asr = WhisperModel(path, device=gpu, compute_type="float16")
                    return _asr
            _asr = WhisperModel(path, device="cpu", compute_type="int8")
    return _asr


def transcribe_any(audio, **kw):
    """Transcribe on the GPU when possible. CTranslate2's MPS backend is experimental: on an error there,
    switch to the CPU for good and retry once. A bad file still fails, as a clear message.
    With a transcription API chosen in Settings, the file goes to that service instead."""
    conn = api_conn(SETTINGS["models"].get("asr_api", ""), "asr")
    if conn:
        path, tmp = audio, None
        if not isinstance(audio, str | Path):  # samples (e.g. a recording being cloned): send them as WAV
            tmp = paths.TMP / f"asr_{uuid.uuid4().hex}.wav"
            sf.write(tmp, audio, 16000, subtype="PCM_16")
            path = tmp
        try:
            segs, dur = apis.transcribe(conn, path, kw.get("language") or "he")
        except apis.ApiError as ex:
            raise HTTPException(502, str(ex)) from None
        finally:
            if tmp:
                tmp.unlink(missing_ok=True)
        return segs, types.SimpleNamespace(duration=dur or (segs[-1].end if segs else 0.0))
    if not models_setup.installed(models_setup.ASR_PACK.get(SETTINGS["models"]["asr"], "asr")) \
            and not models_setup.installed("asr"):
        raise HTTPException(409, "מודל התמלול לא מותקן — אפשר להוריד אותו בהגדרות")
    model = asr()
    try:
        segs, info = model.transcribe(audio, **kw)
        return list(segs), info
    except Exception as first:
        if getattr(model.model, "device", "cpu") == "cpu":
            raise HTTPException(400, BAD_MEDIA) from None
        print(f"[asr] GPU failed ({first!r}); using CPU")
        try:
            segs, info = asr(force_cpu=True).transcribe(audio, **kw)
            return list(segs), info
        except Exception:
            raise HTTPException(400, BAD_MEDIA) from None


# ---------- speech ----------

def add_nikud(text: str) -> str:
    """Numbers/dates -> words, then nikud. Lines that are already pointed are kept as they are."""
    out = []
    for line in text.split("\n"):
        head, body = ("# ", line.lstrip()[2:]) if line.lstrip().startswith("# ") else ("", line)  # keep part titles
        if not body.strip() or docs.is_pointed(body):
            out.append(head + body)
        else:
            norm = prepare_text_for_synthesis(body, lang="he", mark_slow=False)
            out.append(head + PHONETIC_MARKS.sub("", engines()[1].add_diacritics(norm)))
    return "\n".join(out)


HEB_MARKS = re.compile(r"[\u0591-\u05C7]")
DAGESH, SHVA, HOLAM, SHURUK_DOT = "\u05bc", "\u05b0", "\u05b9", "\u05bc"
HATAF = set("\u05b1\u05b2\u05b3")
FRONT_VOWELS = set("\u05b4\u05b5\u05b6")  # hirik, tsere, segol: may be followed by a silent yod


def _letters(form: str) -> list[tuple[str, str]]:
    """A pointed word as (letter, its marks) pairs; shin/sin dots are left out of the marks."""
    out = []
    for ch in form:
        if "א" <= ch <= "ת":
            out.append([ch, ""])
        elif out and ch not in "\u05c1\u05c2":
            out[-1][1] += ch
    return [(a, b) for a, b in out]


def plausible(form: str, best: str) -> bool:
    """Hebrew spelling rules that the letter-by-letter model can break when its second choices are mixed."""
    L, B = _letters(form), _letters(best)
    if len(L) != len(B):
        return False
    last = len(L) - 1
    for i, ((ch, mk), (_, bmk)) in enumerate(zip(L, B)):
        vowels = mk.replace(DAGESH, "")
        prev = L[i - 1][1].replace(DAGESH, "") if i else ""
        if not mk and bmk and ch not in "אויה" and i != last:
            return False                                    # a letter left bare where one is needed
        if i == last and mk != bmk:
            ok = (ch in "חעה" and mk == "\u05b7") or (ch == "ה" and mk == DAGESH) or \
                 (ch in "ךת" and mk in (SHVA, DAGESH + SHVA, "\u05b8")) or not mk
            if not ok:
                return False                                # nothing new under a final letter but the usual few
        if DAGESH in mk and ch in "אחער" or (DAGESH in mk and ch == "ה" and i != last):
            return False                                    # gutturals and resh take no dagesh
        if HATAF & set(mk) and ch not in "אהחע":
            return False
        if ch == "ו" and DAGESH in mk and vowels:
            return False                                    # וֹּ and the like
        if ch == "ו" and mk in (HOLAM, SHURUK_DOT) and prev:
            return False                                    # a vowel letter after a vowel
        if ch == "ו" and not mk and i and HOLAM not in L[i - 1][1]:
            if not (i == last and i >= 2 and L[i - 1][0] == "י" and "\u05b8" in L[i - 2][1]):
                return False                                # a silent vav needs holam before it (or ָיו)
        if ch == "י" and not mk and i and i != last and not (FRONT_VOWELS & set(prev)):
            return False                                    # a silent yod needs hirik, tsere or segol before it
        if i == 1 and vowels == SHVA and L[0][1].replace(DAGESH, "") == SHVA:
            return False                                    # two shvas to open a word
    return True


def plain_map(text: str) -> tuple[str, list[int]]:
    """The text without nikud, and where each of its characters sits in the pointed text."""
    pos = [i for i, ch in enumerate(text) if not HEB_MARKS.fullmatch(ch)]
    return "".join(text[i] for i in pos), pos


def dicta_alternatives(text: str, start: int, end: int) -> dict:
    """Dicta's dictionary options for the word at [start, end) of a pointed line."""
    plain, pos = plain_map(text)
    ps = sum(1 for i in pos if i < start)
    at = 0
    for t in dicta.tokens(plain):
        a, b = at, at + len(t["str"])
        at = b
        if t["sep"] or not (a <= ps < b or (ps == b and b > a)):
            continue
        sa, sb = pos[a] if a < len(pos) else len(text), pos[b] if b < len(pos) else len(text)
        lexes = {o["lex"] for o in t["options"]}
        return {"start": sa, "end": sb, "current": text[sa:sb], "source": "dicta",
                "options": [{"text": o["text"], "lex": o["lex"] if len(lexes) > 1 else ""} for o in t["options"][:14]]}
    raise HTTPException(400, "לא נמצאה מילה בעברית")


def nikud_alternatives(text: str, start: int, end: int, n: int = 6) -> dict:
    """Other ways to point one word, read in the context of its line: the model's next-best vowels per letter,
    combined by a small beam search. Gives homographs too (סֵפֶר / סַפָּר / סָפַר)."""
    import numpy as np
    from phonikud_onnx.model import MAT_LECT_TOKEN, NIKUD_CLASSES, SHIN_CLASSES, is_matres_letter
    plain, pos = plain_map(text)
    ps = sum(1 for i in pos if i < start)
    pe = sum(1 for i in pos if i < end)
    while ps < pe and not ("א" <= plain[ps] <= "ת"):
        ps += 1
    while pe > ps and not ("א" <= plain[pe - 1] <= "ת"):
        pe -= 1
    if ps >= pe:
        raise HTTPException(400, "לא נמצאה מילה בעברית")
    m = engines()[1].model
    inputs, offsets = m._create_inputs([plain], "longest")
    outs = dict(zip(m.output_names, m.session.run(m.output_names, inputs)))

    def logsoft(v):
        v = v - v.max()
        return v - np.log(np.exp(v).sum())
    tok = {o[0]: k for k, o in enumerate(offsets[0]) if o[1] - o[0] == 1}
    beams = [("", 0.0)]
    for c in range(ps, pe):
        ch, k = plain[c], tok.get(c)
        if k is None or not ("א" <= ch <= "ת"):
            beams = [(b + ch, sc) for b, sc in beams]
            continue
        nl = logsoft(outs["nikud_logits"][0][k])
        choices = []
        for cls in np.argsort(-nl)[:4]:
            mark = NIKUD_CLASSES[cls]
            if mark == MAT_LECT_TOKEN:
                if not is_matres_letter(ch):
                    continue
                mark = ""
            choices.append((mark, float(nl[cls])))
        shins = [("", 0.0)]
        if ch == "ש":
            sl = logsoft(outs["shin_logits"][0][k])
            shins = [(SHIN_CLASSES[j], float(sl[j])) for j in range(2)]
        nxt = [(b + ch + sh + mk, sc + s1 + s2) for b, sc in beams for sh, s1 in shins for mk, s2 in choices]
        beams = sorted(nxt, key=lambda x: -x[1])[:60]
    best = beams[0][0]
    seen, opts = set(), []
    for form, sc in beams:
        p = float(np.exp(sc))
        if form in seen or len(opts) >= n or (opts and (p < 0.002 or not plausible(form, best))):
            continue
        seen.add(form); opts.append({"text": form, "p": round(p, 3)})
    a, b = pos[ps], (pos[pe] if pe < len(pos) else len(text))  # the word's span in the pointed text, marks included
    return {"start": a, "end": b, "current": text[a:b], "options": opts, "source": "local"}


def voice_payload(char_id: str) -> dict:
    if char_id in PRESETS:
        p = BUNDLE / "voices" / f"{char_id}.json"
    elif CHAR_ID.fullmatch(char_id):
        p = CHARS / char_id / "voice.json"
    else:
        raise HTTPException(400, "מזהה דמות לא תקין")
    if not p.exists():
        raise HTTPException(404, "דמות לא נמצאה")
    return json.loads(p.read_text())


def style_of(char_id: str):
    if char_id in PRESETS:
        return load_voice_style([str(BUNDLE / "voices" / f"{char_id}.json")])
    return style_from_payload(voice_payload(char_id))


def track_rate(text: str, seconds: float, speed: float):
    """Learn this computer's real speaking rate, so Settings can show honest estimates."""
    letters = len(NIKUD.sub("", re.sub(r"\s+", "", text)))
    if letters < 15 or seconds <= 0:
        return
    st = SETTINGS["stats"]
    st["chars_per_sec"] = round(0.9 * st["chars_per_sec"] + 0.1 * letters / seconds * speed, 2)
    n_sent = max(1, len(re.findall(r"[.!?…]", text)))
    st["sentence_sec"] = round(0.9 * st["sentence_sec"] + 0.1 * seconds / n_sent, 2)
    st["samples"] = st.get("samples", 0) + 1
    if st["samples"] % 25 == 0:  # the window may be closed without a clean shutdown
        with contextlib.suppress(OSError):
            cfg.save(SETTINGS)


def synth(pointed_text: str, character: str, speed: float) -> tuple[np.ndarray, int]:
    engine = engines()[0]  # first: a clear message when the models are not installed yet
    style = style_of(character)
    with _tts_lock:
        try:
            samples, sr = engine.synthesize(pointed_text, lang="he", speed=speed, style=style, normalize_text=False)
        except RuntimeError as e:  # English words without the English G2P (no polyg2p build for this system)
            if "polyg2p" not in str(e) or not latin.has_latin(pointed_text):
                raise
            samples, sr = engine.synthesize(latin.to_hebrew(pointed_text), lang="he", speed=speed, style=style,
                                            normalize_text=False)
    track_rate(pointed_text, len(samples) / sr, speed)
    return samples, sr


def wav_bytes(samples: np.ndarray, sr: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def write_mp3(path: Path, samples: np.ndarray, sr: int, title: str = "", artist: str = ""):
    with av.open(str(path), "w", format="mp3") as out:
        if title:
            out.metadata["title"] = title
        if artist:
            out.metadata["artist"] = artist
        layout = "stereo" if samples.ndim == 2 else "mono"
        st = out.add_stream("libmp3lame", rate=sr, layout=layout)
        st.bit_rate = 192_000 if layout == "stereo" else 96_000
        pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(pcm, format="s16", layout=layout)
        frame.sample_rate = sr
        for pkt in [*st.encode(frame), *st.encode(None)]:
            out.mux(pkt)


def srt_time(x: float) -> str:
    h, m, s = int(x // 3600), int(x % 3600 // 60), x % 60
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".", ",")


def norm_words(t: str) -> list[str]:
    return re.sub(r"[^\w\s]", " ", NIKUD.sub("", t)).split()


def transcript_match(transcript: str, heard: str) -> float:
    """Share of the user's transcript words that are heard in the recording, in order.
    A transcript of only part of the recording still scores high."""
    want, got = norm_words(transcript), norm_words(heard)
    if not want:
        return 0.0
    matched = sum(b.size for b in difflib.SequenceMatcher(None, want, got, autojunk=False).get_matching_blocks())
    return matched / len(want)


def save_upload(upload: UploadFile) -> Path:
    p = paths.TMP / f"up_{uuid.uuid4().hex}{Path(upload.filename or '').suffix.lower()}"
    with p.open("wb") as out:  # streamed: a feature film can be several GB
        shutil.copyfileobj(upload.file, out, 4 * 1024 * 1024)
    return p


def parts_json(text: str, max_chars: int = 1200) -> list[dict]:
    return [{"title": p["title"], "sentences": docs.split_sentences(p["text"])}
            for p in docs.split_parts(text, max_chars=max_chars)]


# ---------- background jobs ----------

JOBS: dict[str, dict] = {}


def run_job(fields: dict, fn) -> str:
    """Run fn(job) in a thread; the UI polls /api/jobs/<id>. Keeps the 50 newest jobs."""
    for old in list(JOBS)[:-50]:
        if JOBS[old]["state"] != "running":
            del JOBS[old]
    job_id = uuid.uuid4().hex[:8]
    JOBS[job_id] = {"state": "running", "done": 0, "total": 1, "current": "", "folder": "", **fields}

    def wrap():
        try:
            fn(JOBS[job_id])
            JOBS[job_id]["state"] = "done"
        except HTTPException as e:
            JOBS[job_id].update(state="error", error=e.detail)
        except Exception as e:  # report to the UI instead of dying silently
            JOBS[job_id].update(state="error", error=str(e))

    threading.Thread(target=wrap, daemon=True).start()
    return job_id


# ---------- API ----------

@contextlib.asynccontextmanager
async def lifespan(_app):
    yield
    with contextlib.suppress(OSError):
        cfg.save(SETTINGS)  # keep the learned speaking rate


app = FastAPI(lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=paths.RESOURCES / "assets"), name="assets")  # fonts and the logo


@app.get("/")
def index():
    return FileResponse(paths.RESOURCES / "index.html", headers={"Cache-Control": "no-store"})  # never an old page after an update


@app.get("/api/jobs/{job_id}")
def job(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(404, "לא נמצא")
    return JOBS[job_id]


# --- first run ---

@app.get("/api/setup/status")
def setup_status():
    return {"ready": models_setup.ready(), "packs": models_setup.status(), "models_dir": str(paths.MODELS)}


@app.post("/api/models/download")
def download_packs(packs: str = Form(...)):
    ids = [p for p in packs.split(",") if p in models_setup.PACKS and not models_setup.installed(p)]
    if not ids:
        raise HTTPException(400, "אין מה להוריד")
    return {"job": run_job({"current": "מתחבר…"}, lambda job: models_setup.download(ids, job))}


# --- speech ---

@app.post("/api/nikud")
def nikud(text: str = Form(...)):
    t0 = time.time()
    return {"text": add_nikud(text), "ms": int((time.time() - t0) * 1000)}


# --- Fish S2-Pro (optional engine) ---

TAG = re.compile(r"(\[[^\]]+\])")
RENIKUD = BUNDLE / "frontend" / "renikud" / "model.onnx"


def nikud_keep_tags(text: str) -> str:
    """Nikud for the Hebrew parts only; [tags] (Fish emotion tags) pass through untouched."""
    return "".join(part if TAG.fullmatch(part) else add_nikud(part) for part in TAG.split(text))


def fish_ref(char_id: str) -> tuple[Path, str]:
    """A reference recording + its text for a character, so Fish speaks in the same voice as BlueV3:
    the original recording for cloned voices, a BlueV3 sample of the voice otherwise (made once, cached)."""
    voice_payload(char_id)  # validates the id
    cdir = CHARS / char_id
    if (cdir / "reference.wav").exists() and (cdir / "reference_text.txt").exists():
        text = (cdir / "reference_text.txt").read_text(encoding="utf-8").strip()
        if text:
            return cdir / "reference.wav", text
    fish_engine.REFS.mkdir(parents=True, exist_ok=True)
    ref = fish_engine.REFS / f"{char_id}.wav"
    if not ref.exists():
        samples, sr = synth(fish_engine.REF_TEXT, char_id, 1.0)
        sf.write(ref, samples, sr, subtype="PCM_16")
    return ref, fish_engine.REF_TEXT


def fish_synth(text: str, character: str) -> tuple[np.ndarray, int]:
    engines()  # BlueV3 is needed for the voice references and the shared Hebrew G2P model
    ref, ref_text = fish_ref(character)
    out = paths.TMP / f"fish_{uuid.uuid4().hex}.wav"
    try:
        fish_engine.synth(text, out, RENIKUD, ref, ref_text)
        samples, sr = sf.read(out, dtype="float32")
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from None
    finally:
        out.unlink(missing_ok=True)
    return samples, sr


def qwen_synth(text: str, character: str) -> tuple[np.ndarray, int]:
    engines()  # BlueV3 makes the voice references and holds the shared Hebrew G2P model
    ref, _ = fish_ref(character)
    out = paths.TMP / f"qwen_{uuid.uuid4().hex}.wav"
    try:
        qwen_engine.synth(text, out, RENIKUD, ref)
        samples, sr = sf.read(out, dtype="float32")
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from None
    finally:
        out.unlink(missing_ok=True)
    return samples, sr


def api_conn(cid: str, kind: str) -> dict | None:
    """A saved API connection of this kind; accepts "api:<id>" or the bare id."""
    cid = cid.removeprefix("api:")
    return next((c for c in SETTINGS["apis"] if c["id"] == cid and c["kind"] == kind), None) if cid else None


def api_synth(text: str, character: str, engine: str) -> tuple[np.ndarray, int]:
    conn = api_conn(engine, "tts")
    if not conn:
        raise HTTPException(400, "חיבור ה־API הזה נמחק. אפשר לבחור מודל אחר לדמות")
    ref = None
    if conn["provider"] == "fish" and not conn.get("voice"):
        engines()  # BlueV3 makes the voice reference for built-in characters
        ref = fish_ref(character)
    try:
        return apis.speak(conn, text, ref)
    except apis.ApiError as ex:
        raise HTTPException(502, str(ex)) from None


def render_line(line, voice: str, speed: float, engine: str) -> tuple[np.ndarray, int]:
    chosen = engine_for(voice, engine)
    if chosen.startswith("api:"):
        conn = api_conn(chosen, "tts")
        if not apis.supports_tags(conn):
            return story.render_line(lambda text, _speed: api_synth(text, voice, chosen), line, speed, sfx=sfx_clip)
        parts, sr = [], 44100
        for kind, value in story.fish_segments(line):  # emotion tags go to the service as they are
            if kind == "pause":
                parts.append(story.silence(value, sr))
            elif kind == "sfx":
                parts.append(sfx_clip(value, sr))
            elif kind == "text":
                samples, sr = api_synth(value, voice, chosen)
                parts.append(samples)
        return (np.concatenate(parts) if parts else story.silence(0.1, sr)), sr
    if chosen == "qwen":  # no speed control in the model: the story's pitch and voice effects still apply
        return story.render_line(lambda text, _speed: qwen_synth(add_nikud(text), voice), line, speed, sfx=sfx_clip)
    if chosen != "fish":
        return story.render_line(line_synth(voice), line, speed, sfx=sfx_clip)
    parts, sr = [], 44100
    for kind, value in story.fish_segments(line):
        if kind == "pause":
            parts.append(story.silence(value, sr))
        elif kind == "sfx":
            parts.append(sfx_clip(value, sr))
        elif kind == "bg":
            continue
        else:
            samples, sr = fish_synth(nikud_keep_tags(value), voice)
            parts.append(samples)
    return (np.concatenate(parts) if parts else story.silence(0.1, sr)), sr


@app.post("/api/speak")
def speak(text: str = Form(...), character: str = Form("noa"), speed: float = Form(1.0),
          auto_nikud: bool = Form(False), engine: str = Form("auto")):
    if not text.strip():
        raise HTTPException(400, "אין טקסט")
    t0 = time.time()
    chosen = engine_for(character, engine)
    if chosen.startswith("api:"):  # cloud voices read plain Hebrew well; nikud is sent only if the user wrote it
        samples, sr = api_synth(text, character, chosen)
    elif chosen == "fish":
        samples, sr = fish_synth(nikud_keep_tags(text) if auto_nikud else text, character)
    elif chosen == "qwen":
        samples, sr = qwen_synth(add_nikud(text) if auto_nikud else text, character)
    else:
        samples, sr = synth(add_nikud(text) if auto_nikud else text, character, speed)
    return Response(wav_bytes(samples, sr), media_type="audio/wav",
                    headers={"X-Synth-Seconds": f"{time.time() - t0:.2f}", "X-Audio-Seconds": f"{len(samples) / sr:.2f}"})


@app.post("/api/extract")
def extract(file: UploadFile = File(...)):  # noqa: B008 (FastAPI idiom)
    p = save_upload(file)
    try:
        text = docs.extract(p)
    except Exception as e:
        raise HTTPException(400, f"לא הצלחתי לקרוא את הקובץ: {e}") from None
    finally:
        p.unlink(missing_ok=True)
    if not text.strip():
        raise HTTPException(400, "לא נמצא טקסט בקובץ (אולי זה PDF סרוק כתמונה?)")
    return {"title": Path(file.filename or "מסמך").stem, "text": text, "parts": parts_json(text)}


@app.post("/api/split")
def split(text: str = Form(...), max_chars: int = Form(1200)):
    return {"parts": parts_json(text, max_chars=max(200, min(max_chars, 20000)))}


@app.post("/api/export")
def export(text: str = Form(...), title: str = Form("הקראה"), character: str = Form("noa"), speed: float = Form(1.0)):
    parts = docs.split_parts(text, max_chars=int(SETTINGS["app"]["part_chars"]))
    if not parts:
        raise HTTPException(400, "אין טקסט")
    folder = new_folder(title, "הקראה")
    voice_name = next((c["name"] for c in characters() if c["id"] == character), character)

    def work(job):
        (folder / "טקסט").mkdir(parents=True)
        m3u, index = ["#EXTM3U", f"#PLAYLIST:{title}"], [f"{title}\nקול: {voice_name}\n"]
        for i, part in enumerate(parts, 1):
            job["current"] = part["title"]
            pointed = add_nikud(part["text"])
            samples, sr = synth(pointed, character, speed)
            secs = round(len(samples) / sr)
            fname = f"{i:03d} - {safe_name(part['title'], 'חלק', 50)}.mp3"
            write_mp3(folder / fname, samples, sr, title=part["title"], artist=voice_name)
            (folder / "טקסט" / fname.replace(".mp3", ".txt")).write_text(pointed, encoding="utf-8")
            m3u += [f"#EXTINF:{secs},{part['title']}", fname]
            index.append(f"{i:03d}  {part['title']}  ({secs} שניות)")
            job["done"] = i
        (folder / "playlist.m3u8").write_text("\n".join(m3u) + "\n", encoding="utf-8")
        (folder / "תוכן עניינים.txt").write_text("\n".join(index) + "\n", encoding="utf-8")

    return {"job": run_job({"total": len(parts), "folder": str(folder)}, work)}


@app.post("/api/reveal")
def reveal(path: str = Form(...)):
    p = Path(path).resolve()
    if not allowed_path(p):
        raise HTTPException(400, "נתיב לא מורשה")
    if sys.platform == "darwin":
        subprocess.run(["open", str(p)], check=False)
    elif sys.platform.startswith("win"):
        os.startfile(str(p))  # noqa: S606 - opens the folder in Explorer
    else:
        subprocess.run(["xdg-open", str(p)], check=False)
    return {"ok": True}


@app.get("/api/file")
def get_file(path: str):
    p = Path(path).resolve()
    if not allowed_path(p) or not p.is_file():
        raise HTTPException(400, "נתיב לא מורשה")
    return FileResponse(p)


# --- characters ---

VOICE_ENGINES = ("blue", "fish", "qwen")
ENGINE_NAMES = {"blue": "BlueV3", "fish": "Fish", "qwen": "QwenTTS-he"}
CHAR_ENGINES = paths.DATA / "character_engines.json"  # which voice model each character speaks with


def char_engines() -> dict:
    try:
        return json.loads(CHAR_ENGINES.read_text())
    except (OSError, ValueError):
        return {}


def engine_for(char_id: str, engine: str = "auto") -> str:
    """The engine a line is spoken with: the one asked for, or the character's own ("auto")."""
    if engine.startswith("api:"):
        if not api_conn(engine, "tts"):
            raise HTTPException(400, "חיבור ה־API הזה לא קיים. אפשר להוסיף אותו בהגדרות ← חיבורי API")
        return engine
    if engine in VOICE_ENGINES:
        if not engine_installed(engine):
            raise HTTPException(503, f"מנוע {ENGINE_NAMES[engine]} לא מותקן — אפשר להתקין אותו בהגדרות ← מחשב ומודלים")
        return engine
    chosen = char_engines().get(char_id, "blue")
    return chosen if engine_installed(chosen) else "blue"


def engine_installed(engine: str) -> bool:
    if engine.startswith("api:"):
        return api_conn(engine, "tts") is not None
    return engine == "blue" or {"fish": fish_engine.installed, "qwen": qwen_engine.installed}[engine]()


HIDDEN_PRESETS = paths.DATA / "hidden_presets.json"  # built-in voices the user removed from the list


def hidden_presets() -> list[str]:
    try:
        return [h for h in json.loads(HIDDEN_PRESETS.read_text()) if h in PRESETS]
    except (OSError, ValueError):
        return []


@app.get("/api/characters")
def characters():
    eng = char_engines()
    hidden = set(hidden_presets())
    out = [{"id": k, "name": v, "source": "קול מובנה"} for k, v in PRESETS.items() if k not in hidden]
    for d in sorted(CHARS.iterdir(), key=lambda p: p.stat().st_mtime):
        m = d / "character.json"
        if m.exists():
            out.append(json.loads(m.read_text()))
    for c in out:
        c["engine"] = eng.get(c["id"], "blue")
    return out


@app.post("/api/characters/{cid}/engine")
def set_character_engine(cid: str, engine: str = Form(...)):
    if engine not in VOICE_ENGINES and not engine.startswith("api:"):
        raise HTTPException(400, "מודל לא מוכר")
    voice_payload(cid)  # validates the id
    if not engine_installed(engine):
        if engine.startswith("api:"):
            raise HTTPException(400, "חיבור ה־API הזה לא קיים")
        raise HTTPException(400, f"מנוע {ENGINE_NAMES[engine]} לא מותקן — אפשר להתקין אותו בהגדרות ← מחשב ומודלים")
    eng = char_engines()
    eng[cid] = engine
    CHAR_ENGINES.write_text(json.dumps(eng))
    return {"ok": True, "engine": engine}


def save_character(name: str, payload: dict, meta_extra: dict) -> dict:
    cid = uuid.uuid4().hex[:10]
    d = CHARS / cid
    d.mkdir()
    (d / "voice.json").write_text(json.dumps(payload))
    meta = {"id": cid, "name": name, "created": time.strftime("%Y-%m-%d %H:%M"), **meta_extra}
    (d / "character.json").write_text(json.dumps(meta, ensure_ascii=False))
    return meta


def best_window(total_sec: float, segments: list, seconds: float) -> tuple[float, float, list]:
    """The stretch of speech (by ASR segments) closest to `seconds` long, with as few gaps as possible."""
    if not segments:
        return 0.0, min(seconds, total_sec), []
    best = None
    for i, first in enumerate(segments):
        start = max(0.0, first.start - 0.15)
        used = [s for s in segments[i:] if s.end - start <= seconds + 0.5] or [first]
        end = min(used[-1].end + 0.2, start + seconds + 0.5)
        speech = sum(min(s.end, end) - max(s.start, start) for s in used)
        score = speech - 0.5 * max(0.0, (end - start) - speech)  # prefer dense speech
        if best is None or score > best[0]:
            best = (score, start, end, used)
    return best[1], best[2], best[3]


@app.post("/api/characters/clone")
def clone(name: str = Form(...), consent: bool = Form(False), transcript: str = Form(""),
          audio: UploadFile = File(...)):  # noqa: B008
    if not consent:
        raise HTTPException(400, "צריך לאשר שיש הסכמה של בעל הקול")
    raw = save_upload(audio)
    try:
        s44 = decode_audio(str(raw), sampling_rate=44100)  # any format: wav, mp3, m4a, webm, video…
    except Exception:
        raise HTTPException(400, BAD_MEDIA) from None
    finally:
        raw.unlink(missing_ok=True)
    return clone_from_samples(name, s44, transcript)


def clone_from_samples(name: str, s44: np.ndarray, transcript: str = "", source: str = "שכפול מהקלטה") -> dict:
    if len(s44) < 44100 * 3:
        raise HTTPException(400, "ההקלטה קצרה מדי — צריך לפחות 3 שניות, עדיף 8–10")
    s16 = resample_poly(s44, 160, 441).astype(np.float32)

    # Find where the speech is, then keep the best ~9 s (BlueV3 reads only that much).
    segs, _ = transcribe_any(s16, language="he", beam_size=5, vad_filter=True)
    heard = " ".join(s.text.strip() for s in segs)
    start, end, used = best_window(len(s44) / 44100, segs, REF_SECONDS)

    quality, notes = None, []
    if transcript.strip():
        quality = transcript_match(transcript, heard)
        if quality < 0.7:
            notes.append("ההקלטה לא תואמת היטב לתמלול — אולי יש רעש, מוזיקה, או שהתמלול של קטע אחר")
    if end - start < 5:
        notes.append("פחות מ־5 שניות דיבור נקי — הדמיון לקול יהיה חלש יותר")

    clip = paths.TMP / f"clip_{uuid.uuid4().hex}.wav"
    sf.write(clip, s44[int(start * 44100): int(end * 44100)], 44100, subtype="PCM_16")
    payload = export_voice_style(str(clip), onnx_dir=str(BUNDLE / "onnx"), config=engines()[0].tts.cfgs)
    meta = save_character(name, payload, {"source": source, "ref_seconds": round(end - start, 1),
                                          "quality": None if quality is None else round(quality, 2), "notes": notes})
    cdir = CHARS / meta["id"]
    clip.rename(cdir / "reference.wav")
    (cdir / "transcript_user.txt").write_text(transcript.strip(), encoding="utf-8")
    (cdir / "transcript_heard.txt").write_text(heard, encoding="utf-8")
    (cdir / "reference_text.txt").write_text(" ".join(s.text.strip() for s in used), encoding="utf-8")
    return {**meta, "heard": heard}


@app.post("/api/characters/mix")
def mix(name: str = Form(...), a: str = Form(...), b: str = Form(...), ratio: float = Form(0.5)):
    """New voice = (1-ratio)·A + ratio·B in the model's style space."""
    r = min(max(ratio, 0.0), 1.0)
    pa, pb = voice_payload(a), voice_payload(b)
    payload = json.loads(json.dumps(pa))
    for key in ("style_ttl", "style_dp"):
        payload[key]["data"] = ((1 - r) * np.asarray(pa[key]["data"]) + r * np.asarray(pb[key]["data"])).tolist()
    sb = pb.get("speed_scale", {})
    payload["speed_scale"] = {k: (1 - r) * v + r * sb.get(k, v) for k, v in pa.get("speed_scale", {}).items()}
    payload["source"] = f"mix of {a} and {b}"
    style_from_payload(payload)  # validate before saving
    return save_character(name, payload, {"source": f"ערבוב {round((1 - r) * 100)}% / {round(r * 100)}%"})


@app.delete("/api/characters/{cid}")
def delete_character(cid: str):
    if len(characters()) <= 1:
        raise HTTPException(400, "זו הדמות האחרונה. צריך להשאיר לפחות דמות אחת")
    if cid in PRESETS:  # a built-in voice is only hidden: its voice ships with the app
        HIDDEN_PRESETS.write_text(json.dumps(sorted({*hidden_presets(), cid})))
        return {"ok": True}
    if not CHAR_ID.fullmatch(cid) or not (CHARS / cid).is_dir():
        raise HTTPException(400, "אי אפשר למחוק את הדמות הזו")
    paths.CHARS_DELETED.mkdir(exist_ok=True)
    dest = paths.CHARS_DELETED / cid
    if dest.exists():  # deleted once before and restored: keep only the newest copy
        shutil.rmtree(dest)
    (CHARS / cid).rename(dest)  # kept, not destroyed: can be restored
    return {"ok": True}


@app.get("/api/characters/removed")
def removed_characters():
    """Built-in voices that were hidden and characters that were deleted: what the restore list offers."""
    out = [{"id": k, "name": PRESETS[k], "source": "קול מובנה"} for k in hidden_presets()]
    if paths.CHARS_DELETED.is_dir():
        for d in sorted(paths.CHARS_DELETED.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            m = d / "character.json"
            if CHAR_ID.fullmatch(d.name) and m.exists() and not (CHARS / d.name).exists():
                with contextlib.suppress(ValueError):
                    out.append({"id": d.name, "name": json.loads(m.read_text())["name"], "source": "דמות שנמחקה"})
    return out


@app.post("/api/characters/{cid}/restore")
def restore_character(cid: str):
    if cid in PRESETS:
        HIDDEN_PRESETS.write_text(json.dumps([h for h in hidden_presets() if h != cid]))
        return {"ok": True, "name": PRESETS[cid]}
    src = paths.CHARS_DELETED / cid
    if not CHAR_ID.fullmatch(cid) or not (src / "character.json").exists() or (CHARS / cid).exists():
        raise HTTPException(400, "אין דמות כזו לשחזור")
    src.rename(CHARS / cid)
    return {"ok": True, "name": json.loads((CHARS / cid / "character.json").read_text())["name"]}


# --- stories: several characters + stage directions ---

def cast_of(cast_json: str, speakers: list[str]) -> dict:
    try:
        cast = json.loads(cast_json or "{}")
    except json.JSONDecodeError:
        cast = {}
    hidden = set(hidden_presets())  # an unassigned speaker gets a voice that is still in the list
    pool = [c for c in DEFAULT_CAST if c not in hidden] or [c["id"] for c in characters()]
    return {s: cast.get(s) or pool[i % len(pool)] for i, s in enumerate(speakers)}


def line_synth(voice: str):
    return lambda text, speed: synth(add_nikud(text), voice, speed)


@app.get("/api/story/catalogue")
def story_catalogue():
    return story.catalogue()


@app.post("/api/story/parse")
def story_parse(script: str = Form(...)):
    lines, speakers, errors = story.parse(script)
    return {"speakers": speakers, "errors": errors,
            "lines": [{"n": ln.n, "row": ln.row, "speaker": ln.speaker, "text": ln.text, "scene": ln.scene} for ln in lines]}


@app.post("/api/story/line")
def story_line(script: str = Form(...), row: int = Form(...), cast: str = Form("{}"), speed: float = Form(1.0),
               engine: str = Form("auto")):
    lines, speakers, _ = story.parse(script)
    if not lines:
        raise HTTPException(400, "אין שורות בסיפור")
    # the line the cursor is on, or the closest one above it
    line = max((ln for ln in lines if ln.row <= row), key=lambda ln: ln.row, default=lines[0])
    t0 = time.time()
    samples, sr = render_line(line, cast_of(cast, speakers)[line.speaker], speed, engine)
    return Response(wav_bytes(samples, sr), media_type="audio/wav",
                    headers={"X-Line": str(line.n), "X-Synth-Seconds": f"{time.time() - t0:.2f}"})


@app.post("/api/story/render")
def story_render(script: str = Form(...), cast: str = Form("{}"), title: str = Form("סיפור"),
                 speed: float = Form(1.0), gap: float = Form(0.35), engine: str = Form("auto")):
    lines, speakers, errors = story.parse(script)
    if not lines:
        raise HTTPException(400, "אין שורות בסיפור")
    voices = cast_of(cast, speakers)
    names = {c["id"]: c["name"] for c in characters()}
    safe = safe_name(title, "סיפור")
    folder = new_folder(title, "סיפור")
    scenes: list[tuple[str, list]] = []  # consecutive lines grouped by "# title" rows
    for line in lines:
        name = line.scene or "פתיחה"
        if not scenes or scenes[-1][0] != name:
            scenes.append((name, []))
        scenes[-1][1].append(line)

    def work(job):
        (folder / "סצנות").mkdir(parents=True)
        full, srt, m3u, t, sr = [], [], ["#EXTM3U", f"#PLAYLIST:{title}"], 0.0, 44100
        for si, (scene_name, scene_lines) in enumerate(scenes, 1):
            audio, scene_srt, st, bg = [], [], 0.0, []
            for line in scene_lines:
                bg += [(st, p.value) for p in line.pieces if p.kind == "bg"]
                job["current"] = f"{scene_name} · {line.speaker}: {line.text[:30]}"
                samples, sr = render_line(line, voices[line.speaker], speed, engine)
                dur, cue = len(samples) / sr, f"{line.speaker}: {line.text}"
                if line.text:  # a row with only [רקע: …] or [אפקט: …] has no subtitle
                    scene_srt.append(f"{len(scene_srt) + 1}\n{srt_time(st)} --> {srt_time(st + dur)}\n{cue}\n")
                    srt.append(f"{len(srt) + 1}\n{srt_time(t + st)} --> {srt_time(t + st + dur)}\n{cue}\n")
                audio += [samples, story.silence(gap, sr)]
                st += dur + gap
                job["done"] += 1
            scene_audio = np.concatenate(audio)
            if bg:
                job["current"] = f"{scene_name} · מוסיף צלילי רקע"
                scene_audio = lay_ambience(scene_audio, sr, bg)
            base = f"{si:02d} - {safe_name(scene_name, 'סצנה', 50)}"
            write_mp3(folder / "סצנות" / f"{base}.mp3", scene_audio, sr, title=scene_name, artist=title)
            (folder / "סצנות" / f"{base}.srt").write_text("\n".join(scene_srt), encoding="utf-8")
            m3u += [f"#EXTINF:{round(st)},{scene_name}", f"סצנות/{base}.mp3"]
            full += [scene_audio, story.silence(1.0, sr)]  # a longer breath between scenes
            t += st + 1.0
        write_mp3(folder / f"{safe} - מלא.mp3", np.concatenate(full), sr, title=title)
        (folder / "כתוביות - מלא.srt").write_text("\n".join(srt), encoding="utf-8")
        (folder / "playlist.m3u8").write_text("\n".join(m3u) + "\n", encoding="utf-8")
        cast_txt = "\n".join(f"{s}: {names.get(v, v)}" for s, v in voices.items())
        (folder / "תסריט.txt").write_text(f"{title}\n\nליהוק:\n{cast_txt}\n\n{script}\n", encoding="utf-8")
        job.update(scenes=len(scenes), full=str(folder / f"{safe} - מלא.mp3"))

    return {"job": run_job({"total": len(lines), "folder": str(folder), "warnings": errors}, work)}


# --- sound effects ---

SFX_DIR_NAME = "אפקטים קוליים"
SFX_FORMATS = ("wav", "ogg", "mp3")


def sfx_root() -> Path:
    d = out_dir() / SFX_DIR_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def sfx_default_engine() -> str:
    pref = SETTINGS["models"].get("sfx_engine", "")
    ready = [e for e, v in sfx_engines_all().items() if v["installed"]]
    if pref in ready:
        return pref
    if not ready:
        raise HTTPException(400, "אין מנוע אפקטים מותקן. אפשר להתקין אחד בהגדרות ← מחשב ומודלים, או במסך האפקטים")
    return "sa3" if "sa3" in ready else ready[0]


def sfx_meta(wav: Path) -> dict:
    side = wav.with_suffix(".json")
    try:
        m = json.loads(side.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        m = {}
    info = sf.info(wav) if wav.suffix == ".wav" else None
    return {"path": str(wav), "name": wav.stem, "label": m.get("label", wav.parent.name), "prompt": m.get("prompt", ""),
            "engine": m.get("engine", ""), "fav": bool(m.get("fav")), "created": m.get("created", ""),
            "seconds": round(info.duration, 2) if info else m.get("seconds"), "folder": wav.parent.name,
            "edited": bool(m.get("edited"))}


def sfx_llm():
    llm = SETTINGS["llm"]
    if not llm.get("model"):
        return None
    try:
        provider, base, key = llm_args(llm["provider"], llm.get("base_url", ""), llm.get("api_key", ""))
    except HTTPException:
        return None
    return lambda prompt: cfg.chat(provider, base, key, llm["model"], prompt, max_tokens=80)


@app.get("/api/sfx/catalogue")
def sfx_catalogue():
    return {**sfx_library.catalogue(), "engines": sfx_engines_all(), "llm": bool(SETTINGS["llm"].get("model")),
            "default_engine": SETTINGS["models"].get("sfx_engine", "")}


@app.post("/api/sfx/prompt")
def sfx_prompt(text: str = Form(...), style: str = Form("")):
    """Show the English prompt the model will get, before generating (the user may edit it)."""
    try:
        prompt, how = sfx_library.to_prompt(text, style, sfx_llm())
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    return {"prompt": prompt, "how": how}


def sfx_engines_all() -> dict:
    """Local sound engines plus the sound-effect API connections ("api:<id>"), in one shape for the UI."""
    out = sfx_engine.status()
    for c in SETTINGS["apis"]:
        if c["kind"] == "sfx":
            out[f"api:{c['id']}"] = {"name": apis.label(c), "by": apis.PROVIDERS[c["provider"]]["name"],
                                     "installed": True, "status": "ready", "api": True, "gated": False,
                                     "max_seconds": apis.PROVIDERS[c["provider"]]["kinds"]["sfx"]["max_seconds"],
                                     "speed": "בענן: כמה שניות לצליל, בתשלום לפי השימוש",
                                     "note": f"שירות בענן ({c['model']})", "size": "—", "license": "לפי תנאי השירות"}
    return out


def sfx_generate_files(prompt: str, label: str, engine: str, seconds: float, variants: int, quality: str,
                       seed: int | None = None, negative: str = "") -> list[Path]:
    conn = api_conn(engine, "sfx") if engine.startswith("api:") else None
    e = sfx_engines_all()[engine]
    seconds = max(0.5, min(float(seconds), e["max_seconds"]))
    folder = sfx_root() / safe_name(label, "צליל", 50)
    folder.mkdir(parents=True, exist_ok=True)
    taken = {p.stem for p in folder.glob("*.wav")}
    outs, n = [], 1
    while len(outs) < variants:
        stem = f"{safe_name(label, 'צליל', 50)} {n}"
        if stem not in taken:
            outs.append(folder / f"{stem}.wav")
        n += 1
    seed = int(seed) if seed is not None else int(time.time()) % 100000
    try:
        if conn:
            for o in outs:  # each call gives a different take
                samples, sr = apis.sound(conn, prompt, seconds)
                sf.write(o, samples, sr, subtype="PCM_16")
        else:
            sfx_engine.generate(engine, prompt, seconds, outs, seed, quality, negative)
    except RuntimeError as ex:
        raise HTTPException(503, str(ex)) from None
    for i, o in enumerate(outs):
        o.with_suffix(".json").write_text(json.dumps(
            {"label": label, "prompt": prompt, "engine": engine, "seconds": seconds, "seed": seed + i * 1009,
             "quality": quality, "created": time.strftime("%Y-%m-%d %H:%M"), "fav": False}, ensure_ascii=False),
            encoding="utf-8")
    return outs


@app.post("/api/sfx/generate")
def sfx_generate(prompt: str = Form(...), label: str = Form(""), engine: str = Form(""), seconds: float = Form(4.0),
                 variants: int = Form(2), quality: str = Form("normal"), seed: int | None = Form(None),
                 negative: str = Form("")):
    if not prompt.strip():
        raise HTTPException(400, "אין תיאור לצליל")
    every = sfx_engines_all()
    engine = engine if engine in every else sfx_default_engine()
    if not every[engine]["installed"]:
        raise HTTPException(400, f"{every[engine]['name']} לא מותקן")
    variants = max(1, min(int(variants), 6))
    label = label.strip() or prompt.strip()[:40]

    def work(job):
        job.update(total=variants, current=f"מייצר {variants} גרסאות ב־{every[engine]['name']}")
        t0 = time.time()
        files = sfx_generate_files(prompt.strip(), label, engine, seconds, variants, quality, seed, negative)
        job.update(done=variants, files=[sfx_meta(f) for f in files], synth_seconds=round(time.time() - t0, 1))

    return {"job": run_job({"kind": "sfx", "engine": engine}, work)}


@app.get("/api/sfx/list")
def sfx_list():
    files = sorted(sfx_root().rglob("*.wav"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [sfx_meta(f) for f in files if "נמחקו" not in f.parts]


def sfx_path(path: str) -> Path:
    p = Path(path).resolve()
    if not allowed_path(p) or not p.is_file() or sfx_root().resolve() not in p.parents:
        raise HTTPException(400, "נתיב לא מורשה")
    return p


@app.post("/api/sfx/favorite")
def sfx_favorite(path: str = Form(...), fav: bool = Form(True)):
    p = sfx_path(path)
    side = p.with_suffix(".json")
    m = json.loads(side.read_text(encoding="utf-8")) if side.exists() else {}
    m["fav"] = fav
    side.write_text(json.dumps(m, ensure_ascii=False), encoding="utf-8")
    return sfx_meta(p)


@app.post("/api/sfx/delete")
def sfx_delete(path: str = Form(...)):
    """Moved to a נמחקו folder, not destroyed."""
    p = sfx_path(path)
    trash = sfx_root() / "נמחקו"
    trash.mkdir(exist_ok=True)
    for f in (p, p.with_suffix(".json")):
        if f.exists():
            f.replace(trash / f"{uuid.uuid4().hex[:4]} {f.name}")
    with contextlib.suppress(OSError):
        p.parent.rmdir()  # only when it is empty
    return {"ok": True}


def edit_audio(y: np.ndarray, sr: int, start: float, end: float, gain_db: float, fade_in: float, fade_out: float,
               loop: bool, normalize: bool) -> np.ndarray:
    y = y if y.ndim == 2 else y[:, None]
    a, b = int(max(0.0, start) * sr), int(end * sr) if end and end > 0 else len(y)
    y = y[a:max(a + 1, min(b, len(y)))].astype(np.float32).copy()
    if normalize:
        y *= 0.89 / (float(np.abs(y).max()) or 1.0)
    y *= 10 ** (gain_db / 20)
    if loop:  # fold the last 0.3 s over the start so the loop point is seamless
        n = min(int(0.3 * sr), len(y) // 3)
        if n > 0:
            ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
            head = y[:n] * ramp + y[-n:] * (1 - ramp)
            y = np.concatenate([head, y[n:-n]])
    else:
        for secs, rev in ((fade_in, False), (fade_out, True)):
            n = min(int(max(0.0, secs) * sr), len(y))
            if n > 0:
                ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
                if rev:
                    y[-n:] *= ramp[::-1]
                else:
                    y[:n] *= ramp
    return np.clip(y, -1, 1)


def write_audio(path: Path, y: np.ndarray, sr: int):
    fmt = path.suffix.lstrip(".").lower()
    if fmt == "mp3":
        write_mp3(path, y.mean(axis=1) if y.ndim == 2 else y, sr)
    elif fmt == "ogg":
        sf.write(path, y, sr, format="OGG", subtype="VORBIS")
    else:
        sf.write(path, y, sr, subtype="PCM_16")


@app.post("/api/sfx/edit")
def sfx_edit(path: str = Form(...), start: float = Form(0.0), end: float = Form(0.0), gain_db: float = Form(0.0),
             fade_in: float = Form(0.0), fade_out: float = Form(0.0), loop: bool = Form(False),
             normalize: bool = Form(False), name: str = Form("")):
    """Save an edited copy next to the original (the original stays)."""
    p = sfx_path(path)
    y, sr = sf.read(p, dtype="float32", always_2d=True)
    y = edit_audio(y, sr, start, end, gain_db, fade_in, fade_out, loop, normalize)
    stem = safe_name(name, "", 60) or f"{p.stem} ערוך"
    out, n = p.parent / f"{stem}.wav", 2
    while out.exists():
        out, n = p.parent / f"{stem} {n}.wav", n + 1
    write_audio(out, y, sr)
    m = sfx_meta(p)
    out.with_suffix(".json").write_text(json.dumps(
        {"label": m["label"], "prompt": m["prompt"], "engine": m["engine"], "edited": True, "loop": loop,
         "created": time.strftime("%Y-%m-%d %H:%M"), "fav": False}, ensure_ascii=False), encoding="utf-8")
    return sfx_meta(out)


ASCII_NAME = re.compile(r"[^a-z0-9]+")


@app.post("/api/sfx/export")
def sfx_export(paths_json: str = Form(...), folder: str = Form(""), fmt: str = Form("wav"),
               english_names: bool = Form(False), sample_rate: int = Form(0)):
    """Copy sounds into a folder the user picked (a game project, for example), in the chosen format."""
    if fmt not in SFX_FORMATS:
        raise HTTPException(400, "פורמט לא נתמך")
    try:
        items = [sfx_path(x) for x in json.loads(paths_json)]
    except (ValueError, TypeError):
        raise HTTPException(400, "רשימה לא תקינה") from None
    dest = Path(folder).expanduser() if folder.strip() else out_dir() / "ייצוא אפקטים"
    if folder.strip() and not dest.is_dir():
        raise HTTPException(400, "התיקייה לא קיימת")
    dest.mkdir(parents=True, exist_ok=True)
    EXPORT_DIRS.add(dest.resolve())
    written = []
    for p in items:
        y, sr = sf.read(p, dtype="float32", always_2d=True)
        if sample_rate and sample_rate != sr:
            g = np.gcd(int(sample_rate), int(sr))
            y, sr = resample_poly(y, sample_rate // g, sr // g, axis=0).astype(np.float32), int(sample_rate)
        stem = p.stem
        if english_names:
            words, stem = [w for w in ASCII_NAME.split(sfx_meta(p)["prompt"].lower()) if w], ""
            for w in words:  # whole words only, up to ~32 characters
                if len(stem) + len(w) > 32 and stem:
                    break
                stem = f"{stem}_{w}" if stem else w
            stem = stem or "sound"
            stem += "_" + (re.findall(r"\d+$", p.stem) or ["1"])[0]
        out = dest / f"{stem}.{fmt}"
        write_audio(out, y, sr)
        written.append(str(out))
    return {"folder": str(dest), "files": written}


_sfx_cache: dict[tuple, np.ndarray] = {}


def sfx_find(name: str) -> Path | None:
    """A saved sound by its name or label: favourites first, then the newest."""
    name = name.strip()
    found = [m for m in sfx_list() if name in (m["name"], m["label"], m["folder"])]
    found.sort(key=lambda m: (not m["fav"], m["created"] == ""), reverse=False)
    return Path(found[0]["path"]) if found else None


def sfx_clip(name: str, sr: int, seconds: float | None = None) -> np.ndarray:
    """The samples of a story's [אפקט: name] at the story's sample rate. A name that is not one of the user's
    sounds is made once from the library (or from the name as a description) and saved."""
    p = sfx_find(name)
    if p is None:
        prompt, _ = sfx_library.to_prompt(name, "", sfx_llm())
        preset = sfx_library.find_preset(name)
        p = sfx_generate_files(prompt, name, sfx_default_engine(), seconds or (preset[1] if preset else 3.0), 1,
                               "normal")[0]
    key = (str(p), p.stat().st_mtime, sr)
    if key not in _sfx_cache:
        y, file_sr = sf.read(p, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
        if file_sr != sr:
            g = np.gcd(sr, file_sr)
            y = resample_poly(y, sr // g, file_sr // g).astype(np.float32)
        _sfx_cache[key] = y * 0.8
    return _sfx_cache[key]


def lay_ambience(audio: np.ndarray, sr: int, bg: list[tuple[float, str]]) -> np.ndarray:
    """Loop each [רקע: …] sound quietly under the scene, from where it was written to the end (or the next one)."""
    out = audio.copy()
    for i, (start, name) in enumerate(bg):
        end = bg[i + 1][0] if i + 1 < len(bg) else len(audio) / sr
        a, b = int(start * sr), int(end * sr)
        if b - a <= 0 or name in ("", "ללא", "שקט"):
            continue
        clip = sfx_clip(name, sr, 10.0)
        reps = int(np.ceil((b - a) / max(1, len(clip))))
        bed = np.tile(clip, reps)[:b - a] * 10 ** (-13 / 20)
        n = min(int(0.6 * sr), len(bed) // 2)
        if n:
            bed[:n] *= np.linspace(0, 1, n)
            bed[-n:] *= np.linspace(1, 0, n)
        out[a:b] += bed
    peak = float(np.abs(out).max()) or 1.0
    return out / peak * 0.98 if peak > 0.98 else out


# engines (install / start / remove)

def _hf_access(eid: str, token: str) -> tuple[str, str]:
    """Check a pasted (or the saved) Hugging Face token against the model; keep it only if it works."""
    token = token.strip() or SETTINGS["models"].get("hf_token", "")
    try:
        user = sfx_engine.check_access(eid, token)
    except sfx_engine.AccessError as ex:
        raise HTTPException(400, str(ex)) from None
    if token and token != SETTINGS["models"].get("hf_token"):
        SETTINGS["models"]["hf_token"] = token
        cfg.save(SETTINGS)
    return token, user


@app.post("/api/engines/sfx/{eid}/check")
def sfx_check(eid: str, token: str = Form("")):
    if eid not in sfx_engine.ENGINES:
        raise HTTPException(404, "מנוע לא מוכר")
    return {"user": _hf_access(eid, token)[1]}


@app.post("/api/engines/sfx/{eid}/install")
def sfx_install(eid: str, accept_license: bool = Form(False), token: str = Form("")):
    if eid not in sfx_engine.ENGINES:
        raise HTTPException(404, "מנוע לא מוכר")
    if not accept_license:
        raise HTTPException(400, "צריך לאשר את תנאי הרישיון של המודל")
    token, _user = _hf_access(eid, token)
    if any(j["state"] == "running" and j.get("kind") == f"sfx-install-{eid}" for j in JOBS.values()):
        raise HTTPException(409, "ההתקנה כבר רצה")
    return {"job": run_job({"kind": f"sfx-install-{eid}", "current": "מתחיל…"},
                           lambda job: sfx_engine.install(job, eid, token))}


@app.post("/api/engines/sfx/{eid}/start")
def sfx_start(eid: str):
    if eid not in sfx_engine.ENGINES or not sfx_engine.installed(eid):
        raise HTTPException(400, "המנוע לא מותקן")
    sfx_engine.warm_up(eid)
    return sfx_engine.status()[eid]


@app.delete("/api/engines/sfx/{eid}")
def sfx_remove(eid: str):
    if eid not in sfx_engine.ENGINES:
        raise HTTPException(404, "מנוע לא מוכר")
    sfx_engine.uninstall(eid)
    return {"ok": True}


# --- settings ---

_HW = None


def hardware() -> dict:
    global _HW
    if _HW is None:
        _HW = cfg.scan()
    return _HW


@app.get("/api/settings")
def get_settings():
    return {"settings": cfg.public(SETTINGS), "providers": cfg.PROVIDERS, "version": cfg.VERSION,
            "output_default": str(paths.OUTPUT_DEFAULT), "output_dir": str(out_dir())}


@app.get("/api/engines")
def engines_status():
    return {"blue": {"installed": models_setup.ready()}, "fish": fish_engine.status(), "qwen": qwen_engine.status(),
            "sfx": sfx_engine.status(), "apis": [apis.public(c) for c in SETTINGS["apis"]]}


# --- cloud services with the user's own API keys ---

@app.get("/api/apis")
def apis_list():
    return {**apis.catalogue(), "connections": [apis.public(c) for c in SETTINGS["apis"]],
            "asr_api": SETTINGS["models"].get("asr_api", "")}


def _api_from_form(data: str) -> dict:
    try:
        raw = json.loads(data)
    except json.JSONDecodeError:
        raise HTTPException(400, "נתונים לא תקינים") from None
    old = next((c for c in SETTINGS["apis"] if c["id"] == raw.get("id")), None)
    if old and (not raw.get("key") or str(raw.get("key")).startswith("••••")):
        raw["key"] = old["key"]  # the browser only sees the masked key
    try:
        return apis.validate(raw)
    except apis.ApiError as ex:
        raise HTTPException(400, str(ex)) from None


@app.post("/api/apis/test")
def apis_test(data: str = Form(...)):
    conn = _api_from_form(data)
    try:
        return {"message": apis.test(conn)}
    except apis.ApiError as ex:
        raise HTTPException(400, str(ex)) from None


@app.post("/api/apis")
def apis_save(data: str = Form(...)):
    conn = _api_from_form(data)
    rest = [c for c in SETTINGS["apis"] if c["id"] != conn["id"]]
    SETTINGS["apis"] = [*rest, conn]
    cfg.save(SETTINGS)
    return {"connection": apis.public(conn)}


@app.delete("/api/apis/{cid}")
def apis_delete(cid: str):
    SETTINGS["apis"] = [c for c in SETTINGS["apis"] if c["id"] != cid]
    if SETTINGS["models"].get("asr_api") == cid:
        SETTINGS["models"]["asr_api"] = ""
    if SETTINGS["models"].get("sfx_engine") == f"api:{cid}":
        SETTINGS["models"]["sfx_engine"] = ""
    eng = char_engines()
    if any(v == f"api:{cid}" for v in eng.values()):  # those characters go back to BlueV3
        CHAR_ENGINES.write_text(json.dumps({k: v for k, v in eng.items() if v != f"api:{cid}"}))
    cfg.save(SETTINGS)
    return {"ok": True}


@app.post("/api/apis/asr")
def apis_choose_asr(cid: str = Form("")):
    if cid and not api_conn(cid, "asr"):
        raise HTTPException(400, "חיבור התמלול הזה לא קיים")
    SETTINGS["models"]["asr_api"] = cid
    cfg.save(SETTINGS)
    return {"ok": True}


@app.post("/api/engines/qwen/install")
def qwen_install():
    if any(j["state"] == "running" and j.get("kind") == "qwen-install" for j in JOBS.values()):
        raise HTTPException(409, "ההתקנה כבר רצה")
    return {"job": run_job({"kind": "qwen-install", "current": "מתחיל…"}, qwen_engine.install)}


@app.post("/api/engines/qwen/start")
def qwen_start():
    if not qwen_engine.installed():
        raise HTTPException(400, "מנוע QwenTTS-he לא מותקן")
    engines()
    qwen_engine.warm_up(RENIKUD)
    return qwen_engine.status()


@app.delete("/api/engines/qwen")
def qwen_remove():
    qwen_engine.uninstall()
    return {"ok": True}


@app.post("/api/engines/fish/install")
def fish_install(accept_license: bool = Form(False)):
    if not accept_license:
        raise HTTPException(400, "צריך לאשר את רישיון Fish Audio Research (לשימוש לא מסחרי בלבד)")
    if any(j["state"] == "running" and j.get("kind") == "fish-install" for j in JOBS.values()):
        raise HTTPException(409, "ההתקנה כבר רצה")
    return {"job": run_job({"kind": "fish-install", "current": "מתחיל…"}, fish_engine.install)}


@app.post("/api/engines/fish/start")
def fish_start():
    if not fish_engine.installed():
        raise HTTPException(400, "מנוע Fish לא מותקן")
    engines()
    fish_engine.warm_up(RENIKUD)
    return fish_engine.status()


@app.delete("/api/engines/fish")
def fish_remove():
    fish_engine.uninstall()
    return {"ok": True}


@app.get("/api/system")
def system():
    hw = hardware()
    return {"hardware": hw, "models": cfg.catalogue(hw, SETTINGS)}


@app.post("/api/settings")
def set_settings(data: str = Form(...)):
    """Merge the posted sections; reload only the engines whose settings changed."""
    global tts, _asr
    try:
        new = json.loads(data)
    except json.JSONDecodeError:
        raise HTTPException(400, "הגדרות לא תקינות") from None
    old = json.loads(json.dumps(SETTINGS))
    for section in ("app", "models", "llm", "theme"):
        if isinstance(new.get(section), dict):
            SETTINGS[section].update({k: v for k, v in new[section].items() if k in SETTINGS[section]})
    if SETTINGS["llm"].get("api_key", "").startswith("••••"):  # the browser only sees the masked key
        SETTINGS["llm"]["api_key"] = old["llm"]["api_key"]
    if SETTINGS["app"].get("opensubtitles_key", "").startswith("••••"):
        SETTINGS["app"]["opensubtitles_key"] = old["app"]["opensubtitles_key"]
    SETTINGS["app"]["opensubtitles_key"] = SETTINGS["app"]["opensubtitles_key"].strip()
    if SETTINGS["models"].get("hf_token", "").startswith("••••"):
        SETTINGS["models"]["hf_token"] = old["models"]["hf_token"]
    SETTINGS["models"]["hf_token"] = SETTINGS["models"]["hf_token"].strip()
    out = SETTINGS["app"]["output_dir"].strip()
    if out and not Path(out).expanduser().is_dir():
        SETTINGS["app"]["output_dir"] = old["app"]["output_dir"]
        raise HTTPException(400, "התיקייה לא קיימת")
    reloaded = []
    m, o = SETTINGS["models"], old["models"]
    threads_changed = SETTINGS["app"]["threads"] != old["app"]["threads"]
    if threads_changed:
        apply_threads()
    if tts is not None and (threads_changed or m["tts_precision"] != o["tts_precision"]):
        with _tts_lock:
            tts = load_tts(m["tts_precision"])
        reloaded.append("הקראה")
    if m["asr"] != o["asr"] or m["asr_device"] != o["asr_device"]:
        with _asr_lock:
            _asr = None  # loads on next use
        reloaded.append("תמלול")
    cfg.save(SETTINGS)
    return {"ok": True, "reloaded": reloaded, "settings": cfg.public(SETTINGS), "output_dir": str(out_dir())}


ANTIGRAVITY_CONFIG = Path.home() / ".gemini" / "config" / "mcp_config.json"


def mcp_entry() -> dict:
    """How an AI client starts the Kol Studio MCP server on this computer."""
    if getattr(sys, "frozen", False):
        name = "kolstudio-mcp.exe" if sys.platform.startswith("win") else "kolstudio-mcp"
        return {"command": str(Path(sys.executable).with_name(name)), "args": []}
    root = Path(__file__).resolve().parent.parent
    return {"command": sys.executable, "args": ["-m", "kol_studio.mcp_server"], "cwd": str(root)}


@app.get("/api/mcp/info")
def mcp_info():
    entry = mcp_entry()
    installed = False
    with contextlib.suppress(OSError, ValueError):
        installed = "kol-studio" in json.loads(ANTIGRAVITY_CONFIG.read_text()).get("mcpServers", {})
    return {"entry": entry, "config": {"mcpServers": {"kol-studio": entry}},
            "antigravity_config": str(ANTIGRAVITY_CONFIG), "antigravity_installed": installed,
            "antigravity_present": ANTIGRAVITY_CONFIG.parent.is_dir()}


@app.post("/api/mcp/install-antigravity")
def mcp_install_antigravity():
    """Add (or update) the kol-studio entry in Antigravity's MCP config. Other servers are kept; a backup is saved."""
    if not ANTIGRAVITY_CONFIG.parent.is_dir():
        raise HTTPException(400, "Antigravity לא נמצא במחשב הזה")
    data = {}
    if ANTIGRAVITY_CONFIG.exists():
        try:
            data = json.loads(ANTIGRAVITY_CONFIG.read_text() or "{}")
        except ValueError:
            raise HTTPException(400, "קובץ ההגדרות של Antigravity לא תקין — לא שיניתי אותו") from None
        ANTIGRAVITY_CONFIG.with_name("mcp_config.backup.json").write_text(ANTIGRAVITY_CONFIG.read_text())
    data.setdefault("mcpServers", {})["kol-studio"] = mcp_entry()
    ANTIGRAVITY_CONFIG.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    return {"ok": True, "path": str(ANTIGRAVITY_CONFIG)}


@app.post("/api/pick-folder")
def pick_folder():
    return {"path": cfg.pick_folder(str(out_dir()))}


@app.post("/api/benchmark")
def benchmark():
    """Measure speech speed with different core counts on this computer; the UI offers the fastest."""
    engines()  # models must be installed
    cores = hardware()["cores"]
    counts = sorted({n for n in (1, 2, 4, 6, 8, cores) if n <= cores})
    text = add_nikud("המחקר עוסק בשפה העברית המודרנית, והוא פורסם בכתבי עת רבים בשנים האחרונות.")
    style = style_of("noa")

    def work(job):
        job["results"] = []
        try:
            for i, n in enumerate(counts):
                job["current"] = f"{n} ליבות"
                os.environ["ORT_NUM_THREADS"] = str(n)
                t = load_tts(SETTINGS["models"]["tts_precision"])
                t.synthesize(text, style=style, normalize_text=False)  # warm-up
                t0 = time.time()
                for _ in range(2):
                    s, sr = t.synthesize(text, style=style, normalize_text=False)
                job["results"].append({"threads": n, "x_realtime": round(len(s) / sr / ((time.time() - t0) / 2), 1)})
                job["done"] = i + 1
        finally:
            apply_threads()
        job["best"] = max(job["results"], key=lambda r: r["x_realtime"])["threads"]

    return {"job": run_job({"total": len(counts)}, work)}


@app.get("/api/update/check")
def update_check():
    try:
        return cfg.check_update(SETTINGS["app"]["update_repo"], cfg.VERSION)
    except RuntimeError as e:
        raise HTTPException(400, str(e)) from None


@app.get("/api/models/search")
def models_search(task: str = "", q: str = ""):
    return {"results": cfg.search_models(task, hardware().get("ram_gb") or 8, q)}


def llm_args(provider: str, base_url: str, api_key: str) -> tuple[str, str, str]:
    if not api_key or api_key.startswith("••••"):
        api_key = SETTINGS["llm"]["api_key"] if provider == SETTINGS["llm"]["provider"] else ""
    base_url = base_url or cfg.PROVIDERS.get(provider, {}).get("base_url", "")
    if not base_url:
        raise HTTPException(400, "חסרה כתובת שרת")
    return provider, base_url, api_key


@app.post("/api/llm/models")
def llm_models(provider: str = Form(...), base_url: str = Form(""), api_key: str = Form("")):
    try:
        return {"models": cfg.list_models(*llm_args(provider, base_url, api_key))}
    except RuntimeError as e:
        raise HTTPException(400, str(e)) from None


@app.post("/api/llm/test")
def llm_test(provider: str = Form(...), base_url: str = Form(""), api_key: str = Form(""), model: str = Form(...)):
    p, b, k = llm_args(provider, base_url, api_key)
    try:
        reply, secs = cfg.timed(cfg.chat, p, b, k, model, "ענה במשפט אחד בעברית: מה תפקידו של ניקוד בעברית?")
    except RuntimeError as e:
        raise HTTPException(400, str(e)) from None
    except (KeyError, IndexError):
        raise HTTPException(400, "השרת ענה בפורמט לא צפוי") from None
    return {"reply": reply.strip(), "seconds": secs}


@app.get("/api/llm/detect")
def llm_detect():
    return {"found": cfg.detect_local()}


# --- transcription ---

@app.post("/api/transcribe")
def transcribe(media: UploadFile = File(...)):  # noqa: B008
    raw = save_upload(media)
    t0 = time.time()
    try:
        segs, info = transcribe_any(str(raw), language="he", beam_size=5, vad_filter=True)
    finally:
        raw.unlink(missing_ok=True)
    rows = [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs]
    srt = "\n".join(f"{i}\n{srt_time(s['start'])} --> {srt_time(s['end'])}\n{s['text']}\n" for i, s in enumerate(rows, 1))
    return {"text": " ".join(s["text"] for s in rows), "srt": srt, "segments": rows,
            "audio_seconds": info.duration, "took_seconds": time.time() - t0}


# --- subtitles for films (any language) ---

SUBS_DIR_NAME = "כתוביות"
_asr_multi = None


def asr_multi(force_cpu: bool = False) -> WhisperModel:
    """The multilingual Whisper (for films not in Hebrew), loaded on first use."""
    global _asr_multi
    with _asr_lock:
        if _asr_multi is None or force_cpu:
            path = str(paths.MODELS / models_setup.PACKS["asr-multi"].dest)
            if not force_cpu and SETTINGS["models"]["asr_device"] in ("auto", "gpu"):
                with contextlib.suppress(Exception):
                    _asr_multi = WhisperModel(path, device="mps" if sys.platform == "darwin" else "cuda",
                                              compute_type="float16")
                    return _asr_multi
            _asr_multi = WhisperModel(path, device="cpu", compute_type="int8")
    return _asr_multi


def subs_model(language: str):
    """(model loader, name) for a film's spoken language: ivrit.ai for Hebrew, the multilingual one otherwise."""
    if language == "he":
        if not (models_setup.installed("asr") or models_setup.installed(models_setup.ASR_PACK.get(SETTINGS["models"]["asr"], "asr"))):
            raise HTTPException(409, "מודל התמלול העברי לא מותקן — אפשר להוריד אותו בהגדרות")
        return asr, "ivrit.ai"
    if not models_setup.installed("asr-multi"):
        raise HTTPException(409, "לתמלול בשפות אחרות צריך את מודל Whisper הרב־לשוני (1.6GB). "
                                 "אפשר להוריד אותו כאן או בהגדרות ← מחשב ומודלים")
    return asr_multi, "Whisper turbo"


def media_fps(path: Path) -> float:
    """Frame rate of the film's video stream (for 00:00:00:00 timecode); 25 for sound files or when unknown."""
    with contextlib.suppress(Exception):
        import av
        with av.open(str(path)) as c:
            if c.streams.video and c.streams.video[0].average_rate:
                return float(c.streams.video[0].average_rate)
    return 25.0


@app.post("/api/subs/transcribe")
def subs_transcribe(media: UploadFile = File(...), language: str = Form("he"),  # noqa: B008
                    max_chars: int = Form(42)):
    raw = save_upload(media)
    language = language if language in subs.LANGUAGES or language == "auto" else "he"
    max_chars = max(16, min(int(max_chars), 60))
    conn = api_conn(SETTINGS["models"].get("asr_api", ""), "asr")
    if not conn:
        load, model_name = subs_model("he" if language == "he" else "multi")

    def work(job):
        try:
            job.update(fps=media_fps(raw))
            joiner = "" if language in subs.CJK else " "
            if conn:  # a transcription service chosen in Settings
                job.update(current=f"מתמלל ב־{apis.label(conn)}…")
                try:
                    segs, dur = apis.transcribe(conn, raw, "" if language == "auto" else language)
                except apis.ApiError as ex:
                    raise HTTPException(502, str(ex)) from None
                found, words = language, subs.segments_to_words(segs)
            else:
                job.update(current=f"טוען את {model_name}…")
                kw = {"language": None if language == "auto" else language, "beam_size": 5, "vad_filter": True,
                      "word_timestamps": True}
                words, found, dur, model = [], language, 0.0, None
                for attempt in (0, 1):
                    try:
                        model = load(force_cpu=attempt == 1)
                        gen, info = model.transcribe(str(raw), **kw)
                        found, dur = info.language or language, info.duration or 0.0
                        job.update(total=round(dur) or 1)
                        words = []
                        for seg in gen:  # progress by the position in the film
                            words += subs.segments_to_words([seg])
                            job.update(done=round(seg.end), current=f"מתמלל… {srt_time(seg.end)[:8]} מתוך {srt_time(dur)[:8]}")
                        break
                    except Exception as first:
                        if attempt or model is None or getattr(model.model, "device", "cpu") == "cpu":
                            raise HTTPException(400, BAD_MEDIA) from first
                        print(f"[subs] GPU failed ({first!r}); using CPU")
            cues = subs.make_cues(words, max_chars=max_chars, joiner=joiner)
            job.update(cues=cues, language=found, duration=dur, done=job.get("total", 1),
                       current=f"{len(cues)} כתוביות")
        finally:
            raw.unlink(missing_ok=True)

    return {"job": run_job({"kind": "subs", "current": "מעלה את הקובץ…"}, work)}


def subs_llm():
    llm = SETTINGS["llm"]
    if not llm.get("model"):
        raise HTTPException(400, "לתרגום צריך מודל שפה. מגדירים אותו בהגדרות ← מודל שפה "
                                 "(מקומי ב־LM Studio או Ollama, או שירות כמו OpenAI או Claude)")
    provider, base, key = llm_args(llm["provider"], llm.get("base_url", ""), llm.get("api_key", ""))

    def ask(prompt: str) -> str:
        try:
            return cfg.chat(provider, base, key, llm["model"], prompt, max_tokens=4000)
        except RuntimeError as ex:
            raise HTTPException(502, f"מודל השפה לא ענה: {ex}") from None
    return ask, llm["model"]


def cues_from(data: str) -> list[dict]:
    try:
        cues = json.loads(data)
        return [{"start": float(c["start"]), "end": float(c["end"]), "text": str(c["text"])} for c in cues]
    except (ValueError, KeyError, TypeError):
        raise HTTPException(400, "הכתוביות לא תקינות") from None


@app.post("/api/subs/translate")
def subs_translate(cues: str = Form(...), target: str = Form(...), source: str = Form("")):
    rows = cues_from(cues)
    if target not in subs.LANGUAGES:
        raise HTTPException(400, "שפה לא מוכרת")
    ask, model = subs_llm()

    def work(job):
        job.update(total=len(rows), current=f"מתרגם ל{subs.lang_name(target)} ב־{model}…")
        out = subs.translate_cues(rows, target, ask, source,
                                  progress=lambda d, t: job.update(done=d, current=f"מתרגם… {d} מתוך {t}"))
        job.update(cues=out, language=target)

    return {"job": run_job({"kind": "subs-translate"}, work)}


def nikud_source(source: str) -> str:
    return source if source in ("local", "dicta") else SETTINGS["app"].get("nikud_source", "local")


@app.post("/api/nikud/alternatives")
def nikud_alts(text: str = Form(...), start: int = Form(...), end: int = Form(...), source: str = Form("")):
    start, end = max(0, start), min(len(text), end)
    if nikud_source(source) == "dicta":
        try:
            return dicta_alternatives(text, start, end)
        except dicta.DictaError as e:
            raise HTTPException(502, str(e)) from None
    return nikud_alternatives(text, start, end)


@app.post("/api/subs/nikud")
def subs_nikud(cues: str = Form(...), source: str = Form("")):
    rows = cues_from(cues)
    if nikud_source(source) == "dicta":
        sep = "\n\u2029\n"  # one request for the whole film; the paragraph mark keeps the subtitles apart
        try:
            pointed = dicta.point(sep.join(HEB_MARKS.sub("", c["text"]) for c in rows)).split(sep)
        except dicta.DictaError as e:
            raise HTTPException(502, str(e)) from None
        if len(pointed) == len(rows):
            for c, t in zip(rows, pointed, strict=True):
                c["text"] = t
            return {"cues": rows, "source": "dicta"}
        try:  # the marks were moved: one subtitle at a time, so no text lands on the wrong time
            for c in rows:
                c["text"] = dicta.point(HEB_MARKS.sub("", c["text"]))
        except dicta.DictaError as e:
            raise HTTPException(502, str(e)) from None
        return {"cues": rows, "source": "dicta"}
    for c in rows:  # each subtitle on its own, its line breaks kept
        c["text"] = add_nikud(HEB_MARKS.sub("", c["text"]))
    return {"cues": rows, "source": "local"}


@app.post("/api/subs/save")
def subs_save(cues: str = Form(...), name: str = Form("כתוביות"), language: str = Form("he"),
              fmt: str = Form("srt"), rtl_fix: bool = Form(True)):
    rows = cues_from(cues)
    if not rows:
        raise HTTPException(400, "אין כתוביות לשמור")
    folder = out_dir() / SUBS_DIR_NAME
    folder.mkdir(parents=True, exist_ok=True)
    rtl = rtl_fix and language in subs.RTL
    stem = f"{safe_name(name, 'כתוביות', 60)}.{language}"
    files = []
    for f in (("srt", "vtt") if fmt == "both" else (fmt if fmt in ("srt", "vtt") else "srt",)):
        p = folder / f"{stem}.{f}"
        p.write_text(subs.to_srt(rows, rtl) if f == "srt" else subs.to_vtt(rows, rtl), encoding="utf-8")
        files.append(str(p))
    return {"files": files, "folder": str(folder)}


@app.get("/api/subs/languages")
def subs_languages():
    llm = SETTINGS["llm"]
    return {"languages": [{"code": k, "name": v[0]} for k, v in subs.LANGUAGES.items()], "rtl": sorted(subs.RTL),
            "multi_installed": models_setup.installed("asr-multi"), "llm": llm.get("model", ""),
            "asr_api": apis.label(c) if (c := api_conn(SETTINGS["models"].get("asr_api", ""), "asr")) else ""}


# --- ready-made subtitles: from a file on the computer, or from OpenSubtitles ---

def online_call(fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except online_subs.OnlineError as e:
        raise HTTPException(400, str(e)) from None


@app.get("/api/subs/online/status")
def subs_online_status():
    return {"has_key": bool(SETTINGS["app"].get("opensubtitles_key")), "site": online_subs.SITE}


@app.post("/api/subs/online/search")
def subs_online_search(query: str = Form(""), languages: str = Form(""), moviehash: str = Form("")):
    if moviehash and not re.fullmatch(r"[0-9a-f]{16}", moviehash):
        moviehash = ""
    langs = [x for x in languages.split(",") if x in subs.LANGUAGES]
    rows = online_call(online_subs.search, SETTINGS["app"].get("opensubtitles_key", ""), query, langs, moviehash)
    for r in rows:
        r["language_name"] = subs.lang_name(r["language"][:2]) if r["language"][:2] in subs.LANGUAGES else r["language"]
    return {"results": rows}


@app.post("/api/subs/online/get")
def subs_online_get(file_id: int = Form(...), language: str = Form("")):
    data, quota = online_call(online_subs.download, SETTINGS["app"].get("opensubtitles_key", ""), file_id)
    lang = language[:2].lower()
    cues = subs.parse_srt(subs.decode_text(data, lang))
    if not cues:
        raise HTTPException(400, "הקובץ שהורד ריק או לא בפורמט SRT")
    return {"cues": cues, "language": lang if lang in subs.LANGUAGES else "he", **quota}


@app.post("/api/subs/import")
def subs_import(file: UploadFile = File(...), language: str = Form("")):  # noqa: B008
    data = file.file.read(5_000_000)
    cues = subs.parse_srt(subs.decode_text(data, language))
    if not cues:
        raise HTTPException(400, "לא מצאתי כתוביות בקובץ. צריך קובץ SRT או VTT")
    return {"cues": cues}


# --- dubbing a film from its subtitles ---

DUB_DIR = paths.DATA / "dub"
DUB_ID = re.compile(r"^[a-f0-9]{12}$")


def dub_session(sid: str) -> tuple[Path, dict]:
    if not DUB_ID.fullmatch(sid or ""):
        raise HTTPException(400, "מזהה לא תקין")
    d = DUB_DIR / sid
    try:
        return d, json.loads((d / "session.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise HTTPException(404, "הניתוח של הסרט לא נמצא. נתח אותו שוב") from None


def dub_save(d: Path, meta: dict):
    (d / "session.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


@app.get("/api/dub/status")
def dub_status():
    return {"tools": dub_engine.status(), "llm": SETTINGS["llm"].get("model", "")}


@app.post("/api/dub/install")
def dub_install():
    return {"job": run_job({"current": "מתחיל…"}, dub_engine.install)}


@app.post("/api/dub/analyze")
def dub_analyze(media: UploadFile = File(...), cues: str = Form(...), title: str = Form("סרט"),  # noqa: B008
                separate: bool = Form(True), speakers: int = Form(0)):
    rows = cues_from(cues)
    if not rows:
        raise HTTPException(400, "אין כתוביות. צור אותן קודם בעמוד הכתוביות")
    sid = uuid.uuid4().hex[:12]
    d = DUB_DIR / sid
    (d / "speakers").mkdir(parents=True)
    raw = save_upload(media)
    src = d / f"media{raw.suffix or '.mp4'}"
    shutil.move(str(raw), src)
    for old in sorted(DUB_DIR.iterdir(), key=lambda x: x.stat().st_mtime)[:-3]:  # keep the 3 newest analyses
        if old != d:
            shutil.rmtree(old, ignore_errors=True)

    def work(job):
        job.update(current="קורא את פס הקול של הסרט…")
        try:
            a44 = dub.load_audio(src)
        except Exception:
            raise HTTPException(400, BAD_MEDIA) from None
        sf.write(d / "audio.wav", a44, dub.SR, subtype="PCM_16")
        tools = dub_engine.installed()
        separated = False
        if separate and tools:
            dub_engine.separate(d / "audio.wav", d / "speech.wav", d / "rest.wav", job)
            separated = True
        speech = sf.read(d / ("speech.wav" if separated else "audio.wav"), dtype="float32")[0].mean(1)
        who = [0] * len(rows)
        embs = [None] * len(rows)
        if tools:
            job.update(current="מזהה את הדוברים…", done=0)
            sf.write(d / "speech16.wav", resample_poly(speech, 160, 441).astype(np.float32), 16000)
            embs = dub_engine.embed(d / "speech16.wav", [(c["start"], c["end"]) for c in rows], job)
            who = dub.cluster_speakers(embs, n_speakers=max(0, min(int(speakers), 12)),
                                       seconds=[c["end"] - c["start"] for c in rows])
        spk_list = []
        for k in sorted(set(who)):
            pick = dub.pick_sample(rows, who, k, embs) if tools else []
            if not pick:
                pick = [i for i, w in enumerate(who) if w == k][:6]
            clip = [speech[int(rows[i]["start"] * dub.SR):int(rows[i]["end"] * dub.SR)] for i in pick]
            gap = np.zeros(int(0.25 * dub.SR), np.float32)
            sample = np.concatenate([x for c in clip for x in (c, gap)]) if clip else gap
            sf.write(d / "speakers" / f"{k}.wav", sample, dub.SR, subtype="PCM_16")
            secs = sum(c["end"] - c["start"] for c, w in zip(rows, who, strict=True) if w == k)
            spk_list.append({"id": k, "name": f"דובר {k + 1}", "seconds": round(secs, 1), "lines": who.count(k),
                             "text": " ".join(HEB_MARKS.sub("", rows[i]["text"]).replace("\n", " ") for i in pick)})
        meta = {"sid": sid, "title": title, "media": src.name, "separated": separated, "tools": tools,
                "cues": rows, "who": who, "speakers": spk_list, "has_video": bool(dub_has_video(src))}
        dub_save(d, meta)
        job.update(result=meta, current=f"נמצאו {len(spk_list)} דוברים", done=job.get("total", 1))

    return {"job": run_job({"kind": "dub-analyze", "current": "מעלה את הסרט…"}, work)}


def dub_has_video(path: Path) -> bool:
    with contextlib.suppress(Exception), av.open(str(path)) as c:
        return bool(c.streams.video)
    return False


@app.get("/api/dub/sample/{sid}/{k}")
def dub_sample(sid: str, k: int):
    d, _ = dub_session(sid)
    p = d / "speakers" / f"{int(k)}.wav"
    if not p.exists():
        raise HTTPException(404, "אין דגימה")
    return FileResponse(p, media_type="audio/wav")


@app.post("/api/dub/clone")
def dub_clone(sid: str = Form(...), speaker: int = Form(...), name: str = Form(...), consent: bool = Form(False)):
    if not consent:
        raise HTTPException(400, "שכפול קול של שחקן מותר רק בהסכמתו או עם זכויות על הסרט. סמן שיש לך הסכמה")
    d, meta = dub_session(sid)
    spk = next((s for s in meta["speakers"] if s["id"] == int(speaker)), None)
    if not spk:
        raise HTTPException(404, "הדובר לא נמצא")
    s44 = sf.read(d / "speakers" / f"{int(speaker)}.wav", dtype="float32")[0]
    return clone_from_samples(name.strip() or spk["name"], s44, spk.get("text", ""), source=f"שכפול מהסרט {meta['title']}")


DIRECTIONS_PROMPT = """You are a dubbing director. Below are numbered lines of Hebrew film dialogue, with the speaker.
Add stage directions in square brackets where they truly help the actor: at most one or two per line, many lines need none.
Use ONLY these tags, exactly as written: {tags}.
A style tag goes at the start of the line ([לחישה] ...), an event tag where it happens (... [צחוק] ...).
Do not change, add, translate or remove any word of the dialogue. Keep line breaks out.
Return exactly {n} lines, one per input line, as: <number>|<the line with tags>

{lines}"""


@app.post("/api/dub/directions")
def dub_directions(cues: str = Form(...), names: str = Form("{}")):
    rows = cues_from(cues)
    try:
        who = {int(k): v for k, v in json.loads(names).items()}
        spk = [int(c.get("speaker", 0)) for c in json.loads(cues)]
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(400, "נתונים לא תקינים") from None
    ask, model = subs_llm()
    tags = [n for n in story.STYLES if n != "רגיל"] + [n for n in story.EVENTS if not n.startswith("הפסקה")]
    words = lambda t: story.TAG_RE.sub(" ", HEB_MARKS.sub("", t)).split()  # noqa: E731

    def work(job):
        out = [c["text"] for c in rows]
        job.update(total=len(rows), current=f"מוסיף הוראות בימוי ב־{model}…")
        for at in range(0, len(rows), 30):
            part = list(range(at, min(len(rows), at + 30)))
            lines = "\n".join(f"{j + 1}|{who.get(spk[i], f'דובר {spk[i] + 1}')}: {rows[i]['text'].replace(chr(10), ' ')}"
                              for j, i in enumerate(part))
            got = subs.parse_numbered(ask(DIRECTIONS_PROMPT.format(tags=", ".join(tags), n=len(part), lines=lines)), len(part))
            for j, i in enumerate(part):
                if not got:
                    break
                line = got[j].split(":", 1)[1].strip() if ":" in got[j].split("[")[0] else got[j].strip()
                bad = [t for t in story.TAG_RE.findall(line) if t.strip() not in tags]
                if not bad and words(line) == words(rows[i]["text"]):  # only directions were added
                    out[i] = line
            job.update(done=part[-1] + 1, current=f"הוראות בימוי… {part[-1] + 1} מתוך {len(rows)}")
        job.update(texts=out)

    return {"job": run_job({"kind": "dub-directions"}, work)}


@app.post("/api/dub/render")
def dub_render(sid: str = Form(...), cues: str = Form(...), cast: str = Form("{}"), engine: str = Form("auto"),
               bed: str = Form("separated"), original_db: float = Form(-16.0), max_rate: float = Form(1.3)):
    d, meta = dub_session(sid)
    rows = cues_from(cues)
    try:
        spk = [int(c.get("speaker", 0)) for c in json.loads(cues)]
        voices = {int(k): v for k, v in json.loads(cast).items() if v}
    except (ValueError, TypeError, AttributeError):
        raise HTTPException(400, "נתונים לא תקינים") from None
    known = {c["id"] for c in characters()}
    missing = sorted({s for s in spk if voices.get(s) not in known})
    if missing:
        names = {s["id"]: s["name"] for s in meta["speakers"]}
        raise HTTPException(400, "בחר קול לכל דובר: " + ", ".join(names.get(m, f"דובר {m + 1}") for m in missing))
    title = meta["title"]
    folder = new_folder(title, "דיבוב")

    def work(job):
        folder.mkdir(parents=True)
        use_sep = bed == "separated" and meta["separated"]
        bed_audio = sf.read(d / ("rest.wav" if use_sep else "audio.wav"), dtype="float32")[0]
        speech_file = d / ("speech.wav" if meta["separated"] else "audio.wav")  # read a line at a time: films are long
        gain = 1.0 if use_sep else 10 ** (max(-60.0, min(0.0, original_db)) / 20)
        placed, srt, script, fast = [], [], [f"# {title}"], 0
        names = {s["id"]: s["name"] for s in meta["speakers"]}
        job.update(total=len(rows), done=0)
        for i, c in enumerate(rows):
            who = names.get(spk[i], f"דובר {spk[i] + 1}").replace(":", " ")
            text = " ".join(c["text"].split())
            script.append(f"@{who}: {text}")
            lines, _, _ = story.parse(f"@{who}: {text}")
            if not lines:
                job["done"] = i + 1
                continue
            job["current"] = f"{who}: {lines[0].text[:40]}"
            y, sr = render_line(lines[0], voices[spk[i]], 1.0, engine)
            if sr != dub.SR:
                y = resample_poly(y, dub.SR, sr).astype(np.float32)
            orig = sf.read(speech_file, start=int(c["start"] * dub.SR), stop=int(c["end"] * dub.SR), dtype="float32",
                           always_2d=True)[0].mean(1)
            if dub.rms(orig) > 1e-4 and dub.rms(y) > 1e-4:  # as loud as the actor was at that moment
                y = y * float(np.clip(dub.rms(orig) / dub.rms(y), 0.35, 3.0))
            nxt = rows[i + 1]["start"] if i + 1 < len(rows) else c["end"] + 2.0
            y, rate = dub.fit(y, max(c["end"] - c["start"], nxt - c["start"] - 0.06), dub.SR, max(1.0, min(max_rate, 1.6)))
            fast += rate > 1.01
            placed.append((c["start"], y))
            end = c["start"] + len(y) / dub.SR
            srt.append(f"{len(srt) + 1}\n{srt_time(c['start'])} --> {srt_time(end)}\n{who}: {lines[0].text}\n")
            job["done"] = i + 1
        job["current"] = "מערבב את הדיבוב עם המוזיקה והאפקטים…"
        length = max(len(bed_audio), max((int(a * dub.SR) + len(y) for a, y in placed), default=0))
        mixd = dub.mix(length, placed, bed_audio, gain)
        safe = safe_name(title, "סרט")
        write_mp3(folder / f"{safe} - פס קול מדובב.mp3", mixd, dub.SR, title=f"{title} (מדובב)")
        (folder / f"{safe} - כתוביות דיבוב.srt").write_text("\n".join(srt), encoding="utf-8")
        cast_txt = "\n".join(f"{names.get(k, k)}: {v}" for k, v in voices.items())
        (folder / "תסריט הדיבוב.txt").write_text(f"ליהוק:\n{cast_txt}\n\n" + "\n".join(script) + "\n", encoding="utf-8")
        video = ""
        if meta.get("has_video"):
            job["current"] = "בונה את הסרט עם פס הקול החדש…"
            try:
                dub.mux_video(d / meta["media"], mixd, folder / f"{safe} - מדובב.mp4")
                video = str(folder / f"{safe} - מדובב.mp4")
            except Exception as ex:  # the sound track is still there
                job["warning"] = f"לא הצלחתי לבנות את קובץ הווידאו ({type(ex).__name__}). פס הקול נשמר"
        job.update(audio=str(folder / f"{safe} - פס קול מדובב.mp3"), video=video, sped_up=int(fast),
                   current="הדיבוב מוכן")

    return {"job": run_job({"kind": "dub-render", "folder": str(folder)}, work)}


def main(port: int = 8765):
    apply_threads()
    clean_tmp()
    paths.SERVER_FILE.write_text(json.dumps({"port": port, "pid": os.getpid(), "version": cfg.VERSION}))
    try:
        uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning")
    finally:
        with contextlib.suppress(OSError):
            if json.loads(paths.SERVER_FILE.read_text()).get("pid") == os.getpid():
                paths.SERVER_FILE.unlink()


if __name__ == "__main__":
    main()
