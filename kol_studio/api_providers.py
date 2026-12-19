"""Cloud voice services, used through the user's own API keys.

A "connection" is one saved key for one kind of work:
    {"id", "kind": "tts" | "sfx" | "asr", "provider", "name", "key", "model", "voice", "base_url"}
It shows up next to the local engines: a reading voice (engine id "api:<id>"), a sound-effect engine,
or the transcription engine. Text, and for cloning the character's reference recording, is sent to the
provider the user picked; nothing else leaves the computer.
"""
from __future__ import annotations

import io
import uuid
from urllib.parse import quote
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import requests
import soundfile as sf

TIMEOUT = 180

KIND_NAMES = {"tts": "הקראה", "sfx": "אפקטים קוליים", "asr": "תמלול"}

# What each provider offers, per kind. "models": suggestions (the field accepts any name).
PROVIDERS = {
    "fish": {
        "name": "Fish Audio", "base_url": "https://api.fish.audio", "keys_url": "https://fish.audio/app/api-keys",
        "kinds": {
            "tts": {"models": ["s3-pro", "s3-pro-free", "drama-3", "s2.1-pro", "s2-pro"],
                    "voice_hint": "מזהה קול מ־fish.audio (לא חובה). ריק: משכפל את הקול של הדמות מההקלטה שלה",
                    "tags": True},
            "asr": {"models": ["transcribe-2-pro", "transcribe-1-pro"]},
        },
    },
    "elevenlabs": {
        "name": "ElevenLabs", "base_url": "https://api.elevenlabs.io", "keys_url": "https://elevenlabs.io/app/settings/api-keys",
        "kinds": {
            "tts": {"models": ["eleven_v3", "eleven_multilingual_v2", "eleven_flash_v2_5"],
                    "voice_hint": "מזהה קול (voice_id) מהספרייה של ElevenLabs. חובה",
                    "voice_default": "JBFqnCBsd6RMkjVDRZzb", "tags": True},
            "sfx": {"models": ["eleven_text_to_sound_v2"], "max_seconds": 30},
            "asr": {"models": ["scribe_v1", "scribe_v1_experimental"]},
        },
    },
    "openai": {
        "name": "תואם OpenAI", "base_url": "https://api.openai.com/v1", "keys_url": "https://platform.openai.com/api-keys",
        "kinds": {
            "tts": {"models": ["gpt-4o-mini-tts", "tts-1-hd", "tts-1"],
                    "voice_hint": "שם הקול (למשל alloy, nova, shimmer)", "voice_default": "alloy"},
            "asr": {"models": ["whisper-1", "gpt-4o-transcribe", "gpt-4o-mini-transcribe"]},
        },
    },
}


class ApiError(RuntimeError):
    """A message for the user, in Hebrew."""


def catalogue() -> dict:
    return {"providers": PROVIDERS, "kinds": KIND_NAMES}


def validate(conn: dict) -> dict:
    """A clean connection from the form, or ApiError."""
    p = PROVIDERS.get(conn.get("provider", ""))
    if not p:
        raise ApiError("ספק לא מוכר")
    kind = conn.get("kind", "")
    if kind not in p["kinds"]:
        raise ApiError(f"{p['name']} לא מציע {KIND_NAMES.get(kind, kind)}")
    k = p["kinds"][kind]
    out = {
        "id": conn.get("id") or uuid.uuid4().hex[:8],
        "kind": kind, "provider": conn["provider"],
        "name": (conn.get("name") or "").strip()[:40] or f"{p['name']} · {KIND_NAMES[kind]}",
        "key": (conn.get("key") or "").strip(),
        "model": (conn.get("model") or "").strip() or k["models"][0],
        "voice": (conn.get("voice") or "").strip() or k.get("voice_default", ""),
        "base_url": ((conn.get("base_url") or "").strip() or p["base_url"]).rstrip("/"),
    }
    if not out["key"]:
        raise ApiError("חסר מפתח API")
    if not out["base_url"].startswith(("https://", "http://127.0.0.1", "http://localhost")):
        raise ApiError("כתובת השרת צריכה להתחיל ב־https://")
    return out


def public(conn: dict) -> dict:
    key = conn.get("key", "")
    return {**conn, "key": ("••••" + key[-4:]) if key else ""}


def label(conn: dict) -> str:
    return conn.get("name") or PROVIDERS[conn["provider"]]["name"]


def supports_tags(conn: dict) -> bool:
    return bool(PROVIDERS[conn["provider"]]["kinds"].get(conn["kind"], {}).get("tags"))


# ---------- HTTP ----------

def _headers(conn: dict, extra: dict | None = None) -> dict:
    h = {"xi-api-key": conn["key"]} if conn["provider"] == "elevenlabs" else {"Authorization": f"Bearer {conn['key']}"}
    return {**h, **(extra or {})}


def _check(r: requests.Response, conn: dict) -> requests.Response:
    if r.ok:
        return r
    name = PROVIDERS[conn["provider"]]["name"]
    try:
        j = r.json()
        detail = j.get("detail") or j.get("message") or j.get("error") or j
        if isinstance(detail, dict):
            detail = detail.get("message") or detail.get("status") or str(detail)
    except ValueError:
        detail = r.text[:200]
    if r.status_code == 401:
        raise ApiError(f"{name}: המפתח לא תקין או בוטל")
    if r.status_code == 402:
        raise ApiError(f"{name}: נגמר הקרדיט בחשבון")
    if r.status_code == 429:
        raise ApiError(f"{name}: יותר מדי בקשות או שנגמרה המכסה. נסה שוב בעוד רגע")
    raise ApiError(f"{name} החזיר שגיאה {r.status_code}: {str(detail)[:300]}")


def _post(conn: dict, url: str, **kw) -> requests.Response:
    try:
        return _check(requests.post(url, timeout=TIMEOUT, **kw), conn)
    except requests.RequestException as ex:
        raise ApiError(f"אין חיבור ל־{PROVIDERS[conn['provider']]['name']}: {ex}") from ex


def _get(conn: dict, url: str, **kw) -> requests.Response:
    try:
        return _check(requests.get(url, timeout=30, **kw), conn)
    except requests.RequestException as ex:
        raise ApiError(f"אין חיבור ל־{PROVIDERS[conn['provider']]['name']}: {ex}") from ex


def decode(data: bytes) -> tuple[np.ndarray, int]:
    """WAV / MP3 / OGG bytes -> mono float32 samples."""
    try:
        samples, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        return samples.mean(axis=1), sr
    except Exception:  # noqa: BLE001 — fall back to FFmpeg for formats libsndfile lacks
        import av

        with av.open(io.BytesIO(data)) as box:
            stream = box.streams.audio[0]
            sr = stream.rate
            res = av.AudioResampler(format="flt", layout="mono", rate=sr)
            chunks = [f.to_ndarray().reshape(-1) for frame in box.decode(stream) for f in res.resample(frame)]
        if not chunks:
            raise ApiError("השירות החזיר קובץ שמע ריק") from None
        return np.concatenate(chunks).astype(np.float32), sr


# ---------- test ----------

def test(conn: dict) -> str:
    """A cheap call that proves the key works. Returns a short Hebrew status (balance when known)."""
    b = conn["base_url"]
    if conn["provider"] == "fish":
        j = _get(conn, f"{b}/wallet/self/api-credit", headers=_headers(conn)).json()
        return f"מחובר ✓ · יתרה: {j.get('credit', '?')}$"
    if conn["provider"] == "elevenlabs":
        j = _get(conn, f"{b}/v1/user/subscription", headers=_headers(conn)).json()
        left = (j.get("character_limit") or 0) - (j.get("character_count") or 0)
        return f"מחובר ✓ · מסלול {j.get('tier', '?')} · נשארו {left:,} תווים"
    _get(conn, f"{b}/models", headers=_headers(conn))
    return "מחובר ✓"


# ---------- reading (TTS) ----------

def speak(conn: dict, text: str, ref: tuple[Path, str] | None = None) -> tuple[np.ndarray, int]:
    """Text -> (samples, sr). For Fish without a fixed voice, `ref` (recording, its text) clones the character."""
    b, p = conn["base_url"], conn["provider"]
    if p == "fish":
        import msgpack  # inline reference audio is accepted only as MessagePack

        body = {"text": text, "format": "wav", "sample_rate": 44100, "latency": "balanced", "normalize": True}
        if conn.get("voice"):
            body["reference_id"] = conn["voice"]
        elif ref:
            body["references"] = [{"audio": Path(ref[0]).read_bytes(), "text": ref[1]}]
        r = _post(conn, f"{b}/v1/tts", data=msgpack.packb(body),
                  headers=_headers(conn, {"model": conn["model"], "Content-Type": "application/msgpack"}))
        return decode(r.content)
    if p == "elevenlabs":
        if not conn.get("voice"):
            raise ApiError("ב־ElevenLabs צריך לבחור מזהה קול (voice_id) בהגדרות החיבור")
        r = _post(conn, f"{b}/v1/text-to-speech/{quote(conn['voice'], safe='')}", params={"output_format": "mp3_44100_128"},
                  json={"text": text, "model_id": conn["model"]}, headers=_headers(conn))
        return decode(r.content)
    r = _post(conn, f"{b}/audio/speech", headers=_headers(conn),
              json={"model": conn["model"], "input": text, "voice": conn.get("voice") or "alloy", "response_format": "wav"})
    return decode(r.content)


# ---------- sound effects ----------

def sound(conn: dict, prompt: str, seconds: float) -> tuple[np.ndarray, int]:
    if conn["provider"] != "elevenlabs":
        raise ApiError("הספק הזה לא מייצר אפקטים קוליים")
    seconds = max(0.5, min(float(seconds), 30.0))
    r = _post(conn, f"{conn['base_url']}/v1/sound-generation", headers=_headers(conn),
              params={"output_format": "mp3_44100_128"},
              json={"text": prompt, "duration_seconds": seconds, "prompt_influence": 0.4, "model_id": conn["model"]})
    return decode(r.content)


# ---------- transcription ----------

@dataclass
class Segment:
    start: float
    end: float
    text: str


def transcribe(conn: dict, audio_path: str | Path, language: str = "he") -> tuple[list[Segment], float]:
    """Audio file -> (segments with times, duration in seconds). language "" lets the service detect it."""
    b, p, path = conn["base_url"], conn["provider"], Path(audio_path)
    data = path.read_bytes()
    if p == "fish":
        r = _post(conn, f"{b}/v1/asr", headers=_headers(conn, {"model": conn["model"]}),
                  files={"audio": (path.name, data)},
                  data={**({"language": language} if language else {}), "ignore_timestamps": "false"})
        j = r.json()
        segs = [Segment(float(s["start"]), float(s["end"]), s["text"]) for s in j.get("segments") or []]
        dur = float(j.get("duration") or 0)
        return segs or [Segment(0.0, dur, j.get("text", ""))], dur
    if p == "elevenlabs":
        r = _post(conn, f"{b}/v1/speech-to-text", headers=_headers(conn), files={"file": (path.name, data)},
                  data={"model_id": conn["model"],
                        **({"language_code": "heb" if language == "he" else language} if language else {})})
        return _words_to_segments(r.json().get("words") or [], r.json().get("text", ""))
    form = {"model": conn["model"], **({"language": language} if language else {}), "response_format": "verbose_json"}
    try:
        j = _post(conn, f"{b}/audio/transcriptions", headers=_headers(conn), files={"file": (path.name, data)},
                  data=form).json()
    except ApiError as ex:  # the gpt-4o transcribe models only answer plain json (no times)
        if "400" not in str(ex):
            raise
        j = _post(conn, f"{b}/audio/transcriptions", headers=_headers(conn), files={"file": (path.name, data)},
                  data={**form, "response_format": "json"}).json()
    dur = float(j.get("duration") or 0)
    segs = [Segment(float(s["start"]), float(s["end"]), s["text"]) for s in j.get("segments") or []]
    return segs or [Segment(0.0, dur, j.get("text", ""))], dur


def _words_to_segments(words: list, text: str, gap: float = 0.8, longest: float = 8.0):
    """ElevenLabs answers word by word: group them into subtitle-sized lines."""
    segs, cur = [], []
    for w in words:
        if w.get("type") not in (None, "word", "spacing"):
            continue
        if w.get("type") == "word" and cur and (float(w["start"]) - float(cur[-1]["end"]) > gap
                                               or float(w["end"]) - float(cur[0]["start"]) > longest):
            segs.append(cur)
            cur = []
        if w.get("type") == "word" or cur:
            cur.append(w)
    if cur:
        segs.append(cur)
    out = [Segment(float(s[0]["start"]), float(s[-1]["end"]), "".join(x["text"] for x in s).strip()) for s in segs]
    dur = out[-1].end if out else 0.0
    return out or [Segment(0.0, 0.0, text)], dur
