"""Subtitles for films: cut a timed transcript into readable cues, translate them, write SRT / VTT.

Cue rules follow common subtitle practice: at most 2 lines of ~42 characters, 1–7 seconds on screen,
a new cue at a pause in speech or at the end of a sentence.
"""
from __future__ import annotations

import re
from collections.abc import Callable

# code -> (Hebrew name, English name). Whisper's codes; the English name goes into translation prompts.
LANGUAGES = {
    "he": ("עברית", "Hebrew"), "en": ("אנגלית", "English"), "ar": ("ערבית", "Arabic"), "ru": ("רוסית", "Russian"),
    "fr": ("צרפתית", "French"), "es": ("ספרדית", "Spanish"), "de": ("גרמנית", "German"), "it": ("איטלקית", "Italian"),
    "pt": ("פורטוגזית", "Portuguese"), "nl": ("הולנדית", "Dutch"), "pl": ("פולנית", "Polish"),
    "uk": ("אוקראינית", "Ukrainian"), "ro": ("רומנית", "Romanian"), "hu": ("הונגרית", "Hungarian"),
    "cs": ("צ'כית", "Czech"), "el": ("יוונית", "Greek"), "tr": ("טורקית", "Turkish"), "fa": ("פרסית", "Persian"),
    "am": ("אמהרית", "Amharic"), "yi": ("יידיש", "Yiddish"), "zh": ("סינית", "Chinese"), "ja": ("יפנית", "Japanese"),
    "ko": ("קוריאנית", "Korean"), "hi": ("הינדי", "Hindi"), "th": ("תאית", "Thai"), "vi": ("וייטנאמית", "Vietnamese"),
    "id": ("אינדונזית", "Indonesian"), "sv": ("שוודית", "Swedish"), "da": ("דנית", "Danish"), "no": ("נורווגית", "Norwegian"),
    "fi": ("פינית", "Finnish"),
}
RTL = {"he", "ar", "fa", "yi", "ur"}
CJK = {"zh", "ja", "ko", "th"}  # no spaces between words: shorter lines, characters joined without spaces

SENTENCE_END = re.compile(r"[.!?…。！？]$")


def lang_name(code: str, english: bool = False) -> str:
    names = LANGUAGES.get(code)
    return (names[1] if english else names[0]) if names else code


def wrap(text: str, max_chars: int = 42, max_lines: int = 2) -> str:
    """Break a cue's text into balanced lines (the top line a little shorter is fine)."""
    text = " ".join(text.split())
    if len(text) <= max_chars or max_lines < 2:
        return text
    words = text.split(" ")
    if len(words) == 1:
        return text
    best, best_score = text, None
    for i in range(1, len(words)):  # one break, as balanced as possible, within the limit
        a, b = " ".join(words[:i]), " ".join(words[i:])
        over = max(0, len(a) - max_chars) + max(0, len(b) - max_chars)
        score = (over, abs(len(a) - len(b)))
        if best_score is None or score < best_score:
            best, best_score = f"{a}\n{b}", score
    return best


def make_cues(words: list[tuple[float, float, str]], max_chars: int = 42, max_lines: int = 2,
              max_dur: float = 7.0, min_dur: float = 1.0, gap: float = 0.6, joiner: str = " ") -> list[dict]:
    """Timed words -> cues [{start, end, text}]. A cue closes at a pause, a sentence end, or when it is full."""
    cues, cur = [], []

    def fits(text: str) -> bool:
        lines = wrap(text, max_chars, max_lines).split("\n")
        return len(lines) <= max_lines and all(len(x) <= max_chars for x in lines)

    def close():
        if not cur:
            return
        text = joiner.join(w[2].strip() for w in cur).strip()
        if text:
            cues.append({"start": cur[0][0], "end": cur[-1][1], "text": text})
        cur.clear()

    for w in words:
        t = w[2].strip()
        if not t:
            continue
        if cur:
            text = joiner.join(x[2].strip() for x in cur) + joiner + t
            if (w[0] - cur[-1][1] > gap or not fits(text) or w[1] - cur[0][0] > max_dur
                    or (SENTENCE_END.search(cur[-1][2].strip()) and cur[-1][1] - cur[0][0] >= min_dur)):
                close()
        cur.append((float(w[0]), float(w[1]), t))
    close()
    for i, c in enumerate(cues):  # short cues stay a little longer, without running into the next one
        nxt = cues[i + 1]["start"] if i + 1 < len(cues) else c["end"] + min_dur
        if c["end"] - c["start"] < min_dur:
            c["end"] = min(c["start"] + min_dur, max(c["end"], nxt - 0.05))
        c["text"] = wrap(c["text"], max_chars, max_lines)
    return cues


def segments_to_words(segments) -> list[tuple[float, float, str]]:
    """faster-whisper segments (with or without word timestamps) -> timed words. Without word times,
    a segment's time is shared out by the length of each word."""
    out = []
    for s in segments:
        ws = getattr(s, "words", None)
        if ws:
            out += [(w.start, w.end, w.word) for w in ws]
            continue
        parts = s.text.split()
        if not parts:
            continue
        total, t = sum(len(p) for p in parts), s.start
        for p in parts:
            d = (s.end - s.start) * len(p) / total
            out.append((t, t + d, p))
            t += d
    return out


# ---------- formats ----------

def _ts(x: float, sep: str) -> str:
    ms = max(0, int(round(x * 1000)))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02}{sep}{ms:03}"


def _rtl_line(line: str) -> str:
    # players lay out SRT lines left-to-right: an embedding mark keeps the punctuation at the right end
    return f"\u202b{line}\u202c"


def to_srt(cues: list[dict], rtl: bool = False) -> str:
    blocks = []
    for i, c in enumerate(cues, 1):
        lines = [(_rtl_line(x) if rtl else x) for x in c["text"].split("\n")]
        blocks.append(f"{i}\n{_ts(c['start'], ',')} --> {_ts(c['end'], ',')}\n" + "\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def to_vtt(cues: list[dict], rtl: bool = False) -> str:
    out = ["WEBVTT", ""]
    for c in cues:
        lines = [(_rtl_line(x) if rtl else x) for x in c["text"].split("\n")]
        out += [f"{_ts(c['start'], '.')} --> {_ts(c['end'], '.')}", *lines, ""]
    return "\n".join(out)


# ---------- translation ----------

PROMPT = """Translate these film subtitles{src} into {dst}.
Keep the meaning, tone and register of spoken dialogue; keep names. Keep each subtitle short enough to read.
Return exactly {n} lines, one per subtitle, in the same order, each as: <number>|<translation>
No notes, no extra lines.

{lines}"""

LINE = re.compile(r"^\s*(\d+)\s*[|:.)\-]\s*(.*)$")


def parse_numbered(reply: str, n: int) -> list[str] | None:
    got = {}
    for raw in reply.splitlines():
        m = LINE.match(raw)
        if m and 1 <= int(m.group(1)) <= n:
            got[int(m.group(1))] = m.group(2).strip()
    return [got[i] for i in range(1, n + 1)] if len(got) == n and all(got.values()) else None


def translate_cues(cues: list[dict], target: str, llm: Callable[[str], str], source: str = "",
                   batch: int = 25, progress: Callable[[int, int], None] | None = None) -> list[dict]:
    """Same timing, translated text. `llm(prompt) -> reply`. A batch whose answer does not line up is
    retried one subtitle at a time, so a cue is never shifted onto the wrong time."""
    dst = lang_name(target, english=True)
    src = f" from {lang_name(source, english=True)}" if source and source != "auto" else ""
    out = []
    for at in range(0, len(cues), batch):
        part = cues[at:at + batch]
        lines = "\n".join(f"{i}|{c['text'].replace(chr(10), ' ')}" for i, c in enumerate(part, 1))
        texts = parse_numbered(llm(PROMPT.format(src=src, dst=dst, n=len(part), lines=lines)), len(part))
        if texts is None:
            texts = []
            for c in part:
                one = parse_numbered(llm(PROMPT.format(src=src, dst=dst, n=1, lines="1|" + c["text"].replace("\n", " "))), 1)
                texts.append(one[0] if one else c["text"])
        joiner = "" if target in CJK else " "
        for c, t in zip(part, texts, strict=True):
            out.append({**c, "text": wrap(t, 16 if joiner == "" else 42)})
        if progress:
            progress(min(at + batch, len(cues)), len(cues))
    return out


# ---------- reading subtitle files (ready-made or downloaded) ----------

_TIME = re.compile(r"(\d+):(\d{1,2}):(\d{1,2})[,.](\d{1,3})")
_TAGS = re.compile(r"</?[a-zA-Z][^>]*>|\{\\[^}]*\}")
_MARKS = re.compile("[\u202a-\u202e\u200e\u200f\ufeff]")


def decode_text(data: bytes, lang: str = "") -> str:
    """UTF-8 (with or without BOM / UTF-16), else the old Windows code page of that language."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    legacy = {"he": "cp1255", "ar": "cp1256", "ru": "cp1251", "uk": "cp1251", "bg": "cp1251", "el": "cp1253",
              "tr": "cp1254", "pl": "cp1250", "cs": "cp1250", "hu": "cp1250", "ro": "cp1250"}.get(lang[:2], "")
    for enc in ([legacy] if legacy else []) + ["cp1255", "cp1252"]:
        try:
            text = data.decode(enc)
        except UnicodeDecodeError:
            continue
        if enc != "cp1255" or lang[:2] == "he" or re.search("[א-ת]{3}", text):
            return text
    return data.decode("latin-1")


def _secs(m: re.Match) -> float:
    h, mi, s, ms = m.groups()
    return int(h) * 3600 + int(mi) * 60 + int(s) + int(ms.ljust(3, "0")) / 1000


_SHORT = re.compile(r"(\d+):(\d{1,2})[,.](\d{1,3})")


def _span(line: str) -> tuple[float, float] | None:
    """'00:01:02,500 --> 00:01:04,000' (or WebVTT's short 01:02.500) -> seconds."""
    parts = line.split("-->")
    if len(parts) != 2:
        return None
    out = []
    for p in parts:
        m = _TIME.search(p)
        if m:
            out.append(_secs(m))
            continue
        m = _SHORT.search(p)
        if not m:
            return None
        out.append(int(m[1]) * 60 + int(m[2]) + int(m[3].ljust(3, "0")) / 1000)
    return out[0], out[1]


def parse_srt(text: str) -> list[dict]:
    """SRT or WebVTT text -> cues {start, end, text}; formatting tags and direction marks removed."""
    cues = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        lines = block.strip("\n").split("\n")
        at = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if at is None:
            continue
        span = _span(lines[at])
        if not span:
            continue
        start, end = span
        body = "\n".join(_MARKS.sub("", _TAGS.sub("", ln)).strip() for ln in lines[at + 1:]).strip()
        if body and end > start:
            cues.append({"start": round(start, 3), "end": round(end, 3), "text": body})
    cues.sort(key=lambda c: c["start"])
    return cues


def shift(cues: list[dict], seconds: float) -> list[dict]:
    """Move every cue by the same amount (a copy of the film that starts earlier or later); none below 0."""
    out = []
    for c in cues:
        s, e = c["start"] + seconds, c["end"] + seconds
        if e <= 0:
            continue
        out.append({**c, "start": round(max(0.0, s), 3), "end": round(e, 3)})
    return out


def movie_hash(path) -> str:
    """The OpenSubtitles hash: file size plus the 64-bit little-endian sums of the first and last 64 KB."""
    import os
    import struct
    size = os.path.getsize(path)
    if size < 131072:
        return ""
    h = size
    with open(path, "rb") as f:
        for pos in (0, size - 65536):
            f.seek(pos)
            for (v,) in struct.iter_unpack("<Q", f.read(65536)):
                h = (h + v) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"
