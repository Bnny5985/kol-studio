"""Film subtitles: languages, SRT files, and translating subtitle lines into Hebrew with the user's language model.

Translation goes through the language model chosen in Settings (LM Studio / Ollama locally, or a cloud service).
Lines are sent in numbered batches with a few earlier lines as context, so names and tone stay consistent, and
every answer is matched back to its line by number. A line the model skipped is asked again on its own.
"""
import re
from collections.abc import Callable

# Whisper language codes offered in the transcription screen ("auto" = detect from the audio)
LANGS = {
    "auto": "זיהוי אוטומטי", "he": "עברית", "en": "אנגלית", "fr": "צרפתית", "ar": "ערבית", "ru": "רוסית",
    "es": "ספרדית", "de": "גרמנית", "it": "איטלקית", "pt": "פורטוגזית", "yi": "יידיש", "pl": "פולנית",
    "ro": "רומנית", "hu": "הונגרית", "fa": "פרסית", "tr": "טורקית", "el": "יוונית", "nl": "הולנדית",
    "sv": "שוודית", "da": "דנית", "ja": "יפנית", "ko": "קוריאנית", "zh": "סינית", "hi": "הינדית", "uk": "אוקראינית",
}
ENGLISH_NAMES = {
    "he": "Hebrew", "en": "English", "fr": "French", "ar": "Arabic", "ru": "Russian", "es": "Spanish", "de": "German",
    "it": "Italian", "pt": "Portuguese", "yi": "Yiddish", "pl": "Polish", "ro": "Romanian", "hu": "Hungarian",
    "fa": "Persian", "tr": "Turkish", "el": "Greek", "nl": "Dutch", "sv": "Swedish", "da": "Danish", "ja": "Japanese",
    "ko": "Korean", "zh": "Chinese", "hi": "Hindi", "uk": "Ukrainian",
}

BATCH = 25  # subtitle lines per request: small enough for a 7B local model, big enough for context
CONTEXT = 3  # earlier lines sent along (already translated) so the dialogue reads as one scene


def srt_time(x: float) -> str:
    ms = round(max(0.0, x) * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(rows: list[dict], key: str = "text") -> str:
    """rows: [{"start", "end", "text", "he"?}]. key "both" puts the original above the Hebrew."""
    out = []
    for i, r in enumerate(rows, 1):
        if key == "both":
            he = r.get("he", "")  # ends with RLM, so players keep its final punctuation on the left
            body = "\n".join(t for t in (r.get("text", ""), he and he + "\u200f") if t)
        else:
            body = r.get(key) or ""
        out.append(f"{i}\n{srt_time(r['start'])} --> {srt_time(r['end'])}\n{body}\n")
    return "\n".join(out)


def _prompt(lines: list[str], first: int, context: list[tuple[str, str]], lang: str) -> str:
    src = ENGLISH_NAMES.get(lang, "the original language")
    ctx = ""
    if context:
        ctx = ("Earlier lines of the same scene, for context only (do not repeat them):\n"
               + "\n".join(f"- {o}  =>  {h}" for o, h in context) + "\n\n")
    numbered = "\n".join(f"{first + i}| {t}" for i, t in enumerate(lines))
    return ("You translate film subtitles into natural, fluent modern Hebrew for an Israeli viewer. "
            f"The source language is {src}. Keep each line short like a subtitle, keep names as they sound, "
            "and keep the speaker's tone (slang stays slang). Translate every numbered line on its own and keep "
            "its number. Answer ONLY with the lines in the form `number| Hebrew translation`, one per line, "
            "with no notes.\n\n" + ctx + numbered)


_LINE = re.compile(r"^\s*[-•*]*\s*(\d+)\s*\**\s*[|.:)\-–]\s*(.*?)\s*$")


def parse_numbered(answer: str) -> dict[int, str]:
    """`12| שלום` lines -> {12: "שלום"}. Tolerates bullets, bold and other separators small models use."""
    got = {}
    for line in answer.splitlines():
        m = _LINE.match(line.replace("\u200f", "").replace("\u200e", ""))
        if m and m.group(2).strip("* "):
            got[int(m.group(1))] = m.group(2).strip("* ").strip()
    return got


def translate(rows: list[dict], lang: str, chat: Callable[[str, int], str],
              on_progress: Callable[[int, int], None] | None = None, should_stop: Callable[[], bool] | None = None):
    """Fill rows[i]["he"] in place. chat(prompt, max_tokens) -> answer text. Returns the number of lines left empty."""
    total = len(rows)
    for start in range(0, total, BATCH):
        if should_stop and should_stop():
            break
        chunk = rows[start:start + BATCH]
        lines = [r["text"] for r in chunk]
        context = [(r["text"], r.get("he", "")) for r in rows[max(0, start - CONTEXT):start] if r.get("he")]
        got = parse_numbered(chat(_prompt(lines, start + 1, context, lang), 120 + 90 * len(lines)))
        for i, r in enumerate(chunk):
            r["he"] = got.get(start + 1 + i, "")
        for i, r in enumerate(chunk):  # a skipped line: ask once more, alone
            if not r["he"] and r["text"].strip():
                one = parse_numbered(chat(_prompt([r["text"]], start + 1 + i, [], lang), 200))
                r["he"] = one.get(start + 1 + i) or next(iter(one.values()), "")
        if on_progress:
            on_progress(min(start + BATCH, total), total)
    return sum(1 for r in rows if r["text"].strip() and not r.get("he"))
