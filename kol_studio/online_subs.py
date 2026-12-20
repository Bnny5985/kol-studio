"""Ready-made subtitles from OpenSubtitles.com (REST API v1), so a film need not be transcribed at all.

The user brings their own free API key (opensubtitles.com/consumers). The search sends the film's name and its
OpenSubtitles hash (64 KB from each end + size; never the file itself), and a hash match means the subtitles were
timed for this exact copy of the film.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

API = "https://api.opensubtitles.com/api/v1"
SITE = "https://www.opensubtitles.com/consumers"


class OnlineError(Exception):
    pass


def _ua() -> str:
    from .settings import VERSION
    return f"KolStudio v{VERSION}"


def _req(method: str, path: str, key: str, params: dict | None = None, body: dict | None = None,
         timeout: float = 25) -> dict:
    if not key:
        raise OnlineError("צריך מפתח API של OpenSubtitles (חינמי). מזינים אותו פעם אחת ליד כפתור החיפוש")
    url = API + path
    if params:  # the API asks for lower-case names in alphabetical order (otherwise it redirects)
        url += "?" + urllib.parse.urlencode(sorted((k.lower(), str(v)) for k, v in params.items() if v not in ("", None)))
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method, headers={
        "Api-Key": key, "User-Agent": _ua(), "Accept": "application/json", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode("utf-8")).get("message", "")
        except (ValueError, OSError):
            msg = ""
        if e.code in (401, 403):
            raise OnlineError("מפתח ה־API של OpenSubtitles לא תקין") from None
        if e.code in (406, 429):
            raise OnlineError("הגעת למכסת ההורדות של OpenSubtitles להיום. " + (msg or "אפשר לנסות שוב מחר")) from None
        raise OnlineError(f"OpenSubtitles החזיר שגיאה {e.code}" + (f": {msg}" if msg else "")) from None
    except (urllib.error.URLError, TimeoutError, OSError):
        raise OnlineError("אין חיבור ל־OpenSubtitles. בדוק את החיבור לאינטרנט") from None


def search(key: str, query: str = "", languages: list[str] | None = None, moviehash: str = "",
           limit: int = 30) -> list[dict]:
    """The best candidates first: a hash match, then the most downloaded. One row per subtitle file."""
    langs = ",".join(sorted({lang.lower() for lang in (languages or []) if lang}))
    found, seen = [], set()
    tries = []
    if moviehash:
        tries.append({"moviehash": moviehash, "languages": langs})
    if query.strip():
        tries.append({"query": query.strip(), "languages": langs})
    if not tries:
        raise OnlineError("כתוב שם של סרט לחיפוש")
    for params in tries:
        for row in _req("GET", "/subtitles", key, params).get("data", []):
            a = row.get("attributes", {})
            feat = a.get("feature_details") or {}
            for f in a.get("files") or []:
                if f.get("file_id") in seen:
                    continue
                seen.add(f.get("file_id"))
                found.append({
                    "file_id": f.get("file_id"), "file_name": f.get("file_name") or "",
                    "language": a.get("language") or "", "release": a.get("release") or "",
                    "title": feat.get("title") or feat.get("movie_name") or "", "year": feat.get("year") or "",
                    "season": feat.get("season_number"), "episode": feat.get("episode_number"),
                    "downloads": a.get("download_count") or 0, "fps": a.get("fps") or 0,
                    "hash_match": bool(a.get("moviehash_match")), "hearing_impaired": bool(a.get("hearing_impaired")),
                    "machine": bool(a.get("machine_translated") or a.get("ai_translated")),
                })
    found.sort(key=lambda r: (not r["hash_match"], r["machine"], -int(r["downloads"])))
    return found[:limit]


def download(key: str, file_id: int) -> tuple[bytes, dict]:
    """The subtitle file as SRT, plus how many downloads are left today."""
    info = _req("POST", "/download", key, body={"file_id": int(file_id), "sub_format": "srt"})
    link = info.get("link")
    if not link:
        raise OnlineError(info.get("message") or "OpenSubtitles לא החזיר קובץ")
    try:
        with urllib.request.urlopen(urllib.request.Request(link, headers={"User-Agent": _ua()}), timeout=30) as r:
            data = r.read(5_000_000)
    except (urllib.error.URLError, TimeoutError, OSError):
        raise OnlineError("ההורדה מ־OpenSubtitles נכשלה. נסה שוב") from None
    return data, {"remaining": info.get("remaining"), "reset": info.get("reset_time") or ""}
