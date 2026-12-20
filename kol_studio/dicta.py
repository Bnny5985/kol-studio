"""Dicta's online Nakdan (nakdan.dicta.org.il): nikud with dictionary options for every word.

Used only when the user picks it, because the text is sent to Dicta's server. Dicta offers the Nakdan
free for non-commercial use.
"""
from __future__ import annotations

import json
import re

import requests

URL = "https://nakdan-u2-1a.loadbalancer.dicta.org.il/api"
MARKS = re.compile(r"[֑-ׇ]")
CHUNK = 3000


class DictaError(RuntimeError):
    pass


def _call(text: str) -> list[dict]:
    body = {"addmorph": True, "keepmetagim": False, "keepqq": False, "nodageshdefmem": False, "patachma": False,
            "task": "nakdan", "data": text, "useTokenization": True, "genre": "modern"}
    try:
        r = requests.post(URL, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                          headers={"Content-Type": "text/plain;charset=UTF-8"}, timeout=60)
        r.raise_for_status()
        data = r.json().get("data")
    except (requests.RequestException, ValueError) as e:
        raise DictaError("אין חיבור לנקדן של דיקטה. בדוק את האינטרנט, או עבור לניקוד המקומי") from e
    if not isinstance(data, list):
        raise DictaError("הנקדן של דיקטה החזיר תשובה לא צפויה")
    return data


def tokens(text: str) -> list[dict]:
    """[{str, sep, options:[{text, lex}]}] covering the text in order; the first option is Dicta's choice."""
    out, pieces, buf = [], [], ""  # long texts go in pieces, cut at line breaks
    for line in text.split("\n"):
        if buf and len(buf) + len(line) + 1 > CHUNK:
            pieces.append(buf); buf = ""
        buf = f"{buf}\n{line}" if buf else line
    pieces.append(buf)
    for n, piece in enumerate(pieces):
        if n:
            out.append({"str": "\n", "sep": True, "options": []})
        for t in _call(piece):
            s = t.get("str") or t.get("nakdan", {}).get("word", "")
            if t.get("sep"):
                out.append({"str": s, "sep": True, "options": []})
                continue
            seen, opts = set(), []
            for o in t.get("nakdan", {}).get("options", []):
                w = o.get("w", "").replace("|", "")
                if not w or w in seen or (o.get("fTanakh") and opts):
                    continue
                seen.add(w); opts.append({"text": w, "lex": o.get("lex", "")})
            out.append({"str": s, "sep": False, "options": opts})
    return out


def point(text: str) -> str:
    return "".join(t["options"][0]["text"] if t["options"] else t["str"] for t in tokens(text))
