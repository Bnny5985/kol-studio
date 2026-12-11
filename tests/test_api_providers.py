"""Unit tests for kol_studio.api_providers — every HTTP call is faked, nothing leaves the machine."""
from __future__ import annotations

import io
import json
import math

import msgpack
import pytest
import soundfile as sf

from kol_studio import api_providers as ap

SR = 44100
KEY = "sk-abc123456789"


def _wav(seconds: float = 0.1) -> bytes:
    buf = io.BytesIO()
    frames = [0.2 * math.sin(2 * math.pi * 440 * i / SR) for i in range(int(SR * seconds))]
    sf.write(buf, frames, SR, format="WAV")
    return buf.getvalue()


AUDIO = _wav()


class FakeResp:
    def __init__(self, payload=None, status_code=200):
        self._payload = payload or {}
        self.status_code = status_code
        self.content = AUDIO

    @property
    def ok(self):
        return self.status_code < 400

    @property
    def text(self):
        return json.dumps(self._payload, ensure_ascii=False)

    def json(self):
        return self._payload


def fake_http(monkeypatch, payload=None, status_code=200):
    """Replace requests.get/post with fakes; returns the call recorder."""
    calls = {"get": [], "post": []}

    def install(kind):
        def fn(url, **kw):
            calls[kind].append((url, kw))
            return FakeResp(payload, status_code)

        return fn

    monkeypatch.setattr(ap.requests, "get", install("get"))
    monkeypatch.setattr(ap.requests, "post", install("post"))
    return calls


def unpack(body):
    try:
        return msgpack.unpackb(body, raw=False)
    except TypeError:  # newer msgpack dropped `raw`
        return msgpack.unpackb(body, strict_map_key=False)


def conn(provider: str, kind: str = "tts", **kw):
    c = {"id": "c1", "kind": kind, "provider": provider, "name": "",
         "key": KEY, "model": "", "voice": "", "base_url": ""}
    return ap.validate({**c, **kw})


def test_validate_fills_defaults():
    o = conn("openai")
    assert (o["model"], o["voice"], o["base_url"]) == ("gpt-4o-mini-tts", "alloy", "https://api.openai.com/v1")
    assert o["name"] == "תואם OpenAI · הקראה" and o["id"] == "c1"
    e = conn("elevenlabs")
    assert (e["model"], e["voice"]) == ("eleven_v3", "JBFqnCBsd6RMkjVDRZzb")


def test_validate_strips_and_trims():
    c = ap.validate({"provider": "openai", "kind": "tts", "key": KEY,
                     "base_url": "https://a.example.com/v1/", "name": "  שלי  ",
                     "model": " m1 ", "voice": " v "})
    assert c["base_url"] == "https://a.example.com/v1"
    assert (c["name"], c["model"], c["voice"]) == ("שלי", "m1", "v")


def test_validate_errors():
    with pytest.raises(ap.ApiError, match="חסר מפתח API"):
        ap.validate({"provider": "fish", "kind": "tts", "key": ""})
    with pytest.raises(ap.ApiError, match="ספק לא מוכר"):
        ap.validate({"provider": "nope", "kind": "tts", "key": KEY})
    with pytest.raises(ap.ApiError, match="לא מציע"):
        ap.validate({"provider": "fish", "kind": "sfx", "key": KEY})
    with pytest.raises(ap.ApiError, match="https"):
        ap.validate({"provider": "openai", "kind": "tts", "key": KEY, "base_url": "http://api.example.com"})
    assert conn("openai", base_url="http://localhost:9/v1")["base_url"] == "http://localhost:9/v1"


def test_public_masks_key():
    p = ap.public({"provider": "fish", "kind": "tts", "key": KEY, "name": "שלי"})
    assert p["key"] == "••••6789" and p["name"] == "שלי" and p["provider"] == "fish"
    assert ap.public({"key": ""})["key"] == ""


def test_speak_fish_clones_from_reference(monkeypatch, tmp_path):
    ref = tmp_path / "ref.wav"
    ref.write_bytes(AUDIO)
    calls = fake_http(monkeypatch)
    samples, sr = ap.speak(conn("fish"), "שלום", (ref, "טקסט הדמות"))
    url, kw = calls["post"][0]
    assert url == "https://api.fish.audio/v1/tts"
    assert kw["headers"]["Authorization"] == f"Bearer {KEY}"
    assert kw["headers"]["Content-Type"] == "application/msgpack" and kw["headers"]["model"] == "s3-pro"
    body = unpack(kw["data"])
    assert body["text"] == "שלום" and body["format"] == "wav"
    assert body["references"][0]["text"] == "טקסט הדמות"
    assert bytes(body["references"][0]["audio"]) == AUDIO
    assert (sr, samples.size) == (SR, int(SR * 0.1))


def test_speak_fish_uses_reference_id(monkeypatch):
    calls = fake_http(monkeypatch)
    ap.speak(conn("fish", voice="voice-7"), "שלום")
    body = unpack(calls["post"][0][1]["data"])
    assert body["reference_id"] == "voice-7" and "references" not in body


def test_speak_elevenlabs(monkeypatch):
    calls = fake_http(monkeypatch)
    ap.speak(conn("elevenlabs", voice="voices/abc"), "שלום")
    url, kw = calls["post"][0]
    assert url == "https://api.elevenlabs.io/v1/text-to-speech/voices%2Fabc"  # an id never escapes its path segment
    assert kw["headers"]["xi-api-key"] == KEY and "Authorization" not in kw["headers"]
    assert kw["json"]["text"] == "שלום" and kw["json"]["model_id"] == "eleven_v3"
    with pytest.raises(ap.ApiError, match="voice_id"):
        ap.speak({**conn("elevenlabs"), "voice": ""}, "שלום")
    assert conn("elevenlabs")["voice"]  # validate() fills a default voice


def test_check_maps_401(monkeypatch):
    fake_http(monkeypatch, payload={"detail": "bad key"}, status_code=401)
    with pytest.raises(ap.ApiError, match="המפתח"):
        ap.test(conn("openai"))


def test_sound(monkeypatch):
    with pytest.raises(ap.ApiError, match="לא מציע"):  # validate() refuses Fish for sound effects
        conn("fish", kind="sfx")
    with pytest.raises(ap.ApiError, match="לא מייצר"):  # and sound() too, if such a connection got saved
        ap.sound({**conn("fish"), "kind": "sfx"}, "בום", 2.0)
    calls = fake_http(monkeypatch)
    ap.sound(conn("elevenlabs", kind="sfx"), "בום", 99)
    assert calls["post"][0][1]["json"]["duration_seconds"] == 30.0
    ap.sound(conn("elevenlabs", kind="sfx"), "בום", 0)
    assert calls["post"][1][1]["json"]["duration_seconds"] == 0.5


def test_transcribe_fish(monkeypatch, tmp_path):
    a = tmp_path / "a.wav"
    a.write_bytes(AUDIO)
    calls = fake_http(monkeypatch, payload={"text": "הלו", "duration": 2.5,
                                            "segments": [{"start": 0.0, "end": 1.25, "text": "הלו"}]})
    segs, dur = ap.transcribe(conn("fish", kind="asr"), a)
    assert [(s.start, s.end, s.text) for s in segs] == [(0.0, 1.25, "הלו")]
    assert dur == 2.5
    url, kw = calls["post"][0]
    assert url == "https://api.fish.audio/v1/asr" and kw["headers"]["model"] == "transcribe-2-pro"
    assert kw["files"]["audio"][0] == a.name and kw["data"]["language"] == "he"


def test_words_to_segments_groups_by_gap():
    words = [{"type": "word", "start": 0.0, "end": 0.5, "text": "שלום "},
             {"type": "word", "start": 0.6, "end": 1.0, "text": "עולם "},
             {"type": "word", "start": 2.5, "end": 3.0, "text": "יום"}]
    segs, dur = ap._words_to_segments(words, "")
    assert [s.text for s in segs] == ["שלום עולם", "יום"]
    assert [(s.start, s.end) for s in segs] == [(0.0, 1.0), (2.5, 3.0)]
    assert dur == 3.0


def test_test_reports_credit(monkeypatch):
    fake_http(monkeypatch, payload={"credit": 12.5})
    assert "מחובר ✓" in ap.test(conn("fish")) and "12.5" in ap.test(conn("fish"))
