import numpy as np

from kol_studio import dub, online_subs


def _voice(seed, n=192):
    v = np.random.default_rng(seed).normal(size=n)
    return v / np.linalg.norm(v)


def test_cluster_two_voices_and_short_lines():
    a, b = _voice(1), _voice(2)
    rng = np.random.default_rng(3)
    embs = []
    for i in range(10):
        base = a if i % 2 == 0 else b
        e = base + rng.normal(scale=0.05, size=base.size)
        embs.append(list(e / np.linalg.norm(e)))
    embs[3] = None  # too short to fingerprint: goes with the line before it
    who = dub.cluster_speakers(embs, seconds=[2.0] * 10)
    assert who[0] == who[2] == who[4] and who[1] == who[5]
    assert who[0] != who[1] and who[3] == who[2]
    assert set(dub.cluster_speakers(embs, n_speakers=1)) == {0}


def test_time_stretch_keeps_pitch_length():
    sr = 16000
    t = np.arange(sr) / sr
    y = np.sin(2 * np.pi * 220 * t).astype(np.float32)
    out = dub.time_stretch(y, 1.25, sr)
    assert abs(len(out) - len(y) / 1.25) < sr * 0.01
    spec = np.abs(np.fft.rfft(out))
    assert abs(np.argmax(spec) * sr / len(out) - 220) < 5


def test_fit_and_mix():
    sr = 1000
    y = np.ones(1500, np.float32) * 0.5
    same, rate = dub.fit(y, 2.0, sr)
    assert rate == 1.0 and len(same) == 1500
    _, rate = dub.fit(y, 1.0, sr, max_rate=1.3)
    assert rate == 1.3
    out = dub.mix(3000, [(0.5, np.ones(100, np.float32))], np.zeros(3000, np.float32), sr=sr)
    assert out.shape == (3000, 2) and out[550, 0] > 0.9 and out[700, 0] == 0


def test_online_search_orders_hash_match_first(monkeypatch):
    rows = {"data": [
        {"attributes": {"language": "he", "download_count": 900, "release": "A", "files": [{"file_id": 1}]}},
        {"attributes": {"language": "he", "download_count": 5, "release": "B", "moviehash_match": True, "files": [{"file_id": 2}]}},
        {"attributes": {"language": "he", "download_count": 9000, "release": "C", "ai_translated": True, "files": [{"file_id": 3}]}},
    ]}
    calls = []
    monkeypatch.setattr(online_subs, "_req", lambda m, p, k, params=None, body=None: calls.append(params) or rows)
    found = online_subs.search("k", "film", ["he"], "0123456789abcdef")
    assert [r["file_id"] for r in found] == [2, 1, 3]
    assert len(calls) == 2  # by hash, then by name; duplicates removed


def test_online_needs_key():
    import pytest
    with pytest.raises(online_subs.OnlineError):
        online_subs._req("GET", "/subtitles", "")
