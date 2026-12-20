"""Subtitles: cue cutting, line wrapping, SRT/VTT output and LLM translation (no network)."""
from types import SimpleNamespace

from kol_studio import subtitles as st


def words_of(text, start=0.0, dur=0.4, gap=0.0):
    out, t = [], start
    for w in text.split():
        out.append((t, t + dur, w))
        t += dur + gap
    return out


def test_wrap_short_and_long():
    assert st.wrap("שלום לכולם") == "שלום לכולם"
    long = "היום נלמד איך מכינים כתוביות לסרטים בצורה פשוטה מהירה ונוחה לכולם"
    lines = st.wrap(long).split("\n")
    assert len(lines) == 2 and all(len(x) <= 42 for x in lines)
    assert abs(len(lines[0]) - len(lines[1])) <= 15


def test_pause_and_sentence_end_split():
    ws = words_of("שלום לכולם") + words_of("מה שלומכם", start=2.0)
    assert len(st.make_cues(ws)) == 2
    ws = words_of("זה משפט ראשון ארוך.", dur=0.4) + words_of("וזה שני", start=1.6)
    cues = st.make_cues(ws)
    assert cues[0]["text"].endswith(".") and len(cues) == 2


def test_limits_duration_and_lines():
    ws = words_of(" ".join(["מילה"] * 30))
    cues = st.make_cues(ws)
    for c in cues:
        assert c["end"] - c["start"] <= 7.0 + 1e-6
        lines = c["text"].split("\n")
        assert len(lines) <= 2 and all(len(x) <= 42 for x in lines)
    assert " ".join(c["text"].replace("\n", " ") for c in cues).split() == ["מילה"] * 30


def test_short_cue_extended_but_not_into_next():
    cues = st.make_cues([(0.0, 0.3, "היי"), (5.0, 5.5, "שוב")])
    assert abs(cues[0]["end"] - 1.0) < 1e-6
    cues = st.make_cues([(0.0, 0.3, "היי"), (0.95, 1.4, "שוב")], gap=0.6)
    assert len(cues) == 2 and cues[0]["end"] <= 0.95 - 0.05 + 1e-6


def test_cjk_joined_without_spaces():
    cues = st.make_cues([(0, .3, "你"), (.3, .6, "好")], joiner="")
    assert cues[0]["text"] == "你好"


def test_segments_to_words():
    seg = SimpleNamespace(start=1.0, end=3.0, text="אחת שתיים", words=None)
    ws = st.segments_to_words([seg])
    assert ws[0][0] == 1.0 and abs(ws[-1][1] - 3.0) < 1e-6 and [w[2] for w in ws] == ["אחת", "שתיים"]
    w = SimpleNamespace(start=1.1, end=1.5, word=" שלום")
    assert st.segments_to_words([SimpleNamespace(start=1, end=2, text="x", words=[w])]) == [(1.1, 1.5, " שלום")]


def test_srt_and_vtt():
    cues = [{"start": 1.5, "end": 3.0, "text": "שורה\nשנייה"}, {"start": 3661.25, "end": 3662, "text": "b"}]
    srt = st.to_srt(cues)
    assert srt.startswith("1\n00:00:01,500 --> 00:00:03,000\nשורה\nשנייה\n\n2\n01:01:01,250 --> 01:01:02,000\nb")
    rtl = st.to_srt(cues[:1], rtl=True)
    assert "\u202bשורה\u202c\n\u202bשנייה\u202c" in rtl
    vtt = st.to_vtt(cues)
    assert vtt.startswith("WEBVTT\n\n00:00:01.500 --> 00:00:03.000")


def test_parse_numbered():
    assert st.parse_numbered("1|a\n2|b", 2) == ["a", "b"]
    assert st.parse_numbered("1) a\n2: b", 2) == ["a", "b"]
    assert st.parse_numbered("1|a\n3|c", 2) is None


def test_translate_keeps_timing_and_falls_back():
    cues = [{"start": i, "end": i + 0.9, "text": f"שורה {i}"} for i in range(5)]

    def good(prompt):
        n = int(prompt.split("Return exactly ")[1].split()[0])
        return "\n".join(f"{i}|line {i}" for i in range(1, n + 1))
    seen = []
    out = st.translate_cues(cues, "en", good, "he", batch=2, progress=lambda d, t: seen.append((d, t)))
    assert [c["start"] for c in out] == [c["start"] for c in cues]
    assert [c["text"] for c in out] == ["line 1", "line 2", "line 1", "line 2", "line 1"]
    assert seen[-1] == (5, 5)

    def flaky(prompt):  # garbage for batches, correct for one at a time
        return "1|X" if "Return exactly 1 " in prompt else "sorry, cannot"
    out = st.translate_cues(cues, "en", flaky, batch=5)
    assert [c["text"] for c in out] == ["X"] * 5


def test_languages_have_names():
    assert st.lang_name("he") == "עברית" and st.lang_name("en", english=True) == "English"
    assert st.RTL >= {"he", "ar"}


SAMPLE_SRT = """1
00:00:01,000 --> 00:00:03,500
<i>שלום</i> לכולם

2
00:00:04,000 --> 00:00:06,250
\u202bמה שלומכם?\u202c
שורה שנייה

3
00:00:07,000 --> 00:00:06,000
זמן הפוך נזרק
"""


def test_parse_srt_strips_tags_and_marks():
    cues = st.parse_srt(SAMPLE_SRT.replace("\n", "\r\n"))
    assert [c["text"] for c in cues] == ["שלום לכולם", "מה שלומכם?\nשורה שנייה"]
    assert cues[0]["start"] == 1.0 and cues[1]["end"] == 6.25


def test_parse_vtt_short_times():
    cues = st.parse_srt("WEBVTT\n\n01:02.500 --> 01:04.000\nhello\n")
    assert cues == [{"start": 62.5, "end": 64.0, "text": "hello"}]


def test_decode_old_hebrew_code_page():
    raw = SAMPLE_SRT.replace("\u202b", "").replace("\u202c", "").encode("cp1255")
    assert "שלום" in st.decode_text(raw, "he")
    assert st.decode_text("\ufeffשלום".encode(), "") == "שלום"
    assert "שלום" in st.decode_text("שלום שלום".encode("cp1255"), "")  # Hebrew recognised without a language


def test_shift_drops_cues_before_zero():
    cues = [{"start": 0.5, "end": 1.0, "text": "a"}, {"start": 2.0, "end": 3.0, "text": "b"}]
    assert st.shift(cues, -1.5) == [{"start": 0.5, "end": 1.5, "text": "b"}]
    assert st.shift(cues, 1)[0]["start"] == 1.5


def test_movie_hash(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(bytes(200_000))
    assert st.movie_hash(p) == f"{200_000:016x}"  # all zeros: only the size counts
    p.write_bytes(b"\x01" + bytes(199_999))
    assert st.movie_hash(p) == f"{200_001:016x}"
    (tmp_path / "small").write_bytes(b"x")
    assert st.movie_hash(tmp_path / "small") == ""
