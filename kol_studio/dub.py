"""Dubbing a film from its subtitles: who speaks when, a voice sample per actor, each line fitted to its time,
mixed over the film's music and effects, and a new sound track for the video. Pure numpy / scipy / PyAV,
so it runs inside the app; the heavy models (Demucs, ECAPA) live in dub_engine.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 44100


# ---------- audio in and out ----------

def load_audio(path: str | Path, sr: int = SR, stereo: bool = True) -> np.ndarray:
    """Any film or sound file -> float32 array, shape (n, 2) for stereo or (n,) for mono."""
    import av
    layout = "stereo" if stereo else "mono"
    chunks = []
    with av.open(str(path)) as c:
        if not c.streams.audio:
            raise ValueError("בקובץ אין פס קול")
        rs = av.AudioResampler(format="flt", layout=layout, rate=sr)
        for frame in c.decode(c.streams.audio[0]):
            for f in rs.resample(frame):
                chunks.append(f.to_ndarray().reshape(-1, 2 if stereo else 1))
        for f in rs.resample(None):
            chunks.append(f.to_ndarray().reshape(-1, 2 if stereo else 1))
    a = np.concatenate(chunks).astype(np.float32) if chunks else np.zeros((0, 2 if stereo else 1), np.float32)
    return a if stereo else a[:, 0]


def mux_video(video: str | Path, audio: np.ndarray, out: str | Path, sr: int = SR):
    """The film's picture (copied as is) with a new stereo AAC sound track."""
    import av
    audio = np.ascontiguousarray(audio.T.astype(np.float32))  # (2, n), planar
    with av.open(str(video)) as inp, av.open(str(out), "w") as dst:
        if not inp.streams.video:
            raise ValueError("בקובץ אין וידאו")
        vin = inp.streams.video[0]
        vout = dst.add_stream_from_template(vin)
        aout = dst.add_stream("aac", rate=sr)
        aout.layout = "stereo"
        pos, block = 0, 1024 * 32
        n = audio.shape[1]

        def audio_until(t: float):
            nonlocal pos
            stop = min(n, int(t * sr))
            while pos < stop:
                end = min(stop, pos + block)
                frame = av.AudioFrame.from_ndarray(audio[:, pos:end], format="fltp", layout="stereo")
                frame.sample_rate, frame.pts = sr, pos
                for p in aout.encode(frame):
                    dst.mux(p)
                pos = end

        for packet in inp.demux(vin):  # sound and picture interleaved by time
            if packet.dts is None:
                continue
            if packet.pts is not None:
                audio_until(float(packet.pts * vin.time_base) + 1.0)
            packet.stream = vout
            dst.mux(packet)
        audio_until(n / sr)
        for p in aout.encode(None):
            dst.mux(p)


# ---------- who speaks when ----------

def cluster_speakers(embs: list, n_speakers: int = 0, threshold: float = 0.62,
                     seconds: list[float] | None = None, min_seconds: float = 4.0) -> list[int]:
    """Voice fingerprints (None for too-short lines) -> a speaker number per line, 0 = the one who speaks most.
    n_speakers=0 lets the voices decide; tiny groups are joined to the nearest real speaker."""
    from scipy.cluster.hierarchy import fcluster, linkage
    idx = [i for i, e in enumerate(embs) if e is not None]
    labels = [-1] * len(embs)
    if not idx:
        return [0] * len(embs)
    if len(idx) == 1:
        labels[idx[0]] = 0
    else:
        X = np.array([embs[i] for i in idx], dtype=np.float32)
        X /= np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        Z = linkage(X, method="average", metric="cosine")
        got = fcluster(Z, t=n_speakers, criterion="maxclust") if n_speakers else fcluster(Z, t=threshold, criterion="distance")
        for i, g in zip(idx, got, strict=True):
            labels[i] = int(g)
    secs = seconds or [1.0] * len(embs)
    total: dict[int, float] = {}
    for i in idx:
        total[labels[i]] = total.get(labels[i], 0) + secs[i]
    if not n_speakers and len(total) > 1:  # fold groups with almost no speech into the closest big one
        cent = {g: np.mean([embs[i] for i in idx if labels[i] == g], axis=0) for g in total}
        big = [g for g in total if total[g] >= min_seconds] or [max(total, key=total.get)]
        for g in [g for g in total if g not in big]:
            to = max(big, key=lambda b: float(np.dot(cent[g], cent[b]) / (np.linalg.norm(cent[g]) * np.linalg.norm(cent[b]) + 1e-9)))
            for i in idx:
                if labels[i] == g:
                    labels[i] = to
            total[to] += total.pop(g)
    order = {g: k for k, g in enumerate(sorted(total, key=lambda g: -total[g]))}
    out, last = [], None
    for i, lab in enumerate(labels):  # a line too short to fingerprint goes with its neighbour
        if lab == -1:
            nxt = next((labels[j] for j in range(i + 1, len(labels)) if labels[j] != -1), None)
            lab = last if last is not None else nxt
        out.append(order[lab])
        last = lab
    return out


def pick_sample(cues: list[dict], who: list[int], spk: int, embs: list, max_seconds: float = 10.0) -> list[int]:
    """The lines whose voice is most typical of this speaker (and long enough), up to ~10 s, in time order."""
    mine = [i for i, w in enumerate(who) if w == spk and embs[i] is not None]
    if not mine:
        return []
    cent = np.mean([embs[i] for i in mine], axis=0)
    cent /= np.linalg.norm(cent) + 1e-9
    ranked = sorted(mine, key=lambda i: -(float(np.dot(embs[i], cent)) + 0.05 * min(cues[i]["end"] - cues[i]["start"], 4)))
    chosen, t = [], 0.0
    for i in ranked:
        d = cues[i]["end"] - cues[i]["start"]
        if d < 1.2 and t > 0:
            continue
        chosen.append(i)
        t += d
        if t >= max_seconds:
            break
    return sorted(chosen)


# ---------- fitting a line to its time ----------

def time_stretch(y: np.ndarray, rate: float, sr: int = SR) -> np.ndarray:
    """WSOLA: faster (rate > 1) or slower without changing the pitch."""
    if abs(rate - 1) < 0.01 or len(y) < sr // 10:
        return y.astype(np.float32)
    frame = int(0.040 * sr)
    hop = frame // 2
    tol = int(0.012 * sr)
    win = np.hanning(frame).astype(np.float32)
    n_out = int(len(y) / rate)
    out = np.zeros(n_out + frame, np.float32)
    norm = np.zeros(n_out + frame, np.float32)
    pad = np.concatenate([np.zeros(tol, np.float32), y.astype(np.float32), np.zeros(frame + tol, np.float32)])
    prev = None
    k = 0
    while k * hop < n_out:
        centre = int(k * hop * rate) + tol
        if prev is None:
            best = centre
        else:  # the input frame that continues the previous one most smoothly
            target = pad[prev + hop: prev + hop + frame]
            lo, hi = max(0, centre - tol), min(len(pad) - frame, centre + tol)
            if hi <= lo:
                break
            seg = np.lib.stride_tricks.sliding_window_view(pad[lo:hi + frame], frame)[: hi - lo]
            best = lo + int(np.argmax(seg @ target))
        o = k * hop
        out[o:o + frame] += pad[best:best + frame] * win
        norm[o:o + frame] += win
        prev = best
        k += 1
    norm[norm < 1e-3] = 1.0
    return (out / norm)[:n_out]


def fit(y: np.ndarray, slot: float, sr: int = SR, max_rate: float = 1.3) -> tuple[np.ndarray, float]:
    """Speed a line up (at most max_rate) so it fits its slot; returns (samples, rate used)."""
    dur = len(y) / sr
    if slot <= 0 or dur <= slot:
        return y, 1.0
    rate = min(max_rate, dur / slot)
    return time_stretch(y, rate, sr), rate


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if len(x) else 0.0


def mix(length: int, lines: list[tuple[float, np.ndarray]], bed: np.ndarray | None, bed_gain: float = 1.0,
        sr: int = SR) -> np.ndarray:
    """Stereo mix: the bed (music and effects, or the quiet original) plus every dubbed line at its time."""
    out = np.zeros((length, 2), np.float32)
    if bed is not None:
        b = bed[:length] if bed.ndim == 2 else np.repeat(bed[:length, None], 2, axis=1)
        out[: len(b)] += b * bed_gain
    for start, y in lines:
        a = int(start * sr)
        if a >= length:
            continue
        seg = y[: length - a]
        out[a:a + len(seg)] += seg[:, None]
    peak = float(np.max(np.abs(out))) if len(out) else 0
    if peak > 0.98:  # gentle overall level, no clipping
        out *= 0.98 / peak
    return out
