"""Resident worker for the dubbing tools, run inside <data>/engines/dub/venv (see dub_engine.py).

stdin: one JSON request per line; stdout: one JSON answer per line. The first line is {"ready": true}.
Progress (0..1) is written to the JSON file named in each request's "progress".
"""
import argparse
import json
import sys
import time

import numpy as np
import soundfile as sf
import torch


def progress(path, frac):
    if path:
        with open(path, "w") as f:
            json.dump({"frac": round(float(frac), 3)}, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ecapa", required=True)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    t0 = time.time()
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    from speechbrain.inference.speaker import EncoderClassifier

    dev = a.device if a.device in ("cuda", "mps") else "cpu"
    demucs = get_model("htdemucs").eval()
    from speechbrain.utils.fetching import LocalStrategy
    ecapa = EncoderClassifier.from_hparams(source=a.ecapa, savedir=a.ecapa, run_opts={"device": "cpu"},
                                           overrides={"pretrained_path": a.ecapa},  # the files are local, not on the Hub
                                           local_strategy=LocalStrategy.NO_LINK)
    print(json.dumps({"ready": True, "load_seconds": round(time.time() - t0, 1)}), flush=True)

    def separate(req):
        wav, sr = sf.read(req["wav"], dtype="float32", always_2d=True)
        if sr != demucs.samplerate:
            raise ValueError(f"expected {demucs.samplerate} Hz")
        x = torch.from_numpy(np.ascontiguousarray(wav.T))
        if x.shape[0] == 1:
            x = x.repeat(2, 1)
        x = x[:2]
        ref = x.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        chunk, hop = sr * 300, sr * 295  # five-minute pieces with a short cross-fade, for progress and memory
        n = x.shape[1]
        speech = torch.zeros(2, n)
        weight = torch.zeros(n)
        vocals = demucs.sources.index("vocals")
        start = 0
        while start < n:
            end = min(n, start + chunk)
            piece = ((x[:, start:end] - mean) / std)[None]
            device = dev
            try:
                out = apply_model(demucs, piece.to(device), split=True, overlap=0.25, device=device)[0].cpu()
            except RuntimeError:  # an Apple GPU kernel can be missing: the CPU always works
                out = apply_model(demucs, piece, split=True, overlap=0.25, device="cpu")[0]
            v = out[vocals] * std + mean
            w = torch.ones(end - start)
            fade = min(sr * 5, end - start)
            if start > 0:
                w[:fade] = torch.linspace(0, 1, fade)
            if end < n:
                w[-fade:] = torch.minimum(w[-fade:], torch.linspace(1, 0, fade))
            speech[:, start:end] += v * w
            weight[start:end] += w
            progress(req.get("progress"), end / n)
            if end == n:
                break
            start += hop
        speech = speech / weight.clamp(min=1e-6)
        rest = x - speech
        sf.write(req["speech"], speech.T.numpy(), sr, subtype="PCM_16")
        sf.write(req["rest"], rest.T.numpy(), sr, subtype="PCM_16")
        return {"seconds": round(n / sr, 1)}

    def embed(req):
        wav, sr = sf.read(req["wav"], dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(1)
        out = []
        spans = req["spans"]
        for i, (s, e) in enumerate(spans):
            seg = wav[int(s * sr):int(e * sr)]
            if len(seg) < sr * 0.5:
                out.append(None)
                continue
            with torch.no_grad():
                emb = ecapa.encode_batch(torch.from_numpy(seg)[None]).squeeze().cpu().numpy()
            out.append([round(float(v), 5) for v in emb / (np.linalg.norm(emb) + 1e-9)])
            if i % 10 == 0:
                progress(req.get("progress"), (i + 1) / len(spans))
        return {"embeddings": out}

    for line in sys.stdin:
        try:
            req = json.loads(line)
            res = {"separate": separate, "embed": embed}[req["op"]](req)
            print(json.dumps({"ok": True, **res}), flush=True)
        except Exception as e:  # reported to the app, the worker keeps running
            print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}), flush=True)


if __name__ == "__main__":
    main()
