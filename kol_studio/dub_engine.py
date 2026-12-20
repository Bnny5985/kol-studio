"""Optional tools for dubbing films, in their own Python environment under <data>/engines/dub
(PyTorch never touches the app), driven through a resident worker (dub_worker.py):

- Demucs v4 "htdemucs" (Meta, MIT): splits the film's sound into speech and everything else
  (music, effects, ambience), so the dubbed voices replace the original ones.
- ECAPA speaker embeddings (SpeechBrain spkrec-ecapa-voxceleb, Apache-2.0): a voice "fingerprint" per
  subtitle, clustered into speakers in the app.
"""
import json
import os
import shutil
import threading
import time
from pathlib import Path

from . import engine_tools as et
from . import paths

NAME = "כלי דיבוב (Demucs + ECAPA)"
SIZE = "1–3GB"
DEPS = ["torch==2.7.1", "torchaudio==2.7.1", "demucs==4.0.1", "speechbrain==1.0.3", "soundfile==0.13.1",
        "numpy<2.3", "huggingface_hub<1", "scipy"]
ECAPA_REPO = "speechbrain/spkrec-ecapa-voxceleb"
LICENSES = ("Demucs (htdemucs) — Meta, MIT: https://github.com/facebookresearch/demucs\n"
            "ECAPA speaker embeddings — SpeechBrain, Apache-2.0: https://huggingface.co/speechbrain/spkrec-ecapa-voxceleb\n")


def root() -> Path:
    return paths.DATA / "engines" / "dub"


def python() -> Path:
    return et.venv_python(root() / "venv")


def installed() -> bool:
    return (root() / ".complete").exists() and python().exists()


def _env() -> dict:
    return {**os.environ, "PYTHONUNBUFFERED": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "1", "TORCH_HOME": str(root() / "torch"),
            "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"}


def install(job: dict):
    """Environment, libraries, then the two models. Each step skips what is already there."""
    from huggingface_hub import snapshot_download

    d = root()
    d.mkdir(parents=True, exist_ok=True)
    job.update(total=100, done=0, current="מכין סביבת Python")
    py = python()
    if not py.exists() or not et.has_module(py, "demucs.apply, speechbrain"):
        uv = et.uv(job)
        if not py.exists():
            et.run([uv, "venv", "--python", "3.12", d / "venv"], job, "יצירת סביבה")
        job.update(done=5, current="מתקין PyTorch, Demucs ו־SpeechBrain (כ־2GB)")
        extra = ["--index-strategy", "unsafe-best-match", "--extra-index-url",
                 "https://download.pytorch.org/whl/cu128"] if et.gpu() == "cuda" else []
        et.run([uv, "pip", "install", "--python", py, *extra, *DEPS], job, "התקנת ספריות")
    job.update(done=70, current="מוריד את מודל זיהוי הדוברים (ECAPA)")
    snapshot_download(ECAPA_REPO, local_dir=str(d / "ecapa"))
    job.update(done=85, current="מוריד את מודל הפרדת הקולות (Demucs)")
    env = {**_env(), "HF_HUB_OFFLINE": "0"}
    et.run([py, "-I", "-c", "from demucs.pretrained import get_model; get_model('htdemucs')"], job,
           "הורדת Demucs", env=env)
    (d / "NOTICE.txt").write_text(LICENSES, encoding="utf-8")
    (d / ".complete").write_text(json.dumps({"deps": DEPS}))
    job.update(done=100, current="מוכן")


def uninstall():
    stop()
    shutil.rmtree(root(), ignore_errors=True)


_worker = et.Worker(NAME, root() / "worker.log")


def _cmd() -> tuple[list, dict]:
    if not installed():
        raise RuntimeError("כלי הדיבוב לא מותקנים — אפשר להתקין אותם במסך הדיבוב")
    return [python(), "-I", paths.RESOURCES / "dub_worker.py", "--ecapa", root() / "ecapa", "--device", et.gpu()], _env()


def _call(req: dict, job: dict | None = None, what: str = "") -> dict:
    """One request to the worker; while it runs, its progress file feeds the job's progress bar."""
    cmd, env = _cmd()
    prog = paths.TMP / f"dubprog_{time.time_ns()}.json"
    req = {**req, "progress": str(prog)}
    stop_flag = threading.Event()

    def watch():
        while not stop_flag.wait(1.0):
            try:
                frac = float(json.loads(prog.read_text())["frac"])
            except (OSError, ValueError, KeyError):
                continue
            if job is not None:
                job.update(done=round(frac * 100), total=100, current=f"{what} {round(frac * 100)}%")

    t = threading.Thread(target=watch, daemon=True)
    t.start()
    try:
        return _worker.call(req, cmd, env)
    finally:
        stop_flag.set()
        prog.unlink(missing_ok=True)


def separate(wav: Path, speech_out: Path, rest_out: Path, job: dict | None = None) -> dict:
    """44.1 kHz WAV in; the speech stem and everything else out (44.1 kHz WAV)."""
    return _call({"op": "separate", "wav": str(wav), "speech": str(speech_out), "rest": str(rest_out)}, job,
                 "מפריד בין הדיבור למוזיקה ולאפקטים…")


def embed(wav: Path, spans: list[tuple[float, float]], job: dict | None = None) -> list[list[float] | None]:
    """A 192-number voice fingerprint for each [start, end) span of a 16 kHz WAV (None when too short)."""
    return _call({"op": "embed", "wav": str(wav), "spans": spans}, job, "מזהה את הדוברים…")["embeddings"]


def stop():
    _worker.stop()


def status() -> dict:
    return {"name": NAME, "size": SIZE, "installed": installed(), "status": _worker.status(), "error": _worker.state["error"]}
