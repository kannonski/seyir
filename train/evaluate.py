# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx", "numpy", "soundfile"]
# ///
"""SDR on MUSDB18-HQ's test set, as MSST measures it (a track's whole stem
against its estimate, averaged over the tracks), for the CPU stem model or
the teacher (seyir-stems), and how fast the model runs on one CPU core.

usage: uv run train/evaluate.py CHECKPOINT.safetensors [--tracks N]
       uv run train/evaluate.py --teacher [--tracks N]
       uv run train/evaluate.py CHECKPOINT.safetensors --speed
       (MUSDB18-HQ unzipped in ~/.cache/seyir/musdb18hq)
"""
import argparse, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import soundfile as sf

if "--speed" in sys.argv:
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(__file__))
MUSDB = os.path.expanduser("~/.cache/seyir/musdb18hq/test")
TOOL = os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin", "seyir-stems")
NAMES = ["drums", "bass", "other", "vocals"]


def load_model(path):
    import lite

    meta = json.load(open(path.replace(".safetensors", ".json")))
    m = lite.Lite(**meta["config"])
    m.load_weights(path)
    m.eval()
    return m


def student(model):
    import lite

    def run(path):
        mix = sf.read(path, dtype="float32")[0].T
        y = lite.separate(model, mix)
        return {"drums": y[0], "bass": y[1], "vocals": y[2], "other": mix - y.sum(0)}

    return run


def teacher(path):
    tmp = tempfile.mkdtemp(prefix="musdb-")
    try:
        subprocess.run([TOOL, "--out", tmp, path], check=True, capture_output=True)
        return {s: sf.read(f"{tmp}/{s}.wav", dtype="float32")[0].T for s in NAMES}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def speed(model, seconds=30):
    """Seconds of audio a second of one CPU core (MLX on the CPU, one BLAS thread)."""
    import mlx.core as mx
    import lite

    mx.set_default_device(mx.cpu)
    mix = np.random.default_rng(0).standard_normal((2, int(seconds * lite.SR))).astype(np.float32) * 0.1
    lite.separate(model, mix[:, : 8 * lite.SR], batch=1)
    t = time.time()
    lite.separate(model, mix, batch=1)
    return seconds / (time.time() - t)


def main():
    import lite

    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", nargs="?")
    ap.add_argument("--teacher", action="store_true")
    ap.add_argument("--tracks", type=int, default=50)
    ap.add_argument("--speed", action="store_true")
    a = ap.parse_args()
    if a.speed:
        model = load_model(a.checkpoint) if a.checkpoint else lite.Lite()
        print(f"{speed(model):.1f}x real time on one core")
        return
    run = teacher if a.teacher else student(load_model(a.checkpoint))
    tracks = sorted(os.listdir(MUSDB))[: a.tracks]
    got = {s: [] for s in NAMES}
    for i, t in enumerate(tracks):
        est = run(f"{MUSDB}/{t}/mixture.wav")
        line = []
        for s in NAMES:
            ref = sf.read(f"{MUSDB}/{t}/{s}.wav", dtype="float32")[0].T
            got[s].append(lite.sdr(ref, est[s]))
            line.append(f"{s} {got[s][-1]:.2f}")
        print(f"{i + 1}/{len(tracks)} {t}: " + ", ".join(line), flush=True)
    mean = {s: float(np.mean(v)) for s, v in got.items()}
    print(f"SDR {np.mean(list(mean.values())):.2f} dB: " + ", ".join(f"{s} {v:.2f}" for s, v in mean.items()))


if __name__ == "__main__":
    main()
