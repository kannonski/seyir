# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "soundfile"]
# ///
"""The student's training set: each library track split by seyir-stems (the
teacher, SCNet Roformer on the GPU), kept as a folder a track of four 16-bit
FLACs: drums, bass, other, vocals. The mix is their sum.

usage: uv run train/teacher.py [TSV] [OUT_DIR]
       (TSV: the file in its fourth column, as seyir's library.tsv or fma.py's
       tracks.tsv; defaults: ~/.cache/seyir/library.tsv, ~/.cache/seyir/distill)
Tracks already in OUT_DIR are skipped, so it can be stopped and run again.
"""
import hashlib, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import soundfile as sf

HOME = os.path.expanduser("~")
TOOL = os.path.join(os.path.dirname(__file__), "..", "zig-out", "bin", "seyir-stems")
SOURCES = ["drums", "bass", "other", "vocals"]


def main():
    tsv = sys.argv[1] if len(sys.argv) > 1 else f"{HOME}/.cache/seyir/library.tsv"
    out = sys.argv[2] if len(sys.argv) > 2 else f"{HOME}/.cache/seyir/distill"
    os.makedirs(out, exist_ok=True)
    paths = [l.rstrip("\n").split("\t")[3] for l in open(tsv) if l.count("\t") >= 3]
    index = os.path.join(out, "index.tsv")
    done = {l.split("\t")[0] for l in open(index)} if os.path.exists(index) else set()
    t0 = time.time()
    for i, p in enumerate(paths):
        name = hashlib.sha1(p.encode()).hexdigest()[:16]
        if name in done or not os.path.exists(p):
            continue
        tmp = tempfile.mkdtemp(prefix="distill-")
        try:
            r = subprocess.run([TOOL, "--out", tmp, p], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"skip {p}: {r.stderr.strip()[-200:]}", flush=True)
                continue
            os.makedirs(os.path.join(out, name), exist_ok=True)
            for s in SOURCES:
                x, sr = sf.read(f"{tmp}/{s}.wav", dtype="float32")
                sf.write(os.path.join(out, name, s + ".flac"), np.clip(x, -1, 32767 / 32768), sr, subtype="PCM_16")
            with open(index, "a") as f:
                f.write(f"{name}\t{len(x)}\t{p}\n")
            print(f"{i + 1}/{len(paths)} {len(x) / sr:.0f} s {time.time() - t0:.0f} s in", flush=True)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
