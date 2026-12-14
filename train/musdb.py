# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["numpy", "soundfile"]
# ///
"""MUSDB18-HQ's training tracks in teacher.py's form: one float16 array a
track, (frames, 8): drums, bass, other, vocals, each L and R; their real
stems, no teacher. Its test tracks stay out, for evaluate.py.

usage: uv run train/musdb.py [OUT_DIR]   (default ~/.cache/seyir/musdb-train)
       (MUSDB18-HQ unzipped in ~/.cache/seyir/musdb18hq)
"""
import hashlib, os, sys
import numpy as np
import soundfile as sf

HOME = os.path.expanduser("~")
SRC = f"{HOME}/.cache/seyir/musdb18hq/train"
SOURCES = ["drums", "bass", "other", "vocals"]


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else f"{HOME}/.cache/seyir/musdb-train"
    os.makedirs(out, exist_ok=True)
    rows = []
    for t in sorted(os.listdir(SRC)):
        mix = f"{SRC}/{t}/mixture.wav"
        name = hashlib.sha1(mix.encode()).hexdigest()[:16]
        x = np.concatenate([sf.read(f"{SRC}/{t}/{s}.wav", dtype="float32")[0] for s in SOURCES], axis=1)
        np.save(f"{out}/{name}.npy", x.astype(np.float16))
        rows.append(f"{name}\t{len(x)}\t{mix}\n")
    with open(f"{out}/index.tsv", "w") as f:
        f.writelines(rows)
    print(f"{len(rows)} tracks, {sum(int(r.split(chr(9))[1]) for r in rows) / 44100 / 3600:.1f} h in {out}")


if __name__ == "__main__":
    main()
