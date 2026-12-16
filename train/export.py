# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx", "numpy"]
# ///
"""A checkpoint of train.py as seyir-stems --lite reads it: its float32
weights and a "config" tensor (dim, depth, heads, head_dim, mult, hidden, ratio,
level, low).

usage: uv run train/export.py CHECKPOINT.safetensors [OUT]
       (default OUT: ~/.cache/seyir/lite.safetensors; no CHECKPOINT, --random:
       untrained weights, for timing)
"""
import json, os, sys
import mlx.core as mx
from mlx.utils import tree_flatten

sys.path.insert(0, os.path.dirname(__file__))
import lite


def main():
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.expanduser("~/.cache/seyir/lite.safetensors")
    if src == "--random":
        m = lite.Lite()
    else:
        m = lite.Lite(**json.load(open(src.replace(".safetensors", ".json")))["config"])
        m.load_weights(src)
    c = m.config
    w = {k: v.astype(mx.float32) for k, v in tree_flatten(m.parameters())}
    w["config"] = mx.array([c["dim"], c["depth"], c["heads"], c["head_dim"], c["mult"], c["hidden"], c.get("ratio", 0), c.get("level", 0), c.get("low", 8)], mx.float32)
    mx.save_safetensors(out, w)
    print(f"{out}: {sum(v.size for v in w.values()) / 1e6:.2f} M weights")


if __name__ == "__main__":
    main()
