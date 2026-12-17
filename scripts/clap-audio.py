# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["torch", "safetensors", "numpy"]
# ///
"""CLAP's audio half for zig/stems/clap.zig: from LAION's music checkpoint
(music_audioset_epoch_15_esc_90.14.pt, CC0, 2.35 GB with its text half and
optimizer), the audio branch and its projection as safetensors, "module."
dropped. Left out: the STFT kernels (clap.zig computes them), the relative
position indices (likewise) and the AudioSet classifier.

usage: uv run scripts/clap-audio.py CHECKPOINT [OUT] [--float32]
       (default OUT ~/.cache/seyir/clap/audio.safetensors, 138 MB of float16:
       embeddings within 1e-5 of float32's in cosine)
"""
import os, sys
import torch
from safetensors.torch import save_file

SKIP = ("spectrogram_extractor.", "relative_position_index", "tscam_conv.", "audio_branch.head.", "num_batches_tracked")


def main():
    args = [a for a in sys.argv[1:] if a != "--float32"]
    half = "--float32" not in sys.argv
    out = args[1] if len(args) > 1 else os.path.expanduser("~/.cache/seyir/clap/audio.safetensors")
    sd = torch.load(args[0], map_location="cpu", weights_only=False)["state_dict"]
    keep = {}
    for k, v in sd.items():
        name = k.removeprefix("module.")
        if not name.startswith(("audio_branch.", "audio_projection.")) or any(s in name for s in SKIP):
            continue
        keep[name] = (v.half() if half else v.float()).contiguous()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    save_file(keep, out)
    print(f"{len(keep)} tensors, {sum(v.numel() for v in keep.values()) / 1e6:.1f} M weights, {os.path.getsize(out) / 1e6:.0f} MB in {out}")


if __name__ == "__main__":
    main()
