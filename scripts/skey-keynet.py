# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["skey @ git+https://github.com/deezer/skey", "numpy"]
# ///
"""zig/keynet.bin from S-KEY's own weights (Deezer, MIT licence): its ChromaNet,
which keynet.zig runs, as "DJKN", the count, then float32s in keynet.zig's
order. Prints S-KEY's logits for keynet.zig's test chord, the test's reference.

usage: uv run scripts/skey-keynet.py [OUT]   (default zig/keynet.bin)
"""
import math, struct, sys
import torch, torchaudio
from skey.key_detection import DEFAULT_CHECKPOINT_PATH, load_checkpoint, load_model_components


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "zig/keynet.bin"
    ckpt = load_checkpoint(DEFAULT_CHECKPOINT_PATH)
    hcqt, net, crop = load_model_components(ckpt, torch.device("cpu"))
    net.eval()
    w = []
    for td, cx in zip(net.time_downsampling_blocks, net.convnext_blocks):
        for t in (td.conv.weight, td.conv.bias, cx.dwconv.weight, cx.dwconv.bias, cx.pwconv1.weight, cx.pwconv1.bias, cx.pwconv2.weight, cx.pwconv2.bias, cx.gamma):
            w += t.detach().flatten().tolist()
    for t in (net.classifier.weight, net.classifier.bias, net.batch_norm.running_mean, net.batch_norm.running_var):
        w += t.detach().flatten().tolist()
    with open(out, "wb") as f:
        f.write(b"DJKN" + struct.pack("<I", len(w)) + struct.pack(f"<{len(w)}f", *w))
    print(f"{len(w)} weights in {out}")

    # keynet.zig's test chord: A minor with two overtones, swelling at 0.5 Hz, 8 s at 44.1 kHz.
    sr, n = 44100, 8 * 44100
    t = torch.arange(n, dtype=torch.float64) / sr
    s = sum(torch.sin(2 * math.pi * f * h * t) / h for f in (110.0, 130.8128, 164.8138, 220.0, 261.6256, 329.6276) for h in (1, 2, 3))
    x = (0.1 * s * (0.5 + 0.5 * torch.sin(2 * math.pi * 0.5 * t))).float()
    wave = torchaudio.functional.resample(x, sr, 22050)
    wave = wave / wave.abs().max()
    with torch.no_grad():
        z = crop(hcqt(wave[None, None]), torch.zeros(1))
        for td, cx in zip(net.time_downsampling_blocks, net.convnext_blocks):
            z = cx(td(z))
        z = net.flatten(net.batch_norm(net.classifier(net.global_average_pool(net.octave_pool(z)))))
    print("logits", ", ".join(f"{v:.5f}" for v in z[0].tolist()))
    print("argmax", int(z[0].argmax()))


if __name__ == "__main__":
    main()
