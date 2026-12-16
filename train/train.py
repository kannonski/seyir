# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = ["mlx", "numpy", "soundfile"]
# ///
"""Trains the CPU stem model (lite.py) on the teacher's stems (teacher.py), on
the GPU with MLX. Every 16th track is held out: SDR against the teacher on
them is printed with each checkpoint.

usage: uv run train/train.py OUT_DIR [--steps N] [--batch N] [--dim N] ...
       (the data: ~/.cache/seyir/distill or --data; --resume picks up OUT_DIR/last)
"""
import argparse, json, os, queue, sys, threading, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import soundfile as sf
from mlx.utils import tree_flatten

sys.path.insert(0, os.path.dirname(__file__))
import lite

DATA = os.path.expanduser("~/.cache/seyir/distill")
SOURCES = ["drums", "bass", "other", "vocals"]


class Npy:
    """A track as one float16 array, (frames, 8): musdb.py's, and teacher.py's before FLAC."""

    def __init__(self, path):
        self.a = np.load(path, mmap_mode="r")

    def __len__(self):
        return len(self.a)

    def read(self, off, n, stem=None):
        x = self.a[off : off + n] if stem is None else self.a[off : off + n, 2 * stem : 2 * stem + 2]
        return np.asarray(x, np.float32)

    def every(self, step):
        return np.asarray(self.a[::step], np.float32)


class Flac:
    """A track as teacher.py keeps it: a folder of four stereo FLACs."""

    def __init__(self, folder):
        self.files = [f"{folder}/{s}.flac" for s in SOURCES]
        self.n = sf.info(self.files[0]).frames

    def __len__(self):
        return self.n

    def read(self, off, n, stem=None):
        files = self.files if stem is None else [self.files[stem]]
        return np.concatenate([sf.read(f, start=off, stop=min(off + n, self.n), dtype="float32", always_2d=True)[0] for f in files], axis=1)

    def every(self, step):
        return np.concatenate([np.concatenate([b[::step] for b in sf.blocks(f, blocksize=step * 4096, dtype="float32", always_2d=True)]) for f in self.files], axis=1)


class Tracks:
    """The teacher's stems (drums, bass, other, vocals), and the seconds of
    each track where the vocals are over 5% of the mix."""

    def __init__(self, data, held_out, extra=None, share=0.5):
        """`extra`: a folder of the same kind (musdb.py's), all of it trained
        on, `share` of the draws."""
        names = sorted(l.split("\t")[0] for l in open(f"{data}/index.tsv"))
        files = [f"{data}/{n}" for i, n in enumerate(names) if (i % 16 == 0) == held_out]
        group = [0] * len(files)
        if extra and not held_out:
            more = sorted(l.split("\t")[0] for l in open(f"{extra}/index.tsv"))
            files += [f"{extra}/{n}" for n in more]
            group += [1] * len(more)
        self.names = [os.path.basename(f) for f in files]
        self.arrays = [Flac(f) if os.path.isdir(f) else Npy(f"{f}.npy") for f in files]
        self.sung = [sung(f, a) for f, a in zip(files, self.arrays)]
        self.p = draws([len(a) for a in self.arrays], group, share)
        self.p_sung = draws([len(x) for x in self.sung], group, share)


def draws(sizes, group, share):
    """Odds of drawing each track: by its size within its group, the groups (1 - share, share)."""
    sizes, group = np.asarray(sizes, np.float64), np.asarray(group)
    p = np.zeros_like(sizes)
    for g, w in ((0, 1 - share), (1, share)):
        m = group == g
        if m.any() and sizes[m].sum() > 0:
            p[m] = sizes[m] / sizes[m].sum() * w
    return p / p.sum()


def sung(file, a):
    """The seconds of a track where the vocals are over 5% of the mix, kept beside it."""
    path = f"{file}.sung.npy"
    if os.path.exists(path):
        return np.load(path)
    x = a.every(441).reshape(-1, 4, 2)
    w = len(x) // 100 * 100
    vox = (x[:w, 3] ** 2).sum(-1).reshape(-1, 100).sum(1)
    mix = (x[:w].sum(1) ** 2).sum(-1).reshape(-1, 100).sum(1)
    s = np.flatnonzero(vox > 0.05 * (mix + 1e-9)).astype(np.int32)
    np.save(path, s)
    return s


def crop(tracks, rng, seg, stem, sung=False):
    """Stem `stem` (or all four, None) of `seg` frames somewhere in a track,
    or (`sung`) around a second where someone sings."""
    if sung:
        i = rng.choice(len(tracks.arrays), p=tracks.p_sung)
        a = tracks.arrays[i]
        centre = int((rng.choice(tracks.sung[i]) + rng.random()) * lite.SR)
        off = int(np.clip(centre - rng.integers(0, seg), 0, max(len(a) - seg, 0)))
    else:
        i = rng.choice(len(tracks.arrays), p=tracks.p)
        a = tracks.arrays[i]
        off = rng.integers(0, max(len(a) - seg, 1))
    x = a.read(off, seg, stem)
    if len(x) < seg:
        x = np.pad(x, ((0, seg - len(x)), (0, 0)))
    x = x.reshape(seg, -1, 2).transpose(1, 2, 0)
    return x if stem is None else x[0]


def example(tracks, rng, seg):
    """Four stems (4, 2, seg), from one place or (half the time) four, at
    random levels, a stem silent now and then, channels swapped. Vocals come
    from where someone sings most of the time: in the library they are few."""
    while True:
        if rng.random() < 0.5:
            s = crop(tracks, rng, seg, None, sung=rng.random() < 0.6)
        else:
            s = np.stack([crop(tracks, rng, seg, k, sung=k == 3 and rng.random() < 0.8) for k in range(4)])
        s = s * rng.uniform(0.6, 1.2, (4, 1, 1)).astype(np.float32)
        s[rng.random(4) < 0.05] = 0
        swap = rng.random(4) < 0.5
        s[swap] = s[swap][:, ::-1]
        if rng.random() < 0.5:
            s = -s
        if np.sqrt(np.mean(s.sum(0) ** 2)) > 1e-3:
            return s


def batches(tracks, batch, seg, seed):
    q = queue.Queue(maxsize=6)

    def work(k):
        rng = np.random.default_rng(seed * 100 + k)
        while True:
            q.put(np.stack([example(tracks, rng, seg) for _ in range(batch)]))

    for k in range(3):
        threading.Thread(target=work, args=(k,), daemon=True).start()
    while True:
        yield q.get()


def loss_fn(model, stems):
    """L1 on the waveforms and on two spectra, the four stems (other: the rest)."""
    mix = stems.sum(1)
    est = model(mix)
    est = mx.concatenate([est[:, :2], (mix - est.sum(1))[:, None], est[:, 2:]], axis=1)
    loss = mx.abs(est - stems).mean()
    for hop in (lite.HOP, 256):
        d = lite.stft(est, hop) - lite.stft(stems, hop)
        loss = loss + (mx.abs(mx.real(d)) + mx.abs(mx.imag(d))).mean()
    return loss


def validate(model, tracks, seconds=20, segment=6.0):
    """SDR against the teacher a stem, on three excerpts a held-out track; a
    stem 20 dB under the mix there (no vocals, say) is left out."""
    seg = int(seconds * lite.SR)
    got = {s: [] for s in ["drums", "bass", "other", "vocals"]}
    for a in tracks.arrays:
        for at in (0.25, 0.5, 0.75):
            off = int((len(a) - seg) * at)
            x = a.read(off, seg).reshape(-1, 4, 2).transpose(1, 2, 0)
            mix = x.sum(0)
            y = lite.separate(model, mix, seconds=segment)
            est = {"drums": y[0], "bass": y[1], "vocals": y[2], "other": mix - y.sum(0)}
            for k, name in enumerate(["drums", "bass", "other", "vocals"]):
                if np.sum(x[k] ** 2) > 0.01 * np.sum(mix**2):
                    got[name].append(lite.sdr(x[k], est[name]))
    return {k: float(np.mean(v)) for k, v in got.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=60000)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seconds", type=float, default=6.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--every", type=int, default=2000)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--depth", type=int, default=6)
    ap.add_argument("--heads", type=int, default=1)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--mult", type=int, default=2)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--ratio", action="store_true", help="masks sharing each bin among the four sources")
    ap.add_argument("--level", action="store_true", help="each band's loudness as one more input")
    ap.add_argument("--low", type=int, default=8, help="width in bins of the bands below 689 Hz")
    ap.add_argument("--mid", type=int, default=16, help="width in bins of the bands from 689 to 2067 Hz")
    ap.add_argument("--data", default=DATA, help="the teacher's tracks: teacher.py's folder, or one whose index.tsv keeps only some")
    ap.add_argument("--extra", help="more tracks in teacher.py's form, all trained on (musdb.py)")
    ap.add_argument("--share", type=float, default=0.5, help="of the draws from --extra")
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mx.random.seed(a.seed)
    model = lite.Lite(dim=a.dim, depth=a.depth, heads=a.heads, head_dim=a.head_dim, mult=a.mult, hidden=a.hidden, ratio=int(a.ratio), level=int(a.level), low=a.low, mid=a.mid)
    n_params = sum(v.size for _, v in tree_flatten(model.parameters()))
    print(f"{n_params / 1e6:.2f} M parameters, {lite.flops(model) / 1e9:.2f} G multiply-adds a second of audio", flush=True)
    sched = optim.join_schedules(
        [optim.linear_schedule(1e-7, a.lr, a.warmup), optim.cosine_decay(a.lr, a.steps - a.warmup, a.lr * 0.02)], [a.warmup]
    )
    opt = optim.AdamW(sched, betas=[0.9, 0.99], weight_decay=0.01)
    start = 0
    if a.resume and os.path.exists(f"{a.out}/last.safetensors"):
        model.load_weights(f"{a.out}/last.safetensors")
        meta = json.load(open(f"{a.out}/last.json"))
        start = meta["step"]
        opt.init(model.trainable_parameters())
        opt.state["step"] = mx.array(start, mx.uint64)
        print(f"resumed at step {start}", flush=True)
    if a.bf16:
        model.set_dtype(mx.bfloat16)

    state = [model.state, opt.state]
    loss_and_grad = nn.value_and_grad(model, loss_fn)

    def step(x):
        loss, grads = loss_and_grad(model, x)
        grads, norm = optim.clip_grad_norm(grads, 5.0)
        opt.update(model, grads)
        return loss, norm

    step = mx.compile(step, inputs=state, outputs=state)
    train, held = Tracks(a.data, False, a.extra, a.share), Tracks(a.data, True)
    print(f"{len(train.names)} tracks to train on, {len(held.names)} held out", flush=True)
    data = batches(train, a.batch, int(a.seconds * lite.SR), a.seed)
    best = json.load(open(f"{a.out}/best.json"))["sdr"] if os.path.exists(f"{a.out}/best.json") else -99
    losses, t0 = [], time.time()
    for i in range(start, a.steps):
        x = mx.array(next(data))
        if a.bf16:
            x = x.astype(mx.bfloat16)
        loss, norm = step(x)
        mx.eval(state, loss)
        losses.append(loss.item())
        if (i + 1) % 100 == 0:
            print(f"step {i + 1} loss {np.mean(losses):.4f} norm {norm.item():.2f} lr {sched(opt.state['step']).item():.2e} {(time.time() - t0) / 100:.3f} s/step", flush=True)
            losses, t0 = [], time.time()
        if (i + 1) % a.every == 0 or i + 1 == a.steps:
            model.eval()
            v = validate(model, held)
            model.train()
            mean = float(np.mean(list(v.values())))
            print(f"step {i + 1} SDR vs teacher {mean:.2f} dB: " + ", ".join(f"{k} {x:.2f}" for k, x in v.items()), flush=True)
            meta = dict(step=i + 1, sdr=mean, per_stem=v, config=model.config)
            model.save_weights(f"{a.out}/last.safetensors")
            json.dump(meta, open(f"{a.out}/last.json", "w"))
            if mean > best:
                best = mean
                model.save_weights(f"{a.out}/best.safetensors")
                json.dump(meta, open(f"{a.out}/best.json", "w"))
            t0 = time.time()


if __name__ == "__main__":
    main()
