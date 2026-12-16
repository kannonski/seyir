"""The CPU stem model: a small band-split transformer (after BS-RoFormer, Lu et
al. 2023) that masks the mix's spectrum for drums, bass and vocals; the rest
of the track is "other", as seyir's decks play it.

Its spectrum is 4096 points, hop 1024, cut into bands narrow at the bottom and
wide at the top. Each band becomes one token a frame; layers take turns
attending along time (within a band) and across bands (within a frame).
"""
import math
from itertools import groupby
import mlx.core as mx
import mlx.nn as nn

SR = 44100
N_FFT = 4096
HOP = 1024
BINS = N_FFT // 2 + 1
WIDTHS = [8] * 8 + [16] * 8 + [32] * 6 + [64] * 4 + [128] * 4 + [256] * 3 + [129]
assert sum(WIDTHS) == BINS
# Bands of a width share one batched matrix product: (width, how many).
GROUPS = [(w, len(list(g))) for w, g in groupby(WIDTHS)]
STEMS = ["drums", "bass", "vocals"]


def window():
    return 0.5 - 0.5 * mx.cos(2 * math.pi * mx.arange(N_FFT) / N_FFT)


def stft(x, hop=HOP):
    """(..., n) -> complex (..., frames, 2 hop + 1), a window of 4 hops centred on zeros."""
    *lead, n = x.shape
    n_fft = 4 * hop
    frames = n // hop + 1
    pad_l = n_fft // 2
    x = mx.pad(x, [(0, 0)] * len(lead) + [(pad_l, (frames + 3) * hop - n - pad_l)])
    h = x.reshape(*lead, frames + 3, hop)
    f = mx.concatenate([h[..., i : i + frames, :] for i in range(4)], axis=-1)
    w = 0.5 - 0.5 * mx.cos(2 * math.pi * mx.arange(n_fft) / n_fft)
    return mx.fft.rfft(f * w, axis=-1)


def _overlap_add(p, lead):
    nd = len(lead)
    y = sum(mx.pad(p[..., i, :], [(0, 0)] * nd + [(i, 3 - i), (0, 0)]) for i in range(4))
    return y.reshape(*lead, -1)


def istft(s, n):
    """complex (..., frames, BINS) -> (..., n)."""
    *lead, frames, _ = s.shape
    w = window()
    y = _overlap_add((mx.fft.irfft(s, n=N_FFT, axis=-1) * w).reshape(*lead, frames, 4, HOP), lead)
    norm = _overlap_add(mx.broadcast_to((w * w).reshape(4, HOP), (frames, 4, HOP)), [])
    return (y / mx.maximum(norm, 1e-8))[..., N_FFT // 2 : N_FFT // 2 + n]


class Attention(nn.Module):
    def __init__(self, dim, heads, head_dim):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        self.qkv = nn.Linear(dim, 3 * heads * head_dim, bias=False)
        self.out = nn.Linear(heads * head_dim, dim, bias=False)
        self.rope = nn.RoPE(head_dim)

    def __call__(self, x):
        n, l, _ = x.shape
        q, k, v = self.qkv(x).reshape(n, l, 3, self.heads, self.head_dim).transpose(2, 0, 3, 1, 4)
        o = mx.fast.scaled_dot_product_attention(self.rope(q), self.rope(k), v, scale=self.head_dim**-0.5)
        return self.out(o.transpose(0, 2, 1, 3).reshape(n, l, -1))


class Layer(nn.Module):
    def __init__(self, dim, heads, head_dim, mult):
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(dim), nn.RMSNorm(dim)
        self.attn = Attention(dim, heads, head_dim)
        self.ff1, self.ff2 = nn.Linear(dim, dim * mult), nn.Linear(dim * mult, dim)

    def __call__(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ff2(nn.gelu(self.ff1(self.norm2(x))))


class BandLinear(nn.Module):
    """A linear map of its own for each band: (bands, rows, ins) -> (bands, rows, outs)."""

    def __init__(self, n, ins, outs):
        super().__init__()
        self.weight = mx.random.uniform(-1, 1, (n, ins, outs)) * ins**-0.5
        self.bias = mx.zeros((n, 1, outs))

    def __call__(self, x):
        return x @ self.weight + self.bias


class Lite(nn.Module):
    def __init__(self, dim=64, depth=6, heads=1, head_dim=64, mult=2, hidden=128, ratio=0, level=0, low=8, mid=16):
        """`ratio`: masks that share each bin of the mix among drums, bass, vocals
        and other (a softmax), its phase kept; else a complex mask a stem.
        `level`: each band's loudness, which its normalisation takes away, as one more input.
        `low`, `mid`: the width in bins of the bands below 689 Hz and up to 2067 Hz."""
        super().__init__()
        self.config = dict(dim=dim, depth=depth, heads=heads, head_dim=head_dim, mult=mult, hidden=hidden, ratio=ratio, level=level, low=low, mid=mid)
        self.groups = groups(low, mid)
        self.k = sum(n for _, n in self.groups)
        self.norm_in = [mx.ones((n, 1, 4 * w)) for w, n in self.groups]
        self.inp = [BandLinear(n, 4 * w + level, dim) for w, n in self.groups]
        self.time = [Layer(dim, heads, head_dim, mult) for _ in range(depth)]
        self.band = [Layer(dim, heads, head_dim, mult) for _ in range(depth)]
        self.norm_out = nn.RMSNorm(dim)
        self.dec1 = [BandLinear(n, dim, hidden) for w, n in self.groups]
        self.dec2 = [BandLinear(n, hidden, w * per_bin(ratio)) for w, n in self.groups]

    def masks(self, spec):
        """complex (B, 2, T, BINS) -> real (B, T, BINS, stems, 2 channels, re/im),
        or for `ratio` (B, T, BINS, stems and other, 2 channels), summing to 1."""
        b, _, t, _ = spec.shape
        f = mx.stack([mx.real(spec), mx.imag(spec)], axis=-1).transpose(0, 2, 3, 1, 4).reshape(b * t, BINS, 4)
        tokens, at = [], 0
        for (w, n), g, lin in zip(self.groups, self.norm_in, self.inp):
            x = f[:, at : at + w * n].reshape(b * t, n, 4 * w).transpose(1, 0, 2)
            ms = mx.mean(x * x, axis=-1, keepdims=True) + 1e-8
            x = x * mx.rsqrt(ms) * g
            if self.config["level"]:
                x = mx.concatenate([x, mx.log(ms) / 10], axis=-1)
            tokens.append(lin(x))
            at += w * n
        k = self.k
        x = mx.concatenate(tokens, axis=0).reshape(k, b, t, -1).transpose(1, 0, 2, 3)
        d = x.shape[-1]
        for time, band in zip(self.time, self.band):
            x = time(x.reshape(b * k, t, d)).reshape(b, k, t, d).transpose(0, 2, 1, 3)
            x = band(x.reshape(b * t, k, d)).reshape(b, t, k, d).transpose(0, 2, 1, 3)
        x = self.norm_out(x).transpose(1, 0, 2, 3).reshape(k, b * t, d)
        out, at = [], 0
        for (w, n), d1, d2 in zip(self.groups, self.dec1, self.dec2):
            y = d2(nn.gelu(d1(x[at : at + n])))
            out.append(y.reshape(n, b, t, w, -1).transpose(1, 2, 0, 3, 4).reshape(b, t, n * w, -1))
            at += n
        y = mx.concatenate(out, axis=2)
        if self.config["ratio"]:
            return mx.softmax(y.reshape(b, t, BINS, len(STEMS) + 1, 2), axis=3)
        return y.reshape(b, t, BINS, len(STEMS), 2, 2)

    def __call__(self, mix):
        """(B, 2, n) -> (B, stems, 2, n): drums, bass, vocals."""
        n = mix.shape[-1]
        spec = stft(mix)
        m = self.masks(spec)
        x = spec.transpose(0, 2, 3, 1)[:, :, :, None, :]
        if self.config["ratio"]:
            est = m[:, :, :, : len(STEMS)] * x
        else:
            re, im = mx.real(x), mx.imag(x)
            mr, mi = m[..., 0], m[..., 1]
            est = (mr * re - mi * im) + 1j * (mr * im + mi * re)
        return istft(est.transpose(0, 3, 4, 1, 2), n)


def groups(low=8, mid=16):
    """(width, how many) for the bands: bins 0-63 in `low`-bin bands, 64-191 in `mid`-bin ones."""
    widths = [low] * (64 // low) + [mid] * (128 // mid) + WIDTHS[16:]
    return [(w, len(list(g))) for w, g in groupby(widths)]


def per_bin(ratio):
    """The decoder's outputs a bin: a mask a source and channel (re and im each, if complex)."""
    return (len(STEMS) + 1) * 2 if ratio else len(STEMS) * 4


def flops(model, seconds=1.0):
    """Multiply-adds a second of audio, the matrix products only."""
    c = model.config
    t = seconds * SR / HOP
    k = sum(n for _, n in groups(c.get("low", 8), c.get("mid", 16)))
    inner = c["heads"] * c["head_dim"]
    per_layer = 4 * c["dim"] * inner + 2 * c["dim"] * c["dim"] * c["mult"]
    seg = 6 * SR / HOP
    attn_time = 2 * seg * inner
    attn_band = 2 * k * inner
    core = c["depth"] * k * (2 * per_layer + attn_time + attn_band)
    io = 4 * BINS * c["dim"] + k * c["dim"] * c["hidden"] + BINS * per_bin(c.get("ratio", 0)) * c["hidden"]
    return t * (core + io)


def separate(model, mix, seconds=6.0, overlap=0.25, batch=8):
    """(2, n) float32 numpy -> (stems, 2, n): segments of `seconds`, crossfaded
    linearly where they overlap (none at the track's ends)."""
    import numpy as np

    seg = int(seconds * SR)
    step = int(seg * (1 - overlap))
    fade = seg - step
    n = mix.shape[-1]
    starts = list(range(0, max(n - fade, 1), step))
    padded = np.zeros((2, starts[-1] + seg), np.float32)
    padded[:, :n] = mix
    ramp = np.ones(seg, np.float32)
    ramp[:fade] = np.linspace(0, 1, fade + 2, dtype=np.float32)[1:-1]
    ramp[-fade:] = ramp[:fade][::-1]
    out = np.zeros((len(STEMS), 2, padded.shape[-1]), np.float32)
    weight = np.zeros(padded.shape[-1], np.float32)
    for i in range(0, len(starts), batch):
        group = starts[i : i + batch]
        x = mx.array(np.stack([padded[:, s : s + seg] for s in group]))
        y = np.array(model(x))
        for s, z in zip(group, y):
            w = ramp.copy()
            if s == 0:
                w[:fade] = 1
            if s == starts[-1]:
                w[-fade:] = 1
            out[..., s : s + seg] += z * w
            weight[s : s + seg] += w
    return out[..., :n] / np.maximum(weight[:n], 1e-8)


def sdr(ref, est):
    """MSST's: the reference's energy over the error's, in dB."""
    import numpy as np

    return 10 * np.log10((np.sum(ref**2) + 1e-8) / (np.sum((ref - est) ** 2) + 1e-8))


def formula_weights(model):
    """Each tensor along a sine, its phase from its name: the weights
    zig/stems/lite.zig's test builds too."""
    import numpy as np
    from mlx.utils import tree_flatten, tree_unflatten

    out = []
    for name, p in tree_flatten(model.parameters()):
        v = np.sin(0.37 * np.arange(p.size, dtype=np.float64) + sum(name.encode()) % 97).astype(np.float32)
        norm = name.endswith("norm1.weight") or name.endswith("norm2.weight") or name.startswith("norm_")
        fan = p.shape[-2] if p.ndim >= 2 else 1
        w = 1 + np.float32(0.1) * v if norm else v / np.float32(np.sqrt(fan))
        out.append((name, mx.array(w.reshape(p.shape))))
    model.update(tree_unflatten(out))
