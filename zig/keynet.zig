//! Key from a small network: S-KEY's ChromaNet with S-KEY's own weights in
//! keynet.bin (Deezer, MIT licence, github.com/deezer/skey; exported by
//! scripts/skey-keynet.py). Its front end, torchaudio's resampler then
//! nnAudio's VQT on a log scale, is ported operation for operation so the
//! features match the ones it was trained on.

const std = @import("std");
const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const sample_rate = 22050;
const hop = 512;
const n_bins = 99;
const crop = 84;
const octaves = 9;
/// CQT kernel length: Q·fs/f is the same at every octave, so are the kernels.
const taps = 128;
const lowpass_taps = 256;

pub const Key = struct {
    /// Pitch class of the tonic, C = 0.
    tonic: u4,
    minor: bool,
    /// The network's probability for this key.
    confidence: f32,
};

/// The key of `mono` at `sr`, or null when it is too short for the network
/// (128 frames of 512 samples at 22.05 kHz, about 3 s).
pub fn estimate(gpa: Allocator, io: Io, mono: []const f32, sr: u32) !?Key {
    // Longer tracks are judged on their middle ten minutes: this bounds time and memory on long mixes.
    const span = @min(mono.len, 600 * @as(usize, sr));
    const wave = try resample(gpa, io, mono[(mono.len - span) / 2 ..][0..span], sr, sample_rate);
    defer gpa.free(wave);
    var peak: f32 = 0;
    for (wave) |v| peak = @max(peak, @abs(v));
    peak = @max(peak, 1e-9);
    for (wave) |*v| v.* /= peak;
    const frames = wave.len / hop + 1;
    if (frames < 128) return null;
    const feat = try gpa.alloc(f32, n_bins * frames);
    defer gpa.free(feat);
    try features(gpa, io, wave, feat);
    const z = try logits(gpa, io, feat[0 .. crop * frames], frames);
    var best: usize = 0;
    for (z, 0..) |v, i| if (v > z[best]) {
        best = i;
    };
    var sum: f32 = 0;
    for (z) |v| sum += @exp(v - z[best]);
    // S-KEY's order: output i is the major on pitch class i + 9 (bin 0 is A0), from 12 on the minor on i + 11.
    return .{ .tonic = @intCast((best % 12 + @as(usize, if (best >= 12) 11 else 9)) % 12), .minor = best >= 12, .confidence = 1 / sum };
}

/// torchaudio.functional.resample with its defaults: Hann-windowed sinc,
/// 6 zero crossings, rolloff 0.99.
pub fn resample(gpa: Allocator, io: Io, x: []const f32, from: u32, to: u32) ![]f32 {
    if (from == to) return gpa.dupe(f32, x);
    const g = std.math.gcd(from, to);
    const orig: usize = from / g;
    const new: usize = to / g;
    const of: f64 = @floatFromInt(orig);
    const base = @as(f64, @floatFromInt(@min(orig, new))) * 0.99;
    const width: usize = @intFromFloat(@ceil(6 * of / base));
    const len = 2 * width + orig;
    const kern = try gpa.alloc(f32, new * len);
    defer gpa.free(kern);
    const span = try gpa.alloc([2]usize, new);
    defer gpa.free(span);
    for (0..new, span) |p, *s| {
        // torch computes -p/new in f32 before adding the f64 tap offsets.
        const tp: f64 = -@as(f32, @floatFromInt(p)) / @as(f32, @floatFromInt(new));
        s.* = .{ len, 0 };
        for (0..len) |k| {
            const t0 = (tp + (@as(f64, @floatFromInt(k)) - @as(f64, @floatFromInt(width))) / of) * base;
            const t = std.math.clamp(t0, -6, 6);
            const c = @cos(t * std.math.pi / 6 / 2);
            const tpi = t * std.math.pi;
            const sinc: f64 = if (tpi == 0) 1 else @sin(tpi) / tpi;
            const v: f32 = @floatCast(sinc * (c * c * (base / of)));
            kern[p * len + k] = v;
            if (v != 0) s.* = .{ @min(s[0], k), k + 1 };
        }
    }
    const xp = try gpa.alloc(f32, x.len + 2 * width + orig);
    defer gpa.free(xp);
    @memset(xp, 0);
    @memcpy(xp[width..][0..x.len], x);
    const out = try gpa.alloc(f32, (new * x.len + orig - 1) / orig);
    errdefer gpa.free(out);
    try split(io, out.len, 1 << 16, resamplePart, .{ xp, kern, span, orig, new, out });
    return out;
}

fn resamplePart(xp: []const f32, kern: []const f32, span: []const [2]usize, orig: usize, new: usize, out: []f32, lo: usize, hi: usize) void {
    const len = kern.len / new;
    for (out[lo..hi], lo..) |*o, i| {
        const p = i % new;
        const at = i / new * orig;
        var acc: f32 = 0;
        for (span[p][0]..span[p][1]) |k| acc += kern[p * len + k] * xp[at + k];
        o.* = acc;
    }
}

const Front = struct {
    re: [12][taps]f32,
    im: [12][taps]f32,
    lowpass: [lowpass_taps]f32,
    scale: [n_bins]f32,

    /// nnAudio's VQT(fmin=27.5, n_bins=99, bins_per_octave=12, gamma=0) as
    /// S-KEY builds it: create_cqt_kernels for the top octave, its anti-alias
    /// filter (scipy firwin2), and the librosa normalisation.
    fn init() Front {
        var f: Front = undefined;
        const q = 1 / (std.math.pow(f64, 2, 1.0 / 12.0) - 1);
        const fmax_t = 27.5 * std.math.pow(f64, 2, octaves - 1) * std.math.pow(f64, 2, @as(f64, n_bins % 12 - 1) / 12.0);
        const fmin_t = fmax_t / std.math.pow(f64, 2, 1 - 1.0 / 12.0);
        for (0..12) |k| {
            const freq = fmin_t * std.math.pow(f64, 2, @as(f64, @floatFromInt(k)) / 12);
            const l = @ceil(q * sample_rate / freq);
            const n: usize = @intFromFloat(l);
            const start: usize = @as(usize, @intFromFloat(@ceil(taps / 2.0 - l / 2))) - @intFromBool(n % 2 == 1);
            var re: [taps]f64 = @splat(0);
            var im: [taps]f64 = @splat(0);
            var norm: f64 = 0;
            const step = 2 * std.math.pi / l;
            for (0..n) |i| {
                const w = 0.5 + 0.5 * @cos(@as(f64, @floatFromInt(i)) * step - std.math.pi);
                const m = @floor(-l / 2) + @as(f64, @floatFromInt(i));
                const th = m * 2 * std.math.pi * freq / sample_rate;
                re[start + i] = w * @cos(th) / l;
                im[start + i] = w * @sin(th) / l;
                norm += std.math.hypot(re[start + i], im[start + i]);
            }
            for (0..taps) |i| {
                f.re[k][i] = @floatCast(re[i] / norm);
                f.im[k][i] = @floatCast(im[i] / norm);
            }
        }

        // firwin2(256, [0, .5/1.001, .5·1.001, 1], [1, 1, 0, 0]): gains on 257
        // points, delayed by 127.5 taps, inverse real FFT, Hamming window.
        const pass = 0.5 / 1.001;
        const stop = 0.5 * 1.001;
        const nf = 257;
        var gain: [nf]f64 = undefined;
        for (&gain, 0..) |*g, k| {
            const x = @as(f64, @floatFromInt(k)) / (nf - 1);
            g.* = if (x <= pass) 1 else if (x >= stop) 0 else (stop - x) / (stop - pass);
        }
        const n_full = 2 * (nf - 1);
        for (0..lowpass_taps) |t| {
            var acc: f64 = gain[0];
            for (1..nf - 1) |k| {
                const x = @as(f64, @floatFromInt(k)) / (nf - 1);
                const delay = -@as(f64, lowpass_taps - 1) / 2.0 * std.math.pi * x;
                const ang = delay + 2 * std.math.pi * @as(f64, @floatFromInt(k * t % n_full)) / n_full;
                acc += 2 * gain[k] * @cos(ang);
            }
            const ham = 0.54 - 0.46 * @cos(2 * std.math.pi * @as(f64, @floatFromInt(t)) / (lowpass_taps - 1));
            f.lowpass[t] = @floatCast(acc / n_full * ham);
        }

        for (&f.scale, 0..) |*s, b| {
            const freq = 27.5 * std.math.pow(f64, 2, @as(f64, @floatFromInt(b)) / 12);
            s.* = @sqrt(@as(f32, @floatCast(@ceil(q * sample_rate / freq))));
        }
        return f;
    }
};

const front = blk: {
    @setEvalBranchQuota(10_000_000);
    break :blk Front.init();
};

/// Log-VQT of `wave` (22.05 kHz) into `out`, bins × frames row-major: nine
/// octaves, each a strided correlation with the same twelve kernels after
/// halving the rate, then 10·log10, an 80 dB floor below the peak, /80 + 1.
pub fn features(gpa: Allocator, io: Io, wave: []const f32, out: []f32) !void {
    const frames = out.len / n_bins;
    var x: []f32 = try gpa.dupe(f32, wave);
    defer gpa.free(x);
    const pad = taps / 2;
    for (0..octaves) |i| {
        if (i > 0) {
            const y = try halve(gpa, io, x);
            gpa.free(x);
            x = y;
        }
        const xp = try gpa.alloc(f32, x.len + 2 * pad);
        defer gpa.free(xp);
        @memcpy(xp[pad..][0..x.len], x);
        for (0..pad) |m| xp[m] = x[reflect(@as(isize, @intCast(m)) - pad, x.len)];
        for (pad + x.len..xp.len) |m| xp[m] = x[reflect(@as(isize, @intCast(m)) - pad, x.len)];
        const n = @min(frames, x.len / (@as(usize, hop) >> @intCast(i)) + 1);
        try split(io, n, 1024, octave, .{ xp, i, out, frames });
        if (n < frames) for (0..12) |k| {
            const b = (octaves - 1 - i) * 12 + k;
            if (b >= 12 * octaves - n_bins) @memset(out[(b - (12 * octaves - n_bins)) * frames + n ..][0 .. frames - n], 0);
        };
    }
    var top: f32 = -std.math.inf(f32);
    for (out) |*v| {
        v.* = 10 * @log10(@max(v.*, 1e-10));
        top = @max(top, v.*);
    }
    for (out) |*v| v.* = @max(v.*, top - 80) * (1.0 / 80.0) + 1;
}

/// Frames lo..hi of octave `i` from its reflect-padded signal `xp`.
fn octave(xp: []const f32, i: usize, out: []f32, frames: usize, lo: usize, hi: usize) void {
    const h = @as(usize, hop) >> @intCast(i);
    for (lo..hi) |t| {
        const seg: *const [taps]f32 = xp[t * h ..][0..taps];
        for (0..12) |k| {
            const b = (octaves - 1 - i) * 12 + k;
            if (b < 12 * octaves - n_bins) continue;
            const re = dot(taps, &front.re[k], seg);
            const im = dot(taps, &front.im[k], seg);
            out[(b - (12 * octaves - n_bins)) * frames + t] = @sqrt(re * re + im * im) * front.scale[b - (12 * octaves - n_bins)];
        }
    }
}

fn reflect(i: isize, n: usize) usize {
    const last: isize = @intCast(n - 1);
    var j = i;
    if (j < 0) j = -j;
    if (j > last) j = 2 * last - j;
    return @intCast(std.math.clamp(j, 0, last));
}

fn dot(comptime n: usize, a: *const [n]f32, b: *const [n]f32) f32 {
    const V = @Vector(16, f32);
    var acc: V = @splat(0);
    inline for (0..n / 16) |i| acc += @as(V, a[i * 16 ..][0..16].*) * @as(V, b[i * 16 ..][0..16].*);
    return @reduce(.Add, acc);
}

/// nnAudio's downsampling_by_2: the low-pass, stride 2, zero padding 127.
fn halve(gpa: Allocator, io: Io, x: []const f32) ![]f32 {
    const n = if (x.len >= 2) (x.len - 2) / 2 + 1 else 0;
    const xp = try gpa.alloc(f32, 2 * n + lowpass_taps);
    defer gpa.free(xp);
    @memset(xp, 0);
    @memcpy(xp[(lowpass_taps - 1) / 2 ..][0..x.len], x);
    const y = try gpa.alloc(f32, n);
    errdefer gpa.free(y);
    try split(io, n, 1 << 16, halvePart, .{ xp, y });
    return y;
}

fn halvePart(xp: []const f32, y: []f32, lo: usize, hi: usize) void {
    for (y[lo..hi], lo..) |*o, j| o.* = dot(lowpass_taps, &front.lowpass, xp[2 * j ..][0..lowpass_taps]);
}

/// `func(args ++ .{ lo, hi })` over 0..n in up to sixteen parts of at least
/// `min` each: more than the fast cores, so the slow ones take less.
fn split(io: Io, n: usize, min: usize, comptime func: anytype, args: anytype) !void {
    const parts = std.math.clamp(n / min, 1, 16);
    var g: Io.Group = .init;
    defer g.cancel(io);
    for (0..parts) |i| g.async(io, func, args ++ .{ n * i / parts, n * (i + 1) / parts });
    try g.await(io);
}

// ---- the network ----

const channels = [7]usize{ 2, 3, 40, 40, 30, 10, 3 };
const kernels = [7]usize{ 7, 7, 7, 7, 7, 5, 5 };

const blob = @embedFile("keynet.bin");
const n_weights = std.mem.readInt(u32, blob[4..8], .little);
const weights: [n_weights]f32 = @bitCast(@as(*const [4 * n_weights]u8, blob[8..][0 .. 4 * n_weights]).*);

const Layer = struct {
    cin: usize,
    c: usize,
    k: usize,
    /// Time downsampling: LayerNorm, (1, 2) conv with stride 2, GELU.
    td_w: []const f32,
    td_b: []const f32,
    /// ConvNeXt: depthwise k×k, LayerNorm, C → 4C → C, layer scale, residual.
    dw_w: []const f32,
    dw_b: []const f32,
    pw1_w: []const f32,
    pw1_b: []const f32,
    pw2_w: []const f32,
    pw2_b: []const f32,
    gamma: []const f32,
};

const net = blk: {
    std.debug.assert(std.mem.eql(u8, blob[0..4], "DJKN") and @import("builtin").cpu.arch.endian() == .little);
    var off: usize = 0;
    var ls: [7]Layer = undefined;
    var cin: usize = 1;
    for (&ls, channels, kernels) |*l, c, k| {
        const sizes = [_]usize{ c * cin * 2, c, c * k * k, c, 4 * c * c, 4 * c, 4 * c * c, c, c };
        var parts: [sizes.len][]const f32 = undefined;
        for (&parts, sizes) |*p, s| {
            p.* = weights[off..][0..s];
            off += s;
        }
        l.* = .{ .cin = cin, .c = c, .k = k, .td_w = parts[0], .td_b = parts[1], .dw_w = parts[2], .dw_b = parts[3], .pw1_w = parts[4], .pw1_b = parts[5], .pw2_w = parts[6], .pw2_b = parts[7], .gamma = parts[8] };
        cin = c;
    }
    const cls_w = weights[off..][0 .. 2 * cin];
    const cls_b = weights[off + 2 * cin ..][0..2];
    const bn_mean = weights[off + 2 * cin + 2 ..][0..2];
    const bn_var = weights[off + 2 * cin + 4 ..][0..2];
    std.debug.assert(off + 2 * cin + 6 == n_weights);
    const layers = ls;
    break :blk Net{ .layers = layers, .cls_w = cls_w, .cls_b = cls_b, .bn_mean = bn_mean, .bn_var = bn_var };
};

const Net = struct {
    layers: [7]Layer,
    cls_w: []const f32,
    cls_b: *const [2]f32,
    bn_mean: *const [2]f32,
    bn_var: *const [2]f32,
};

/// The network's 24 outputs (before softmax) for `x`, crop bins × `frames`.
pub fn logits(gpa: Allocator, io: Io, x: []const f32, frames: usize) ![24]f32 {
    var t = frames;
    var a = try gpa.dupe(f32, x);
    defer gpa.free(a);
    for (&net.layers) |*l| {
        const tn = t / 2;
        const next = try gpa.alloc(f32, l.c * crop * tn);
        try downsample(gpa, io, l, a, t, next, tn);
        gpa.free(a);
        a = next;
        t = tn;
        try convnext(gpa, io, l, a, t);
    }
    var z: [24]f32 = undefined;
    const c = net.layers[6].c;
    const plane = crop * t;
    var pooled: [3][12]f32 = undefined;
    for (0..c) |ch| for (0..12) |k| {
        var s: f32 = 0;
        for (0..crop / 12) |j| for (a[ch * plane + (j * 12 + k) * t ..][0..t]) |v| {
            s += v;
        };
        pooled[ch][k] = s / @as(f32, @floatFromInt(plane / 12));
    };
    for (0..2) |o| for (0..12) |k| {
        var s = net.cls_b[o];
        for (0..c) |ch| s += net.cls_w[o * c + ch] * pooled[ch][k];
        z[o * 12 + k] = (s - net.bn_mean[o]) / @sqrt(net.bn_var[o] + 1e-5);
    };
    return z;
}

/// Mean and 1/sqrt(var + 1e-5) over the whole tensor, as layer_norm(x, x.shape[1:]).
fn moments(io: Io, x: []const f32) ![2]f32 {
    const n: f64 = @floatFromInt(x.len);
    const parts = std.math.clamp(x.len / (1 << 16), 1, 8);
    var sums: [8]f64 = undefined;
    var m: ?f64 = null;
    var q: f64 = 0;
    for (0..2) |pass| {
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..parts) |i| g.async(io, sumPart, .{ x[x.len * i / parts .. x.len * (i + 1) / parts], m, &sums[i] });
        try g.await(io);
        var t: f64 = 0;
        for (sums[0..parts]) |v| t += v;
        if (pass == 0) m = t / n else q = t;
    }
    return .{ @floatCast(m.?), @floatCast(1 / @sqrt(q / n + 1e-5)) };
}

/// The sum of `x`, or of its squares about `mean`.
fn sumPart(x: []const f32, mean: ?f64, out: *f64) void {
    var s: f64 = 0;
    if (mean) |m| {
        for (x) |v| s += (v - m) * (v - m);
    } else for (x) |v| {
        s += v;
    }
    out.* = s;
}

/// LayerNorm folded into the strided conv, then GELU.
fn downsample(gpa: Allocator, io: Io, l: *const Layer, x: []const f32, t: usize, out: []f32, tn: usize) !void {
    const mi = try moments(io, x);
    const w = try gpa.alloc(f32, l.td_w.len);
    defer gpa.free(w);
    const b = try gpa.alloc(f32, l.c);
    defer gpa.free(b);
    for (w, l.td_w) |*o, v| o.* = v * mi[1];
    for (b, 0..) |*o, c| {
        o.* = l.td_b[c];
        for (w[c * l.cin * 2 ..][0 .. l.cin * 2]) |v| o.* -= mi[0] * v;
    }
    try split(io, l.c * crop, 8, downsampleRows, .{ l.cin, w, b, x, t, out, tn });
}

fn downsampleRows(cin: usize, w: []const f32, b: []const f32, x: []const f32, t: usize, out: []f32, tn: usize, lo: usize, hi: usize) void {
    const even = comptime std.simd.iota(i32, lanes) * @as(@Vector(lanes, i32), @splat(2));
    const odd = comptime even + @as(@Vector(lanes, i32), @splat(1));
    for (lo..hi) |r| {
        const o = r / crop;
        const dst = out[r * tn ..][0..tn];
        const ws = w[o * cin * 2 ..][0 .. cin * 2];
        var i: usize = 0;
        while (i + lanes <= tn) : (i += lanes) {
            var acc: Vec = @splat(b[o]);
            for (0..cin) |ci| {
                const pair: @Vector(2 * lanes, f32) = x[(ci * crop + r % crop) * t + 2 * i ..][0 .. 2 * lanes].*;
                const s0: Vec = @shuffle(f32, pair, undefined, even);
                const s1: Vec = @shuffle(f32, pair, undefined, odd);
                acc += @as(Vec, @splat(ws[2 * ci])) * s0 + @as(Vec, @splat(ws[2 * ci + 1])) * s1;
            }
            dst[i..][0..lanes].* = gelu(acc);
        }
        for (i..tn) |j| {
            var acc = b[o];
            for (0..cin) |ci| {
                const src = x[(ci * crop + r % crop) * t ..];
                acc += ws[2 * ci] * src[2 * j] + ws[2 * ci + 1] * src[2 * j + 1];
            }
            dst[j] = gelu(acc);
        }
    }
}

/// One ConvNeXt block in place on `a` (C × crop × t).
fn convnext(gpa: Allocator, io: Io, l: *const Layer, a: []f32, t: usize) !void {
    const plane = crop * t;
    const dw = try gpa.alloc(f32, l.c * plane);
    defer gpa.free(dw);
    const p = l.k / 2;
    const pw = t + 2 * p;
    const ph = crop + 2 * p;
    const padded = try gpa.alloc(f32, l.c * ph * pw);
    defer gpa.free(padded);
    for (0..l.c) |c| for (0..ph) |hh| {
        const h = std.math.clamp(@as(isize, @intCast(hh)) - @as(isize, @intCast(p)), 0, crop - 1);
        const src = a[c * plane + @as(usize, @intCast(h)) * t ..][0..t];
        const row = padded[(c * ph + hh) * pw ..][0..pw];
        @memset(row[0..p], src[0]);
        @memcpy(row[p..][0..t], src);
        @memset(row[p + t ..], src[t - 1]);
    };
    try split(io, l.c * crop, 8, depthwiseRows, .{ l, padded, dw, t });

    // LayerNorm folded into the first pointwise layer.
    const mi = try moments(io, dw);
    const w1 = try gpa.alloc(f32, 4 * l.c * l.c);
    defer gpa.free(w1);
    const b1 = try gpa.alloc(f32, 4 * l.c);
    defer gpa.free(b1);
    for (0..4 * l.c) |m| {
        b1[m] = l.pw1_b[m];
        for (0..l.c) |c| {
            w1[m * l.c + c] = l.pw1_w[m * l.c + c] * mi[1];
            b1[m] -= l.pw1_w[m * l.c + c] * mi[1] * mi[0];
        }
    }
    try split(io, plane, 4096, mlp, .{ l, w1, b1, dw, a, plane });
}

fn depthwiseRows(l: *const Layer, padded: []const f32, dw: []f32, t: usize, lo: usize, hi: usize) void {
    const pw = t + 2 * (l.k / 2);
    const ph = crop + 2 * (l.k / 2);
    for (lo..hi) |r| {
        const c = r / crop;
        const h = r % crop;
        const d = dw[r * t ..][0..t];
        const w = l.dw_w[c * l.k * l.k ..][0 .. l.k * l.k];
        const src = padded[(c * ph + h) * pw ..];
        var x: usize = 0;
        while (x + lanes <= t) : (x += lanes) {
            var acc: Vec = @splat(l.dw_b[c]);
            for (0..l.k) |i| for (0..l.k) |j| {
                acc += @as(Vec, @splat(w[i * l.k + j])) * @as(Vec, src[i * pw + x + j ..][0..lanes].*);
            };
            d[x..][0..lanes].* = acc;
        }
        for (x..t) |y| {
            var acc = l.dw_b[c];
            for (0..l.k) |i| for (0..l.k) |j| {
                acc += w[i * l.k + j] * src[i * pw + y + j];
            };
            d[y] = acc;
        }
    }
}

const lanes = 16;
const Vec = @Vector(lanes, f32);

/// Positions lo..hi of the pointwise MLP, eight at a time across positions.
fn mlp(l: *const Layer, w1: []const f32, b1: []const f32, dw: []const f32, a: []f32, plane: usize, lo: usize, hi: usize) void {
    var v: [40]Vec = undefined;
    var hid: [160]Vec = undefined;
    var pos = lo;
    while (pos < hi) : (pos += lanes) {
        const n = @min(lanes, hi - pos);
        for (0..l.c) |c| {
            var tmp: [lanes]f32 = @splat(0);
            @memcpy(tmp[0..n], dw[c * plane + pos ..][0..n]);
            v[c] = tmp;
        }
        var m: usize = 0;
        while (m < 4 * l.c) : (m += 4) for (rows(4, w1, b1, v[0..l.c], m), m..) |acc, r| {
            hid[r] = gelu(acc);
        };
        var c: usize = 0;
        while (c + 4 <= l.c) : (c += 4) residual(4, l, hid[0 .. 4 * l.c], a, plane, pos, n, c);
        while (c < l.c) : (c += 1) residual(1, l, hid[0 .. 4 * l.c], a, plane, pos, n, c);
    }
}

/// Rows m..m+R of `w` (as many columns as `x` has) times `x`, plus `b`:
/// several rows at once, their sums independent, keep the multiply-adds busy.
inline fn rows(comptime R: usize, w: []const f32, b: []const f32, x: []const Vec, m: usize) [R]Vec {
    var acc: [R]Vec = undefined;
    inline for (&acc, 0..) |*o, r| o.* = @splat(b[m + r]);
    for (x, 0..) |xv, j| inline for (&acc, 0..) |*o, r| {
        o.* += @as(Vec, @splat(w[(m + r) * x.len + j])) * xv;
    };
    return acc;
}

/// Channels c..c+R of the second pointwise layer, scaled, onto `a`.
inline fn residual(comptime R: usize, l: *const Layer, hid: []const Vec, a: []f32, plane: usize, pos: usize, n: usize, c: usize) void {
    for (rows(R, l.pw2_w, l.pw2_b, hid, c), c..) |acc, ch| {
        const r: [lanes]f32 = acc * @as(Vec, @splat(l.gamma[ch]));
        for (a[ch * plane + pos ..][0..n], r[0..n]) |*o, d| o.* += d;
    }
}

/// x·Φ(x) with erf from Abramowitz & Stegun 7.1.26 (error below 1.5e-7).
fn gelu(x: anytype) @TypeOf(x) {
    const T = @TypeOf(x);
    const s = x * splat(T, std.math.sqrt1_2);
    const z = @abs(s);
    const k = splat(T, 1) / (splat(T, 1) + splat(T, 0.3275911) * z);
    const poly = k * (splat(T, 0.254829592) + k * (splat(T, -0.284496736) + k * (splat(T, 1.421413741) + k * (splat(T, -1.453152027) + k * splat(T, 1.061405429)))));
    const e = splat(T, 1) - poly * (if (T == f32) @exp(-z * z) else expNeg(-z * z));
    const erf = if (T == f32) (if (s < 0) -e else e) else @select(f32, s < splat(T, 0), -e, e);
    return splat(T, 0.5) * x * (splat(T, 1) + erf);
}

/// exp(x) for x ≤ 0 to about 1 ulp (Cephes expf): `@exp` of a vector calls
/// libm once per lane.
fn expNeg(x: Vec) Vec {
    const xc = @max(x, splat(Vec, -87));
    const n = @round(xc * splat(Vec, std.math.log2e));
    const r = xc - n * splat(Vec, 0.693359375) - n * splat(Vec, -2.12194440e-4);
    var p = splat(Vec, 1.9875691500e-4);
    p = p * r + splat(Vec, 1.3981999507e-3);
    p = p * r + splat(Vec, 8.3334519073e-3);
    p = p * r + splat(Vec, 4.1665795894e-2);
    p = p * r + splat(Vec, 1.6666665459e-1);
    p = p * r + splat(Vec, 5.0000001201e-1);
    const e = p * r * r + r + splat(Vec, 1);
    const bits: @Vector(lanes, i32) = @as(@Vector(lanes, i32), @intFromFloat(n)) + @as(@Vector(lanes, i32), @splat(127));
    return e * @as(Vec, @bitCast(bits << @splat(23)));
}

fn splat(comptime T: type, v: f32) T {
    return if (T == f32) v else @splat(v);
}

const testing = std.testing;

/// The signal of the reference run (train/ref.py in the key experiments):
/// an A-minor chord with two overtones, swelling at 0.5 Hz, 8 s at 44.1 kHz.
fn chord(gpa: Allocator) ![]f32 {
    const sr = 44100;
    const x = try gpa.alloc(f32, 8 * sr);
    for (x, 0..) |*o, i| {
        const t = @as(f64, @floatFromInt(i)) / sr;
        var s: f64 = 0;
        for ([_]f64{ 110.0, 130.8128, 164.8138, 220.0, 261.6256, 329.6276 }) |f| {
            for ([_]f64{ 1, 2, 3 }) |h| s += @sin(2 * std.math.pi * f * h * t) / h;
        }
        s *= 0.5 + 0.5 * @sin(2 * std.math.pi * 0.5 * t);
        o.* = @floatCast(0.1 * s);
    }
    return x;
}

test "matches the PyTorch reference on an A-minor chord" {
    const gpa = testing.allocator;
    const x = try chord(gpa);
    defer gpa.free(x);
    const wave = try resample(gpa, testing.io, x, 44100, sample_rate);
    defer gpa.free(wave);
    try testing.expectEqual(176400, wave.len);
    var peak: f32 = 0;
    for (wave) |v| peak = @max(peak, @abs(v));
    for (wave) |*v| v.* /= peak;
    const frames = wave.len / hop + 1;
    const feat = try gpa.alloc(f32, n_bins * frames);
    defer gpa.free(feat);
    try features(gpa, testing.io, wave, feat);
    var sum: f64 = 0;
    for (feat) |v| sum += v;
    // f32 rounding differs from torch's in near-silent bins (below -50 dB): both are as far from float64 there.
    try testing.expectApproxEqAbs(22491.152, sum, 0.5);
    try testing.expectApproxEqAbs(0.99395007, feat[50 * frames + 100], 1e-4);
    // From scripts/skey-keynet.py: S-KEY's own front end and network.
    const want = [24]f32{ -0.03687, -0.38016, -0.59460, 0.69587, -0.82546, -0.39093, -0.66960, -0.34015, -0.15853, -0.68618, -0.37859, -0.58078, 0.08005, -0.26067, -0.40172, 0.06999, -0.53292, 0.89929, -0.50685, -0.27599, -0.05789, -0.33919, 4.60225, -0.40773 };
    const z = try logits(gpa, testing.io, feat[0 .. crop * frames], frames);
    for (want, z) |w, v| try testing.expectApproxEqAbs(w, v, 2e-3);
    const key = (try estimate(gpa, testing.io, x, 44100)).?;
    try testing.expectEqual(9, key.tonic);
    try testing.expect(key.minor);
}
