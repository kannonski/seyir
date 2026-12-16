//! The CPU stem model (train/lite.py) without MLX: a band-split transformer
//! of a few million weights taught by SCNet Roformer, run on one thread with
//! SIMD matrix products and nothing allocated a segment. MLX on a CPU other
//! than Apple's ran it at 1.5x real time; this is for the computers whose
//! stems would otherwise run there.

const std = @import("std");
const builtin = @import("builtin");
const seyir = @import("seyir");
const torch = @import("torch.zig");
const safetensors = @import("safetensors.zig");
const fft = seyir.fft;
const Allocator = std.mem.Allocator;
const Complex = fft.Complex;

pub const sample_rate = 44100;
const n_fft = 4096;
const hop = 1024;
const bins = n_fft / 2 + 1;
const Group = struct { w: usize, n: usize };
/// Bands narrow at the bottom, wide at the top: (bins, how many), as lite.py's
/// `groups`, the first 64 bins (to 689 Hz) in bands of `low`.
fn groups(low: usize) ![7]Group {
    if (low == 0 or low > 8 or 64 % low != 0) return error.BadCheckpoint;
    return .{
        .{ .w = low, .n = 64 / low }, .{ .w = 16, .n = 8 },  .{ .w = 32, .n = 6 }, .{ .w = 64, .n = 4 },
        .{ .w = 128, .n = 4 },        .{ .w = 256, .n = 3 }, .{ .w = 129, .n = 1 },
    };
}
const max_width = 256;
/// Drums, bass, vocals; "other" is the mixture less them.
const n_stems = 3;

pub const phase_names = [_][]const u8{ "stft", "bands in", "time layers", "band layers", "masks out", "istft" };
pub const Clock = struct { ctx: *anyopaque, now: *const fn (*anyopaque) f64 };

/// `ratio`: masks sharing each bin of the mix among drums, bass, vocals and
/// other (a softmax), its phase kept; else a complex mask a stem. `level`:
/// each band's loudness as one more input; `low`: the bass bands' width.
pub const Config = struct { dim: usize, depth: usize, heads: usize, head_dim: usize, mult: usize, hidden: usize, ratio: bool = false, level: bool = false, low: usize = 8 };

/// The decoder's outputs a bin.
fn perBin(ratio: bool) usize {
    return if (ratio) (n_stems + 1) * 2 else n_stems * 4;
}

// ---------------------------------------------------------------------------
// Kernels

const V = @Vector(8, f32);
const has_fma = switch (builtin.cpu.arch) {
    .x86_64, .x86 => std.Target.x86.featureSetHas(builtin.cpu.features, .fma),
    .aarch64 => true,
    else => false,
};

inline fn fma(a: V, b: V, c: V) V {
    return if (has_fma) @mulAdd(V, a, b, c) else a * b + c;
}

inline fn splat(x: f32) V {
    return @splat(x);
}

/// e^x, within 2 ulp (Cephes' expf).
fn vexp(x: V) V {
    const xc = @min(@max(x, splat(-87.3)), splat(88.3));
    const n = @round(xc * splat(1.44269504088896341));
    const r = xc - n * splat(0.693359375) - n * splat(-2.12194440e-4);
    var p = splat(1.9875691500e-4);
    p = fma(p, r, splat(1.3981999507e-3));
    p = fma(p, r, splat(8.3334519073e-3));
    p = fma(p, r, splat(4.1665795894e-2));
    p = fma(p, r, splat(1.6666665459e-1));
    p = fma(p, r, splat(5.0000001201e-1));
    p = fma(p, r * r, r + splat(1));
    const e: @Vector(8, i32) = @as(@Vector(8, i32), @intFromFloat(n)) + @as(@Vector(8, i32), @splat(127));
    return p * @as(V, @bitCast(e << @splat(23)));
}

/// x·Φ(x) with Φ through erf (Abramowitz & Stegun 7.1.26, within 1.5e-7).
fn vgelu(x: V) V {
    const z = @abs(x) * splat(0.70710678118654752);
    const t = splat(1) / fma(splat(0.3275911), z, splat(1));
    var p = splat(1.061405429);
    p = fma(p, t, splat(-1.453152027));
    p = fma(p, t, splat(1.421413741));
    p = fma(p, t, splat(-0.284496736));
    p = fma(p, t, splat(0.254829592));
    const erf_abs = splat(1) - p * t * vexp(-z * z);
    const erf = @select(f32, x < splat(0), -erf_abs, erf_abs);
    return splat(0.5) * x * (splat(1) + erf);
}

fn load(s: []const f32, i: usize) V {
    if (i + 8 <= s.len) return s[i..][0..8].*;
    var v: [8]f32 = @splat(0);
    @memcpy(v[0 .. s.len - i], s[i..]);
    return v;
}

fn store(s: []f32, i: usize, v: V) void {
    if (i + 8 <= s.len) {
        s[i..][0..8].* = v;
        return;
    }
    const a: [8]f32 = v;
    @memcpy(s[i..], a[0 .. s.len - i]);
}

fn gelu(x: []f32) void {
    var i: usize = 0;
    while (i < x.len) : (i += 8) store(x, i, vgelu(load(x, i)));
}

/// Each row of `x` (rows × d) over its root mean square, times `w`, into `y`.
fn rmsNorm(x: []const f32, y: []f32, d: usize, w: []const f32, eps: f32) void {
    var r: usize = 0;
    while (r * d < x.len) : (r += 1) {
        const row = x[r * d ..][0..d];
        var acc: V = @splat(0);
        var i: usize = 0;
        while (i < d) : (i += 8) {
            const v = load(row, i);
            acc = fma(v, v, acc);
        }
        const s = 1 / @sqrt(@reduce(.Add, acc) / @as(f32, @floatFromInt(d)) + eps);
        const out = y[r * d ..][0..d];
        i = 0;
        while (i < d) : (i += 8) store(out, i, load(row, i) * splat(s) * load(w, i));
    }
}

/// A band's rows of `w` features, `stride` apart, over their root mean square
/// times `g`, as rmsNorm; with `level`, the loudness that takes away after
/// them: log of the mean square over 10.
fn bandNorm(x: []f32, rows: usize, w: usize, stride: usize, g: []const f32, level: bool) void {
    for (0..rows) |r| {
        const row = x[r * stride ..][0..w];
        var acc: V = @splat(0);
        var i: usize = 0;
        while (i < w) : (i += 8) {
            const v = load(row, i);
            acc = fma(v, v, acc);
        }
        const ms = @reduce(.Add, acc) / @as(f32, @floatFromInt(w)) + 1e-8;
        const s = 1 / @sqrt(ms);
        i = 0;
        while (i < w) : (i += 8) store(row, i, load(row, i) * splat(s) * load(g, i));
        if (level) x[r * stride + w] = @log(ms) / 10;
    }
}

/// A row of scores into probabilities: softmax of `scale` times them.
fn softmax(x: []f32, scale: f32) void {
    var mx: V = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + 8 <= x.len) : (i += 8) mx = @max(mx, @as(V, x[i..][0..8].*));
    var m = @reduce(.Max, mx);
    while (i < x.len) : (i += 1) m = @max(m, x[i]);
    var sum: V = @splat(0);
    i = 0;
    while (i + 8 <= x.len) : (i += 8) {
        const e = vexp((@as(V, x[i..][0..8].*) - splat(m)) * splat(scale));
        x[i..][0..8].* = e;
        sum += e;
    }
    var s = @reduce(.Add, sum);
    if (i < x.len) {
        var tail: [8]f32 = @splat(-std.math.inf(f32));
        @memcpy(tail[0 .. x.len - i], x[i..]);
        const e: [8]f32 = vexp((@as(V, tail) - splat(m)) * splat(scale));
        @memcpy(x[i..], e[0 .. x.len - i]);
        for (e[0 .. x.len - i]) |v| s += v;
    }
    const inv = 1 / s;
    i = 0;
    while (i < x.len) : (i += 8) store(x, i, load(x, i) * splat(inv));
}

// ---------------------------------------------------------------------------
// Matrix products: C (m × n) = A (m × k) · B, B packed in panels of `nr`
// columns (k rows of nr each, zero-padded), A's rows `mr` at a time.

const nr = 16;
// AVX2's 16 registers hold 6 rows of accumulators; NEON's 32 spill at 6, not 4.
const mr = if (builtin.cpu.arch == .aarch64) 4 else 6;

fn packedLen(k: usize, n: usize) usize {
    return (n + nr - 1) / nr * k * nr;
}

/// B (k × n, row stride `ldb`) into panels; `trans`: `b` holds Bᵀ (n × k).
fn pack(dst: []f32, k: usize, n: usize, b: []const f32, ldb: usize, trans: bool) void {
    for (0..(n + nr - 1) / nr) |p| {
        const panel = dst[p * k * nr ..][0 .. k * nr];
        for (0..k) |kk| for (0..nr) |jj| {
            const j = p * nr + jj;
            panel[kk * nr + jj] = if (j >= n) 0 else if (trans) b[j * ldb + kk] else b[kk * ldb + j];
        };
    }
}

const Mat = struct { k: usize, n: usize, data: []const f32 };

/// c = a · b (+ bias by column) (+ c, `add`), c's rows `ldc` apart.
fn gemm(m: usize, a: []const f32, lda: usize, b: Mat, c: []f32, ldc: usize, bias: ?[]const f32, add: bool) void {
    var i: usize = 0;
    while (i + mr <= m) : (i += mr) block(mr, a[i * lda ..], lda, b, c[i * ldc ..], ldc, bias, add);
    switch (m - i) {
        inline 1...mr - 1 => |rows| block(rows, a[i * lda ..], lda, b, c[i * ldc ..], ldc, bias, add),
        else => {},
    }
}

fn block(comptime rows: usize, a: []const f32, lda: usize, b: Mat, c: []f32, ldc: usize, bias: ?[]const f32, add: bool) void {
    const k = b.k;
    for (0..(b.n + nr - 1) / nr) |p| {
        const panel = b.data[p * k * nr ..][0 .. k * nr];
        var acc: [rows][2]V = @splat(.{ @splat(0), @splat(0) });
        for (0..k) |kk| {
            const b0: V = panel[kk * nr ..][0..8].*;
            const b1: V = panel[kk * nr + 8 ..][0..8].*;
            inline for (0..rows) |r| {
                const av = splat(a[r * lda + kk]);
                acc[r][0] = fma(av, b0, acc[r][0]);
                acc[r][1] = fma(av, b1, acc[r][1]);
            }
        }
        const j0 = p * nr;
        const cols = @min(nr, b.n - j0);
        inline for (0..rows) |r| {
            const dst = c[r * ldc + j0 ..];
            if (cols == nr) {
                var v0 = acc[r][0];
                var v1 = acc[r][1];
                if (bias) |bs| {
                    v0 += @as(V, bs[j0..][0..8].*);
                    v1 += @as(V, bs[j0 + 8 ..][0..8].*);
                }
                if (add) {
                    v0 += @as(V, dst[0..8].*);
                    v1 += @as(V, dst[8..16].*);
                }
                dst[0..8].* = v0;
                dst[8..16].* = v1;
            } else {
                const out: [nr]f32 = @bitCast(acc[r]);
                for (dst[0..cols], out[0..cols], 0..) |*d, o, j| {
                    const x = o + if (bias) |bs| bs[j0 + j] else 0;
                    d.* = if (add) d.* + x else x;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The model

const Lin = struct { w: Mat, b: ?[]const f32 };
const Layer = struct { norm1: []const f32, norm2: []const f32, qkv: Mat, out: Mat, ff1: Lin, ff2: Lin };
const Band = struct { lo: usize, w: usize, norm_in: []const f32, inp: Lin, dec1: Lin, dec2: Lin };

pub const Model = struct {
    gpa: Allocator,
    arena: std.heap.ArenaAllocator,
    cfg: Config,
    bands: []Band,
    time: []Layer,
    across: []Layer,
    norm_out: []const f32,
    /// Samples a segment, and its frames.
    n: usize,
    frames: usize,
    real: fft.Real,
    window: []f32,
    /// 1 over the windows' squares overlapped, over the padded segment.
    inv_norm: []f32,
    cos: []f32,
    sin: []f32,
    spec: []Complex,
    est: []Complex,
    feat: []f32,
    x: []f32,
    xt: []f32,
    h: []f32,
    qkv: []f32,
    att: []f32,
    ff: []f32,
    scores: []f32,
    kp: []f32,
    vp: []f32,
    dec_h: []f32,
    dec_o: []f32,
    sig: []f32,
    frame: []f32,
    /// Timing by phase, for seyir-lite-bench: seconds spent in each of `phase_names`.
    clock: ?Clock = null,
    phases: [phase_names.len]f64 = @splat(0),

    /// The weights from train/export.py's .safetensors, for segments of `n` samples.
    pub fn load(gpa: Allocator, io: std.Io, path: []const u8, n: usize) !*Model {
        var ck = try safetensors.load(gpa, io, path);
        defer ck.deinit();
        var src: CheckpointSource = .{ .ck = &ck };
        return init(gpa, src.source(), n);
    }

    pub fn init(gpa: Allocator, src: Source, n: usize) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.gpa = gpa;
        m.clock = null;
        m.phases = @splat(0);
        m.arena = .init(gpa);
        errdefer m.arena.deinit();
        const a = m.arena.allocator();
        var l: Loader = .{ .a = a, .src = src };
        // Older exports stop after `ratio`.
        const c = try l.get("config", &.{0});
        if (c.len < 7) return error.BadCheckpoint;
        m.cfg = .{ .dim = @intFromFloat(c[0]), .depth = @intFromFloat(c[1]), .heads = @intFromFloat(c[2]), .head_dim = @intFromFloat(c[3]), .mult = @intFromFloat(c[4]), .hidden = @intFromFloat(c[5]), .ratio = c[6] != 0 };
        if (c.len >= 9) {
            m.cfg.level = c[7] != 0;
            m.cfg.low = @intFromFloat(c[8]);
        }
        const cfg = m.cfg;
        const d = cfg.dim;
        const inner = cfg.heads * cfg.head_dim;
        if (d % 8 != 0 or cfg.head_dim % 2 != 0 or cfg.depth == 0) return error.BadCheckpoint;
        const gs = try groups(cfg.low);
        const lv = @intFromBool(cfg.level);
        var n_bands: usize = 0;
        for (gs) |g| n_bands += g.n;
        m.bands = try a.alloc(Band, n_bands);

        var band: usize = 0;
        var lo: usize = 0;
        for (gs, 0..) |g, gi| {
            const norm_in = try l.get2("norm_in.{d}", .{gi}, &.{ g.n, 1, 4 * g.w });
            const inp_w = try l.get2("inp.{d}.weight", .{gi}, &.{ g.n, 4 * g.w + lv, d });
            const inp_b = try l.get2("inp.{d}.bias", .{gi}, &.{ g.n, 1, d });
            const d1_w = try l.get2("dec1.{d}.weight", .{gi}, &.{ g.n, d, cfg.hidden });
            const d1_b = try l.get2("dec1.{d}.bias", .{gi}, &.{ g.n, 1, cfg.hidden });
            const out = g.w * perBin(cfg.ratio);
            const d2_w = try l.get2("dec2.{d}.weight", .{gi}, &.{ g.n, cfg.hidden, out });
            const d2_b = try l.get2("dec2.{d}.bias", .{gi}, &.{ g.n, 1, out });
            for (0..g.n) |i| {
                m.bands[band] = .{
                    .lo = lo,
                    .w = g.w,
                    .norm_in = norm_in[i * 4 * g.w ..][0 .. 4 * g.w],
                    .inp = .{ .w = try l.mat(inp_w[i * (4 * g.w + lv) * d ..][0 .. (4 * g.w + lv) * d], 4 * g.w + lv, d, false), .b = inp_b[i * d ..][0..d] },
                    .dec1 = .{ .w = try l.mat(d1_w[i * d * cfg.hidden ..][0 .. d * cfg.hidden], d, cfg.hidden, false), .b = d1_b[i * cfg.hidden ..][0..cfg.hidden] },
                    .dec2 = .{ .w = try l.mat(d2_w[i * cfg.hidden * out ..][0 .. cfg.hidden * out], cfg.hidden, out, false), .b = d2_b[i * out ..][0..out] },
                };
                band += 1;
                lo += g.w;
            }
        }
        m.time = try a.alloc(Layer, cfg.depth);
        m.across = try a.alloc(Layer, cfg.depth);
        for (m.time, m.across, 0..) |*t, *b, i| {
            t.* = try l.layer("time", i, cfg);
            b.* = try l.layer("band", i, cfg);
        }
        m.norm_out = try l.get("norm_out.weight", &.{d});

        m.n = n;
        m.frames = n / hop + 1;
        const t = m.frames;
        const rows = n_bands * t;
        const max_len = @max(t, n_bands);
        m.real = try fft.Real.init(gpa, n_fft);
        errdefer m.real.deinit(gpa);
        m.window = try a.alloc(f32, n_fft);
        for (m.window, 0..) |*w, i| w.* = @floatCast(0.5 - 0.5 * @cos(2 * std.math.pi * @as(f64, @floatFromInt(i)) / n_fft));
        const padded = (t + 3) * hop;
        m.inv_norm = try a.alloc(f32, padded);
        @memset(m.inv_norm, 0);
        for (0..t) |f| for (m.window, 0..) |w, i| {
            m.inv_norm[f * hop + i] += w * w;
        };
        for (m.inv_norm) |*v| v.* = 1 / @max(v.*, 1e-8);
        const half = cfg.head_dim / 2;
        m.cos = try a.alloc(f32, max_len * half);
        m.sin = try a.alloc(f32, max_len * half);
        for (0..max_len) |p| for (0..half) |i| {
            const freq = std.math.pow(f64, 10000, -@as(f64, @floatFromInt(2 * i)) / @as(f64, @floatFromInt(cfg.head_dim)));
            const ang = @as(f64, @floatFromInt(p)) * freq;
            m.cos[p * half + i] = @floatCast(@cos(ang));
            m.sin[p * half + i] = @floatCast(@sin(ang));
        };
        m.spec = try a.alloc(Complex, 2 * t * bins);
        m.est = try a.alloc(Complex, n_stems * 2 * t * bins);
        m.feat = try a.alloc(f32, t * (4 * max_width + 1));
        m.x = try a.alloc(f32, rows * d);
        m.xt = try a.alloc(f32, rows * d);
        m.h = try a.alloc(f32, rows * d);
        m.qkv = try a.alloc(f32, rows * 3 * inner);
        m.att = try a.alloc(f32, rows * inner);
        m.ff = try a.alloc(f32, rows * d * cfg.mult);
        m.scores = try a.alloc(f32, max_len * max_len);
        m.kp = try a.alloc(f32, packedLen(cfg.head_dim, max_len));
        m.vp = try a.alloc(f32, packedLen(max_len, cfg.head_dim));
        m.dec_h = try a.alloc(f32, t * cfg.hidden);
        m.dec_o = try a.alloc(f32, t * max_width * perBin(cfg.ratio));
        m.sig = try a.alloc(f32, padded);
        m.frame = try a.alloc(f32, n_fft);
        return m;
    }

    pub fn deinit(m: *Model) void {
        const gpa = m.gpa;
        m.real.deinit(gpa);
        m.arena.deinit();
        gpa.destroy(m);
    }

    /// (2, n) mixture, channels one after the other -> (4 × 2, n): drums,
    /// bass, other, vocals, as SCNet's sources.
    pub fn run(m: *Model, input: []const f32, out: []f32) void {
        const n = m.n;
        std.debug.assert(input.len == 2 * n and out.len == 8 * n);
        var t = m.tick();
        m.stft(input);
        m.mark(0, &t);
        m.masks(&t);
        const slot = [n_stems]usize{ 0, 1, 3 };
        for (0..n_stems) |s| for (0..2) |ch| m.istft(s, ch, out[(slot[s] * 2 + ch) * n ..][0..n]);
        for (0..2) |ch| {
            const o = out[(2 * 2 + ch) * n ..][0..n];
            for (o, input[ch * n ..][0..n], 0..) |*v, x, i| v.* = x - out[ch * n + i] - out[(2 + ch) * n + i] - out[(6 + ch) * n + i];
        }
        m.mark(5, &t);
    }

    fn tick(m: *Model) f64 {
        return if (m.clock) |c| c.now(c.ctx) else 0;
    }

    fn mark(m: *Model, phase: usize, t: *f64) void {
        const c = m.clock orelse return;
        const now = c.now(c.ctx);
        m.phases[phase] += now - t.*;
        t.* = now;
    }

    fn stft(m: *Model, input: []const f32) void {
        const n = m.n;
        const t = m.frames;
        for (0..2) |ch| {
            @memset(m.sig, 0);
            @memcpy(m.sig[n_fft / 2 ..][0..n], input[ch * n ..][0..n]);
            for (0..t) |f| m.real.spectrum(m.sig[f * hop ..][0..n_fft], m.window, m.spec[(ch * t + f) * bins ..][0..bins]);
        }
    }

    fn istft(m: *Model, s: usize, ch: usize, out: []f32) void {
        const t = m.frames;
        @memset(m.sig, 0);
        for (0..t) |f| {
            m.real.inverse(m.est[((s * 2 + ch) * t + f) * bins ..][0..bins], m.frame);
            for (m.sig[f * hop ..][0..n_fft], m.frame, m.window) |*y, x, w| y.* += x * w * (1.0 / @as(f32, n_fft));
        }
        for (out, m.sig[n_fft / 2 ..][0..out.len], m.inv_norm[n_fft / 2 ..][0..out.len]) |*o, y, k| o.* = y * k;
    }

    fn masks(m: *Model, tk: *f64) void {
        const cfg = m.cfg;
        const d = cfg.dim;
        const t = m.frames;
        const n_bands = m.bands.len;
        for (m.bands, 0..) |b, bi| {
            const f4 = 4 * b.w;
            const stride = f4 + @intFromBool(cfg.level);
            for (0..t) |f| {
                const row = m.feat[f * stride ..][0..f4];
                for (0..b.w) |j| {
                    const x0 = m.spec[f * bins + b.lo + j];
                    const x1 = m.spec[(t + f) * bins + b.lo + j];
                    row[j * 4 ..][0..4].* = .{ x0.re, x0.im, x1.re, x1.im };
                }
            }
            bandNorm(m.feat, t, f4, stride, b.norm_in, cfg.level);
            gemm(t, m.feat, stride, b.inp.w, m.x[bi * t * d ..], d, b.inp.b, false);
        }
        m.mark(1, tk);
        for (m.time, m.across) |*lt, *lb| {
            m.layer(lt, m.x, n_bands, t);
            m.mark(2, tk);
            transpose(m.x, m.xt, n_bands, t, d);
            m.layer(lb, m.xt, t, n_bands);
            transpose(m.xt, m.x, t, n_bands, d);
            m.mark(3, tk);
        }
        rmsNorm(m.x, m.h, d, m.norm_out, 1e-5);
        for (m.bands, 0..) |b, bi| {
            const per = b.w * perBin(cfg.ratio);
            gemm(t, m.h[bi * t * d ..], d, b.dec1.w, m.dec_h, cfg.hidden, b.dec1.b, false);
            gelu(m.dec_h[0 .. t * cfg.hidden]);
            gemm(t, m.dec_h, cfg.hidden, b.dec2.w, m.dec_o, per, b.dec2.b, false);
            if (cfg.ratio) {
                m.shares(b, t);
                continue;
            }
            for (0..t) |f| for (0..b.w) |j| {
                const o = m.dec_o[f * per + j * 4 * n_stems ..][0 .. 4 * n_stems];
                for (0..n_stems) |s| for (0..2) |ch| {
                    const x = m.spec[(ch * t + f) * bins + b.lo + j];
                    const mr_ = o[s * 4 + ch * 2];
                    const mi = o[s * 4 + ch * 2 + 1];
                    m.est[((s * 2 + ch) * t + f) * bins + b.lo + j] = .{ .re = mr_ * x.re - mi * x.im, .im = mr_ * x.im + mi * x.re };
                };
            };
        }
        m.mark(4, tk);
    }

    /// Ratio masks out of band `b`'s decoder: per bin, (source, channel) logits
    /// [d0 d1 b0 b1 v0 v1 o0 o1], a softmax over the sources each channel.
    fn shares(m: *Model, b: Band, t: usize) void {
        const per = b.w * 8;
        for (0..t) |f| for (0..b.w) |j| {
            const v: V = m.dec_o[f * per + j * 8 ..][0..8].*;
            // One shift for both channels: a softmax does not change with it.
            const e: [8]f32 = vexp(v - splat(@reduce(.Max, v)));
            const sum = [2]f32{ e[0] + e[2] + e[4] + e[6], e[1] + e[3] + e[5] + e[7] };
            for (0..2) |ch| {
                const x = m.spec[(ch * t + f) * bins + b.lo + j];
                const inv = 1 / @max(sum[ch], 1e-30);
                for (0..n_stems) |s| {
                    const k = e[s * 2 + ch] * inv;
                    m.est[((s * 2 + ch) * t + f) * bins + b.lo + j] = .{ .re = k * x.re, .im = k * x.im };
                }
            }
        };
    }

    /// One transformer layer over `seqs` sequences of `len` tokens in `x`.
    fn layer(m: *Model, ly: *const Layer, x: []f32, seqs: usize, len: usize) void {
        const cfg = m.cfg;
        const d = cfg.dim;
        const inner = cfg.heads * cfg.head_dim;
        const rows = seqs * len;
        rmsNorm(x[0 .. rows * d], m.h[0 .. rows * d], d, ly.norm1, 1e-5);
        gemm(rows, m.h, d, ly.qkv, m.qkv, 3 * inner, null, false);
        for (0..seqs) |s| m.attend(s * len, len);
        gemm(rows, m.att, inner, ly.out, x, d, null, true);
        rmsNorm(x[0 .. rows * d], m.h[0 .. rows * d], d, ly.norm2, 1e-5);
        gemm(rows, m.h, d, ly.ff1.w, m.ff, d * cfg.mult, ly.ff1.b, false);
        gelu(m.ff[0 .. rows * d * cfg.mult]);
        gemm(rows, m.ff, d * cfg.mult, ly.ff2.w, x, d, ly.ff2.b, true);
    }

    /// Self-attention of the `len` tokens from row `base`, rotary positions 0..len.
    fn attend(m: *Model, base: usize, len: usize) void {
        const cfg = m.cfg;
        const hd = cfg.head_dim;
        const half = hd / 2;
        const inner = cfg.heads * hd;
        const stride = 3 * inner;
        for (0..len) |p| {
            const row = m.qkv[(base + p) * stride ..][0 .. 2 * inner];
            const c = m.cos[p * half ..][0..half];
            const s = m.sin[p * half ..][0..half];
            for (0..2 * cfg.heads) |h| {
                const v = row[h * hd ..][0..hd];
                var i: usize = 0;
                while (i + 8 <= half) : (i += 8) {
                    const x0: V = v[i..][0..8].*;
                    const x1: V = v[i + half ..][0..8].*;
                    const cv: V = c[i..][0..8].*;
                    const sv: V = s[i..][0..8].*;
                    v[i..][0..8].* = x0 * cv - x1 * sv;
                    v[i + half ..][0..8].* = x1 * cv + x0 * sv;
                }
                while (i < half) : (i += 1) {
                    const x0 = v[i];
                    const x1 = v[i + half];
                    v[i] = x0 * c[i] - x1 * s[i];
                    v[i + half] = x1 * c[i] + x0 * s[i];
                }
            }
        }
        const scale = 1 / @sqrt(@as(f32, @floatFromInt(hd)));
        const q0 = m.qkv[base * stride ..];
        for (0..cfg.heads) |h| {
            pack(m.kp, hd, len, q0[inner + h * hd ..], stride, true);
            gemm(len, q0[h * hd ..], stride, .{ .k = hd, .n = len, .data = m.kp }, m.scores, len, null, false);
            for (0..len) |r| softmax(m.scores[r * len ..][0..len], scale);
            pack(m.vp, len, hd, q0[2 * inner + h * hd ..], stride, false);
            gemm(len, m.scores, len, .{ .k = len, .n = hd, .data = m.vp }, m.att[base * inner + h * hd ..], inner, null, false);
        }
    }
};

/// (a × b × d) -> (b × a × d).
fn transpose(src: []const f32, dst: []f32, a: usize, b: usize, d: usize) void {
    for (0..a) |i| for (0..b) |j| @memcpy(dst[(j * a + i) * d ..][0..d], src[(i * b + j) * d ..][0..d]);
}

// ---------------------------------------------------------------------------
// Weights

/// Tensors by name, as float32 of the shape asked for; a 0 in it takes any length there.
pub const Source = struct {
    ptr: *anyopaque,
    get: *const fn (ptr: *anyopaque, a: Allocator, name: []const u8, shape: []const usize) anyerror![]f32,
};

const CheckpointSource = struct {
    ck: *torch.Checkpoint,

    fn source(s: *CheckpointSource) Source {
        return .{ .ptr = s, .get = get };
    }

    fn get(ptr: *anyopaque, a: Allocator, name: []const u8, shape: []const usize) ![]f32 {
        const s: *CheckpointSource = @ptrCast(@alignCast(ptr));
        const t = s.ck.tensors.get(name) orelse {
            std.log.err("lite: {s} missing", .{name});
            return error.BadCheckpoint;
        };
        if (t.shape.len != shape.len) return error.BadCheckpoint;
        var count: usize = 1;
        for (t.shape, shape) |x, y| {
            if (x != y and y != 0) {
                std.log.err("lite: {s} is not the shape expected", .{name});
                return error.BadCheckpoint;
            }
            count *= @intCast(x);
        }
        const out = try a.alloc(f32, count);
        switch (t.dtype) {
            .float32 => @memcpy(std.mem.sliceAsBytes(out), t.data[0 .. 4 * count]),
            .float16 => for (out, 0..) |*o, i| {
                o.* = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, t.data[2 * i ..][0..2], .little))));
            },
            .bfloat16 => for (out, 0..) |*o, i| {
                o.* = @bitCast(@as(u32, std.mem.readInt(u16, t.data[2 * i ..][0..2], .little)) << 16);
            },
        }
        return out;
    }
};

const Loader = struct {
    a: Allocator,
    src: Source,
    buf: [96]u8 = undefined,

    fn get(l: *Loader, name: []const u8, shape: []const usize) ![]f32 {
        return l.src.get(l.src.ptr, l.a, name, shape);
    }

    fn get2(l: *Loader, comptime fmt: []const u8, args: anytype, shape: []const usize) ![]f32 {
        return l.get(try std.fmt.bufPrint(&l.buf, fmt, args), shape);
    }

    /// `w` (k × n, or n × k for `trans`) packed.
    fn mat(l: *Loader, w: []const f32, k: usize, n: usize, trans: bool) !Mat {
        const data = try l.a.alloc(f32, packedLen(k, n));
        pack(data, k, n, w, if (trans) k else n, trans);
        return .{ .k = k, .n = n, .data = data };
    }

    fn lin(l: *Loader, comptime fmt: []const u8, args: anytype, ins: usize, outs: usize, bias: bool) !Lin {
        var name: [96]u8 = undefined;
        const base = try std.fmt.bufPrint(&name, fmt, args);
        var nb: [112]u8 = undefined;
        const w = try l.get(try std.fmt.bufPrint(&nb, "{s}.weight", .{base}), &.{ outs, ins });
        return .{
            .w = try l.mat(w, ins, outs, true),
            .b = if (bias) try l.get(try std.fmt.bufPrint(&nb, "{s}.bias", .{base}), &.{outs}) else null,
        };
    }

    fn layer(l: *Loader, comptime kind: []const u8, i: usize, cfg: Config) !Layer {
        const d = cfg.dim;
        const inner = cfg.heads * cfg.head_dim;
        return .{
            .norm1 = try l.get2(kind ++ ".{d}.norm1.weight", .{i}, &.{d}),
            .norm2 = try l.get2(kind ++ ".{d}.norm2.weight", .{i}, &.{d}),
            .qkv = (try l.lin(kind ++ ".{d}.attn.qkv", .{i}, d, 3 * inner, false)).w,
            .out = (try l.lin(kind ++ ".{d}.attn.out", .{i}, inner, d, false)).w,
            .ff1 = try l.lin(kind ++ ".{d}.ff1", .{i}, d, d * cfg.mult, true),
            .ff2 = try l.lin(kind ++ ".{d}.ff2", .{i}, d * cfg.mult, d, true),
        };
    }
};

// ---------------------------------------------------------------------------
// Tests

/// Weights train/lite.py's `formula_weights` makes too: each tensor's
/// elements along a sine, its phase from its name. For tests and timing.
pub const Formula = struct {
    cfg: Config,

    pub fn source(s: *Formula) Source {
        return .{ .ptr = s, .get = get };
    }

    fn get(ptr: *anyopaque, a: Allocator, name: []const u8, shape: []const usize) ![]f32 {
        const s: *Formula = @ptrCast(@alignCast(ptr));
        if (std.mem.eql(u8, name, "config")) {
            const c = s.cfg;
            const out = try a.alloc(f32, 9);
            for (out, [9]usize{ c.dim, c.depth, c.heads, c.head_dim, c.mult, c.hidden, @intFromBool(c.ratio), @intFromBool(c.level), c.low }) |*o, v| o.* = @floatFromInt(v);
            return out;
        }
        var count: usize = 1;
        for (shape) |x| count *= x;
        const out = try a.alloc(f32, count);
        var phase: usize = 0;
        for (name) |ch| phase += ch;
        const fan: f32 = @floatFromInt(if (shape.len >= 2) shape[shape.len - 2] else 1);
        const norm = std.mem.endsWith(u8, name, "norm1.weight") or std.mem.endsWith(u8, name, "norm2.weight") or std.mem.startsWith(u8, name, "norm_");
        for (out, 0..) |*o, i| {
            const v: f32 = @floatCast(@sin(0.37 * @as(f64, @floatFromInt(i)) + @as(f64, @floatFromInt(phase % 97))));
            o.* = if (norm) 1 + 0.1 * v else v / @sqrt(fan);
        }
        return out;
    }
};

test "kernels: exp, gelu, a matrix product" {
    const xs = [8]f32{ -20, -3.5, -1, -0.1, 0, 0.7, 2.5, 10 };
    const e: [8]f32 = vexp(xs);
    const g: [8]f32 = vgelu(xs);
    for (xs, e, g) |x, ev, gv| {
        try std.testing.expectApproxEqRel(@exp(x), ev, 3e-7);
        if (@abs(x) > 5) continue;
        const want: f32 = @floatCast(0.5 * @as(f64, x) * (1 + erfRef(@as(f64, x) / @sqrt(2.0))));
        try std.testing.expectApproxEqAbs(want, gv, 2e-6);
    }
    // 7 × 5 by 5 × 19, B given transposed.
    var a: [35]f32 = undefined;
    var bt: [95]f32 = undefined;
    for (&a, 0..) |*v, i| v.* = @floatFromInt(@as(i32, @intCast(i % 7)) - 3);
    for (&bt, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 11)) * 0.5;
    var panels: [packedLen(5, 19)]f32 = undefined;
    pack(&panels, 5, 19, &bt, 5, true);
    var bias: [19]f32 = undefined;
    for (&bias, 0..) |*v, i| v.* = @floatFromInt(i);
    var c: [7 * 19]f32 = undefined;
    gemm(7, &a, 5, .{ .k = 5, .n = 19, .data = &panels }, &c, 19, &bias, false);
    for (0..7) |i| for (0..19) |j| {
        var want: f32 = bias[j];
        for (0..5) |k| want += a[i * 5 + k] * bt[j * 5 + k];
        try std.testing.expectApproxEqAbs(want, c[i * 19 + j], 1e-4);
    };
}

fn erfRef(x: f64) f64 {
    // Series to convergence: |x| < 8 here.
    var sum: f64 = 0;
    var term: f64 = x;
    var k: f64 = 0;
    while (k < 200) : (k += 1) {
        sum += term / (2 * k + 1);
        term *= -x * x / (k + 1);
    }
    return 2.0 / @sqrt(std.math.pi) * sum;
}

test "the stems lite.py makes from the same weights" {
    // What lite.py makes of them on MLX's CPU (its GPU rounds 1e-4 apart):
    // each stem's channel's sum of squares, and its sample 30000 (drums L,
    // drums R, bass L, ..., vocals R).
    try expectStems(.{}, .{ 2154.976074, 1942.616452, 1957.196484, 1041.820992, 2903.121913, 7151.156499, 1632.340805, 1534.701572 }, .{ -0.1686094, -0.2314449, -0.0989954, -0.1436235, 0.2332975, 0.3650898, 0.1506572, 0.2053997 });
}

test "the stems lite.py makes with ratio masks" {
    try expectStems(.{ .ratio = true }, .{ 357.469018, 189.379795, 257.852618, 231.212853, 322.365685, 172.412480, 285.746434, 209.042389 }, .{ 0.0421750, 0.0482582, 0.0297236, 0.0522181, 0.0202793, 0.0449649, 0.0241720, 0.0499800 });
}

test "the stems lite.py makes with each band's loudness and 4-bin bass bands" {
    try expectStems(.{ .ratio = true, .level = true, .low = 4 }, .{ 458.066453, 274.407604, 209.481944, 240.506803, 298.302728, 152.763753, 277.653247, 148.660989 }, .{ 0.0467274, 0.0553911, 0.0266221, 0.0533195, 0.0191724, 0.0433397, 0.0238281, 0.0433709 });
}

const Options = struct { ratio: bool = false, level: bool = false, low: usize = 8 };

fn expectStems(o: Options, want_ss: [8]f64, want_at: [8]f32) !void {
    const gpa = std.testing.allocator;
    var fs: Formula = .{ .cfg = .{ .dim = 16, .depth = 1, .heads = 1, .head_dim = 16, .mult = 2, .hidden = 8, .ratio = o.ratio, .level = o.level, .low = o.low } };
    const n = 2 * sample_rate;
    const m = try Model.init(gpa, fs.source(), n);
    defer m.deinit();
    const input = try gpa.alloc(f32, 2 * n);
    defer gpa.free(input);
    for (0..n) |i| {
        const x: f64 = @floatFromInt(i);
        input[i] = @floatCast(0.3 * @sin(x * 0.0313) + 0.2 * @sin(x * 0.171) * @sin(x * 0.00051));
        input[n + i] = @floatCast(0.25 * @sin(x * 0.0291 + 1) + 0.1 * @sin(x * 0.433));
    }
    const out = try gpa.alloc(f32, 8 * n);
    defer gpa.free(out);
    m.run(input, out);
    for (0..8) |k| {
        var ss: f64 = 0;
        for (out[k * n ..][0..n]) |v| ss += v * v;
        try std.testing.expectApproxEqRel(want_ss[k], ss, 1e-5);
        try std.testing.expectApproxEqAbs(want_at[k], out[k * n + 30000], 2e-6);
    }
}
