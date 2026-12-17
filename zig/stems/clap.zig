//! CLAP (LAION, Wu et al. 2023, github.com/LAION-AI/CLAP): an audio embedding
//! that text shares, from 10 s at 48 kHz, inference only, on MLX. Weights: the
//! audio half of the authors' music checkpoint (CC0), as scripts/clap-audio.py
//! extracts it: HTSAT-base, a Swin transformer over the log-mel spectrogram
//! folded into a 256 × 256 image, then a two-layer projection to 512.

const std = @import("std");
const mlx = @import("mlx.zig");
const torch = @import("torch.zig");
const safetensors = @import("safetensors.zig");
const Allocator = std.mem.Allocator;
const Array = mlx.Array;
const Ctx = mlx.Ctx;
const Error = mlx.Error;

pub const sample_rate = 48000;
pub const weights_file = "audio.safetensors";
const n_fft = 1024;
const hop = 480;
const n_mels = 64;
/// Samples a window: the training clip, 10 s.
pub const window_samples = 480000;
const frames = window_samples / hop + 1;
/// The spectrogram is stretched to this many frames, then folded four times
/// into the model's square image.
const image_frames = 1024;
const side = 256;
const dims = [4]c_int{ 128, 256, 512, 1024 };
const depths = [4]usize{ 2, 2, 12, 2 };
const heads = [4]c_int{ 4, 8, 16, 32 };
/// Attention windows are win × win patches.
const win = 8;
pub const embedding_size = 512;
/// Windows a track, spread from 10% to 90% of it, as the style heads saw them.
pub const windows_per_track = 6;
const ln_eps = 1e-5;

const Lin = struct { w: Array, b: Array };
const Norm = struct { w: Array, b: Array };
/// `bias`: the relative positions' bias, plus for shifted windows the mask
/// that keeps apart patches the shift brought together.
const Block = struct { norm1: Norm, qkv: Lin, proj: Lin, norm2: Norm, fc1: Lin, fc2: Lin, bias: Array, shift: bool };
const Merge = struct { norm: Norm, w: Array };
const Stage = struct { blocks: []Block, merge: ?Merge };

pub const Model = struct {
    ctx: Ctx,
    arena: std.heap.ArenaAllocator,
    window: Array,
    mel: Array,
    bn_scale: Array,
    bn_shift: Array,
    stretch: Array,
    patch: Lin,
    patch_norm: Norm,
    stages: [4]Stage,
    norm: Norm,
    proj1: Lin,
    proj2: Lin,
    compiled: Compiled,

    pub fn load(gpa: Allocator, io: std.Io, path: []const u8) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.arena = .init(gpa);
        errdefer m.arena.deinit();
        var ck = try safetensors.load(gpa, io, path);
        defer ck.deinit();
        m.ctx = Ctx.init(gpa);
        errdefer m.ctx.deinit();
        var l: Loader = .{ .ctx = &m.ctx, .ck = &ck };
        const ctx = &m.ctx;

        const p = "audio_branch.";
        m.mel = try l.get(p ++ "logmel_extractor.melW");
        // Batch norm over the mel bins as it runs at inference: a scale and a shift.
        const sd = try ctx.sqrt(try ctx.add(try l.get(p ++ "bn0.running_var"), try ctx.scalar(1e-5)));
        m.bn_scale = try ctx.div(try l.get(p ++ "bn0.weight"), sd);
        m.bn_shift = try ctx.sub(try l.get(p ++ "bn0.bias"), try ctx.mul(try l.get(p ++ "bn0.running_mean"), m.bn_scale));
        m.patch = .{
            .w = try ctx.contiguous(try ctx.transpose(try l.get(p ++ "patch_embed.proj.weight"), &.{ 0, 2, 3, 1 })),
            .b = try l.get(p ++ "patch_embed.proj.bias"),
        };
        m.patch_norm = try l.norm(p ++ "patch_embed.", "norm");
        const a = m.arena.allocator();
        var res: usize = side / 4;
        for (&m.stages, 0..) |*st, s| {
            st.blocks = try a.alloc(Block, depths[s]);
            for (st.blocks, 0..) |*blk, k| {
                var buf: [96]u8 = undefined;
                const q = std.fmt.bufPrint(&buf, p ++ "layers.{d}.blocks.{d}.", .{ s, k }) catch unreachable;
                // The last stage is one window: no shift.
                const shift = k % 2 == 1 and res > win;
                blk.* = .{
                    .norm1 = try l.norm(q, "norm1"),
                    .qkv = try l.linear(q, "attn.qkv"),
                    .proj = try l.linear(q, "attn.proj"),
                    .norm2 = try l.norm(q, "norm2"),
                    .fc1 = try l.linear(q, "mlp.fc1"),
                    .fc2 = try l.linear(q, "mlp.fc2"),
                    .bias = try l.bias(gpa, q, heads[s], shift),
                    .shift = shift,
                };
            }
            st.merge = null;
            if (s + 1 < m.stages.len) {
                var buf: [96]u8 = undefined;
                const q = std.fmt.bufPrint(&buf, p ++ "layers.{d}.downsample.", .{s}) catch unreachable;
                st.merge = .{ .norm = try l.norm(q, "norm"), .w = try l.weight(q, "reduction") };
            }
            res /= 2;
        }
        m.norm = try l.norm(p, "norm");
        m.proj1 = try l.linear("", "audio_projection.0");
        m.proj2 = try l.linear("", "audio_projection.2");
        if (mlx.dim(m.proj2.w, 1) != embedding_size or mlx.dim(m.mel, 1) != n_mels) {
            std.log.err("{s}: not CLAP's HTSAT-base", .{path});
            return error.Mlx;
        }
        try m.constants();
        try mlx.eval(m.ctx.owned.items);
        m.compiled = try Compiled.init(gpa, m);
        return m;
    }

    pub fn deinit(m: *Model) void {
        const gpa = m.ctx.gpa;
        m.compiled.deinit();
        m.ctx.deinit();
        m.arena.deinit();
        gpa.destroy(m);
    }

    fn constants(m: *Model) !void {
        var w: [n_fft]f32 = undefined;
        for (&w, 0..) |*v, i| v.* = @floatCast(0.5 - 0.5 * @cos(2 * std.math.pi * @as(f64, @floatFromInt(i)) / n_fft));
        m.window = try m.ctx.fromSlice(f32, &w, &.{n_fft});
        const s = try stretchMatrix(m.ctx.gpa);
        defer m.ctx.gpa.free(s);
        m.stretch = try m.ctx.fromSlice(f32, s, &.{ frames, image_frames });
    }

    /// The model's image (256, 256) of one window of mono audio at 48 kHz,
    /// zeros after a short window's end: torchlibrosa's power spectrogram
    /// (centred, reflected at the ends), its log mel bands, the batch norm,
    /// then 1001 frames stretched to 1024 and folded in four, frames 0-255
    /// in the first 64 rows. And the window's magnitude spectrum, summed
    /// over its frames (513), for its brightness.
    fn image(m: *const Model, ctx: *Ctx, gpa: Allocator, chunk: []const f32) !struct { Array, Array } {
        const pad = n_fft / 2;
        const padded = try gpa.alloc(f32, window_samples + 2 * pad);
        defer gpa.free(padded);
        const x = padded[pad..][0..window_samples];
        for (x, 0..) |*v, i| v.* = if (i < chunk.len) quantize(chunk[i]) else 0;
        for (0..pad) |k| {
            padded[pad - 1 - k] = x[k + 1];
            padded[pad + window_samples + k] = x[window_samples - 2 - k];
        }
        const sig = try ctx.fromSlice(f32, padded, &.{@intCast(padded.len)});
        const fr = try ctx.asStrided(sig, &.{ frames, n_fft }, &.{ hop, 1 }, 0);
        const spec = try ctx.rfft(try ctx.mul(fr, m.window), n_fft, -1);
        const re = try ctx.real(spec);
        const im = try ctx.imag(spec);
        const power = try ctx.add(try ctx.mul(re, re), try ctx.mul(im, im));
        const db = try ctx.mul(try ctx.log10(try ctx.maximum(try ctx.matmul(power, m.mel), try ctx.scalar(1e-10))), try ctx.scalar(10));
        const y = try ctx.add(try ctx.mul(db, m.bn_scale), m.bn_shift);
        const t = try ctx.matmul(try ctx.transpose(y, &.{ 1, 0 }), m.stretch);
        const img = try ctx.reshape(try ctx.transpose(try ctx.reshape(t, &.{ n_mels, 4, side }), &.{ 1, 0, 2 }), &.{ side, side });
        return .{ img, try ctx.sum(try ctx.sqrt(power), &.{0}) };
    }

    /// Embeddings (B, 512), each of length 1, of images (B, 256, 256).
    pub fn forward(m: *const Model, ctx: *Ctx, img: Array) Error!Array {
        const b = mlx.dim(img, 0);
        var res: c_int = side / 4;
        var x = try ctx.conv2d(try ctx.reshape(img, &.{ b, side, side, 1 }), m.patch.w, .{ 4, 4 }, .{ 0, 0 });
        x = try layerNorm(ctx, try ctx.reshape(try ctx.add(x, m.patch.b), &.{ b, res * res, dims[0] }), m.patch_norm);
        for (m.stages, 0..) |st, s| {
            for (st.blocks) |blk| x = try block(ctx, x, blk, b, res, dims[s], heads[s]);
            if (st.merge) |mg| {
                x = try merge(ctx, x, mg, b, res, dims[s]);
                res = @divExact(res, 2);
            }
        }
        x = try ctx.reshape(try ctx.mean(try layerNorm(ctx, x, m.norm), &.{1}), &.{ b, dims[3] });
        x = try linear(ctx, try ctx.maximum(try linear(ctx, x, m.proj1), try ctx.scalar(0)), m.proj2);
        const len = try ctx.sqrt(try ctx.sum(try ctx.mul(x, x), &.{-1}));
        return ctx.div(x, try ctx.reshape(len, &.{ b, 1 }));
    }

    fn traced(m: *Model, ctx: *Ctx, img: Array) Error!Array {
        return m.forward(ctx, img);
    }
};

const Compiled = mlx.Compiled(Model, Model.traced);

/// Where a track's windows start, as the style heads' training data had them:
/// six spread evenly from 10% to 90% of what lies past the first window.
pub fn starts(len: usize) [windows_per_track]usize {
    const span: f64 = @floatFromInt(if (len > window_samples) len - window_samples else 0);
    const lo = @floor(0.1 * span);
    const hi = @floor(0.9 * span);
    var out: [windows_per_track]usize = undefined;
    for (&out, 0..) |*s, k| s.* = @intFromFloat(lo + (hi - lo) * @as(f64, @floatFromInt(k)) / (windows_per_track - 1));
    return out;
}

pub const Analysis = struct {
    /// Length 1.
    embedding: [embedding_size]f32,
    /// The spectral centroid, Hz: each window's from its magnitude summed
    /// over time, their geometric mean; 0 if all are silent.
    centroid: f32,
};

/// A track's embedding, mono at 48 kHz: its windows' embeddings averaged,
/// back to length 1.
pub fn embed(m: *const Model, gpa: Allocator, mono: []const f32) !Analysis {
    var ctx = Ctx.init(gpa);
    defer ctx.deinit();
    var imgs: [windows_per_track]Array = undefined;
    var specs: [windows_per_track]Array = undefined;
    for (starts(mono.len), &imgs, &specs) |s, *img, *spec| img.*, spec.* = try m.image(&ctx, gpa, mono[@min(s, mono.len)..@min(mono.len, s + window_samples)]);
    const y = try m.compiled.apply(&ctx, try ctx.stack(&imgs, 0));
    const sp = try ctx.stack(&specs, 0);
    ctx.releaseAllButThese(&.{ y, sp });
    try mlx.eval(&.{ y, sp });
    const rows = mlx.dataF32(y);
    var out: Analysis = .{ .embedding = @splat(0), .centroid = 0 };
    for (0..windows_per_track) |k| for (&out.embedding, rows[k * embedding_size ..][0..embedding_size]) |*o, v| {
        o.* += v;
    };
    var ss: f32 = 0;
    for (out.embedding) |v| ss += v * v;
    const inv = 1 / @max(@sqrt(ss), 1e-12);
    for (&out.embedding) |*v| v.* *= inv;
    out.centroid = centroid(mlx.dataF32(sp));
    return out;
}

/// The geometric mean of the windows' centroids, `bins` magnitudes a window.
fn centroid(spectra: []const f32) f32 {
    const bins = n_fft / 2 + 1;
    var logs: f64 = 0;
    var n: f64 = 0;
    var at: usize = 0;
    while (at + bins <= spectra.len) : (at += bins) {
        var num: f64 = 0;
        var den: f64 = 0;
        for (spectra[at..][0..bins], 0..) |v, k| {
            num += @as(f64, v) * @as(f64, @floatFromInt(k * sample_rate)) / n_fft;
            den += v;
        }
        if (den <= 1e-6) continue;
        logs += @log2(@max(num / den, 20));
        n += 1;
    }
    return if (n == 0) 0 else @floatCast(std.math.exp2(logs / n));
}

/// As laion_clap rounds audio to 16 bits before its model.
fn quantize(v: f32) f32 {
    const c = std.math.clamp(v, -1, 1);
    return @as(f32, @floatFromInt(@as(i16, @intFromFloat(c * 32767)))) / 32767;
}

/// torch's bicubic interpolation (a = -0.75, corners aligned, edges held)
/// from 1001 frames to 1024, as a (1001, 1024) matrix.
fn stretchMatrix(gpa: Allocator) ![]f32 {
    const out = try gpa.alloc(f32, frames * image_frames);
    @memset(out, 0);
    const scale: f32 = @as(f32, frames - 1) / @as(f32, image_frames - 1);
    for (0..image_frames) |i| {
        const real = scale * @as(f32, @floatFromInt(i));
        const x0: isize = @intFromFloat(@floor(real));
        const t = real - @floor(real);
        for (cubic(t), 0..) |w, k| {
            const src: usize = @intCast(std.math.clamp(x0 - 1 + @as(isize, @intCast(k)), 0, frames - 1));
            out[src * image_frames + i] += w;
        }
    }
    return out;
}

fn cubic(t: f32) [4]f32 {
    const a: f32 = -0.75;
    const near = struct {
        fn f(x: f32) f32 {
            return ((a + 2) * x - (a + 3)) * x * x + 1;
        }
    }.f;
    const far = struct {
        fn f(x: f32) f32 {
            return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
        }
    }.f;
    return .{ far(t + 1), near(t), near(1 - t), far(2 - t) };
}

/// One Swin block on x (B, res², C): attention within windows, every other
/// block's windows shifted by half a window, then the MLP.
fn block(ctx: *Ctx, x: Array, blk: Block, b: c_int, res: c_int, c: c_int, nh: c_int) Error!Array {
    const nw = @divExact(res, win);
    var h = try ctx.reshape(try layerNorm(ctx, x, blk.norm1), &.{ b, res, res, c });
    if (blk.shift) h = try roll(ctx, h, win / 2);
    h = try ctx.reshape(try ctx.transpose(try ctx.reshape(h, &.{ b, nw, win, nw, win, c }), &.{ 0, 1, 3, 2, 4, 5 }), &.{ -1, win * win, c });
    h = try attention(ctx, h, blk, b, nw * nw, c, nh);
    h = try ctx.reshape(try ctx.transpose(try ctx.reshape(h, &.{ b, nw, nw, win, win, c }), &.{ 0, 1, 3, 2, 4, 5 }), &.{ b, res, res, c });
    if (blk.shift) h = try roll(ctx, h, res - win / 2);
    const y = try ctx.add(x, try ctx.reshape(h, &.{ b, res * res, c }));
    const f = try gelu(ctx, try linear(ctx, try layerNorm(ctx, y, blk.norm2), blk.fc1));
    return ctx.add(y, try linear(ctx, f, blk.fc2));
}

/// Self-attention in each window of x (B · windows, 64, C).
fn attention(ctx: *Ctx, x: Array, blk: Block, b: c_int, windows: c_int, c: c_int, nh: c_int) Error!Array {
    const hd = @divExact(c, nh);
    const bw = mlx.dim(x, 0);
    const n = win * win;
    const qkv = try ctx.transpose(try ctx.reshape(try linear(ctx, x, blk.qkv), &.{ bw, n, 3, nh, hd }), &.{ 2, 0, 3, 1, 4 });
    var p: [3]Array = undefined;
    for (&p, 0..) |*y, i| y.* = try ctx.reshape(try ctx.sliceAxis(qkv, 0, @intCast(i), @intCast(i + 1)), &.{ bw, nh, n, hd });
    const scale = try ctx.scalar(1 / @sqrt(@as(f32, @floatFromInt(hd))));
    var s = try ctx.matmul(try ctx.mul(p[0], scale), try ctx.transpose(p[1], &.{ 0, 1, 3, 2 }));
    s = try ctx.add(try ctx.reshape(s, &.{ b, windows, nh, n, n }), blk.bias);
    s = try ctx.softmax(try ctx.reshape(s, &.{ bw, nh, n, n }), -1);
    const o = try ctx.matmul(s, p[2]);
    return linear(ctx, try ctx.reshape(try ctx.transpose(o, &.{ 0, 2, 1, 3 }), &.{ bw, n, c }), blk.proj);
}

/// torch.roll by -s on the two spatial axes of (B, H, W, C): out[i] = x[i + s].
fn roll(ctx: *Ctx, x: Array, s: c_int) Error!Array {
    var y = x;
    for ([_]i32{ 1, 2 }) |ax| {
        const n = mlx.dim(y, ax);
        y = try ctx.concat(&.{ try ctx.sliceAxis(y, ax, s, n), try ctx.sliceAxis(y, ax, 0, s) }, ax);
    }
    return y;
}

/// Each 2 × 2 patches into one: (B, res², C) to (B, res²/4, 2C).
fn merge(ctx: *Ctx, x: Array, mg: Merge, b: c_int, res: c_int, c: c_int) Error!Array {
    const h2 = @divExact(res, 2);
    // Concatenated as torch does: (0,0), (1,0), (0,1), (1,1), row first.
    const y = try ctx.reshape(try ctx.transpose(try ctx.reshape(x, &.{ b, h2, 2, h2, 2, c }), &.{ 0, 1, 3, 4, 2, 5 }), &.{ b, h2 * h2, 4 * c });
    return ctx.matmul(try layerNorm(ctx, y, mg.norm), mg.w);
}

/// Exact GELU, as torch's nn.GELU.
fn gelu(ctx: *Ctx, x: Array) Error!Array {
    const e = try ctx.erf(try ctx.mul(x, try ctx.scalar(std.math.sqrt1_2)));
    return ctx.mul(try ctx.mul(x, try ctx.add(e, try ctx.scalar(1))), try ctx.scalar(0.5));
}

fn linear(ctx: *Ctx, x: Array, l: Lin) Error!Array {
    return ctx.add(try ctx.matmul(x, l.w), l.b);
}

fn layerNorm(ctx: *Ctx, x: Array, n: Norm) Error!Array {
    return ctx.layerNorm(x, n.w, n.b, ln_eps);
}

/// Parameters by name, float32; linear weights (out, in) as (in, out).
const Loader = struct {
    ctx: *Ctx,
    ck: *const torch.Checkpoint,

    fn tensor(l: *Loader, key: []const u8) Error!torch.Tensor {
        return l.ck.tensors.get(key) orelse {
            std.log.err("the weights have no {s}: not CLAP's music checkpoint?", .{key});
            return error.Mlx;
        };
    }

    fn get(l: *Loader, key: []const u8) Error!Array {
        const t = try l.tensor(key);
        const a = try l.ctx.fromBytes(switch (t.dtype) {
            .float16 => .float16,
            .bfloat16 => .bfloat16,
            .float32 => .float32,
        }, t.data, t.shape);
        return if (mlx.dtype(a) == .float32) a else l.ctx.astype(a, .float32);
    }

    fn at(l: *Loader, prefix: []const u8, name: []const u8) Error!Array {
        var b: [160]u8 = undefined;
        return l.get(std.fmt.bufPrint(&b, "{s}{s}", .{ prefix, name }) catch return error.Mlx);
    }

    fn weight(l: *Loader, prefix: []const u8, name: []const u8) Error!Array {
        var b: [160]u8 = undefined;
        const key = std.fmt.bufPrint(&b, "{s}{s}.weight", .{ prefix, name }) catch return error.Mlx;
        return l.ctx.contiguous(try l.ctx.transpose(try l.get(key), &.{ 1, 0 }));
    }

    fn linear(l: *Loader, prefix: []const u8, name: []const u8) Error!Lin {
        var b: [160]u8 = undefined;
        const key = std.fmt.bufPrint(&b, "{s}{s}.bias", .{ prefix, name }) catch return error.Mlx;
        return .{ .w = try l.weight(prefix, name), .b = try l.get(key) };
    }

    fn norm(l: *Loader, prefix: []const u8, name: []const u8) Error!Norm {
        var b: [160]u8 = undefined;
        return .{
            .w = try l.get(std.fmt.bufPrint(&b, "{s}{s}.weight", .{ prefix, name }) catch return error.Mlx),
            .b = try l.get(std.fmt.bufPrint(&b, "{s}{s}.bias", .{ prefix, name }) catch return error.Mlx),
        };
    }

    /// (1 or windows, heads, 64, 64): the block's relative position bias
    /// from its table, the checkpoint's shift mask added when shifted.
    fn bias(l: *Loader, gpa: Allocator, prefix: []const u8, nh: c_int, shift: bool) !Array {
        var b: [160]u8 = undefined;
        const t = try l.tensor(std.fmt.bufPrint(&b, "{s}attn.relative_position_bias_table", .{prefix}) catch return error.Mlx);
        const n: usize = @intCast(nh);
        const span = 2 * win - 1;
        const table = try gpa.alloc(f32, span * span * n);
        defer gpa.free(table);
        switch (t.dtype) {
            .float32 => {
                if (t.data.len != table.len * 4) return error.Mlx;
                @memcpy(std.mem.sliceAsBytes(table), t.data);
            },
            .float16 => {
                if (t.data.len != table.len * 2) return error.Mlx;
                for (table, 0..) |*v, k| v.* = @as(f16, @bitCast(std.mem.readInt(u16, t.data[2 * k ..][0..2], .little)));
            },
            .bfloat16 => return error.Mlx,
        }
        const out = try gpa.alloc(f32, n * win * win * win * win);
        defer gpa.free(out);
        const tokens = win * win;
        for (0..tokens) |i| for (0..tokens) |j| {
            const row = (i / win + win - 1 - j / win) * span + (i % win + win - 1 - j % win);
            for (0..n) |h| out[(h * tokens + i) * tokens + j] = table[row * n + h];
        };
        const bias_ = try l.ctx.fromSlice(f32, out, &.{ 1, nh, tokens, tokens });
        if (!shift) return bias_;
        const mask = try l.at(prefix, "attn_mask");
        return l.ctx.add(try l.ctx.reshape(mask, &.{ mlx.dim(mask, 0), 1, tokens, tokens }), bias_);
    }
};

test "windows from 10% to 90% of a long track, one at 0 for a short one" {
    try std.testing.expectEqual(@as([windows_per_track]usize, @splat(0)), starts(window_samples / 2));
    const s = starts(window_samples + 1000);
    try std.testing.expectEqual(@as(usize, 100), s[0]);
    try std.testing.expectEqual(@as(usize, 900), s[windows_per_track - 1]);
}

test "the bicubic stretch keeps a constant and the ends" {
    const gpa = std.testing.allocator;
    const m = try stretchMatrix(gpa);
    defer gpa.free(m);
    for (0..image_frames) |i| {
        var sum: f32 = 0;
        for (0..frames) |s| sum += m[s * image_frames + i];
        try std.testing.expectApproxEqAbs(@as(f32, 1), sum, 1e-5);
    }
    try std.testing.expectApproxEqAbs(@as(f32, 1), m[0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1), m[(frames - 1) * image_frames + image_frames - 1], 1e-5);
}
