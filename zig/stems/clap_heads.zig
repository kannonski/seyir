//! What seyir reads off a track's CLAP embedding, all linear, from
//! clap_heads.bin (scripts/clap-heads.py): its styles, and the feels the
//! library keeps.

const std = @import("std");
const Allocator = std.mem.Allocator;

pub const dim = 512;
/// The library's order (library.zig `Feel`).
pub const feels_n = 8;
const learnt = 7;
const raw = @embedFile("clap_heads.bin");
/// The centroids (Hz) brightness 0 and 1 stand for.
const dark_hz = 100;
const bright_hz = 8000;

pub const Heads = struct {
    /// "Family---Style".
    names: []const []const u8,
    w: []const f32,
    b: []const f32,
    /// voice, dance, happy, sad, aggressive, relaxed, party.
    fw: [learnt][dim]f32,
    fb: [learnt]f32,

    pub fn init(gpa: Allocator) !Heads {
        if (raw.len < 12 or !std.mem.eql(u8, raw[0..4], "SYCH") or u32At(4) != dim) return error.BadHeads;
        const n = u32At(8);
        const names = try gpa.alloc([]const u8, n);
        errdefer gpa.free(names);
        var at: usize = 12;
        for (names) |*s| {
            if (at >= raw.len or at + 1 + raw[at] > raw.len) return error.BadHeads;
            s.* = raw[at + 1 ..][0..raw[at]];
            at += 1 + raw[at];
        }
        if (raw.len - at != n * dim * 2 + n * 4 + learnt * dim * 4 + learnt * 4) return error.BadHeads;
        const w = try gpa.alloc(f32, n * dim);
        errdefer gpa.free(w);
        for (w, 0..) |*v, k| v.* = @as(f16, @bitCast(std.mem.readInt(u16, raw[at + 2 * k ..][0..2], .little)));
        at += n * dim * 2;
        const b = try gpa.alloc(f32, n);
        errdefer gpa.free(b);
        for (b, 0..) |*v, k| v.* = f32At(at + 4 * k);
        at += n * 4;
        var h: Heads = .{ .names = names, .w = w, .b = b, .fw = undefined, .fb = undefined };
        for (&h.fw, 0..) |*row, r| for (row, 0..) |*v, k| {
            v.* = f32At(at + 4 * (r * dim + k));
        };
        at += learnt * dim * 4;
        for (&h.fb, 0..) |*v, k| v.* = f32At(at + 4 * k);
        return h;
    }

    pub fn deinit(h: Heads, gpa: Allocator) void {
        gpa.free(h.names);
        gpa.free(h.w);
        gpa.free(h.b);
    }

    /// Each style's probability into `out` (names.len).
    pub fn styles(h: *const Heads, e: *const [dim]f32, out: []f32) void {
        for (out, h.b, 0..) |*o, b, s| o.* = sigmoid(dot(h.w[s * dim ..][0..dim], e) + b);
    }

    /// voice, bright, dance, happy, sad, aggressive, relaxed, party, 0 to 1;
    /// `centroid` (Hz, clap.Analysis) gives the brightness.
    pub fn feels(h: *const Heads, e: *const [dim]f32, centroid: f32) [feels_n]f32 {
        var out: [feels_n]f32 = undefined;
        out[0] = sigmoid(dot(&h.fw[0], e) + h.fb[0]);
        out[1] = if (centroid > 0) std.math.clamp((@log2(centroid) - @log2(@as(f32, dark_hz))) / (@log2(@as(f32, bright_hz)) - @log2(@as(f32, dark_hz))), 0, 1) else 0;
        for (out[2..], h.fw[1..], h.fb[1..]) |*o, *w, b| o.* = sigmoid(dot(w, e) + b);
        return out;
    }
};

fn dot(a: *const [dim]f32, b: *const [dim]f32) f32 {
    const V = @Vector(16, f32);
    var acc: V = @splat(0);
    var k: usize = 0;
    while (k < dim) : (k += 16) acc += @as(V, a[k..][0..16].*) * @as(V, b[k..][0..16].*);
    return @reduce(.Add, acc);
}

fn sigmoid(x: f32) f32 {
    return 1 / (1 + @exp(-x));
}

fn u32At(at: usize) u32 {
    return std.mem.readInt(u32, raw[at..][0..4], .little);
}

fn f32At(at: usize) f32 {
    return @bitCast(u32At(at));
}

test "the heads read whole, every style named Family---Style" {
    const h = try Heads.init(std.testing.allocator);
    defer h.deinit(std.testing.allocator);
    try std.testing.expect(h.names.len > 20);
    for (h.names) |s| try std.testing.expect(std.mem.indexOf(u8, s, "---") != null);
    var e: [dim]f32 = @splat(0);
    e[0] = 1;
    const p = try std.testing.allocator.alloc(f32, h.names.len);
    defer std.testing.allocator.free(p);
    h.styles(&e, p);
    for (p) |v| try std.testing.expect(v > 0 and v < 1);
    const f = h.feels(&e, @sqrt(@as(f32, dark_hz * bright_hz)));
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), f[1], 1e-4);
}
