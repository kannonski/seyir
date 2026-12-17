//! seyir-styles: what a track is, from one CLAP pass on the GPU (MLX):
//! clap.zig's embedding of six 10 s windows, and the linear heads read off
//! it (clap_heads.zig). One line per file: path, the top styles with their
//! scores ("Family---Style:score", semicolon-separated), with --embed the
//! embedding, with --moods the feels (voice bright dance happy sad
//! aggressive relaxed party, space-separated), analysis milliseconds.

const std = @import("std");
const mlx = @import("mlx.zig");
const clap = @import("clap.zig");
const clap_heads = @import("clap_heads.zig");
const engine = @import("engine.zig");
const audio = @import("audio.zig");
const store = @import("store.zig");
const Io = std.Io;

comptime {
    std.debug.assert(clap.embedding_size == clap_heads.dim);
}

const weights_name = "clap/" ++ clap.weights_file;
const weights_url = "https://github.com/kannonski/seyir/releases/download/weights-1/clap-audio.safetensors";

const usage =
    \\usage: seyir-styles [options] FILE...
    \\
    \\  --weights FILE   CLAP's audio half, as scripts/clap-audio.py makes it
    \\                   (default: built in, or ~/.cache/seyir/clap/audio.safetensors)
    \\  --top N          styles printed a track (default: 5)
    \\  --embed          also print each track's embedding (512 float16,
    \\                   little-endian, base64), for tracks that sound alike
    \\  --moods          also print each track's feels
    \\  --engine         print the engine and exit
    \\
;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    var buf: [1 << 16]u8 = undefined;
    var stdout = Io.File.stdout().writerStreaming(io, &buf);
    const w = &stdout.interface;

    const args = try init.minimal.args.toSlice(arena);
    var files: std.ArrayList([]const u8) = .empty;
    var weights: ?[]const u8 = null;
    var top: usize = 5;
    var embed = false;
    var feels = false;
    var which = false;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (eql(a, "--weights")) {
            weights = try value(args, &i);
        } else if (eql(a, "--top")) {
            top = std.fmt.parseInt(usize, try value(args, &i), 10) catch return usageError();
        } else if (eql(a, "--embed")) {
            embed = true;
        } else if (eql(a, "--moods")) {
            feels = true;
        } else if (eql(a, "--engine")) {
            which = true;
        } else if (a.len > 0 and a[0] == '-') {
            return usageError();
        } else try files.append(arena, a);
    }
    if (!which and files.items.len == 0) return usageError();
    if (comptime !engine.has_mlx) {
        std.debug.print("This seyir-styles is built without MLX.\n", .{});
        return error.NoMlx;
    }
    if (which) {
        try w.writeAll("engine mlx\n");
        return w.flush();
    }
    const home = init.environ_map.get("HOME") orelse init.environ_map.get("USERPROFILE");
    const path = weights orelse weightsPath(io, arena, home) orelse {
        std.debug.print(
            \\No CLAP weights found. The audio half of LAION's music checkpoint (CC0, 138 MB):
            \\  curl -fL --create-dirs -o ~/.cache/seyir/{s} {s}
            \\(or scripts/fetch-weights.sh for all the models')
            \\
        , .{ weights_name, weights_url });
        return error.NoWeights;
    };
    mlx.init();
    mlx.limitCache(4 << 30);
    const model = clap.Model.load(gpa, io, path) catch |err| {
        std.debug.print("loading {s}: {t}: {s}\n", .{ path, err, mlx.lastError() });
        return err;
    };
    defer model.deinit();
    const heads = try clap_heads.Heads.init(gpa);
    defer heads.deinit(gpa);
    const p = try gpa.alloc(f32, heads.names.len);
    defer gpa.free(p);
    const order = try gpa.alloc(usize, heads.names.len);
    defer gpa.free(order);

    for (files.items) |file| {
        const mono = audio.file(gpa, io, file, clap.sample_rate) catch |err| {
            std.debug.print("{s}: {t}\n", .{ file, err });
            continue;
        };
        defer gpa.free(mono);
        const t0 = Io.Timestamp.now(io, .awake);
        defer mlx.clearCache();
        const an = clap.embed(model, gpa, mono) catch |err| {
            std.debug.print("{s}: {t}: {s}\n", .{ file, err, mlx.lastError() });
            continue;
        };
        heads.styles(&an.embedding, p);
        for (order, 0..) |*o, k| o.* = k;
        std.mem.sort(usize, order, @as([]const f32, p), struct {
            fn more(s: []const f32, a: usize, b: usize) bool {
                return s[a] > s[b];
            }
        }.more);
        const ms = engine.since(io, t0) * 1000;
        try w.print("{s}\t", .{file});
        for (order[0..@min(top, order.len)], 0..) |k, n| try w.print("{s}{s}:{d:.3}", .{ if (n > 0) ";" else "", heads.names[k], p[k] });
        if (embed) {
            var half: [clap.embedding_size]f16 = undefined;
            for (&half, an.embedding) |*h, x| h.* = @floatCast(x);
            var b64: [std.base64.standard.Encoder.calcSize(@sizeOf(@TypeOf(half)))]u8 = undefined;
            try w.print("\t{s}", .{std.base64.standard.Encoder.encode(&b64, std.mem.asBytes(&half))});
        }
        if (feels) {
            try w.writeAll("\t");
            for (heads.feels(&an.embedding, an.centroid), 0..) |v, k| try w.print("{s}{d:.3}", .{ if (k > 0) " " else "", v });
        }
        try w.print("\t{d:.0}\n", .{ms});
        try w.flush();
    }
}

/// CLAP's audio half: built in, or in ~/.cache/seyir.
fn weightsPath(io: Io, arena: std.mem.Allocator, home: ?[]const u8) ?[]const u8 {
    if (store.embedded(weights_name) != null) return store.builtin ++ weights_name;
    const p = std.fmt.allocPrint(arena, "{s}/.cache/seyir/{s}", .{ home orelse return null, weights_name }) catch return null;
    return if (engine.exists(io, p)) p else null;
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn value(args: []const []const u8, i: *usize) ![]const u8 {
    i.* += 1;
    if (i.* >= args.len) return usageError();
    return args[i.*];
}

fn usageError() error{Usage} {
    std.debug.print("{s}", .{usage});
    return error.Usage;
}
