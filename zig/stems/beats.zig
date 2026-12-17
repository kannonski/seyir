//! seyir-beats: beats and downbeats with Beat This! on the GPU (MLX), or on
//! ONNX Runtime (engine.zig). One line per file: path, beat times, downbeat
//! times (seconds, comma-separated), analysis milliseconds.

const std = @import("std");
const seyir = @import("seyir");
const mlx = @import("mlx.zig");
const beatthis = @import("beatthis.zig");
const beatthis_ort = @import("beatthis_ort.zig");
const engine = @import("engine.zig");
const ort = @import("ort.zig");
const audio = @import("audio.zig");
const store = @import("store.zig");
const Io = std.Io;

const checkpoint = "beat_this-final0.ckpt";
const checkpoint_url = "https://cloud.cp.jku.at/public.php/dav/files/7ik4RrBKTS273gp/final0.ckpt";

const usage =
    \\usage: seyir-beats [options] FILE...
    \\
    \\  --weights FILE   Beat This! checkpoint (default: beat_this-final0.ckpt in
    \\                   ~/.cache/seyir, else in ~/.cache/torch/hub/checkpoints),
    \\                   or for ONNX Runtime its graph (default:
    \\                   ~/.cache/seyir/beat_this-final0.onnx)
    \\  --batch N        30 s chunks per forward pass, 1 to 64 (default: 1, the
    \\                   fastest compiled)
    \\  --logits DIR     also write each file's frame logits, 50 a second, to
    \\                   DIR/<name>.f32: all beat logits, then all downbeat ones
    \\  --out-dir DIR    also keep each file's beats in DIR/<name>.beats
    \\  --out FILE       keep the beats of the one FILE given there (for the host)
    \\  --ids DIR        keep each file's beats in DIR/<id>.beats, under the hash of
    \\                   its audio as the decks find them, and answer "FILE<tab>id";
    \\                   kept ones are not found again
    \\
    \\FILE - takes the files from stdin, a line each. A file that fails is
    \\answered "FILE<tab>-".
    \\
++ engine.backends_usage;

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
    var logits_dir: ?[]const u8 = null;
    var out_dir: ?[]const u8 = null;
    var out_file: ?[]const u8 = null;
    var ids_path: ?[]const u8 = null;
    var batch: usize = 1;
    var backend: engine.Backend = .auto;
    var which = false;
    var threads: u32 = 0;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (eql(a, "--weights")) {
            weights = try value(args, &i);
        } else if (eql(a, "--logits")) {
            logits_dir = try value(args, &i);
        } else if (eql(a, "--out-dir")) {
            out_dir = try value(args, &i);
        } else if (eql(a, "--out")) {
            out_file = try value(args, &i);
        } else if (eql(a, "--ids")) {
            ids_path = try value(args, &i);
        } else if (eql(a, "--batch")) {
            batch = try std.fmt.parseInt(usize, try value(args, &i), 10);
            if (batch == 0 or batch > 64) return usageError();
        } else if (eql(a, "--engine")) {
            which = true;
        } else if (eql(a, "--backend")) {
            backend = std.meta.stringToEnum(engine.Backend, try value(args, &i)) orelse return usageError();
        } else if (eql(a, "--threads")) {
            threads = engine.parseThreads(try value(args, &i)) catch return usageError();
        } else if (a.len > 1 and a[0] == '-') {
            return usageError();
        } else {
            try files.append(arena, a);
        }
    }
    if (!which and (files.items.len == 0 or (out_file != null and files.items.len != 1))) return usageError();
    const home = init.environ_map.get("HOME") orelse init.environ_map.get("USERPROFILE");
    const timer: Timer = .{ .gpa = gpa, .io = io, .arena = arena, .home = home, .batch = batch, .threads = threads };
    const b = if (weights == null) engine.choose(gpa, io, arena, home, "beats", backend, &timer) else engine.resolve(io, arena, home, backend);
    if (which) {
        try w.print("engine {t}\n", .{b});
        return w.flush();
    }
    var rt: ?ort.Runtime = null;
    defer if (rt) |*r| r.close();
    if (engine.provider(b)) |p| rt = try engine.runtime(gpa, io, home, p);
    const net = try load(gpa, io, arena, home, weights, b, if (rt) |*r| r else null, threads);
    defer net.deinit();

    var ids: ?Io.Dir = if (ids_path) |p| try Io.Dir.cwd().createDirPathOpen(io, p, .{}) else null;
    defer if (ids) |*d| d.close(io);
    const o: Opts = .{ .net = net, .batch = batch, .ids = ids, .out_dir = out_dir, .out_file = out_file, .logits_dir = logits_dir };
    const piped = files.items.len == 1 and eql(files.items[0], "-");
    var in_buf: [std.fs.max_path_bytes + 1]u8 = undefined;
    var stdin = Io.File.stdin().readerStreaming(io, &in_buf);
    var k: usize = 0;
    while (true) : (k += 1) {
        const file = if (piped)
            (stdin.interface.takeDelimiter('\n') catch break) orelse break
        else if (k < files.items.len) files.items[k] else break;
        if (file.len == 0) continue;
        one(gpa, io, w, o, file) catch |err| {
            std.debug.print("{s}: {t} {s}\n", .{ file, err, net.lastError() });
            try w.print("{s}\t-\n", .{file});
        };
        try w.flush();
    }
}

/// Beat This! on `b`, from `weights` or where it is kept; `rt` for ONNX Runtime's.
fn load(gpa: std.mem.Allocator, io: Io, arena: std.mem.Allocator, home: ?[]const u8, weights: ?[]const u8, b: engine.Backend, rt: ?*ort.Runtime, threads: u32) !Net {
    if (engine.provider(b)) |p| {
        const graph = weights orelse try engine.graph(io, arena, home, beatthis_ort.file);
        return .{ .ort = try beatthis_ort.Model.load(gpa, io, rt.?, graph, p, threads) };
    }
    if (comptime !engine.has_mlx) {
        std.debug.print("This seyir-beats is built without MLX: --backend cpu, cuda, directml or coreml.\n", .{});
        return error.NoMlx;
    }
    const path = weights orelse checkpointPath(io, arena, home) orelse {
        std.debug.print("No Beat This! checkpoint found. The authors' is 81 MB:\n  curl -fL --create-dirs -o ~/.cache/seyir/{s} {s}\n", .{ checkpoint, checkpoint_url });
        return error.NoWeights;
    };
    // MLX's default TF32 products on M5 alone change the grid of 15 tracks in 32.
    _ = setenv("MLX_ENABLE_TF32", "0", 1);
    mlx.init();
    // As fast (beats 9% slower), a third of the memory or less.
    mlx.limitCache(4 << 30);
    return .{ .mlx = beatthis.Model.load(gpa, io, path) catch |err| {
        std.debug.print("loading {s}: {t}: {s}\n", .{ path, err, mlx.lastError() });
        return err;
    } };
}

/// Built in, in ~/.cache/seyir, or in torch's cache.
fn checkpointPath(io: Io, arena: std.mem.Allocator, home: ?[]const u8) ?[]const u8 {
    if (store.embedded(checkpoint) != null) return store.builtin ++ checkpoint;
    const h = home orelse return null;
    for ([_][]const u8{ ".cache/seyir", ".cache/torch/hub/checkpoints" }) |dir| {
        const p = std.fmt.allocPrint(arena, "{s}/{s}/{s}", .{ h, dir, checkpoint }) catch return null;
        if (engine.exists(io, p)) return p;
    }
    return null;
}

/// For --backend auto: 30 s of noise on each engine (engine.choose).
const Timer = struct {
    gpa: std.mem.Allocator,
    io: Io,
    arena: std.mem.Allocator,
    home: ?[]const u8,
    batch: usize,
    threads: u32,

    pub fn can(t: *const Timer, b: engine.Backend) bool {
        if (engine.provider(b) != null) return engine.exists(t.io, std.fmt.allocPrint(t.arena, "{s}/.cache/seyir/{s}", .{ t.home orelse return false, beatthis_ort.file }) catch return false);
        return checkpointPath(t.io, t.arena, t.home) != null;
    }

    pub fn time(t: *const Timer, b: engine.Backend) !f64 {
        var rt: ?ort.Runtime = null;
        defer if (rt) |*r| r.close();
        if (engine.provider(b)) |p| rt = try engine.runtime(t.gpa, t.io, t.home, p);
        defer if (comptime engine.has_mlx) if (b == .mlx) mlx.clearCache();
        const net = try load(t.gpa, t.io, t.arena, t.home, null, b, if (rt) |*r| r else null, t.threads);
        defer net.deinit();
        const mono = try engine.noise(t.gpa, 30 * beatthis.sample_rate);
        defer t.gpa.free(mono);
        (try net.logits(t.gpa, mono, t.batch)).deinit(t.gpa);
        const t0 = Io.Timestamp.now(t.io, .awake);
        (try net.logits(t.gpa, mono, t.batch)).deinit(t.gpa);
        return engine.since(t.io, t0);
    }
};

/// Beat This! on the engine picked.
const Net = union(enum) {
    mlx: if (engine.has_mlx) *beatthis.Model else void,
    ort: *beatthis_ort.Model,

    fn logits(n: Net, gpa: std.mem.Allocator, mono: []const f32, batch: usize) !beatthis.Logits {
        return switch (n) {
            .mlx => |m| if (comptime engine.has_mlx) beatthis.logits(m, gpa, mono, batch) else unreachable,
            .ort => |m| m.logits(gpa, mono),
        };
    }

    fn lastError(n: Net) []const u8 {
        return if (comptime engine.has_mlx) (if (n == .mlx) mlx.lastError() else "") else "";
    }

    fn deinit(n: Net) void {
        switch (n) {
            .mlx => |m| if (comptime engine.has_mlx) m.deinit(),
            .ort => |m| m.deinit(),
        }
    }
};

const Opts = struct {
    net: Net,
    batch: usize,
    ids: ?Io.Dir,
    out_dir: ?[]const u8,
    out_file: ?[]const u8,
    logits_dir: ?[]const u8,
};

fn one(gpa: std.mem.Allocator, io: Io, w: *Io.Writer, o: Opts, file: []const u8) !void {
    const id = if (o.ids != null) try seyir.marks.trackId(io, file) else 0;
    var id_buf: [32]u8 = undefined;
    const id_name = std.fmt.bufPrint(&id_buf, "{x:0>16}.beats", .{id}) catch unreachable;
    if (o.ids) |dir| if (seyir.netbeats.current(io, dir, id_name)) return w.print("{s}\t{x:0>16}\n", .{ file, id });
    const mono = try decodeMono22k(gpa, io, file);
    defer gpa.free(mono);
    const t0 = Io.Timestamp.now(io, .awake);
    const l = try o.net.logits(gpa, mono, o.batch);
    defer l.deinit(gpa);
    const b = try beatthis.peaks(gpa, l);
    defer b.deinit(gpa);
    const ms = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).toNanoseconds() - t0.toNanoseconds())) / 1e6;
    if (o.ids) |dir| {
        try seyir.netbeats.write(io, dir, id_name, b.beats, b.downbeats);
        try w.print("{s}\t{x:0>16}\n", .{ file, id });
    } else {
        try w.print("{s}\t", .{file});
        for (b.beats, 0..) |x, k| try w.print("{s}{d:.2}", .{ if (k > 0) "," else "", x });
        try w.writeAll("\t");
        for (b.downbeats, 0..) |x, k| try w.print("{s}{d:.2}", .{ if (k > 0) "," else "", x });
        try w.print("\t{d:.0}\n", .{ms});
    }
    if (o.out_dir) |dir| {
        const name = try std.fmt.allocPrint(gpa, "{s}.beats", .{std.fs.path.basename(file)});
        defer gpa.free(name);
        var d = try Io.Dir.cwd().openDir(io, dir, .{});
        defer d.close(io);
        try seyir.netbeats.write(io, d, name, b.beats, b.downbeats);
    }
    if (o.out_file) |p| {
        var d = try Io.Dir.cwd().openDir(io, std.fs.path.dirname(p) orelse ".", .{});
        defer d.close(io);
        try seyir.netbeats.write(io, d, std.fs.path.basename(p), b.beats, b.downbeats);
    }
    if (o.logits_dir) |dir| {
        const name = try std.fmt.allocPrint(gpa, "{s}/{s}.f32", .{ dir, std.fs.path.basename(file) });
        defer gpa.free(name);
        const both = try std.mem.concat(gpa, f32, &.{ l.beat, l.downbeat });
        defer gpa.free(both);
        try Io.Dir.cwd().writeFile(io, .{ .sub_path = name, .data = std.mem.sliceAsBytes(both) });
    }
}

/// Decodes `path` to mono (the channels' mean, as Beat This!) at 22050 Hz.
extern fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

fn decodeMono22k(gpa: std.mem.Allocator, io: Io, path: []const u8) ![]f32 {
    var d = try seyir.decode.file(gpa, io, path);
    defer d.deinit(gpa);
    return audio.monoHq(gpa, d.samples, d.channels, d.sample_rate, beatthis.sample_rate);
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
