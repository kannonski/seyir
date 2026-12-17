//! seyir-stems: split a track into drums, bass, other and vocals with SCNet
//! Roformer, on whichever engine splits fastest on this computer: MLX (on an
//! Apple GPU, or the CPU on Linux), or ONNX Runtime on a GPU it has a provider
//! for or on the CPU.
//! Writes DIR/<source>.wav, float32 stereo 44.1 kHz.

const std = @import("std");
const seyir = @import("seyir");
const mlx = @import("mlx.zig");
const scnet = @import("scnet.zig");
const serve = @import("serve.zig");
const store = @import("store.zig");
const ort = @import("ort.zig");
const engine = @import("engine.zig");
const scnet_ort = @import("scnet_ort.zig");
const lite = @import("lite.zig");
const builtin = @import("builtin");
const Io = std.Io;

pub const checkpoint = "scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt";
const checkpoint_url = "https://github.com/ZFTurbo/Music-Source-Separation-Training/releases/download/v1.0.24/scformer_fp16_musdb_moises_sdr_9.3759.ckpt";

const usage =
    \\usage: seyir-stems [options] FILE
    \\       seyir-stems [options] --serve
    \\
    \\  --out DIR        output directory (default: stems)
    \\  --weights FILE   MSST's SCNet Roformer checkpoint,
    \\                   scnet_roformer_fp16_musdb_moises_sdr_9.3759.ckpt (default:
    \\                   in ~/.cache/seyir)
    \\  --batch N        segments per forward pass (default: 1)
    \\  --overlap F      fraction of each segment (8 s) shared with the next
    \\                   (default: 0.25)
    \\  --no-compile     run the graph eagerly instead of compiling it
    \\  --float32        float32 throughout (default on the CPU; on the GPU
    \\                   float16 weights and activations, redone in float32 if
    \\                   they overflow)
    \\  --from SECS      separate segment by segment from SECS on, then back
    \\                   (as --serve does)
    \\  --serve          no FILE: tracks come on stdin and stems go to stdout
    \\                   piece by piece, the frames wanted first (see serve.zig)
    \\  --backend B      mlx (Apple GPU, the CPU on Linux), cuda (NVIDIA GPU),
    \\                   directml (GPU on Windows), coreml (Mac GPU) or cpu, the
    \\                   last four on ONNX Runtime; auto (default): the fastest
    \\                   of them here
    \\  --onnx FILE      the network for ONNX Runtime, scnet_roformer.onnx
    \\                   (scripts/onnx/scnet.py; default: in ~/.cache/seyir)
    \\  --threads N      ONNX Runtime's CPU threads (default: its choice)
    \\  --engine         no FILE: print the engine auto uses and how many times
    \\                   faster than playback it splits, timing every engine
    \\                   here the first time (kept in ~/.cache/seyir/stems-engine
    \\                   until seyir-stems changes)
    \\  --calibrate      no FILE: time the engines again (or only --backend B)
    \\  --lite           the CPU stem model (train/lite.py), one thread: its
    \\                   weights lite.safetensors in ~/.cache/seyir, or
    \\                   --weights; auto takes it where SCNet's engine is the
    \\                   CPU
    \\
;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    var buf: [1024]u8 = undefined;
    var stdout = Io.File.stdout().writerStreaming(io, &buf);
    const w = &stdout.interface;

    const args = try init.minimal.args.toSlice(arena);
    var path: ?[]const u8 = null;
    var run: Run = .{ .io = io, .gpa = gpa, .weights = undefined };
    var weights: ?[]const u8 = null;
    var serving = false;
    var calibrate = false;
    var which = false;
    var backend: Backend = .auto;
    var onnx: ?[]const u8 = null;
    var threads: u32 = 0;
    var use_lite = false;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (eql(a, "--out")) {
            run.out_dir = try value(args, &i);
        } else if (eql(a, "--weights")) {
            weights = try value(args, &i);
        } else if (eql(a, "--batch")) {
            run.opts.batch = try std.fmt.parseInt(usize, try value(args, &i), 10);
            if (run.opts.batch == 0) return usageError();
        } else if (eql(a, "--overlap")) {
            run.opts.overlap = try std.fmt.parseFloat(f32, try value(args, &i));
            if (!(run.opts.overlap >= 0 and run.opts.overlap <= 0.9)) return usageError();
        } else if (eql(a, "--no-compile")) {
            run.compile = false;
        } else if (eql(a, "--float32")) {
            run.dtype = .float32;
        } else if (eql(a, "--serve")) {
            serving = true;
        } else if (eql(a, "--calibrate")) {
            calibrate = true;
        } else if (eql(a, "--engine")) {
            which = true;
        } else if (eql(a, "--lite")) {
            use_lite = true;
        } else if (eql(a, "--backend")) {
            backend = std.meta.stringToEnum(Backend, try value(args, &i)) orelse return usageError();
        } else if (eql(a, "--onnx")) {
            onnx = try value(args, &i);
        } else if (eql(a, "--threads")) {
            threads = try std.fmt.parseInt(u32, try value(args, &i), 10);
        } else if (eql(a, "--from")) {
            const v = try std.fmt.parseFloat(f64, try value(args, &i));
            if (!(v >= 0)) return usageError();
            run.from = @intFromFloat(v * scnet.sample_rate);
        } else if ((a.len > 0 and a[0] == '-') or path != null) {
            return usageError();
        } else {
            path = a;
        }
    }
    if (@as(u8, @intFromBool(serving)) + @intFromBool(calibrate) + @intFromBool(which) + @intFromBool(path != null) != 1) return usageError();
    var engines: Engines = .{
        .gpa = gpa,
        .io = io,
        .arena = arena,
        .home = init.environ_map.get("HOME") orelse init.environ_map.get("USERPROFILE"),
        .weights = weights,
        .onnx = onnx,
        .threads = threads,
        .dtype = run.dtype,
    };
    defer engines.deinit();
    // Where SCNet would split on the CPU, the CPU stem model does, if its weights are here.
    if (!use_lite and backend == .auto and weights == null and !calibrate) {
        const pick = engines.kept() orelse try engines.time(.auto);
        if (engine.onCpu(pick.backend)) use_lite = litePath(io, arena, engines.home) != null;
    }
    if (use_lite) return runLite(gpa, io, w, arena, engines.home, weights, path, serving, run.out_dir, run.opts.overlap);
    if (calibrate or which) {
        const pick = (if (which and backend == .auto) engines.kept() else null) orelse try engines.time(backend);
        try w.print("engine {t}, {d:.0} ms a segment, {d:.1}x real time{s}\n", .{ pick.backend, pick.each * 1000, pick.speed(run.opts.overlap), if (engine.onCpu(pick.backend)) ", on the CPU" else "" });
        return w.flush();
    }
    if (backend == .auto) backend = (engines.kept() orelse try engines.time(.auto)).backend;

    if (provider(backend)) |p| {
        const model = try engines.onOrt(p);
        defer model.deinit();
        const seg = model.segments();
        if (serving) return serve.run(gpa, io, .{ .ort = seg }, run.opts.overlap);
        const stereo = try decodeStereo44k(gpa, io, path.?);
        defer gpa.free(stereo);
        const t0 = Io.Timestamp.now(io, .awake);
        try writeStems(gpa, io, run.out_dir, stereo, seg, run.from orelse 0, run.opts.overlap);
        const dur = @as(f64, @floatFromInt(stereo.len / 2)) / scnet.sample_rate;
        const t = secs(t0, Io.Timestamp.now(io, .awake));
        try w.print("{s}: {d:.1} s of audio on ONNX Runtime {s} ({t}), separate and write {d:.2} s ({d:.1}x real time), stems in {s}/\n", .{ path.?, dur, engines.rt.?.version, p, t, dur / t, run.out_dir });
        return w.flush();
    }
    if (!mlx_runs) return error.NoAppleGpu;
    run.weights = try engines.weightsPath();
    mlx.init();
    if (mlx.onCpu()) run.dtype = .float32;
    if (serving) return serve.run(gpa, io, .{ .mlx = run.weights }, run.opts.overlap);
    const file = path.?;
    const t0 = Io.Timestamp.now(io, .awake);
    const stereo = try decodeStereo44k(gpa, io, file);
    defer gpa.free(stereo);
    const t1 = Io.Timestamp.now(io, .awake);

    const t = run.separate(stereo) catch |err| switch (err) {
        error.NonFinite => blk: {
            std.debug.print("float16 overflowed; separating again in float32\n", .{});
            run.dtype = .float32;
            break :blk try run.separate(stereo);
        },
        else => return err,
    };

    const dur = @as(f64, @floatFromInt(stereo.len / 2)) / scnet.sample_rate;
    try w.print("{s}: {d:.1} s of audio, {t}\n", .{ file, dur, run.dtype });
    try w.print("decode {d:.2} s, load {d:.2} s, warm-up {d:.2} s, separate and write {d:.2} s ({d:.0}x real time)\n", .{ secs(t0, t1), t.load, t.warm_up, t.separate, dur / t.separate });
    try w.print("peak GPU memory {d} MB, stems in {s}/\n", .{ mlx.peakMemory() >> 20, run.out_dir });
    try w.flush();
}

const lite_file = "lite.safetensors";

/// The CPU stem model's weights, built in or in ~/.cache/seyir.
fn litePath(io: Io, arena: std.mem.Allocator, home: ?[]const u8) ?[]const u8 {
    if (store.embedded(lite_file) != null) return store.builtin ++ lite_file;
    const p = std.fmt.allocPrint(arena, "{s}/.cache/seyir/{s}", .{ home orelse return null, lite_file }) catch return null;
    Io.Dir.cwd().access(io, p, .{}) catch return null;
    return p;
}

/// The CPU stem model: a file split, served, or timed.
fn runLite(gpa: std.mem.Allocator, io: Io, w: *Io.Writer, arena: std.mem.Allocator, home: ?[]const u8, weights: ?[]const u8, path: ?[]const u8, serving: bool, out_dir: []const u8, overlap: f32) !void {
    const p = weights orelse litePath(io, arena, home) orelse {
        std.debug.print("No CPU stem model: train/README.md makes ~/.cache/seyir/{s}\n", .{lite_file});
        return error.NoWeights;
    };
    const model = try lite.Model.load(gpa, io, p, scnet.segment);
    defer model.deinit();
    const On = struct {
        fn run(ptr: *anyopaque, input: []const f32, out: []f32) anyerror!void {
            const m: *lite.Model = @ptrCast(@alignCast(ptr));
            m.run(input, out);
        }
    };
    const seg: scnet.Segments = .{ .ptr = model, .run = On.run };
    if (serving) return serve.run(gpa, io, .{ .ort = seg }, overlap);
    if (path == null) {
        const each = try perSegment(gpa, io, seg);
        const speed = (1 - overlap) * @as(f64, scnet.segment) / scnet.sample_rate / each;
        try w.print("engine lite, {d:.0} ms a segment, {d:.1}x real time, on the CPU\n", .{ each * 1000, speed });
        return w.flush();
    }
    const stereo = try decodeStereo44k(gpa, io, path.?);
    defer gpa.free(stereo);
    const t0 = Io.Timestamp.now(io, .awake);
    try writeStems(gpa, io, out_dir, stereo, seg, 0, overlap);
    const dur = @as(f64, @floatFromInt(stereo.len / 2)) / scnet.sample_rate;
    const t = secs(t0, Io.Timestamp.now(io, .awake));
    try w.print("{s}: {d:.1} s of audio on the CPU stem model, separate and write {d:.2} s ({d:.1}x real time), stems in {s}/\n", .{ path.?, dur, t, dur / t, out_dir });
    return w.flush();
}

/// The checkpoint in ~/.cache/seyir, or how to get it.
pub fn found(io: Io, arena: std.mem.Allocator, home: []const u8) ![]const u8 {
    const p = try std.fmt.allocPrint(arena, "{s}/.cache/seyir/{s}", .{ home, checkpoint });
    if (Io.Dir.cwd().access(io, p, .{})) |_| return p else |_| {}
    std.debug.print("No SCNet Roformer checkpoint found. MSST's is 40 MB:\n  curl -fL --create-dirs -o ~/.cache/seyir/{s} {s}\n", .{ checkpoint, checkpoint_url });
    return error.NoWeights;
}

const Run = struct {
    io: Io,
    gpa: std.mem.Allocator,
    weights: []const u8,
    out_dir: []const u8 = "stems",
    dtype: mlx.Dtype = .float16,
    compile: bool = true,
    opts: scnet.Options = .{},
    /// Segment by segment from this frame, as served.
    from: ?usize = null,

    /// Loads the model and writes the stems; seconds spent loading, warming up, separating.
    fn separate(r: Run, stereo: []const f32) !struct { load: f64, warm_up: f64, separate: f64 } {
        const io = r.io;
        const t0 = Io.Timestamp.now(io, .awake);
        const model = scnet.Model.load(r.gpa, io, r.weights, r.dtype) catch |err| return mlxFailed(err, "loading the weights");
        defer model.deinit();
        var compiled: ?scnet.Compiled = if (r.compile) try scnet.Compiled.init(r.gpa, model) else null;
        defer if (compiled) |c| c.deinit();
        const c: ?*const scnet.Compiled = if (compiled) |*x| x else null;
        const t1 = Io.Timestamp.now(io, .awake);
        scnet.warmUp(model, r.gpa, c, if (r.from == null) r.opts.batch else 1) catch |err| return mlxFailed(err, "compiling");
        const t2 = Io.Timestamp.now(io, .awake);

        var dir = try Io.Dir.cwd().createDirPathOpen(io, r.out_dir, .{});
        defer dir.close(io);
        var out: Output = .{ .io = io };
        defer out.deinit();
        // File.Atomic keeps the name it is given: these are static.
        const names = comptime blk: {
            var a: [4][]const u8 = undefined;
            for (&a, scnet.sources) |*x, s| x.* = s ++ ".wav";
            break :blk a;
        };
        for (&out.files, &out.writers, &out.bufs, names) |*f, *fw, *b, name| {
            f.* = try dir.createFileAtomic(io, name, .{ .replace = true });
            out.open += 1;
            fw.* = f.file.writer(io, b);
            try fw.interface.writeAll(&try seyir.wav.headerF32(2, scnet.sample_rate, stereo.len / 2));
        }
        mlx.resetPeakMemory();
        if (r.from) |from| {
            var on: scnet.OnMlx = .{ .m = model, .compiled = c, .gpa = r.gpa };
            try anyOrder(r.gpa, on.segments(), stereo, from, r.opts.overlap, &out);
        } else scnet.separate(model, r.gpa, c, stereo, r.opts, .{ .ptr = &out, .write = Output.write }) catch |err| return mlxFailed(err, "separating");
        for (&out.files, &out.writers) |*f, *fw| {
            try fw.interface.flush();
            try f.replace(io);
        }
        return .{ .load = secs(t0, t1), .warm_up = secs(t1, t2), .separate = secs(t2, Io.Timestamp.now(io, .awake)) };
    }
};

/// The four stem files, written as the separation finishes each block and
/// moved into place only once complete.
const Output = struct {
    io: Io,
    files: [4]Io.File.Atomic = undefined,
    writers: [4]Io.File.Writer = undefined,
    bufs: [4][1 << 16]u8 = undefined,
    open: usize = 0,

    fn write(ptr: *anyopaque, _: usize, stems: [4][]const f32) anyerror!void {
        const o: *Output = @ptrCast(@alignCast(ptr));
        for (&o.writers, stems) |*fw, s| try fw.interface.writeAll(std.mem.sliceAsBytes(s));
    }

    fn deinit(o: *Output) void {
        for (o.files[0..o.open]) |*f| f.deinit(o.io);
    }
};

/// Separates as --serve does, segment by segment from `from`, and writes the
/// pieces in order once all are in.
fn anyOrder(gpa: std.mem.Allocator, seg: scnet.Segments, stereo: []const f32, from: usize, overlap: f32, out: *Output) !void {
    const Whole = struct {
        stems: [4][]f32,
        fn write(ptr: *anyopaque, start: usize, stems: [4][]const f32) anyerror!void {
            const w: *@This() = @ptrCast(@alignCast(ptr));
            for (w.stems, stems) |d, x| @memcpy(d[2 * start ..][0..x.len], x);
        }
    };
    var whole: Whole = .{ .stems = undefined };
    for (&whole.stems) |*x| x.* = try gpa.alloc(f32, stereo.len);
    defer for (whole.stems) |x| gpa.free(x);
    var job = try scnet.Job.init(gpa, try gpa.dupe(f32, stereo), overlap);
    defer job.deinit();
    job.from = from;
    while (job.next()) |k| job.runWith(seg, k, .{ .ptr = &whole, .write = Whole.write }) catch |err| return mlxFailed(err, "separating");
    try Output.write(out, 0, .{ whole.stems[0], whole.stems[1], whole.stems[2], whole.stems[3] });
}

const Backend = engine.Backend;
const provider = engine.provider;
const mlx_runs = engine.has_mlx;

/// An engine and the seconds it takes a segment.
const Pick = struct {
    backend: Backend,
    each: f64,

    /// Times faster than playback: each segment brings (1 - overlap) of 8 s.
    fn speed(p: Pick, overlap: f32) f64 {
        return (1 - overlap) * @as(f64, scnet.segment) / scnet.sample_rate / p.each;
    }
};

/// The engines that can split on this computer, timed once to pick the
/// fastest, which every run with --backend auto then takes.
const Engines = struct {
    gpa: std.mem.Allocator,
    io: Io,
    arena: std.mem.Allocator,
    home: ?[]const u8,
    weights: ?[]const u8,
    onnx: ?[]const u8,
    threads: u32,
    dtype: mlx.Dtype,
    rt: ?ort.Runtime = null,
    looked: struct { rt: bool = false, net: bool = false } = .{},
    net: ?[]const u8 = null,


    fn deinit(e: *Engines) void {
        if (e.rt) |*r| r.close();
    }

    fn weightsPath(e: *Engines) ![]const u8 {
        if (e.weights) |x| return x;
        if (store.embedded(checkpoint) != null) return store.builtin ++ checkpoint;
        return found(e.io, e.arena, e.home orelse return usageError());
    }

    /// ONNX Runtime, opened once; null, said once, when there is none.
    fn runtime(e: *Engines) ?*ort.Runtime {
        if (!e.looked.rt) {
            e.looked.rt = true;
            e.rt = ort.Runtime.open(e.gpa, e.io, e.home) catch |err| blk: {
                std.debug.print("No ONNX Runtime found ({t}): put its library beside seyir-stems or in ~/.cache/seyir/onnxruntime/, or set SEYIR_ORT.\n", .{err});
                break :blk null;
            };
        }
        return if (e.rt) |*r| r else null;
    }

    /// The network for ONNX Runtime; null, said once, when there is none.
    fn network(e: *Engines) ?[]const u8 {
        if (!e.looked.net) {
            e.looked.net = true;
            const p = e.onnx orelse std.fmt.allocPrint(e.arena, "{s}/.cache/seyir/{s}", .{ e.home orelse "~", scnet_ort.file }) catch return null;
            if (Io.Dir.cwd().access(e.io, p, .{})) |_| e.net = p else |_| std.debug.print("No SCNet network for ONNX Runtime at {s}: it is not distributed yet (docs/porting.md).\n", .{p});
        }
        return e.net;
    }

    fn onOrt(e: *Engines, p: ort.Provider) !*scnet_ort.Model {
        const rt = e.runtime() orelse return error.NoOnnxRuntime;
        if (!rt.offers(p)) {
            std.debug.print("This ONNX Runtime {s} has no {t}: get a build that does.\n", .{ rt.version, p });
            return error.NoProvider;
        }
        return scnet_ort.Model.load(e.gpa, e.io, rt, e.network() orelse return error.NoNetwork, p, e.threads);
    }

    /// Seconds a segment of noise takes on `b`, after one to warm up.
    fn timeOne(e: *Engines, b: Backend) !f64 {
        if (provider(b)) |p| {
            const rt = e.runtime() orelse return error.Unavailable;
            if (!rt.offers(p) or e.network() == null) return error.Unavailable;
            const m = try e.onOrt(p);
            defer m.deinit();
            return perSegment(e.gpa, e.io, m.segments());
        }
        if (!mlx_runs) return error.Unavailable;
        mlx.init();
        const model = scnet.Model.load(e.gpa, e.io, try e.weightsPath(), e.dtype) catch |err| return mlxFailed(err, "loading the weights");
        defer model.deinit();
        var compiled = try scnet.Compiled.init(e.gpa, model);
        defer compiled.deinit();
        defer mlx.clearCache();
        var on: scnet.OnMlx = .{ .m = model, .compiled = &compiled, .gpa = e.gpa };
        return perSegment(e.gpa, e.io, on.segments());
    }

    /// Times every engine that runs here, or only `only`, and keeps the
    /// fastest of all for auto.
    fn time(e: *Engines, only: Backend) !Pick {
        var best: ?Pick = null;
        for (engine.order) |b| {
            if (only != .auto and b != only) continue;
            const each = e.timeOne(b) catch |err| {
                if (err != error.Unavailable) std.debug.print("{t}: failed ({t})\n", .{ b, err });
                continue;
            };
            std.debug.print("{t}: {d:.0} ms a segment\n", .{ b, each * 1000 });
            if (best == null or each < best.?.each) best = .{ .backend = b, .each = each };
        }
        const pick = best orelse {
            std.debug.print("No engine can split here.\n", .{});
            return error.NoEngine;
        };
        if (only == .auto) e.keep(pick);
        return pick;
    }

    /// seyir-stems' pick, kept as every tool keeps its own (engine.zig).
    fn kept(e: *Engines) ?Pick {
        const p = engine.readKept(e.io, e.arena, engine.keptAt(e.io, e.arena, e.home, "stems") orelse return null) orelse return null;
        return .{ .backend = p.backend, .each = p.each };
    }

    fn keep(e: *Engines, p: Pick) void {
        engine.keep(e.io, e.arena, engine.keptAt(e.io, e.arena, e.home, "stems") orelse return, .{ .backend = p.backend, .each = p.each });
    }
};

fn perSegment(gpa: std.mem.Allocator, io: Io, seg: scnet.Segments) !f64 {
    const input = try gpa.alloc(f32, 2 * scnet.segment);
    defer gpa.free(input);
    var rng = std.Random.DefaultPrng.init(1);
    for (input) |*x| x.* = (rng.random().float(f32) - 0.5) * 0.2;
    const out = try gpa.alloc(f32, 8 * scnet.segment);
    defer gpa.free(out);
    try seg.run(seg.ptr, input, out);
    const n = 3;
    const t0 = Io.Timestamp.now(io, .awake);
    for (0..n) |_| try seg.run(seg.ptr, input, out);
    return secs(t0, Io.Timestamp.now(io, .awake)) / n;
}

/// Separates segment by segment from `from` on `seg` and writes the four
/// stems to `out_dir`, as the MLX path does.
fn writeStems(gpa: std.mem.Allocator, io: Io, out_dir: []const u8, stereo: []const f32, seg: scnet.Segments, from: usize, overlap: f32) !void {
    var dir = try Io.Dir.cwd().createDirPathOpen(io, out_dir, .{});
    defer dir.close(io);
    var out: Output = .{ .io = io };
    defer out.deinit();
    const names = comptime blk: {
        var a: [4][]const u8 = undefined;
        for (&a, scnet.sources) |*x, s| x.* = s ++ ".wav";
        break :blk a;
    };
    for (&out.files, &out.writers, &out.bufs, names) |*f, *fw, *b, name| {
        f.* = try dir.createFileAtomic(io, name, .{ .replace = true });
        out.open += 1;
        fw.* = f.file.writer(io, b);
        try fw.interface.writeAll(&try seyir.wav.headerF32(2, scnet.sample_rate, stereo.len / 2));
    }
    try anyOrder(gpa, seg, stereo, from, overlap, &out);
    for (&out.files, &out.writers) |*f, *fw| {
        try fw.interface.flush();
        try f.replace(io);
    }
}

/// Decodes `path` to interleaved stereo at the model's rate, without copies
/// when the file already is.
fn decodeStereo44k(gpa: std.mem.Allocator, io: Io, path: []const u8) ![]f32 {
    const d = try seyir.decode.file(gpa, io, path);
    var st = d.samples;
    if (d.channels != 2) {
        defer gpa.free(d.samples);
        const frames = d.samples.len / d.channels;
        st = try gpa.alloc(f32, 2 * frames);
        for (0..frames) |k| {
            st[2 * k] = d.samples[k * d.channels];
            st[2 * k + 1] = d.samples[k * d.channels + @min(1, d.channels - 1)];
        }
    }
    if (d.sample_rate == scnet.sample_rate) return st;
    defer gpa.free(st);
    return seyir.resample.resampleStereo(gpa, io, st, d.sample_rate, scnet.sample_rate);
}

fn secs(a: Io.Timestamp, b: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(b.toNanoseconds() - a.toNanoseconds())) / 1e9;
}

fn mlxFailed(err: anyerror, what: []const u8) anyerror {
    if (err == error.Mlx and mlx.lastError().len > 0) std.debug.print("MLX error while {s}: {s}\n", .{ what, mlx.lastError() });
    return err;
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
