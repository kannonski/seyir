//! seyir-sections: where a song's sections change and their names, with
//! All-In-One on the GPU (MLX) or on ONNX Runtime (engine.zig), from the stems
//! seyir-stems kept and the track:
//! Raveform's (intro, buildup, drop, breakdown…) for tracks more like club
//! tracks, else Harmonix's (intro, verse, chorus…). One line: path, how much
//! like club tracks, sections as start:label:probability:strength (seconds),
//! analysis milliseconds. With --split it splits the stems itself, track after
//! track, for the host's analysis ahead.

const std = @import("std");
const seyir = @import("seyir");
const mlx = @import("mlx.zig");
const allin1 = @import("allin1.zig");
const allin1_ort = @import("allin1_ort.zig");
const scnet_ort = @import("scnet_ort.zig");
const engine = @import("engine.zig");
const ort = @import("ort.zig");
const store = @import("store.zig");
const scnet = @import("scnet.zig");
const sound = @import("audio.zig");
const stems_main = @import("main.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;

/// As zig/stemcache.zig has it.
const stems_magic = "djstems2";

const usage =
    \\usage: seyir-sections [options] --stems FILE.stems AUDIO
    \\       seyir-sections [options] --split --out-dir DIR AUDIO...
    \\
    \\  --stems FILE     the track's drums, bass and vocals as the host keeps them
    \\  --split          split each track's stems here (SCNet Roformer) instead
    \\  --out-dir DIR    with --split: keep each track's sections in
    \\                   DIR/<id>.sections, under the hash of its audio as the
    \\                   decks find them, and answer "AUDIO<tab>id" ("AUDIO<tab>-"
    \\                   if it fails); kept ones are not found again
    \\  --keep-stems DIR with --split: also keep its drums, bass and vocals in
    \\                   DIR/<id>.stems, as the host keeps them
    \\  --overlap F      with --split: the fraction of each 8 s segment shared
    \\                   with the next (default 0.25)
    \\  --speed F        with --split, stems not kept: split the track played F
    \\                   times faster, that much less to split (default 1)
    \\  --folds N        a song's sections from the first N Harmonix folds, 1 to
    \\                   8 (default 8)
    \\  --weights DIR    allin1's eight harmonix-fold*.pth, raveform-fold3-*.pth and
    \\                   all-fold0-*.pth, or for ONNX Runtime their .onnx graphs
    \\                   (default: ~/.cache/seyir/allin1)
    \\  --out FILE       keep the sections there (for the host): a "# club" line,
    \\                   then start, label, probability, strength, a line each
    \\  --logits FILE    also write the Harmonix frame logits, 100 a second: T × 13
    \\                   f32 (beat, downbeat, section, the 10 labels)
    \\  --spec FILE      also write the stems' spectrograms: 4 × T × 81 f32
    \\
    \\AUDIO - takes the tracks from stdin, a line each.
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
    var audio: ?[]const u8 = null;
    var stems_path: ?[]const u8 = null;
    var weights: ?[]const u8 = null;
    var out_file: ?[]const u8 = null;
    var logits_file: ?[]const u8 = null;
    var spec_file: ?[]const u8 = null;
    var split = false;
    var out_dir: ?[]const u8 = null;
    var keep_dir: ?[]const u8 = null;
    var overlap: f32 = 0.25;
    var speed: f32 = 1;
    var n_folds: usize = allin1.folds.len;
    var backend: engine.Backend = .auto;
    var which = false;
    var threads: u32 = 0;
    var files: std.ArrayList([]const u8) = .empty;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (eql(a, "--stems")) {
            stems_path = try value(args, &i);
        } else if (eql(a, "--weights")) {
            weights = try value(args, &i);
        } else if (eql(a, "--out")) {
            out_file = try value(args, &i);
        } else if (eql(a, "--logits")) {
            logits_file = try value(args, &i);
        } else if (eql(a, "--spec")) {
            spec_file = try value(args, &i);
        } else if (eql(a, "--split")) {
            split = true;
        } else if (eql(a, "--out-dir")) {
            out_dir = try value(args, &i);
        } else if (eql(a, "--keep-stems")) {
            keep_dir = try value(args, &i);
        } else if (eql(a, "--overlap")) {
            overlap = try std.fmt.parseFloat(f32, try value(args, &i));
            if (!(overlap >= 0 and overlap <= 0.9)) return usageError();
        } else if (eql(a, "--folds")) {
            n_folds = try std.fmt.parseInt(usize, try value(args, &i), 10);
            if (n_folds < 1 or n_folds > allin1.folds.len) return usageError();
        } else if (eql(a, "--engine")) {
            which = true;
        } else if (eql(a, "--backend")) {
            backend = std.meta.stringToEnum(engine.Backend, try value(args, &i)) orelse return usageError();
        } else if (eql(a, "--threads")) {
            threads = engine.parseThreads(try value(args, &i)) catch return usageError();
        } else if (eql(a, "--speed")) {
            speed = try std.fmt.parseFloat(f32, try value(args, &i));
            if (!(speed >= 1 and speed <= 4)) return usageError();
        } else if (a.len > 1 and a[0] == '-') {
            return usageError();
        } else {
            try files.append(arena, a);
            audio = a;
        }
    }
    if (which) {} else if (split) {
        if (out_dir == null or files.items.len == 0 or stems_path != null or (speed != 1 and keep_dir != null)) return usageError();
    } else if (out_dir != null or keep_dir != null or files.items.len != 1) return usageError();

    const home = init.environ_map.get("HOME") orelse init.environ_map.get("USERPROFILE");
    const timer: Timer = .{ .gpa = gpa, .io = io, .arena = arena, .home = home, .n_folds = n_folds, .threads = threads };
    const b = if (weights == null) engine.choose(gpa, io, arena, home, "sections", backend, &timer) else engine.resolve(io, arena, home, backend);
    if (which) {
        try w.print("engine {t}\n", .{b});
        return w.flush();
    }
    const file = audio orelse return usageError();
    var rt: ?ort.Runtime = null;
    defer if (rt) |*r| r.close();
    if (engine.provider(b)) |p| rt = try engine.runtime(gpa, io, home, p);
    const net = try load(gpa, io, arena, home, weights, b, if (rt) |*r| r else null, n_folds, threads);
    defer net.deinit();

    if (split) {
        var sp: Split = .{ .gpa = gpa, .io = io, .net = net, .weights = undefined, .out = undefined, .keep = null, .overlap = overlap, .speed = speed };
        sp.out = try Io.Dir.cwd().createDirPathOpen(io, out_dir.?, .{});
        defer sp.out.close(io);
        if (keep_dir) |d| sp.keep = try Io.Dir.cwd().createDirPathOpen(io, d, .{});
        defer if (sp.keep) |*d| d.close(io);
        // SCNet on seyir-stems' engine.
        const sb = engine.resolve(io, arena, home, backend);
        var split_rt: ?ort.Runtime = null;
        defer if (split_rt) |*r| r.close();
        if (engine.provider(sb)) |p| {
            const r: *ort.Runtime = if (rt) |*x| x else blk: {
                split_rt = try engine.runtime(gpa, io, home, p);
                break :blk &split_rt.?;
            };
            if (!r.offers(p)) return error.NoProvider;
            const graph = try engine.graph(io, arena, home, scnet_ort.file);
            sp.splitter = .{ .ort = try scnet_ort.Model.load(gpa, io, r, graph, p, threads) };
        } else {
            if (comptime !engine.has_mlx) {
                std.debug.print("This seyir-sections is built without MLX: --backend cpu, cuda, directml or coreml.\n", .{});
                return error.NoMlx;
            } else {
                mlx.init();
                sp.weights = try stemsWeights(init, arena);
                const m = scnet.Model.load(gpa, io, sp.weights, .float16) catch |err| {
                    std.debug.print("loading SCNet: {t}: {s}\n", .{ err, mlx.lastError() });
                    return err;
                };
                sp.splitter = .{ .mlx = .{ .model = m, .compiled = try scnet.Compiled.init(gpa, m) } };
                try scnet.warmUp(m, gpa, &sp.splitter.mlx.compiled, 1);
            }
        }
        defer sp.splitter.deinit();
        const piped = files.items.len == 1 and eql(files.items[0], "-");
        var in_buf: [std.fs.max_path_bytes + 1]u8 = undefined;
        var stdin = Io.File.stdin().readerStreaming(io, &in_buf);
        var k: usize = 0;
        while (true) : (k += 1) {
            const f = if (piped)
                (stdin.interface.takeDelimiter('\n') catch break) orelse break
            else if (k < files.items.len) files.items[k] else break;
            if (f.len == 0) continue;
            sp.one(w, f) catch |err| {
                std.debug.print("{s}: {t} {s}\n", .{ f, err, net.lastError() });
                try w.print("{s}\t-\n", .{f});
            };
            try w.flush();
        }
        return;
    }

    const t0 = Io.Timestamp.now(io, .awake);
    const parts = try monoStems(gpa, io, file, stems_path orelse return usageError());
    defer for (parts) |p| gpa.free(p);

    const found = analyse(net, gpa, parts, spec_file != null, logits_file != null) catch |err| {
        std.debug.print("{s}: {t}: {s}\n", .{ file, err, net.lastError() });
        return err;
    };
    defer found.deinit(gpa);
    const ms = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).toNanoseconds() - t0.toNanoseconds())) / 1e6;

    try w.print("{s}\t{d:.2}\t", .{ file, found.club });
    for (found.secs, 0..) |s, k| try w.print("{s}{d:.2}:{s}:{d:.2}:{d:.2}", .{ if (k > 0) "," else "", s.start, s.label, s.p, s.strength });
    try w.print("\t{d:.0}\n", .{ms});
    try w.flush();

    if (out_file) |p| try keepSections(gpa, io, Io.Dir.cwd(), p, found);
    if (logits_file) |p| try Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = std.mem.sliceAsBytes(found.logits.harmonix) });
    if (spec_file) |p| try Io.Dir.cwd().writeFile(io, .{ .sub_path = p, .data = found.spec });
}

const Found = struct {
    logits: allin1.Logits,
    club: f32,
    secs: []allin1.Section,
    /// The spectrograms' bytes, if asked for.
    spec: []u8,

    fn deinit(f: Found, gpa: Allocator) void {
        f.logits.deinit(gpa);
        gpa.free(f.secs);
        gpa.free(f.spec);
    }
};

const fold_names = allin1.folds ++ allin1.club_folds;

/// All-In-One on `b`, its first `n_folds` folds; `rt` for ONNX Runtime's.
fn load(gpa: Allocator, io: Io, arena: Allocator, home: ?[]const u8, weights: ?[]const u8, b: engine.Backend, rt: ?*ort.Runtime, n_folds: usize, threads: u32) !Net {
    if (engine.provider(b) == null and !engine.has_mlx) {
        std.debug.print("This seyir-sections is built without MLX: --backend cpu, cuda, directml or coreml.\n", .{});
        return error.NoMlx;
    }
    const paths = try foldPaths(io, arena, home, weights, engine.provider(b) != null, true);
    if (engine.provider(b)) |p| return .{ .ort = .{ .model = try allin1_ort.Model.load(gpa, io, rt.?, paths[0..n_folds], paths[allin1.folds.len..], p, threads), .provider = p, .threads = threads } };
    if (comptime engine.has_mlx) {
        mlx.init();
        // As fast (beats 9% slower), a third of the memory or less.
        mlx.limitCache(4 << 30);
        return .{ .mlx = allin1.Model.load(gpa, io, paths[0..n_folds], paths[allin1.folds.len..]) catch |err| {
            std.debug.print("loading allin1: {t}: {s}\n", .{ err, mlx.lastError() });
            return err;
        } };
    } else unreachable;
}

/// The folds' files: the authors' checkpoints, or for ONNX Runtime the
/// graphs beside them (scripts/onnx/allin1.py); with `say`, how to get them.
fn foldPaths(io: Io, arena: Allocator, home: ?[]const u8, weights: ?[]const u8, on_ort: bool, say: bool) ![fold_names.len][]const u8 {
    var paths: [fold_names.len][]const u8 = undefined;
    for (&paths, fold_names) |*p, checkpoint| {
        const name = if (on_ort) try std.fmt.allocPrint(arena, "{s}.onnx", .{checkpoint[0 .. checkpoint.len - ".pth".len]}) else checkpoint;
        const sub = try std.fmt.allocPrint(arena, "allin1/{s}", .{name});
        p.* = if (weights) |d|
            try std.fs.path.join(arena, &.{ d, name })
        else if (store.embedded(sub) != null)
            try std.fmt.allocPrint(arena, "{s}{s}", .{ store.builtin, sub })
        else
            try std.fmt.allocPrint(arena, "{s}/.cache/seyir/{s}", .{ home orelse return error.NoWeights, sub });
        if (engine.exists(io, p.*)) continue;
        if (!say) return error.NoWeights;
        if (on_ort) {
            std.debug.print("No {s} for ONNX Runtime: docs/porting.md says how to make it.\n", .{p.*});
            return error.NoGraph;
        }
        std.debug.print("No allin1 weights at {s}. The authors' are 10 × 1.4 MB:\n" ++
            "  for f in {s}; do curl -fL --create-dirs -o ~/.cache/seyir/allin1/$f https://huggingface.co/taejunkim/allinone/resolve/main/$f; done\n", .{ p.*, comptime blk: {
            var t: []const u8 = fold_names[0];
            for (fold_names[1..]) |x| t = t ++ " " ++ x;
            break :blk t;
        } });
        return error.NoWeights;
    }
    return paths;
}

/// For --backend auto: half a minute of noise as stems on each engine, every
/// fold (engine.choose).
const Timer = struct {
    gpa: Allocator,
    io: Io,
    arena: Allocator,
    home: ?[]const u8,
    n_folds: usize,
    threads: u32,

    pub fn can(t: *const Timer, b: engine.Backend) bool {
        _ = foldPaths(t.io, t.arena, t.home, null, engine.provider(b) != null, false) catch return false;
        return true;
    }

    pub fn time(t: *const Timer, b: engine.Backend) !f64 {
        var rt: ?ort.Runtime = null;
        defer if (rt) |*r| r.close();
        if (engine.provider(b)) |p| rt = try engine.runtime(t.gpa, t.io, t.home, p);
        defer if (comptime engine.has_mlx) if (b == .mlx) mlx.clearCache();
        const net = try load(t.gpa, t.io, t.arena, t.home, null, b, if (rt) |*r| r else null, t.n_folds, t.threads);
        defer net.deinit();
        const part = try engine.noise(t.gpa, 30 * allin1.sample_rate);
        defer t.gpa.free(part);
        const t0 = Io.Timestamp.now(t.io, .awake);
        const f = try analyse(net, t.gpa, .{ part, part, part, part }, false, true);
        f.deinit(t.gpa);
        return engine.since(t.io, t0);
    }
};

/// All-In-One on the engine picked.
const Net = union(enum) {
    mlx: if (engine.has_mlx) *allin1.Model else void,
    ort: struct { model: *allin1_ort.Model, provider: ort.Provider, threads: u32 },

    fn lastError(n: Net) []const u8 {
        return if (comptime engine.has_mlx) (if (n == .mlx) mlx.lastError() else "") else "";
    }

    fn deinit(n: Net) void {
        switch (n) {
            .mlx => |m| if (comptime engine.has_mlx) m.deinit(),
            .ort => |o| o.model.deinit(),
        }
    }
};

/// The sections of a track's stems, mono at 44.1 kHz in allin1's order.
fn analyse(net: Net, gpa: Allocator, parts: [4][]f32, want_spec: bool, want_logits: bool) !Found {
    switch (net) {
        .ort => |o| {
            var specs: [4][]f32 = undefined;
            var made: usize = 0;
            defer for (specs[0..made]) |x| gpa.free(x);
            for (&specs, parts) |*x, p| {
                x.* = try o.model.spectrogram(gpa, p);
                made += 1;
            }
            const t = @min(@min(specs[0].len, specs[1].len), @min(specs[2].len, specs[3].len));
            const spec = try gpa.alloc(f32, 4 * t);
            defer gpa.free(spec);
            for (specs, 0..) |x, k| @memcpy(spec[k * t ..][0..t], x[0..t]);
            const l = try o.model.logits(gpa, spec, want_logits);
            return foundFrom(gpa, l, if (want_spec) spec else null);
        },
        .mlx => |model| if (comptime engine.has_mlx) {
            var ctx = mlx.Ctx.init(gpa);
            defer ctx.deinit();
            var specs: [4]mlx.Array = undefined;
            for (&specs, parts) |*s, p| s.* = try model.spectrogram(&ctx, gpa, p);
            const spec = try ctx.stack(&specs, 0);
            try mlx.eval(&.{spec});
            const l = try model.logits(gpa, spec, want_logits);
            return foundFrom(gpa, l, if (want_spec) mlx.dataF32(spec) else null);
        } else unreachable,
    }
}

fn foundFrom(gpa: Allocator, l: allin1.Logits, spec: ?[]const f32) !Found {
    errdefer l.deinit(gpa);
    const secs = if (l.club >= 0.5) try allin1.sections(gpa, l.raveform, &allin1.club_labels) else try allin1.sections(gpa, l.harmonix, &allin1.labels);
    errdefer gpa.free(secs);
    const bytes: []u8 = if (spec) |x| try gpa.dupe(u8, std.mem.sliceAsBytes(x)) else &.{};
    return .{ .logits = l, .club = l.club, .secs = secs, .spec = bytes };
}

/// As the host reads them: a "# club" line, a "# downbeats" line (Raveform's
/// downbeat curve where it peaks at 0.1 or more, seconds:probability, which
/// pick a club track's bar 1), then start, label, probability, strength, a
/// line each.
fn keepSections(gpa: Allocator, io: Io, dir: Io.Dir, name: []const u8, f: Found) !void {
    var text: std.Io.Writer.Allocating = .init(gpa);
    defer text.deinit();
    try text.writer.print("# club {d:.3}\n# downbeats", .{f.club});
    // The frame before, the one looked at, the one after.
    var a: f32 = 0;
    var b: f32 = 0;
    for (0..f.logits.raveform.len / allin1.club_outputs) |i| {
        const c = 1 / (1 + @exp(-f.logits.raveform[i * allin1.club_outputs + 1]));
        if (i >= 2 and b >= 0.1 and b >= a and b > c)
            try text.writer.print(" {d:.2}:{d:.2}", .{ @as(f32, @floatFromInt(i - 1)) / allin1.fps, b });
        a = b;
        b = c;
    }
    try text.writer.writeByte('\n');
    for (f.secs) |s| try text.writer.print("{d:.3}\t{s}\t{d:.3}\t{d:.3}\n", .{ s.start, s.label, s.p, s.strength });
    try dir.writeFile(io, .{ .sub_path = name, .data = text.written() });
}

/// Track after track: its stems split, its sections found and kept.
const Split = struct {
    gpa: Allocator,
    io: Io,
    net: Net,
    weights: []const u8,
    out: Io.Dir,
    keep: ?Io.Dir,
    overlap: f32,
    speed: f32,
    splitter: Splitter = undefined,

    const Splitter = union(enum) {
        mlx: if (engine.has_mlx) struct {
            model: *scnet.Model,
            compiled: scnet.Compiled,
            /// In float32, for a track float16 overflows on.
            wide: ?*scnet.Model = null,
        } else void,
        ort: *scnet_ort.Model,

        fn deinit(sp: *Splitter) void {
            switch (sp.*) {
                .mlx => |*m| if (comptime engine.has_mlx) {
                    if (m.wide) |x| x.deinit();
                    m.compiled.deinit();
                    m.model.deinit();
                },
                .ort => |m| m.deinit(),
            }
        }
    };

    fn one(sp: *Split, w: *Io.Writer, file: []const u8) !void {
        const gpa = sp.gpa;
        const io = sp.io;
        const t0 = Io.Timestamp.now(io, .awake);
        const id = try seyir.marks.trackId(io, file);
        var nb: [32]u8 = undefined;
        var sb: [32]u8 = undefined;
        const name = std.fmt.bufPrint(&nb, "{x:0>16}.sections", .{id}) catch unreachable;
        const stems_name = std.fmt.bufPrint(&sb, "{x:0>16}.stems", .{id}) catch unreachable;
        if (isKept(io, sp.out, name) and if (sp.keep) |k| if (k.access(io, stems_name, .{})) |_| true else |_| false else true)
            return w.print("{s}\t{x:0>16}\n", .{ file, id });
        const d = try seyir.decode.file(gpa, io, file);
        const st = stereo(gpa, d.samples, d.channels) catch |err| {
            gpa.free(d.samples);
            return err;
        };
        gpa.free(d.samples);
        // Played `speed` times faster there is that much less to split; the
        // stems are slowed back for the sections.
        const heard: u32 = @intFromFloat(@round(@as(f32, scnet.sample_rate) / sp.speed));
        var whole: ?[]f32 = null;
        defer if (whole) |x| gpa.free(x);
        if (heard != scnet.sample_rate) whole = sound.mono(gpa, st, 2, d.sample_rate, allin1.sample_rate) catch |err| {
            gpa.free(st);
            return err;
        };
        const mix = if (d.sample_rate == heard) st else blk: {
            defer gpa.free(st);
            break :blk try seyir.resample.resampleStereo(gpa, io, st, d.sample_rate, heard);
        };
        defer gpa.free(mix);
        const n = mix.len / 2;

        var c: Collect = .{ .mono = undefined, .keep = null };
        var got: usize = 0;
        defer for (c.mono[0..got]) |x| gpa.free(x);
        for (&c.mono) |*x| {
            x.* = try gpa.alloc(f32, n);
            got += 1;
        }
        var kept: usize = 0;
        var keep: [3][]f32 = undefined;
        defer for (keep[0..kept]) |x| gpa.free(x);
        if (sp.keep != null) {
            for (&keep) |*x| {
                x.* = try gpa.alloc(f32, 2 * n);
                kept += 1;
            }
            c.keep = keep;
        }
        const sink: scnet.Sink = .{ .ptr = &c, .write = Collect.write };
        switch (sp.splitter) {
            .ort => |m| {
                var job = try scnet.Job.init(gpa, try gpa.dupe(f32, mix), sp.overlap);
                defer job.deinit();
                while (job.next()) |k| try job.runWith(m.segments(), k, sink);
            },
            .mlx => |*m| if (comptime engine.has_mlx) {
                scnet.separate(m.model, gpa, &m.compiled, mix, .{ .overlap = sp.overlap }, sink) catch |err| switch (err) {
                    error.NonFinite => {
                        if (m.wide == null) m.wide = try scnet.Model.load(gpa, io, sp.weights, .float32);
                        try scnet.separate(m.wide.?, gpa, null, mix, .{ .overlap = sp.overlap }, sink);
                    },
                    else => return err,
                };
            } else unreachable,
        }
        var len = n;
        if (whole) |m| {
            len = m.len;
            const to: u32 = allin1.sample_rate;
            var bass = io.async(seyir.resample.resampleMonoQuick, .{ gpa, @as([]const f32, c.mono[0]), heard, to });
            var drums = io.async(seyir.resample.resampleMonoQuick, .{ gpa, @as([]const f32, c.mono[1]), heard, to });
            const slow = [3]anyerror![]f32{ bass.await(io), drums.await(io), seyir.resample.resampleMonoQuick(gpa, c.mono[3], heard, to) };
            for (slow) |r| _ = r catch |err| {
                for (slow) |x| gpa.free(x catch continue);
                return err;
            };
            for (slow, [3]usize{ 0, 1, 3 }) |r, j| {
                gpa.free(c.mono[j]);
                c.mono[j] = r catch unreachable;
                len = @min(len, c.mono[j].len);
            }
            // The other: the track less them, as from kept stems.
            const other = try gpa.alloc(f32, len);
            gpa.free(c.mono[2]);
            c.mono[2] = other;
            for (other, 0..) |*o, f| o.* = m[f] - c.mono[0][f] - c.mono[1][f] - c.mono[3][f];
        }
        var parts: [4][]f32 = undefined;
        for (&parts, c.mono) |*p, x| p.* = x[0..len];
        const t1 = Io.Timestamp.now(io, .awake);
        const result = try analyse(sp.net, gpa, parts, false, false);
        defer result.deinit(gpa);
        if (sp.keep) |dir| try keepStems(io, dir, stems_name, keep);
        try keepSections(gpa, io, sp.out, name, result);
        std.debug.print("{s}: stems {d:.1} s, sections {d:.1} s\n", .{ std.fs.path.basename(file), seconds(t0, t1), seconds(t1, Io.Timestamp.now(io, .awake)) });
        try w.print("{s}\t{x:0>16}\n", .{ file, id });
    }
};

/// The splitter's pieces as they come: mono in allin1's order (bass, drums,
/// other, vocals), and drums, bass and vocals as they are if kept.
const Collect = struct {
    mono: [4][]f32,
    keep: ?[3][]f32,

    fn write(ptr: *anyopaque, start: usize, stems: [4][]const f32) anyerror!void {
        const c: *Collect = @ptrCast(@alignCast(ptr));
        // In: drums, bass, other, vocals.
        for (stems, [4]usize{ 1, 0, 2, 3 }) |x, j| {
            for (c.mono[j][start..][0 .. x.len / 2], 0..) |*m, f| m.* = (x[2 * f] + x[2 * f + 1]) / 2;
        }
        if (c.keep) |k| for (k, [3]usize{ 0, 1, 3 }) |dst, src| @memcpy(dst[2 * start ..][0..stems[src].len], stems[src]);
    }
};

/// Found before club tracks got their own names, or a club track's before
/// the downbeats were kept: found again. A song's downbeats go unused
/// (netbeats.readPeaks).
fn isKept(io: Io, dir: Io.Dir, name: []const u8) bool {
    var buf: [64]u8 = undefined;
    const f = dir.openFile(io, name, .{}) catch return false;
    defer f.close(io);
    const n = f.readPositionalAll(io, &buf, 0) catch return false;
    const head = "# club ";
    const line = std.mem.indexOfScalar(u8, buf[0..n], '\n') orelse return false;
    if (!std.mem.startsWith(u8, buf[0..line], head)) return false;
    const club = std.fmt.parseFloat(f32, buf[head.len..line]) catch return false;
    return club < 0.5 or std.mem.startsWith(u8, buf[line + 1 .. n], "# downbeats");
}

/// As stemcache.zig keeps them: its magic, frames, the loudest sample, then
/// drums, bass and vocals interleaved at 16 bits scaled to it.
fn keepStems(io: Io, dir: Io.Dir, name: []const u8, k: [3][]f32) !void {
    var peak: f32 = 1;
    for (k) |x| for (x) |v| {
        peak = @max(peak, @abs(v));
    };
    var f = try dir.createFileAtomic(io, name, .{ .replace = true });
    defer f.deinit(io);
    var buf: [1 << 16]u8 = undefined;
    var fw = f.file.writer(io, &buf);
    const out = &fw.interface;
    var head: [24]u8 = @splat(0);
    @memcpy(head[0..8], stems_magic);
    std.mem.writeInt(u64, head[8..16], k[0].len / 2, .little);
    std.mem.writeInt(u32, head[16..20], @bitCast(peak), .little);
    try out.writeAll(&head);
    for (k) |x| for (x) |v| try out.writeInt(i16, @intFromFloat(@round(std.math.clamp(v / peak, -1, 1) * 32767)), .little);
    try out.flush();
    try f.replace(io);
}

/// The splitter's checkpoint: built in, else as seyir-stems finds it.
fn stemsWeights(init: std.process.Init, arena: Allocator) ![]const u8 {
    if (store.embedded(stems_main.checkpoint) != null) return store.builtin ++ stems_main.checkpoint;
    return stems_main.found(init.io, arena, init.environ_map.get("HOME") orelse return error.NoWeights);
}

fn seconds(a: Io.Timestamp, b: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(b.toNanoseconds() - a.toNanoseconds())) / 1e9;
}

/// Bass, drums, other, vocals (allin1's order), each mono at 44.1 kHz: the
/// kept stems, and the track less them for the other.
fn monoStems(gpa: Allocator, io: Io, audio: []const u8, stems_path: []const u8) ![4][]f32 {
    const raw = try Io.Dir.cwd().readFileAlloc(io, stems_path, gpa, .limited(1 << 32));
    defer gpa.free(raw);
    if (raw.len < 24 or !std.mem.eql(u8, raw[0..8], stems_magic)) return error.BadStemsFile;
    const frames: usize = @intCast(std.mem.readInt(u64, raw[8..16], .little));
    const unit = @as(f32, @bitCast(std.mem.readInt(u32, raw[16..20], .little))) / 32767;
    if (raw.len < 24 + 3 * 4 * frames) return error.BadStemsFile;

    const d = try seyir.decode.file(gpa, io, audio);
    defer gpa.free(d.samples);
    const st = try stereo(gpa, d.samples, d.channels);
    defer gpa.free(st);
    const mix = if (d.sample_rate == allin1.sample_rate) st else try seyir.resample.resampleStereo(gpa, io, st, d.sample_rate, allin1.sample_rate);
    defer if (mix.ptr != st.ptr) gpa.free(mix);
    const n = @min(frames, mix.len / 2);

    var out: [4][]f32 = undefined;
    var got: usize = 0;
    errdefer for (out[0..got]) |x| gpa.free(x);
    for (&out) |*o| {
        o.* = try gpa.alloc(f32, n);
        got += 1;
    }
    // In the file: drums, bass, vocals, each interleaved stereo.
    const at = struct {
        fn s(r: []const u8, stem: usize, total: usize, k: usize) f32 {
            const off = 24 + (stem * total * 2 + k) * 2;
            return @floatFromInt(std.mem.readInt(i16, r[off..][0..2], .little));
        }
    };
    for (0..n) |f| {
        var sum: f32 = 0;
        const order = [3]usize{ 1, 0, 3 };
        for (0..3) |stem| {
            const l = at.s(raw, stem, frames, 2 * f) * unit;
            const r = at.s(raw, stem, frames, 2 * f + 1) * unit;
            out[order[stem]][f] = (l + r) / 2;
            sum += l + r;
        }
        out[2][f] = (mix[2 * f] + mix[2 * f + 1] - sum) / 2;
    }
    return out;
}

fn stereo(gpa: Allocator, samples: []const f32, channels: usize) ![]f32 {
    const frames = samples.len / channels;
    const out = try gpa.alloc(f32, 2 * frames);
    for (0..frames) |k| {
        const l = samples[k * channels];
        out[2 * k] = l;
        out[2 * k + 1] = if (channels > 1) samples[k * channels + 1] else l;
    }
    return out;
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
