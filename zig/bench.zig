//! zig build bench: load-time and mix-time figures for the engine, on
//! synthesized fixtures.

const std = @import("std");
const seyir = @import("seyir");
const engine = seyir.engine;
const Io = std.Io;
const Allocator = std.mem.Allocator;

const sr = 44_100;
const block = 512;
const runs = 7;

pub fn main(init: std.process.Init) !void {
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 2) return error.Usage;
    var dir = try Io.Dir.cwd().createDirPathOpen(init.io, args[1], .{});
    defer dir.close(init.io);
    var buf: [4096]u8 = undefined;
    var out = Io.File.stdout().writerStreaming(init.io, &buf);
    const c: Ctx = .{ .gpa = init.gpa, .io = init.io, .dir = dir, .out = &out.interface };
    try gen(c);
    try c.out.print("{s:<5} {s:<14} {s:>7}   {s:<16} {s}\n", .{ "track", "audio", "ms", "bpm (true)", "key (true)" });
    for (tracks) |t| {
        var best: i96 = std.math.maxInt(i96);
        for (0..runs) |_| {
            const t0 = Io.Timestamp.now(c.io, .awake);
            const tr = try loadWav(c, t.name, t.out_rate);
            best = @min(best, t0.untilNow(c.io, .awake).toNanoseconds());
            tr.destroy(c.gpa);
        }
        const tr = try loadWav(c, t.name, t.out_rate);
        defer tr.destroy(c.gpa);
        const a = tr.analysis;
        const ms = @as(f64, @floatFromInt(best)) / 1e6;
        var audio: [32]u8 = undefined;
        var bpm: [32]u8 = undefined;
        var key: [32]u8 = undefined;
        try c.out.print("{s:<5} {s:<14} {d:>7.1}   {s:<16} {s}\n", .{
            t.name,
            try std.fmt.bufPrint(&audio, "{d}s {d}k→{d}k", .{ t.secs, @as(f64, @floatFromInt(t.rate)) / 1000, @as(f64, @floatFromInt(t.out_rate)) / 1000 }),
            ms,
            try std.fmt.bufPrint(&bpm, "{d:.2} ({d})", .{ a.bpm, t.bpm }),
            try std.fmt.bufPrint(&key, "{s} {s} ({s})", .{ a.key.tonic, a.key.mode, t.key }),
        });
    }
    var best_mix: f64 = std.math.inf(f64);
    for (0..3) |_| best_mix = @min(best_mix, try mix(c));
    try c.out.print("mix   {d:.1} ns/frame, {d:.0}× realtime\n", .{ best_mix, 1e9 / @as(f64, sr) / best_mix });
    for ([_]bool{ false, true }) |kl| {
        var best: [2]f64 = @splat(std.math.inf(f64));
        for (0..3) |_| for (&best, [_]bool{ true, false }) |*b, with| {
            b.* = @min(b.*, try stemMix(c, kl, with));
        };
        try c.out.print("stems {d:.1} ns/frame (none {d:.1}): one deck at +4%, vocals at half{s}\n", .{ best[0], best[1], if (kl) ", key lock" else "" });
    }
    for ([_]bool{ false, true }) |kl| {
        var best: [2]f64 = @splat(std.math.inf(f64));
        for (0..3) |_| for (&best, [_]bool{ true, false }) |*b, echo| {
            b.* = @min(b.*, try stemEcho(c, kl, echo));
        };
        try c.out.print("echo  {d:.1} ns/frame (cut {d:.1}): one deck at +4%, its vocals echoing out{s}\n", .{ best[0], best[1], if (kl) ", key lock" else "" });
    }
    try fxCosts(c);
    try out.interface.flush();
}

const Ctx = struct { gpa: Allocator, io: Io, dir: Io.Dir, out: *Io.Writer };

const tracks = [_]struct { name: []const u8, rate: u32, channels: u16, secs: f32, bpm: f32, root: f32, out_rate: u32, key: []const u8 }{
    .{ .name = "a", .key = "C major", .rate = 44100, .channels = 2, .secs = 20, .bpm = 124, .root = 261.63, .out_rate = 44100 },
    .{ .name = "b", .key = "A major", .rate = 44100, .channels = 2, .secs = 6, .bpm = 128, .root = 220.0, .out_rate = 44100 },
    .{ .name = "c48", .key = "D major", .rate = 48000, .channels = 2, .secs = 10, .bpm = 100, .root = 293.66, .out_rate = 44100 },
    .{ .name = "d22", .key = "G major", .rate = 22050, .channels = 1, .secs = 8, .bpm = 90, .root = 196.0, .out_rate = 44100 },
    .{ .name = "e44", .key = "E major", .rate = 44100, .channels = 2, .secs = 5, .bpm = 140, .root = 329.63, .out_rate = 48000 },
};

const scenario =
    \\0 play a
    \\40 pitch a 0.06
    \\80 play b
    \\80 xfade 0.3
    \\120 keylock a 1
    \\160 eq b 0 0
    \\160 eq a 2 1.5
    \\200 seek a 3.25
    \\240 trim a 1.6
    \\240 master 1.0
    \\240 gain a 1.0
    \\240 gain b 1.0
    \\300 pitch b -0.08
    \\300 keylock b 1
    \\360 xfade 0.9
    \\420 keylock a 0
    \\480 pause a
    \\520 play a
    \\520 seek b 5.5
    \\700 play b
    \\720 seek b 1.0
    \\720 play b
    \\900 pitch a -0.5
    \\1000 pitch a 0.7
    \\1100 eq a 1 0
    \\1100 xfade 0.5
    \\1200 master 0.2
    \\1300 pause b
    \\
;

fn gen(c: Ctx) !void {
    for (tracks) |t| {
        var name_buf: [64]u8 = undefined;
        const name = try std.fmt.bufPrint(&name_buf, "{s}.wav", .{t.name});
        if (c.dir.access(c.io, name, .{})) |_| continue else |_| {}
        const samples = try synth(c.gpa, t.rate, t.channels, t.secs, t.bpm, t.root);
        defer c.gpa.free(samples);
        const bytes = try seyir.wav.encodeF32(c.gpa, samples, t.channels, t.rate);
        defer c.gpa.free(bytes);
        try c.dir.writeFile(c.io, .{ .sub_path = name, .data = bytes });
    }
}

/// Chord pad, kick, noise hat and a bass line; left and right differ.
fn synth(gpa: Allocator, rate: u32, channels: u16, secs: f32, bpm: f32, root: f32) ![]f32 {
    const frames: usize = @intFromFloat(@as(f32, @floatFromInt(rate)) * secs);
    const out = try gpa.alloc(f32, frames * channels);
    const r: f64 = @floatFromInt(rate);
    const beat = r * 60.0 / bpm;
    var lcg: u32 = 0x1234567;
    for (0..frames) |i| {
        const t = @as(f64, @floatFromInt(i)) / r;
        const ph = @mod(@as(f64, @floatFromInt(i)), beat) / r;
        const tau = 2 * std.math.pi;
        var pad: f64 = 0;
        for ([_]f64{ 1.0, 1.2599, 1.4983 }) |k| pad += @sin(tau * root * k * t);
        pad *= 0.12;
        const kick = 0.7 * @exp(-ph * 18) * @sin(tau * (50 + 90 * @exp(-ph * 30)) * ph);
        lcg = lcg *% 1664525 +% 1013904223;
        const noise = (@as(f64, @floatFromInt(lcg >> 8)) / 8388608.0 - 1.0);
        const off = @mod(ph * r + beat / 2, beat) / r;
        const hat = 0.15 * @exp(-off * 60) * noise;
        const bass = 0.25 * @sin(tau * root / 4 * t) * (0.6 + 0.4 * @sin(tau * t * bpm / 60));
        const l = pad + kick + hat + bass;
        const rr = pad * 0.8 + kick + hat * 0.5 + bass * 1.1;
        if (channels == 1) {
            out[i] = @floatCast((l + rr) * 0.5);
        } else {
            out[i * channels] = @floatCast(l);
            out[i * channels + 1] = @floatCast(rr);
        }
    }
    return out;
}

fn loadWav(c: Ctx, name: []const u8, rate: u32) !*engine.Track {
    var path_buf: [64]u8 = undefined;
    const bytes = try c.dir.readFileAlloc(c.io, try std.fmt.bufPrint(&path_buf, "{s}.wav", .{name}), c.gpa, .unlimited);
    defer c.gpa.free(bytes);
    var decoded = try seyir.wav.decode(c.gpa, bytes);
    defer decoded.deinit(c.gpa);
    return seyir.track.build(c.gpa, c.io, decoded, 0, name, rate, null);
}

/// Plays the scenario; returns render ns per frame.
fn mix(c: Ctx) !f64 {
    var e: engine.Engine = .init(c.gpa, c.io);
    const proc = try engine.Proc.create(c.gpa, sr);
    defer proc.destroy(c.gpa);
    defer e.deinit(proc);
    e.sample_rate.store(sr, .monotonic);
    try e.load(0, try loadWav(c, "a", sr));
    try e.load(1, try loadWav(c, "b", sr));

    var events: std.ArrayList([]const u8) = .empty;
    defer events.deinit(c.gpa);
    var lines = std.mem.tokenizeScalar(u8, scenario, '\n');
    while (lines.next()) |l| try events.append(c.gpa, l);
    const blocks = blockOf(events.items[events.items.len - 1]) + 200;

    var buf: [block * 2]f32 = undefined;
    var next: usize = 0;
    var render_ns: i96 = 0;
    for (0..blocks) |b| {
        while (next < events.items.len and blockOf(events.items[next]) == b) : (next += 1) try apply(&e, events.items[next]);
        const t0 = Io.Timestamp.now(c.io, .awake);
        proc.render(&e, &buf, 2);
        render_ns += t0.untilNow(c.io, .awake).toNanoseconds();
        std.mem.doNotOptimizeAway(&buf);
    }
    return @as(f64, @floatFromInt(render_ns)) / @as(f64, @floatFromInt(blocks * block));
}

/// One deck at +4% with its vocals at half (stems at 0.2, 0.4 and 0.6 of the
/// track), key lock on or off; returns render ns per frame.
fn stemMix(c: Ctx, keylock: bool, stems: bool) !f64 {
    var e: engine.Engine = .init(c.gpa, c.io);
    const proc = try engine.Proc.create(c.gpa, sr);
    defer proc.destroy(c.gpa);
    defer e.deinit(proc);
    e.sample_rate.store(sr, .monotonic);
    const t = try loadWav(c, "a", sr);
    if (stems) {
        const st = try c.gpa.create(engine.Stems);
        st.* = .{ .parts = undefined };
        for (&st.parts, 0..) |*q, k| {
            const x = try c.gpa.dupe(f32, t.samples);
            defer c.gpa.free(x);
            for (x) |*v| v.* *= 0.2 * @as(f32, @floatFromInt(k + 1));
            q.* = try engine.quantize(c.gpa, x);
        }
        t.stems.store(st, .monotonic);
    }
    try e.load(0, t);
    e.decks[0].setPitch(0.04);
    e.decks[0].keylock.store(keylock, .monotonic);
    e.decks[0].setStem(.vocals, 0.5);
    e.play(0, true);
    var buf: [block * 2]f32 = undefined;
    for (0..20) |_| proc.render(&e, &buf, 2);
    const blocks = 400;
    const t0 = Io.Timestamp.now(c.io, .awake);
    for (0..blocks) |_| {
        proc.render(&e, &buf, 2);
        std.mem.doNotOptimizeAway(&buf);
    }
    return @as(f64, @floatFromInt(t0.untilNow(c.io, .awake).toNanoseconds())) / (blocks * block);
}

/// One deck at +4% just after a preset's press turned its vocals off,
/// echoing out or cut; returns render ns per frame while the echo lasts.
fn stemEcho(c: Ctx, keylock: bool, echo: bool) !f64 {
    var e: engine.Engine = .init(c.gpa, c.io);
    const proc = try engine.Proc.create(c.gpa, sr);
    defer proc.destroy(c.gpa);
    defer e.deinit(proc);
    e.sample_rate.store(sr, .monotonic);
    const t = try loadWav(c, "a", sr);
    const st = try c.gpa.create(engine.Stems);
    st.* = .{ .parts = undefined };
    for (&st.parts, 0..) |*q, k| {
        const x = try c.gpa.dupe(f32, t.samples);
        defer c.gpa.free(x);
        for (x) |*v| v.* *= 0.2 * @as(f32, @floatFromInt(k + 1));
        q.* = try engine.quantize(c.gpa, x);
    }
    t.stems.store(st, .monotonic);
    try e.load(0, t);
    e.decks[0].setPitch(0.04);
    e.decks[0].keylock.store(keylock, .monotonic);
    e.decks[0].stem_echo.store(echo, .monotonic);
    e.play(0, true);
    var buf: [block * 2]f32 = undefined;
    for (0..20) |_| proc.render(&e, &buf, 2);
    e.decks[0].toggleStemPreset(.instrumental);
    proc.render(&e, &buf, 2);
    // Under the echo's nine repeats of 3/4 of a beat at 124 bpm.
    const blocks = 200;
    const t0 = Io.Timestamp.now(c.io, .awake);
    for (0..blocks) |_| {
        proc.render(&e, &buf, 2);
        std.mem.doNotOptimizeAway(&buf);
    }
    return @as(f64, @floatFromInt(t0.untilNow(c.io, .awake).toNanoseconds())) / (blocks * block);
}

/// Each effect on both decks, both playing: render ns per frame over none.
fn fxCosts(c: Ctx) !void {
    const fx = seyir.fx;
    var e: engine.Engine = .init(c.gpa, c.io);
    const proc = try engine.Proc.create(c.gpa, sr);
    defer proc.destroy(c.gpa);
    defer e.deinit(proc);
    e.sample_rate.store(sr, .monotonic);
    try e.load(0, try loadWav(c, "a", sr));
    try e.load(1, try loadWav(c, "a", sr));
    for (0..2) |d| e.play(@intCast(d), true);
    var buf: [block * 2]f32 = undefined;
    const Timed = struct {
        fn run(cc: Ctx, ee: *engine.Engine, p: *engine.Proc, b: *[block * 2]f32) f64 {
            var best: f64 = std.math.inf(f64);
            for (0..5) |_| {
                for (0..2) |d| ee.seekSecs(@intCast(d), 2);
                for (0..10) |_| p.render(ee, b, 2);
                const blocks = 200;
                const t0 = Io.Timestamp.now(cc.io, .awake);
                for (0..blocks) |_| {
                    p.render(ee, b, 2);
                    std.mem.doNotOptimizeAway(b);
                }
                best = @min(best, @as(f64, @floatFromInt(t0.untilNow(cc.io, .awake).toNanoseconds())) / (blocks * block));
            }
            return best;
        }
    };
    const none = Timed.run(c, &e, proc, &buf);
    try c.out.print("fx    none {d:.1} ns/frame; each on both decks, over none:", .{none});
    var all: f64 = 0;
    inline for (@typeInfo(fx.Kind).@"enum".field_names, 0..) |name, i| {
        const k: fx.Kind = @enumFromInt(i);
        for (&e.decks) |*d| d.setFx(k, true, null, null);
        // Echo and reverb ring on: let them die before the next.
        const t = Timed.run(c, &e, proc, &buf) - none;
        for (&e.decks) |*d| d.setFx(k, false, null, null);
        for (0..400) |_| proc.render(&e, &buf, 2);
        all += t;
        try c.out.print(" {s} {d:.1}", .{ name, t });
    }
    try c.out.print("\n", .{});
    for (&e.decks) |*d| inline for (0..fx.kinds) |i| d.setFx(@enumFromInt(i), true, null, null);
    try c.out.print("fx    all on both decks {d:.1} over none (sum {d:.1})\n", .{ Timed.run(c, &e, proc, &buf) - none, all });
}

fn blockOf(line: []const u8) usize {
    var it = std.mem.tokenizeScalar(u8, line, ' ');
    return std.fmt.parseInt(usize, it.next().?, 10) catch unreachable;
}

fn apply(e: *engine.Engine, line: []const u8) !void {
    var it = std.mem.tokenizeScalar(u8, line, ' ');
    _ = it.next();
    const cmd = it.next().?;
    var a: [3][]const u8 = .{ "", "", "" };
    var n: usize = 0;
    while (it.next()) |w| : (n += 1) a[n] = w;
    const d: u1 = if (std.mem.eql(u8, a[0], "a")) 0 else 1;
    const deck = &e.decks[d];
    const f = std.fmt.parseFloat;
    if (std.mem.eql(u8, cmd, "play")) e.play(d, true) else if (std.mem.eql(u8, cmd, "pause")) e.play(d, false) else if (std.mem.eql(u8, cmd, "pitch")) deck.setPitch(try f(f32, a[1])) else if (std.mem.eql(u8, cmd, "gain")) deck.setGain(try f(f32, a[1])) else if (std.mem.eql(u8, cmd, "trim")) deck.setTrim(try f(f32, a[1])) else if (std.mem.eql(u8, cmd, "keylock")) deck.keylock.store(std.mem.eql(u8, a[1], "1"), .monotonic) else if (std.mem.eql(u8, cmd, "eq")) deck.setEq(try std.fmt.parseInt(usize, a[1], 10), try f(f32, a[2])) else if (std.mem.eql(u8, cmd, "filter")) deck.setFilter(try f(f32, a[1])) else if (std.mem.eql(u8, cmd, "seek")) e.seekSecs(d, try f(f32, a[1])) else if (std.mem.eql(u8, cmd, "xfade")) e.setXfade(try f(f32, a[0])) else if (std.mem.eql(u8, cmd, "master")) e.setMaster(try f(f32, a[0])) else return error.UnknownEvent;
}

