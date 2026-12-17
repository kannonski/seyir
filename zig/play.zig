//! seyir-play: play an audio file through the engine on an output device,
//! and show whether the device keeps up.

const std = @import("std");
const seyir = @import("seyir");
const output = @import("output.zig");
const Io = std.Io;

const usage =
    \\usage: seyir-play [options] FILE
    \\       seyir-play --list-devices
    \\
    \\  --device NAME    output device, case-insensitive substring
    \\  --rate HZ        sample rate (default: the device's)
    \\  --period FRAMES  frames per device period (default: 10 ms)
    \\  --periods N      periods in the device buffer (default: 3)
    \\  --exclusive      open the hardware directly (ALSA hw:, WASAPI exclusive)
    \\  --start SECS     start position
    \\  --verbose        backend messages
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
    var cfg: output.Config = .{};
    var path: ?[]const u8 = null;
    var start_secs: f32 = 0;
    var list_devices = false;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (eql(a, "--list-devices")) {
            list_devices = true;
        } else if (eql(a, "--exclusive")) {
            cfg.exclusive = 1;
        } else if (eql(a, "--verbose")) {
            cfg.verbose = 1;
        } else if (eql(a, "--device")) {
            cfg.device = (try value(args, &i)).ptr;
        } else if (eql(a, "--rate")) {
            cfg.sample_rate = try std.fmt.parseInt(u32, try value(args, &i), 10);
        } else if (eql(a, "--period")) {
            cfg.period_frames = try std.fmt.parseInt(u32, try value(args, &i), 10);
        } else if (eql(a, "--periods")) {
            cfg.periods = try std.fmt.parseInt(u32, try value(args, &i), 10);
        } else if (eql(a, "--start")) {
            start_secs = try std.fmt.parseFloat(f32, try value(args, &i));
        } else if ((a.len > 0 and a[0] == '-') or path != null) {
            return usageError();
        } else {
            path = a;
        }
    }

    if (list_devices) {
        const r = output.list(w, printDevice);
        try w.flush();
        if (r != 0) {
            std.log.err("audio output: {s}", .{output.errorText(r)});
            return error.AudioOutput;
        }
        return;
    }
    const file = path orelse return usageError();

    const t0 = Io.Timestamp.now(io, .awake);
    var decoded = try seyir.decode.file(gpa, io, file);
    defer decoded.deinit(gpa);
    const decode_ms = t0.untilNow(io, .awake).toMilliseconds();

    var engine: seyir.engine.Engine = .init(gpa, io);
    const out = try output.Output.open(gpa, io, &engine, cfg);
    defer out.close();
    const info = out.info;
    try w.print("device  {s} ({s})\n", .{ info.name, info.backend });
    try w.print("stream  f32 {d}ch {d} Hz → device {s} {d}ch {d} Hz, period {d} × {d} = {d:.1} ms\n", .{
        info.channels,      info.sample_rate,  info.format, info.device_channels, info.device_sample_rate,
        info.period_frames, info.periods, info.bufferSecs() * 1000,
    });
    if (info.sample_rate != info.device_sample_rate) try w.print("warning miniaudio resamples {d} → {d} Hz\n", .{ info.sample_rate, info.device_sample_rate });
    try w.flush();

    const t1 = Io.Timestamp.now(io, .awake);
    const track = try seyir.track.build(gpa, io, decoded, 0, std.fs.path.basename(file), info.sample_rate, null);
    const an = track.analysis;
    try w.print("track   {s}, {d}ch {d} Hz, ", .{ track.name, decoded.channels, decoded.sample_rate });
    try printTime(w, track.durationSecs());
    try w.print(", {d:.1} bpm, {s} {s}; decoded in {d} ms, analysed and resampled in {d} ms\n", .{ an.bpm, an.key.tonic, an.key.mode, decode_ms, t1.untilNow(io, .awake).toMilliseconds() });
    try w.flush();

    try engine.load(0, track);
    engine.setXfade(0);
    if (start_secs > 0) engine.seekSecs(0, start_secs);
    engine.play(0, true);
    try out.start();

    var sched_shown = false;
    var waited: u32 = 0;
    while (true) {
        try io.sleep(.fromMilliseconds(250), .awake);
        engine.collect();
        // The first render applies the queued play, so from then on `playing` is current.
        if (out.callbacks.load(.monotonic) == 0) {
            waited += 1;
            if (waited < 8) continue;
            std.log.err("no audio callback after 2 s", .{});
            return error.AudioOutput;
        }
        if (!sched_shown) if (out.sched()) |s| {
            try w.print("thread  {s} {d}\n", .{ policyName(s.policy), s.priority });
            sched_shown = true;
        };
        try status(w, &engine, out);
        if (!engine.decks[0].playing.load(.monotonic)) break;
    }
    try w.writeAll("\n");
    try w.flush();
}

fn status(w: *Io.Writer, engine: *seyir.engine.Engine, out: *output.Output) !void {
    const s = out.stats();
    const pos = blk: {
        engine.lock.lockUncancelable(engine.io);
        defer engine.lock.unlock(engine.io);
        break :blk engine.positionSecs(0);
    };
    const peak = engine.meters[2].take();
    try w.writeAll("\r");
    try printTime(w, pos);
    try w.print("  peak {d:>5.1} dB  load {d:>4.1}%  gap {d:>5.1} ms  late {d}  underruns {d}  ", .{
        20 * std.math.log10(@max(peak, 1e-5)), s.max_load * 100, s.max_gap_ms, s.late, s.underruns,
    });
    try w.flush();
}

fn printTime(w: *Io.Writer, secs: f32) !void {
    const s = @max(secs, 0);
    const m: u32 = @intFromFloat(s / 60);
    try w.print("{d}:{d:0>4.1}", .{ m, s - @as(f32, @floatFromInt(m)) * 60 });
}

fn printDevice(w: *Io.Writer, d: output.Device) void {
    w.print("{s} {s}\n", .{ if (d.default) "*" else " ", d.name }) catch {};
}

fn policyName(p: c_int) []const u8 {
    return switch (p) {
        0 => "SCHED_OTHER",
        1 => "SCHED_FIFO",
        2 => "SCHED_RR",
        else => "SCHED_?",
    };
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn value(args: []const [:0]const u8, i: *usize) ![:0]const u8 {
    i.* += 1;
    if (i.* >= args.len) return usageError();
    return args[i.*];
}

fn usageError() error{Usage} {
    std.debug.print("{s}", .{usage});
    return error.Usage;
}
