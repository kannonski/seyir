//! Audio output: the engine's render on a miniaudio device (ma_out.c), with
//! callback timing to catch dropouts on backends that don't report them.

const std = @import("std");
const seyir = @import("seyir");
const Engine = seyir.engine.Engine;
const Proc = seyir.engine.Proc;
const Meter = seyir.engine.Meter;
const Io = std.Io;
const Allocator = std.mem.Allocator;

const Handle = opaque {};
const RenderFn = *const fn (?*anyopaque, [*]f32, u32, u32) callconv(.c) void;
const ListFn = *const fn (?*anyopaque, [*:0]const u8, c_int) callconv(.c) void;

pub const Config = extern struct {
    device: ?[*:0]const u8 = null,
    sample_rate: u32 = 0,
    channels: u32 = 0,
    period_frames: u32 = 0,
    periods: u32 = 0,
    exclusive: c_int = 0,
    verbose: c_int = 0,
};

pub const Info = extern struct {
    name: [*:0]const u8,
    backend: [*:0]const u8,
    format: [*:0]const u8,
    sample_rate: u32,
    channels: u32,
    device_sample_rate: u32,
    device_channels: u32,
    period_frames: u32,
    periods: u32,

    pub fn bufferSecs(i: Info) f64 {
        return @as(f64, @floatFromInt(i.period_frames * @max(i.periods, 1))) / @as(f64, @floatFromInt(i.device_sample_rate));
    }
};

extern fn seyir_out_follow() void;
extern fn seyir_out_list(cb: ListFn, user: ?*anyopaque) c_int;
extern fn seyir_out_open(cfg: *const Config, render: RenderFn, user: ?*anyopaque, out: **Handle) c_int;
extern fn seyir_out_info_get(o: *Handle, info: *Info) void;
extern fn seyir_out_start(o: *Handle) c_int;
extern fn seyir_out_close(o: *Handle) void;
extern fn seyir_out_underruns(o: *Handle) u64;
extern fn seyir_out_sched(o: *Handle, policy: *c_int, priority: *c_int) c_int;
extern fn seyir_out_error(r: c_int) [*:0]const u8;
extern fn seyir_out_flush_denormals() void;

pub fn errorText(r: c_int) []const u8 {
    return std.mem.span(seyir_out_error(r));
}

pub const Device = struct { name: []const u8, default: bool };

/// Calls `f(ctx, device)` for each playback device.
/// Devices plugged in after launch show in `list` from now on, app or not.
pub fn follow() void {
    seyir_out_follow();
}

/// A playback device's name contains `name`, ignoring case.
pub fn has(name: []const u8) bool {
    const Find = struct {
        name: []const u8,
        found: bool = false,
        fn f(x: *@This(), d: Device) void {
            if (std.ascii.findIgnoreCase(d.name, x.name) != null) x.found = true;
        }
    };
    var x: Find = .{ .name = name };
    _ = list(&x, Find.f);
    return x.found;
}

pub fn list(ctx: anytype, comptime f: fn (@TypeOf(ctx), Device) void) c_int {
    const S = struct {
        fn cb(user: ?*anyopaque, name: [*:0]const u8, is_default: c_int) callconv(.c) void {
            const c: *const @TypeOf(ctx) = @ptrCast(@alignCast(user.?));
            f(c.*, .{ .name = std.mem.span(name), .default = is_default != 0 });
        }
    };
    return seyir_out_list(S.cb, @constCast(@ptrCast(&ctx)));
}

pub const Stats = struct {
    callbacks: u64,
    /// Device underruns, counted by the ALSA backend only.
    underruns: u64,
    /// Gaps between callbacks longer than the device buffer.
    late: u64,
    /// Worst render time as a share of the block's duration, since last read.
    max_load: f32,
    /// Worst gap between callbacks, since last read.
    max_gap_ms: f32,
};

pub const Output = struct {
    gpa: Allocator,
    io: Io,
    engine: *Engine,
    cfg: Config,
    /// Guards the fields below against concurrent switches and readers.
    lock: Io.Mutex = .init,
    handle: ?*Handle = null,
    proc: *Proc,
    info: Info = undefined,
    name_buf: [256]u8 = undefined,
    name_len: usize = 0,
    device_buf: [256:0]u8 = undefined,
    // Audio thread
    last: ?Io.Timestamp = null,
    // Published by audio
    callbacks: std.atomic.Value(u64) = .init(0),
    late: std.atomic.Value(u64) = .init(0),
    max_load: Meter = .{},
    max_gap_ms: Meter = .{},

    /// Opens the device and sets the engine's rate to the device's. Load
    /// tracks at `info.sample_rate`, then `start`.
    pub fn open(gpa: Allocator, io: Io, engine: *Engine, cfg: Config) !*Output {
        const o = try gpa.create(Output);
        errdefer gpa.destroy(o);
        o.* = .{ .gpa = gpa, .io = io, .engine = engine, .cfg = cfg, .proc = undefined };
        if (cfg.device) |d| o.cfg.device = o.keepDevice(std.mem.span(d));
        const h = try o.openHandle(o.cfg);
        errdefer seyir_out_close(h);
        o.proc = try Proc.create(gpa, o.info.sample_rate);
        engine.sample_rate.store(o.info.sample_rate, .monotonic);
        return o;
    }

    fn keepDevice(o: *Output, name: []const u8) [*:0]const u8 {
        const n = @min(name.len, o.device_buf.len);
        @memcpy(o.device_buf[0..n], name[0..n]);
        o.device_buf[n] = 0;
        return &o.device_buf;
    }

    fn openHandle(o: *Output, cfg: Config) !*Handle {
        var h: *Handle = undefined;
        const r = seyir_out_open(&cfg, render, o, &h);
        if (r != 0) {
            std.log.err("audio output{s}{s}: {s}", .{ if (cfg.device != null) " " else "", if (cfg.device) |d| std.mem.span(d) else "", errorText(r) });
            return error.AudioOutput;
        }
        o.handle = h;
        seyir_out_info_get(h, &o.info);
        const name = std.mem.span(o.info.name);
        o.name_len = @min(name.len, o.name_buf.len);
        @memcpy(o.name_buf[0..o.name_len], name[0..o.name_len]);
        o.last = null;
        return h;
    }

    pub fn start(o: *Output) !void {
        o.lock.lockUncancelable(o.io);
        defer o.lock.unlock(o.io);
        try o.startLocked();
    }

    fn startLocked(o: *Output) !void {
        const r = seyir_out_start(o.handle orelse return error.AudioOutput);
        if (r != 0) {
            std.log.err("audio output: {s}", .{errorText(r)});
            return error.AudioOutput;
        }
    }

    /// Moves playback to another device (null: the default one) with
    /// `period` frames a period (0: miniaudio's), falling back to the
    /// default if it cannot be opened. Decks keep playing; loaded tracks are
    /// resampled if the rate changes.
    pub fn switchDevice(o: *Output, device: ?[]const u8, period: u32) !void {
        o.lock.lockUncancelable(o.io);
        defer o.lock.unlock(o.io);
        if (o.handle) |h| seyir_out_close(h);
        o.handle = null;
        var cfg = o.cfg;
        cfg.device = if (device) |d| o.keepDevice(d) else null;
        cfg.period_frames = period;
        _ = o.openHandle(cfg) catch |err| {
            if (cfg.device == null) return err;
            cfg.device = null;
            _ = try o.openHandle(cfg);
        };
        o.cfg = cfg;
        if (o.info.sample_rate != o.engine.sample_rate.load(.monotonic))
            o.proc = try o.engine.rerate(o.proc, o.info.sample_rate);
        try o.startLocked();
    }

    /// The open device's name, copied into `buf`.
    pub fn deviceName(o: *Output, buf: []u8) []const u8 {
        o.lock.lockUncancelable(o.io);
        defer o.lock.unlock(o.io);
        const n = @min(o.name_len, buf.len);
        @memcpy(buf[0..n], o.name_buf[0..n]);
        return buf[0..n];
    }

    /// Stops the device, then frees the engine's tracks and the Proc.
    pub fn close(o: *Output) void {
        if (o.handle) |h| seyir_out_close(h);
        o.engine.deinit(o.proc);
        o.proc.destroy(o.gpa);
        o.gpa.destroy(o);
    }

    pub fn stats(o: *Output) Stats {
        o.lock.lockUncancelable(o.io);
        defer o.lock.unlock(o.io);
        return .{
            .callbacks = o.callbacks.load(.monotonic),
            .underruns = if (o.handle) |h| seyir_out_underruns(h) else 0,
            .late = o.late.load(.monotonic),
            .max_load = o.max_load.take(),
            .max_gap_ms = o.max_gap_ms.take(),
        };
    }

    /// SCHED_* policy and priority of the audio thread, once it has run (Linux).
    pub fn sched(o: *Output) ?struct { policy: c_int, priority: c_int } {
        o.lock.lockUncancelable(o.io);
        defer o.lock.unlock(o.io);
        var p: c_int = 0;
        var prio: c_int = 0;
        if (seyir_out_sched(o.handle orelse return null, &p, &prio) == 0) return null;
        return .{ .policy = p, .priority = prio };
    }

    fn render(user: ?*anyopaque, out: [*]f32, frames: u32, channels: u32) callconv(.c) void {
        const o: *Output = @ptrCast(@alignCast(user.?));
        const t0 = Io.Timestamp.now(o.io, .awake);
        if (o.last) |last| {
            const gap: f64 = @floatFromInt(last.durationTo(t0).toNanoseconds());
            if (gap > o.info.bufferSecs() * 1e9) _ = o.late.fetchAdd(1, .monotonic);
            o.max_gap_ms.bump(@floatCast(gap / 1e6));
        }
        o.last = t0;
        o.proc.render(o.engine, out[0 .. frames * channels], channels);
        const ns: f64 = @floatFromInt(t0.untilNow(o.io, .awake).toNanoseconds());
        const block_ns = @as(f64, @floatFromInt(frames)) * 1e9 / @as(f64, @floatFromInt(o.info.sample_rate));
        o.max_load.bump(@floatCast(ns / block_ns));
        _ = o.callbacks.fetchAdd(1, .monotonic);
    }
};

test "the audio thread flushes denormals to zero" {
    const arch = @import("builtin").cpu.arch;
    if (!arch.isX86() and !arch.isAARCH64()) return error.SkipZigTest;
    const T = struct {
        fn half(flush: bool, out: *f32) void {
            if (flush) seyir_out_flush_denormals();
            var x: f32 = std.math.floatMin(f32);
            var h: f32 = 0.5;
            const vx: *volatile f32 = &x;
            const vh: *volatile f32 = &h;
            out.* = vx.* * vh.*;
        }
    };
    var y: [2]f32 = undefined;
    for (&y, [_]bool{ false, true }) |*v, flush| {
        const t = try std.Thread.spawn(.{}, T.half, .{ flush, v });
        t.join();
    }
    try std.testing.expect(y[0] != 0);
    try std.testing.expectEqual(0, y[1]);
}
