//! seyir-stems --serve: the model stays loaded and tracks come one after
//! another, each split segment by segment from the frame its host wants
//! first. Little-endian messages, a tag byte first.
//!
//! In (stdin):
//!   'T' id u64, channels u32, rate u32, frames u64, from u64, then
//!       frames × channels f32: a track to split, `from` in 44.1 kHz frames.
//!       A track with the id of one being split replaces it.
//!   'S' id u64, from u64: frame `from` is wanted first now.
//!   'C' id u64: forget that track.
//! Out (stdout):
//!   'R' once the model is ready.
//!   'P' id u64, start u64, frames u64, then drums, bass and vocals, each
//!       frames × 2 f32 at 44.1 kHz: frames [start, start + frames), final.
//!   'D' id u64: every frame of the track has been sent.
//!   'F' id u64: the track could not be split.
//! Two tracks at once (one per deck) take turns while either lacks the
//! segments after its `from`; then the newest goes first.

const std = @import("std");
const seyir = @import("seyir");
const mlx = @import("mlx.zig");
const scnet = @import("scnet.zig");
const has_mlx = @import("engine.zig").has_mlx;
const Io = std.Io;
const Allocator = std.mem.Allocator;

/// Segments after `from` that make a track urgent: about 20 s.
const ahead = 3;

const Msg = union(enum) {
    track: struct { id: u64, stereo: []f32, from: usize },
    seek: struct { id: u64, from: usize },
    cancel: u64,
};

const Inbox = struct {
    mutex: Io.Mutex = .init,
    cond: Io.Condition = .init,
    msgs: std.ArrayList(Msg) = .empty,
    closed: bool = false,
};

const Entry = struct { id: u64, job: scnet.Job, seq: u64 };

/// What splits: MLX with the checkpoint at this path, or segments on ONNX Runtime.
pub const Engine = union(enum) { mlx: []const u8, ort: scnet.Segments };

pub fn run(gpa: Allocator, io: Io, engine: Engine, overlap: f32) !void {
    var models: [2]?*scnet.Model = .{ null, null };
    var compiled: [2]?scnet.Compiled = .{ null, null };
    defer for (models, compiled) |m, c| {
        if (c) |x| x.deinit();
        if (m) |x| x.deinit();
    };
    // Read while the model loads: the host's writes must not wait on it.
    var inbox: Inbox = .{};
    defer {
        for (inbox.msgs.items) |m| if (m == .track) gpa.free(m.track.stereo);
        inbox.msgs.deinit(gpa);
    }
    var reader = try io.concurrent(readRequests, .{ gpa, io, &inbox });
    defer reader.cancel(io);

    if (has_mlx and engine == .mlx) {
        models[0] = try scnet.Model.load(gpa, io, engine.mlx, .float16);
        compiled[0] = try scnet.Compiled.init(gpa, models[0].?);
        try scnet.warmUp(models[0].?, gpa, &compiled[0].?, 1);
    }

    var buf: [1 << 16]u8 = undefined;
    var stdout = Io.File.stdout().writerStreaming(io, &buf);
    const w = &stdout.interface;
    try w.writeByte('R');
    try w.flush();

    var jobs: std.ArrayList(Entry) = .empty;
    defer {
        for (jobs.items) |*e| e.job.deinit();
        jobs.deinit(gpa);
    }
    var seq: u64 = 0;
    var turn: u64 = 0;
    while (true) {
        var msgs: std.ArrayList(Msg) = .empty;
        defer msgs.deinit(gpa);
        {
            inbox.mutex.lockUncancelable(io);
            defer inbox.mutex.unlock(io);
            while (jobs.items.len == 0 and inbox.msgs.items.len == 0 and !inbox.closed) {
                if (has_mlx and engine == .mlx) mlx.clearCache();
                inbox.cond.waitUncancelable(io, &inbox.mutex);
            }
            if (inbox.closed) return;
            std.mem.swap(std.ArrayList(Msg), &msgs, &inbox.msgs);
        }
        for (msgs.items) |m| switch (m) {
            .track => |t| {
                drop(&jobs, t.id);
                var job = scnet.Job.init(gpa, t.stereo, overlap) catch {
                    gpa.free(t.stereo);
                    try send(w, 'F', t.id);
                    continue;
                };
                job.from = @min(t.from, job.n -| 1);
                seq += 1;
                jobs.append(gpa, .{ .id = t.id, .job = job, .seq = seq }) catch {
                    job.deinit();
                    try send(w, 'F', t.id);
                };
            },
            .seek => |s| for (jobs.items) |*e| {
                if (e.id == s.id) e.job.from = @min(s.from, e.job.n -| 1);
            },
            .cancel => |id| drop(&jobs, id),
        };
        if (jobs.items.len == 0) continue;

        // Whoever lacks what plays next, in turns; else the newest.
        var pick: ?usize = null;
        for (jobs.items, 0..) |*e, i| {
            if (e.job.urgent(ahead) and (pick == null or after(e.seq, turn) < after(jobs.items[pick.?].seq, turn))) pick = i;
        }
        if (pick) |i| {
            turn = jobs.items[i].seq;
        } else for (jobs.items, 0..) |*e, i| {
            if (pick == null or e.seq > jobs.items[pick.?].seq) pick = i;
        }
        const e = &jobs.items[pick.?];
        var out: Out = .{ .w = w, .id = e.id };
        const sink: scnet.Sink = .{ .ptr = &out, .write = Out.write };
        const k = e.job.next() orelse {
            try send(w, 'D', e.id);
            e.job.deinit();
            _ = jobs.swapRemove(pick.?);
            continue;
        };
        const ok = if (!has_mlx or engine == .ort) blk: {
            e.job.runWith(engine.ort, k, sink) catch |err| {
                std.debug.print("seyir-stems: {t}\n", .{err});
                break :blk false;
            };
            break :blk true;
        } else blk: {
            e.job.run(models[0].?, &compiled[0].?, k, sink) catch |err| switch (err) {
                error.NonFinite => {
                    // float16 overflowed: this segment again in float32.
                    if (models[1] == null) {
                        models[1] = scnet.Model.load(gpa, io, engine.mlx, .float32) catch break :blk false;
                        compiled[1] = scnet.Compiled.init(gpa, models[1].?) catch break :blk false;
                    }
                    e.job.run(models[1].?, &compiled[1].?, k, sink) catch break :blk false;
                    break :blk true;
                },
                else => {
                    if (err == error.Mlx) std.debug.print("seyir-stems: {s}\n", .{mlx.lastError()});
                    break :blk false;
                },
            };
            break :blk true;
        };
        if (!ok) {
            try send(w, 'F', e.id);
            e.job.deinit();
            _ = jobs.swapRemove(pick.?);
            continue;
        }
        if (e.job.finished()) {
            try send(w, 'D', e.id);
            e.job.deinit();
            _ = jobs.swapRemove(pick.?);
        }
    }
}

/// Order of turns: the tracks after the last served, then from the oldest.
fn after(seq: u64, turn: u64) u64 {
    return if (seq > turn) seq else seq + (1 << 62);
}

fn drop(jobs: *std.ArrayList(Entry), id: u64) void {
    for (jobs.items, 0..) |*e, i| if (e.id == id) {
        e.job.deinit();
        _ = jobs.swapRemove(i);
        return;
    };
}

fn send(w: *Io.Writer, tag: u8, id: u64) !void {
    try w.writeByte(tag);
    try w.writeInt(u64, id, .little);
    try w.flush();
}

const Out = struct {
    w: *Io.Writer,
    id: u64,

    fn write(ptr: *anyopaque, start: usize, stems: [4][]const f32) anyerror!void {
        const o: *Out = @ptrCast(@alignCast(ptr));
        try o.w.writeByte('P');
        try o.w.writeInt(u64, o.id, .little);
        try o.w.writeInt(u64, start, .little);
        try o.w.writeInt(u64, stems[0].len / 2, .little);
        for ([_]usize{ 0, 1, 3 }) |s| try o.w.writeAll(std.mem.sliceAsBytes(stems[s]));
        try o.w.flush();
    }
};

fn readRequests(gpa: Allocator, io: Io, inbox: *Inbox) void {
    var buf: [1 << 16]u8 = undefined;
    var stdin = Io.File.stdin().readerStreaming(io, &buf);
    const r = &stdin.interface;
    while (true) {
        const m = readOne(gpa, io, r) catch |err| {
            if (err != error.EndOfStream and err != error.Canceled) std.debug.print("seyir-stems: bad request: {t}\n", .{err});
            break;
        };
        inbox.mutex.lockUncancelable(io);
        defer inbox.mutex.unlock(io);
        inbox.msgs.append(gpa, m) catch {
            if (m == .track) gpa.free(m.track.stereo);
            continue;
        };
        inbox.cond.signal(io);
    }
    inbox.mutex.lockUncancelable(io);
    defer inbox.mutex.unlock(io);
    inbox.closed = true;
    inbox.cond.signal(io);
}

fn readOne(gpa: Allocator, io: Io, r: *Io.Reader) !Msg {
    const tag = try r.takeByte();
    const id = try r.takeInt(u64, .little);
    switch (tag) {
        'T' => {
            const channels = try r.takeInt(u32, .little);
            const rate = try r.takeInt(u32, .little);
            const frames = try r.takeInt(u64, .little);
            const from = try r.takeInt(u64, .little);
            if (channels == 0 or channels > 64 or rate == 0 or frames > 1 << 34) return error.BadTrack;
            const x = try gpa.alloc(f32, @intCast(frames * channels));
            r.readSliceAll(std.mem.sliceAsBytes(x)) catch |err| {
                gpa.free(x);
                return err;
            };
            return .{ .track = .{ .id = id, .stereo = try stereo44k(gpa, io, x, @intCast(channels), rate), .from = @intCast(from) } };
        },
        'S' => return .{ .seek = .{ .id = id, .from = @intCast(try r.takeInt(u64, .little)) } },
        'C' => return .{ .cancel = id },
        else => return error.BadTag,
    }
}

/// `x` (freed) as interleaved stereo at the model's rate.
fn stereo44k(gpa: Allocator, io: Io, x: []f32, channels: usize, rate: u32) ![]f32 {
    var st = x;
    if (channels != 2) {
        defer gpa.free(x);
        const frames = x.len / channels;
        st = try gpa.alloc(f32, 2 * frames);
        for (0..frames) |k| {
            st[2 * k] = x[k * channels];
            st[2 * k + 1] = x[k * channels + @min(1, channels - 1)];
        }
    }
    for (st) |*v| if (!std.math.isFinite(v.*)) {
        v.* = 0;
    };
    if (rate == scnet.sample_rate) return st;
    defer gpa.free(st);
    return seyir.resample.resampleStereo(gpa, io, st, rate, scnet.sample_rate);
}
