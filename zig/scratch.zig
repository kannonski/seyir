//! Scratching, written as scores: where the hand has the record and when
//! the fader lets it through, against the beats of the track that keeps
//! time. As turntablists write it (TTM), the record's place over time is
//! a line, and the fader cuts it. The audio thread plays a score on a deck
//! (`Proc.scratchStep` in engine.zig); this says what each technique does.
//!
//! A place is in beats of the scratched track from its sound's start, so
//! that a stroke takes as much of any track; a time is in beats of the
//! clock. Every technique but those that end a track (`out`) brings the
//! record back to where it started, so that they follow one another and
//! the record can be let go on its sound.

const std = @import("std");

pub const Curve = enum {
    /// A hand's stroke: from rest, fastest midway, to rest.
    ease,
    /// At one speed, as the motor turns it.
    line,
    /// Fastest at its start, slowing to rest: a spin let go.
    decel,
};

pub const Move = struct {
    /// Beats of the clock it takes.
    beats: f32,
    /// Where the record is at its end.
    to: f32,
    curve: Curve = .ease,
    /// A trembling hand or a finger bouncing on the record (scribble,
    /// hydroplane): the record shakes `hz` times a second by `amp` beats
    /// of the track, swelling in and out over the move.
    hz: f32 = 0,
    amp: f32 = 0,
};

pub const Technique = struct {
    name: []const u8,
    moves: []const Move,
    /// Where the fader lets the record through, beats from its start.
    open: []const [2]f32,
    /// Ends the track: the record is left where it stops.
    out: bool = false,
    /// Under a hand too, its fader goes by the beat: a transformer's bursts.
    beat: bool = false,

    pub fn beats(t: *const Technique) f32 {
        var n: f32 = 0;
        for (t.moves) |m| n += m.beats;
        return n;
    }

    /// Where the record is `b` beats in, its speed in the track's beats
    /// per beat, and its shake now; `spb` seconds per beat of the clock.
    pub fn at(t: *const Technique, b: f64, spb: f64) Point {
        var from: f64 = 0;
        var start: f64 = 0;
        for (t.moves, 0..) |m, i| {
            const len: f64 = m.beats;
            if (b < start + len or i == t.moves.len - 1) {
                const u = std.math.clamp((b - start) / len, 0, 1);
                const d = @as(f64, m.to) - from;
                var p: Point = switch (m.curve) {
                    .ease => .{ .pos = from + d * (1 - @cos(std.math.pi * u)) / 2, .vel = d * std.math.pi / 2 * @sin(std.math.pi * u) / len },
                    .line => .{ .pos = from + d * u, .vel = d / len },
                    .decel => .{ .pos = from + d * (1 - (1 - u) * (1 - u)), .vel = 2 * d * (1 - u) / len },
                };
                if (b >= start + len) p.vel = 0;
                if (m.hz > 0 and u > 0 and u < 1) {
                    const w = 2 * std.math.pi * @as(f64, m.hz) * (b - start) * spb;
                    const env = @sin(std.math.pi * u);
                    const denv = std.math.pi * @cos(std.math.pi * u) / len;
                    p.pos += m.amp * env * @sin(w);
                    p.vel += m.amp * (denv * @sin(w) + env * @cos(w) * 2 * std.math.pi * @as(f64, m.hz) * spb);
                }
                return p;
            }
            start += len;
            from = m.to;
        }
        return .{ .pos = 0, .vel = 0 };
    }

    /// Whether the fader lets it through `b` beats in.
    pub fn isOpen(t: *const Technique, b: f64) bool {
        for (t.open) |s| if (b >= s[0] and b < s[1]) return true;
        return false;
    }
};

pub const Point = struct { pos: f64, vel: f64 };

/// A stroke's length, in beats of the scratched track: about the kick and
/// what follows it.
const S = 0.5;
pub const stroke: f64 = S;
/// A click of the fader, in beats: ~30 ms at 125 BPM.
const g = 0.06;
const g_fast = 0.04;

const swirl = [_]Move{ .{ .beats = 1.0 / 6.0, .to = 0.3 }, .{ .beats = 1.0 / 6.0, .to = 0.15 }, .{ .beats = 1.0 / 6.0, .to = 0 } };

pub const library = [_]Technique{
    // Push and pull, the fader open: the first scratch.
    .{ .name = "baby", .moves = &.{ .{ .beats = 0.5, .to = S }, .{ .beats = 0.5, .to = 0 } }, .open = &.{.{ 0, 1 }} },
    // Only the push heard; the pull back silent.
    .{ .name = "forward", .moves = &.{ .{ .beats = 0.5, .to = S }, .{ .beats = 0.5, .to = 0 } }, .open = &.{.{ 0, 0.5 }} },
    // Out in silence; only the pull back heard, the sound backwards.
    .{ .name = "backward", .moves = &.{ .{ .beats = 0.5, .to = S }, .{ .beats = 0.5, .to = 0 } }, .open = &.{.{ 0.5, 1 }} },
    // A hard, fast push let through for an instant; back in silence.
    .{ .name = "stab", .moves = &.{ .{ .beats = 0.25, .to = S }, .{ .beats = 0.75, .to = 0 } }, .open = &.{.{ 0, 0.15 }} },
    // The turn hidden: the push's start, the pull's end (Hansen 2002).
    .{ .name = "chirp", .moves = &.{ .{ .beats = 0.5, .to = S }, .{ .beats = 0.5, .to = 0 } }, .open = &.{ .{ 0, 0.32 }, .{ 0.68, 1 } } },
    // Slow strokes, the fader closed but for a burst on every 1/16.
    .{ .name = "transformer", .moves = &.{ .{ .beats = 1, .to = 1, .curve = .line }, .{ .beats = 1, .to = 0, .curve = .line } }, .open = &bursts(8, 0.25, 0.12), .beat = true },
    // The fader open, clicked off once in each stroke.
    .{ .name = "flare", .moves = &.{ .{ .beats = 0.5, .to = S }, .{ .beats = 0.5, .to = 0 } }, .open = &gaps(1, &.{ 0.25, 0.75 }, g) },
    // Two clicks a stroke, three sounds each way: the orbit.
    .{ .name = "flare2", .moves = &.{ .{ .beats = 1, .to = 0.75 }, .{ .beats = 1, .to = 0 } }, .open = &gaps(2, &.{ 1.0 / 3.0, 2.0 / 3.0, 4.0 / 3.0, 5.0 / 3.0 }, g) },
    .{ .name = "flare3", .moves = &.{ .{ .beats = 1, .to = 0.75 }, .{ .beats = 1, .to = 0 } }, .open = &gaps(2, &.{ 0.25, 0.5, 0.75, 1.25, 1.5, 1.75 }, g) },
    // The two clicks held back to the stroke's second half.
    .{ .name = "flare_delay", .moves = &.{ .{ .beats = 1, .to = 0.75 }, .{ .beats = 1, .to = 0 } }, .open = &gaps(2, &.{ 0.5, 0.75, 1.5, 1.75 }, g) },
    // Two fingers bouncing the fader off the thumb, early in each stroke.
    .{ .name = "twiddle", .moves = &.{ .{ .beats = 0.5, .to = S }, .{ .beats = 0.5, .to = 0 } }, .open = &gaps(1, &.{ 0.125, 0.25, 0.625, 0.75 }, g_fast) },
    // Four fingers in turn: four quick sounds a stroke.
    .{ .name = "crab", .moves = &.{ .{ .beats = 0.5, .to = S }, .{ .beats = 0.5, .to = 0 } }, .open = &(bursts(4, 0.0625, 0.035) ++ shift(bursts(4, 0.0625, 0.035), 0.5)) },
    // The pull stopped halfway: a new sound from the same stroke.
    .{ .name = "tear", .moves = &.{ .{ .beats = 0.5, .to = S }, .{ .beats = 0.25, .to = S / 2.0 }, .{ .beats = 0.25, .to = 0 } }, .open = &.{.{ 0, 1 }} },
    // A tear each way: two pushes, two pulls, four sounds (Q-Bert).
    .{ .name = "clover", .moves = &.{ .{ .beats = 0.25, .to = S / 2.0 }, .{ .beats = 0.25, .to = S }, .{ .beats = 0.25, .to = S / 2.0 }, .{ .beats = 0.25, .to = 0 } }, .open = &.{.{ 0, 1 }} },
    // One forward, two back, rolled fast in triplets: near a scribble.
    .{ .name = "swirl", .moves = &(swirl ++ swirl), .open = &.{.{ 0, 1 }} },
    // A finger bouncing against the record as it is let forward; back in silence.
    .{ .name = "hydroplane", .moves = &.{ .{ .beats = 1.5, .to = 1.25, .curve = .line, .hz = 30, .amp = 0.012 }, .{ .beats = 0.5, .to = 0 } }, .open = &.{.{ 0, 1.5 }} },
    // The arm tensed: a fast, small shake, the fader open.
    .{ .name = "scribble", .moves = &.{ .{ .beats = 0.5, .to = 0.25, .curve = .line, .hz = 20, .amp = 0.06 }, .{ .beats = 0.5, .to = 0, .curve = .line, .hz = 20, .amp = 0.06 } }, .open = &.{.{ 0, 1 }} },
    // The 2-click flare's fader from another point, the record turning
    // with each move: open, close, tap; forward then backward (DJ Flare).
    .{
        .name = "boomerang",
        .moves = &.{ .{ .beats = 1.0 / 3.0, .to = S }, .{ .beats = 1.0 / 3.0, .to = S / 2.0 }, .{ .beats = 1.0 / 3.0, .to = S }, .{ .beats = 1.0 / 3.0, .to = S / 2.0 }, .{ .beats = 1.0 / 3.0, .to = 0.75 * S }, .{ .beats = 1.0 / 3.0, .to = 0 } },
        .open = &.{ .{ 0, 1.0 / 3.0 }, .{ 2.0 / 3.0, 2.0 / 3.0 + g }, .{ 1, 4.0 / 3.0 }, .{ 5.0 / 3.0, 5.0 / 3.0 + g } },
    },
    // The fader closed, opened over the push's middle only.
    .{ .name = "slice", .moves = &.{ .{ .beats = 0.5, .to = S }, .{ .beats = 0.5, .to = 0 } }, .open = &.{.{ 0.1, 0.4 }} },
    // Slice, dice, slice forward, the record travelling; a dice back: six triplets (DJ Rafik's A6).
    .{
        .name = "short_autobahn",
        .moves = &.{ .{ .beats = 2.0 / 3.0, .to = 0.25 }, .{ .beats = 1.0 / 3.0, .to = 0.35 }, .{ .beats = 2.0 / 3.0, .to = 0.6 }, .{ .beats = 1.0 / 3.0, .to = 0 } },
        .open = &gaps(2, &.{ 1.0 / 3.0, 2.0 / 3.0, 1, 4.0 / 3.0, 5.0 / 3.0 }, g),
    },
    // Three clicks: a slice, a dice forward, a dice back, long-short as swung eighths.
    .{
        .name = "swing_flare",
        .moves = &.{ .{ .beats = 1, .to = 0.35 }, .{ .beats = 2.0 / 3.0, .to = 0.5 }, .{ .beats = 1.0 / 3.0, .to = 0 } },
        .open = &gaps(2, &.{ 2.0 / 3.0, 1, 5.0 / 3.0 }, g),
    },
    // The record spun back hard and let run down: the track ends.
    .{ .name = "backspin", .moves = &.{.{ .beats = 2, .to = -6, .curve = .decel }}, .open = &.{.{ 0, 2 }}, .out = true },
};

/// A technique as a hand plays it, on a controller's platter: the hand
/// makes the strokes and seyir the fader, each stroke's as the score has it
/// along the way, read off where the score has the record when its fader
/// moves (`hands`).
pub const Hand = struct {
    strokes: [max_strokes]Stroke = undefined,
    n: u8 = 0,
    /// The fader goes by the beat, whatever the hand does.
    beat: bool = false,
    /// A shake added to the hand's strokes, as the score's: `hz` a second
    /// by `amp` beats of track.
    hz: f32 = 0,
    amp: f32 = 0,

    /// The first of its strokes from `from` on, round, that goes `way`
    /// (1: into the track, -1: back).
    pub fn next(h: *const Hand, from: u8, way: i2) u8 {
        for (0..h.n) |k| {
            const i: u8 = @intCast((from + k) % h.n);
            if ((h.strokes[i].len > 0) == (way > 0)) return i;
        }
        return from % h.n;
    }
};

/// One way, from a turn to the next.
pub const Stroke = struct {
    /// How far, in strokes (`stroke` beats of track); into the track when positive.
    len: f32 = 0,
    /// Where the fader is open, in shares of the way along it.
    open: [max_marks][2]f32 = undefined,
    opens: u8 = 0,
    /// Clicks shut and taps open, too short to follow the hand: from their
    /// share of the way, for their beats of the clock.
    marks: [max_marks]Mark = undefined,
    n_marks: u8 = 0,

    pub fn isOpen(s: *const Stroke, p: f64) bool {
        for (s.open[0..s.opens]) |o| if (p >= o[0] and p < o[1]) return true;
        return false;
    }
};

pub const Mark = struct { at: f32, beats: f32, open: bool };

pub const max_strokes = 8;
pub const max_marks = 12;
/// What the fader does for less than this, in beats, is timed, not placed.
const short = 0.08;

/// Every technique's, by its index in `library`.
pub const hands = blk: {
    @setEvalBranchQuota(2_000_000);
    var a: [library.len]Hand = undefined;
    for (&library, &a) |*t, *h| h.* = handOf(t);
    break :blk a;
};

fn handOf(t: *const Technique) Hand {
    var h: Hand = .{ .beat = t.beat };
    for (t.moves) |m| if (m.hz > 0) {
        h.hz = m.hz;
        h.amp = m.amp;
    };
    // Strokes: the moves joined while they go the same way.
    var from: f32 = 0;
    var start: f32 = 0;
    var t0: f32 = 0;
    var x0: f32 = 0;
    for (t.moves, 0..) |m, i| {
        const end = start + m.beats;
        const final = i == t.moves.len - 1;
        const turns = final or ((t.moves[i + 1].to - m.to) > 0) != ((m.to - from) > 0);
        if (turns and m.to != x0) {
            h.strokes[h.n] = strokeOf(t, t0, end, x0, m.to);
            h.n += 1;
            t0 = end;
            x0 = m.to;
        }
        from = m.to;
        start = end;
    }
    return h;
}

/// The stroke from beat `t0` to `t1` of `t`, the record from `x0` to `x1`.
fn strokeOf(t: *const Technique, t0: f32, t1: f32, x0: f32, x1: f32) Stroke {
    var s: Stroke = .{ .len = (x1 - x0) / S };
    // Its stretches, at the fader's edges, and whether each is open.
    var edges: [2 * max_marks + 2]f32 = undefined;
    var n: usize = 0;
    edges[n] = t0;
    n += 1;
    for (t.open) |o| for (o) |e| if (e > t0 and e < t1) {
        edges[n] = e;
        n += 1;
    };
    edges[n] = t1;
    n += 1;
    std.mem.sort(f32, edges[0..n], {}, std.sort.asc(f32));
    // Edges a rounding apart are one.
    var w: usize = 1;
    for (edges[1..n]) |e| if (e - edges[w - 1] > 1e-4) {
        edges[w] = e;
        w += 1;
    };
    edges[w - 1] = t1;
    n = w;
    const k = n - 1;
    var on: [2 * max_marks + 1]bool = undefined;
    var long: [2 * max_marks + 1]bool = undefined;
    for (0..k) |i| {
        on[i] = t.isOpen((edges[i] + edges[i + 1]) / 2);
        long[i] = edges[i + 1] - edges[i] >= short;
    }
    // A short stretch is timed against what the long ones around it have.
    var base: [2 * max_marks + 1]bool = undefined;
    for (0..k) |i| {
        base[i] = on[i];
        if (long[i]) continue;
        var j = i;
        while (j > 0 and !long[j]) j -= 1;
        if (long[j]) base[i] = on[j] else {
            j = i;
            while (j < k - 1 and !long[j]) j += 1;
            base[i] = if (long[j]) on[j] else on[i];
        }
    }
    const share = struct {
        fn f(tt: *const Technique, b: f32, a0: f32, a1: f32) f32 {
            return @floatCast((tt.at(b, 0).pos - a0) / (a1 - a0));
        }
    }.f;
    for (0..k) |i| if (!long[i] and on[i] != base[i]) {
        s.marks[s.n_marks] = .{ .at = share(t, edges[i], x0, x1), .beats = edges[i + 1] - edges[i], .open = on[i] };
        s.n_marks += 1;
    };
    // Open stretches, joined.
    var i: usize = 0;
    while (i < k) {
        if (!base[i]) {
            i += 1;
            continue;
        }
        var j = i;
        while (j + 1 < k and base[j + 1]) j += 1;
        s.open[s.opens] = .{ if (i == 0) 0 else share(t, edges[i], x0, x1), if (j + 1 == k) 1 else share(t, edges[j + 1], x0, x1) };
        s.opens += 1;
        i = j + 1;
    }
    return s;
}

pub fn find(name: []const u8) ?u8 {
    for (library, 0..) |t, i| if (std.mem.eql(u8, t.name, name)) return @intCast(i);
    return null;
}

/// A technique's velocity steps, in time with the beat, and its lengths:
/// 1 as written.
pub const speeds = [_]f32{ 0.25, 0.5, 0.75, 1, 1.5, 2, 3, 4 };
pub const lengths = [_]f32{ 0.25, 0.5, 0.75, 1, 1.5, 2 };

/// The eight a controller's pads play, as a DJ learns them (the page's
/// PAD_TECHNIQUES).
pub const pads = blk: {
    const names = [8][]const u8{ "baby", "forward", "backward", "chirp", "transformer", "flare", "crab", "scribble" };
    var a: [8]u8 = undefined;
    for (names, &a) |n, *x| x.* = find(n).?;
    break :blk a;
};

/// Most techniques a session strings together.
pub const max_session = 8;
/// No technique: a session's end.
/// Every technique a hand can hold on the pads, eight a page: those eight
/// first, then the rest, but those that end a track.
pub const pad_order = blk: {
    var n: usize = 0;
    for (library) |t| n += @intFromBool(!t.out);
    var a: [n]u8 = undefined;
    @memcpy(a[0..pads.len], &pads);
    var j = pads.len;
    for (library, 0..) |t, i| if (!t.out and std.mem.indexOfScalar(u8, &pads, i) == null) {
        a[j] = i;
        j += 1;
    };
    break :blk a;
};
pub const pad_pages: u8 = (pad_order.len + 7) / 8;

/// The technique on `slot` of the pads' `page`, if any.
pub fn onPad(page: u8, slot: u3) ?u8 {
    const i = @as(usize, page) * 8 + slot;
    return if (i < pad_order.len) pad_order[i] else null;
}

pub const none: u8 = 0xff;

pub const Session = [max_session]u8;

/// Beats a session takes.
pub fn length(s: *const Session) f64 {
    var n: f64 = 0;
    for (s) |i| {
        if (i == none) break;
        n += library[i].beats();
    }
    return n;
}

/// Technique `ids` repeated to take up `beats`, at least one, no more.
pub fn fill(ids: []const u8, beats: f64) Session {
    var s: Session = @splat(none);
    if (ids.len == 0) return s;
    var n: f64 = 0;
    var k: usize = 0;
    var i: usize = 0;
    while (k < max_session) : (i += 1) {
        const id = ids[i % ids.len];
        const b = library[id].beats();
        if (k > 0 and n + b > beats + 1e-6) break;
        s[k] = id;
        k += 1;
        n += b;
        if (n >= beats - 1e-6) break;
    }
    return s;
}

/// Technique and beats into it, `b` beats into session `s`; null past its end.
pub fn locate(s: *const Session, b: f64) ?struct { t: *const Technique, b: f64 } {
    var start: f64 = 0;
    for (s) |i| {
        if (i == none) break;
        const t = &library[i];
        const n = t.beats();
        if (b < start + n) return .{ .t = t, .b = @max(b - start, 0) };
        start += n;
    }
    return null;
}

/// Where session `s` has the record `b` beats in, and its speed: at rest
/// on its sound past its end, to be let go.
pub fn at(s: *const Session, b: f64, spb: f64) Point {
    const l = locate(s, b) orelse return .{ .pos = if (last(s)) |t| t.at(t.beats(), spb).pos else 0, .vel = 0 };
    return l.t.at(l.b, spb);
}

/// Whether session `s` has the fader open `b` beats in: open past its end.
pub fn open(s: *const Session, b: f64) bool {
    const l = locate(s, b) orelse return true;
    return l.t.isOpen(l.b);
}

fn last(s: *const Session) ?*const Technique {
    var t: ?*const Technique = null;
    for (s) |i| {
        if (i == none) break;
        t = &library[i];
    }
    return t;
}

fn bursts(comptime n: usize, comptime every: f32, comptime len: f32) [n][2]f32 {
    var a: [n][2]f32 = undefined;
    for (&a, 0..) |*x, i| x.* = .{ @as(f32, @floatFromInt(i)) * every, @as(f32, @floatFromInt(i)) * every + len };
    return a;
}

fn shift(comptime a: anytype, comptime by: f32) @TypeOf(a) {
    var r = a;
    for (&r) |*x| x.* = .{ x[0] + by, x[1] + by };
    return r;
}

/// Open over `beats`, but for a click of `len` centred on each of `clicks`.
fn gaps(comptime beats: f32, comptime clicks: []const f32, comptime len: f32) [clicks.len + 1][2]f32 {
    var a: [clicks.len + 1][2]f32 = undefined;
    var from: f32 = 0;
    for (clicks, 0..) |c, i| {
        a[i] = .{ from, c - len / 2 };
        from = c + len / 2;
    }
    a[clicks.len] = .{ from, beats };
    return a;
}

const testing = std.testing;

/// Sounds heard: each time the fader opens while the record moves.
fn onsets(t: *const Technique) usize {
    var n: usize = 0;
    var was = false;
    const steps = 4000;
    for (0..steps) |i| {
        const b = t.beats() * @as(f64, @floatFromInt(i)) / steps;
        const now = t.isOpen(b);
        if (now and !was) n += 1;
        was = now;
    }
    return n;
}

test "every technique but a spin out ends where it started, its moves joined" {
    for (&library) |*t| {
        const spb = 0.5;
        const end = t.at(t.beats(), spb);
        if (!t.out) try testing.expectApproxEqAbs(@as(f64, 0), end.pos, 1e-9);
        try testing.expectApproxEqAbs(@as(f64, 0), t.at(0, spb).pos, 1e-9);
        // No jump anywhere: the hand moves the record, it does not skip.
        var was = t.at(0, spb).pos;
        var b: f64 = 0;
        while (b < t.beats()) : (b += 1.0 / 512.0) {
            const p = t.at(b, spb).pos;
            try testing.expect(@abs(p - was) < 0.05);
            was = p;
        }
        for (t.open) |s| if (!(s[0] < s[1] and s[1] <= t.beats() + 1e-6)) {
            std.debug.print("{s}: {any}\n", .{ t.name, s });
            return error.TestUnexpectedResult;
        };
    }
}

test "a speed is how fast the place changes" {
    for (&library) |*t| {
        const spb = 0.48;
        var b: f64 = 0.01;
        while (b < t.beats() - 0.01) : (b += 0.037) {
            const h = 1e-6;
            const num = (t.at(b + h, spb).pos - t.at(b - h, spb).pos) / (2 * h);
            try testing.expectApproxEqAbs(num, t.at(b, spb).vel, 1e-3 * @max(1, @abs(num)));
        }
    }
}

test "flares click as named: a 2-click flare sounds three times each way" {
    try testing.expectEqual(@as(usize, 1), onsets(&library[find("baby").?]));
    try testing.expectEqual(@as(usize, 3), onsets(&library[find("flare").?]));
    // Three each way, the turn sounding: the orbit's six (Hansen 2002) less the turn's own.
    try testing.expectEqual(@as(usize, 5), onsets(&library[find("flare2").?]));
    try testing.expectEqual(@as(usize, 7), onsets(&library[find("flare3").?]));
    try testing.expectEqual(@as(usize, 5), onsets(&library[find("flare_delay").?]));
    try testing.expectEqual(@as(usize, 8), onsets(&library[find("transformer").?]));
    try testing.expectEqual(@as(usize, 8), onsets(&library[find("crab").?]));
    try testing.expectEqual(@as(usize, 5), onsets(&library[find("twiddle").?]));
    try testing.expectEqual(@as(usize, 2), onsets(&library[find("chirp").?]));
    try testing.expectEqual(@as(usize, 6), onsets(&library[find("short_autobahn").?]));
    try testing.expectEqual(@as(usize, 4), onsets(&library[find("swing_flare").?]));
}

test "the pads' pages hold every technique a hand holds, once" {
    var seen: [library.len]bool = @splat(false);
    for (0..pad_pages) |p| for (0..8) |slot| if (onPad(@intCast(p), @intCast(slot))) |t| {
        try testing.expect(!seen[t] and !library[t].out);
        seen[t] = true;
    };
    for (library, seen) |t, s| try testing.expect(s == !t.out);
    try testing.expectEqual(pads[0], onPad(0, 0).?);
    try testing.expectEqual(@as(?u8, null), onPad(pad_pages, 0));
}

test "a session takes the beats asked, whole techniques, and says where it is" {
    const ids = [_]u8{ find("baby").?, find("flare2").? };
    const s = fill(&ids, 4);
    try testing.expectEqual(@as(f64, 4), length(&s));
    try testing.expectEqual(find("baby").?, s[0]);
    try testing.expectEqual(find("flare2").?, s[1]);
    try testing.expectEqual(find("baby").?, s[2]);
    try testing.expectEqual(none, s[3]);
    const l = locate(&s, 1.5).?;
    try testing.expectEqualStrings("flare2", l.t.name);
    try testing.expectApproxEqAbs(@as(f64, 0.5), l.b, 1e-9);
    try testing.expect(locate(&s, 4) == null);
    // Too short for one: that one alone.
    try testing.expectEqual(@as(f64, 2), length(&fill(&.{find("flare2").?}, 1)));
}

test "a hand's fader, read off the scores: where the score has the record when its fader moves" {
    const chirp = &hands[find("chirp").?];
    try testing.expectEqual(@as(u8, 2), chirp.n);
    try testing.expectEqual(@as(f32, 1), chirp.strokes[0].len);
    try testing.expectEqual(@as(f32, -1), chirp.strokes[1].len);
    // Shut over the turn: past 0.71 of the push, until 0.29 of the pull.
    try testing.expectEqual(@as(u8, 1), chirp.strokes[0].opens);
    try testing.expectApproxEqAbs(@as(f32, 0.713), chirp.strokes[0].open[0][1], 0.01);
    try testing.expectApproxEqAbs(@as(f32, 0.287), chirp.strokes[1].open[0][0], 0.01);
    // A flare: open all along, a click shut midway each way.
    const flare = &hands[find("flare").?];
    for (flare.strokes[0..flare.n]) |st| {
        try testing.expect(st.isOpen(0) and st.isOpen(0.99));
        try testing.expectEqual(@as(u8, 1), st.n_marks);
        try testing.expect(!st.marks[0].open and st.marks[0].at > 0.35 and st.marks[0].at < 0.5);
    }
    // A stab: open on the push to 0.65, shut all the way back.
    const stab = &hands[find("stab").?];
    try testing.expectApproxEqAbs(@as(f32, 0.655), stab.strokes[0].open[0][1], 0.01);
    try testing.expectEqual(@as(u8, 0), stab.strokes[1].opens);
    // A boomerang: six strokes, two taps open where the fader is shut.
    const boom = &hands[find("boomerang").?];
    try testing.expectEqual(@as(u8, 6), boom.n);
    var taps: usize = 0;
    for (boom.strokes[0..boom.n]) |st| for (st.marks[0..st.n_marks]) |m| {
        taps += @intFromBool(m.open);
    };
    try testing.expectEqual(@as(usize, 2), taps);
    // A crab: four taps at the start of each stroke.
    const crab = &hands[find("crab").?];
    for (crab.strokes[0..crab.n]) |st| try testing.expectEqual(@as(u8, 4), st.n_marks);
    try testing.expect(hands[find("transformer").?].beat);
    try testing.expectEqual(@as(f32, 20), hands[find("scribble").?].hz);
    // Every technique a hand holds goes both ways, a stroke each to follow it.
    for (&library, &hands) |*t, *h| if (!t.out) {
        try testing.expect(h.n >= 2);
        try testing.expect(h.strokes[h.next(0, 1)].len > 0 and h.strokes[h.next(0, -1)].len < 0);
    };
}
