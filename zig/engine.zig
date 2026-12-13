//! The engine: two decks, mixer parameters, meters, and the realtime render.
//!
//! - Seek, load and play go through a command queue and the audio thread owns
//!   the playhead, so a seek or load that lands mid-block is never dropped.
//! - A replaced track is handed back to the control side to be freed; the
//!   audio thread never frees memory.
//!
//! Continuous controls (gain, EQ, pitch...) stay plain atomics: last write wins.

const std = @import("std");
const mixer = @import("mixer.zig");
const Ring = @import("ring.zig").Ring;
const resample = @import("resample.zig");
const interp = @import("interp.zig");
const stretch = @import("stretch.zig");
const sync = @import("sync.zig");
const effects = @import("fx.zig");
const plan = @import("plan.zig");
const scratch = @import("scratch.zig");
const record = @import("record.zig");
const analysis = @import("analysis.zig");
const Analysis = analysis.Analysis;
const Allocator = std.mem.Allocator;
const F32 = std.atomic.Value(f32);
const V4 = mixer.V4;

pub const fp_shift = 32;
pub const fp_one: u64 = 1 << fp_shift;

pub const eq_low = 0;
pub const eq_mid = 1;
pub const eq_high = 2;

const no_grid: sync.Grid = .{};

/// A decoded track: interleaved stereo f32 at the engine rate.
pub const Track = struct {
    samples: []f32,
    frames: u64,
    sample_rate: u32,
    name: []u8,
    analysis: Analysis,
    /// The analysed beats at `sample_rate`.
    grid: sync.Grid = .{},
    marks: Marks = .{},
    /// marks.trackId of its file, which its marks are saved under; 0 while
    /// a track streams in, until it is all decoded.
    id: u64 = 0,
    /// `samples` are from `std.heap.page_allocator`: zeros as mapped, for a
    /// track played while it streams in.
    paged: bool = false,
    /// Whether `analysis` and `grid` are in. A track streaming in gets them
    /// once, under `Engine.lock`; the audio side reads them only after.
    analysed: std.atomic.Value(bool) = .init(true),
    /// Set by whoever made it to know it again: a freed Track's address
    /// comes back.
    serial: u64 = 0,
    /// Times `rerate` made `samples` over.
    remade: u32 = 0,
    /// Set under `Engine.lock` when the host starts filling them; dropped by
    /// `rerate` while still filling.
    stems: std.atomic.Value(?*Stems) = .init(null),

    pub fn destroy(t: *Track, gpa: Allocator) void {
        if (t.stems.load(.monotonic)) |st| st.destroy(gpa);
        t.freeSamples(gpa);
        gpa.free(t.name);
        t.analysis.deinit(gpa);
        t.grid.deinit(gpa);
        gpa.destroy(t);
    }

    fn freeSamples(t: *Track, gpa: Allocator) void {
        if (t.paged) std.heap.page_allocator.free(t.samples) else gpa.free(t.samples);
    }

    /// Its beats, none until analysed: for the audio side.
    pub fn beatGrid(t: *const Track) *const sync.Grid {
        return if (t.analysed.load(.acquire)) &t.grid else &no_grid;
    }

    /// Its tempo, 0 until analysed: for the audio side.
    pub fn bpm(t: *const Track) f64 {
        return if (t.analysed.load(.acquire)) t.analysis.bpm else 0;
    }

    pub fn durationSecs(t: *const Track) f32 {
        return @as(f32, @floatFromInt(t.frames)) / @as(f32, @floatFromInt(t.sample_rate));
    }

    pub const Bar = struct {
        /// Beats since the bar's first.
        at: f64,
        /// Its beats.
        len: f64,
    };

    /// Where grid beat `beat` is in its bar: counted from the DJ's bar 1s
    /// when there are any, else as analysed with bar 1 moved by
    /// `Marks.bar_shift`; null without bars.
    pub fn inBar(t: *const Track, beat: f64) ?Bar {
        if (!t.analysed.load(.acquire)) return null;
        if (t.barOne(beat)) |one| {
            const m: f64 = @floatFromInt(t.analysis.meter);
            return .{ .at = @mod(beat - one, m), .len = m };
        }
        const d = t.analysis.downbeats;
        if (d.len < 2) return null;
        const b = beat - @as(f64, @floatFromInt(t.marks.bar_shift.load(.monotonic)));
        // The last bar starting at or before b, else the first.
        var lo: usize = 0;
        var hi: usize = d.len;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (@as(f64, @floatFromInt(d[mid])) <= b) lo = mid + 1 else hi = mid;
        }
        const i = std.math.clamp(lo, 1, d.len - 1) - 1;
        const len: f64 = @floatFromInt(d[i + 1] - d[i]);
        return .{ .at = @mod(b - @as(f64, @floatFromInt(d[i])), len), .len = len };
    }

    /// The DJ's bar 1 that counts the bar of grid beat `beat`, as a grid
    /// beat: the last at or before it, else the first.
    pub fn barOne(t: *const Track, beat: f64) ?f64 {
        const slot = t.barOneSlot(beat) orelse return null;
        return t.barOneBeat(slot);
    }

    fn barOneSlot(t: *const Track, beat: f64) ?usize {
        var last: ?usize = null;
        var first: ?usize = null;
        var bs: [bar_ones]f64 = undefined;
        for (0..bar_ones) |i| {
            const b = t.barOneBeat(i) orelse continue;
            bs[i] = b;
            if (b <= beat + 1e-6 and (last == null or b > bs[last.?])) last = i;
            if (first == null or b < bs[first.?]) first = i;
        }
        return last orelse first;
    }

    pub fn barOneBeat(t: *const Track, slot: usize) ?f64 {
        const v = t.marks.bar_one[slot].load(.monotonic);
        const g = t.beatGrid();
        if (v == unset or !g.ok()) return null;
        return @round(g.at(frameOf(v)));
    }

    /// Makes grid beat `beat` a bar 1, in place of any less than a bar from
    /// it (the nearest when all are taken); or, `on` false, drops the one
    /// there.
    pub fn setBarOne(t: *Track, beat: f64, on: bool) void {
        if (!t.beatGrid().ok()) return;
        const b = @round(beat);
        const near: f64 = if (on) @floatFromInt(t.analysis.meter) else 0.5;
        var free: ?usize = null;
        var nearest: usize = 0;
        var dist = std.math.inf(f64);
        for (0..bar_ones) |i| {
            const x = t.barOneBeat(i) orelse {
                free = free orelse i;
                continue;
            };
            if (@abs(x - b) < near) {
                t.marks.bar_one[i].store(unset, .monotonic);
                free = free orelse i;
            } else if (@abs(x - b) < dist) {
                dist = @abs(x - b);
                nearest = i;
            }
        }
        if (on) t.marks.bar_one[free orelse nearest].store(fixed(t.grid.frameAt(b)), .monotonic);
    }
};

/// Drums, bass and vocals split from a track, as long as it and at its rate;
/// the rest of it is everything else. Stems still being split come in
/// blocks, and are mixed only where every block read is in.
pub const Stems = struct {
    parts: [3]Pcm16,
    /// A bit per `block` frames, set once they are in; empty when complete.
    ready: []std.atomic.Value(u64) = &.{},
    complete: std.atomic.Value(bool) = .init(true),
    /// How loud each stem is, the rest included, as blocks come in
    /// (`measure`); empty for stems made whole.
    wave: analysis.StemWave = .{},

    pub const block = 4096;

    /// Stems `frames` long with none of their blocks in (nor zeroed), at
    /// `rate` frames a second.
    pub fn incomplete(gpa: Allocator, n: usize, unit: f32, rate: u32) !*Stems {
        const st = try gpa.create(Stems);
        errdefer gpa.destroy(st);
        st.* = .{ .parts = undefined, .complete = .init(false) };
        var made: usize = 0;
        errdefer for (st.parts[0..made]) |x| gpa.free(x.samples);
        for (&st.parts) |*x| {
            x.* = .{ .samples = try gpa.alloc(i16, 2 * n), .unit = unit };
            made += 1;
        }
        st.ready = try gpa.alloc(std.atomic.Value(u64), (blocks(n) + 63) / 64);
        errdefer gpa.free(st.ready);
        @memset(st.ready, .init(0));
        st.wave = try .init(gpa, @as(f32, @floatFromInt(rate)) / analysis.envelope_hop, (n + analysis.envelope_hop - 1) / analysis.envelope_hop);
        return st;
    }

    pub fn destroy(st: *Stems, gpa: Allocator) void {
        for (st.parts) |x| gpa.free(x.samples);
        gpa.free(st.ready);
        st.wave.deinit(gpa);
        gpa.destroy(st);
    }

    /// Block `k`'s points of `wave`, its stems in, the rest being what they
    /// leave of `track` (interleaved stereo, as long).
    pub fn measure(st: *Stems, track: []const f32, k: usize) void {
        const hop = analysis.envelope_hop;
        const n = st.len();
        var j = k * block / hop;
        while (j * hop < @min((k + 1) * block, n)) : (j += 1) {
            const a = j * hop;
            const b = @min(a + hop, n);
            var sq: [4]f32 = @splat(0);
            for (a..b) |f| {
                var rest = 0.5 * (track[2 * f] + track[2 * f + 1]);
                for (st.parts, 0..) |p, s| {
                    const v = 0.5 * p.unit * @as(f32, @floatFromInt(@as(i32, p.samples[2 * f]) + p.samples[2 * f + 1]));
                    sq[s] += v * v;
                    rest -= v;
                }
                sq[3] += rest * rest;
            }
            // RMS as the amplitude of a sine, as the analysis' bands.
            for (sq, 0..) |q, s| st.wave.part(s)[j] = analysis.level(@sqrt(2 * q / @as(f32, @floatFromInt(b - a))));
        }
    }

    pub fn len(st: *const Stems) usize {
        return st.parts[0].samples.len / 2;
    }

    pub fn blocks(n: usize) usize {
        return (n + block - 1) / block;
    }

    pub fn has(st: *const Stems, k: usize) bool {
        return st.ready[k / 64].load(.acquire) & (@as(u64, 1) << @intCast(k % 64)) != 0;
    }

    /// Block `k` is in: its samples are written.
    pub fn put(st: *Stems, k: usize) void {
        _ = st.ready[k / 64].fetchOr(@as(u64, 1) << @intCast(k % 64), .release);
    }

    /// Every block is in.
    pub fn finish(st: *Stems) void {
        st.complete.store(true, .release);
    }

    /// Whether frames [from, to) are all in.
    pub fn covers(st: *const Stems, from: u64, to: u64) bool {
        if (st.complete.load(.acquire)) return true;
        const n = st.len();
        for (@min(from, n) / block..blocks(@min(to, n))) |k| if (!st.has(k)) return false;
        return true;
    }
};

/// Samples at 16 bits, each worth `unit`: half the memory of floats. Stems
/// are cached at 16 bits, and only heard when one is turned.
pub const Pcm16 = struct {
    samples: []i16,
    unit: f32,
};

/// `x` at 16 bits, scaled to its loudest sample.
pub fn quantize(gpa: Allocator, x: []const f32) !Pcm16 {
    var peak: f32 = 0;
    for (x) |v| peak = @max(peak, @abs(v));
    const unit = @max(peak, 1e-9) / 32767;
    const q = try gpa.alloc(i16, x.len);
    for (q, x) |*o, v| o.* = @intFromFloat(std.math.clamp(@round(v / unit), -32767, 32767));
    return .{ .samples = q, .unit = unit };
}

pub fn dequantize(gpa: Allocator, x: Pcm16) ![]f32 {
    const y = try gpa.alloc(f32, x.samples.len);
    for (y, x.samples) |*o, v| o.* = @as(f32, @floatFromInt(v)) * x.unit;
    return y;
}

/// Stereo `x` at rate `to` instead of `from`, made `len` samples long.
pub fn resampleStem(gpa: Allocator, io: std.Io, x: Pcm16, from: u32, to: u32, len: usize) !Pcm16 {
    const y = try dequantize(gpa, x);
    defer gpa.free(y);
    const z = try resample.resampleStereo(gpa, io, y, from, to);
    defer gpa.free(z);
    const q = try quantize(gpa, z);
    return .{ .samples = fitted(gpa, q.samples, len) catch |err| {
        gpa.free(q.samples);
        return err;
    }, .unit = q.unit };
}

pub const Stem = enum { drums, bass, vocals, other };
pub const StemPreset = enum { all, acapella, instrumental, beat };
/// Each preset's levels, in `Stem` order.
const stem_presets: std.enums.EnumArray(StemPreset, [4]f32) = .init(.{
    .all = .{ 1, 1, 1, 1 },
    .acapella = .{ 0, 0, 1, 0 },
    .instrumental = .{ 1, 1, 0, 1 },
    .beat = .{ 1, 1, 0, 0 },
});

const throw_asked: u8 = 0x10;

/// A bit per stem at least half on.
fn stemBits(v: [4]f32) u8 {
    var b: u8 = 0;
    for (v, 0..) |x, i| if (x > 0.5) {
        b |= @as(u8, 1) << @intCast(i);
    };
    return b;
}

/// A preset's echo: as loud again each repeat, until this quiet.
const throw_fb = 0.6;
const throw_floor = 0.01;
/// Each repeat fades in and out over this.
const throw_edge_secs = 0.005;

pub const hot_cues = 8;
pub const bar_ones = 8;
/// A mark that is not set.
pub const unset = std.math.maxInt(u64);

/// A track's cue points and loop, in fixed-point frames like a playhead. The
/// audio thread writes them while the track is loaded; read them under
/// `Engine.lock`.
pub const Marks = struct {
    cue: std.atomic.Value(u64) = .init(0),
    hot: [hot_cues]std.atomic.Value(u64) = @splat(.init(unset)),
    loop_in: std.atomic.Value(u64) = .init(unset),
    loop_out: std.atomic.Value(u64) = .init(unset),
    looping: std.atomic.Value(bool) = .init(false),
    /// Beats bar 1 is moved later than where the analysis put it, for the
    /// tracks it got wrong (mostly half a bar). Kept modulo 12, so a shift of
    /// -1 is a beat earlier in bars of 2, 3, 4 or 6.
    bar_shift: std.atomic.Value(u8) = .init(0),
    /// Where the DJ heard bar 1, for tracks whose bars are wrong in places:
    /// from each, bars of the track's meter up to the next, the first also
    /// back to the start (`Track.inBar`).
    bar_one: [bar_ones]std.atomic.Value(u64) = @splat(.init(unset)),

    fn rescale(m: *Marks, ratio: f64) void {
        for ([_]*std.atomic.Value(u64){ &m.cue, &m.loop_in, &m.loop_out }) |x| rescaleMark(x, ratio);
        for (&m.hot) |*x| rescaleMark(x, ratio);
        for (&m.bar_one) |*x| rescaleMark(x, ratio);
    }

    fn rescaleMark(x: *std.atomic.Value(u64), ratio: f64) void {
        const v = x.load(.monotonic);
        if (v != unset) x.store(fixed(frameOf(v) * ratio), .monotonic);
    }
};

/// Peak since last read. One writer (audio), one reader (control).
pub const Meter = struct {
    bits: std.atomic.Value(u32) = .init(0),

    pub fn bump(self: *Meter, peak: f32) void {
        if (peak > @as(f32, @bitCast(self.bits.load(.monotonic)))) self.bits.store(@bitCast(peak), .monotonic);
    }

    pub fn take(self: *Meter) f32 {
        return @bitCast(self.bits.swap(0, .monotonic));
    }
};

pub const Deck = struct {
    // Written by control, read by audio
    gain: F32 = .init(0.8),
    trim: F32 = .init(1.0),
    /// By the DJ since its track was loaded: a load's level leaves it.
    trim_moved: std.atomic.Value(bool) = .init(false),
    pitch: F32 = .init(0.0),
    keylock: std.atomic.Value(bool) = .init(false),
    /// Follow the other deck's tempo and beats. While it does, the audio
    /// thread writes the rate it plays at into `pitch`.
    sync: std.atomic.Value(bool) = .init(false),
    eq: [3]F32 = @splat(.init(1.0)),
    /// -1 to 1: low-pass below 0, high-pass above.
    filter: F32 = .init(0.0),
    fx: [effects.kinds]FxCtl = fx_defaults,
    /// The scratch technique held for the deck, as scratch.library numbers
    /// them; `scratch.none`: none.
    scratch: std.atomic.Value(u8) = .init(scratch.none),
    /// How fast the technique's strokes go, and how far each takes the
    /// record: 1 as written.
    scr_speed: F32 = .init(1),
    scr_length: F32 = .init(1),
    /// Each stem's level, 0 to 1, once the track has stems.
    stems: [4]F32 = @splat(.init(1.0)),
    /// A preset's press echoes out the stems it turns off; off, they cut.
    stem_echo: std.atomic.Value(bool) = .init(true),
    /// The stems a preset just set, to echo out of: `throw_asked` and a bit
    /// per stem on; 0 for none. The audio thread takes it.
    stem_throw: std.atomic.Value(u8) = .init(0),
    /// While on, the deck plays where its record turns, not at `pitch`;
    /// `playing` then only says whether the record's motor should turn.
    vinyl: Vinyl = .{},
    // Published by audio
    playing: std.atomic.Value(bool) = .init(false),
    playhead: std.atomic.Value(u64) = .init(0),
    /// How fast the playhead moved over the last callback, for a display to
    /// move it on between reads.
    rate: F32 = .init(0),
    /// Frames before the track's start (< 0) or past its end where a record
    /// has taken the deck (Proc.over).
    outside: F32 = .init(0),
    /// The grid beat a jump waits for the next bar to land on; NaN when none.
    jump_to: F32 = .init(std.math.nan(f32)),

    pub fn setGain(d: *Deck, g: f32) void {
        d.gain.store(mixer.clamp(g, 0, 1), .monotonic);
    }
    pub fn setTrim(d: *Deck, t: f32) void {
        d.trim.store(mixer.clamp(t, 0, 2), .monotonic);
        d.trim_moved.store(true, .monotonic);
    }
    pub fn setPitch(d: *Deck, p: f32) void {
        d.pitch.store(mixer.clamp(p, -0.5, 0.5), .monotonic);
    }
    pub fn setEq(d: *Deck, band: usize, v: f32) void {
        if (band < 3) d.eq[band].store(mixer.clamp(v, 0, 2), .monotonic);
    }
    pub fn setFilter(d: *Deck, v: f32) void {
        d.filter.store(mixer.clamp(v, -1, 1), .monotonic);
    }
    pub fn setStem(d: *Deck, stem: Stem, v: f32) void {
        d.stems[@intFromEnum(stem)].store(bounded(v, 0, 1), .monotonic);
    }
    pub fn toggleStem(d: *Deck, stem: Stem) void {
        d.setStem(stem, if (d.stems[@intFromEnum(stem)].load(.monotonic) > 0.5) 0 else 1);
    }
    /// The preset the stems' levels make, if one.
    pub fn stemPreset(d: *const Deck) ?StemPreset {
        for (std.enums.values(StemPreset)) |p| {
            const want = stem_presets.get(p);
            const same = for (0..4) |i| {
                if ((d.stems[i].load(.monotonic) > 0.5) != (want[i] > 0.5)) break false;
            } else true;
            if (same) return p;
        }
        return null;
    }
    /// `p`, or all the stems back when it is already so.
    pub fn toggleStemPreset(d: *Deck, p: StemPreset) void {
        const to = stem_presets.get(if (d.stemPreset() == p) .all else p);
        for (0..4) |i| d.stems[i].store(to[i], .monotonic);
        d.stem_throw.store(if (d.stem_echo.load(.monotonic)) throw_asked | stemBits(to) else 0, .release);
    }
    /// The scratch technique's velocity and length, within their steps';
    /// leaves what is null as it is.
    pub fn setScratchFeel(d: *Deck, speed: ?f32, length: ?f32) void {
        if (speed) |v| d.scr_speed.store(bounded(v, scratch.speeds[0], scratch.speeds[scratch.speeds.len - 1]), .monotonic);
        if (length) |v| d.scr_length.store(bounded(v, scratch.lengths[0], scratch.lengths[scratch.lengths.len - 1]), .monotonic);
    }
    /// Leaves what is null as it is.
    pub fn setFx(d: *Deck, kind: effects.Kind, on: ?bool, amount: ?f32, beats: ?f32) void {
        const k = @intFromEnum(kind);
        const c = &d.fx[k];
        if (amount) |v| c.amount.store(bounded(v, 0, 1), .monotonic);
        if (beats) |v| c.beats.store(bounded(v, effects.beats_min[k], effects.beats_max[k]), .monotonic);
        if (on) |v| c.on.store(v, .monotonic);
    }
    pub fn frame(d: *const Deck) u64 {
        return d.playhead.load(.monotonic) >> fp_shift;
    }
};

/// Where a deck's record is: written by whoever reads the platter, about
/// once a millisecond, and read by the render. A seqlock: one writer.
pub const Vinyl = struct {
    on: std.atomic.Value(bool) = .init(false),
    seq: std.atomic.Value(u32) = .init(0),
    words: [5]std.atomic.Value(u64) = @splat(.init(0)),

    pub const State = struct {
        /// Seconds of track the record has turned, at `at`.
        pos: f64,
        /// Seconds of track per second.
        rate: f64,
        /// Host time in ns (Io.Clock.awake) of the last step.
        at: i64,
        /// Seconds of track per step of the sensor.
        step: f64,
        /// When the motor turns the record at its speed: that rate. The deck
        /// then plays at it and follows the record loosely, not its wobble.
        steady: f64 = 0,
    };

    pub fn set(v: *Vinyl, s: State) void {
        const q = v.seq.fetchAdd(1, .acquire);
        const w = [5]u64{ @bitCast(s.pos), @bitCast(s.rate), @bitCast(s.at), @bitCast(s.step), @bitCast(s.steady) };
        for (&v.words, w) |*a, x| a.store(x, .monotonic);
        v.seq.store(q +% 2, .release);
    }

    /// Null if the writer kept it busy.
    pub fn get(v: *const Vinyl) ?State {
        for (0..8) |_| {
            const q = v.seq.load(.acquire);
            if (q & 1 != 0) continue;
            var w: [5]u64 = undefined;
            for (&w, &v.words) |*x, *a| x.* = a.load(.acquire);
            if (v.seq.load(.monotonic) != q) continue;
            return .{ .pos = @bitCast(w[0]), .rate = @bitCast(w[1]), .at = @bitCast(w[2]), .step = @bitCast(w[3]), .steady = @bitCast(w[4]) };
        }
        return null;
    }
};

pub const FxCtl = struct {
    on: std.atomic.Value(bool) = .init(false),
    amount: F32,
    beats: F32,
};

const fx_defaults = blk: {
    var a: [effects.kinds]FxCtl = undefined;
    for (&a, effects.defaults) |*c, d| c.* = .{ .amount = .init(d.amount), .beats = .init(d.beats) };
    break :blk a;
};

/// `x` cut or padded with silence to `len` samples.
pub fn fitted(gpa: Allocator, x: anytype, len: usize) !@TypeOf(x) {
    if (x.len == len) return x;
    const y = try gpa.realloc(x, len);
    if (len > x.len) @memset(y[x.len..], 0);
    return y;
}

/// Within `lo` and `hi`; NaN to `lo`.
fn bounded(v: f32, lo: f32, hi: f32) f32 {
    return if (v >= lo) @min(v, hi) else lo;
}

pub const Cmd = union(enum) {
    load: struct { deck: u1, track: ?*Track },
    seek: struct { deck: u1, frame: u64 },
    play: struct { deck: u1, on: bool },
    double: u1,
    handover: struct { to: u1, beats: f32 },
    cue: struct { deck: u1, down: bool },
    hot_cue: struct { deck: u1, slot: u3, clear: bool },
    loop: struct { deck: u1, beats: f32 },
    loop_scale: struct { deck: u1, by: f32 },
    loop_in: u1,
    loop_out: u1,
    reloop: u1,
    bar_shift: struct { deck: u1, by: i8 },
    bar_one: struct { deck: u1, beat: f64, on: bool },
    bar_jump: struct { deck: u1, to: ?f64, now: bool },
    plan: plan.Plan,
    plan_cancel,
    /// How far into the plan, 0 to 1, by hand; < 0: on by its beats from there.
    plan_ride: f32,
    /// The cue point of a track streaming in moved from `from` to `to`: the
    /// deck goes along if it holds the track, stopped at `from`.
    recue: struct { deck: u1, track: *Track, from: u64, to: u64 },
};

pub const Engine = struct {
    gpa: Allocator,
    io: std.Io,
    decks: [2]Deck = .{ .{}, .{} },
    xfade: F32 = .init(0.5),
    master: F32 = .init(0.9),
    meters: [3]Meter = .{ .{}, .{}, .{} }, // deck a, deck b, master
    sample_rate: std.atomic.Value(u32) = .init(0),
    /// Cue points and loops snap to the beats, and jumps keep the beat.
    quantize: std.atomic.Value(bool) = .init(true),
    /// Each deck on its own pair of outputs (1-2 and 3-4) as it plays,
    /// for a mixer in hardware: no EQ, faders or master here.
    split: std.atomic.Value(bool) = .init(false),
    /// The master, for a recording (record.zig): none with `split`.
    rec: record.Tap = .{},
    /// Hot cues jump to the cue itself, not to the point near it that keeps
    /// the beat: a controller's pads, tapped for stutters.
    exact_cues: std.atomic.Value(bool) = .init(false),

    /// Guards `loaded`, the producer end of `cmds` and the consumer end of
    /// `retired`. Hold it while reading a loaded track's fields: once
    /// replaced, a track is freed under this lock.
    lock: std.Io.Mutex = .init,
    /// What each deck holds, as seen from the control side.
    loaded: [2]?*Track = .{ null, null },
    cmds: Ring(Cmd, 256) = .{},
    retired: Ring(*Track, 256) = .{},
    /// The plan last sent, under `lock`; what became of it is published
    /// below.
    plan_sent: ?plan.Plan = null,
    shape_i: u2 = 0,
    /// Published by audio: the plan's state, how far into it the outgoing
    /// deck is (beats; < 0 while armed), and the controls taken back from
    /// it (bit 16 × deck + control).
    plan_state: std.atomic.Value(PlanState) = .init(.idle),
    plan_beat: F32 = .init(0),
    plan_taken: std.atomic.Value(u32) = .init(0),
    /// The outgoing deck's beat it starts on (NaN until known), and its
    /// kind as it runs (a stems plan may blend).
    plan_at: F32 = .init(std.math.nan(f32)),
    plan_kind: std.atomic.Value(plan.Kind) = .init(.cut),
    /// A load levels its track (`loadLevel`); an armed mix matches the
    /// incoming track to the outgoing one: its trim to its loudness, its
    /// EQ to its tone while both sound. Not split.
    level_match: std.atomic.Value(bool) = .init(true),
    /// The master's peak before its soft clip over the last `hot_secs`.
    master_hot: F32 = .init(0),
    /// The running plan's match, dB: the incoming trim, then its lows, mids
    /// and highs; NaN without one.
    plan_match: [4]F32 = @splat(.init(std.math.nan(f32))),
    /// Where the DJ's hand has the plan, 0 to 1; NaN while its beats run it.
    plan_ride: F32 = .init(std.math.nan(f32)),
    // Large: last, out of the way of the rest.
    /// Where the plans sent hold their custom shapes, in turn, under `lock`;
    /// and the one running, the audio thread's.
    shapes: [4]plan.Shape = undefined,
    shape_run: plan.Shape = .{},

    pub fn init(gpa: Allocator, io: std.Io) Engine {
        return .{ .gpa = gpa, .io = io };
    }

    /// Frees every track. Call once the audio thread has stopped.
    pub fn deinit(e: *Engine, proc: *Proc) void {
        proc.apply(e);
        e.collectLocked();
        for (&proc.tracks) |*t| if (t.*) |tr| {
            tr.destroy(e.gpa);
            t.* = null;
        };
        e.loaded = .{ null, null };
        e.gpa.free(e.rec.buf);
        e.rec.buf = &.{};
    }

    fn sendLocked(e: *Engine, cmd: Cmd) void {
        e.collectLocked();
        // The ring outsizes any burst the control plane makes; spinning keeps
        // the command rather than drop it if the audio thread is stalled.
        while (!e.cmds.push(cmd)) std.atomic.spinLoopHint();
    }

    fn collectLocked(e: *Engine) void {
        while (e.retired.pop()) |t| t.destroy(e.gpa);
    }

    /// Free the tracks the audio thread has let go of.
    pub fn collect(e: *Engine) void {
        e.lock.lockUncancelable(e.io);
        defer e.lock.unlock(e.io);
        e.collectLocked();
    }

    /// Empties `deck`, which stops.
    pub fn unload(e: *Engine, deck: u1) void {
        e.lock.lockUncancelable(e.io);
        defer e.lock.unlock(e.io);
        e.loaded[deck] = null;
        e.sendLocked(.{ .load = .{ .deck = deck, .track = null } });
    }

    /// Takes ownership of `track` unless it was built for another rate than
    /// the engine's: the output may have switched device while it was built.
    pub fn load(e: *Engine, deck: u1, track: *Track) error{SampleRateChanged}!void {
        e.lock.lockUncancelable(e.io);
        defer e.lock.unlock(e.io);
        if (track.sample_rate != e.sample_rate.load(.monotonic)) return error.SampleRateChanged;
        e.loaded[deck] = track;
        e.sendLocked(.{ .load = .{ .deck = deck, .track = track } });
    }

    /// With the lock held: track `t`'s cue point moved from `from` to `to`
    /// (both fixed-point) while it streamed in.
    pub fn recueLocked(e: *Engine, deck: u1, t: *Track, from: u64, to: u64) void {
        if (e.loaded[deck] != t or from == to) return;
        e.sendLocked(.{ .recue = .{ .deck = deck, .track = t, .from = from, .to = to } });
    }

    pub fn play(e: *Engine, deck: u1, on: bool) void {
        e.lock.lockUncancelable(e.io);
        defer e.lock.unlock(e.io);
        e.sendLocked(.{ .play = .{ .deck = deck, .on = on } });
    }

    pub fn seekSecs(e: *Engine, deck: u1, secs: f32) void {
        e.lock.lockUncancelable(e.io);
        defer e.lock.unlock(e.io);
        const t = e.loaded[deck] orelse return;
        const f: u64 = @intFromFloat(@max(secs, 0) * @as(f32, @floatFromInt(t.sample_rate)));
        e.sendLocked(.{ .seek = .{ .deck = deck, .frame = @min(f, t.frames) } });
    }

    /// Deck `deck` follows the other one, which stops following.
    pub fn setSync(e: *Engine, deck: u1, on: bool) void {
        if (on) e.decks[1 - deck].sync.store(false, .monotonic);
        e.decks[deck].sync.store(on, .monotonic);
    }

    /// Glides the tempo from the leader's to that of `to`, its follower, over
    /// `beats` of the leader's, both decks staying locked; then `to` plays at
    /// its own tempo and leads. Ignored unless `to` follows and both play.
    pub fn handover(e: *Engine, to: u1, beats: f32) void {
        e.lock.lockUncancelable(e.io);
        defer e.lock.unlock(e.io);
        e.sendLocked(.{ .handover = .{ .to = to, .beats = @max(beats, 1) } });
    }

    /// Arms `p`: the incoming deck, cued at its entry, starts on the bar and
    /// the plan runs (plan.zig). Replaces a plan armed, not one running.
    pub fn startPlan(e: *Engine, p: plan.Plan) void {
        e.lock.lockUncancelable(e.io);
        defer e.lock.unlock(e.io);
        var q = p;
        if (p.kind == .custom or p.kind == .scratch) {
            e.shape_i +%= 1;
            e.shapes[e.shape_i] = p.shape.*;
            q.shape = &e.shapes[e.shape_i];
        }
        e.plan_sent = q;
        e.sendLocked(.{ .plan = q });
    }

    /// Drops the plan armed, or stops the one running: every control stays
    /// where it is, and is the DJ's.
    pub fn cancelPlan(e: *Engine) void {
        e.send(.plan_cancel);
    }

    /// Takes a blend, stems or custom plan `x` (0 to 1) of the way through
    /// by hand, a fader's worth: armed, it starts on the outgoing deck's
    /// next bar; the controls and the tempo go where the plan has them there;
    /// at 1 it is done. Null lets its beats run it on from where it is.
    pub fn ridePlan(e: *Engine, x: ?f32) void {
        e.send(.{ .plan_ride = if (x) |v| std.math.clamp(v, 0, 1) else -1 });
    }

    /// The cue button pressed (`down`) or released. Playing, it goes back to
    /// the cue point and stops; stopped elsewhere, the cue point moves there;
    /// stopped on it, the deck plays while the button is held.
    pub fn cue(e: *Engine, deck: u1, down: bool) void {
        e.send(.{ .cue = .{ .deck = deck, .down = down } });
    }

    /// Instant double: deck `deck`, holding the other's track, goes on from
    /// where that one is, playing if it plays.
    pub fn double(e: *Engine, deck: u1) void {
        e.send(.{ .double = deck });
    }

    /// Plays from hot cue `slot`, or sets it here if it is empty.
    pub fn hotCue(e: *Engine, deck: u1, slot: u3, clear: bool) void {
        e.send(.{ .hot_cue = .{ .deck = deck, .slot = slot, .clear = clear } });
    }

    /// Playing, the deck goes on from grid beat `to` once it reaches its next
    /// beat, as far past `to` as that beat is into its bar, or `now` from `to`
    /// itself, as the Rane's hot cues do; stopped, it is cued there. Null
    /// drops the jump waiting.
    pub fn barJump(e: *Engine, deck: u1, to: ?f64, now: bool) void {
        e.send(.{ .bar_jump = .{ .deck = deck, .to = to, .now = now } });
    }

    /// Loops `beats` from the beat (or part of one) just played; resizes a
    /// loop that is on, or ends it when it is that long already.
    pub fn loop(e: *Engine, deck: u1, beats: f32) void {
        e.send(.{ .loop = .{ .deck = deck, .beats = beats } });
    }

    /// Makes the loop that plays `by` times as long from its start, within
    /// 1/32 to 64 beats; without one, nothing.
    pub fn scaleLoop(e: *Engine, deck: u1, by: f32) void {
        e.send(.{ .loop_scale = .{ .deck = deck, .by = by } });
    }

    /// Moves the deck's bar 1 `by` beats later (earlier when negative); a
    /// synced deck lines up with the other's bars anew.
    pub fn shiftBar(e: *Engine, deck: u1, by: i8) void {
        e.send(.{ .bar_shift = .{ .deck = deck, .by = by } });
    }

    /// Makes grid beat `beat` of the deck's track a bar 1 (`Track.setBarOne`),
    /// or drops it; a synced deck lines up anew.
    pub fn barOne(e: *Engine, deck: u1, beat: f64, on: bool) void {
        e.send(.{ .bar_one = .{ .deck = deck, .beat = beat, .on = on } });
    }

    pub fn loopIn(e: *Engine, deck: u1) void {
        e.send(.{ .loop_in = deck });
    }

    /// Loops back to the loop in point from here (whole beats with quantize).
    pub fn loopOut(e: *Engine, deck: u1) void {
        e.send(.{ .loop_out = deck });
    }

    /// Ends the loop, or turns the last one back on from its start.
    pub fn reloop(e: *Engine, deck: u1) void {
        e.send(.{ .reloop = deck });
    }

    fn send(e: *Engine, cmd: Cmd) void {
        e.lock.lockUncancelable(e.io);
        defer e.lock.unlock(e.io);
        e.sendLocked(cmd);
    }

    pub fn setXfade(e: *Engine, x: f32) void {
        e.xfade.store(mixer.clamp(x, 0, 1), .monotonic);
    }
    pub fn setMaster(e: *Engine, g: f32) void {
        e.master.store(mixer.clamp(g, 0, 1), .monotonic);
    }

    /// Hands the decks over to a new Proc at `sample_rate`, resampling the
    /// loaded tracks, for a switch to a device with another rate. Call with
    /// the audio thread stopped. On error `p` is still valid.
    pub fn rerate(e: *Engine, p: *Proc, sample_rate: u32) !*Proc {
        e.lock.lockUncancelable(e.io);
        defer e.lock.unlock(e.io);
        p.apply(e);
        const next = try Proc.create(e.gpa, sample_rate);
        errdefer next.destroy(e.gpa);
        for (p.tracks, &p.heads, &p.over) |maybe, *head, *over| if (maybe) |t| if (t.sample_rate != sample_rate) {
            const samples = try resample.resampleStereo(e.gpa, e.io, t.samples, t.sample_rate, sample_rate);
            // Stems still coming: their host starts them over at this rate.
            if (t.stems.load(.monotonic)) |st| if (!st.complete.load(.acquire)) {
                t.stems.store(null, .monotonic);
                st.destroy(e.gpa);
            };
            if (t.stems.load(.monotonic)) |st| for (&st.parts) |*x| {
                const y = try resampleStem(e.gpa, e.io, x.*, t.sample_rate, sample_rate, samples.len);
                e.gpa.free(x.samples);
                x.* = y;
            };
            const ratio = @as(f64, @floatFromInt(sample_rate)) / @as(f64, @floatFromInt(t.sample_rate));
            t.freeSamples(e.gpa);
            t.paged = false;
            t.samples = samples;
            t.frames = samples.len / 2;
            t.sample_rate = sample_rate;
            t.remade +%= 1;
            head.* = @min(@as(u64, @intFromFloat(@as(f64, @floatFromInt(head.*)) * ratio)), t.frames << fp_shift);
            over.* *= ratio;
            t.grid.rescale(ratio);
            t.marks.rescale(ratio);
        };
        next.tracks = p.tracks;
        next.heads = p.heads;
        next.over = p.over;
        next.playing = p.playing;
        next.unrolled = p.unrolled;
        e.sample_rate.store(sample_rate, .monotonic);
        p.destroy(e.gpa);
        return next;
    }

    /// Caller holds `lock`.
    pub fn positionSecs(e: *const Engine, deck: u1) f32 {
        const t = e.loaded[deck] orelse return 0;
        const k = &e.decks[deck];
        return (@as(f32, @floatFromInt(k.frame())) + k.outside.load(.monotonic)) / @as(f32, @floatFromInt(t.sample_rate));
    }
};

pub const PlanState = enum(u8) { idle, armed, running };

const Params = struct {
    playing: [2]bool,
    gain: [2]f32,
    trim: [2]f32,
    pitch: [2]f32,
    keylock: [2]bool,
    eq: [2][3]f32,
    filter: [2]f32,
    fx: [2][effects.kinds]effects.Ctl,
    scr: [2]u8,
    scr_speed: [2]f32,
    scr_length: [2]f32,
    stems: [2]V4,
    stem_throw: [2]u8,
    xfade: f32,
    master: f32,

    fn read(e: *const Engine, playing: [2]bool) Params {
        var p: Params = undefined;
        p.playing = playing;
        for (0..2) |d| {
            const k = &e.decks[d];
            p.gain[d] = k.gain.load(.monotonic);
            p.trim[d] = k.trim.load(.monotonic);
            p.pitch[d] = k.pitch.load(.monotonic);
            p.keylock[d] = k.keylock.load(.monotonic);
            for (0..3) |b| p.eq[d][b] = k.eq[b].load(.monotonic);
            p.filter[d] = k.filter.load(.monotonic);
            for (&p.fx[d], &k.fx) |*c, *a| c.* = .{ .on = a.on.load(.monotonic), .amount = a.amount.load(.monotonic), .beats = a.beats.load(.monotonic) };
            p.scr[d] = k.scratch.load(.monotonic);
            p.scr_speed[d] = k.scr_speed.load(.monotonic);
            p.scr_length[d] = k.scr_length.load(.monotonic);
            // Before the levels: asked, the preset's levels are in.
            p.stem_throw[d] = k.stem_throw.load(.acquire);
            p.stems[d] = .{ k.stems[0].load(.monotonic), k.stems[1].load(.monotonic), k.stems[2].load(.monotonic), k.stems[3].load(.monotonic) };
        }
        p.xfade = e.xfade.load(.monotonic);
        p.master = e.master.load(.monotonic);
        return p;
    }
};

/// Frames the render works through at a time: each deck's stretcher runs once
/// per chunk.
const chunk = 256;

/// Everything the audio thread owns. Allocate once, before audio starts.
pub const Proc = struct {
    iso: mixer.Isolator,
    filter: mixer.Filter,
    fx: [2]effects.Chain,
    /// The rate a deck played at, at the end of the last chunk.
    rate_now: [2]f32 = .{ 1, 1 },
    /// Output frames per beat at the tempo a deck last played at.
    fpb: [2]f32,
    /// Stem levels (drums, bass, vocals, other) at the end of the last chunk,
    /// on their way to where they are turned.
    stem_g: [2]V4 = @splat(@splat(1)),
    /// Where they were turned when a deck's stretcher was last fed.
    stem_target: [2]V4 = @splat(@splat(1)),
    /// Per frame, of the stem levels' distance to where they are turned.
    stem_decay: f32,
    s_keymix: mixer.Smoother(V4),
    s_gain: mixer.Smoother(V4),
    s_trim: mixer.Smoother(V4),
    s_eq: [3]mixer.Smoother(V4),
    s_pitch: [2]mixer.Smoother(f32),
    s_xfade: mixer.Smoother(f32),
    s_master: mixer.Smoother(f32),
    tracks: [2]?*Track = .{ null, null },
    heads: [2]u64 = .{ 0, 0 },
    /// Frames a record has taken the deck before its track's start (< 0,
    /// `heads` 0) or past its end (> 0, `heads` the end): it plays silence
    /// there and comes back in where the record does.
    over: [2]f64 = .{ 0, 0 },
    playing: [2]bool = .{ false, false },
    kernel: interp.Kernel,
    /// Key lock: time-stretched instead of varispeed. Two per deck: a jump
    /// fades from one to the other.
    stretch: [2][2]stretch.Stretch,
    /// What each deck's stretchers transpose by (the pitch effect).
    shift: [2]f32 = .{ 1, 1 },
    /// Which of a deck's stretchers plays from its playhead.
    cur: [2]u1 = .{ 0, 0 },
    /// The source frame that stretcher reads next; null until it is lined up
    /// with the playhead.
    cursor: [2]?i64 = .{ null, null },
    /// What a deck played before a jump, a stop or a start, fading out.
    fade: [2]?Fade = .{ null, null },
    fade_len: usize,
    /// Rises from 0 to 1 over `fade_len` frames.
    ramp: [max_fade]f32,
    /// Varispeed and stretched frames of the current chunk, per deck.
    dry: [2][2 * chunk]f32,
    wet: [2][2 * chunk]f32,
    fade_wet: [2 * chunk]f32,
    /// Beats a deck's loops and quantized jumps have taken it back: sync
    /// counts them, so that a loop does not pull the other deck along.
    unrolled: [2]f64 = .{ 0, 0 },
    /// Playing while the cue button is held.
    previewing: [2]bool = .{ false, false },
    /// Whether the follower was locked to the leader in the last chunk.
    locked: bool = false,
    /// Follower beats per leader beat: 1, or 2 or ½ for tempos far apart.
    ratio: f64 = 1,
    /// Started, seeked or loaded since the last chunk: lined up anew.
    moved: [2]bool = .{ false, false },
    /// A bar 1 moved: the follower lines up anew.
    realign: bool = false,
    glide: ?Glide = null,
    /// How far through a plan ridden by hand is, 0 to 1: its glide keeps there.
    ride_x: ?f64 = null,
    /// A track loaded whose level is still to set, once its loudness is known.
    level_due: [2]bool = .{ false, false },
    hot: f32 = 0,
    hot_left: usize = 0,
    /// A handover not started yet: the deck it ends on, and its length.
    pending_glide: ?struct { to: u1, beats: f32 } = null,
    plan_run: ?PlanRun = null,
    /// What plans stopped midway left on each deck.
    left: [2]Left = .{ .{}, .{} },
    /// The jump each deck waits to make: to grid beat `to` from its beat
    /// `at`, the next bar once known.
    leaps: [2]?struct { to: f64, at: ?f64 } = .{ null, null },
    sr: f64,
    /// The render's clock (ns), when a test sets it.
    test_now: ?i64 = null,
    /// A record drives the deck in this render (Deck.vinyl).
    vin: [2]bool = .{ false, false },
    /// The motor turns the deck's record at its speed, no hand on it.
    vsteady: [2]bool = .{ false, false },
    /// Where the record was at the end of the last chunk, in frames; null
    /// until the deck follows it.
    vpos: [2]?f64 = .{ null, null },
    /// Frames the record has turned that the deck has not played yet.
    vback: [2]f64 = .{ 0, 0 },
    /// The rate a record-driven deck reached at the end of the last chunk.
    vrate: [2]f32 = .{ 0, 0 },
    /// What sync makes of a record-driven follower's rate, around 1.
    nudge: [2]f32 = .{ 1, 1 },
    /// Stopped at the cue point: the motor's braking and the record's
    /// bounce back after it do not move the deck, a hand does.
    vhold: [2]Hold = .{ .none, .none },
    /// Frames left for a record-driven double to line up with the other
    /// deck again once its motor is up to speed; 0: none waits.
    rejoin: [2]u32 = .{ 0, 0 },
    /// A scratch session playing on each deck's record; null: none.
    scr: [2]?Scr = .{ null, null },
    /// Each deck's fader cut, 0 to 1, on its way to where a session has it.
    cut: [2]f32 = .{ 1, 1 },
    // Last and apart: a field moving the others measured Proc 25% slower.
    throws: *Throws,

    pub fn create(gpa: Allocator, sample_rate: u32) !*Proc {
        const p = try gpa.create(Proc);
        errdefer gpa.destroy(p);
        const sr: f32 = @floatFromInt(sample_rate);
        const smooth_ms = 8.0;
        p.* = .{
            .sr = sr,
            .iso = .init(sr),
            .filter = .init(sr, 20.0),
            .fx = undefined,
            .fpb = @splat(sr / 2),
            .stem_decay = @exp(-1.0 / (sr * 0.01)),
            .s_keymix = .init(0.0, sr, 50.0),
            .s_gain = .init(0.8, sr, smooth_ms),
            .s_trim = .init(1.0, sr, smooth_ms),
            .s_eq = @splat(.init(1.0, sr, smooth_ms)),
            .s_pitch = @splat(.init(0.0, sr, 30.0)),
            .s_xfade = .init(0.5, sr, smooth_ms),
            .s_master = .init(0.9, sr, smooth_ms),
            .kernel = undefined,
            .stretch = undefined,
            .fade_len = @intFromFloat(@min(@round(fade_secs * sr), max_fade)),
            .ramp = undefined,
            .dry = undefined,
            .wet = undefined,
            .fade_wet = undefined,
            .throws = undefined,
        };
        p.kernel.init();
        for (p.ramp[0..p.fade_len], 0..) |*g, k| {
            const x = (@as(f32, @floatFromInt(k)) + 0.5) / @as(f32, @floatFromInt(p.fade_len));
            g.* = 0.5 - 0.5 * @cos(std.math.pi * x);
        }
        var made: usize = 0;
        errdefer for (0..made) |i| p.stretch[i / 2][i % 2].deinit(gpa);
        while (made < 4) : (made += 1) p.stretch[made / 2][made % 2] = try .init(gpa, sample_rate);
        var chains: usize = 0;
        errdefer for (p.fx[0..chains]) |*c| c.deinit(gpa);
        while (chains < 2) : (chains += 1) p.fx[chains] = try .init(gpa, sample_rate);
        p.throws = try gpa.create(Throws);
        p.throws.* = .{};
        return p;
    }

    pub fn destroy(p: *Proc, gpa: Allocator) void {
        gpa.destroy(p.throws);
        for (&p.stretch) |*pair| for (pair) |*s| s.deinit(gpa);
        for (&p.fx) |*c| c.deinit(gpa);
        gpa.destroy(p);
    }

    fn apply(p: *Proc, e: *Engine) void {
        const q = e.quantize.load(.monotonic);
        while (e.cmds.pop()) |cmd| switch (cmd) {
            .load => |c| {
                if (p.plan_run != null) p.cancelPlan(e, null);
                p.putBack(e, null, c.deck);
                // A level matched to the track before is not this one's.
                e.decks[c.deck].trim.store(1, .monotonic);
                e.decks[c.deck].trim_moved.store(false, .monotonic);
                p.level_due[c.deck] = c.track != null;
                // Cannot fail: each load in `cmds` retires at most one track
                // and both rings have the same capacity.
                if (p.tracks[c.deck]) |old| _ = e.retired.push(old);
                p.tracks[c.deck] = c.track;
                p.scr[c.deck] = null;
                p.heads[c.deck] = if (c.track) |t| t.marks.cue.load(.monotonic) else 0;
                p.over[c.deck] = 0;
                p.cursor[c.deck] = null;
                p.throws.now[c.deck] = null;
                e.decks[c.deck].stem_throw.store(0, .monotonic);
                // It played the track being retired.
                p.fade[c.deck] = null;
                p.moved[c.deck] = true;
                p.unrolled[c.deck] = 0;
                p.previewing[c.deck] = false;
                if (c.track == null) p.playing[c.deck] = false;
                p.setLeap(e, c.deck, null);
            },
            .seek => |c| if (p.tracks[c.deck]) |t| {
                p.setLeap(e, c.deck, null);
                p.seek(c.deck, t, @min(c.frame, t.frames) << fp_shift);
            },
            .bar_jump => |c| p.barJump(e, c.deck, c.to, c.now),
            .recue => |c| if (p.tracks[c.deck] == c.track and !p.playing[c.deck] and p.heads[c.deck] == c.from) p.seek(c.deck, c.track, c.to),
            .play => |c| {
                p.previewing[c.deck] = false;
                p.setPlaying(c.deck, c.on);
            },
            .double => |d| if (p.tracks[d]) |t| if (p.tracks[1 - d] != null) {
                p.setLeap(e, d, null);
                p.seek(d, t, @min(p.heads[1 - d], @as(u64, t.frames) << fp_shift));
                p.previewing[d] = false;
                p.setPlaying(d, p.playing[1 - d]);
                if (p.vin[d] and p.playing[d]) p.rejoin[d] = @intFromFloat(rejoin_secs * p.sr);
            },
            .handover => |c| p.pending_glide = .{ .to = c.to, .beats = c.beats },
            .cue => |c| p.cueButton(c.deck, c.down, q),
            .hot_cue => |c| p.hotCue(c.deck, c.slot, c.clear, q, e.exact_cues.load(.monotonic)),
            .loop => |c| p.autoLoop(c.deck, c.beats, q),
            .loop_scale => |c| p.scaleLoop(c.deck, c.by),
            .loop_in => |d| p.loopIn(d, q),
            .loop_out => |d| p.loopOut(d, q),
            .reloop => |d| p.reloop(d, q),
            .bar_shift => |c| if (p.tracks[c.deck]) |t| {
                // With bar 1s set, the one counting the bar playing moves.
                const g = t.beatGrid();
                const pos = if (g.ok()) g.at(p.place(c.deck)) else 0;
                if (t.barOneSlot(pos)) |i| {
                    const b = t.barOneBeat(i).? + @as(f64, @floatFromInt(c.by));
                    t.marks.bar_one[i].store(fixed(t.grid.frameAt(b)), .monotonic);
                } else {
                    const x = &t.marks.bar_shift;
                    x.store(@intCast(@mod(@as(i32, x.load(.monotonic)) + c.by, 12)), .monotonic);
                }
                p.realign = true;
            },
            .bar_one => |c| if (p.tracks[c.deck]) |t| {
                t.setBarOne(c.beat, c.on);
                p.realign = true;
            },
            .plan => |x| if (p.plan_run == null or p.plan_run.?.start == null) {
                // A hand on the armed plan it replaces stays on it.
                const ride = if (p.plan_run) |r| if (x.glides()) r.ride else null else null;
                // Its own copy, which the next plans sent leave alone.
                e.shape_run = x.shape.*;
                p.plan_run = .{ .p = x, .at = x.at, .ride = ride };
                p.plan_run.?.p.shape = &e.shape_run;
                e.plan_at.store(if (x.at) |a| @floatCast(a) else std.math.nan(f32), .monotonic);
                e.plan_kind.store(x.kind, .monotonic);
                e.plan_taken.store(0, .monotonic);
                e.plan_ride.store(if (ride) |v| @floatCast(v) else std.math.nan(f32), .monotonic);
                e.plan_state.store(.armed, .monotonic);
            },
            .plan_cancel => if (p.plan_run != null) p.cancelPlan(e, null),
            .plan_ride => |v| if (p.plan_run) |*r| if (r.p.glides() and !r.stopping) {
                if (v < 0) {
                    r.let_go = r.ride != null;
                    r.ride = null;
                } else r.ride = v;
                e.plan_ride.store(if (r.ride) |x| @floatCast(x) else std.math.nan(f32), .monotonic);
            },
        };
    }

    /// Controls stay where the plan had them on a deck still playing, so
    /// nothing jumps; they go back on its next load, or now if it is stopped.
    fn cancelPlan(p: *Proc, e: *Engine, par: ?*Params) void {
        const r = &p.plan_run.?;
        if (r.p.kind == .scratch) p.scr[r.p.to] = null;
        if (r.start != null) {
            p.glide = null;
            p.pending_glide = null;
        }
        for (0..2) |i| if (r.seen[i]) {
            const d: u1 = @intCast(i);
            r.release(e, par, d);
            r.leave(e, d, &p.left[d]);
            if (!p.playing[d]) p.putBack(e, par, d);
        };
        p.plan_run = null;
        e.plan_state.store(.idle, .monotonic);
        e.plan_ride.store(std.math.nan(f32), .monotonic);
        for (&e.plan_match) |*v| v.store(std.math.nan(f32), .monotonic);
    }

    fn putBack(p: *Proc, e: *Engine, par: ?*Params, d: u1) void {
        const l = &p.left[d];
        for (0..plan.controls) |i| {
            if (l.mask >> @intCast(i) & 1 == 0) continue;
            const c: plan.Control = @enumFromInt(i);
            // Moved by the DJ since: theirs.
            if (control(&e.decks[d], c, l.fx) == l.wrote[i]) setControl(&e.decks[d], par, d, c, l.back[i], l.fx);
        }
        l.mask = 0;
    }

    /// Runs the plan over the next `m` frames, `par` with it: armed until
    /// the outgoing deck nears its bar, then the incoming deck starts and
    /// the controls move, until the outgoing deck stops.
    fn planStep(p: *Proc, e: *Engine, par: *Params, m: usize) void {
        p.ride_x = null;
        const r = if (p.plan_run) |*x| x else return;
        const in = r.p.to;
        const out = 1 - in;
        if (r.stopping) {
            // Its stop has faded out: its controls back for its next track.
            r.restore(e, par, out);
            for (0..2) |i| p.left[i].mask &= ~r.set[i];
            p.plan_run = null;
            e.plan_state.store(.idle, .monotonic);
            e.plan_ride.store(std.math.nan(f32), .monotonic);
            for (&e.plan_match) |*v| v.store(std.math.nan(f32), .monotonic);
            return;
        }
        const ot = p.tracks[out] orelse return p.cancelPlan(e, par);
        const it = p.tracks[in] orelse return p.cancelPlan(e, par);
        const og = ot.beatGrid();
        if (r.start == null) {
            // Waits for both decks' beats, and for the outgoing deck to play.
            if (!og.ok() or !it.beatGrid().ok() or !p.playing[out]) return;
        } else if (!p.playing[out] or !p.playing[in]) {
            // Stopped by hand.
            return p.cancelPlan(e, par);
        }
        const pos = og.at(p.line(out));
        var b: f64 = undefined;
        if (r.start) |s| {
            b = pos + p.unrolled[out] - s;
            if (r.let_go) {
                // Let go: on by its beats from where the hand left it.
                r.start = s + b - r.rb;
                b = r.rb;
                r.let_go = false;
            } else if (r.ride) |x| {
                // Smoothed: a step of the fader does not click.
                const step = r.p.len() * @as(f64, @floatFromInt(m)) / (p.sr * ride_secs);
                r.rb += std.math.clamp(x * r.p.len() - r.rb, -step, step);
                b = r.rb;
                p.ride_x = b / r.p.len();
            } else r.rb = b;
        } else {
            // Its bar passed, or none asked for: the next one.
            if (r.at == null or pos - r.at.? > 0.5) r.at = nextBar(ot, pos, r.p.pre());
            // Taken by hand before its bar: from the next one.
            if (r.ride != null) r.at = @min(r.at.?, nextBar(ot, pos, r.p.pre()));
            const at = r.at.?;
            e.plan_at.store(@floatCast(at), .monotonic);
            b = pos - at;
            const ahead = @as(f64, @floatFromInt(m)) * @abs(p.rate_now[out]) / og.period(pos);
            if (b + ahead >= 0) {
                // Started here: sync lines its bar up with the outgoing one's.
                b = @max(b, 0);
                r.rb = if (r.ride != null) 0 else b;
                if (r.ride != null) b = 0;
                r.start = at + p.unrolled[out];
                const ig = it.beatGrid();
                const entry = std.math.clamp(ig.frameAt(r.p.entry), 0, @as(f64, @floatFromInt(it.frames)));
                // A scratch lets go of the record here.
                p.scr[in] = null;
                // Stems not split where both decks play: a blend instead.
                if ((r.p.kind == .stems or r.p.kind == .custom and r.p.shape.stems) and !(stemsIn(ot, p.place(out), og.frameAt(at + r.p.len())) and stemsIn(it, entry, ig.frameAt(r.p.entry + r.p.len())))) r.p.kind = .blend;
                e.plan_kind.store(r.p.kind, .monotonic);
                r.match = if (e.level_match.load(.monotonic) and !e.split.load(.monotonic)) matchOf(ot, it, e.decks[out].trim.load(.monotonic)) else null;
                for (&e.plan_match, 0..) |*v, i| v.store(if (r.match) |x| toDb(if (i == 0) x.trim else x.eq[i - 1]) else std.math.nan(f32), .monotonic);
                p.seek(in, it, fixed(entry));
                p.setPlaying(in, true);
                par.playing[in] = true;
                e.decks[in].sync.store(true, .monotonic);
                e.decks[out].sync.store(false, .monotonic);
                if (r.p.glides()) p.pending_glide = .{ .to = in, .beats = @floatCast(r.p.len()) };
            } else if (b + ahead < -r.p.pre()) {
                e.plan_beat.store(@floatCast(b), .monotonic);
                return;
            } else if (r.p.kind == .scratch) {
                // Its beats before the bar: the incoming deck's sound at its
                // entry, scratched.
                if (p.scr[in] == null or p.scr[in].?.held != null) {
                    const ig = it.beatGrid();
                    const entry = std.math.clamp(ig.frameAt(r.p.entry), 0, @as(f64, @floatFromInt(it.frames)));
                    p.seek(in, it, fixed(entry));
                    p.scr[in] = .{ .session = r.p.shape.session, .cue = entry, .fpb = ig.period(r.p.entry) };
                    p.keyOff(in);
                }
                const s = &p.scr[in].?;
                s.b0 = b + r.p.pre();
                s.b1 = s.b0 + ahead;
            }
        }
        r.move(e, par, out, b, &p.left[out]);
        if (r.start != null or p.scr[in] != null) r.move(e, par, in, b, &p.left[in]);
        e.plan_beat.store(@floatCast(b), .monotonic);
        e.plan_taken.store(@as(u32, r.taken[0]) | @as(u32, r.taken[1]) << 16, .monotonic);
        if (r.start == null) return;
        e.plan_state.store(.running, .monotonic);
        // Done once the tempo has glided over too; the outgoing deck's
        // controls go back once its stop has faded out.
        if (b < r.p.len() or p.glide != null or p.pending_glide != null) return;
        p.setPlaying(out, false);
        par.playing[out] = false;
        e.decks[out].sync.store(true, .monotonic);
        e.decks[in].sync.store(false, .monotonic);
        r.stopping = true;
    }

    fn setPlaying(p: *Proc, d: u1, on: bool) void {
        if (on == p.playing[d]) return;
        if (on) {
            p.moved[d] = true;
            p.vhold[d] = .none;
            // From silence, unless a stop is still fading out.
            if (p.fade[d] == null and !p.vin[d]) p.fade[d] = .{ .head = null, .cursor = null };
        } else if (!p.vin[d]) {
            // A record's motor slows it down instead.
            p.fadeOut(d);
        }
        p.playing[d] = on;
        p.cursor[d] = null;
    }

    /// Something can be heard: the deck plays, or a record drives it.
    fn sounding(p: *const Proc, d: u1) bool {
        return p.playing[d] or p.vin[d] or p.scr[d] != null;
    }

    /// Where deck `d` is as its time goes: under a scratch on a deck
    /// playing, where it would be without it.
    fn line(p: *const Proc, d: u1) f64 {
        if (p.scr[d]) |s| if (s.ghost) |g| return g;
        return p.place(d);
    }

    /// Deck `d`'s scratch technique, while held: it plays on its record,
    /// looping, from the beat it came in, while a deck playing goes on under
    /// it at `rate`; let go, the deck is back where its time has it. A
    /// stopped deck's is scratched from where it is, on the other deck's
    /// beats if that one plays.
    fn scratchFx(p: *Proc, d: u1, par: *const Params, m: usize, rate: f64) void {
        if (p.scr[d]) |s| if (s.held == null) return;
        const g: ?*const sync.Grid = if (p.tracks[d]) |t| (if (t.beatGrid().ok()) t.beatGrid() else null) else null;
        const want: ?u8 = if (p.tracks[d] != null and par.scr[d] < scratch.library.len) par.scr[d] else null;
        if (p.scr[d]) |s| if (want != s.held) {
            // Under a hand, the record keeps the deck where it has it.
            if (s.hand == null) p.jump(d, fixed(@max(s.ghost orelse s.cue, 0)));
            p.scr[d] = null;
        };
        const tech = want orelse return;
        const clk = p.beatClock(d, rate);
        if (p.scr[d] == null) {
            var session: scratch.Session = @splat(scratch.none);
            session[0] = tech;
            const t = p.tracks[d].?;
            // A hand has the record: it makes the strokes from where it
            // took it, and the technique's fader cuts them.
            const hand = p.vin[d] and !(p.vsteady[d] and p.playing[d]);
            if (hand and !scratch.library[tech].out) {
                const at = p.place(d);
                p.scr[d] = .{
                    .session = session,
                    .held = tech,
                    .cue = at,
                    .fpb = if (g) |grid| grid.period(grid.at(at)) else 1 / clk.per,
                    .hand = &scratch.hands[tech],
                };
            } else if (g != null and p.playing[d]) {
                const at = p.place(d);
                const beat = g.?.at(at);
                const one = @floor(beat);
                p.scr[d] = .{
                    .session = session,
                    .held = tech,
                    .ghost = at,
                    .cue = g.?.frameAt(one),
                    .fpb = g.?.period(one),
                    .b1 = beat - one,
                    .rate = @floatCast(rate),
                };
            } else {
                // Stopped: from where it is, and back there once let go; a
                // sound with no beats of its own, from its cue point.
                const c = if (g != null and !p.playing[d]) p.heads[d] else @min(t.marks.cue.load(.monotonic), @as(u64, t.frames) << fp_shift);
                p.jump(d, c);
                const at = frameOf(c);
                p.scr[d] = .{
                    .session = session,
                    .held = tech,
                    .cue = at,
                    .fpb = if (g) |grid| grid.period(grid.at(at)) else 1 / clk.per,
                    .rate = if (p.playing[d]) @floatCast(rate) else 0,
                };
            }
            p.keyOff(d);
        }
        const s = &p.scr[d].?;
        s.size = par.scr_length[d];
        s.pace = rate;
        if (s.hand != null) {
            s.h0 = p.place(d);
            if (clk.on) s.ph = clk.phase;
            s.per = clk.per;
            return;
        }
        const o = 1 - d;
        // Its beats per frame: the deck's own as it plays, else the other's.
        const per: f64 = if (g == null) clk.per else if (s.ghost) |gh| rate / g.?.period(g.?.at(gh)) else if (p.playing[o] and p.tracks[o] != null and p.tracks[o].?.beatGrid().ok())
            @abs(p.rate_now[o]) / p.tracks[o].?.beatGrid().period(p.tracks[o].?.beatGrid().at(p.line(o)))
        else
            rate / s.fpb;
        const len: f64 = scratch.library[tech].beats();
        s.b0 = s.b1;
        if (s.b0 >= len and !scratch.library[tech].out) s.b0 -= len;
        s.b1 = s.b0 + per * @as(f64, @floatFromInt(m)) * par.scr_speed[d];
        if (s.ghost) |*gh| gh.* += rate * @as(f64, @floatFromInt(m));
    }

    /// A scratch technique held for deck `d`.
    fn scratchOn(par: *const Params, d: u1) bool {
        return par.scr[d] < scratch.library.len;
    }

    /// Beats a frame, and where in its beat: deck `d`'s as it plays at
    /// `rate`, else the other deck's as it plays, else 120 bpm from now.
    fn beatClock(p: *const Proc, d: u1, rate: f64) struct { per: f64, phase: f64, on: bool = true } {
        inline for (.{ d, 1 - d }) |x| if (p.playing[x]) if (p.tracks[x]) |t| {
            const g = t.beatGrid();
            if (g.ok()) {
                const b = g.at(p.line(x));
                const r: f64 = if (x == d) rate else p.rate_now[x];
                if (@abs(r) > 0.05) return .{ .per = @abs(r) / g.period(b), .phase = b - @floor(b) };
            }
        };
        return .{ .per = 2 / p.sr, .phase = 0, .on = false };
    }

    /// Off the key lock at once: a scratch is heard as the record turns.
    fn keyOff(p: *Proc, d: u1) void {
        var v: [4]f32 = p.s_keymix.current;
        v[2 * @as(usize, d)] = 0;
        v[2 * @as(usize, d) + 1] = 0;
        p.s_keymix.current = v;
    }

    /// A session has deck `d`'s record, or a scratch plan armed will.
    fn scratching(p: *const Proc, d: u1) bool {
        if (p.scr[d] != null) return true;
        const r = p.plan_run orelse return false;
        return r.p.kind == .scratch and r.p.to == d and r.start == null;
    }

    /// The rates across the next chunk that take deck `d` where its session
    /// has the record by the chunk's end: the session's speed, plus half of
    /// what the deck is off by, so that it keeps to it without overshooting.
    fn scratchStep(p: *Proc, s: *Scr, at: f64, m: usize) Ramp {
        const n: f64 = @floatFromInt(m);
        const per = (s.b1 - s.b0) / n;
        const spb = if (per > 0) 1 / (per * p.sr) else 0.5;
        const pt = scratch.at(&s.session, s.b1, spb);
        const want = s.cue + pt.pos * s.size * s.fpb;
        const v = pt.vel * s.size * s.fpb * per;
        const ahead = at + (@as(f64, s.rate) + v) / 2 * n;
        const r1: f32 = @floatCast(std.math.clamp(v + 0.5 * (want - ahead) / n, -max_scratch, max_scratch));
        defer s.rate = r1;
        return .{ .r0 = s.rate, .r1 = r1 };
    }

    /// The record's rates under a hand, and the technique's shake on them
    /// (scribble, hydroplane): left out of what the deck owes the record,
    /// so that catching up does not smooth the shake away.
    fn shaken(p: *Proc, e: *Engine, s: *Scr, d: u1, now: i64, t: i64, m: usize) ?Ramp {
        var r = p.record(e, d, now, t) orelse return null;
        const h = s.hand.?;
        if (h.hz == 0) return r;
        const w = 2 * std.math.pi * @as(f64, h.hz) / p.sr;
        const n: f64 = @floatFromInt(m);
        // In over 30 ms, not with a click.
        const a = h.amp * s.size * s.fpb * w * @min(1, s.shook / (0.03 * p.sr));
        const r0 = a * @cos(w * s.shook);
        const r1 = a * @cos(w * (s.shook + n));
        s.shook += n;
        r.r0 += @floatCast(r0);
        r.r1 += @floatCast(r1);
        p.vback[d] += (r0 + r1) / 2 * n;
        return r;
    }

    /// Deck `d`'s fader over the `m` frames just played, as its session has
    /// it: cutting in and out over a millisecond, open once it is done.
    fn cutStep(p: *Proc, d: u1, m: usize) void {
        const s: ?*Scr = if (p.scr[d]) |*x| x else null;
        if (s == null and p.cut[d] == 1) return;
        const step: f32 = @floatCast(1e3 / p.sr);
        var c = p.cut[d];
        const end = p.place(d);
        const n: f64 = @floatFromInt(m);
        for (0..m) |j| {
            const f = @as(f64, @floatFromInt(j + 1));
            const want: f32 = if (s) |x| (if (x.hand) |h| handGate(x, h, x.h0 + (end - x.h0) * f / n, x.ph + x.per * f) else gate(x, j, m)) else 1;
            c += std.math.clamp(want - c, -step, step);
            for (0..2) |ch| {
                p.dry[d][2 * j + ch] *= c;
                p.wet[d][2 * j + ch] *= c;
            }
        }
        p.cut[d] = c;
        if (s) |x| x.ph += x.per * n;
    }

    /// Where deck `d` plays, in frames, before 0 or past its track's end
    /// when a record took it there.
    inline fn place(p: *const Proc, d: u1) f64 {
        return frameOf(p.heads[d]) + p.over[d];
    }

    /// Moves deck `d` by `rate` frames as its record does: on past either
    /// end of its track into silence, and back in where the record comes back.
    fn spin(p: *Proc, d: u1, rate: f32, end: u64) void {
        const r: f64 = rate;
        const o = p.over[d];
        if (o < 0) {
            const n = o + r;
            if (n < 0) p.over[d] = n else {
                p.over[d] = 0;
                p.heads[d] = fixed(n);
            }
        } else if (o > 0) {
            const n = o + r;
            if (n > 0) p.over[d] = n else {
                p.over[d] = 0;
                p.heads[d] = end -| fixed(-n);
            }
        } else {
            const to = frameOf(p.heads[d]) + r;
            const e = frameOf(end);
            if (to < 0) {
                p.heads[d] = 0;
                p.over[d] = to;
            } else if (to > e) {
                p.heads[d] = end;
                p.over[d] = to - e;
            } else p.heads[d] = advance(p.heads[d], rate);
        }
    }

    /// What the deck plays now starts fading out, on its own stretcher.
    fn fadeOut(p: *Proc, d: u1) void {
        p.fade[d] = .{ .head = if (p.over[d] == 0) p.heads[d] else null, .cursor = p.cursor[d] };
        p.throws.fading[d] = p.throws.now[d];
        p.cur[d] ^= 1;
    }

    /// Moves the playhead, fading across if the deck plays.
    fn jump(p: *Proc, d: u1, to: u64) void {
        if (p.sounding(d)) {
            // A fade that has not started keeps what it fades from.
            const fresh = if (p.fade[d]) |f| f.done == 0 else false;
            if (!fresh) p.fadeOut(d);
        }
        p.heads[d] = to;
        p.over[d] = 0;
        p.cursor[d] = null;
        p.throws.now[d] = null;
    }

    /// A jump that sync lines up anew.
    fn seek(p: *Proc, d: u1, t: *Track, to: u64) void {
        leaveLoop(t, to);
        p.jump(d, to);
        p.moved[d] = true;
        p.unrolled[d] = @round(p.unrolled[d]);
    }

    /// Jumps to `to`, or with quantize to the point nearest it that is as
    /// far into its beat as the deck is now, so that the beat goes on.
    fn moveTo(p: *Proc, d: u1, t: *Track, to: u64, q: bool) void {
        const g = t.beatGrid();
        if (!q or !g.ok() or !p.playing[d]) return p.seek(d, t, to);
        const now = g.at(frameOf(p.heads[d]));
        var beat = g.at(frameOf(to));
        beat += sync.phase(now - beat);
        if (g.frameAt(beat) < 0) beat += 1;
        const at = wholeFrames(p.heads[d], fixed(g.frameAt(beat)));
        leaveLoop(t, at);
        p.unrolled[d] += now - beat;
        p.jump(d, at);
    }

    /// Levels a track loaded as an armed mix would, else to `load_lufs`, if it is not heard first.
    fn loadLevel(p: *Proc, e: *Engine, d: u1) void {
        const t = p.tracks[d] orelse {
            p.level_due[d] = false;
            return;
        };
        if (p.sounding(d) or e.decks[d].trim_moved.load(.monotonic)) {
            p.level_due[d] = false;
            return;
        }
        if (!t.analysed.load(.acquire)) return;
        p.level_due[d] = false;
        if (!e.level_match.load(.monotonic) or e.split.load(.monotonic)) return;
        const o = 1 - d;
        const m = if (p.playing[o]) if (p.tracks[o]) |ot| matchOf(ot, t, e.decks[o].trim.load(.monotonic)) else null else null;
        e.decks[d].trim.store(if (m) |x| x.trim else loadTrim(t), .monotonic);
    }

    fn setLeap(p: *Proc, e: *Engine, d: u1, to: ?f64) void {
        p.leaps[d] = if (to) |x| .{ .to = x, .at = null } else null;
        e.decks[d].jump_to.store(if (to) |x| @floatCast(x) else std.math.nan(f32), .monotonic);
    }

    fn barJump(p: *Proc, e: *Engine, d: u1, to: ?f64, now: bool) void {
        p.setLeap(e, d, null);
        const t = p.tracks[d] orelse return;
        const beat = to orelse return;
        const g = t.beatGrid();
        if (!g.ok() or !std.math.isFinite(beat)) return;
        const f = fixed(std.math.clamp(g.frameAt(beat), 0, @as(f64, @floatFromInt(t.frames))));
        if (p.playing[d] and !p.previewing[d]) return if (now) p.moveTo(d, t, f, false) else p.setLeap(e, d, beat);
        if (p.previewing[d]) {
            p.previewing[d] = false;
            p.setPlaying(d, false);
        }
        t.marks.cue.store(f, .monotonic);
        p.seek(d, t, f);
    }

    /// Makes deck `d`'s jump in the chunk of `m` frames that reaches its next
    /// beat, landing as far into `to`'s bar as that beat is into its own.
    fn leapStep(p: *Proc, e: *Engine, d: u1, m: usize) void {
        const l = if (p.leaps[d]) |*x| x else return;
        const t = p.tracks[d] orelse return p.setLeap(e, d, null);
        if (!p.playing[d] or p.over[d] != 0) return p.setLeap(e, d, null);
        const g = t.beatGrid();
        const pos = g.at(p.place(d));
        if (l.at == null or pos - l.at.? > 0.5) l.at = @floor(pos) + 1;
        const at = l.at.?;
        const b = pos - at;
        const ahead = @as(f64, @floatFromInt(m)) * @abs(p.rate_now[d]) / g.period(pos);
        if (b + ahead < 0) return;
        const into = if (t.inBar(at)) |bar| @round(bar.at) else 0;
        const to = l.to + into + b;
        const f = g.frameAt(to);
        p.setLeap(e, d, null);
        if (f < 0 or f >= @as(f64, @floatFromInt(t.frames))) return;
        const dest = wholeFrames(p.heads[d], fixed(f));
        leaveLoop(t, dest);
        p.unrolled[d] += pos - to;
        p.jump(d, dest);
    }

    /// The nearest beat to `h` with quantize, else `h`.
    fn onBeat(t: *const Track, h: u64, q: bool) u64 {
        const g = t.beatGrid();
        if (!q or !g.ok()) return h;
        const f = g.frameAt(@round(g.at(frameOf(h))));
        return if (f < 0) h else fixed(f);
    }

    fn cueButton(p: *Proc, d: u1, down: bool, q: bool) void {
        const t = p.tracks[d] orelse return;
        const mk = &t.marks;
        const at = mk.cue.load(.monotonic);
        if (down) {
            if (p.playing[d] and !p.previewing[d]) {
                p.setPlaying(d, false);
                leaveLoop(t, at);
                p.jump(d, at);
                p.vhold[d] = if (p.vin[d]) .braking else .none;
            } else if (!p.playing[d]) {
                // A record at rest still creeps a step or two.
                const off = @abs(@as(i128, p.heads[d]) - at);
                if (off < @as(u64, @intFromFloat(cue_slack * p.sr)) << fp_shift) {
                    if (off != 0) p.jump(d, at);
                    p.previewing[d] = true;
                    p.setPlaying(d, true);
                } else {
                    const here = onBeat(t, p.heads[d], q);
                    mk.cue.store(here, .monotonic);
                    p.jump(d, here);
                }
            }
        } else if (p.previewing[d]) {
            p.previewing[d] = false;
            p.setPlaying(d, false);
            p.jump(d, at);
            p.vhold[d] = if (p.vin[d]) .braking else .none;
        }
    }

    fn hotCue(p: *Proc, d: u1, slot: u3, clear: bool, q: bool, exact: bool) void {
        const t = p.tracks[d] orelse return;
        const mark = &t.marks.hot[slot];
        if (clear) return mark.store(unset, .monotonic);
        const at = mark.load(.monotonic);
        if (at == unset) return mark.store(onBeat(t, p.heads[d], q), .monotonic);
        p.previewing[d] = false;
        if (p.playing[d]) return p.moveTo(d, t, at, q and !exact);
        leaveLoop(t, at);
        p.jump(d, at);
        p.setPlaying(d, true);
    }

    fn autoLoop(p: *Proc, d: u1, beats: f32, q: bool) void {
        const t = p.tracks[d] orelse return;
        const g = t.beatGrid();
        if (!g.ok() or !(beats > 0)) return;
        const mk = &t.marks;
        const n: f64 = beats;
        var start: f64 = undefined;
        if (mk.looping.load(.monotonic)) {
            start = g.at(frameOf(mk.loop_in.load(.monotonic)));
            if (@abs(g.at(frameOf(mk.loop_out.load(.monotonic))) - start - n) < 1e-3) return p.exitLoop(d, t);
        } else {
            const now = g.at(frameOf(p.heads[d]));
            const step = @min(n, 1);
            start = if (q) @floor(now / step) * step else now;
        }
        setLoop(t, g.frameAt(start), g.frameAt(start + n));
    }

    fn scaleLoop(p: *Proc, d: u1, by: f32) void {
        const t = p.tracks[d] orelse return;
        const g = t.beatGrid();
        const mk = &t.marks;
        if (!g.ok() or !mk.looping.load(.monotonic) or !(by > 0)) return;
        const start = g.at(frameOf(mk.loop_in.load(.monotonic)));
        const len = g.at(frameOf(mk.loop_out.load(.monotonic))) - start;
        const n = std.math.clamp(len * by, 1.0 / 32.0, 64);
        if (@abs(n - len) < 1e-3) return;
        setLoop(t, g.frameAt(start), g.frameAt(start + n));
    }

    fn loopIn(p: *Proc, d: u1, q: bool) void {
        const t = p.tracks[d] orelse return;
        if (t.marks.looping.load(.monotonic)) p.exitLoop(d, t);
        t.marks.loop_in.store(onBeat(t, p.heads[d], q), .monotonic);
        t.marks.loop_out.store(unset, .monotonic);
    }

    fn loopOut(p: *Proc, d: u1, q: bool) void {
        const t = p.tracks[d] orelse return;
        const a = t.marks.loop_in.load(.monotonic);
        if (a == unset) return;
        const g = t.beatGrid();
        var b = frameOf(p.heads[d]);
        if (q and g.ok()) {
            const in = g.at(frameOf(a));
            b = g.frameAt(in + @max(1, @round(g.at(b) - in)));
        }
        setLoop(t, frameOf(a), b);
    }

    fn reloop(p: *Proc, d: u1, q: bool) void {
        const t = p.tracks[d] orelse return;
        const mk = &t.marks;
        if (mk.looping.load(.monotonic)) return p.exitLoop(d, t);
        const a = mk.loop_in.load(.monotonic);
        if (a == unset or mk.loop_out.load(.monotonic) == unset) return;
        mk.looping.store(true, .monotonic);
        if (p.playing[d]) p.moveTo(d, t, a, q) else p.jump(d, a);
    }

    fn exitLoop(p: *Proc, d: u1, t: *Track) void {
        t.marks.looping.store(false, .monotonic);
        // Out of a loop of part of a beat, sync lines the deck up again.
        const u = p.unrolled[d];
        if (@abs(u - @round(u)) > 1e-3) {
            p.unrolled[d] = @round(u);
            p.moved[d] = true;
        }
    }

    /// Turns the loop on from `a` to `b` (frames), if it fits in the track
    /// and is long enough to fade across.
    fn setLoop(t: *Track, a: f64, b: f64) void {
        const sr: f64 = @floatFromInt(t.sample_rate);
        if (a < 0 or b > @as(f64, @floatFromInt(t.frames)) or b - a < 2 * (chunk + fade_secs * sr)) return;
        t.marks.loop_in.store(fixed(a), .monotonic);
        t.marks.loop_out.store(fixed(b), .monotonic);
        t.marks.looping.store(true, .monotonic);
    }

    /// A jump to `to` ends the loop unless it lands in it, or up to half a
    /// beat before it with quantize.
    fn leaveLoop(t: *Track, to: u64) void {
        const mk = &t.marks;
        if (!mk.looping.load(.monotonic)) return;
        const a = mk.loop_in.load(.monotonic);
        const b = mk.loop_out.load(.monotonic);
        const g = t.beatGrid();
        const half: u64 = if (g.ok()) fixed(g.period(g.at(frameOf(a))) / 2) else 0;
        if (to >= b or to + half < a) mk.looping.store(false, .monotonic);
    }

    /// Takes the deck back round its loop, fading across, so that it is
    /// done before the loop's end: the beat at its start then plays whole.
    fn wrap(p: *Proc, d: u1, t: *Track, m: usize, rate: f32) void {
        const mk = &t.marks;
        if (!mk.looping.load(.monotonic) or p.fade[d] != null or p.over[d] != 0) return;
        const a = mk.loop_in.load(.monotonic);
        const b = mk.loop_out.load(.monotonic);
        const h = p.heads[d];
        const reach = fixed(@as(f64, @floatFromInt(m + p.fade_len)) * @as(f64, @max(rate, 0)));
        if (h < a or h + reach < b) return;
        const len = wholeFrames(0, b - a);
        const to = h -| ((h + reach - b) / len + 1) * len;
        const g = t.beatGrid();
        if (g.ok()) p.unrolled[d] += g.at(frameOf(h)) - g.at(frameOf(to));
        p.jump(d, to);
    }

    /// Render `out.len / channels` frames. Realtime-safe: no allocation, no
    /// locks, no blocking.
    pub fn render(p: *Proc, e: *Engine, out: []f32, channels: usize) void {
        for (&p.vin, &e.decks) |*v, *k| v.* = k.vinyl.on.load(.monotonic);
        const now: i64 = if (p.test_now) |c| c else if (p.vin[0] or p.vin[1]) @intCast(std.Io.Timestamp.now(e.io, .awake).toNanoseconds()) else 0;
        p.apply(e);
        for (0..2) |d| if (p.level_due[d]) p.loadLevel(e, @intCast(d));
        var from: [2]f64 = undefined;
        for (&from, 0..) |*f, d| f.* = p.place(@intCast(d));
        var par = Params.read(e, p.playing);
        for (&p.vsteady, &e.decks, p.vin) |*v, *k, on| v.* = on and if (k.vinyl.get()) |s| s.steady != 0 else v.*;
        // A hand on the record, or a scratch, is heard as the record turns;
        // so is a record not playing, which the stretcher would not.
        for (&par.keylock, 0..) |*k, d| if ((p.vin[d] and !(p.vsteady[d] and p.playing[d])) or p.scratching(@intCast(d)) or scratchOn(&par, @intCast(d))) {
            k.* = false;
        };
        // The pitch effect: the key lock's stretcher transposes.
        inline for (0..2) |d| {
            const by: f32 = if (p.vin[d]) 1 else effects.transpose(par.fx[d][pitch_fx]);
            if (by != p.shift[d]) {
                for (&p.stretch[d]) |*s| s.setTransposeFactor(by, 0);
                p.shift[d] = by;
            }
            if (by != 1) par.keylock[d] = true;
        }
        const split = e.split.load(.monotonic);
        const trim = mixer.perDeck(par.trim[0], par.trim[1]);
        const key = mixer.perDeck(@floatFromInt(@intFromBool(par.keylock[0])), @floatFromInt(@intFromBool(par.keylock[1])));
        var peaks: Peaks = .{ .deck = @splat(0), .master = 0, .hot = 0 };

        const frames = out.len / channels;
        // On the stack: in `p`, its stores could be the smoothers' state.
        var post: [2][chunk]effects.V2 = undefined;
        var at: usize = 0;
        while (at < frames) : (at += chunk) {
            const m = @min(chunk, frames - at);
            // Settle the key-lock crossfade so a deck fully on one side skips the other.
            const km = &p.s_keymix.current;
            km.* = @select(f32, @abs(km.* - key) < @as(V4, @splat(1e-4)), key, km.*);
            const mix_now: [4]f32 = km.*;
            p.planStep(e, &par, m);
            inline for (0..2) |d| p.leapStep(e, d, m);
            const gain = mixer.perDeck(par.gain[0], par.gain[1]);
            var eq: [3]V4 = undefined;
            for (&eq, 0..) |*v, band| v.* = mixer.perDeck(par.eq[0][band], par.eq[1][band]);
            const rates = p.follow(e, &par, m);
            inline for (0..2) |d| p.scratchFx(d, &par, m, rates[d] orelse 1 + par.pitch[d]);
            const t = now + @as(i64, @intFromFloat(@as(f64, @floatFromInt(at)) / p.sr * 1e9));
            var turns: [2]?Ramp = undefined;
            inline for (0..2) |d| p.rejoinStep(e, d, m);
            inline for (0..2) |d| turns[d] = if (p.scr[d]) |*s| (if (s.hand == null) p.scratchStep(s, p.place(d), m) else p.shaken(e, s, d, now, t, m)) else p.record(e, d, now, t);
            const filtering = p.filter.begin(par.filter, m);
            var fx_on = false;
            inline for (0..2) |d| fx_on = p.fx[d].begin(par.fx[d], p.clock(d, m), m) or fx_on;
            inline for (0..2) |d| p.deck(d, &par, m, rates[d], turns[d], mix_now[2 * d] < 1 or !par.keylock[d], mix_now[2 * d] > 0 or par.keylock[d]);
            inline for (0..2) |d| p.cutStep(d, m);
            for (0..2) |d| if (p.throws.taken[d] != 0) {
                // Unless pressed again since.
                _ = e.decks[d].stem_throw.cmpxchgStrong(p.throws.taken[d], 0, .monotonic, .monotonic);
                par.stem_throw[d] = 0;
                p.throws.taken[d] = 0;
            };

            const l: Levels = .{ .key = key, .trim = trim, .eq = eq, .gain = gain, .filtering = filtering, .xfade = par.xfade, .master = par.master };
            const o = out[at * channels ..];
            if (!fx_on) {
                if (split) p.pass(true, .both, &post, m, l, o, channels, &peaks) else p.pass(false, .both, &post, m, l, o, channels, &peaks);
                inline for (0..2) |d| p.fx[d].run(post[d][0..m]);
                continue;
            }
            if (split) p.pass(true, .strip, &post, m, l, o, channels, &peaks) else p.pass(false, .strip, &post, m, l, o, channels, &peaks);
            inline for (0..2) |d| p.fx[d].run(post[d][0..m]);
            if (split) p.pass(true, .out, &post, m, l, o, channels, &peaks) else p.pass(false, .out, &post, m, l, o, channels, &peaks);
        }

        const deck_peak: [4]f32 = peaks.deck;
        for (0..2) |d| {
            if (p.tracks[d]) |t| {
                const end = t.frames << fp_shift;
                if (p.heads[d] >= end) {
                    p.heads[d] = end;
                    p.playing[d] = false;
                    if (!p.vin[d]) p.over[d] = @min(p.over[d], 0);
                }
            }
            e.decks[d].playing.store(p.playing[d], .monotonic);
            e.decks[d].playhead.store(p.heads[d], .monotonic);
            e.decks[d].outside.store(@floatCast(p.over[d]), .monotonic);
            const moved = (p.place(@intCast(d)) - from[d]) / @as(f64, @floatFromInt(@max(frames, 1)));
            // A loop or a cue jumps; that is not a rate.
            if (@abs(moved) < 8) e.decks[d].rate.store(@floatCast(moved), .monotonic);
            e.meters[d].bump(@max(deck_peak[2 * d], deck_peak[2 * d + 1]));
        }
        e.meters[2].bump(if (split) @reduce(.Max, peaks.deck) else peaks.master);
        // Held rather than taken: each page reads it alike.
        if (peaks.hot >= p.hot or p.hot_left <= frames) {
            p.hot = peaks.hot;
            p.hot_left = @intFromFloat(p.sr * hot_secs);
        } else p.hot_left -= frames;
        e.master_hot.store(p.hot, .monotonic);
        if (!split) e.rec.put(out, channels);
    }

    /// Where deck `d` is in its beats over the `m` frames just rendered,
    /// for its effects.
    fn clock(p: *Proc, d: u1, m: usize) effects.Clock {
        const t = p.tracks[d] orelse return .{ .frames_per_beat = p.fpb[d] };
        const f = p.line(d);
        var beat: f64 = undefined;
        var period: f64 = undefined;
        const g = t.beatGrid();
        if (g.ok()) {
            beat = g.at(f);
            period = g.period(beat);
            beat += p.unrolled[d];
        } else {
            const bpm: f64 = if (t.bpm() > 0) t.bpm() else 120;
            period = @as(f64, @floatFromInt(t.sample_rate)) * 60 / bpm;
            beat = f / period;
        }
        const rate: f64 = if (!p.playing[d]) 0 else if (p.scr[d]) |s| (if (s.ghost != null) @abs(s.pace) else 0) else @abs(p.rate_now[d]);
        if (rate > 0.05) p.fpb[d] = @floatCast(period / rate);
        const per_frame = rate / period;
        return .{ .beat = beat - per_frame * @as(f64, @floatFromInt(m)), .per_frame = per_frame, .frames_per_beat = p.fpb[d] };
    }

    /// The rates that put the follower on the leader's beats at the end of
    /// the next `m` frames, and the leader's while the tempo glides; null for
    /// a deck that plays at its pitch fader. Lines the follower up first if it
    /// has just been locked, started or moved.
    fn follow(p: *Proc, e: *Engine, par: *const Params, m: usize) [2]?f32 {
        const out: [2]?f32 = .{ null, null };
        defer {
            p.moved = .{ false, false };
            p.realign = false;
        }
        p.nudge = .{ 1, 1 };
        // Read every chunk: a handover swaps the decks mid-render.
        const f: u1 = if (e.decks[1].sync.load(.monotonic)) 1 else if (e.decks[0].sync.load(.monotonic)) 0 else return p.unlock(out);
        const l = 1 - f;
        const ft = p.tracks[f] orelse return p.unlock(out);
        const lt = p.tracks[l] orelse return p.unlock(out);
        const fg = ft.beatGrid();
        const lg = lt.beatGrid();
        if (!par.playing[f] or !par.playing[l] or !fg.ok() or !lg.ok()) return p.unlock(out);

        // Where each deck is on its grid, and in beats played: counting the
        // beats its loops and jumps took it back.
        var pos: [2]f64 = undefined;
        pos[f] = fg.at(p.line(f));
        pos[l] = lg.at(p.line(l));
        var beat: [2]f64 = .{ pos[0] + p.unrolled[0], pos[1] + p.unrolled[1] };
        // A record-driven leader's motor speed: its hands on the record
        // should not take the follower along.
        const l_rate: f64 = if (p.vin[l]) 1 + par.pitch[l] else 1 + p.s_pitch[l].current;
        // The follower's rate per the leader's: whole-track tempi when known,
        // as a beat tracker's stray beats would swing a motor.
        const span: f64 = if (lt.bpm() > 0 and ft.bpm() > 0)
            lt.bpm() / ft.bpm()
        else
            fg.period(pos[f]) / lg.period(pos[l]);
        if (!p.locked) {
            // Half or double time when that is closer to the leader's tempo.
            const r = l_rate * span;
            p.ratio = if (r > std.math.sqrt2) 0.5 else if (r < std.math.sqrt1_2) 2 else 1;
        }
        if (!p.locked or p.moved[f] or p.moved[l] or p.realign) {
            // Line up by moving whichever deck just moved, else the follower:
            // on the other's bars when both have them, else on its beats.
            const span_f = barSpan(ft, lt, pos[f], pos[l], p.ratio);
            var err = sync.phase(beat[f] - p.ratio * beat[l]);
            if (span_f > 1) {
                const xf = ft.inBar(pos[f]).?.at;
                const xl = lt.inBar(pos[l]).?.at;
                const k = @round(xf - p.ratio * xl - err);
                err += k - span_f * @round(k / span_f);
            }
            const who: u1 = if (p.moved[l] and !p.moved[f] and !p.realign) l else f;
            const grid = if (who == f) fg else lg;
            const one = if (who == f) span_f else span_f / p.ratio;
            var to = pos[who] + if (who == f) -err else err / p.ratio;
            // A beat later rather than before the track's start.
            while (grid.frameAt(to) < 0) to += one;
            beat[who] += to - pos[who];
            pos[who] = to;
            p.jump(who, fixed(grid.frameAt(to)));
            p.locked = true;
        }
        if (p.pending_glide) |g| {
            p.pending_glide = null;
            if (g.to == f) p.glide = .{ .start = beat[l], .beats = g.beats, .rate0 = l_rate };
        }

        var rates = out;
        var lr: f64 = l_rate;
        if (p.glide) |*g| {
            // Ridden by hand, as far as the plan is; let go, on from there.
            if (p.ride_x) |q| g.start = beat[l] - q * g.beats;
            // From the leader's tempo to the follower's own, by whole-track
            // tempi when known (`span`): a stray beat would send it flying.
            const x = sync.smoothstep((beat[l] - g.start) / g.beats);
            lr = (1 - x) * g.rate0 + x / (p.ratio * span);
            if (x >= 1) {
                p.glide = null;
                p.ratio = 1 / p.ratio;
                p.setRate(e, f, 1);
                p.setRate(e, l, @floatCast(lr));
                e.setSync(l, true);
                return out;
            }
            p.setRate(e, l, @floatCast(lr));
            // Its motor glides; the record then takes the deck along.
            if (!p.vin[l]) rates[l] = @floatCast(lr);
        }
        // Where the leader will be, and so the follower should be.
        const mf: f64 = @floatFromInt(m);
        const l_beats = lg.at(p.place(l) + mf * lr) - pos[l];
        const f_end = pos[f] - sync.phase(beat[f] - p.ratio * beat[l]) + p.ratio * l_beats;
        const need = (fg.frameAt(f_end) - p.place(f)) / mf;
        // The beats lined up by a nudge, around the tempo `span` gives.
        const tempo = p.ratio * lr * span;
        if (p.vin[f]) {
            const motor = p.ratio * lr * span;
            const rate = std.math.clamp(need, motor * (1 - max_nudge), motor * (1 + max_nudge));
            // Its motor at the leader's tempo, and the beats lined up on top
            // of where the record takes it.
            p.setRate(e, f, @floatCast(motor));
            p.nudge[f] = @floatCast(rate / motor);
            return rates;
        }
        rates[f] = @floatCast(std.math.clamp(need, tempo * (1 - max_nudge), tempo * (1 + max_nudge)));
        p.setRate(e, f, rates[f].?);
        return rates;
    }

    /// Where a deck the engine drives is headed, as if its pitch fader were
    /// there: it stays there when the engine lets go.
    fn setRate(p: *Proc, e: *Engine, d: u1, rate: f32) void {
        p.s_pitch[d].current = rate - 1;
        e.decks[d].pitch.store(rate - 1, .monotonic);
    }

    fn unlock(p: *Proc, out: [2]?f32) [2]?f32 {
        p.locked = false;
        p.glide = null;
        p.pending_glide = null;
        return out;
    }

    /// A double on a record: the other deck played on while the motor got
    /// the record going, so once it turns at its speed the deck jumps to
    /// where the other is.
    fn rejoinStep(p: *Proc, e: *Engine, comptime d: u1, m: usize) void {
        if (p.rejoin[d] == 0) return;
        p.rejoin[d] -|= @intCast(m);
        const t = p.tracks[d] orelse return;
        if (p.tracks[1 - d] == null or !p.vin[d] or !p.playing[d] or !p.playing[1 - d]) {
            p.rejoin[d] = 0;
            return;
        }
        const s = e.decks[d].vinyl.get() orelse return;
        if (s.steady == 0) return;
        p.rejoin[d] = 0;
        p.seek(d, t, @min(p.heads[1 - d], @as(u64, t.frames) << fp_shift));
        p.vpos[d] = null;
    }

    /// The rates across the next chunk that take deck `d` where its
    /// record is at `t` (ns; the render started at `now`): the record's
    /// speed, plus what the deck lags behind it, made up within
    /// `hand_catch_up` while a hand moves the record and `motor_catch_up`
    /// while the motor turns it, so that the motor's wobble is not heard.
    /// Null unless a record drives the deck.
    fn record(p: *Proc, e: *Engine, d: u1, now: i64, t: i64) ?Ramp {
        if (!p.vin[d]) {
            p.vpos[d] = null;
            return null;
        }
        const s = e.decks[d].vinyl.get() orelse return .{ .r0 = p.vrate[d], .r1 = p.vrate[d] };
        var r = if (s.steady != 0) s.steady else s.rate;
        // No step for longer than the sensor ever waits while it turns: it
        // turns slower than one step in that while.
        const quiet = @as(f64, @floatFromInt(now - s.at)) / 1e9 - max_quiet;
        if (quiet > held_after) r = 0 else if (quiet > 0 and @abs(r) * quiet > s.step) r = std.math.copysign(s.step / quiet, r);
        const pos = (s.pos + r * @max(0, @as(f64, @floatFromInt(t - s.at)) / 1e9)) * p.sr;
        switch (p.vhold[d]) {
            .none => {},
            .braking => if (@abs(r) < audible_rate) {
                p.vhold[d] = .resting;
            },
            .resting => if (@abs(r) > hand_rate) {
                p.vhold[d] = .none;
            },
        }
        if (p.vhold[d] != .none) {
            p.vpos[d] = pos;
            p.vback[d] = 0;
            p.vrate[d] = 0;
            return .{ .r0 = 0, .r1 = 0 };
        }
        const last = p.vpos[d] orelse blk: {
            p.vback[d] = 0;
            p.vrate[d] = @floatCast(r);
            break :blk pos;
        };
        p.vpos[d] = pos;
        p.vback[d] += pos - last;
        // Far behind (a stall): start over from here.
        if (@abs(p.vback[d]) > 0.25 * p.sr) p.vback[d] = 0;
        const catch_up: f64 = if (s.steady != 0) motor_catch_up else hand_catch_up;
        const r1: f32 = @floatCast(std.math.clamp(r + p.vback[d] / (catch_up * p.sr), -max_scratch, max_scratch));
        defer p.vrate[d] = r1;
        return .{ .r0 = p.vrate[d], .r1 = r1 };
    }

    /// Advances deck `d` by `m` frames into `dry` (varispeed) and `wet`
    /// (stretched), each zeros when not needed, fading from what it played
    /// before a jump. `follow_rate` overrides the pitch fader for the whole
    /// chunk, and `turn`, a record, both.
    const Part = enum { strip, out, both };
    const Levels = struct { key: V4, trim: V4, eq: [3]V4, gain: V4, filtering: bool, xfade: f32, master: f32 };
    /// `hot`: the master's before its clip.
    const Peaks = struct { deck: V4, master: f32, hot: f32 };

    /// A chunk's frames up to the effects (`.strip`) into `post`, from
    /// `post` on (`.out`), or both in one go (`.both`, no effect sounding;
    /// `post` kept for the repeats). Split: the filter alone, each deck to
    /// its own pair; else the channel strip, the crossfader and the master.
    inline fn pass(p: *Proc, comptime split: bool, comptime part: Part, post: *[2][chunk]effects.V2, m: usize, l: Levels, out: []f32, channels: usize, peaks: *Peaks) void {
        var peak = peaks.deck;
        var mpeak = peaks.master;
        var hot = peaks.hot;
        for (0..m) |j| {
            var x: V4 = undefined;
            if (part == .out) {
                x = .{ post[0][j][0], post[0][j][1], post[1][j][0], post[1][j][1] };
            } else {
                x = .{ p.dry[0][2 * j], p.dry[0][2 * j + 1], p.dry[1][2 * j], p.dry[1][2 * j + 1] };
                const w: V4 = .{ p.wet[0][2 * j], p.wet[0][2 * j + 1], p.wet[1][2 * j], p.wet[1][2 * j + 1] };
                x += (w - x) * p.s_keymix.next(l.key);
                x *= p.s_trim.next(l.trim);
                if (!split) x = p.iso.process(x, p.s_eq[0].next(l.eq[0]), p.s_eq[1].next(l.eq[1]), p.s_eq[2].next(l.eq[2]));
                if (l.filtering) x = p.filter.process(x);
                if (!split) x *= p.s_gain.next(l.gain);
                post[0][j] = .{ x[0], x[1] };
                post[1][j] = .{ x[2], x[3] };
            }
            if (part == .strip) continue;
            peak = @max(peak, @abs(x));
            if (split) {
                writeDecks(out[j * channels ..][0..channels], x);
                continue;
            }
            const xg = mixer.xfadeGains(p.s_xfade.next(l.xfade));
            const y = x * mixer.perDeck(xg[0], xg[1]);
            const mst = p.s_master.next(l.master);
            const pre_l = (y[0] + y[2]) * mst;
            const pre_r = (y[1] + y[3]) * mst;
            hot = @max(hot, @max(@abs(pre_l), @abs(pre_r)));
            const out_l = mixer.softClip(pre_l);
            const out_r = mixer.softClip(pre_r);
            mpeak = @max(@max(mpeak, @abs(out_l)), @abs(out_r));
            writeFrame(out[j * channels ..][0..channels], out_l, out_r);
        }
        peaks.* = .{ .deck = peak, .master = mpeak, .hot = hot };
    }

    inline fn deck(p: *Proc, comptime d: u1, par: *const Params, m: usize, follow_rate: ?f32, turn: ?Ramp, need_dry: bool, need_wet: bool) void {
        const dry = p.dry[d][0 .. 2 * m];
        const wet = p.wet[d][0 .. 2 * m];
        const t = p.tracks[d] orelse {
            for (0..m) |_| _ = p.s_pitch[d].next(par.pitch[d]);
            @memset(dry, 0);
            @memset(wet, 0);
            p.cursor[d] = null;
            p.fade[d] = null;
            return;
        };
        const playing = p.playing[d];
        const heard = playing or turn != null;
        if (heard) p.wrap(d, t, m, if (turn) |r| r.r1 else follow_rate orelse 1 + p.s_pitch[d].current);
        var mix: ?StemMix = null;
        if (t.stems.load(.acquire)) |st| {
            // Stems still coming are mixed only where the frames read are in.
            const ones: V4 = @splat(1);
            const reach = 1 << 15;
            const at: u64 = @intFromFloat(frameOf(p.heads[d]));
            var usable = st.covers(at -| reach, at + reach + 8 * m);
            if (p.fade[d]) |f| if (f.head) |x| {
                const old: u64 = @intFromFloat(frameOf(x));
                usable = usable and st.covers(old -| reach, old + reach + 8 * m);
            };
            if (!usable) p.stem_g[d] = ones;
            const target = if (usable) par.stems[d] else ones;
            const g0 = p.stem_g[d];
            var g1 = target + (g0 - target) * @as(V4, @splat(std.math.pow(f32, p.stem_decay, @floatFromInt(m))));
            if (@reduce(.Max, @abs(g1 - target)) < 1e-4) g1 = target;
            p.stem_g[d] = g1;
            if (@reduce(.Or, g0 != ones) or @reduce(.Or, g1 != ones)) mix = .{
                .track = t.samples,
                .stems = .{ st.parts[0].samples, st.parts[1].samples, st.parts[2].samples },
                .unit = .{ st.parts[0].unit, st.parts[1].unit, st.parts[2].unit },
                .g0 = g0,
                .step = (g1 - g0) / @as(V4, @splat(@floatFromInt(m))),
                .g1 = g1,
                .target = target,
            };
            // The stretcher was fed ahead with the levels it expected: start
            // it over from the playhead with the new ones.
            if (@reduce(.Or, target != p.stem_target[d])) {
                if (need_wet and playing and p.fade[d] == null and p.cursor[d] != null) p.jump(d, p.heads[d]);
                // An echo still going fades out under what comes back.
                if (p.throws.now[d]) |*th| th.stopAt(@intFromFloat(@floor(frameOf(p.heads[d]))));
                const asked = par.stem_throw[d];
                if (asked != 0 and asked == throw_asked | stemBits(target)) {
                    if (p.throwOf(d, t, st, par, p.stem_target[d] - target)) |th| p.throws.now[d] = th;
                    p.throws.taken[d] = asked;
                }
                p.stem_target[d] = target;
            }
            if (p.throws.now[d]) |*th| if (p.place(d) >= @as(f64, @floatFromInt(th.end()))) {
                p.throws.now[d] = null;
            };
            if (mix) |*x| x.throw = if (p.throws.now[d]) |*th| th else null;
        }
        const end = t.frames << fp_shift;
        const h0 = p.heads[d];
        const fade0 = p.fade[d];
        var fh: ?u64 = if (fade0) |f| f.head else null;
        const done = if (fade0) |f| f.done else 0;
        const fade_throw: ?*const stretch.Throw = if (p.fade[d] != null) (if (p.throws.fading[d]) |*th| th else null) else null;

        var rate: f32 = 1;
        var turned: f64 = 0;
        const per_frame: f32 = if (turn) |r| (r.r1 - r.r0) / @as(f32, @floatFromInt(m)) else 0;
        for (0..m) |j| {
            var level: f32 = 1;
            if (turn) |r| {
                const v = r.r0 + per_frame * @as(f32, @floatFromInt(j + 1));
                turned += v;
                // A record barely turning is silent, as on a turntable.
                level = @min(1, @abs(v) / audible_rate);
                rate = v * p.nudge[d];
            } else rate = follow_rate orelse 1.0 + p.s_pitch[d].next(par.pitch[d]);
            var y: [2]f32 = .{ 0, 0 };
            const h = p.heads[d];
            const coef = if (mix) |*x| x.at(j) else undefined;
            if (heard) {
                const inside = p.over[d] == 0 and h < end;
                if (need_dry and inside) y = if (mix) |*x| p.readStems(x, x.throw, coef, h) else p.kernel.read(t.samples, h);
                if (turn != null or p.over[d] != 0) p.spin(d, rate, end) else if (inside) p.heads[d] = advance(h, rate);
            }
            if (fade0 != null) {
                var o: [2]f32 = .{ 0, 0 };
                if (fh) |*x| if (x.* < end) {
                    if (need_dry) o = if (mix) |*a| p.readStems(a, fade_throw, coef, x.*) else p.kernel.read(t.samples, x.*);
                    x.* = advance(x.*, rate);
                };
                const g = p.share(done + j);
                y = .{ o[0] + (y[0] - o[0]) * g, o[1] + (y[1] - o[1]) * g };
            }
            dry[2 * j] = y[0] * level;
            dry[2 * j + 1] = y[1] * level;
        }
        if (turn != null) p.vback[d] -= turned;
        p.rate_now[d] = rate;

        if (!need_wet) {
            @memset(wet, 0);
            p.cursor[d] = null;
            if (p.fade[d]) |*f| f.cursor = null;
        } else {
            const r: f64 = rate;
            const log_decay = @log(@as(f64, p.stem_decay)) / @max(r, 0.01);
            if (playing and p.over[d] == 0) p.stretchOne(d, p.cur[d], t, mix, log_decay, h0, p.heads[d], &p.cursor[d], wet, m, r) else {
                @memset(wet, 0);
                p.cursor[d] = null;
            }
            if (p.fade[d]) |*f| {
                const old = p.fade_wet[0 .. 2 * m];
                var fmix = mix;
                if (fmix) |*x| x.throw = fade_throw;
                if (fade0.?.head) |start| p.stretchOne(d, 1 - p.cur[d], t, fmix, log_decay, start, fh.?, &f.cursor, old, m, r) else @memset(old, 0);
                for (0..m) |j| {
                    const g = p.share(done + j);
                    for (0..2) |c| wet[2 * j + c] = old[2 * j + c] + (wet[2 * j + c] - old[2 * j + c]) * g;
                }
            }
        }
        if (p.fade[d]) |*f| {
            f.head = fh;
            f.done += m;
            if (f.done >= p.fade_len) p.fade[d] = null;
        }
    }

    /// Stretcher `which` of deck `d`, playing from `from` to `to` (fixed
    /// point), into `m` frames of `out`.
    fn stretchOne(p: *Proc, d: u1, which: u1, t: *const Track, stems: ?StemMix, log_decay: f64, from: u64, to: u64, cursor: *?i64, out: []f32, m: usize, r: f64) void {
        const s = &p.stretch[d][which];
        const mix: ?stretch.Mix = if (stems) |x| .{
            .stems = x.stems,
            .now = x.weights(x.g1),
            .target = x.weights(x.target),
            .head = frameOf(to),
            .log_decay = log_decay,
            .throw = x.throw,
        } else null;
        const src: stretch.Source = .{ .samples = t.samples, .mix = if (mix) |*x| x else null };
        const c = cursor.* orelse s.restart(src, frameOf(from), r);
        // Fed ahead of the playhead by the stretcher's latency, so its output
        // lines up with the varispeed path.
        const target: i64 = @intFromFloat(@floor(frameOf(to)) + @round(s.lead(r)));
        const n: usize = @intCast(@max(0, target - c));
        s.process(.{ .samples = t.samples, .mix = src.mix, .start = c }, n, out, m);
        cursor.* = c + @as(i64, @intCast(n));
    }

    /// The new stream's share `k` frames into a fade.
    inline fn share(p: *const Proc, k: usize) f32 {
        return if (k < p.fade_len) p.ramp[k] else 1;
    }

    /// The stems `off` turned off on deck `d`, echoing out of the stretch of
    /// the track the echo's beats long that just played.
    fn throwOf(p: *const Proc, d: u1, t: *const Track, st: *const Stems, par: *const Params, off: V4) ?stretch.Throw {
        const gone = @max(off, @as(V4, @splat(0)));
        if (@reduce(.Max, gone) < 0.01) return null;
        const at = frameOf(p.heads[d]);
        const beats: f64 = par.fx[d][@intFromEnum(effects.Kind.echo)].beats;
        const g = t.beatGrid();
        const len: i64 = @intFromFloat(@round(if (g.ok()) beats * g.period(g.at(at)) else 0.5 * p.sr));
        const c = coefficients(gone);
        const w: [4]f32 = .{ c[0], c[1] * st.parts[0].unit, c[2] * st.parts[1].unit, c[3] * st.parts[2].unit };
        const from = @as(i64, @intFromFloat(@floor(at))) - len;
        return .init(from, len, w, throw_fb, throw_floor, @floatCast(throw_edge_secs * p.sr));
    }

    /// The mix at `h`, and the throw's tap there.
    inline fn readStems(p: *const Proc, x: *const StemMix, th: ?*const stretch.Throw, coef: [4]f32, h: u64) [2]f32 {
        const y = p.kernel.readMix(x.track, x.stems, coef, h);
        const e = p.thrown(x, th orelse return y, h);
        return .{ y[0] + e[0], y[1] + e[1] };
    }

    /// The throw's tap at `h`, read as the mix is.
    fn thrown(p: *const Proc, x: *const StemMix, th: *const stretch.Throw, h: u64) [2]f32 {
        const tp = th.tap(@intCast(h >> fp_shift)) orelse return .{ 0, 0 };
        var w: [4]f32 = th.w;
        for (&w) |*v| v.* *= tp.level;
        return p.kernel.readMix(x.track, x.stems, w, h - (@as(u64, @intCast(tp.back)) << fp_shift));
    }
};

/// A chunk of a deck with its stems mixed in: the levels move from `g0` to
/// `g1` across it, toward `target`.
const StemMix = struct {
    track: []const f32,
    /// Drums, bass, vocals, each sample worth its `unit`.
    stems: [3][]const i16,
    unit: [3]f32,
    g0: V4,
    step: V4,
    g1: V4,
    target: V4,
    throw: ?*const stretch.Throw = null,

    inline fn at(x: *const StemMix, j: usize) [4]f32 {
        return x.weights(x.g0 + x.step * @as(V4, @splat(@floatFromInt(j + 1))));
    }

    /// Weights of the track and of each stem's samples.
    inline fn weights(x: *const StemMix, g: V4) [4]f32 {
        const c = coefficients(g);
        return .{ c[0], c[1] * x.unit[0], c[2] * x.unit[1], c[3] * x.unit[2] };
    }
};

/// Stem levels (drums, bass, vocals, other) as weights of the track, drums,
/// bass and vocals: "other" is the track less the three.
inline fn coefficients(g: V4) [4]f32 {
    return .{ g[3], g[0] - g[3], g[1] - g[3], g[2] - g[3] };
}

/// The most a follower's rate strays from the leader's tempo to close a
/// phase error.
const max_nudge = 0.02;

/// A record-driven deck makes up the frames it lags behind its record
/// within this many seconds while a hand moves the record...
const hand_catch_up = 0.02;
/// ...and while the motor turns it: the Rane's wobbles once a turn, ±1
/// step (0.5 ms), which this makes ±0.03% of speed instead of ±0.2%.
const motor_catch_up = 2.0;
/// Its sensor reports every 1-3 ms while the record turns, the last step
/// up to 3 ms before (Rane ONE, measured).
const max_quiet = 0.004;
/// No step for this much longer and it is held still.
const held_after = 0.02;
/// Fastest a hand plays a record, either way.
const max_scratch = 20;
/// A record turning slower than this fades out.
const audible_rate = 0.05;
/// Stopped at the cue, the Rane's record bounces back ~40 ms at under 0.1x
/// (measured); a hand turns it faster.
const hand_rate = 0.25;
/// CUE on a paused deck this near its cue point plays from it, else sets it.
const cue_slack = 0.02;

const Hold = enum { none, braking, resting };

/// A record-driven deck's rate across a chunk: from `r0` to `r1`.
const Ramp = struct { r0: f32, r1: f32 };

/// `h` moved by `rate` frames, either way, within 0 and the fixed-point range.
inline fn advance(h: u64, rate: f32) u64 {
    const s: i64 = @intFromFloat(rate * @as(f32, @floatFromInt(fp_one)));
    return if (s >= 0) h +| @as(u64, @intCast(s)) else h -| @as(u64, @intCast(-s));
}

/// A plan ridden by hand goes from end to end no quicker than this.
const ride_secs = 0.25;

/// Jumps, loops, starts and stops fade across this long.
const fade_secs = 0.005;
/// How long a record-driven double waits for its motor (Proc.rejoin).
const rejoin_secs = 3.0;
const max_fade = 1024;

/// The stems presets turned off, echoing out (Deck.stem_echo).
const Throws = struct {
    now: [2]?stretch.Throw = .{ null, null },
    /// What the stream fading out after a jump echoes.
    fading: [2]?stretch.Throw = .{ null, null },
    /// The `stem_throw` a deck's echo came from, to take back after the chunk.
    taken: [2]u8 = .{ 0, 0 },
};

const Fade = struct {
    /// Where the stream fading out plays; null for silence.
    head: ?u64,
    cursor: ?i64,
    /// Frames of the fade done.
    done: usize = 0,
};

/// A plan armed or running, and what it did to the decks' controls.
/// Whether scratch session `s`'s fader is open `j + 1` frames into the
/// `m` just played.
/// How far the record comes back from the furthest it went, in strokes,
/// to be a turn: less is the hand trembling.
const turn_by = 0.02;

/// The fader under a hand a frame on, the record at `x` (frames) and the
/// clock `beat` beats on.
fn handGate(s: *Scr, h: *const scratch.Hand, x: f64, beat: f64) f32 {
    const u = (x - s.cue) / (scratch.stroke * s.size * s.fpb);
    // A shake added is no turn.
    const by = turn_by + 2 * h.amp / scratch.stroke;
    const way: f64 = @floatFromInt(s.way);
    if (s.way == 0) {
        if (@abs(u - s.u0) >= by) {
            s.way = if (u > s.u0) 1 else -1;
            s.k = h.next(0, s.way);
            s.far = u;
        }
    } else if ((u - s.far) * way > 0) {
        s.far = u;
    } else if ((s.far - u) * way > by) {
        // A turn: the technique's next stroke that goes the new way.
        s.way = -s.way;
        s.u0 = s.far;
        s.far = u;
        s.k = h.next(s.k + 1, s.way);
        s.fired = 0;
    }
    if (h.beat) {
        const t = &scratch.library[s.held.?];
        return @floatFromInt(@intFromBool(t.isOpen(@mod(beat, t.beats()))));
    }
    const st = &h.strokes[s.k];
    const p = std.math.clamp((u - s.u0) / st.len, 0, 0.9999);
    if (s.way != 0) for (st.marks[0..st.n_marks], 0..) |mk, i| {
        const bit = @as(u16, 1) << @intCast(i);
        if (s.fired & bit == 0 and p >= mk.at) {
            s.fired |= bit;
            s.hold = mk.beats / s.per;
            s.tap = mk.open;
        }
    };
    if (s.hold > 0) {
        s.hold -= 1;
        return @floatFromInt(@intFromBool(s.tap));
    }
    return @floatFromInt(@intFromBool(st.isOpen(p)));
}

fn gate(s: *const Scr, j: usize, m: usize) f32 {
    return @floatFromInt(@intFromBool(scratch.open(&s.session, s.b0 + (s.b1 - s.b0) * @as(f64, @floatFromInt(j + 1)) / @as(f64, @floatFromInt(m)))));
}

/// A scratch session on a deck: its techniques, where the sound starts and
/// a beat of its track there, in frames, and the clock's beats into it at
/// the start and end of this chunk.

const Scr = struct {
    session: scratch.Session,
    cue: f64,
    fpb: f64,
    b0: f64 = 0,
    b1: f64 = 0,
    /// The rate it had the deck at by the end of the last chunk.
    rate: f32 = 0,
    /// Held from the scratch section: its technique; null: a plan's.
    held: ?u8 = null,
    /// Where the deck would be had it not been scratched, in frames, as
    /// its time goes on: it goes back there once the scratch ends. Null
    /// on a deck stopped.
    ghost: ?f64 = null,
    /// The rate that time goes at.
    pace: f64 = 1,
    /// How far each stroke takes the record, 1 as written.
    size: f64 = 1,
    /// A hand has the record: the technique as a hand plays it. The
    /// record plays the deck; this, the fader.
    hand: ?*const scratch.Hand = null,
    /// The deck's place as this chunk began.
    h0: f64 = 0,
    /// The hand's stroke: its way (0 until it moves), where it started and
    /// the furthest it went, in strokes from `cue`; the technique's stroke
    /// it plays.
    way: i2 = 0,
    u0: f64 = 0,
    far: f64 = 0,
    k: u8 = 0,
    /// The marks this stroke sounded; the one sounding, open or shut, and
    /// its frames left.
    fired: u16 = 0,
    tap: bool = false,
    hold: f64 = 0,
    /// The clock's beats a frame, and where it is in its beat.
    per: f64 = 0,
    ph: f64 = 0,
    /// Frames into its shake.
    shook: f64 = 0,
};

const PlanRun = struct {
    p: plan.Plan,
    /// The outgoing deck's grid beat it starts on, once known.
    at: ?f64,
    /// The outgoing deck's beats, counted on across loops, when it started.
    start: ?f64 = null,
    /// Each deck's controls when the plan first moved one of them.
    had: [2][plan.controls]f32 = undefined,
    /// What they go back to: `had`, or before an earlier plan stopped midway.
    back: [2][plan.controls]f32 = undefined,
    seen: [2]bool = .{ false, false },
    /// What it last set each control to; which it set, and which the DJ
    /// took back since.
    wrote: [2][plan.controls]f32 = undefined,
    set: [2]u16 = .{ 0, 0 },
    taken: [2]u16 = .{ 0, 0 },
    /// Done, the outgoing deck stopping.
    stopping: bool = false,
    /// Where the DJ's hand has it, 0 to 1 of its length; null: its beats.
    ride: ?f64 = null,
    /// Beats into it as ridden, and as run when not, to go on from.
    rb: f64 = 0,
    /// Let go: its beats run it on from `rb`.
    let_go: bool = false,
    /// The incoming deck's trim and EQ that match it to the outgoing one,
    /// once started; null: as they are, flat.
    match: ?Match = null,

    /// Deck `d`'s controls `b` beats into the plan, in `par` too: those the
    /// DJ moved since the plan had or set them are theirs from then on.
    fn move(r: *PlanRun, e: *Engine, par: *Params, d: u1, b: f64, left: *const Left) void {
        const k = &e.decks[d];
        const in = d == r.p.to;
        const fk = r.p.effect(in);
        if (!r.seen[d]) {
            for (&r.had[d], &r.back[d], 0..) |*v, *w, c| {
                const ctl: plan.Control = @enumFromInt(c);
                v.* = control(k, ctl, fk);
                const same = (ctl != .fx and ctl != .fx_amount) or left.fx == fk;
                w.* = if (left.mask >> @intCast(c) & 1 != 0 and v.* == left.wrote[c] and same) left.back[c] else v.*;
            }
            r.seen[d] = true;
        }
        for (0..plan.controls) |i| {
            const c: plan.Control = @enumFromInt(i);
            const bit = @as(u16, 1) << @intCast(i);
            if (r.taken[d] & bit != 0) continue;
            const x = plan.level(r.p, in, c, b) orelse continue;
            if (c == .trim and r.match == null) continue;
            const now = control(k, c, fk);
            if (now != if (r.set[d] & bit != 0) r.wrote[d][i] else r.had[d][i]) {
                r.taken[d] |= bit;
                continue;
            }
            const v = r.full(d, c) * x * r.tone(in, c, b);
            setControl(k, par, d, c, v, fk);
            r.wrote[d][i] = control(k, c, fk);
            r.set[d] |= bit;
        }
    }

    /// Deck `d`'s controls the plan set and the DJ left back as they were.
    fn restore(r: *PlanRun, e: *Engine, par: *Params, d: u1) void {
        const fk = r.p.effect(d == r.p.to);
        for (0..plan.controls) |i| {
            const bit = @as(u16, 1) << @intCast(i);
            if (r.set[d] & bit == 0 or r.taken[d] & bit != 0) continue;
            if (control(&e.decks[d], @enumFromInt(i), fk) != r.wrote[d][i]) continue;
            setControl(&e.decks[d], par, d, @enumFromInt(i), r.back[d][i], fk);
        }
    }

    /// The incoming deck at the outgoing one's level, flat, all stems.
    fn full(r: *const PlanRun, d: u1, c: plan.Control) f32 {
        return switch (c) {
            .fx, .fx_amount, .fx_beats => 1,
            .gain => r.had[1 - r.p.to][@intFromEnum(c)],
            .trim => if (d == r.p.to) r.match.?.trim else r.had[d][@intFromEnum(c)],
            else => if (d == r.p.to) 1 else r.had[d][@intFromEnum(c)],
        };
    }

    /// The incoming deck's EQ band `c` to the outgoing deck's tone, as much
    /// as that deck still sounds `b` beats in.
    fn tone(r: *const PlanRun, in: bool, c: plan.Control, b: f64) f32 {
        const m = r.match orelse return 1;
        if (!in) return 1;
        const band: usize = switch (c) {
            .low => 0,
            .mid => 1,
            .high => 2,
            else => return 1,
        };
        return std.math.pow(f32, m.eq[band], plan.presence(r.p, b));
    }

    /// Stopped midway: deck `d`'s effect as it was at once, not left on to
    /// ring or repeat.
    fn release(r: *PlanRun, e: *Engine, par: ?*Params, d: u1) void {
        const fk = r.p.effect(d == r.p.to) orelse return;
        for ([_]plan.Control{ .fx, .fx_amount, .fx_beats }) |c| {
            const i = @intFromEnum(c);
            const bit = @as(u16, 1) << @intCast(i);
            if (r.set[d] & bit == 0) continue;
            r.set[d] &= ~bit;
            if (r.taken[d] & bit != 0 or control(&e.decks[d], c, fk) != r.wrote[d][i]) continue;
            setControl(&e.decks[d], par, d, c, r.back[d][i], fk);
        }
    }

    /// Stopped midway: deck `d`'s controls it set and left short of where
    /// it ends them, as `l` to put back later.
    fn leave(r: *const PlanRun, e: *Engine, d: u1, l: *Left) void {
        const fk = r.p.effect(d == r.p.to);
        if (fk != null) l.fx = fk;
        for (0..plan.controls) |i| {
            const bit = @as(u16, 1) << @intCast(i);
            if (r.set[d] & bit == 0) continue;
            l.mask &= ~bit;
            if (r.taken[d] & bit != 0 or control(&e.decks[d], @enumFromInt(i), fk) != r.wrote[d][i]) continue;
            const c: plan.Control = @enumFromInt(i);
            const end = if (d == r.p.to) r.full(d, c) * (plan.level(r.p, true, c, r.p.len()) orelse 1) else r.back[d][i];
            if (r.wrote[d][i] == end) continue;
            l.mask |= bit;
            l.back[i] = r.back[d][i];
            l.wrote[i] = r.wrote[d][i];
        }
    }
};

const Match = struct { trim: f32, eq: [3]f32 };

/// The furthest a match moves a trim or an EQ band, dB: the knobs' top.
const match_db = 6;

/// The trim and EQ that match track `in` to `out` playing at trim
/// `out_trim`; null without both measured.
fn matchOf(out: *const Track, in: *const Track, out_trim: f32) ?Match {
    if (!out.analysed.load(.acquire) or !in.analysed.load(.acquire)) return null;
    const a = out.analysis.level orelse return null;
    const b = in.analysis.level orelse return null;
    var m: Match = .{ .trim = mixer.clamp(out_trim * fromDb(std.math.clamp(a.lufs - b.lufs, -24, match_db)), 0, 2), .eq = undefined };
    for (&m.eq, a.tone, b.tone) |*g, x, y| g.* = fromDb(std.math.clamp(x - y, -match_db, match_db));
    return m;
}

/// LUFS: club masters come down to it, quieter tracks up as far as their peaks allow.
pub const load_lufs = -10;
const hot_secs = 3;

/// Trim that brings `t` to `load_lufs`; 1 without its loudness measured.
fn loadTrim(t: *const Track) f32 {
    const l = t.analysis.level orelse return 1;
    var db = std.math.clamp(load_lufs - l.lufs, -24, match_db);
    // The mono mix's peak: a channel's can be a little higher.
    if (db > 0) db = @max(0, @min(db, -1 - t.analysis.peak_dbfs));
    return fromDb(db);
}

fn fromDb(db: f32) f32 {
    return std.math.pow(f32, 10, db / 20);
}

fn toDb(g: f32) f32 {
    return if (g > 0) 20 * @log10(g) else -120;
}

/// A deck's controls a plan stopped midway left moved: what each was, and
/// what the plan set it to.
const Left = struct {
    mask: u16 = 0,
    back: [plan.controls]f32 = undefined,
    wrote: [plan.controls]f32 = undefined,
    /// The effect `fx` and `fx_amount` are of.
    fx: ?effects.Kind = null,
};

const echo_fx = @intFromEnum(effects.Kind.echo);
const pitch_fx = @intFromEnum(effects.Kind.pitch);

/// `fk`: the plan's effect on that deck.
fn control(k: *const Deck, c: plan.Control, fk: ?effects.Kind) f32 {
    return switch (c) {
        .gain => k.gain.load(.monotonic),
        .trim => k.trim.load(.monotonic),
        .low => k.eq[eq_low].load(.monotonic),
        .mid => k.eq[eq_mid].load(.monotonic),
        .high => k.eq[eq_high].load(.monotonic),
        .drums, .bass, .vocals, .other => k.stems[stemOf(c)].load(.monotonic),
        .fx => if (fk) |x| @floatFromInt(@intFromBool(k.fx[@intFromEnum(x)].on.load(.monotonic))) else 0,
        .fx_amount => if (fk) |x| k.fx[@intFromEnum(x)].amount.load(.monotonic) else 0,
        .fx_beats => if (fk) |x| k.fx[@intFromEnum(x)].beats.load(.monotonic) else 0,
    };
}

/// Sets `par` too, when the render already read the controls.
fn setControl(k: *Deck, par: ?*Params, d: u1, c: plan.Control, v: f32, fk: ?effects.Kind) void {
    const f: usize = if (fk) |x| @intFromEnum(x) else if (c == .fx or c == .fx_amount or c == .fx_beats) return else 0;
    switch (c) {
        .gain => k.gain.store(v, .monotonic),
        .trim => k.trim.store(v, .monotonic),
        .low => k.eq[eq_low].store(v, .monotonic),
        .mid => k.eq[eq_mid].store(v, .monotonic),
        .high => k.eq[eq_high].store(v, .monotonic),
        .drums, .bass, .vocals, .other => k.stems[stemOf(c)].store(v, .monotonic),
        .fx => k.fx[f].on.store(v >= 0.5, .monotonic),
        .fx_amount => k.fx[f].amount.store(v, .monotonic),
        .fx_beats => k.fx[f].beats.store(v, .monotonic),
    }
    const q = par orelse return;
    switch (c) {
        .gain => q.gain[d] = v,
        .trim => q.trim[d] = v,
        .low => q.eq[d][eq_low] = v,
        .mid => q.eq[d][eq_mid] = v,
        .high => q.eq[d][eq_high] = v,
        .drums, .bass, .vocals, .other => {
            var x: [4]f32 = q.stems[d];
            x[stemOf(c)] = v;
            q.stems[d] = x;
        },
        .fx => q.fx[d][f].on = v >= 0.5,
        .fx_amount => q.fx[d][f].amount = v,
        .fx_beats => q.fx[d][f].beats = v,
    }
}

fn stemOf(c: plan.Control) usize {
    return @intFromEnum(c) - @intFromEnum(plan.Control.drums);
}

/// Whether `t`'s stems are in over frames [from, to).
fn stemsIn(t: *const Track, from: f64, to: f64) bool {
    const st = t.stems.load(.acquire) orelse return false;
    return st.covers(@intFromFloat(@max(from, 0)), @intFromFloat(@max(to, 0)));
}

/// The first bar of `t` to start at least `pre` beats after grid beat
/// `pos`; the next beat for a track without bars.
fn nextBar(t: *const Track, pos: f64, pre: f64) f64 {
    const bar = t.inBar(pos) orelse Track.Bar{ .at = pos - @floor(pos), .len = 1 };
    var at = pos - bar.at + bar.len;
    while (at - pos < pre) at += bar.len;
    return at;
}

const Glide = struct {
    /// The leader's beat where it starts.
    start: f64,
    beats: f64,
    /// That deck's rate when it started.
    rate0: f64,
};

inline fn frameOf(head: u64) f64 {
    return @as(f64, @floatFromInt(head)) / @as(f64, @floatFromInt(fp_one));
}

/// Near `to`, a whole number of frames from `from`: a deck at rate 1 then
/// still reads whole frames, as they are, not through the interpolator.
fn wholeFrames(from: u64, to: u64) u64 {
    const half = fp_one / 2;
    return if (to >= from) from + ((to - from + half) >> fp_shift << fp_shift) else from -| ((from - to + half) >> fp_shift << fp_shift);
}

/// The follower's beats from one of its bar starts to the next that falls on
/// one of the leader's at `ratio` follower beats per leader beat: its bar,
/// or the leader's when shorter (half time). 1 unless both have bars that
/// fit into each other (a bar of 3 against one of 4: beats only).
fn barSpan(ft: *const Track, lt: *const Track, pos_f: f64, pos_l: f64, ratio: f64) f64 {
    const bf = ft.inBar(pos_f) orelse return 1;
    const bl = lt.inBar(pos_l) orelse return 1;
    const a = bf.len;
    const b = bl.len * ratio;
    const n = @max(a, b) / @min(a, b);
    return if (@abs(n - @round(n)) < 0.01) @min(a, b) else 1;
}

inline fn fixed(frame: f64) u64 {
    return @intFromFloat(@max(frame, 0) * @as(f64, @floatFromInt(fp_one)));
}

/// Deck A (`x[0..2]`) on outputs 1-2 and deck B on 3-4; mixed on fewer.
inline fn writeDecks(frame: []f32, x: V4) void {
    if (frame.len < 4) return writeFrame(frame, mixer.softClip(x[0] + x[2]), mixer.softClip(x[1] + x[3]));
    const a: [4]f32 = x;
    for (frame[0..4], a) |*o, v| o.* = mixer.softClip(v);
    @memset(frame[4..], 0);
}

/// A stereo frame into an output frame of any channel count.
inline fn writeFrame(frame: []f32, l: f32, r: f32) void {
    switch (frame.len) {
        0 => {},
        1 => frame[0] = (l + r) * 0.5,
        else => {
            frame[0] = l;
            frame[1] = r;
            @memset(frame[2..], 0);
        },
    }
}

test "seek clamps to the track and survives a render" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);

    const t = try gpa.create(Track);
    t.* = .{
        .samples = try gpa.alloc(f32, 44100 * 2),
        .frames = 44100,
        .sample_rate = 44100,
        .name = try gpa.dupe(u8, "test"),
        .analysis = .{ .sample_rate = 44100, .duration_secs = 1, .bpm = 0, .beat_offset_secs = 0, .steady = true, .beats = &.{}, .key = .{ .tonic = "C", .mode = "major", .camelot = "8B", .confidence = 0 }, .loudness_dbfs = 0, .peak_dbfs = 0, .waveform = &.{} },
    };
    @memset(t.samples, 0);
    e.sample_rate.store(44100, .monotonic);
    try e.load(0, t);

    var buf: [64 * 2]f32 = undefined;
    e.seekSecs(0, 0.5);
    proc.render(&e, &buf, 2);
    try std.testing.expectEqual(@as(u64, 22050), e.decks[0].frame());
    e.seekSecs(0, 99);
    proc.render(&e, &buf, 2);
    try std.testing.expectEqual(@as(u64, 44100), e.decks[0].frame());
    e.seekSecs(0, -3);
    e.play(0, true);
    proc.render(&e, &buf, 2);
    try std.testing.expectEqual(@as(u64, 64), e.decks[0].frame());
}

test "a record the motor turns keeps the key lock; a hand on it lets go of it" {
    const gpa = std.testing.allocator;
    const sr = 48000;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, sr);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try e.load(0, try testSine(gpa, &e, sr, 4));
    e.decks[0].keylock.store(true, .monotonic);
    e.play(0, true);
    const v = &e.decks[0].vinyl;
    v.on.store(true, .monotonic);
    var buf: [480 * 2]f32 = undefined;
    var now: i64 = std.time.ns_per_s;
    var pos: f64 = 0;
    for (0..60) |k| {
        const rate: f64 = if (k < 30) 1.06 else -1.5;
        v.set(.{ .pos = pos, .rate = rate, .at = now, .step = 1.0 / 2000.0, .steady = if (k < 30) 1.06 else 0 });
        proc.test_now = now;
        proc.render(&e, &buf, 2);
        if (k == 29) {
            try std.testing.expectApproxEqAbs(@as(f32, 1), proc.s_keymix.current[0], 0.01);
            var peak: f32 = 0;
            for (buf) |x| peak = @max(peak, @abs(x));
            try std.testing.expect(peak > 0.1);
        }
        pos += rate * 0.01;
        now += 10 * std.time.ns_per_ms;
    }
    try std.testing.expectApproxEqAbs(@as(f32, 0), proc.s_keymix.current[0], 0.01);
}

test "a record drives a deck: at the motor's speed, backwards, held still" {
    const gpa = std.testing.allocator;
    const sr = 48000;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, sr);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try e.load(0, try testSine(gpa, &e, sr, 4));
    e.split.store(true, .monotonic);
    const v = &e.decks[0].vinyl;
    v.on.store(true, .monotonic);

    var buf: [480 * 4]f32 = undefined;
    var now: i64 = std.time.ns_per_s;
    var pos: f64 = 0;
    // The motor turns it for 2 s, the sensor reading 0.1% slow, then a hand
    // takes it back 0.5 s at twice the speed.
    for (0..250) |k| {
        const rate: f64 = if (k < 200) 0.999 else -2;
        v.set(.{ .pos = pos, .rate = rate, .at = now, .step = 1.0 / 2000.0, .steady = if (k < 200) 1 else 0 });
        proc.test_now = now;
        proc.render(&e, &buf, 4);
        if (k == 199) {
            try std.testing.expectApproxEqAbs(2 * 0.999 * sr, @as(f64, @floatFromInt(e.decks[0].frame())), 0.002 * sr);
            var b_peak: f32 = 0;
            var a_peak: f32 = 0;
            for (0..480) |j| {
                a_peak = @max(a_peak, @abs(buf[4 * j]));
                b_peak = @max(b_peak, @abs(buf[4 * j + 2]));
            }
            try std.testing.expect(a_peak > 0.4 and b_peak == 0);
        }
        pos += rate * 0.01;
        now += 10 * std.time.ns_per_ms;
    }
    try std.testing.expectApproxEqAbs(pos * sr, @as(f64, @floatFromInt(e.decks[0].frame())), 0.002 * sr);
    try std.testing.expect(!e.decks[0].playing.load(.monotonic));

    // Held still: no more steps. It stops and falls silent.
    for (0..20) |_| {
        proc.test_now = now;
        proc.render(&e, &buf, 4);
        now += 10 * std.time.ns_per_ms;
    }
    const held = e.decks[0].frame();
    proc.test_now = now;
    proc.render(&e, &buf, 4);
    try std.testing.expect(e.decks[0].frame() -% held < 10);
    for (buf) |x| try std.testing.expect(@abs(x) < 1e-3);
}

test "a record takes a deck before its track's start and past its end, into silence, and back" {
    const gpa = std.testing.allocator;
    const sr = 48000;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, sr);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try e.load(0, try testSine(gpa, &e, sr, 1));
    e.split.store(true, .monotonic);
    e.seekSecs(0, 0.25);
    const v = &e.decks[0].vinyl;
    v.on.store(true, .monotonic);

    var buf: [480 * 4]f32 = undefined;
    var now: i64 = std.time.ns_per_s;
    var pos: f64 = 0;
    // By hand, in 10 ms chunks: back 0.75 s to 0.5 s before the start, on
    // 2 s to 0.5 s past the end, back 1 s into the track.
    const moves = [_]struct { n: usize, rate: f64, at: f32, loud: bool }{
        .{ .n = 75, .rate = -1, .at = -0.5, .loud = false },
        .{ .n = 200, .rate = 1, .at = 1.5, .loud = false },
        .{ .n = 100, .rate = -1, .at = 0.5, .loud = true },
    };
    for (moves) |mv| {
        for (0..mv.n) |k| {
            v.set(.{ .pos = pos, .rate = mv.rate, .at = now, .step = 1.0 / 2000.0 });
            proc.test_now = now;
            proc.render(&e, &buf, 4);
            pos += mv.rate * 0.01;
            now += 10 * std.time.ns_per_ms;
            // Halfway on, it plays the track again.
            if (mv.rate > 0 and k == 100) try std.testing.expectApproxEqAbs(@as(f32, 0.5), e.positionSecs(0), 0.01);
        }
        try std.testing.expectApproxEqAbs(mv.at, e.positionSecs(0), 0.01);
        try std.testing.expectApproxEqAbs(@as(f32, @floatCast(mv.rate)), e.decks[0].rate.load(.monotonic), 0.05);
        var peak: f32 = 0;
        for (0..480) |j| peak = @max(peak, @abs(buf[4 * j]));
        try std.testing.expect(if (mv.loud) peak > 0.4 else peak == 0);
    }
}

test "an instant double goes on from the other deck's place, playing as it does" {
    const gpa = std.testing.allocator;
    const sr = 48000;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, sr);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try e.load(0, try testSine(gpa, &e, sr, 4));
    try e.load(1, try testSine(gpa, &e, sr, 4));
    var buf: [480 * 2]f32 = undefined;
    e.play(0, true);
    for (0..50) |_| proc.render(&e, &buf, 2);
    e.double(1);
    proc.render(&e, &buf, 2);
    try std.testing.expect(e.decks[1].playing.load(.monotonic));
    try std.testing.expectEqual(e.decks[0].frame(), e.decks[1].frame());
    for (0..20) |_| proc.render(&e, &buf, 2);
    try std.testing.expectEqual(e.decks[0].frame(), e.decks[1].frame());
    // Stopped, the double is cued there.
    e.play(0, false);
    e.play(1, false);
    for (0..10) |_| proc.render(&e, &buf, 2);
    e.seekSecs(0, 1.25);
    proc.render(&e, &buf, 2);
    e.double(1);
    proc.render(&e, &buf, 2);
    try std.testing.expect(!e.decks[1].playing.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 60000), e.decks[1].frame());
}

test "a double on a record lines up again once the motor is up to speed" {
    const gpa = std.testing.allocator;
    const sr = 48000;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, sr);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try e.load(0, try testSine(gpa, &e, sr, 6));
    try e.load(1, try testSine(gpa, &e, sr, 6));
    e.split.store(true, .monotonic);
    const v = &e.decks[1].vinyl;
    v.on.store(true, .monotonic);
    var buf: [480 * 4]f32 = undefined;
    var now: i64 = std.time.ns_per_s;
    var pos: f64 = 0;
    e.play(0, true);
    for (0..100) |_| {
        v.set(.{ .pos = pos, .rate = 0, .at = now, .step = 1.0 / 2000.0 });
        proc.test_now = now;
        proc.render(&e, &buf, 4);
        now += 10 * std.time.ns_per_ms;
    }
    e.double(1);
    // The motor takes 0.4 s to get the record to its speed.
    for (0..100) |k| {
        const rate: f64 = @min(1, @as(f64, @floatFromInt(k)) / 40);
        v.set(.{ .pos = pos, .rate = rate, .at = now, .step = 1.0 / 2000.0, .steady = if (k >= 45) 1 else 0 });
        proc.test_now = now;
        proc.render(&e, &buf, 4);
        pos += rate * 0.01;
        now += 10 * std.time.ns_per_ms;
    }
    const a: f64 = @floatFromInt(e.decks[0].frame());
    const b: f64 = @floatFromInt(e.decks[1].frame());
    try std.testing.expectApproxEqAbs(a, b, 0.002 * sr);
}

/// A 1 kHz sine of `secs`, at `sr`, which `e` then runs at.
fn testSine(gpa: Allocator, e: *Engine, comptime sr: u32, comptime secs: u32) !*Track {
    const t = try gpa.create(Track);
    const frames = secs * sr;
    t.* = .{
        .samples = try gpa.alloc(f32, frames * 2),
        .frames = frames,
        .sample_rate = sr,
        .name = try gpa.dupe(u8, "sine"),
        .analysis = .{ .sample_rate = sr, .duration_secs = secs, .bpm = 0, .beat_offset_secs = 0, .steady = true, .beats = &.{}, .key = .{ .tonic = "C", .mode = "major", .camelot = "8B", .confidence = 0 }, .loudness_dbfs = 0, .peak_dbfs = 0, .waveform = &.{} },
    };
    for (0..frames) |i| {
        const v: f32 = 0.5 * @sin(@as(f32, @floatFromInt(i)) * 2 * std.math.pi * 1000 / sr);
        t.samples[2 * i] = v;
        t.samples[2 * i + 1] = v;
    }
    e.sample_rate.store(sr, .monotonic);
    return t;
}

test "a deck publishes the rate its playhead moves at" {
    const gpa = std.testing.allocator;
    const sr = 48000;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, sr);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try e.load(0, try testSine(gpa, &e, sr, 4));
    var buf: [480 * 2]f32 = undefined;
    e.decks[0].setPitch(0.04);
    e.play(0, true);
    for (0..50) |_| proc.render(&e, &buf, 2);
    try std.testing.expectApproxEqAbs(@as(f32, 1.04), e.decks[0].rate.load(.monotonic), 1e-4);
    e.play(0, false);
    for (0..10) |_| proc.render(&e, &buf, 2);
    try std.testing.expectEqual(@as(f32, 0), e.decks[0].rate.load(.monotonic));
}

test "a record stopped at the cue point: its bounce back is not followed, CUE plays from the cue" {
    const gpa = std.testing.allocator;
    const sr = 48000;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, sr);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try e.load(0, try testSine(gpa, &e, sr, 4));
    e.split.store(true, .monotonic);
    const v = &e.decks[0].vinyl;
    v.on.store(true, .monotonic);

    var buf: [480 * 4]f32 = undefined;
    var now: i64 = std.time.ns_per_s;
    var pos: f64 = 0;
    // The motor turns it 1 s, CUE stops it at the cue point (the start), the
    // motor brakes in 0.2 s, the record bounces back 40 ms over 0.6 s and
    // creeps a step after.
    e.play(0, true);
    for (0..200) |k| {
        if (k == 100) e.cue(0, true);
        if (k == 101) e.cue(0, false);
        const rate: f64 = if (k < 100) 1 else if (k < 120) 1 - @as(f64, @floatFromInt(k - 100)) / 20 else if (k >= 125 and k < 185) -0.067 else 0;
        pos += rate * 0.01;
        if (k == 190) pos += 1.0 / 2000.0;
        v.set(.{ .pos = pos, .rate = rate, .at = now, .step = 1.0 / 2000.0, .steady = if (k < 100) 1 else 0 });
        proc.test_now = now;
        proc.render(&e, &buf, 4);
        if (k >= 100) try std.testing.expectEqual(@as(u64, 0), e.decks[0].frame());
        now += 10 * std.time.ns_per_ms;
    }
    try std.testing.expect(!e.decks[0].playing.load(.monotonic));
    e.cue(0, true);
    proc.test_now = now;
    proc.render(&e, &buf, 4);
    try std.testing.expect(e.decks[0].playing.load(.monotonic));
    e.cue(0, false);
    // At rest, a hand pushes it forward 0.1 s: the deck follows.
    for (0..20) |k| {
        if (k >= 5 and k < 10) pos += 0.02;
        now += 10 * std.time.ns_per_ms;
        v.set(.{ .pos = pos, .rate = if (k >= 5 and k < 10) 2 else 0, .at = now, .step = 1.0 / 2000.0, .steady = 0 });
        proc.test_now = now;
        proc.render(&e, &buf, 4);
    }
    try std.testing.expectApproxEqAbs(0.1 * sr, @as(f64, @floatFromInt(e.decks[0].frame())), 0.01 * sr);
}

test "a replaced track is retired, not freed by the audio side" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    var buf: [16]f32 = undefined;
    for (0..3) |_| {
        const t = try gpa.create(Track);
        t.* = .{ .samples = try gpa.alloc(f32, 8), .frames = 4, .sample_rate = 44100, .name = try gpa.dupe(u8, "x"), .analysis = .{ .sample_rate = 44100, .duration_secs = 0, .bpm = 0, .beat_offset_secs = 0, .steady = true, .beats = &.{}, .key = .{ .tonic = "C", .mode = "major", .camelot = "8B", .confidence = 0 }, .loudness_dbfs = 0, .peak_dbfs = 0, .waveform = &.{} } };
        @memset(t.samples, 0);
        e.sample_rate.store(44100, .monotonic);
        try e.load(1, t);
        proc.render(&e, &buf, 2);
    }
    // std.testing.allocator reports a leak if any retired track was not freed
}

test "rerate resamples loaded tracks and keeps the playhead's time" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    var proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    const t = try gpa.create(Track);
    t.* = .{ .samples = try gpa.alloc(f32, 44100 * 2), .frames = 44100, .sample_rate = 44100, .name = try gpa.dupe(u8, "x"), .analysis = .{ .sample_rate = 44100, .duration_secs = 1, .bpm = 0, .beat_offset_secs = 0, .steady = true, .beats = &.{}, .key = .{ .tonic = "C", .mode = "major", .camelot = "8B", .confidence = 0 }, .loudness_dbfs = 0, .peak_dbfs = 0, .waveform = &.{} } };
    @memset(t.samples, 0.25);
    try e.load(0, t);
    e.seekSecs(0, 0.5);
    e.play(0, true);

    proc = try e.rerate(proc, 48000);
    try std.testing.expectEqual(@as(u32, 48000), e.sample_rate.load(.monotonic));
    try std.testing.expectEqual(@as(u32, 48000), t.sample_rate);
    try std.testing.expectEqual(@as(u64, 48000), t.frames);
    var buf: [2]f32 = undefined;
    proc.render(&e, &buf, 2);
    try std.testing.expectEqual(@as(u64, 24001), e.decks[0].frame());
    try std.testing.expect(e.decks[0].playing.load(.monotonic));

    const stale = try gpa.create(Track);
    stale.* = t.*;
    stale.sample_rate = 44100;
    stale.samples = try gpa.dupe(f32, t.samples);
    stale.name = try gpa.dupe(u8, "stale");
    stale.analysis.beats = &.{};
    stale.analysis.waveform = &.{};
    defer stale.destroy(gpa);
    try std.testing.expectError(error.SampleRateChanged, e.load(1, stale));
}

fn testTrack(gpa: Allocator, samples: []f32) !*Track {
    const t = try gpa.create(Track);
    t.* = .{ .samples = samples, .frames = samples.len / 2, .sample_rate = 44100, .name = try gpa.dupe(u8, "t"), .analysis = .{ .sample_rate = 44100, .duration_secs = 0, .bpm = 0, .beat_offset_secs = 0, .steady = true, .beats = &.{}, .key = .{ .tonic = "C", .mode = "major", .camelot = "8B", .confidence = 0 }, .loudness_dbfs = 0, .peak_dbfs = 0, .waveform = &.{} } };
    return t;
}

/// Renders deck A alone at +6%, keylock on or off, from 1 s in; left channel.
fn renderAt6(gpa: Allocator, samples: []const f32, keylock: bool, frames: usize) ![]f32 {
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    try e.load(0, try testTrack(gpa, try gpa.dupe(f32, samples)));
    e.decks[0].setPitch(0.06);
    e.decks[0].keylock.store(keylock, .monotonic);
    e.seekSecs(0, 1);
    e.play(0, true);
    const y = try gpa.alloc(f32, frames);
    var buf: [2 * 512]f32 = undefined;
    var done: usize = 0;
    while (done < frames) : (done += 512) {
        proc.render(&e, &buf, 2);
        for (0..@min(512, frames - done)) |i| y[done + i] = buf[2 * i];
    }
    return y;
}

test "key lock keeps the pitch and stays in time with varispeed" {
    const gpa = std.testing.allocator;
    const x = try gpa.alloc(f32, 2 * 4 * 44100);
    defer gpa.free(x);
    for (0..x.len / 2) |i| {
        const v: f32 = @floatCast(0.3 * @sin(2 * std.math.pi * 440 * @as(f64, @floatFromInt(i)) / 44100));
        x[2 * i] = v;
        x[2 * i + 1] = v;
    }
    for ([_]bool{ false, true }) |kl| {
        const y = try renderAt6(gpa, x, kl, 44100);
        defer gpa.free(y);
        // Rising zero crossings over the last half second.
        var first: ?f64 = null;
        var last: f64 = 0;
        var count: f64 = 0;
        for (y[22050 .. y.len - 1], y[22051..], 0..) |a, b, i| if (a < 0 and b >= 0) {
            const t = @as(f64, @floatFromInt(i)) + a / (a - b);
            if (first == null) first = t;
            last = t;
            count += 1;
        };
        const hz = (count - 1) / (last - first.?) * 44100;
        const want: f64 = if (kl) 440 else 440 * 1.06;
        try std.testing.expect(@abs(1200 * std.math.log2(hz / want)) < 3);
    }

    // Clicks every 0.25 s come out at the same frames either way.
    @memset(x, 0);
    var k: usize = 0;
    while (k < x.len / 2) : (k += 11025) {
        x[2 * k] = 1;
        x[2 * k + 1] = 1;
    }
    const dry = try renderAt6(gpa, x, false, 44100);
    defer gpa.free(dry);
    const wet = try renderAt6(gpa, x, true, 44100);
    defer gpa.free(wet);
    var lo: usize = 4000;
    while (lo + 8000 < dry.len) : (lo += 10401) {
        const a = lo + std.mem.indexOfMax(f32, dry[lo .. lo + 8000]);
        var b = lo;
        for (lo..lo + 8000) |i| if (@abs(wet[i]) > @abs(wet[b])) {
            b = i;
        };
        try std.testing.expect(@abs(@as(f64, @floatFromInt(a)) - @as(f64, @floatFromInt(b))) < 44);
    }
}

test "the pitch effect moves the key by up to an octave, key lock or not" {
    const gpa = std.testing.allocator;
    const x = try gpa.alloc(f32, 2 * 4 * 44100);
    defer gpa.free(x);
    for (0..x.len / 2) |i| {
        const v: f32 = @floatCast(0.3 * @sin(2 * std.math.pi * 440 * @as(f64, @floatFromInt(i)) / 44100));
        x[2 * i] = v;
        x[2 * i + 1] = v;
    }
    for ([_]f32{ 1, 0, 0.75 }, [_]f64{ 880, 220, 440 * std.math.sqrt2 }) |amount, want| for ([_]bool{ false, true }) |kl| {
        var e: Engine = .init(gpa, std.testing.io);
        const proc = try Proc.create(gpa, 44100);
        defer proc.destroy(gpa);
        defer e.deinit(proc);
        e.sample_rate.store(44100, .monotonic);
        try e.load(0, try testTrack(gpa, try gpa.dupe(f32, x)));
        e.decks[0].setPitch(0.06);
        e.decks[0].keylock.store(kl, .monotonic);
        e.decks[0].setFx(.pitch, true, amount, null);
        e.seekSecs(0, 1);
        e.play(0, true);
        var buf: [2 * 512]f32 = undefined;
        var y: [44100]f32 = undefined;
        var done: usize = 0;
        while (done < y.len) : (done += 512) {
            proc.render(&e, &buf, 2);
            for (0..@min(512, y.len - done)) |i| y[done + i] = buf[2 * i];
        }
        var first: ?f64 = null;
        var last: f64 = 0;
        var count: f64 = 0;
        for (y[22050 .. y.len - 1], y[22051..], 0..) |a, b, i| if (a < 0 and b >= 0) {
            const t = @as(f64, @floatFromInt(i)) + a / (a - b);
            if (first == null) first = t;
            last = t;
            count += 1;
        };
        const hz = (count - 1) / (last - first.?) * 44100;
        try std.testing.expect(@abs(1200 * std.math.log2(hz / want)) < 5);
    };
}

test "where a beat is in its bar, bar 1 moved" {
    const gpa = std.testing.allocator;
    const t = try testTrack(gpa, try gpa.alloc(f32, 2));
    defer t.destroy(gpa);
    try std.testing.expect(t.inBar(3) == null);
    t.analysis.downbeats = try gpa.dupe(u32, &.{ 1, 5, 9, 13 });
    try std.testing.expectEqual(Track.Bar{ .at = 0, .len = 4 }, t.inBar(1).?);
    try std.testing.expectEqual(@as(f64, 2.5), t.inBar(7.5).?.at);
    try std.testing.expectEqual(@as(f64, 3), t.inBar(0).?.at);
    try std.testing.expectEqual(@as(f64, 1), t.inBar(30).?.at);
    t.marks.bar_shift.store(2, .monotonic);
    try std.testing.expectEqual(@as(f64, 0), t.inBar(3).?.at);
    try std.testing.expectEqual(@as(f64, 2), t.inBar(1).?.at);
}

test "the DJ's bar 1s: bars of the meter from each to the next, the first back to the start" {
    const gpa = std.testing.allocator;
    var bt: [128]f32 = undefined;
    const t = try clickTrack(gpa, steadyBeats(&bt, 0.1, 120), 0, 70);
    defer t.destroy(gpa);
    // Counted in 2s, as Beat This does on some drifting tracks.
    var downs: [64]u32 = undefined;
    for (&downs, 0..) |*x, i| x.* = @intCast(2 * i);
    t.analysis.downbeats = try gpa.dupe(u32, &downs);
    try std.testing.expectEqual(Track.Bar{ .at = 1, .len = 2 }, t.inBar(3).?);

    t.setBarOne(5, true);
    try std.testing.expectEqual(Track.Bar{ .at = 0, .len = 4 }, t.inBar(5).?);
    try std.testing.expectEqual(@as(f64, 0), t.inBar(1).?.at);
    try std.testing.expectEqual(@as(f64, 3), t.inBar(0).?.at);
    try std.testing.expectEqual(@as(f64, 3), t.inBar(40).?.at);
    t.setBarOne(22, true);
    try std.testing.expectEqual(@as(f64, 0), t.inBar(21).?.at);
    try std.testing.expectEqual(@as(f64, 0), t.inBar(22).?.at);
    try std.testing.expectEqual(@as(f64, 3), t.inBar(25).?.at);
    // Less than a bar from one: in its place.
    t.setBarOne(23.2, true);
    try std.testing.expectEqual(@as(f64, 1), t.inBar(22).?.at);
    try std.testing.expectEqual(@as(f64, 0), t.inBar(23).?.at);
    t.setBarOne(23, false);
    try std.testing.expectEqual(@as(f64, 2), t.inBar(23).?.at);
    t.setBarOne(5, false);
    try std.testing.expectEqual(Track.Bar{ .at = 1, .len = 2 }, t.inBar(3).?);
    // All taken: the nearest goes.
    for (0..bar_ones) |i| t.setBarOne(@floatFromInt(10 * i), true);
    t.setBarOne(44, true);
    try std.testing.expectEqual(@as(f64, 0), t.inBar(44).?.at);
    // 40 went: 41 is counted from 30.
    try std.testing.expectEqual(@as(f64, 3), t.inBar(41).?.at);
}

/// Where deck `d` is in its bar.
fn barAt(proc: *Proc, d: u1) f64 {
    const t = proc.tracks[d].?;
    return t.inBar(t.grid.at(proc.place(d))).?.at;
}

test "sync lines up bars, and again when a bar 1 moves, by moving the follower" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    var ba: [128]f32 = undefined;
    var bb: [128]f32 = undefined;
    const a = try clickTrack(gpa, steadyBeats(&ba, 0.1, 120), 0, 60);
    const b = try clickTrack(gpa, steadyBeats(&bb, 0.3, 126), 1, 60);
    var downs: [32]u32 = undefined;
    for (&downs, 0..) |*x, i| x.* = @intCast(4 * i);
    a.analysis.downbeats = try gpa.dupe(u32, &downs);
    b.analysis.downbeats = try gpa.dupe(u32, &downs);
    try e.load(0, a);
    try e.load(1, b);
    e.play(0, true);
    // B two beats into a bar while A is at a bar's start.
    e.seekSecs(1, 0.3 + 2 * 60.0 / 126.0);
    e.setSync(1, true);
    e.play(1, true);
    const y = try renderSecs(gpa, &e, proc, 6);
    defer gpa.free(y);
    try std.testing.expect(try worstOffset(gpa, y, 4410) <= 2);
    try std.testing.expectApproxEqAbs(barAt(proc, 0), barAt(proc, 1), 0.01);

    // A's bar 1 a beat later: B moves a beat, A plays on.
    const a_was = proc.place(0);
    e.shiftBar(0, 1);
    const z = try renderSecs(gpa, &e, proc, 2);
    defer gpa.free(z);
    try std.testing.expectApproxEqAbs(a_was + 2 * 44100 * 1.0, proc.place(0), 2);
    try std.testing.expectApproxEqAbs(barAt(proc, 0), barAt(proc, 1), 0.01);
    try std.testing.expectEqual(@as(u8, 1), a.marks.bar_shift.load(.monotonic));
    e.shiftBar(0, -2);
    const w = try renderSecs(gpa, &e, proc, 0.5);
    defer gpa.free(w);
    try std.testing.expectEqual(@as(u8, 11), a.marks.bar_shift.load(.monotonic));
    try std.testing.expectApproxEqAbs(barAt(proc, 0), barAt(proc, 1), 0.01);

    // A bar 1 the DJ set two beats on counts instead: B moves, A plays on.
    const a_at = proc.place(0);
    e.barOne(0, @round(a.grid.at(a_at)) + 2, true);
    const v = try renderSecs(gpa, &e, proc, 2);
    defer gpa.free(v);
    try std.testing.expect(a.barOne(0) != null);
    try std.testing.expectApproxEqAbs(a_at + 2 * 44100 * 1.0, proc.place(0), 2);
    try std.testing.expectApproxEqAbs(barAt(proc, 0), barAt(proc, 1), 0.01);
    // SHIFT + PARAM moves that bar 1 now.
    const one = a.barOne(0).?;
    e.shiftBar(0, 1);
    const u = try renderSecs(gpa, &e, proc, 1);
    defer gpa.free(u);
    try std.testing.expectEqual(one + 1, a.barOne(0).?);
    try std.testing.expectEqual(@as(u8, 11), a.marks.bar_shift.load(.monotonic));
    try std.testing.expectApproxEqAbs(barAt(proc, 0), barAt(proc, 1), 0.01);
}

/// Clicks on channel `c` only, at `beats`, which are also its analysed beats.
fn clickTrack(gpa: Allocator, beats: []const f32, c: usize, secs: f32) !*Track {
    const frames: usize = @intFromFloat(secs * 44100);
    const x = try gpa.alloc(f32, 2 * frames);
    @memset(x, 0);
    for (beats) |b| {
        const i: usize = @intFromFloat(@round(b * 44100));
        if (i < frames) x[2 * i + c] = 1;
    }
    const t = try testTrack(gpa, x);
    t.analysis.beats = try gpa.dupe(f32, beats);
    var at: [128]f64 = undefined;
    for (at[0..beats.len], beats) |*s, b| s.* = b;
    t.grid = try sync.Grid.init(gpa, at[0..beats.len], 44100);
    return t;
}

fn steadyBeats(buf: []f32, first: f32, bpm: f32) []f32 {
    for (buf, 0..) |*b, i| b.* = first + 60 / bpm * @as(f32, @floatFromInt(i));
    return buf;
}

/// Renders `secs` of the master, interleaved stereo.
fn renderSecs(gpa: Allocator, e: *Engine, proc: *Proc, secs: f32) ![]f32 {
    const frames: usize = @intFromFloat(secs * 44100);
    const y = try gpa.alloc(f32, 2 * frames);
    var done: usize = 0;
    while (done < frames) : (done += 256) {
        const n: usize = @min(256, frames - done);
        proc.render(e, y[2 * done ..][0 .. 2 * n], 2);
    }
    return y;
}

/// Frames of the clicks on channel `c` of `y`.
fn clickFrames(gpa: Allocator, y: []const f32, c: usize) ![]f64 {
    var out: std.ArrayList(f64) = .empty;
    errdefer out.deinit(gpa);
    var i: usize = 0;
    while (i < y.len / 2) : (i += 1) {
        if (@abs(y[2 * i + c]) < 0.2) continue;
        var best = i;
        for (i..@min(i + 64, y.len / 2)) |j| {
            if (@abs(y[2 * j + c]) > @abs(y[2 * best + c])) best = j;
        }
        try out.append(gpa, @floatFromInt(best));
        i = best + 2000;
    }
    return out.toOwnedSlice(gpa);
}

/// Each click on the right against the nearest on the left, after `skip`
/// frames: the largest distance in frames.
fn worstOffset(gpa: Allocator, y: []const f32, skip: f64) !f64 {
    const l = try clickFrames(gpa, y, 0);
    defer gpa.free(l);
    const r = try clickFrames(gpa, y, 1);
    defer gpa.free(r);
    var worst: f64 = 0;
    var n: usize = 0;
    for (r) |t| {
        if (t < skip) continue;
        var d: f64 = std.math.inf(f64);
        for (l) |u| d = @min(d, @abs(t - u));
        worst = @max(worst, d);
        n += 1;
    }
    try std.testing.expect(n > 4);
    return worst;
}

test "sync locks a deck to the other's tempo and beats" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    var ba: [64]f32 = undefined;
    var bb: [64]f32 = undefined;
    try e.load(0, try clickTrack(gpa, steadyBeats(&ba, 0.1, 120), 0, 30));
    try e.load(1, try clickTrack(gpa, steadyBeats(&bb, 0.3, 126), 1, 30));
    e.decks[0].setPitch(0.03);
    e.play(0, true);
    e.seekSecs(1, 2.05);
    e.setSync(1, true);
    e.play(1, true);
    const y = try renderSecs(gpa, &e, proc, 10);
    defer gpa.free(y);
    try std.testing.expect(try worstOffset(gpa, y, 4410) <= 2);
    try std.testing.expectApproxEqAbs(1.03 * 120.0 / 126.0, 1 + e.decks[1].pitch.load(.monotonic), 1e-4);
}

test "sync follows a deck whose tempo drifts, and plays half time" {
    const gpa = std.testing.allocator;
    var ba: [96]f32 = undefined;
    var bb: [96]f32 = undefined;
    // B speeds up and slows down by 3% every 16 beats.
    var t: f64 = 0.2;
    for (&bb, 0..) |*b, i| {
        b.* = @floatCast(t);
        t += 0.5 * (1 + 0.03 * @sin(2 * std.math.pi * @as(f64, @floatFromInt(i)) / 16));
    }
    for ([_]f32{ 124, 240 }) |bpm| {
        var e: Engine = .init(gpa, std.testing.io);
        const proc = try Proc.create(gpa, 44100);
        defer proc.destroy(gpa);
        defer e.deinit(proc);
        e.sample_rate.store(44100, .monotonic);
        try e.load(0, try clickTrack(gpa, steadyBeats(&ba, 0.1, bpm), 0, 40));
        try e.load(1, try clickTrack(gpa, &bb, 1, 50));
        e.play(0, true);
        e.setSync(0, true);
        e.play(1, true);
        const y = try renderSecs(gpa, &e, proc, 16);
        defer gpa.free(y);
        try std.testing.expect(try worstOffset(gpa, y, 2 * 44100) <= 2);
    }
}

test "a synced record's motor keeps the leader's tempo through a beat tracker's stray beats" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    var ba: [64]f32 = undefined;
    const ta = try clickTrack(gpa, steadyBeats(&ba, 0.1, 125), 0, 30);
    ta.analysis.bpm = 125;
    try e.load(0, ta);
    // B at 108 bpm, its tracker finding a beat that is not there 0.08 s
    // after every eighth.
    var real: [40]f32 = undefined;
    var bb: [45]f32 = undefined;
    var n: usize = 0;
    for (steadyBeats(&real, 0.2, 108), 0..) |b, i| {
        bb[n] = b;
        n += 1;
        if (i % 8 != 4) continue;
        bb[n] = b + 0.08;
        n += 1;
    }
    const tb = try clickTrack(gpa, bb[0..n], 1, 30);
    for (bb[0..n]) |b| if (std.mem.indexOfScalar(f32, &real, b) == null) {
        tb.samples[2 * @as(usize, @intFromFloat(@round(b * 44100))) + 1] = 0;
    };
    tb.analysis.bpm = 108;
    try e.load(1, tb);
    const v = &e.decks[1].vinyl;
    v.on.store(true, .monotonic);
    e.play(0, true);
    e.setSync(1, true);
    e.play(1, true);

    const y = try gpa.alloc(f32, 2 * 12 * 44100);
    defer gpa.free(y);
    var now: i64 = std.time.ns_per_s;
    var pos: f64 = 0;
    var lo: f32 = 10;
    var hi: f32 = 0;
    var done: usize = 0;
    while (done + 256 <= y.len / 2) : (done += 256) {
        // The motor turns the record at what the deck asks.
        const rate = 1 + e.decks[1].pitch.load(.monotonic);
        v.set(.{ .pos = pos, .rate = rate, .at = now, .step = 1.0 / 2000.0, .steady = rate });
        proc.test_now = now;
        proc.render(&e, y[2 * done ..][0 .. 2 * 256], 2);
        pos += rate * 256.0 / 44100.0;
        now += 256 * std.time.ns_per_s / 44100;
        if (done < 44100) continue;
        lo = @min(lo, rate);
        hi = @max(hi, rate);
    }
    try std.testing.expectApproxEqAbs(125.0 / 108.0, lo, 1e-3);
    try std.testing.expectApproxEqAbs(125.0 / 108.0, hi, 1e-3);
    try std.testing.expect(try worstOffset(gpa, y[0 .. 2 * done], 2 * 44100) <= 0.015 * 44100);
}

test "a handover glides to the follower's tempo and hands it the lead" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    var ba: [64]f32 = undefined;
    var bb: [64]f32 = undefined;
    try e.load(0, try clickTrack(gpa, steadyBeats(&ba, 0.1, 120), 0, 30));
    try e.load(1, try clickTrack(gpa, steadyBeats(&bb, 0.3, 128), 1, 30));
    e.play(0, true);
    e.setSync(1, true);
    e.play(1, true);
    const y0 = try renderSecs(gpa, &e, proc, 2);
    defer gpa.free(y0);
    e.handover(1, 16);
    const y = try renderSecs(gpa, &e, proc, 12);
    defer gpa.free(y);
    try std.testing.expect(try worstOffset(gpa, y, 0) <= 2);
    try std.testing.expectEqual(@as(f32, 0), e.decks[1].pitch.load(.monotonic));
    try std.testing.expect(e.decks[0].sync.load(.monotonic) and !e.decks[1].sync.load(.monotonic));
    try std.testing.expectApproxEqAbs(128.0 / 120.0 - 1.0, e.decks[0].pitch.load(.monotonic), 1e-4);
    // The tempo moves smoothly: 6.7% over 16 beats, eased, is at most 0.63%
    // from one beat to the next.
    const r = try clickFrames(gpa, y, 1);
    defer gpa.free(r);
    for (r[0 .. r.len - 2], r[1 .. r.len - 1], r[2..]) |a, b, c| try std.testing.expect(@abs((c - b) / (b - a) - 1) < 0.0065);
}

test "a handover keeps both tempi through a beat tracker's stray beats" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    var ba: [64]f32 = undefined;
    const ta = try clickTrack(gpa, steadyBeats(&ba, 0.1, 125), 0, 30);
    ta.analysis.bpm = 125;
    try e.load(0, ta);
    // B at 108 bpm, its tracker finding a beat that is not there 0.08 s
    // after every eighth.
    var real: [48]f32 = undefined;
    var bb: [54]f32 = undefined;
    var n: usize = 0;
    for (steadyBeats(&real, 0.2, 108), 0..) |b, i| {
        bb[n] = b;
        n += 1;
        if (i % 8 != 4) continue;
        bb[n] = b + 0.08;
        n += 1;
    }
    const tb = try clickTrack(gpa, bb[0..n], 1, 30);
    for (bb[0..n]) |b| if (std.mem.indexOfScalar(f32, &real, b) == null) {
        tb.samples[2 * @as(usize, @intFromFloat(@round(b * 44100))) + 1] = 0;
    };
    tb.analysis.bpm = 108;
    try e.load(1, tb);
    e.play(0, true);
    e.setSync(1, true);
    e.play(1, true);
    const y0 = try renderSecs(gpa, &e, proc, 2);
    defer gpa.free(y0);
    e.handover(1, 16);

    // Each deck's rate stays between A's tempo and B's, give or take a
    // nudge: A glides to 108, B from following A's 125 to its own.
    const lo = [2]f64{ 108.0 / 125.0, 1 };
    const hi = [2]f64{ 1, 125.0 / 108.0 };
    const y = try gpa.alloc(f32, 2 * 256);
    defer gpa.free(y);
    for (0..12 * 44100 / 256) |_| {
        proc.render(&e, y, 2);
        for (0..2) |d| {
            const rate = 1 + e.decks[d].pitch.load(.monotonic);
            try std.testing.expect(rate >= lo[d] * (1 - max_nudge) - 1e-3 and rate <= hi[d] * (1 + max_nudge) + 1e-3);
        }
    }
    try std.testing.expect(e.decks[0].sync.load(.monotonic) and !e.decks[1].sync.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 0), e.decks[1].pitch.load(.monotonic));
}

test "a handover at half time: B at 62 under A's 128, then A at twice B's" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    var ba: [64]f32 = undefined;
    const ta = try clickTrack(gpa, steadyBeats(&ba, 0.1, 128), 0, 30);
    ta.analysis.bpm = 128;
    try e.load(0, ta);
    // B's tracker too finds a beat that is not there now and then.
    var real: [30]f32 = undefined;
    var bb: [34]f32 = undefined;
    var n: usize = 0;
    for (steadyBeats(&real, 0.2, 62), 0..) |b, i| {
        bb[n] = b;
        n += 1;
        if (i % 8 != 4) continue;
        bb[n] = b + 0.1;
        n += 1;
    }
    const tb = try clickTrack(gpa, bb[0..n], 1, 30);
    for (bb[0..n]) |b| if (std.mem.indexOfScalar(f32, &real, b) == null) {
        tb.samples[2 * @as(usize, @intFromFloat(@round(b * 44100))) + 1] = 0;
    };
    tb.analysis.bpm = 62;
    try e.load(1, tb);
    e.play(0, true);
    e.setSync(1, true);
    e.play(1, true);
    const y0 = try renderSecs(gpa, &e, proc, 2);
    defer gpa.free(y0);
    e.handover(1, 16);

    // A glides to 124, twice B's 62; B from 64, half A's 128, to its own.
    const lo = [2]f64{ 124.0 / 128.0, 1 };
    const hi = [2]f64{ 1, 128.0 / 124.0 };
    const y = try gpa.alloc(f32, 2 * 256);
    defer gpa.free(y);
    for (0..12 * 44100 / 256) |_| {
        proc.render(&e, y, 2);
        for (0..2) |d| {
            const rate = 1 + e.decks[d].pitch.load(.monotonic);
            try std.testing.expect(rate >= lo[d] * (1 - max_nudge) - 1e-3 and rate <= hi[d] * (1 + max_nudge) + 1e-3);
        }
    }
    try std.testing.expect(e.decks[0].sync.load(.monotonic) and !e.decks[1].sync.load(.monotonic));
    try std.testing.expectApproxEqAbs(@as(f32, 124.0 / 128.0 - 1), e.decks[0].pitch.load(.monotonic), max_nudge + 1e-3);
}

/// Clicks on channel `c` at `beats`, each 0.5 plus 0.03 per beat (mod 16),
/// so that the beat a click came from can be told.
fn countingTrack(gpa: Allocator, beats: []const f32, c: usize, secs: f32) !*Track {
    const t = try clickTrack(gpa, beats, c, secs);
    for (beats, 0..) |b, k| {
        const i: usize = @intFromFloat(@round(b * 44100));
        if (i < t.frames) t.samples[2 * i + c] = 0.5 + 0.03 * @as(f32, @floatFromInt(k % 16));
    }
    return t;
}

/// What a click of 1 on channel `c` comes out as, from the first click in
/// `y`, which is from beat `k`: the EQ's crossovers spread it a little.
fn clickScale(gpa: Allocator, y: []const f32, c: usize, k: usize) !f32 {
    const at = try clickFrames(gpa, y, c);
    defer gpa.free(at);
    return @abs(y[2 * @as(usize, @intFromFloat(at[0])) + c]) / (0.5 + 0.03 * @as(f32, @floatFromInt(k % 16)));
}

/// The beat each click on channel `c` came from, and its frame.
fn countClicks(gpa: Allocator, y: []const f32, c: usize, scale: f32) !struct { frames: []f64, beats: []usize } {
    const at = try clickFrames(gpa, y, c);
    errdefer gpa.free(at);
    const beats = try gpa.alloc(usize, at.len);
    for (beats, at) |*b, f| b.* = @intFromFloat(@round(@max(0, (@abs(y[2 * @as(usize, @intFromFloat(f)) + c]) / scale - 0.5) / 0.03)));
    return .{ .frames = at, .beats = beats };
}

test "a loop repeats whole beats on time, and its seams do not click" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |kl| {
        var e: Engine = .init(gpa, std.testing.io);
        const proc = try Proc.create(gpa, 44100);
        defer proc.destroy(gpa);
        defer e.deinit(proc);
        e.sample_rate.store(44100, .monotonic);
        var bb: [64]f32 = undefined;
        try e.load(0, try countingTrack(gpa, steadyBeats(&bb, 0.1, 120), 0, 30));
        e.decks[0].keylock.store(kl, .monotonic);
        e.setXfade(0);
        e.play(0, true);
        const y0 = try renderSecs(gpa, &e, proc, 2.3);
        defer gpa.free(y0);
        // Beat 4 (2.1 s) has just played: the loop is beats 4 and 5.
        e.loop(0, 2);
        const y = try renderSecs(gpa, &e, proc, 6);
        defer gpa.free(y);
        const k = try countClicks(gpa, y, 0, try clickScale(gpa, y0, 0, 0));
        defer gpa.free(k.frames);
        defer gpa.free(k.beats);
        try std.testing.expect(k.beats.len >= 11);
        if (!kl) for (k.beats, 0..) |b, i| try std.testing.expectEqual(@as(usize, 5 - i % 2), b);
        const tol: f64 = if (kl) 20 else 1;
        for (k.frames[1..], k.frames[0 .. k.frames.len - 1]) |b, a| try std.testing.expect(@abs(b - a - 22050) <= tol);
    }

    // A tone whose cycles do not fit the loop: the seam is smooth.
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    var bb: [64]f32 = undefined;
    const t = try clickTrack(gpa, steadyBeats(&bb, 0.1, 120), 0, 30);
    // 115.5 cycles a beat: the seam turns it upside down.
    const w = 2 * std.math.pi * 231.0 / 44100.0;
    for (0..t.frames) |i| {
        const v: f32 = @floatCast(0.5 * @sin(w * @as(f64, @floatFromInt(i))));
        t.samples[2 * i] = v;
        t.samples[2 * i + 1] = v;
    }
    try e.load(0, t);
    e.play(0, true);
    const y0 = try renderSecs(gpa, &e, proc, 0.3);
    defer gpa.free(y0);
    e.loop(0, 1);
    const y = try renderSecs(gpa, &e, proc, 3);
    defer gpa.free(y);
    var worst: f32 = 0;
    for (y[2..], y[0 .. y.len - 2]) |b, a| worst = @max(worst, @abs(b - a));
    // Gain 0.8 and master 0.9 on the tone's own largest step.
    try std.testing.expect(worst < 1.3 * 0.8 * 0.9 * @cos(std.math.pi / 4.0) * 0.5 * w);
    try std.testing.expect(e.decks[0].frame() < 0.6 * 44100);
}

test "halving and doubling a loop keeps its start; a manual loop of any length scales too" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    var bb: [64]f32 = undefined;
    const t = try countingTrack(gpa, steadyBeats(&bb, 0.1, 120), 0, 30);
    try e.load(0, t);
    e.setXfade(0);
    var buf: [2 * 256]f32 = undefined;
    const mk = &t.marks;
    const secs = struct {
        fn of(v: u64) f64 {
            return @as(f64, @floatFromInt(v >> fp_shift)) / 44100;
        }
    }.of;

    // Nothing plays a loop: nothing to scale.
    e.scaleLoop(0, 2);
    proc.render(&e, &buf, 2);
    try std.testing.expect(!mk.looping.load(.monotonic));

    // IN at beat 3 (1.1 s), OUT three beats on.
    e.seekSecs(0, 1.1);
    e.play(0, true);
    proc.render(&e, &buf, 2);
    e.loopIn(0);
    const y = try renderSecs(gpa, &e, proc, 1.5);
    defer gpa.free(y);
    e.loopOut(0);
    proc.render(&e, &buf, 2);
    try std.testing.expect(mk.looping.load(.monotonic));
    try std.testing.expectApproxEqAbs(@as(f64, 2.6), secs(mk.loop_out.load(.monotonic)), 1e-3);

    // Twice ×2 at once: 12 beats; then ½: 6; the start stays.
    e.scaleLoop(0, 2);
    e.scaleLoop(0, 2);
    proc.render(&e, &buf, 2);
    try std.testing.expectApproxEqAbs(@as(f64, 1.1), secs(mk.loop_in.load(.monotonic)), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f64, 7.1), secs(mk.loop_out.load(.monotonic)), 1e-3);
    e.scaleLoop(0, 0.5);
    proc.render(&e, &buf, 2);
    try std.testing.expectApproxEqAbs(@as(f64, 4.1), secs(mk.loop_out.load(.monotonic)), 1e-3);
    try std.testing.expect(mk.looping.load(.monotonic));
}

test "the cue button, and hot cues that keep the beat" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    var bb: [64]f32 = undefined;
    const t = try countingTrack(gpa, steadyBeats(&bb, 0.1, 120), 0, 30);
    try e.load(0, t);
    e.setXfade(0);
    var buf: [2 * 256]f32 = undefined;

    // Stopped off the cue point: it moves to the nearest beat, beat 3.
    e.seekSecs(0, 1.55);
    e.cue(0, true);
    e.cue(0, false);
    proc.render(&e, &buf, 2);
    try std.testing.expectEqual(@as(u64, 1.6 * 44100), t.marks.cue.load(.monotonic) >> fp_shift);
    try std.testing.expectEqual(@as(u64, 1.6 * 44100), e.decks[0].frame());
    // Held, it plays; let go, it goes back.
    e.cue(0, true);
    const held = try renderSecs(gpa, &e, proc, 1.2);
    defer gpa.free(held);
    try std.testing.expect(e.decks[0].playing.load(.monotonic));
    e.cue(0, false);
    proc.render(&e, &buf, 2);
    try std.testing.expect(!e.decks[0].playing.load(.monotonic));
    try std.testing.expectEqual(@as(u64, 1.6 * 44100), e.decks[0].frame());

    // Hot cue 1 at beat 3, played from beat 9 a little after the beat:
    // beat 3 comes in where beat 10 would have.
    e.hotCue(0, 0, false);
    e.seekSecs(0, 4.5);
    e.play(0, true);
    const y0 = try renderSecs(gpa, &e, proc, 0.12);
    defer gpa.free(y0);
    e.hotCue(0, 0, false);
    const y = try renderSecs(gpa, &e, proc, 2);
    defer gpa.free(y);
    const k = try countClicks(gpa, y, 0, try clickScale(gpa, y0, 0, 9));
    defer gpa.free(k.frames);
    defer gpa.free(k.beats);
    try std.testing.expectEqualSlices(usize, &.{ 4, 5, 6, 7 }, k.beats);
    const first = 0.5 * 44100 - 0.12 * 44100 + 0.1 * 44100;
    for (k.frames, 0..) |f, i| try std.testing.expect(@abs(f - first - 22050 * @as(f64, @floatFromInt(i))) <= 1);
}

test "a synced deck loops in time, and a leader's short loop does not drag it" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    var ba: [64]f32 = undefined;
    var bb: [64]f32 = undefined;
    try e.load(0, try clickTrack(gpa, steadyBeats(&ba, 0.1, 120), 0, 30));
    try e.load(1, try clickTrack(gpa, steadyBeats(&bb, 0.3, 126), 1, 30));
    e.play(0, true);
    e.setSync(1, true);
    e.play(1, true);
    const y0 = try renderSecs(gpa, &e, proc, 2);
    defer gpa.free(y0);
    e.loop(1, 1);
    const y1 = try renderSecs(gpa, &e, proc, 5);
    defer gpa.free(y1);
    try std.testing.expect(try worstOffset(gpa, y1, 0) <= 2);

    // A's half-beat loop: B goes on at A's tempo, on the beats A would play.
    e.reloop(1);
    e.loop(0, 0.5);
    const y2 = try renderSecs(gpa, &e, proc, 4);
    defer gpa.free(y2);
    const r = try clickFrames(gpa, y2, 1);
    defer gpa.free(r);
    try std.testing.expect(r.len >= 6);
    for (r[1..], r[0 .. r.len - 1]) |b, a| try std.testing.expect(@abs(b - a - 22050) <= 2);
    // Out of it, A is lined up again.
    e.reloop(0);
    const y3 = try renderSecs(gpa, &e, proc, 4);
    defer gpa.free(y3);
    try std.testing.expect(try worstOffset(gpa, y3, 4410) <= 2);
}

test "an echo lands on the deck's beats at any pitch" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    e.setXfade(0);
    var buf: [64]f32 = undefined;
    try e.load(0, try clickTrack(gpa, steadyBeats(&buf, 0.5, 120), 0, 20));
    e.decks[0].setPitch(0.06);
    e.decks[0].setFx(.echo, true, 1, 0.5);
    e.play(0, true);
    const y = try renderSecs(gpa, &e, proc, 6);
    defer gpa.free(y);
    // Clicks, each with its echo half a beat on: a beat is 22050 / 1.06 frames.
    const at = try clickFrames(gpa, y, 0);
    defer gpa.free(at);
    const half = 22050.0 / 1.06 / 2.0;
    var n: f64 = 0;
    var sum: f64 = 0;
    for (at[1..], at[0 .. at.len - 1]) |b, a| {
        if (a < 44100) continue;
        // Peaks of clicks at fractional positions: a frame or two either way.
        try std.testing.expectApproxEqAbs(half, b - a, 2);
        sum += b - a;
        n += 1;
    }
    try std.testing.expect(n > 12);
    try std.testing.expectApproxEqAbs(half, sum / n, 0.5);
}

/// Four tones, one a stem each: drums, bass, vocals and the rest, which is
/// not stored. `leave_out` drops one from the track; `stems` attaches them.
fn toneTrack(gpa: Allocator, secs: f32, leave_out: ?usize, stems: bool) !*Track {
    const hz = [4]f32{ 200, 80, 1000, 3000 };
    const frames: usize = @intFromFloat(secs * 44100);
    const x = try gpa.alloc(f32, 2 * frames);
    var parts: [3][]f32 = undefined;
    for (&parts) |*q| q.* = try gpa.alloc(f32, 2 * frames);
    for (0..frames) |i| {
        var sum: f32 = 0;
        for (hz, 0..) |f, k| {
            const v = 0.2 * @sin(std.math.tau * f * @as(f32, @floatFromInt(i)) / 44100);
            if (k < 3) parts[k][2 * i], parts[k][2 * i + 1] = .{ v, v };
            if (leave_out != k) sum += v;
        }
        x[2 * i], x[2 * i + 1] = .{ sum, sum };
    }
    const t = try testTrack(gpa, x);
    defer for (parts) |q| gpa.free(q);
    if (stems) {
        const st = try gpa.create(Stems);
        st.* = .{ .parts = undefined };
        for (&st.parts, parts) |*q, part| q.* = try quantize(gpa, part);
        t.stems.store(st, .monotonic);
    }
    return t;
}

/// The amplitude of the tone at `hz` in the left channel of `y` (Hann window).
fn toneLevel(y: []const f32, hz: f32) f32 {
    const n = y.len / 2;
    var re: f64 = 0;
    var im: f64 = 0;
    var wsum: f64 = 0;
    for (0..n) |i| {
        const fi: f64 = @floatFromInt(i);
        const w = 0.5 - 0.5 * @cos(std.math.tau * fi / @as(f64, @floatFromInt(n)));
        const ph = std.math.tau * hz * fi / 44100;
        re += w * y[2 * i] * @cos(ph);
        im += w * y[2 * i] * @sin(ph);
        wsum += w;
    }
    return @floatCast(2 * @sqrt(re * re + im * im) / wsum);
}

/// Deck A alone at +6%, key lock on or off, from 1 s in.
fn toneEngine(gpa: Allocator, t: *Track, keylock: bool) !struct { e: *Engine, p: *Proc } {
    const e = try gpa.create(Engine);
    e.* = .init(gpa, std.testing.io);
    const p = try Proc.create(gpa, 44100);
    e.sample_rate.store(44100, .monotonic);
    e.setXfade(0);
    try e.load(0, t);
    e.decks[0].setPitch(0.06);
    e.decks[0].keylock.store(keylock, .monotonic);
    e.seekSecs(0, 1);
    e.play(0, true);
    return .{ .e = e, .p = p };
}

fn dropEngine(gpa: Allocator, x: anytype) void {
    x.e.deinit(x.p);
    x.p.destroy(gpa);
    gpa.destroy(x.e);
}

test "stems at full play the track as it is; one turned down leaves the rest" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |kl| {
        const with = try toneEngine(gpa, try toneTrack(gpa, 4, null, true), kl);
        defer dropEngine(gpa, with);
        const plain = try toneEngine(gpa, try toneTrack(gpa, 4, null, false), kl);
        defer dropEngine(gpa, plain);
        const a = try renderSecs(gpa, with.e, with.p, 0.5);
        defer gpa.free(a);
        const b = try renderSecs(gpa, plain.e, plain.p, 0.5);
        defer gpa.free(b);
        try std.testing.expectEqualSlices(f32, b, a);

        // Vocals down: the track without them.
        with.e.decks[0].setStem(.vocals, 0);
        const no_vox = try toneEngine(gpa, try toneTrack(gpa, 4, 2, false), kl);
        defer dropEngine(gpa, no_vox);
        gpa.free(try renderSecs(gpa, no_vox.e, no_vox.p, 0.5));
        const c = try renderSecs(gpa, with.e, with.p, 1);
        defer gpa.free(c);
        const d = try renderSecs(gpa, no_vox.e, no_vox.p, 1);
        defer gpa.free(d);
        if (!kl) {
            var worst: f32 = 0;
            for (c[2 * 22050 ..], d[2 * 22050 ..]) |u, v| worst = @max(worst, @abs(u - v));
            try std.testing.expect(worst < 1e-5);
        } else {
            // A restarted stretcher comes out in other phases: compare the
            // tones' levels.
            for ([_]f32{ 200, 80, 1000, 3000 }, 0..) |hz, k| {
                const got = toneLevel(c[2 * 22050 ..], hz);
                const want = toneLevel(d[2 * 22050 ..], hz);
                if (k == 2) try std.testing.expect(got < 0.001) else try std.testing.expectApproxEqRel(want, got, 0.02);
            }
        }
    }
}

test "each stem's waveform is as loud as it, the rest's as what the stems leave" {
    const gpa = std.testing.allocator;
    const t = try toneTrack(gpa, 1, null, true);
    defer t.destroy(gpa);
    const whole = t.stems.load(.monotonic).?;
    const n = whole.len();
    const st = try Stems.incomplete(gpa, n, whole.parts[0].unit, 44100);
    defer st.destroy(gpa);
    for (&st.parts, whole.parts) |*q, p| {
        @memcpy(q.samples, p.samples);
        q.unit = p.unit;
    }
    for (0..Stems.blocks(n)) |k| st.measure(t.samples, k);
    // Four tones at 0.2; the last point is short.
    const tone: i32 = analysis.level(0.2);
    for (0..4) |s| for (st.wave.part(s)[0 .. st.wave.points - 1]) |v| try std.testing.expect(@abs(v - tone) <= 6);
}

test "stems still coming are heard only once in where the deck plays" {
    const gpa = std.testing.allocator;
    const t = try toneTrack(gpa, 4, null, true);
    const st = t.stems.load(.monotonic).?;
    st.ready = try gpa.alloc(std.atomic.Value(u64), (Stems.blocks(st.len()) + 63) / 64);
    @memset(st.ready, .init(0));
    st.complete.store(false, .monotonic);
    const with = try toneEngine(gpa, t, false);
    defer dropEngine(gpa, with);
    const plain = try toneEngine(gpa, try toneTrack(gpa, 4, null, false), false);
    defer dropEngine(gpa, plain);
    const no_vox = try toneEngine(gpa, try toneTrack(gpa, 4, 2, false), false);
    defer dropEngine(gpa, no_vox);
    gpa.free(try renderSecs(gpa, with.e, with.p, 0.5));
    gpa.free(try renderSecs(gpa, plain.e, plain.p, 0.5));
    gpa.free(try renderSecs(gpa, no_vox.e, no_vox.p, 0.5));

    // Vocals down with none of them in: the whole track still.
    with.e.decks[0].setStem(.vocals, 0);
    const a = try renderSecs(gpa, with.e, with.p, 0.5);
    defer gpa.free(a);
    const b = try renderSecs(gpa, plain.e, plain.p, 0.5);
    defer gpa.free(b);
    try std.testing.expectEqualSlices(f32, b, a);
    gpa.free(try renderSecs(gpa, no_vox.e, no_vox.p, 0.5));

    // In: they go.
    for (0..Stems.blocks(st.len())) |k| st.put(k);
    const c = try renderSecs(gpa, with.e, with.p, 1);
    defer gpa.free(c);
    const d = try renderSecs(gpa, no_vox.e, no_vox.p, 1);
    defer gpa.free(d);
    var worst: f32 = 0;
    for (c[2 * 22050 ..], d[2 * 22050 ..]) |u, v| worst = @max(worst, @abs(u - v));
    try std.testing.expect(worst < 1e-5);
}

test "a stem turned off goes at once, under key lock too" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |kl| {
        const off = try toneEngine(gpa, try toneTrack(gpa, 4, null, true), kl);
        defer dropEngine(gpa, off);
        const on = try toneEngine(gpa, try toneTrack(gpa, 4, null, true), kl);
        defer dropEngine(gpa, on);
        gpa.free(try renderSecs(gpa, off.e, off.p, 0.5));
        gpa.free(try renderSecs(gpa, on.e, on.p, 0.5));
        off.e.decks[0].setStem(.vocals, 0);
        const a = try renderSecs(gpa, off.e, off.p, 0.3);
        defer gpa.free(a);
        const b = try renderSecs(gpa, on.e, on.p, 0.3);
        defer gpa.free(b);
        // The vocals' tone, 0.2 through the deck's gain and the master: when
        // the difference first reaches half of it.
        const level: f32 = 0.2 * 0.8 * 0.9;
        var first: usize = a.len / 2;
        for (0..a.len / 2) |i| if (@abs(b[2 * i] - a[2 * i]) > level / 2) {
            first = i;
            break;
        };
        // 10 ms smoothing; under key lock the stretcher was fed 120 ms ahead.
        try std.testing.expect(first < 441);
    }
}

/// The vocals' tone (1000 Hz) in window `k` of half a second (the echo's
/// length without a grid) from frame 0 of `y`, its edges left out.
fn echoWindow(y: []const f32, k: usize) f32 {
    const len = 22050;
    return toneLevel(y[2 * (k * len + len / 10) .. 2 * (k * len + len * 9 / 10)], 1000);
}

/// Deck A at rate 1 from 1 s in, the vocals' level heard there (`.level`).
fn echoEngine(gpa: Allocator, keylock: bool) !struct { e: *Engine, p: *Proc, level: f32 } {
    const x = try toneEngine(gpa, try toneTrack(gpa, 8, null, true), keylock);
    x.e.decks[0].setPitch(0);
    const y = try renderSecs(gpa, x.e, x.p, 1);
    defer gpa.free(y);
    return .{ .e = x.e, .p = x.p, .level = toneLevel(y[2 * 22050 ..], 1000) };
}

test "a preset echoes out the stems it turns off, an echo length a repeat, quieter each" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |kl| {
        const z = try echoEngine(gpa, kl);
        defer dropEngine(gpa, z);
        z.e.decks[0].toggleStemPreset(.instrumental);
        const y = try renderSecs(gpa, z.e, z.p, 5.5);
        defer gpa.free(y);
        var want: f32 = z.level;
        for (0..9) |k| {
            want *= throw_fb;
            try std.testing.expectApproxEqRel(want, echoWindow(y, k), 0.08);
        }
        try std.testing.expect(echoWindow(y, 9) < z.level * 0.002);
        try std.testing.expect(echoWindow(y, 10) < z.level * 0.002);
        // The rest plays on as it was.
        try std.testing.expectApproxEqRel(z.level, toneLevel(y[2 * 2205 .. 2 * 22050], 200), 0.05);
        try std.testing.expectEqual(@as(u8, 0), z.e.decks[0].stem_throw.load(.monotonic));
        try std.testing.expect(z.p.throws.now[0] == null);
    }
}

test "the echo off, or a stem turned off alone, cuts" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |kl| for (0..2) |how| {
        const z = try echoEngine(gpa, kl);
        defer dropEngine(gpa, z);
        const k = &z.e.decks[0];
        if (how == 0) {
            k.stem_echo.store(false, .monotonic);
            k.toggleStemPreset(.instrumental);
        } else k.toggleStem(.vocals);
        const y = try renderSecs(gpa, z.e, z.p, 1);
        defer gpa.free(y);
        try std.testing.expect(echoWindow(y, 0) < z.level * 0.01);
        try std.testing.expect(z.p.throws.now[0] == null);
    };
}

test "stems back while they echo out: the echo fades out under them" {
    const gpa = std.testing.allocator;
    for ([_]bool{ false, true }) |kl| {
        const z = try echoEngine(gpa, kl);
        defer dropEngine(gpa, z);
        z.e.decks[0].toggleStemPreset(.instrumental);
        gpa.free(try renderSecs(gpa, z.e, z.p, 0.3));
        z.e.decks[0].toggleStemPreset(.instrumental);
        const y = try renderSecs(gpa, z.e, z.p, 1);
        defer gpa.free(y);
        // In phase with the vocals (500 periods back): with the echo still
        // in, 1.6 times as loud.
        try std.testing.expectApproxEqRel(z.level, toneLevel(y[2 * 4410 .. 2 * 22050], 1000), 0.05);
        try std.testing.expect(z.p.throws.now[0] == null);
    }
}

test "a throw's taps: the stretch before it again, a length on each, fading at the edges" {
    const t: stretch.Throw = .init(1000, 100, .{ 1, 0, 0, 0 }, 0.5, 0.1, 10);
    try std.testing.expect(t.tap(1099) == null);
    try std.testing.expect(t.tap(999) == null);
    const a = t.tap(1150).?;
    try std.testing.expectEqual(@as(i64, 100), a.back);
    try std.testing.expectEqual(@as(f32, 0.5), a.level);
    try std.testing.expectEqual(@as(f32, 0.25), t.tap(1250).?.level);
    try std.testing.expectEqual(@as(i64, 200), t.tap(1250).?.back);
    // 0.5, 0.25, 0.125: the next is under 0.1.
    try std.testing.expect(t.tap(1350).?.level > 0);
    try std.testing.expect(t.tap(1450) == null);
    try std.testing.expectEqual(@as(i64, 1400), t.end());
    try std.testing.expect(t.tap(1100).?.level < 0.05);
    try std.testing.expect(t.tap(1199).?.level < 0.05);
    var s = t;
    s.stopAt(1150);
    try std.testing.expect(s.tap(1155).?.level < 0.5);
    try std.testing.expect(s.tap(1160) == null);
    try std.testing.expectEqual(@as(i64, 1160), s.end());
}

/// A at 120 bpm and B at 126, both in bars of four, A playing from 0 and B
/// cued at 0 with its fader down.
fn planDecks(gpa: Allocator, e: *Engine) !void {
    e.sample_rate.store(44100, .monotonic);
    var ba: [128]f32 = undefined;
    var bb: [128]f32 = undefined;
    const a = try clickTrack(gpa, steadyBeats(&ba, 0.1, 120), 0, 60);
    const b = try clickTrack(gpa, steadyBeats(&bb, 0.3, 126), 1, 60);
    var downs: [32]u32 = undefined;
    for (&downs, 0..) |*x, i| x.* = @intCast(4 * i);
    a.analysis.downbeats = try gpa.dupe(u32, &downs);
    b.analysis.downbeats = try gpa.dupe(u32, &downs);
    try e.load(0, a);
    try e.load(1, b);
    e.decks[1].setGain(0);
    e.play(0, true);
}

/// Renders until deck `d` is at grid beat `beat`, or stops.
fn renderTo(e: *Engine, proc: *Proc, d: u1, beat: f64) void {
    var y: [512]f32 = undefined;
    proc.render(e, &y, 2);
    const t = proc.tracks[d].?;
    while (proc.playing[d] and t.grid.at(proc.place(d)) < beat) proc.render(e, &y, 2);
}

fn gridBeat(proc: *Proc, d: u1) f64 {
    return proc.tracks[d].?.grid.at(proc.place(d));
}

test "a jump waits for the next beat and lands as far into the target's bar; stopped, the deck is cued there" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    renderTo(&e, proc, 0, 5.2);
    e.barJump(0, 32, false);
    var y: [512]f32 = undefined;
    proc.render(&e, &y, 2);
    try std.testing.expectEqual(@as(f32, 32), e.decks[0].jump_to.load(.monotonic));
    var last: f64 = 0;
    while (!std.math.isNan(e.decks[0].jump_to.load(.monotonic))) {
        last = gridBeat(proc, 0);
        try std.testing.expect(last < 6);
        proc.render(&e, &y, 2);
    }
    try std.testing.expect(last > 5.9);
    // Beat 6 is the bar's third: the third of bar 32's.
    const now = gridBeat(proc, 0);
    try std.testing.expect(now >= 34 - 0.02 and now < 34.05);
    try std.testing.expect(proc.playing[0]);

    e.barJump(1, 16, false);
    proc.render(&e, &y, 2);
    try std.testing.expectApproxEqAbs(@as(f64, 16), gridBeat(proc, 1), 1e-6);
    try std.testing.expectEqual(proc.heads[1], e.decks[1].playhead.load(.monotonic));
    try std.testing.expectEqual(proc.heads[1], proc.tracks[1].?.marks.cue.load(.monotonic));
    try std.testing.expect(!proc.playing[1]);
}

test "a jump now lands on its beat at once, as a hot cue; an unloaded deck stops" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    renderTo(&e, proc, 0, 5.2);
    e.barJump(0, 32, true);
    var y: [512]f32 = undefined;
    proc.render(&e, &y, 2);
    try std.testing.expect(std.math.isNan(e.decks[0].jump_to.load(.monotonic)));
    // One render on from beat 32 itself.
    try std.testing.expect(gridBeat(proc, 0) >= 32 and gridBeat(proc, 0) < 32.05);

    e.unload(0);
    proc.render(&e, &y, 2);
    try std.testing.expect(proc.tracks[0] == null and !proc.playing[0]);
    try std.testing.expect(e.loaded[0] == null);
    try std.testing.expect(!e.decks[0].playing.load(.monotonic));
}

test "a hand on an armed blend, even at 0, stays on it when the plan is sent again: B from the next bar" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.startPlan(.{ .kind = .blend, .to = 1, .at = 32, .entry = 8, .beats = 16 });
    renderTo(&e, proc, 0, 5.2);
    e.ridePlan(0);
    renderTo(&e, proc, 0, 6);
    // The page sends it again, B cued elsewhere.
    e.startPlan(.{ .kind = .blend, .to = 1, .at = 32, .entry = 4, .beats = 16 });
    renderTo(&e, proc, 0, 6.5);
    try std.testing.expectEqual(@as(f32, 0), e.plan_ride.load(.monotonic));
    renderTo(&e, proc, 0, 8.6);
    try std.testing.expect(proc.playing[1]);
    try std.testing.expectEqual(PlanState.running, e.plan_state.load(.monotonic));
    try std.testing.expectApproxEqAbs(@as(f32, 0), e.plan_beat.load(.monotonic), 1e-3);
}

test "a blend ridden by hand starts on A's next bar, stays where the fader has it, runs on when let go, and is done at the end" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    // Planned for bar 9, taken by hand on bar 2: from bar 3 (beat 8).
    e.startPlan(.{ .kind = .blend, .to = 1, .at = 32, .entry = 8, .beats = 16 });
    renderTo(&e, proc, 0, 5.2);
    e.ridePlan(0.5);
    renderTo(&e, proc, 0, 7.9);
    try std.testing.expect(!proc.playing[1]);
    renderTo(&e, proc, 0, 8.6);
    try std.testing.expect(proc.playing[1]);
    try std.testing.expectEqual(PlanState.running, e.plan_state.load(.monotonic));
    try std.testing.expectApproxEqAbs(barAt(proc, 0), barAt(proc, 1), 0.01);
    try std.testing.expectEqual(@as(f32, 0.5), e.plan_ride.load(.monotonic));

    // Halfway, however long it is held: B all in, the lows not swapped,
    // the tempo halfway from A's 120 to B's 126.
    renderTo(&e, proc, 0, 14);
    try std.testing.expectApproxEqAbs(@as(f32, 8), e.plan_beat.load(.monotonic), 1e-3);
    try std.testing.expectEqual(@as(f32, 0.8), e.decks[1].gain.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 0.8), e.decks[0].gain.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 0), e.decks[1].eq[eq_low].load(.monotonic));
    try std.testing.expectApproxEqAbs(@as(f32, 0.025), e.decks[0].pitch.load(.monotonic), 0.002);

    // Back: B out again, A at its own tempo.
    e.ridePlan(0);
    renderTo(&e, proc, 0, 15);
    try std.testing.expectApproxEqAbs(@as(f32, 0), e.plan_beat.load(.monotonic), 1e-3);
    try std.testing.expectEqual(@as(f32, 0), e.decks[1].gain.load(.monotonic));
    try std.testing.expectApproxEqAbs(@as(f32, 0), e.decks[0].pitch.load(.monotonic), 0.002);

    // Let go: on by A's beats from there.
    e.ridePlan(null);
    renderTo(&e, proc, 0, 19);
    try std.testing.expectApproxEqAbs(@as(f32, 4), e.plan_beat.load(.monotonic), 0.1);
    try std.testing.expect(std.math.isNan(e.plan_ride.load(.monotonic)));

    // To the end by hand: done, B leads at its own tempo.
    e.ridePlan(1);
    var y: [512]f32 = undefined;
    var i: usize = 0;
    while (e.plan_state.load(.monotonic) != .idle and i < 400) : (i += 1) proc.render(&e, &y, 2);
    try std.testing.expectEqual(PlanState.idle, e.plan_state.load(.monotonic));
    try std.testing.expect(!proc.playing[0] and proc.playing[1]);
    try std.testing.expect(e.decks[0].sync.load(.monotonic) and !e.decks[1].sync.load(.monotonic));
    try std.testing.expectApproxEqAbs(@as(f32, 0), e.decks[1].pitch.load(.monotonic), 1e-3);
    try std.testing.expect(std.math.isNan(e.plan_ride.load(.monotonic)));
}

test "a planned blend starts B on A's bar, swaps the lows mid-way and hands B the lead" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.startPlan(.{ .kind = .blend, .to = 1, .at = 16, .entry = 8, .beats = 16 });
    renderTo(&e, proc, 0, 15.5);
    try std.testing.expect(!proc.playing[1]);
    try std.testing.expectEqual(PlanState.armed, e.plan_state.load(.monotonic));

    renderTo(&e, proc, 0, 17);
    try std.testing.expect(proc.playing[1]);
    try std.testing.expectEqual(PlanState.running, e.plan_state.load(.monotonic));
    // B's bar 3 came in on A's bar 5, at A's tempo.
    try std.testing.expectApproxEqAbs(@as(f64, 9), gridBeat(proc, 1), 0.02);
    try std.testing.expectApproxEqAbs(barAt(proc, 0), barAt(proc, 1), 0.01);
    try std.testing.expect(e.decks[1].gain.load(.monotonic) > 0 and e.decks[1].gain.load(.monotonic) < 0.2);
    try std.testing.expectEqual(@as(f32, 0), e.decks[1].eq[eq_low].load(.monotonic));

    renderTo(&e, proc, 0, 25.5);
    try std.testing.expectEqual(@as(f32, 0.8), e.decks[1].gain.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 1), e.decks[1].eq[eq_low].load(.monotonic));
    try std.testing.expectEqual(@as(f32, 0), e.decks[0].eq[eq_low].load(.monotonic));
    // A fades out over the second half.
    try std.testing.expectApproxEqAbs(@as(f32, 0.8 * (1 - 0.0923)), e.decks[0].gain.load(.monotonic), 0.01);

    renderTo(&e, proc, 0, 40);
    var y: [512]f32 = undefined;
    proc.render(&e, &y, 2);
    try std.testing.expect(!proc.playing[0] and proc.playing[1]);
    try std.testing.expectEqual(PlanState.idle, e.plan_state.load(.monotonic));
    // A's controls back for its next track; B leads at its own tempo.
    try std.testing.expectEqual(@as(f32, 0.8), e.decks[0].gain.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 1), e.decks[0].eq[eq_low].load(.monotonic));
    try std.testing.expect(e.decks[0].sync.load(.monotonic) and !e.decks[1].sync.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 0), e.decks[1].pitch.load(.monotonic));
}

test "an armed blend matches B's trim to A's loudness for good, and its EQ to A's tone while A sounds" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    // B 6 dB quieter than A, 3 dB more bass and 4 dB fewer highs.
    e.loaded[0].?.analysis.level = .{ .lufs = -8, .tone = .{ -2, -9, -14 } };
    e.loaded[1].?.analysis.level = .{ .lufs = -14, .tone = .{ 1, -9, -18 } };
    e.startPlan(.{ .kind = .blend, .to = 1, .at = 8, .entry = 0, .beats = 16 });
    renderTo(&e, proc, 0, 9);
    try std.testing.expectApproxEqAbs(fromDb(6), e.decks[1].trim.load(.monotonic), 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 1), e.decks[0].trim.load(.monotonic), 1e-6);
    // A beat in, the dip has barely begun.
    try std.testing.expectApproxEqAbs(fromDb(4), e.decks[1].eq[eq_high].load(.monotonic), 0.005);
    try std.testing.expectApproxEqAbs(@as(f32, 6), e.plan_match[0].load(.monotonic), 1e-3);

    // Lows swapped, both decks near full: B's lows near A's, the mids and
    // highs dipped, B's tone letting go as A starts to fade.
    renderTo(&e, proc, 0, 17.5);
    const p: plan.Plan = .{ .kind = .blend, .to = 1, .at = 8, .entry = 0, .beats = 16 };
    const b = e.plan_beat.load(.monotonic);
    const hold = plan.level(p, false, .mid, b).?;
    const w = plan.presence(p, b);
    try std.testing.expect(hold < 0.8 and w > 0.8);
    try std.testing.expectApproxEqAbs(fromDb(-3 * w), e.decks[1].eq[eq_low].load(.monotonic), 0.01);
    try std.testing.expectApproxEqAbs(hold, e.decks[0].eq[eq_mid].load(.monotonic), 0.01);
    try std.testing.expectApproxEqAbs(hold * fromDb(4 * w), e.decks[1].eq[eq_high].load(.monotonic), 0.01);

    renderTo(&e, proc, 0, 40);
    var y: [512]f32 = undefined;
    proc.render(&e, &y, 2);
    try std.testing.expectEqual(PlanState.idle, e.plan_state.load(.monotonic));
    // A gone: B on its own tone at A's loudness; A's EQ back.
    try std.testing.expectApproxEqAbs(fromDb(6), e.decks[1].trim.load(.monotonic), 1e-3);
    for (0..3) |band| try std.testing.expectEqual(@as(f32, 1), e.decks[1].eq[band].load(.monotonic));
    try std.testing.expectEqual(@as(f32, 1), e.decks[0].eq[eq_mid].load(.monotonic));
    try std.testing.expect(std.math.isNan(e.plan_match[0].load(.monotonic)));
}

test "no match on split outputs, nor when it is off; a load starts at trim 1" {
    const gpa = std.testing.allocator;
    for ([_]bool{ true, false }) |split| {
        var e: Engine = .init(gpa, std.testing.io);
        const proc = try Proc.create(gpa, 44100);
        defer proc.destroy(gpa);
        defer e.deinit(proc);
        try planDecks(gpa, &e);
        var y: [512]f32 = undefined;
        proc.render(&e, &y, 2);
        e.split.store(split, .monotonic);
        e.level_match.store(split, .monotonic);
        e.loaded[0].?.analysis.level = .{ .lufs = -8, .tone = .{ -2, -9, -14 } };
        e.loaded[1].?.analysis.level = .{ .lufs = -14, .tone = .{ 1, -9, -18 } };
        e.decks[1].setTrim(0.5);
        e.startPlan(.{ .kind = .blend, .to = 1, .at = 8, .entry = 0, .beats = 16 });
        renderTo(&e, proc, 0, 12);
        try std.testing.expectEqual(@as(f32, 0.5), e.decks[1].trim.load(.monotonic));
        try std.testing.expect(std.math.isNan(e.plan_match[0].load(.monotonic)));
    }
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.decks[0].setTrim(0.5);
    var bb: [128]f32 = undefined;
    try e.load(0, try clickTrack(gpa, steadyBeats(&bb, 0.3, 126), 0, 60));
    var y: [512]f32 = undefined;
    proc.render(&e, &y, 2);
    try std.testing.expectEqual(@as(f32, 1), e.decks[0].trim.load(.monotonic));
}

test "a load brings its track to the deck playing, else to -10 LUFS (a quiet one up as far as its peaks allow), once its loudness is known" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    var bb: [128]f32 = undefined;
    var y: [512]f32 = undefined;
    const cases = [_]struct { lufs: f32, peak: f32, db: f32 }{
        .{ .lufs = -6, .peak = -0.2, .db = -4 },
        .{ .lufs = -14, .peak = -8, .db = 4 },
        .{ .lufs = -14, .peak = -3, .db = 2 },
        .{ .lufs = -14, .peak = -0.5, .db = 0 },
        .{ .lufs = -30, .peak = -20, .db = 6 },
    };
    for (cases) |c| {
        const t = try clickTrack(gpa, steadyBeats(&bb, 0.3, 126), 0, 2);
        t.analysis.level = .{ .lufs = c.lufs, .tone = .{ 0, 0, 0 } };
        t.analysis.peak_dbfs = c.peak;
        try e.load(1, t);
        proc.render(&e, &y, 2);
        try std.testing.expectApproxEqAbs(fromDb(c.db), e.decks[1].trim.load(.monotonic), 1e-4);
    }
    {
        // A heard at -8 LUFS 6 dB down: B at -12 comes 2 dB down, its peaks aside.
        e.loaded[0].?.analysis.level = .{ .lufs = -8, .tone = .{ 0, 0, 0 } };
        e.decks[0].setTrim(0.5);
        const t = try clickTrack(gpa, steadyBeats(&bb, 0.3, 126), 0, 2);
        t.analysis.level = .{ .lufs = -12, .tone = .{ 0, 0, 0 } };
        t.analysis.peak_dbfs = 0;
        try e.load(1, t);
        proc.render(&e, &y, 2);
        try std.testing.expectApproxEqAbs(0.5 * fromDb(4), e.decks[1].trim.load(.monotonic), 1e-4);
        e.play(0, false);
        proc.render(&e, &y, 2);
    }
    // Measured after the load: set then, not once it plays or its trim moved.
    const How = enum { idle, playing, played, moved, moved_back, as_they_are };
    for ([_]How{ .idle, .playing, .played, .moved, .moved_back, .as_they_are }) |how| {
        e.level_match.store(how != .as_they_are, .monotonic);
        const t = try clickTrack(gpa, steadyBeats(&bb, 0.3, 126), 0, 2);
        t.analysis.level = .{ .lufs = -6, .tone = .{ 0, 0, 0 } };
        t.analysed.store(false, .release);
        try e.load(1, t);
        proc.render(&e, &y, 2);
        try std.testing.expectEqual(@as(f32, 1), e.decks[1].trim.load(.monotonic));
        if (how == .playing or how == .played) e.play(1, true);
        if (how == .moved) e.decks[1].setTrim(0.7);
        if (how == .moved_back) {
            e.decks[1].setTrim(0.7);
            e.decks[1].setTrim(1);
        }
        proc.render(&e, &y, 2);
        if (how == .played) {
            e.play(1, false);
            proc.render(&e, &y, 2);
        }
        t.analysed.store(true, .release);
        proc.render(&e, &y, 2);
        const want: f32 = switch (how) {
            .idle => fromDb(-4),
            .moved => 0.7,
            .playing, .played, .moved_back, .as_they_are => 1,
        };
        try std.testing.expectApproxEqAbs(want, e.decks[1].trim.load(.monotonic), 1e-4);
        e.play(1, false);
    }
}

test "the master's peak before its clip is held for 3 s" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    e.sample_rate.store(44100, .monotonic);
    const x = try gpa.alloc(f32, 2 * 44100 * 8);
    for (0..x.len / 2) |i| {
        const v: f32 = 0.9 * @sin(2 * std.math.pi * 110 * @as(f32, @floatFromInt(i)) / 44100);
        x[2 * i] = v;
        x[2 * i + 1] = v;
    }
    try e.load(0, try testTrack(gpa, x));
    var z: [512]f32 = undefined;
    proc.render(&e, &z, 2);
    e.decks[0].setGain(1);
    e.decks[0].setTrim(2);
    e.setMaster(1);
    e.play(0, true);
    var y = try renderSecs(gpa, &e, proc, 1);
    const loud = e.master_hot.load(.monotonic);
    gpa.free(y);
    try std.testing.expect(loud > 1);
    e.decks[0].setTrim(0.25);
    y = try renderSecs(gpa, &e, proc, 2);
    gpa.free(y);
    try std.testing.expectEqual(loud, e.master_hot.load(.monotonic));
    y = try renderSecs(gpa, &e, proc, 2);
    gpa.free(y);
    try std.testing.expect(e.master_hot.load(.monotonic) < loud / 4);
}

test "a control touched during a plan is the DJ's from then on" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.startPlan(.{ .kind = .blend, .to = 1, .at = 8, .entry = 0, .beats = 16 });
    renderTo(&e, proc, 0, 18);
    e.decks[0].setGain(0.5);
    renderTo(&e, proc, 0, 22);
    try std.testing.expectEqual(@as(f32, 0.5), e.decks[0].gain.load(.monotonic));
    try std.testing.expect(e.plan_taken.load(.monotonic) & 1 != 0);
    // The rest of the plan carries on.
    try std.testing.expectEqual(@as(f32, 0), e.decks[0].eq[eq_low].load(.monotonic));
    try std.testing.expectEqual(@as(f32, 0.8), e.decks[1].gain.load(.monotonic));
    renderTo(&e, proc, 0, 40);
    try std.testing.expectEqual(@as(f32, 0.5), e.decks[0].gain.load(.monotonic));
}

test "a plan cancelled armed never starts; cancelled running, everything stays" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.startPlan(.{ .kind = .blend, .to = 1, .at = 8, .entry = 0, .beats = 16 });
    renderTo(&e, proc, 0, 6);
    e.cancelPlan();
    renderTo(&e, proc, 0, 10);
    try std.testing.expect(!proc.playing[1]);
    try std.testing.expectEqual(PlanState.idle, e.plan_state.load(.monotonic));

    e.startPlan(.{ .kind = .blend, .to = 1, .at = 12, .entry = 0, .beats = 16 });
    renderTo(&e, proc, 0, 22);
    e.cancelPlan();
    renderTo(&e, proc, 0, 23);
    const gain = e.decks[0].gain.load(.monotonic);
    renderTo(&e, proc, 0, 40);
    try std.testing.expect(proc.playing[0] and proc.playing[1]);
    try std.testing.expectEqual(gain, e.decks[0].gain.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 0), e.decks[0].eq[eq_low].load(.monotonic));
}

test "what a plan stopped midway left goes back on the next load, or at once on a deck stopped" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    const gain = e.decks[0].gain.load(.monotonic);
    e.startPlan(.{ .kind = .blend, .to = 1, .at = 8, .entry = 0, .beats = 16 });
    renderTo(&e, proc, 0, 21);
    e.cancelPlan();
    renderTo(&e, proc, 0, 22);
    try std.testing.expect(e.decks[0].gain.load(.monotonic) < gain);
    try std.testing.expectEqual(@as(f32, 0), e.decks[0].eq[eq_low].load(.monotonic));

    var beats: [128]f32 = undefined;
    try e.load(0, try clickTrack(gpa, steadyBeats(&beats, 0.1, 120), 0, 60));
    renderTo(&e, proc, 1, 24);
    try std.testing.expectEqual(gain, e.decks[0].gain.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 1), e.decks[0].eq[eq_low].load(.monotonic));

    // B now leads into A; B stopped by hand midway gets its controls back.
    var downs: [32]u32 = undefined;
    for (&downs, 0..) |*x, i| x.* = @intCast(4 * i);
    proc.tracks[0].?.analysis.downbeats = try gpa.dupe(u32, &downs);
    const b_gain = e.decks[1].gain.load(.monotonic);
    const b0 = @round(gridBeat(proc, 1) / 4) * 4 + 8;
    e.startPlan(.{ .kind = .blend, .to = 0, .at = b0, .entry = 0, .beats = 16 });
    renderTo(&e, proc, 1, b0 + 13);
    try std.testing.expect(e.decks[1].gain.load(.monotonic) < b_gain);
    e.play(1, false);
    renderTo(&e, proc, 0, gridBeat(proc, 0) + 1);
    try std.testing.expectEqual(PlanState.idle, e.plan_state.load(.monotonic));
    try std.testing.expectEqual(b_gain, e.decks[1].gain.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 1), e.decks[1].eq[eq_low].load(.monotonic));
}

test "a plan now starts on A's next bar; a cut stops A there" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    renderTo(&e, proc, 0, 5.3);
    e.startPlan(.{ .kind = .cut, .to = 1, .at = null, .entry = 4, .beats = 0 });
    renderTo(&e, proc, 0, 7.9);
    try std.testing.expect(!proc.playing[1]);
    renderTo(&e, proc, 0, 8.5);
    try std.testing.expect(!proc.playing[0] and proc.playing[1]);
    try std.testing.expectApproxEqAbs(@as(f64, 8), gridBeat(proc, 0), 0.02);
    // In at A's level.
    try std.testing.expectEqual(@as(f32, 0.8), e.decks[1].gain.load(.monotonic));
}

test "an echo plan rings A's echo out over B, then puts A's echo back" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.startPlan(.{ .kind = .echo, .to = 1, .at = 16, .entry = 0, .beats = 8 });
    renderTo(&e, proc, 0, 15.5);
    try std.testing.expect(e.decks[0].fx[echo_fx].on.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 0.8), e.decks[0].gain.load(.monotonic));
    renderTo(&e, proc, 0, 16.5);
    try std.testing.expect(!e.decks[0].fx[echo_fx].on.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 0), e.decks[0].gain.load(.monotonic));
    try std.testing.expect(proc.playing[1]);
    renderTo(&e, proc, 0, 30);
    var y: [512]f32 = undefined;
    proc.render(&e, &y, 2);
    try std.testing.expect(!proc.playing[0]);
    try std.testing.expectEqual(@as(f32, 0.8), e.decks[0].gain.load(.monotonic));
    try std.testing.expectEqual(effects.defaults[echo_fx].amount, e.decks[0].fx[echo_fx].amount.load(.monotonic));
}

test "a roll plan rolls A 3/4 of a beat over the bar before; B starts on the bar at its own tempo" {
    const gpa = std.testing.allocator;
    const rl = @intFromEnum(effects.Kind.roll);
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.startPlan(.{ .kind = .roll, .to = 1, .at = 16, .entry = 0, .beats = 4 });
    renderTo(&e, proc, 0, 11.9);
    try std.testing.expect(!e.decks[0].fx[rl].on.load(.monotonic));
    renderTo(&e, proc, 0, 12.5);
    try std.testing.expect(e.decks[0].fx[rl].on.load(.monotonic));
    try std.testing.expectEqual(@as(f32, plan.roll_beats), e.decks[0].fx[rl].beats.load(.monotonic));
    try std.testing.expect(!proc.playing[1]);
    renderTo(&e, proc, 0, 17);
    try std.testing.expect(!proc.playing[0] and proc.playing[1]);
    try std.testing.expectApproxEqAbs(@as(f64, 16), gridBeat(proc, 0), 0.02);
    renderTo(&e, proc, 1, gridBeat(proc, 1) + 4);
    // A gone on the bar: B at its own 126, not A's 120.
    try std.testing.expectEqual(@as(f32, 0), e.decks[1].pitch.load(.monotonic));
    // A's roll as it was, for its next track.
    try std.testing.expect(!e.decks[0].fx[rl].on.load(.monotonic));
    try std.testing.expectEqual(effects.defaults[rl].beats, e.decks[0].fx[rl].beats.load(.monotonic));
}

test "the master goes to the recording's tap as it plays; with a mixer in hardware nothing does" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.rec.buf = try gpa.alloc(f32, 2 * record.Tap.cap);
    e.rec.on.store(true, .seq_cst);
    var y: [4 * 256]f32 = undefined;
    for (0..20) |_| proc.render(&e, &y, 4);
    try std.testing.expectEqual(@as(u64, 20 * 256), e.rec.tail.load(.monotonic));
    const at = 2 * (19 * 256);
    for (0..256) |i| {
        try std.testing.expectEqual(y[4 * i], e.rec.buf[at + 2 * i]);
        try std.testing.expectEqual(y[4 * i + 1], e.rec.buf[at + 2 * i + 1]);
    }
    try std.testing.expect(@reduce(.Max, @abs(@as(@Vector(2 * 256, f32), e.rec.buf[at..][0 .. 2 * 256].*))) > 0);
    e.split.store(true, .monotonic);
    proc.render(&e, &y, 4);
    try std.testing.expectEqual(@as(u64, 20 * 256), e.rec.tail.load(.monotonic));
}

test "a roll plan cancelled while A rolls lets the roll go at once" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    const rl = @intFromEnum(effects.Kind.roll);
    e.startPlan(.{ .kind = .roll, .to = 1, .at = 16, .entry = 0, .beats = 4 });
    renderTo(&e, proc, 0, 13);
    try std.testing.expect(e.decks[0].fx[rl].on.load(.monotonic));
    e.cancelPlan();
    renderTo(&e, proc, 0, 13.5);
    try std.testing.expect(!e.decks[0].fx[rl].on.load(.monotonic));
    try std.testing.expectEqual(effects.defaults[rl].beats, e.decks[0].fx[rl].beats.load(.monotonic));
    try std.testing.expect(proc.playing[0] and !proc.playing[1]);
}

test "a custom plan moves each deck as its shape says, plays its effect, then puts it all back" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.level_match.store(false, .monotonic);
    var sh: plan.Shape = .{};
    const g = @intFromEnum(plan.Lane.gain);
    sh.ramps[1][g] = .{ .s = 0, .e = 0, .from = 1, .to = 1 };
    sh.ramps[0][g] = .{ .s = 0.5, .e = 1, .from = 1, .to = 0 };
    sh.ramps[0][@intFromEnum(plan.Lane.high)] = .{ .s = 0, .e = 0.5, .from = 1, .to = 0.25 };
    sh.effects[0] = .{ .kind = .reverb, .s = 0.5, .e = 0.75, .amount = 0.3 };
    const rv = @intFromEnum(effects.Kind.reverb);
    e.startPlan(.{ .kind = .custom, .to = 1, .at = 8, .entry = 0, .beats = 16, .shape = &sh });
    renderTo(&e, proc, 0, 12);
    try std.testing.expectEqual(@as(f32, 0.8), e.decks[1].gain.load(.monotonic));
    try std.testing.expect(!e.decks[0].fx[rv].on.load(.monotonic));
    renderTo(&e, proc, 0, 17);
    // Both gains up: the highs dip to hold the level.
    const go = e.decks[0].gain.load(.monotonic) / 0.8;
    try std.testing.expectApproxEqAbs(0.25 / @sqrt(1 + go * go), e.decks[0].eq[eq_high].load(.monotonic), 1e-4);
    try std.testing.expect(e.decks[0].fx[rv].on.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 0.3), e.decks[0].fx[rv].amount.load(.monotonic));
    try std.testing.expect(!e.decks[0].fx[echo_fx].on.load(.monotonic));
    renderTo(&e, proc, 0, 21);
    try std.testing.expect(!e.decks[0].fx[rv].on.load(.monotonic));
    renderTo(&e, proc, 0, 30);
    var y: [512]f32 = undefined;
    proc.render(&e, &y, 2);
    try std.testing.expect(!proc.playing[0]);
    try std.testing.expectEqual(@as(f32, 0.8), e.decks[0].gain.load(.monotonic));
    try std.testing.expectEqual(@as(f32, 1), e.decks[0].eq[eq_high].load(.monotonic));
    try std.testing.expectEqual(effects.defaults[rv].amount, e.decks[0].fx[rv].amount.load(.monotonic));
}

test "a scratch plan scratches the incoming deck's sound over the outgoing deck's last bar, then lets it go on the bar" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.level_match.store(false, .monotonic);
    const sh: plan.Shape = .{ .session = scratch.fill(&.{ scratch.find("baby").?, scratch.find("forward").? }, 4) };
    e.startPlan(.{ .kind = .scratch, .to = 1, .at = 8, .entry = 0, .beats = 4, .shape = &sh });
    renderTo(&e, proc, 0, 3.9);
    try std.testing.expect(proc.scr[1] == null);
    var worst: f64 = 0;
    var closed = false;
    var moved: f64 = 0;
    var y: [512]f32 = undefined;
    while (gridBeat(proc, 0) < 7.9) {
        proc.render(&e, &y, 2);
        const s = proc.scr[1] orelse continue;
        // Its record where the session has it; the deck itself stopped.
        const want = s.cue + scratch.at(&s.session, s.b1, 0.5).pos * s.fpb;
        worst = @max(worst, @abs(proc.place(1) - want));
        moved = @max(moved, proc.place(1) - s.cue);
        try std.testing.expect(!proc.playing[1]);
        try std.testing.expectEqual(@as(f32, 0.8), e.decks[1].gain.load(.monotonic));
        if (proc.cut[1] < 0.01) closed = true;
    }
    try std.testing.expect(worst < 0.002 * 44100);
    // Half a beat of its track each way; the forward's pull back silent.
    try std.testing.expectApproxEqRel(0.5 * proc.tracks[1].?.beatGrid().period(0), moved, 0.05);
    try std.testing.expect(closed);
    renderTo(&e, proc, 0, 9);
    try std.testing.expect(proc.scr[1] == null);
    try std.testing.expect(proc.playing[1]);
    try std.testing.expect(!proc.playing[0]);
    try std.testing.expectEqual(@as(f32, 1), proc.cut[1]);
    // Let go on the bar, from its entry.
    try std.testing.expect(gridBeat(proc, 1) < 0.3);
    renderTo(&e, proc, 1, 2);
    try std.testing.expectApproxEqAbs(@as(f64, 2), gridBeat(proc, 1), 0.05);
}

test "a scratch technique held scratches the beat it came in while the deck's time goes on, and lets it go back on time" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    renderTo(&e, proc, 0, 4.3);
    e.decks[0].scratch.store(scratch.find("baby").?, .monotonic);
    var y: [512]f32 = undefined;
    proc.render(&e, &y, 2);
    const s0 = proc.scr[0].?;
    try std.testing.expect(s0.ghost != null);
    // From the beat it came on in.
    try std.testing.expectApproxEqAbs(proc.tracks[0].?.beatGrid().frameAt(4), s0.cue, 1);
    const t = proc.tracks[0].?;
    var lo: f64 = 1e12;
    var hi: f64 = 0;
    for (0..80) |_| {
        proc.render(&e, &y, 2);
        lo = @min(lo, proc.place(0));
        hi = @max(hi, proc.place(0));
    }
    // Back and forth over half a beat from it, the deck's time on past it.
    const fpb = t.beatGrid().period(4);
    try std.testing.expect(lo > s0.cue - 0.05 * fpb and hi < s0.cue + 0.6 * fpb);
    const ghost = proc.scr[0].?.ghost.?;
    // 81 chunks of 256 frames at 120 bpm: 0.94 of a beat on.
    try std.testing.expectApproxEqAbs(4.3 + 81.0 * 256.0 / 22050.0, t.grid.at(ghost), 0.02);
    e.decks[0].scratch.store(scratch.none, .monotonic);
    proc.render(&e, &y, 2);
    try std.testing.expect(proc.scr[0] == null);
    try std.testing.expectApproxEqAbs(t.grid.at(ghost), gridBeat(proc, 0), 0.05);
    try std.testing.expect(proc.playing[0]);
    // A stopped deck's is scratched from where it is, not from its cue,
    // and stays stopped; at half the length, half as far.
    const parked = proc.tracks[1].?.beatGrid().frameAt(8);
    proc.jump(1, fixed(parked));
    e.decks[1].scr_length.store(0.5, .monotonic);
    e.decks[1].scratch.store(scratch.find("chirp").?, .monotonic);
    proc.render(&e, &y, 2);
    const s1 = proc.scr[1].?;
    try std.testing.expect(s1.ghost == null);
    try std.testing.expectApproxEqAbs(parked, s1.cue, 1);
    try std.testing.expectEqual(@as(f64, 0.5), s1.size);
    for (0..40) |_| proc.render(&e, &y, 2);
    try std.testing.expect(!proc.playing[1]);
    try std.testing.expect(proc.place(1) >= s1.cue - 1 and proc.place(1) < s1.cue + 0.3 * s1.fpb);
    // Let go: back where it was parked.
    e.decks[1].scratch.store(scratch.none, .monotonic);
    proc.render(&e, &y, 2);
    try std.testing.expectApproxEqAbs(parked, proc.place(1), 1);
}

/// A hand moving deck `d`'s record at `rate` for 10 ms.
fn byHand(e: *Engine, proc: *Proc, d: u1, now: *i64, pos: *f64, rate: f64) void {
    var y: [441 * 2]f32 = undefined;
    e.decks[d].vinyl.set(.{ .pos = pos.*, .rate = rate, .at = now.*, .step = 1.0 / 2000.0 });
    proc.test_now = now.*;
    proc.render(e, &y, 2);
    pos.* += rate * 0.01;
    now.* += 10 * std.time.ns_per_ms;
}

test "a technique held under a hand: the record makes the strokes, the technique's fader cuts them" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.decks[1].vinyl.on.store(true, .monotonic);
    var now: i64 = std.time.ns_per_s;
    var pos: f64 = 2;
    for (0..20) |_| byHand(&e, proc, 1, &now, &pos, 0);
    // Chirp: shut past 0.71 of a stroke, either way.
    e.decks[1].scratch.store(scratch.find("chirp").?, .monotonic);
    byHand(&e, proc, 1, &now, &pos, 0);
    const s = proc.scr[1].?;
    try std.testing.expect(s.hand != null);
    const stroke = scratch.stroke * s.fpb;
    // Out a stroke and a half, and back: shut from 0.71 of the push, open
    // again 0.29 of a stroke after the turn.
    var shut = false;
    var heard = false;
    var far: f64 = 0;
    for (0..72) |k| {
        byHand(&e, proc, 1, &now, &pos, if (k < 36) 1 else -1);
        const u = (proc.place(1) - s.cue) / stroke;
        far = @max(far, u);
        const out = k < 36;
        if ((out and u > 0.8) or (!out and u > far - 0.2)) {
            try std.testing.expect(proc.cut[1] < 0.01);
            shut = true;
        }
        if ((out and u > 0.1 and u < 0.6) or (!out and u < far - 0.4 and u > 0.1)) {
            try std.testing.expect(proc.cut[1] > 0.99);
            heard = true;
        }
    }
    try std.testing.expect(shut and heard);
    // Let go out in a stroke: the record keeps the deck where it has it.
    for (0..20) |_| byHand(&e, proc, 1, &now, &pos, 1);
    for (0..5) |_| byHand(&e, proc, 1, &now, &pos, 0);
    const here = proc.place(1);
    e.decks[1].scratch.store(scratch.none, .monotonic);
    byHand(&e, proc, 1, &now, &pos, 0);
    try std.testing.expect(proc.scr[1] == null);
    try std.testing.expect(here - s.cue > 0.5 * stroke);
    try std.testing.expectApproxEqAbs(here, proc.place(1), 0.01 * stroke);
    // Flare: a click shut each time the record passes the middle, either way.
    e.decks[1].scratch.store(scratch.find("flare").?, .monotonic);
    byHand(&e, proc, 1, &now, &pos, 0);
    const f = proc.scr[1].?;
    var clicks: usize = 0;
    var open = true;
    for (0..48) |k| {
        byHand(&e, proc, 1, &now, &pos, if (k < 24) 1 else -1);
        const u = (proc.place(1) - f.cue) / stroke;
        if (open and proc.cut[1] < 0.5) {
            clicks += 1;
            open = false;
            try std.testing.expect(@abs(u - 0.5) < 0.1);
        } else if (proc.cut[1] > 0.99) open = true;
    }
    try std.testing.expectEqual(@as(usize, 2), clicks);
    try std.testing.expect(proc.cut[1] > 0.99);
    e.decks[1].scratch.store(scratch.none, .monotonic);
    byHand(&e, proc, 1, &now, &pos, 0);
    // Stab: open on the push until 0.65 of a stroke, shut all the way back.
    e.decks[1].scratch.store(scratch.find("stab").?, .monotonic);
    byHand(&e, proc, 1, &now, &pos, 0);
    const st = proc.scr[1].?;
    var pushed = false;
    for (0..96) |k| {
        const out = k < 24 or (k >= 48 and k < 72);
        byHand(&e, proc, 1, &now, &pos, if (out) 1 else -1);
        const u = (proc.place(1) - st.cue) / stroke;
        if (u > 0.75 or (!out and u < 0.9 and k % 48 > 26)) try std.testing.expect(proc.cut[1] < 0.01);
        if (out and k % 48 > 2 and u < 0.55) {
            try std.testing.expect(proc.cut[1] > 0.99);
            pushed = true;
        }
    }
    try std.testing.expect(pushed);
    e.decks[1].scratch.store(scratch.none, .monotonic);
    // The motor turning the record, no hand: the pad plays the whole technique.
    e.decks[0].vinyl.on.store(true, .monotonic);
    var y: [441 * 2]f32 = undefined;
    e.decks[0].vinyl.set(.{ .pos = 0, .rate = 1, .at = now, .step = 1.0 / 2000.0, .steady = 1 });
    proc.render(&e, &y, 2);
    e.decks[0].scratch.store(scratch.find("chirp").?, .monotonic);
    proc.render(&e, &y, 2);
    try std.testing.expect(proc.scr[0].?.hand == null);
}

test "every technique a hand holds: the record keeps the deck; a transformer pulses on the beat, a scribble shakes" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.decks[1].vinyl.on.store(true, .monotonic);
    var now: i64 = std.time.ns_per_s;
    var pos: f64 = 2;
    for (0..10) |_| byHand(&e, proc, 1, &now, &pos, 0);
    for (scratch.library, 0..) |t, i| {
        if (t.out) continue;
        e.decks[1].scratch.store(@intCast(i), .monotonic);
        byHand(&e, proc, 1, &now, &pos, 0);
        const s = proc.scr[1].?;
        try std.testing.expect(s.hand == &scratch.hands[i]);
        const from = proc.place(1);
        for (0..20) |k| byHand(&e, proc, 1, &now, &pos, if (k < 10) 1 else -1);
        // Out 0.1 s and back, as the hand took it, whatever the score's moves.
        try std.testing.expectApproxEqAbs(from, proc.place(1), 0.02 * 44100);
        e.decks[1].scratch.store(scratch.none, .monotonic);
        byHand(&e, proc, 1, &now, &pos, 0);
    }
    // The hand still: a transformer's fader pulses with deck A's beat.
    e.decks[1].scratch.store(scratch.find("transformer").?, .monotonic);
    var open: usize = 0;
    var shut: usize = 0;
    for (0..40) |_| {
        byHand(&e, proc, 1, &now, &pos, 0);
        if (proc.cut[1] > 0.99) open += 1;
        if (proc.cut[1] < 0.01) shut += 1;
    }
    try std.testing.expect(open > 5 and shut > 5);
    e.decks[1].scratch.store(scratch.none, .monotonic);
    byHand(&e, proc, 1, &now, &pos, 0);
    // A scribble shakes the record a hand holds still, by about its score's.
    e.decks[1].scratch.store(scratch.find("scribble").?, .monotonic);
    byHand(&e, proc, 1, &now, &pos, 0);
    const fpb = proc.scr[1].?.fpb;
    var lo: f64 = 1e12;
    var hi: f64 = -1e12;
    for (0..30) |k| {
        byHand(&e, proc, 1, &now, &pos, 0);
        if (k < 5) continue;
        lo = @min(lo, proc.place(1));
        hi = @max(hi, proc.place(1));
    }
    try std.testing.expect(hi - lo > 0.06 * fpb and hi - lo < 0.2 * fpb);
    e.decks[1].scratch.store(scratch.none, .monotonic);
    byHand(&e, proc, 1, &now, &pos, 0);
    // A boomerang: shut on its second stroke, back; a tap open as its third starts.
    e.decks[1].scratch.store(scratch.find("boomerang").?, .monotonic);
    byHand(&e, proc, 1, &now, &pos, 0);
    var taps: usize = 0;
    var was_shut = false;
    for (0..40) |k| {
        byHand(&e, proc, 1, &now, &pos, if (k < 10 or (k >= 20 and k < 30)) 1 else -1);
        if (proc.cut[1] < 0.01) was_shut = true else if (was_shut and proc.cut[1] > 0.5 and k >= 20 and k < 23) {
            taps += 1;
            was_shut = false;
        }
    }
    try std.testing.expect(taps == 1);
}

/// A second of a tone at 44.1 kHz, as a track.
fn toneSound(gpa: Allocator) !*Track {
    const x = try gpa.alloc(f32, 2 * 44100);
    for (0..44100) |i| {
        const v: f32 = 0.5 * @sin(@as(f32, @floatFromInt(i)) * 0.1);
        x[2 * i] = v;
        x[2 * i + 1] = v;
    }
    return testTrack(gpa, x);
}

test "a scratch technique scratches a track with no beats, a short sound, on the other deck's" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    try e.load(1, try toneSound(gpa));
    renderTo(&e, proc, 0, 4.3);
    e.decks[1].scratch.store(scratch.find("baby").?, .monotonic);
    var y: [512]f32 = undefined;
    proc.render(&e, &y, 2);
    const s = proc.scr[1].?;
    try std.testing.expect(s.ghost == null);
    try std.testing.expectEqual(@as(f64, 0), s.cue);
    // Deck A's beat: 120 bpm.
    try std.testing.expectApproxEqAbs(22050, s.fpb, 50);
    var hi: f64 = 0;
    for (0..80) |_| {
        proc.render(&e, &y, 2);
        hi = @max(hi, proc.place(1));
    }
    try std.testing.expect(hi > 0.2 * s.fpb and hi < 0.6 * s.fpb);
    // Twice the velocity: through the technique twice as fast.
    const one = proc.scr[1].?.b1 - proc.scr[1].?.b0;
    e.decks[1].scr_speed.store(2, .monotonic);
    proc.render(&e, &y, 2);
    try std.testing.expectApproxEqAbs(2 * one, proc.scr[1].?.b1 - proc.scr[1].?.b0, 1e-9);
    // Let go: back on its cue. Held again from anywhere: from its cue.
    e.decks[1].scratch.store(scratch.none, .monotonic);
    proc.render(&e, &y, 2);
    try std.testing.expectEqual(@as(f64, 0), proc.place(1));
    e.seekSecs(1, 0.5);
    proc.render(&e, &y, 2);
    try std.testing.expect(proc.place(1) > 20000);
    e.decks[1].scratch.store(scratch.find("chirp").?, .monotonic);
    proc.render(&e, &y, 2);
    try std.testing.expectEqual(@as(f64, 0), proc.scr[1].?.cue);
    for (0..20) |_| proc.render(&e, &y, 2);
    e.decks[1].scratch.store(scratch.none, .monotonic);
    proc.render(&e, &y, 2);
    try std.testing.expectEqual(@as(f64, 0), proc.place(1));
}

test "a stem swap without stems blends" {
    const gpa = std.testing.allocator;
    var e: Engine = .init(gpa, std.testing.io);
    const proc = try Proc.create(gpa, 44100);
    defer proc.destroy(gpa);
    defer e.deinit(proc);
    try planDecks(gpa, &e);
    e.startPlan(.{ .kind = .stems, .to = 1, .at = 8, .entry = 0, .beats = 16 });
    renderTo(&e, proc, 0, 9);
    try std.testing.expectEqual(@as(f32, 0), e.decks[1].eq[eq_low].load(.monotonic));
    try std.testing.expectEqual(@as(f32, 1), e.decks[1].stems[@intFromEnum(Stem.vocals)].load(.monotonic));
}

test "stem presets: a press sets one, a second gives all the stems back; a stem toggles alone" {
    var k: Deck = .{};
    try std.testing.expectEqual(StemPreset.all, k.stemPreset().?);
    k.toggleStemPreset(.instrumental);
    try std.testing.expectEqual(@as(f32, 0), k.stems[@intFromEnum(Stem.vocals)].load(.monotonic));
    try std.testing.expectEqual(StemPreset.instrumental, k.stemPreset().?);
    k.toggleStemPreset(.instrumental);
    try std.testing.expectEqual(StemPreset.all, k.stemPreset().?);
    k.toggleStem(.drums);
    try std.testing.expect(k.stemPreset() == null);
    k.toggleStemPreset(.acapella);
    try std.testing.expectEqual(StemPreset.acapella, k.stemPreset().?);
    k.toggleStem(.drums);
    k.toggleStem(.bass);
    k.toggleStem(.vocals);
    try std.testing.expectEqual(StemPreset.beat, k.stemPreset().?);
}
