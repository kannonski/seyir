//! Track perception: tempo and beats, key (Camelot), loudness, waveform.
//! Works on mono f32 and knows nothing of files. Tempo and beats are scored
//! against madmom (zig/README.md); the key is keynet.zig's.

const std = @import("std");
const fft = @import("fft.zig");
const keynet = @import("keynet.zig");
const netbeats = @import("netbeats.zig");
const Allocator = std.mem.Allocator;
const Io = std.Io;

const note_names = [12][]const u8{ "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
const camelot_major = [12][]const u8{ "8B", "3B", "10B", "5B", "12B", "7B", "2B", "9B", "4B", "11B", "6B", "1B" };
const camelot_minor = [12][]const u8{ "5A", "12A", "7A", "2A", "9A", "4A", "11A", "6A", "1A", "8A", "3A", "10A" };

pub const KeyResult = struct {
    tonic: []const u8,
    mode: []const u8,
    camelot: []const u8,
    confidence: f32,
};

pub const WavePoint = struct { min: f32, max: f32, rms: f32 };

/// How loud some parts of a track are over time (frequency bands, stems),
/// `rate` points a second, each part's points one after another. A point
/// keeps amplitude a (1: a full-scale sine) as `level(a)`.
pub fn Envelopes(comptime parts: []const [:0]const u8) type {
    return struct {
        const Self = @This();
        pub const names = parts;

        rate: f32 = 0,
        points: usize = 0,
        data: []u8 = &.{},

        pub fn init(gpa: Allocator, rate: f32, points: usize) !Self {
            const data = try gpa.alloc(u8, parts.len * points);
            @memset(data, 0);
            return .{ .rate = rate, .points = points, .data = data };
        }

        pub fn deinit(e: *Self, gpa: Allocator) void {
            gpa.free(e.data);
            e.* = .{};
        }

        pub fn part(e: Self, i: usize) []u8 {
            return e.data[i * e.points ..][0..e.points];
        }

        /// Each part as base64, for the browser.
        pub fn jsonStringify(e: Self, js: *std.json.Stringify) std.json.Stringify.Error!void {
            try js.beginObject();
            try js.objectField("rate");
            try js.print("{d}", .{e.rate});
            inline for (parts, 0..) |name, i| {
                try js.objectField(name);
                try js.beginWriteRaw();
                try js.writer.writeByte('"');
                try std.base64.standard.Encoder.encodeWriter(js.writer, e.part(i));
                try js.writer.writeByte('"');
                js.endWriteRaw();
            }
            try js.endObject();
        }
    };
}

/// Lows below 200 Hz, mids to 2 kHz, highs above: a waveform's colours.
pub const BandWave = Envelopes(&.{ "low", "mid", "high" });
pub const StemWave = Envelopes(&.{ "drums", "bass", "vocals", "other" });

/// Amplitude `a` in a byte: its square root, so that quiet parts keep detail.
pub fn level(a: f32) u8 {
    return @intFromFloat(@round(255 * @sqrt(std.math.clamp(a, 0, 1))));
}

/// Samples an envelope point spans: 11.6 ms at 44.1 kHz.
pub const envelope_hop = 512;

/// What energy is made of, over the whole track, loudness aside (DJs match
/// gains): the recipe of the DJ-mix study (zig/README.md, Journey).
pub const Energy = struct {
    /// Mean onset strength: how busy.
    flux: f32 = 0,
    /// Mean rise of the bands below 150 Hz: kick drive.
    kick: f32 = 0,
    /// Shares of the power below 150 Hz and above 4 kHz.
    low: f32 = 0,
    high: f32 = 0,
};

/// How loud a track is, and how the power of its loud parts splits into
/// the EQ's three bands: what matching one track to another needs.
pub const Level = struct {
    /// Gated loudness (ITU-R BS.1770) of the mono mix, LUFS.
    lufs: f32,
    /// Power below 200 Hz, to 2 kHz and above, over the same blocks, in dB
    /// against `lufs`.
    tone: [3]f32,
};

pub const Analysis = struct {
    sample_rate: u32,
    duration_secs: f32,
    bpm: f32,
    beat_offset_secs: f32,
    /// Whether `beats` is a constant grid at `bpm`; if not, it follows the
    /// track's drift and `bpm` is the average.
    steady: bool,
    beats: []f32,
    /// Indices into `beats` of the bars' first beats, when seyir-beats found
    /// them (`useBeats`); empty otherwise.
    downbeats: []u32 = &.{},
    /// Beats a bar, 3 or 4, as `downbeats` mostly have it.
    meter: u8 = 4,
    key: KeyResult,
    loudness_dbfs: f32,
    peak_dbfs: f32,
    waveform: []WavePoint,
    bands: BandWave = .{},
    energy: Energy = .{},
    level: ?Level = null,

    pub fn deinit(a: *Analysis, gpa: Allocator) void {
        gpa.free(a.beats);
        gpa.free(a.downbeats);
        gpa.free(a.waveform);
        a.bands.deinit(gpa);
    }

    /// Takes seyir-beats' beats and downbeats (Beat This!) instead of its
    /// own. Steady by `drifts`' test, the beats become a constant
    /// grid over the whole track, fitted with each beat numbered by whole
    /// periods so that one missed in a break does not bend it, and the bars
    /// every 3 or 4 beats from where most downbeats fall. Otherwise the beats
    /// are kept, less any squeezed in between two a beat apart, and gaps of
    /// whole periods filled; each downbeat on its nearest beat, one of two a
    /// beat apart dropped. Fewer than 16 beats: nothing changes.
    pub fn useBeats(a: *Analysis, gpa: Allocator, net: netbeats.NetBeats) !void {
        const b = net.beats;
        if (b.len < 16) return;
        const p0 = try medianStep(gpa, b);
        if (!(p0 > 0)) return;
        // Times are whole 20 ms frames, so p0 can be 2% off: each beat is
        // numbered from the last one that fell on the grid, not from the first.
        const idx = try gpa.alloc(f64, b.len);
        defer gpa.free(idx);
        const on = try gpa.alloc(bool, b.len);
        defer gpa.free(on);
        var at = b[0];
        var at_k: f64 = 0;
        for (idx, on, b) |*k, *o, t| {
            const x = at_k + (t - at) / p0;
            k.* = @round(x);
            o.* = @abs(x - k.*) < 0.25;
            if (o.*) {
                at = t;
                at_k = k.*;
            }
        }
        var n: f64 = 0;
        var sx: f64 = 0;
        var sy: f64 = 0;
        var sxx: f64 = 0;
        var sxy: f64 = 0;
        for (idx, b, on) |x, y, o| {
            if (!o) continue;
            n += 1;
            sx += x;
            sy += y;
            sxx += x * x;
            sxy += x * y;
        }
        const period = (n * sxy - sx * sy) / (n * sxx - sx * sx);
        const icpt = (sy - period * sx) / n;
        if (!(period > 0)) return;
        // `drifts`' 15 ms, plus the 10 ms a 20 ms frame can put a beat off.
        var far: usize = 0;
        for (idx, b) |x, y| {
            if (@abs(y - icpt - period * x) > 0.025) far += 1;
        }
        const steady = far * 10 <= b.len;

        var beats: std.ArrayList(f32) = .empty;
        errdefer beats.deinit(gpa);
        if (steady) {
            const offset = @mod(icpt, period);
            var k: f64 = 0;
            while (offset + k * period <= a.duration_secs) : (k += 1) try beats.append(gpa, @floatCast(offset + k * period));
        } else {
            const kept = try dropExtras(gpa, b, period);
            defer gpa.free(kept);
            for (kept, 0..) |t, i| {
                if (i > 0) {
                    const gap = t - kept[i - 1];
                    const fill = @round(gap / period) - 1;
                    var j: f64 = 1;
                    while (j <= fill and gap / (fill + 1) > 0.5 * period) : (j += 1) try beats.append(gpa, @floatCast(kept[i - 1] + gap * j / (fill + 1)));
                }
                try beats.append(gpa, @floatCast(t));
            }
        }
        if (beats.items.len < 2) {
            beats.deinit(gpa);
            return;
        }
        const grid = try beats.toOwnedSlice(gpa);
        errdefer gpa.free(grid);
        const found = try downbeatIndices(gpa, grid, net.downbeats, steady);
        const bar: u32 = if (found.len >= 2) meter(found) else 4;
        const downs = try byPeaks(gpa, grid, found, bar, net.peaks);
        gpa.free(a.beats);
        gpa.free(a.downbeats);
        a.beats = grid;
        a.downbeats = downs;
        a.meter = @intCast(bar);
        a.steady = steady;
        a.bpm = @floatCast(60 / period);
        a.beat_offset_secs = grid[0];
    }
};

/// Median of the steps between successive times.
fn medianStep(gpa: Allocator, t: []const f64) !f64 {
    const d = try gpa.alloc(f64, t.len - 1);
    defer gpa.free(d);
    for (d, 0..) |*x, i| x.* = t[i + 1] - t[i];
    std.mem.sort(f64, d, {}, std.sort.asc(f64));
    return d[d.len / 2];
}

/// `b` less each beat squeezed in: between two others a beat apart, or so
/// close to another that no beat can be between them.
fn dropExtras(gpa: Allocator, b: []const f64, period: f64) ![]f64 {
    var out: std.ArrayList(f64) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, b);
    var i: usize = 1;
    while (i < out.items.len) {
        const t = out.items;
        const x = t[i] - t[i - 1];
        const y = if (i + 1 < t.len) t[i + 1] - t[i] else std.math.inf(f64);
        if (x < 0.7 * period and y < 0.7 * period and @abs(x + y - period) < 0.25 * period) {
            _ = out.orderedRemove(i);
        } else if (x < 0.4 * period) {
            // Of its two ends, the one whose going leaves a step nearer a beat.
            const drop_last = if (i + 1 < t.len) @abs(t[i + 1] - t[i - 1] - period) else std.math.inf(f64);
            const drop_first = if (i >= 2) @abs(t[i] - t[i - 2] - period) else std.math.inf(f64);
            _ = out.orderedRemove(if (drop_first < drop_last) i - 1 else i);
        } else i += 1;
    }
    return out.toOwnedSlice(gpa);
}

/// A bar every `bar` beats, starting where most of `near` (the beats
/// downbeats fell on) say; where the beats drift, the start moves when more
/// of them say so than it costs, a bar of another length then between.
/// Downbeats in half bars, out of place, or missing in a break move nothing.
fn phased(gpa: Allocator, n: usize, near: []const u32, bar: u32) ![]u32 {
    // A move costs as much as two downbeats; one off the bar's start counts
    // a little against it (Viterbi over the start; 32 worst T7 tracks, README).
    const move: f32 = 2;
    const off: f32 = 0.3;
    const back = try gpa.alloc(u8, n * bar);
    defer gpa.free(back);
    var score: [4]f32 = @splat(0);
    var next = near;
    for (0..n) |i| {
        const vote = next.len > 0 and next[0] == i;
        if (vote) next = next[1..];
        var best: u8 = 0;
        for (1..bar) |p| {
            if (score[p] > score[best]) best = @intCast(p);
        }
        const top = score[best];
        for (0..bar) |p| {
            const stay = score[p] >= top - move;
            back[i * bar + p] = if (stay) @intCast(p) else best;
            score[p] = if (stay) score[p] else top - move;
            if (vote) score[p] += if (i % bar == p) 1 else -off;
        }
    }
    var p: u8 = 0;
    for (1..bar) |q| {
        if (score[q] > score[p]) p = @intCast(q);
    }
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    var i = n;
    while (i > 0) {
        i -= 1;
        if (i % bar == p) try out.append(gpa, @intCast(i));
        p = back[i * bar + p];
    }
    std.mem.reverse(u32, out.items);
    return out.toOwnedSlice(gpa);
}

/// Beats a bar: 3 or 4, whichever the downbeats' spacing mostly says; 2 or
/// 8 apart (half bars, two bars) count for 4, 6 for 3.
fn meter(near: []const u32) u32 {
    var three: usize = 0;
    var four: usize = 0;
    for (near[1..], near[0 .. near.len - 1]) |x, y| switch (x - y) {
        3, 6 => three += 1,
        2, 4, 8 => four += 1,
        else => {},
    };
    return if (three > four) 3 else 4;
}

/// Every 3rd or 4th beat from where the downbeats, each on its nearest
/// beat, mostly fall: over the whole track with a steady grid, else
/// following them (`phased`).
fn downbeatIndices(gpa: Allocator, beats: []const f32, downbeats: []const f64, steady: bool) ![]u32 {
    var near: std.ArrayList(u32) = .empty;
    errdefer near.deinit(gpa);
    for (downbeats) |t| {
        var lo: usize = 0;
        var hi: usize = beats.len;
        while (lo < hi) {
            const mid = (lo + hi) / 2;
            if (beats[mid] < t) lo = mid + 1 else hi = mid;
        }
        var k = @min(lo, beats.len - 1);
        if (k > 0 and @abs(beats[k - 1] - t) < @abs(beats[k] - t)) k -= 1;
        if (near.items.len == 0 or near.items[near.items.len - 1] != k) try near.append(gpa, @intCast(k));
    }
    if (near.items.len < 2) return near.toOwnedSlice(gpa);
    defer near.deinit(gpa);
    const bar = meter(near.items);
    if (!steady) return phased(gpa, beats.len, near.items, bar);
    var phase: [4]usize = @splat(0);
    for (near.items) |x| phase[x % bar] += 1;
    var first: u32 = 0;
    for (0..bar) |p| {
        if (phase[p] > phase[first]) first = @intCast(p);
    }
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    var k = first;
    while (k < beats.len) : (k += bar) try out.append(gpa, k);
    return out.toOwnedSlice(gpa);
}

/// `downs` (taken), bar 1 moved by the beats, fewer than a bar, that put
/// allin1's downbeats most on it: each beat counts the highest peak within
/// 25 ms, each place in the bar the mean over its beats. Club tracks only
/// (`netbeats.readPeaks`): on 787 DJ transitions bars then line up on 78.9%
/// instead of 69.5% (README).
fn byPeaks(gpa: Allocator, beats: []const f32, downs: []u32, bar: u32, peaks: []const netbeats.Peak) ![]u32 {
    if (downs.len < 2 or peaks.len == 0) return downs;
    var sum: [4]f32 = @splat(0);
    var count: [4]u32 = @splat(0);
    var d: usize = 0;
    var j: usize = 0;
    for (beats[downs[0]..], downs[0]..) |t, i| {
        while (d + 1 < downs.len and downs[d + 1] <= i) d += 1;
        const at = i - downs[d];
        if (at >= bar) continue;
        while (j < peaks.len and peaks[j].t < t - 0.025) j += 1;
        var high: f32 = 0;
        for (peaks[j..]) |p| {
            if (p.t > t + 0.025) break;
            high = @max(high, p.p);
        }
        sum[at] += high;
        count[at] += 1;
    }
    var by: u32 = 0;
    for (0..bar) |k| {
        if (count[k] < 4) return downs;
        if (sum[k] / @as(f32, @floatFromInt(count[k])) > sum[by] / @as(f32, @floatFromInt(count[by]))) by = @intCast(k);
    }
    if (by == 0) return downs;
    defer gpa.free(downs);
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(gpa);
    if (downs[0] + by >= bar) try out.append(gpa, downs[0] + by - bar);
    for (downs) |x| if (x + by < beats.len) try out.append(gpa, x + by);
    return out.toOwnedSlice(gpa);
}

pub const Options = struct {
    waveform_buckets: usize = 6000,
    bpm_min: f32 = 60.0,
    bpm_max: f32 = 200.0,
    /// Found already in the same audio: the network is not run.
    key: ?KeyResult = null,
};

/// The key of Camelot code `camelot` ("8A"), as `estimateKey` gives it but
/// for its confidence: 0, not known.
pub fn keyOfCamelot(camelot: []const u8) ?KeyResult {
    for (0..12) |t| {
        if (std.mem.eql(u8, camelot, camelot_minor[t])) return .{ .tonic = note_names[t], .mode = "minor", .camelot = camelot_minor[t], .confidence = 0 };
        if (std.mem.eql(u8, camelot, camelot_major[t])) return .{ .tonic = note_names[t], .mode = "major", .camelot = camelot_major[t], .confidence = 0 };
    }
    return null;
}

pub fn analyzeInterleaved(gpa: Allocator, io: Io, interleaved: []const f32, channels: u16, sample_rate: u32, opts: Options) !Analysis {
    const ch: usize = @max(channels, 1);
    if (ch == 1) return analyzeMono(gpa, io, interleaved, sample_rate, opts);
    const mono = try gpa.alloc(f32, interleaved.len / ch);
    defer gpa.free(mono);
    {
        const parts = std.math.clamp(mono.len / (1 << 16), 1, 8);
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (0..parts) |i| g.async(io, mixPart, .{ interleaved, ch, mono, mono.len * i / parts, mono.len * (i + 1) / parts });
        try g.await(io);
    }
    return analyzeMono(gpa, io, mono, sample_rate, opts);
}

fn mixPart(interleaved: []const f32, ch: usize, mono: []f32, lo: usize, hi: usize) void {
    for (mono[lo..hi], lo..) |*o, f| {
        var acc: f32 = 0;
        for (0..ch) |c| acc += interleaved[f * ch + c];
        o.* = acc / @as(f32, @floatFromInt(ch));
    }
}

pub fn analyzeMono(gpa: Allocator, io: Io, mono: []const f32, sample_rate: u32, opts: Options) !Analysis {
    const sr: f32 = @floatFromInt(sample_rate);
    const duration_secs = @as(f32, @floatFromInt(mono.len)) / sr;

    var key_task = if (opts.key == null) io.async(estimateKey, .{ gpa, io, mono, sample_rate }) else null;
    defer if (key_task) |*f| if (f.cancel(io)) |_| {} else |_| {};

    var shape_task = io.async(shape, .{ gpa, mono, opts.waveform_buckets, sr });
    var shaped = false;
    defer if (!shaped) if (shape_task.cancel(io)) |x| {
        gpa.free(x.waveform);
        gpa.free(x.segments);
    } else |_| {};

    const on = try onsetEnvelope(gpa, io, mono, sr);
    defer gpa.free(on.env);
    defer gpa.free(on.body);
    defer gpa.free(on.tri);
    var bands = try bandWave(gpa, on.tri, mono.len, sr);
    errdefer bands.deinit(gpa);
    const grid = try beatGrid(gpa, on, try estimateTempo(gpa, on.env, on.rate, opts.bpm_min, opts.bpm_max), duration_secs);
    errdefer gpa.free(grid.beats);

    const key = if (key_task) |*f| try f.await(io) else opts.key.?;
    const sh = try shape_task.await(io);
    shaped = true;
    const loud = sh.loud;
    const waveform = sh.waveform;
    errdefer gpa.free(waveform);
    defer gpa.free(sh.segments);

    return .{
        .bands = bands,
        .energy = on.energy,
        .sample_rate = sample_rate,
        .duration_secs = duration_secs,
        .bpm = grid.bpm,
        .beat_offset_secs = grid.offset,
        .steady = grid.steady,
        .beats = grid.beats,
        .key = key,
        .loudness_dbfs = loud[0],
        .peak_dbfs = loud[1],
        .waveform = waveform,
        .level = levelOf(sh.segments, on.tri, sr),
    };
}

/// Only the energy, without tempo or key.
pub fn energyOf(gpa: Allocator, io: Io, mono: []const f32, sample_rate: u32) !Energy {
    const on = try onsetEnvelope(gpa, io, mono, @floatFromInt(sample_rate));
    gpa.free(on.env);
    gpa.free(on.body);
    gpa.free(on.tri);
    return on.energy;
}

fn hann(gpa: Allocator, n: usize) ![]f32 {
    const w = try gpa.alloc(f32, n);
    for (w, 0..) |*v, i| {
        const x = std.math.pi * @as(f32, @floatFromInt(i)) / @as(f32, @floatFromInt(n - 1));
        const s = @sin(x);
        v.* = s * s;
    }
    return w;
}

const Onsets = struct {
    env: []f32,
    /// The same below 2.5 kHz: kicks, snares and claps without the hi-hats,
    /// which often sit between the beats.
    body: []f32,
    /// Each frame's power below 200 Hz, to 2 kHz and above, as `bandLog`
    /// sums it.
    tri: [][3]f32,
    /// Frames per second.
    rate: f64,
    /// Time of frame 0, s.
    t0: f64,
    energy: Energy = .{},
};

/// A part's sums towards `Energy`.
const EnergySums = struct {
    power: [max_bands]f64 = @splat(0),
    flux: f64 = 0,
    kick: f64 = 0,
};

const onset_fft = 1024;
const onset_hop = 128;
const max_bands = 64;

/// Six bands per octave from 30 Hz to 16 kHz, those holding at least one bin.
const Bands = struct {
    /// Band b sums bins first[b] until first[b + 1].
    first: [max_bands + 1]u16 = undefined,
    n: usize = 0,
    /// The first `body` bands lie below 2.5 kHz, the first `low` below
    /// 150 Hz; from `high` on, above 4 kHz. The first `bass` start below
    /// 200 Hz and the first `treble` below 2 kHz: a waveform's colours.
    body: usize = 0,
    low: usize = 0,
    high: usize = max_bands,
    bass: usize = 0,
    treble: usize = 0,

    fn init(sr: f32) Bands {
        var bs: Bands = .{};
        var last: i32 = -1;
        for (0..onset_fft / 2 + 1) |k| {
            const f = @as(f32, @floatFromInt(k)) * sr / onset_fft;
            if (f < 30) continue;
            if (f > 16000) break;
            const b: i32 = @intFromFloat(6 * @log2(f / 30));
            if (b != last) {
                bs.first[bs.n] = @intCast(k);
                bs.n += 1;
                if (f < 2500) bs.body = bs.n;
                if (f < 150) bs.low = bs.n;
                if (f < 200) bs.bass = bs.n;
                if (f < 2000) bs.treble = bs.n;
                if (f > 4000 and bs.high == max_bands) bs.high = bs.n - 1;
                last = b;
            }
            bs.first[bs.n] = @intCast(k + 1);
        }
        return bs;
    }
};

/// Onset strength: positive flux of log band energies, six bands per octave
/// from 30 Hz so that a kick weighs as much as a hi-hat. Frame n is the
/// change from window n-1 to window n; its mean is removed.
fn onsetEnvelope(gpa: Allocator, io: Io, mono: []const f32, sr: f32) !Onsets {
    const t0 = @as(f64, onset_fft / 2 - onset_hop / 2) / sr;
    const rate = @as(f64, sr) / onset_hop;
    const frames = if (mono.len >= onset_fft) (mono.len - onset_fft) / onset_hop + 1 else 0;
    const env = try gpa.alloc(f32, frames);
    errdefer gpa.free(env);
    const body = try gpa.alloc(f32, frames);
    errdefer gpa.free(body);
    const tri = try gpa.alloc([3]f32, frames);
    errdefer gpa.free(tri);
    if (frames == 0) return .{ .env = env, .body = body, .tri = tri, .rate = rate, .t0 = t0 };

    const bands: Bands = .init(sr);
    const window = try hann(gpa, onset_fft);
    defer gpa.free(window);
    const parts = std.math.clamp(frames / 8192, 1, 16);
    var plans: [16]fft.Real = undefined;
    var made: usize = 0;
    defer for (plans[0..made]) |*p| p.deinit(gpa);
    while (made < parts) : (made += 1) plans[made] = try fft.Real.init(gpa, onset_fft);
    var sums: [16]EnergySums = @splat(.{});
    {
        var g: Io.Group = .init;
        defer g.cancel(io);
        for (plans[0..parts], sums[0..parts], 0..) |*p, *e, i| g.async(io, onsetPart, .{ p, window, mono, &bands, env, body, tri, e, frames * i / parts, frames * (i + 1) / parts });
        try g.await(io);
    }
    env[0] = 0;
    body[0] = 0;
    var all: EnergySums = .{};
    for (sums[0..parts]) |e| {
        for (&all.power, e.power) |*a, b| a.* += b;
        all.flux += e.flux;
        all.kick += e.kick;
    }
    var total: f64 = 0;
    for (all.power[0..bands.n]) |v| total += v;
    var low: f64 = 0;
    for (all.power[0..bands.low]) |v| low += v;
    var high: f64 = 0;
    if (bands.high < bands.n) for (all.power[bands.high..bands.n]) |v| {
        high += v;
    };
    const nf: f64 = @floatFromInt(frames);
    const energy: Energy = .{
        .flux = @floatCast(all.flux / nf),
        .kick = @floatCast(all.kick / nf),
        .low = @floatCast(if (total > 0) low / total else 0),
        .high = @floatCast(if (total > 0) high / total else 0),
    };
    removeMean(env);
    removeMean(body);
    return .{ .env = env, .body = body, .tri = tri, .rate = rate, .t0 = t0, .energy = energy };
}

/// Frames lo..hi of the onset envelopes.
fn onsetPart(plan: *fft.Real, window: []const f32, mono: []const f32, bands: *const Bands, env: []f32, body: []f32, tri: [][3]f32, sums: *EnergySums, lo: usize, hi: usize) void {
    const V = @Vector(max_bands, f32);
    var pw: [onset_fft / 2 + 1]f32 = undefined;
    var lin: V = undefined;
    var prev: V = if (lo == 0) @splat(0) else bandLog(plan, window, mono[(lo - 1) * onset_hop ..][0..onset_fft], bands, &pw, &lin);
    const iota = std.simd.iota(u32, max_bands);
    const below_body = iota < @as(@Vector(max_bands, u32), @splat(@intCast(bands.body)));
    const below_low = iota < @as(@Vector(max_bands, u32), @splat(@intCast(bands.low)));
    const below_bass = iota < @as(@Vector(max_bands, u32), @splat(@intCast(bands.bass)));
    const below_treble = iota < @as(@Vector(max_bands, u32), @splat(@intCast(bands.treble)));
    var power: V = @splat(0);
    var flux: f64 = 0;
    var kick: f64 = 0;
    for (lo..hi) |i| {
        const cur = bandLog(plan, window, mono[i * onset_hop ..][0..onset_fft], bands, &pw, &lin);
        const rise = @max(cur - prev, @as(V, @splat(0)));
        env[i] = @reduce(.Add, rise);
        body[i] = @reduce(.Add, @select(f32, below_body, rise, @as(V, @splat(0))));
        if (i > 0) {
            flux += env[i];
            kick += @reduce(.Add, @select(f32, below_low, rise, @as(V, @splat(0))));
        }
        const bass = @reduce(.Add, @select(f32, below_bass, lin, @as(V, @splat(0))));
        const under = @reduce(.Add, @select(f32, below_treble, lin, @as(V, @splat(0))));
        tri[i] = .{ bass, under - bass, @reduce(.Add, lin) - under };
        power += lin;
        prev = cur;
    }
    for (&sums.power, @as([max_bands]f32, power)) |*a, b| a.* += b;
    sums.flux += flux;
    sums.kick += kick;
}

/// The bands' envelopes from the onset frames' powers: point j holds the
/// frames centred in samples [512j, 512j + 512).
fn bandWave(gpa: Allocator, tri: []const [3]f32, samples: usize, sr: f32) !BandWave {
    const per = envelope_hop / onset_hop;
    var w: BandWave = try .init(gpa, sr / envelope_hop, (samples + envelope_hop - 1) / envelope_hop);
    if (tri.len == 0) return w;
    // A Hann window's power sums to n²·3/16 of the mean square; then the
    // amplitude of a sine with that mean square.
    const to_ms: f32 = 16.0 / (3.0 * onset_fft * onset_fft);
    for (0..w.points) |j| {
        const lo = if (j == 0) 0 else (j - 1) * per;
        const hi = @min(if (j == 0) 1 else j * per, tri.len);
        if (lo >= hi) break;
        var acc: [3]f32 = @splat(0);
        for (tri[lo..hi]) |t| for (&acc, t) |*a, v| {
            a.* += v;
        };
        for (acc, 0..) |a, b| w.part(b)[j] = level(@sqrt(2 * to_ms * a / @as(f32, @floatFromInt(hi - lo))));
    }
    return w;
}

/// log2(1 + g·E) of each band's energy E; unused bands are 0. The knee g
/// sits 70 dB below a full-scale sine (|X| = n/4).
/// With each band's linear power in `lin`.
fn bandLog(plan: *fft.Real, window: []const f32, frame: []const f32, bands: *const Bands, pw: *[onset_fft / 2 + 1]f32, lin: *@Vector(max_bands, f32)) @Vector(max_bands, f32) {
    const g: f32 = 1e7 / @as(f32, (onset_fft / 4) * (onset_fft / 4));
    plan.power(frame, window, pw);
    var p: [max_bands]f32 = @splat(0);
    for (p[0..bands.n], bands.first[0..bands.n], bands.first[1 .. bands.n + 1]) |*o, a, b| {
        var acc: f32 = 0;
        for (pw[a..b]) |v| acc += v;
        o.* = acc;
    }
    lin.* = p;
    return fastLog2(@as(@Vector(max_bands, f32), @splat(1)) + @as(@Vector(max_bands, f32), @splat(g)) * lin.*);
}

/// log2 for x ≥ 1, to about 1e-4.
fn fastLog2(x: anytype) @TypeOf(x) {
    const V = @TypeOf(x);
    const n = @typeInfo(V).vector.len;
    const U = @Vector(n, u32);
    const bits: U = @bitCast(x);
    const e: V = @floatFromInt(@as(@Vector(n, i32), @intCast(bits >> @splat(23))) - @as(@Vector(n, i32), @splat(127)));
    const m: V = @bitCast((bits & @as(U, @splat(0x7FFFFF))) | @as(U, @splat(0x3F800000)));
    const s = struct {
        fn c(v: f32) V {
            return @splat(v);
        }
    };
    const p = s.c(-1.7417939) + (s.c(2.8212026) + (s.c(-1.4699568) + (s.c(0.44717955) - s.c(0.056570851) * m) * m) * m) * m;
    return e + p;
}

fn removeMean(x: []f32) void {
    var sum: f64 = 0;
    for (x) |v| sum += v;
    const mean: f32 = @floatCast(sum / @as(f64, @floatFromInt(x.len)));
    for (x) |*v| v.* = @max(v.* - mean, 0);
}

/// Autocorrelation tempo: the lag whose multiples (one, two and four beats)
/// correlate best, under a log-tempo Gaussian prior around 125 bpm.
fn estimateTempo(gpa: Allocator, env: []const f32, rate: f64, bpm_min: f32, bpm_max: f32) !f64 {
    if (env.len < 16) return 0;
    const lag_min: usize = @intFromFloat(@max(@floor(60.0 * rate / bpm_max), 1.0));
    const lag_max: usize = @intFromFloat(@ceil(60.0 * rate / bpm_min));
    if (4 * (lag_max + 1) >= env.len) return 0;
    // Each lag's autocorrelation once: NaN until needed.
    const acf = try gpa.alloc(f64, 4 * (lag_max + 1) + 1);
    defer gpa.free(acf);
    @memset(acf, std.math.nan(f64));
    const Comb = struct {
        env: []const f32,
        acf: []f64,
        fn at(c: @This(), lag: usize) f64 {
            if (std.math.isNan(c.acf[lag])) c.acf[lag] = autocorr(c.env, lag);
            return c.acf[lag];
        }
        fn score(c: @This(), lag: usize) f64 {
            return c.at(lag) + 0.5 * c.at(2 * lag) + 0.25 * c.at(4 * lag);
        }
    };
    const comb: Comb = .{ .env = env, .acf = acf };

    var best_lag = lag_min;
    var best_score: f64 = -std.math.floatMax(f64);
    for (lag_min..lag_max + 1) |lag| {
        const bpm = 60.0 * rate / @as(f64, @floatFromInt(lag));
        const z = @log2(bpm / 125.0) / 0.9;
        const sc = comb.score(lag) * @exp(-0.5 * z * z);
        if (sc > best_score) {
            best_score = sc;
            best_lag = lag;
        }
    }
    var lag: f64 = @floatFromInt(best_lag);
    if (best_lag > 1) {
        const ym1 = comb.score(best_lag - 1);
        const y0 = comb.score(best_lag);
        const yp1 = comb.score(best_lag + 1);
        const den = ym1 - 2 * y0 + yp1;
        if (den < 0) lag += 0.5 * (ym1 - yp1) / den;
    }
    return 60.0 * rate / lag;
}

fn autocorr(env: []const f32, lag: usize) f64 {
    const L = 8;
    const V = @Vector(L, f32);
    const n = env.len - lag;
    var acc: V = @splat(0);
    var i: usize = 0;
    while (i + L <= n) : (i += L) acc += @as(V, env[i..][0..L].*) * @as(V, env[i + lag ..][0..L].*);
    var s: f64 = @reduce(.Add, acc);
    while (i < n) : (i += 1) s += env[i] * env[i + lag];
    return s;
}

const fold_bins = 128;

/// Where in the beat (0..1) the onsets pile up, `period` in frames.
fn fold(env: []const f32, period: f64) f64 {
    var h: [fold_bins]f64 = @splat(0);
    for (env, 0..) |e, n| {
        const ph = @mod(@as(f64, @floatFromInt(n)) / period, 1.0);
        h[@min(@as(usize, @intFromFloat(ph * fold_bins)), fold_bins - 1)] += e;
    }
    return smoothedPeak(&h).pos;
}

/// `period0` (frames per beat), within 0.6%, made the period whose fold has
/// the highest peak. Folds 8-beat windows once; a candidate tempo shifts each
/// by the phase it drifts by at the window's centre and sums them.
fn refinePeriod(gpa: Allocator, env: []const f32, period0: f64) !f64 {
    const B = fold_bins;
    const win: usize = @max(@as(usize, @intFromFloat(@round(8 * period0))), 1);
    const n_win = (env.len + win - 1) / win;
    const folds = try gpa.alloc([B]f32, n_win);
    defer gpa.free(folds);
    const centres = try gpa.alloc(f64, n_win);
    defer gpa.free(centres);
    for (folds, centres, 0..) |*f, *cb, k| {
        f.* = @splat(0);
        const lo = k * win;
        const hi = @min(lo + win, env.len);
        cb.* = @as(f64, @floatFromInt(lo + hi)) / 2 / period0;
        for (env[lo..hi], lo..) |e, n| {
            const ph = @mod(@as(f64, @floatFromInt(n)) / period0, 1.0);
            f[@min(@as(usize, @intFromFloat(ph * B)), B - 1)] += e;
        }
    }
    const beats = @as(f64, @floatFromInt(env.len)) / period0;
    // A step moves the last window by half a bin; search in 8-step strides, then step by step.
    const step = 0.5 / (beats * B);
    const span = 0.006;
    var best_d: f64 = 0;
    var best: f64 = -1;
    const coarse: usize = @intFromFloat(@ceil(span / (8 * step)));
    for (0..2 * coarse + 1) |i| {
        const d = (@as(f64, @floatFromInt(i)) - @as(f64, @floatFromInt(coarse))) * 8 * step;
        const sc = shiftedPeak(folds, centres, d);
        if (sc > best) {
            best = sc;
            best_d = d;
        }
    }
    var vals: [17]f64 = undefined;
    for (&vals, 0..) |*v, i| v.* = shiftedPeak(folds, centres, best_d + (@as(f64, @floatFromInt(i)) - 8) * step);
    const bk = std.mem.indexOfMax(f64, &vals);
    var d = best_d + (@as(f64, @floatFromInt(bk)) - 8) * step;
    if (bk > 0 and bk < 16) {
        const den = vals[bk - 1] - 2 * vals[bk] + vals[bk + 1];
        if (den < 0) d += 0.5 * (vals[bk - 1] - vals[bk + 1]) / den * step;
    }
    return period0 / (1 + d);
}

/// Peak of the smoothed sum of `folds`, each shifted by centre·d beats.
fn shiftedPeak(folds: []const [fold_bins]f32, centres: []const f64, d: f64) f64 {
    const B = fold_bins;
    var sum: [B]f64 = @splat(0);
    for (folds, centres) |f, cb| {
        const s = @mod(cb * d, 1.0) * B;
        const si: usize = @intFromFloat(@floor(s));
        const fr = s - @floor(s);
        for (f, 0..) |v, j| {
            sum[(j + si) % B] += v * (1 - fr);
            sum[(j + si + 1) % B] += v * fr;
        }
    }
    return smoothedPeak(&sum).height;
}

/// Where the triangle-smoothed fold peaks (0..1) and how high.
fn smoothedPeak(h: *const [fold_bins]f64) struct { pos: f64, height: f64 } {
    const B = fold_bins;
    // ±2 bins: about ±4 ms at 120 bpm.
    var sm: [B]f64 = undefined;
    for (&sm, 0..) |*o, i| o.* = h[(i + B - 2) % B] + 2 * h[(i + B - 1) % B] + 3 * h[i] + 2 * h[(i + 1) % B] + h[(i + 2) % B];
    const best = std.mem.indexOfMax(f64, &sm);
    const a = sm[(best + B - 1) % B];
    const b = sm[best];
    const c = sm[(best + 1) % B];
    const d = a - 2 * b + c;
    const frac: f64 = if (d < 0) 0.5 * (a - c) / d else 0;
    return .{ .pos = (@as(f64, @floatFromInt(best)) + 0.5 + frac) / B, .height = b };
}

const Grid = struct { bpm: f32, offset: f32, steady: bool, beats: []f32 };

/// The constant beat grid that best fits the onsets: the tempo near `bpm0`
/// whose beats line the onsets up most sharply, then the first beat where
/// the onsets below the hi-hats pile up.
fn beatGrid(gpa: Allocator, on: Onsets, bpm0: f64, duration_secs: f32) !Grid {
    if (bpm0 <= 0 or on.env.len == 0) return .{ .bpm = 0, .offset = 0, .steady = true, .beats = &.{} };
    const frames = try refinePeriod(gpa, on.env, 60.0 * on.rate / bpm0);
    const period = frames / on.rate;
    const offset = @mod(on.t0 + fold(on.body, frames) * period, period);
    const bpm: f32 = @floatCast(60.0 / period);

    // Played rather than sequenced, the tempo drifts: then the beats follow it.
    const tracked = try trackBeats(gpa, on.body, frames, 3000);
    defer gpa.free(tracked);
    if (drifts(tracked, on.rate)) {
        const beats = try gpa.alloc(f32, tracked.len);
        for (beats, tracked) |*b, f| b.* = @floatCast(on.t0 + f / on.rate);
        return .{ .bpm = bpm, .offset = beats[0], .steady = false, .beats = beats };
    }

    var beats: std.ArrayList(f32) = .empty;
    errdefer beats.deinit(gpa);
    var k: f64 = 0;
    while (offset + k * period <= duration_secs) : (k += 1) try beats.append(gpa, @floatCast(offset + k * period));
    return .{ .bpm = bpm, .offset = @floatCast(offset), .steady = true, .beats = try beats.toOwnedSlice(gpa) };
}

/// Whether tracked beats (frames) stray more than 15 ms from a straight line
/// for one beat in ten.
fn drifts(beats: []const f64, rate: f64) bool {
    if (beats.len < 16) return false;
    const n: f64 = @floatFromInt(beats.len);
    var sx: f64 = 0;
    var sy: f64 = 0;
    var sxx: f64 = 0;
    var sxy: f64 = 0;
    for (beats, 0..) |y, i| {
        const x: f64 = @floatFromInt(i);
        sx += x;
        sy += y;
        sxx += x * x;
        sxy += x * y;
    }
    const slope = (n * sxy - sx * sy) / (n * sxx - sx * sx);
    const icpt = (sy - slope * sx) / n;
    var far: usize = 0;
    for (beats, 0..) |y, i| {
        if (@abs(y - icpt - slope * @as(f64, @floatFromInt(i))) > 0.015 * rate) far += 1;
    }
    return far * 10 > beats.len;
}

/// Beats that may drift (Ellis 2007): the frames that maximize the onsets on
/// them less tightness·ln²(gap / period) for each gap. Frame indices.
fn trackBeats(gpa: Allocator, o: []const f32, period: f64, tightness: f32) ![]f64 {
    const n = o.len;
    const lo: usize = @intFromFloat(@floor(period * 0.7));
    const hi: usize = @intFromFloat(@ceil(period * 1.4));
    if (n <= hi or lo == 0) return gpa.alloc(f64, 0);
    var sq: f64 = 0;
    for (o) |v| sq += v * v;
    const inv: f32 = @floatCast(1 / @max(@sqrt(sq / @as(f64, @floatFromInt(n))), 1e-12));
    const pen = try gpa.alloc(f32, hi - lo + 1);
    defer gpa.free(pen);
    for (pen, lo..) |*p, lag| {
        const l = @log(@as(f64, @floatFromInt(lag)) / period);
        p.* = @floatCast(tightness * l * l);
    }
    const score = try gpa.alloc(f32, n);
    defer gpa.free(score);
    const back = try gpa.alloc(u32, n);
    defer gpa.free(back);
    for (0..n) |i| {
        var best: f32 = 0;
        var arg: u32 = std.math.maxInt(u32);
        if (i >= lo) {
            best = -std.math.floatMax(f32);
            for ((if (i > hi) i - hi else 0)..i - lo + 1) |m| {
                const v = score[m] - pen[i - m - lo];
                if (v > best) {
                    best = v;
                    arg = @intCast(m);
                }
            }
        }
        score[i] = o[i] * inv + best;
        back[i] = arg;
    }
    var last = n - hi + std.mem.indexOfMax(f32, score[n - hi ..]);
    var count: usize = 1;
    var j = last;
    while (back[j] != std.math.maxInt(u32)) : (count += 1) j = back[j];
    const out = try gpa.alloc(f64, count);
    var k = count;
    while (true) {
        k -= 1;
        out[k] = @floatFromInt(last);
        if (back[last] == std.math.maxInt(u32)) break;
        last = back[last];
    }
    return out;
}

/// Key from keynet.zig's network; C major at zero confidence when the
/// track is too short for it.
fn estimateKey(gpa: Allocator, io: Io, mono: []const f32, sr: u32) !KeyResult {
    const k = try keynet.estimate(gpa, io, mono, sr) orelse return .{ .tonic = "C", .mode = "major", .camelot = "8B", .confidence = 0 };
    return .{
        .tonic = note_names[k.tonic],
        .mode = if (k.minor) "minor" else "major",
        .camelot = if (k.minor) camelot_minor[k.tonic] else camelot_major[k.tonic],
        .confidence = k.confidence,
    };
}

fn shape(gpa: Allocator, mono: []const f32, buckets: usize, sr: f32) !struct { loud: [2]f32, waveform: []WavePoint, segments: []f32 } {
    const waveform = try waveformPeaks(gpa, mono, buckets);
    errdefer gpa.free(waveform);
    return .{ .loud = loudness(mono), .waveform = waveform, .segments = try kSegments(gpa, mono, sr) };
}

const Biquad = struct {
    b: [3]f64,
    a: [2]f64,
    z: [2]f64 = .{ 0, 0 },

    fn run(f: *Biquad, x: f64) f64 {
        const y = f.b[0] * x + f.z[0];
        f.z[0] = f.b[1] * x - f.a[0] * y + f.z[1];
        f.z[1] = f.b[2] * x - f.a[1] * y;
        return y;
    }
};

/// BS.1770's two stages at any rate, as libebur128 derives them.
fn kWeighting(sr: f64) [2]Biquad {
    const shelf = blk: {
        const k = @tan(std.math.pi * 1681.974450955533 / sr);
        const q = 0.7071752369554196;
        const vh = std.math.pow(f64, 10, 3.999843853973347 / 20.0);
        const vb = std.math.pow(f64, vh, 0.4996667741545416);
        const a0 = 1 + k / q + k * k;
        break :blk Biquad{
            .b = .{ (vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0 },
            .a = .{ 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0 },
        };
    };
    const high_pass = blk: {
        const k = @tan(std.math.pi * 38.13547087602444 / sr);
        const q = 0.5003270373238773;
        const a0 = 1 + k / q + k * k;
        break :blk Biquad{ .b = .{ 1, -2, 1 }, .a = .{ 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0 } };
    };
    return .{ shelf, high_pass };
}

/// BS.1770's gating steps: 100 ms.
fn segmentLen(sr: f32) usize {
    return @max(1, @as(usize, @intFromFloat(@round(sr / 10))));
}

/// The K-weighted mean square of each whole 100 ms of `mono`.
fn kSegments(gpa: Allocator, mono: []const f32, sr: f32) ![]f32 {
    const len = segmentLen(sr);
    const out = try gpa.alloc(f32, mono.len / len);
    var k = kWeighting(sr);
    for (out, 0..) |*o, i| {
        var sq: f64 = 0;
        for (mono[i * len ..][0..len]) |x| {
            const y = k[1].run(k[0].run(x));
            sq += y * y;
        }
        o.* = @floatCast(sq / @as(f64, @floatFromInt(len)));
    }
    return out;
}

fn lufsOf(ms: f64) f64 {
    return if (ms > 0) -0.691 + 10 * @log10(ms) else -std.math.inf(f64);
}

/// Loudness gated as BS.1770 says (400 ms blocks every 100 ms, -70 LUFS,
/// then 10 LU under the blocks kept), and the bands' power in those blocks.
fn levelOf(segments: []const f32, tri: []const [3]f32, sr: f32) ?Level {
    if (segments.len < 4 or tri.len == 0) return null;
    const blocks = segments.len - 3;
    const block = struct {
        fn ms(s: []const f32, j: usize) f64 {
            return (@as(f64, s[j]) + s[j + 1] + s[j + 2] + s[j + 3]) / 4;
        }
    }.ms;
    var sum: f64 = 0;
    var n: usize = 0;
    for (0..blocks) |j| {
        const z = block(segments, j);
        if (lufsOf(z) > -70) {
            sum += z;
            n += 1;
        }
    }
    if (n == 0) return null;
    const gate = @max(lufsOf(sum / @as(f64, @floatFromInt(n))) - 10, -70);
    const len = segmentLen(sr);
    sum = 0;
    n = 0;
    var power: [3]f64 = @splat(0);
    var frames: usize = 0;
    for (0..blocks) |j| {
        const z = block(segments, j);
        if (!(lufsOf(z) > gate)) continue;
        sum += z;
        n += 1;
        // The onset frames centred in the block.
        const lo = (j * len + onset_hop - 1 -| onset_fft / 2) / onset_hop;
        const hi = @min(((j + 4) * len + onset_hop - 1 -| onset_fft / 2) / onset_hop, tri.len);
        for (tri[@min(lo, hi)..hi]) |t| for (&power, t) |*p, v| {
            p.* += v;
        };
        frames += hi -| lo;
    }
    if (n == 0 or frames == 0) return null;
    const lufs = lufsOf(sum / @as(f64, @floatFromInt(n)));
    // As `bandWave`: a Hann window's power to the mean square.
    const to_ms: f64 = 16.0 / (3.0 * onset_fft * onset_fft);
    var tone: [3]f32 = undefined;
    for (&tone, power) |*t, p| t.* = @floatCast(if (p > 0) 10 * @log10(to_ms * p / @as(f64, @floatFromInt(frames))) - lufs else -120);
    return .{ .lufs = @floatCast(lufs), .tone = tone };
}

/// (RMS dBFS, peak dBFS)
fn loudness(mono: []const f32) [2]f32 {
    if (mono.len == 0) return .{ -std.math.inf(f32), -std.math.inf(f32) };
    var sum_sq: f64 = 0;
    var peak: f32 = 0;
    for (mono) |s| {
        sum_sq += @as(f64, s) * @as(f64, s);
        if (@abs(s) > peak) peak = @abs(s);
    }
    const rms: f32 = @floatCast(@sqrt(sum_sq / @as(f64, @floatFromInt(mono.len))));
    return .{ toDb(rms), toDb(peak) };
}

fn toDb(x: f32) f32 {
    return if (x > 0) 20.0 * @log10(x) else -120.0;
}

fn waveformPeaks(gpa: Allocator, mono: []const f32, buckets_wanted: usize) ![]WavePoint {
    if (mono.len == 0 or buckets_wanted == 0) return &.{};
    const buckets = @min(buckets_wanted, mono.len);
    const out = try gpa.alloc(WavePoint, buckets);
    const per = @as(f64, @floatFromInt(mono.len)) / @as(f64, @floatFromInt(buckets));
    for (out, 0..) |*o, b| {
        const start: usize = @intFromFloat(@as(f64, @floatFromInt(b)) * per);
        const end = @max(@min(@as(usize, @intFromFloat(@as(f64, @floatFromInt(b + 1)) * per)), mono.len), start + 1);
        const slice = mono[start..end];
        var mn: f32 = std.math.floatMax(f32);
        var mx: f32 = -std.math.floatMax(f32);
        var sq: f32 = 0;
        for (slice) |s| {
            mn = @min(mn, s);
            mx = @max(mx, s);
            sq += s * s;
        }
        o.* = .{ .min = mn, .max = mx, .rms = @sqrt(sq / @as(f32, @floatFromInt(slice.len))) };
    }
    return out;
}

const testing = std.testing;

/// 120 bpm clicks over a C-major triad.
fn synth(gpa: Allocator, sr: u32, secs: f32, bpm: f32) ![]f32 {
    const n: usize = @intFromFloat(@as(f32, @floatFromInt(sr)) * secs);
    const out = try gpa.alloc(f32, n);
    const srf: f32 = @floatFromInt(sr);
    const beat = srf * 60.0 / bpm;
    for (out, 0..) |*o, i| {
        const t = @as(f32, @floatFromInt(i)) / srf;
        var s: f32 = 0;
        // Six partials a note: on bare sines the key network hears F minor.
        for ([_]f32{ 261.63, 329.63, 392.0 }) |f| for (1..7) |k| {
            const kf: f32 = @floatFromInt(k);
            s += @sin(2 * std.math.pi * f * kf * t) / kf;
        };
        s = s / 3.0 * 0.1;
        const ph = @mod(@as(f32, @floatFromInt(i)), beat);
        if (ph < srf * 0.01) s += 0.6 * (1.0 - ph / (srf * 0.01)) * @sin(2 * std.math.pi * 1000 * t);
        o.* = s;
    }
    return out;
}

test "tempo and key of a 120 bpm click track over a C-major triad" {
    const gpa = testing.allocator;
    const x = try synth(gpa, 44100, 12, 120);
    defer gpa.free(x);
    var a = try analyzeMono(gpa, testing.io, x, 44100, .{});
    defer a.deinit(gpa);
    try testing.expect(@abs(a.bpm - 120) < 0.5);
    // A lone C-major triad is chord I, V or IV: C, F or G major.
    const keys = [_][]const u8{ "8B", "7B", "9B" };
    try testing.expect(for (keys) |c| {
        if (std.mem.eql(u8, a.key.camelot, c)) break true;
    } else false);
    try testing.expect(a.peak_dbfs <= 0);
}

test "a bass sine lights the lows, a treble one the highs, each as loud as it is" {
    const gpa = testing.allocator;
    const sr = 44100;
    const x = try gpa.alloc(f32, sr * 4);
    defer gpa.free(x);
    // Two seconds at 80 Hz, then two at 5 kHz, both at half scale.
    for (x, 0..) |*o, i| {
        const t = @as(f32, @floatFromInt(i)) / sr;
        o.* = 0.5 * @sin(2 * std.math.pi * @as(f32, if (i < 2 * sr) 80 else 5000) * t);
    }
    var a = try analyzeMono(gpa, testing.io, x, sr, .{});
    defer a.deinit(gpa);
    const w = a.bands;
    try testing.expectEqual((x.len + 511) / 512, w.points);
    const one = @as(usize, @intFromFloat(w.rate));
    const half = level(0.5);
    for ([_]struct { at: usize, lit: usize }{ .{ .at = one, .lit = 0 }, .{ .at = 3 * one, .lit = 2 } }) |c| {
        for (0..3) |b| {
            const v = w.part(b)[c.at];
            if (b == c.lit) try testing.expect(@abs(@as(i32, v) - half) <= 4) else try testing.expect(v < half / 4);
        }
    }
}

test "K-weighting at 48 kHz is BS.1770's" {
    const k = kWeighting(48000);
    try testing.expectApproxEqAbs(1.53512485958697, k[0].b[0], 1e-6);
    try testing.expectApproxEqAbs(-1.69065929318241, k[0].a[0], 1e-6);
    try testing.expectApproxEqAbs(-1.99004745483398, k[1].a[0], 1e-6);
}

test "a full-scale 997 Hz sine is -3 LUFS; a quiet start leaves it, a bass sine is mostly lows" {
    const gpa = testing.allocator;
    const sr = 48000;
    const x = try gpa.alloc(f32, sr * 10);
    defer gpa.free(x);
    for (x, 0..) |*v, i| {
        const t = @as(f32, @floatFromInt(i)) / sr;
        // Two seconds 30 dB down first: gated out.
        v.* = (if (i < 2 * sr) @as(f32, 0.0316) else 1) * @sin(2 * std.math.pi * 997 * t);
    }
    var a = try analyzeMono(gpa, testing.io, x, sr, .{ .key = .{ .tonic = "C", .mode = "major", .camelot = "8B", .confidence = 0 } });
    defer a.deinit(gpa);
    try testing.expectApproxEqAbs(@as(f32, -3.01), a.level.?.lufs, 0.1);
    try testing.expect(a.level.?.tone[1] > a.level.?.tone[0] + 20 and a.level.?.tone[1] > a.level.?.tone[2] + 20);

    for (x, 0..) |*v, i| v.* = 0.5 * @sin(2 * std.math.pi * 60 * @as(f32, @floatFromInt(i)) / sr);
    var b = try analyzeMono(gpa, testing.io, x, sr, .{ .key = .{ .tonic = "C", .mode = "major", .camelot = "8B", .confidence = 0 } });
    defer b.deinit(gpa);
    try testing.expect(b.level.?.tone[0] > b.level.?.tone[1] + 20);
}

test "camelot tables" {
    try testing.expectEqualStrings("8A", camelot_minor[9]); // A minor
    try testing.expectEqualStrings("8B", camelot_major[0]); // C major
}

/// Four-on-the-floor over a chord: a kick on each beat and a louder hi-hat
/// (noise through two first differences, so mostly above 5 kHz) between.
/// The tempo goes from `bpm0` to `bpm1` linearly in beats.
fn houseLoop(gpa: Allocator, sr: u32, beats: usize, bpm0: f64, bpm1: f64, first: f64) !struct { x: []f32, kicks: []f64 } {
    const srf: f64 = @floatFromInt(sr);
    const kicks = try gpa.alloc(f64, beats);
    errdefer gpa.free(kicks);
    var t = first;
    for (kicks, 0..) |*k, b| {
        k.* = t;
        const bpm = bpm0 + (bpm1 - bpm0) * @as(f64, @floatFromInt(b)) / @as(f64, @floatFromInt(beats));
        t += 60 / bpm;
    }
    const x = try gpa.alloc(f32, @intFromFloat((t + 1) * srf));
    for (x, 0..) |*v, i| {
        const s = @as(f32, @floatFromInt(i)) / @as(f32, @floatCast(srf));
        v.* = 0;
        for ([_]f32{ 220, 261.63, 329.63 }) |f| v.* += 0.05 * @sin(2 * std.math.pi * f * s);
    }
    var rng: std.Random.DefaultPrng = .init(1);
    for (kicks, 0..) |k, b| {
        const next = if (b + 1 < kicks.len) kicks[b + 1] else t;
        const hat: usize = @intFromFloat((k + next) / 2 * srf);
        var n1: f32 = 0;
        var n2: f32 = 0;
        for (0..@intFromFloat(0.03 * srf)) |i| {
            if (hat + i >= x.len) break;
            const n0 = rng.random().float(f32) * 2 - 1;
            x[hat + i] += 0.4 * (n0 - 2 * n1 + n2) * @exp(-@as(f32, @floatFromInt(i)) / (0.01 * @as(f32, @floatFromInt(sr))));
            n2 = n1;
            n1 = n0;
        }
        const at: usize = @intFromFloat(k * srf);
        var phase: f64 = 0;
        for (0..@intFromFloat(0.25 * srf)) |i| {
            const s = @as(f64, @floatFromInt(i)) / srf;
            phase += 2 * std.math.pi * (50 + 100 * @exp(-s / 0.03)) / srf;
            x[at + i] += @floatCast(0.5 * @sin(phase) * @exp(-s / 0.1));
        }
    }
    return .{ .x = x, .kicks = kicks };
}

test "a constant grid on the kicks, not the hi-hats" {
    const gpa = testing.allocator;
    const loop = try houseLoop(gpa, 44100, 160, 128.37, 128.37, 0.3);
    defer gpa.free(loop.x);
    defer gpa.free(loop.kicks);
    var a = try analyzeMono(gpa, testing.io, loop.x, 44100, .{});
    defer a.deinit(gpa);
    try testing.expect(a.steady);
    try testing.expectApproxEqAbs(128.37, a.bpm, 0.01);
    try testing.expectApproxEqAbs(0.3, a.beat_offset_secs, 0.01);
    try testing.expectApproxEqAbs(loop.kicks[159], a.beats[159], 0.01);
}

test "beats that follow a drifting tempo" {
    const gpa = testing.allocator;
    const loop = try houseLoop(gpa, 44100, 200, 118, 126, 0.5);
    defer gpa.free(loop.x);
    defer gpa.free(loop.kicks);
    var a = try analyzeMono(gpa, testing.io, loop.x, 44100, .{});
    defer a.deinit(gpa);
    try testing.expect(!a.steady);
    var near: usize = 0;
    for (loop.kicks) |k| {
        for (a.beats) |b| {
            if (@abs(b - k) < 0.02) {
                near += 1;
                break;
            }
        }
    }
    try testing.expect(near >= 190);
}

test "drifting beats with downbeats doubled in places and a beat squeezed in: bars of 4" {
    const gpa = testing.allocator;
    var beats: std.ArrayList(f64) = .empty;
    defer beats.deinit(gpa);
    var downs: std.ArrayList(f64) = .empty;
    defer downs.deinit(gpa);
    var t: f64 = 0.1;
    for (0..400) |k| {
        // 120 to 126 bpm and back, too far from a constant grid to be one
        const p = 60.0 / (123.0 + 3.0 * @sin(@as(f64, @floatFromInt(k)) / 40));
        try beats.append(gpa, t);
        if (k % 4 == 0 or (k >= 200 and k < 220 and k % 4 == 1) or (k >= 300 and k < 320 and k % 4 == 3)) try downs.append(gpa, t);
        if (k == 300) try beats.append(gpa, t + 0.21);
        t += p;
    }
    var a: Analysis = .{ .sample_rate = 44100, .duration_secs = @floatCast(t), .bpm = 0, .beat_offset_secs = 0, .steady = false, .beats = &.{}, .key = undefined, .loudness_dbfs = 0, .peak_dbfs = 0, .waveform = &.{} };
    defer a.deinit(gpa);
    try a.useBeats(gpa, .{ .beats = beats.items, .downbeats = downs.items });
    try testing.expect(!a.steady);
    try testing.expectEqual(400, a.beats.len);
    try testing.expectEqual(100, a.downbeats.len);
    for (a.downbeats, 0..) |k, i| try testing.expectEqual(4 * i, k);
}

test "drifting beats, downbeats in half bars for a while and a bar of 2 halfway: bars of 4 around it" {
    const gpa = testing.allocator;
    var beats: std.ArrayList(f64) = .empty;
    defer beats.deinit(gpa);
    var downs: std.ArrayList(f64) = .empty;
    defer downs.deinit(gpa);
    var t: f64 = 0.1;
    for (0..400) |k| {
        const p = 60.0 / (123.0 + 3.0 * @sin(@as(f64, @floatFromInt(k)) / 40));
        try beats.append(gpa, t);
        // From beat 198 the bars start 2 beats later; before, half bars for 40 beats.
        const at = if (k < 198) k else k + 2;
        if (at % 4 == 0 or (k >= 100 and k < 140 and k % 2 == 0)) try downs.append(gpa, t);
        t += p;
    }
    var a: Analysis = .{ .sample_rate = 44100, .duration_secs = @floatCast(t), .bpm = 0, .beat_offset_secs = 0, .steady = false, .beats = &.{}, .key = undefined, .loudness_dbfs = 0, .peak_dbfs = 0, .waveform = &.{} };
    defer a.deinit(gpa);
    try a.useBeats(gpa, .{ .beats = beats.items, .downbeats = downs.items });
    try testing.expect(!a.steady);
    var short: usize = 0;
    for (a.downbeats[1..], a.downbeats[0 .. a.downbeats.len - 1]) |x, y| {
        if (x - y != 4) short += 1;
    }
    try testing.expectEqual(1, short);
    try testing.expectEqual(0, a.downbeats[0]);
    try testing.expectEqual(398, a.downbeats[a.downbeats.len - 1]);
}

test "drifting beats with a stray just after every 16th, the next beat early: one grid beat a beat" {
    const gpa = testing.allocator;
    var beats: std.ArrayList(f64) = .empty;
    defer beats.deinit(gpa);
    var downs: std.ArrayList(f64) = .empty;
    defer downs.deinit(gpa);
    var t: f64 = 0.1;
    for (0..400) |k| {
        const p = 60.0 / (123.0 + 3.0 * @sin(@as(f64, @floatFromInt(k)) / 40));
        // As a tracker hears a busy break: 0.18 of a beat, then 0.77 to the next.
        try beats.append(gpa, if (k % 16 == 6) t - 0.05 * p else t);
        if (k % 16 == 5) try beats.append(gpa, t + 0.18 * p);
        if (k % 4 == 0) try downs.append(gpa, t);
        t += p;
    }
    var a: Analysis = .{ .sample_rate = 44100, .duration_secs = @floatCast(t), .bpm = 0, .beat_offset_secs = 0, .steady = false, .beats = &.{}, .key = undefined, .loudness_dbfs = 0, .peak_dbfs = 0, .waveform = &.{} };
    defer a.deinit(gpa);
    try a.useBeats(gpa, .{ .beats = beats.items, .downbeats = downs.items });
    try testing.expect(!a.steady);
    try testing.expectEqual(400, a.beats.len);
    const p = 60 / a.bpm;
    for (a.beats[0 .. a.beats.len - 1], a.beats[1..]) |x, y| try testing.expect(@abs((y - x) / p - 1) < 0.1);
}

test "network beats on 20 ms frames, one missed and one stray: the 122 bpm grid and its bars" {
    const gpa = testing.allocator;
    const period = 60.0 / 122.0;
    var beats: std.ArrayList(f64) = .empty;
    defer beats.deinit(gpa);
    var downs: std.ArrayList(f64) = .empty;
    defer downs.deinit(gpa);
    for (0..680) |k| {
        const t = @round((0.2 + @as(f64, @floatFromInt(k)) * period) * 50) / 50;
        if (k % 4 == 1) try downs.append(gpa, t);
        if (k != 300) try beats.append(gpa, t);
        if (k == 500) try beats.append(gpa, t + 0.26);
    }
    var a: Analysis = .{ .sample_rate = 44100, .duration_secs = 334, .bpm = 0, .beat_offset_secs = 0, .steady = false, .beats = &.{}, .key = undefined, .loudness_dbfs = 0, .peak_dbfs = 0, .waveform = &.{} };
    defer a.deinit(gpa);
    try a.useBeats(gpa, .{ .beats = beats.items, .downbeats = downs.items });
    try testing.expect(a.steady);
    try testing.expectApproxEqAbs(122, a.bpm, 0.01);
    try testing.expectApproxEqAbs(0.2 + 600 * period, a.beats[600], 0.005);
    try testing.expectEqualSlices(u32, &.{ 1, 5, 9 }, a.downbeats[0..3]);
    try testing.expectEqual(677, a.downbeats[a.downbeats.len - 1]);
}

test "allin1's downbeats on the 3 move bar 1 there; on the 1, or none, nothing moves" {
    const gpa = testing.allocator;
    const period = 0.5;
    var beats: [64]f64 = undefined;
    var downs: [16]f64 = undefined;
    var on3: [16]netbeats.Peak = undefined;
    var on1: [16]netbeats.Peak = undefined;
    for (&beats, 0..) |*b, k| b.* = 0.1 + @as(f64, @floatFromInt(k)) * period;
    for (&downs, &on3, &on1, 0..) |*d, *p3, *p1, k| {
        d.* = beats[4 * k];
        p3.* = .{ .t = @floatCast(beats[4 * k + 2] + 0.01), .p = 0.8 };
        p1.* = .{ .t = @floatCast(beats[4 * k]), .p = 0.3 };
    }
    const cases = [_]struct { peaks: []const netbeats.Peak, first: [3]u32 }{
        .{ .peaks = &on3, .first = .{ 2, 6, 10 } },
        .{ .peaks = &on1, .first = .{ 0, 4, 8 } },
        .{ .peaks = &.{}, .first = .{ 0, 4, 8 } },
    };
    for (cases) |c| {
        var a: Analysis = .{ .sample_rate = 44100, .duration_secs = 32, .bpm = 0, .beat_offset_secs = 0, .steady = false, .beats = &.{}, .key = undefined, .loudness_dbfs = 0, .peak_dbfs = 0, .waveform = &.{} };
        defer a.deinit(gpa);
        const peaks = try gpa.dupe(netbeats.Peak, c.peaks);
        defer gpa.free(peaks);
        try a.useBeats(gpa, .{ .beats = &beats, .downbeats = &downs, .peaks = peaks });
        try testing.expectEqualSlices(u32, &c.first, a.downbeats[0..3]);
        try testing.expectEqual(4, a.meter);
    }
}
