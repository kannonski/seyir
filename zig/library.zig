//! The audio files under a folder, for a controller and the pages to browse,
//! each with its tempo and key once analysed and its styles and sound once
//! classified, in the background. Sized for hundreds of thousands of tracks:
//! what is known goes to a journal that only grows, a line a fact, and each
//! track's embedding to a file at its own offset; the folder is walked in the
//! background; a page asks for the rows it shows of a view filtered and
//! sorted here, which the browse knobs walk.

const std = @import("std");
const spec = @import("spec.zig");
const Spec = spec.Spec;
const seyir = @import("seyir");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const log = std.log.scoped(.library);
const seyir_tags = seyir.tags;
const stemcache = @import("stemcache.zig");

pub const none = std.math.maxInt(u32);

pub const Library = struct {
    gpa: Allocator,
    io: Io,
    /// The folder, absolute, without a trailing slash.
    root: []const u8,
    arena: std.heap.ArenaAllocator,

    /// Guards the shape: tracks and styles added, columns grown. Held shared
    /// to read anything, or to set a track's fields.
    lock: Io.RwLock = .init,
    /// Each track's absolute path, by id; changes when its file moves.
    paths: std.ArrayList([]const u8) = .empty,
    ids: std.StringHashMapUnmanaged(u32) = .empty,
    /// Where moved tracks were, for lists saved before they moved.
    moved: std.StringHashMapUnmanaged(u32) = .empty,
    /// Each track's path under the root, folded, then a newline; track i's
    /// starts at `fold_at[i]`, which has one more entry than there are tracks.
    folded: std.ArrayList(u8) = .empty,
    fold_at: std.ArrayList(u32) = .empty,
    /// Each track's title, artist, album and label, folded, as `folded`;
    /// made again by a query once tags have changed (`tags_gen`).
    tag_folded: std.ArrayList(u8) = .empty,
    tag_at: std.ArrayList(u32) = .empty,
    tags_gen: std.atomic.Value(u32) = .init(0),
    tag_fold_gen: ?u32 = null,
    tracks: std.MultiArrayList(Track) = .empty,
    /// Style labels ("Category---Style"), by id.
    labels: std.ArrayList([]const u8) = .empty,
    label_ids: std.StringHashMapUnmanaged(u16) = .empty,

    /// Bumped by anything a view shows.
    gen: std.atomic.Value(u64) = .init(1),
    /// The tempos the library shows, lo | hi << 16 in whole bpm: a track
    /// found outside is shown halved or doubled into lo up to hi + 1.
    bpm_range: std.atomic.Value(u32) = .init(default_bpm_range[0] | default_bpm_range[1] << 16),
    /// Bumped when tracks come or go.
    shape: std.atomic.Value(u64) = .init(1),
    /// Of the tracks shown (found under the root): how many, and how many
    /// analysed, classified, embedded; and how many the last walk missed.
    total: std.atomic.Value(u32) = .init(0),
    analysed: std.atomic.Value(u32) = .init(0),
    styled: std.atomic.Value(u32) = .init(0),
    embedded: std.atomic.Value(u32) = .init(0),
    /// Of those, how many have the beats and the sections found ahead.
    beaten: std.atomic.Value(u32) = .init(0),
    sectioned: std.atomic.Value(u32) = .init(0),
    missing: std.atomic.Value(u32) = .init(0),
    scanning: std.atomic.Value(bool) = .init(true),
    /// Held by a walk: one at a time.
    walk_lock: Io.Mutex = .init,
    /// How many files the walks found new, moved or changed: work for a
    /// later `start`.
    found: std.atomic.Value(u32) = .init(0),
    /// Servers' tracks (`isStream`): how many, theirs by their audio's hash,
    /// and the servers whose tracks are shown (`showSources`).
    streams: usize = 0,
    stream_hashes: std.AutoHashMapUnmanaged(u64, u32) = .empty,
    shown_sources: std.ArrayList([]const u8) = .empty,
    /// Servers that do not answer (`setSourceDown`), and whether this
    /// computer keeps the audio of a hash (audiocache.zig): a down server's
    /// tracks play only from there.
    down_sources: std.ArrayList([]u8) = .empty,
    cached: ?Cached = null,
    /// Whether the home keeps the audio of a hash, downloaded (follow.zig).
    downloads: ?Cached = null,
    /// Servers' tracks the DJ wants downloaded (a gig's, a crate's), under
    /// `down_lock`; `want_gen` bumped as they change, `down_gen` as
    /// downloads land or go.
    down_want: std.ArrayList(u32) = .empty,
    down_lock: Io.Mutex = .init,
    want_gen: std.atomic.Value(u64) = .init(1),
    down_gen: std.atomic.Value(u64) = .init(0),

    journal: ?Io.File = null,
    journal_len: u64 = 0,
    /// The journal's lines read so far are `model`'s (its V line).
    clap_lines: bool = false,
    journal_lock: Io.Mutex = .init,

    /// Embeddings, `embedding_size` float16 at id × `record`; mapped while
    /// `alike` reads them, so that the pages it touched leave with it.
    emb_file: ?Io.File = null,
    emb_map: []align(std.heap.page_size_min) const u8 = &.{},
    /// Guards the map and the per-dimension sums `alike` standardizes with.
    emb_lock: Io.Mutex = .init,
    stats: ?*Stats = null,
    /// The embedded tracks' `Sound`s by id, once `stats` are summed, and the
    /// basis they are made with; guarded by `emb_lock`, as is `jc`.
    sounds: std.ArrayList(Sound) = .empty,
    basis: ?*Basis = null,
    jc: JourneyCache = .{},
    /// What the list shows and filters on that takes the whole library to
    /// say: each track's energy 1-10 (0 unknown) and `Mood`. Guarded by
    /// `query_lock`.
    traits: struct { gen: u64 = 0, tracks: usize = 0, level: std.ArrayList(u8) = .empty, mood: std.ArrayList(Mood) = .empty } = .{},
    /// Where seyir-beats' files are (Tools.beats), for a track's tempo.
    beats_dir: ?[]const u8 = null,

    /// The view the browse knobs walk: the last a page asked for, all tracks
    /// by path until then. Guarded by `query_lock`, as is all below.
    query_lock: Io.Mutex = .init,
    view: std.ArrayList(u32) = .empty,
    view_q: std.ArrayList(u8) = .empty,
    view_sort: Sort = .i,
    view_desc: bool = false,
    view_gen: u64 = 0,
    view_scope: u64 = 0,
    /// Each row's number in its scope's order, when the view has a scope.
    view_num: std.ArrayList(u32) = .empty,
    /// Shown tracks by path, and each track's place there (none if hidden).
    by_path: std.ArrayList(u32) = .empty,
    rank: std.ArrayList(u32) = .empty,
    by_name: std.ArrayList(u32) = .empty,
    orders_shape: u64 = 0,
    /// By bpm, key, style: (sort key << 32 | rank), sorted.
    sorted: [3]Sorted = @splat(.{}),
    /// The track the browse knob is on, and its row in the view (none: not in it).
    cursor: std.atomic.Value(u32) = .init(none),
    cursor_row: std.atomic.Value(u32) = .init(none),
    /// Rows in the view.
    view_count: std.atomic.Value(u32) = .init(0),
    /// A page's journey picks, which the knobs walk instead of the view
    /// until a page asks for the view again.
    walk: std.ArrayList(u32) = .empty,
    walking: bool = false,

    /// Tracks a page shows that want analysing or classifying first.
    wanted: [128]u32 = undefined,
    wanted_len: usize = 0,
    want_lock: Io.Mutex = .init,
    next_analysis: std.atomic.Value(u32) = .init(0),
    next_styles: std.atomic.Value(u32) = .init(0),
    next_moods: std.atomic.Value(u32) = .init(0),
    next_prep: std.atomic.Value(u32) = .init(0),
    /// What the analysis ahead does for each track (`Flag`s): none until it
    /// starts.
    prep: u16 = 0,
    /// Analysis workers still at work.
    analysing: std.atomic.Value(u32) = .init(0),
    /// Whether a deck plays: then only two analyses run at a time.
    busy: ?Busy = null,
    /// What this computer may do while a deck plays; unset: everything.
    spec: ?*const Spec = null,
    /// Whether no deck holds a track yet: then two seyir-sections run.
    unused: ?Busy = null,
    /// The `Pass`es stopped in Settings, a bit each.
    off: std.atomic.Value(u8) = .init(0),
    /// Tracks whose stems the DJ wants kept (a gig's, a crate's); the hashes
    /// of the audio of those kept; and the hashes seyir-sections answered for
    /// tracks whose beats were not found ahead. Under `stems_lock`, taken
    /// after `lock` if both are.
    stems_want: std.ArrayList(u32) = .empty,
    stems_have: std.AutoHashMapUnmanaged(u64, void) = .empty,
    stems_audio: std.AutoHashMapUnmanaged(u32, u64) = .empty,
    stems_lock: Io.Mutex = .init,
    /// Bumped as stems are kept.
    stems_gen: std.atomic.Value(u64) = .init(0),
    /// While stems wanted are split, the sections ahead wait.
    stems_busy: std.atomic.Value(bool) = .init(false),
    tasks: Io.Group = .init,

    pub const Track = struct {
        bpm: f32 = 0,
        /// Camelot: (number - 1) × 2, + 1 for B; `no_key` unknown.
        key: u8 = no_key,
        /// `Flag`s; read and set atomically.
        flags: u16 = 0,
        styles: [3]u16 = @splat(no_style),
        /// Score × 250.
        scores: [3]u8 = @splat(0),
        /// All 0: unknown.
        energy: Energy = .{},
        /// From the tags (0 unknown), and title, artist, album and label
        /// separated by `tag_sep`, in the arena.
        year: u16 = 0,
        tags: []const u8 = "",
        /// Each `Feel`'s probability × 250; `no_feel` unknown.
        feels: [feels_n]u8 = @splat(no_feel),
        /// tags.audioHash, once `Flag.hashed`.
        hash: u64 = 0,
        /// marks.trackId, which names its files ahead (`hash` once they are
        /// moved from the id before, adoptIds); 0 until `Flag.beaten`, or if
        /// not found.
        audio: u64 = 0,
        /// The tempo it starts and ends at (`endTempos`); 0: unknown.
        ends: [2]f32 = .{ 0, 0 },
        /// Beats a bar as the decks find them, | `beat_steady` on a constant
        /// grid; 0 unknown, `beat_none` none to be had.
        beat: u8 = 0,
        /// Its average bitrate in kb/s (tags.kbps); 0 not read yet.
        kbps: u16 = 0,
        /// Its file's modification time (ns) when the tags were read; 0
        /// unknown. A walk that finds the file changed since reads them again.
        tag_time: i64 = 0,
    };
    pub const beat_steady: u8 = 0x80;
    pub const beat_none: u8 = 0xff;
    pub const kbps_lossless = seyir_tags.kbps_lossless;
    pub const kbps_unknown = seyir_tags.kbps_unknown;

    /// seyir-styles' feels (--moods), in order.
    pub const Feel = enum { voice, bright, dance, happy, sad, aggressive, relaxed, party };
    const mood_feels = [_]Feel{ .happy, .sad, .aggressive, .relaxed, .party };
    /// A track's mood (1 + its index in `mood_feels`), tone (dark, bright) and
    /// voice (instrumental, vocal); 0 each: none or unknown.
    pub const Mood = packed struct(u8) { mood: u3 = 0, tone: u2 = 0, voice: u2 = 0, _: u1 = 0 };
    const feels_n = std.enums.values(Feel).len;
    const no_feel: u8 = 255;

    /// What runs the models: seyir-styles.
    pub const Tools = struct {
        styles: ?[]const []const u8 = null,
        /// seyir-beats and seyir-sections, and where their files go, named by
        /// the hash of the audio as the decks find them.
        beats: ?Prep = null,
        sections: ?Prep = null,
        /// Where seyir-sections also keeps each track's stems; none: not kept.
        stems: ?[]const u8 = null,
        /// Where the stems of gigs' and crates' tracks are kept for good
        /// (`wantStems`), and the decks' cache, which may have some already.
        kept_stems: ?[]const u8 = null,
        cached_stems: ?[]const u8 = null,
        /// Where the decks keep cue points and loops.
        marks: ?[]const u8 = null,
    };

    /// What Settings starts and stops: the analysis (bpm, key, sound), the
    /// styles (and moods, and the sounds alike), and the beats and sections
    /// found ahead.
    pub const Pass = enum(u3) { analysis, styles, beats, sections };

    pub fn stopped(l: *const Library, p: Pass) bool {
        return l.off.load(.monotonic) & passBit(p) != 0;
    }

    pub fn setStopped(l: *Library, p: Pass, stop: bool) void {
        _ = if (stop) l.off.fetchOr(passBit(p), .monotonic) else l.off.fetchAnd(~passBit(p), .monotonic);
    }

    fn passBit(p: Pass) u8 {
        return @as(u8, 1) << @intFromEnum(p);
    }
    pub const Prep = struct { tool: []const []const u8, dir: []const u8 };

    const tag_sep = 0x1f;

    pub const Energy = seyir.analysis.Energy;

    pub const Flag = struct {
        pub const analysed: u16 = 1;
        pub const styled: u16 = 2;
        pub const embedded: u16 = 4;
        /// Not found by the last walk.
        pub const missing: u16 = 8;
        /// Not under this library's folder (the journal keeps other folders').
        pub const outside: u16 = 16;
        const claimed_analysis: u16 = 32;
        const claimed_styles: u16 = 64;
        pub const energized: u16 = 128;
        pub const tagged: u16 = 256;
        pub const mooded: u16 = 512;
        const claimed_moods: u16 = 1024;
        pub const hashed: u16 = 2048;
        /// seyir-beats' beats kept, the bpm theirs.
        pub const beaten: u16 = 4096;
        /// seyir-sections' sections kept.
        pub const sectioned: u16 = 8192;
        /// Its stems kept too (--keep-stems).
        pub const stemmed: u16 = 16384;
        const claimed_prep: u16 = 32768;
        const hidden = missing | outside;
    };

    pub const Busy = struct { ctx: *anyopaque, f: *const fn (*anyopaque) bool };
    pub const Cached = struct { ctx: *anyopaque, f: *const fn (*anyopaque, u64) bool };
    /// Where a track plays from: its folder, its server, nowhere now (its
    /// server down and it is not in the cache), or the home (downloaded).
    pub const Reach = enum(u8) { local, stream, off, downloaded };
    pub const Sort = enum { i, name, bpm, key, style };
    /// Tracks a view keeps to, in their order, which "#" sorts by; `key`
    /// (not 0) changes whenever they do.
    pub const Scope = struct { key: u64, ids: []const u32 };
    const Sorted = struct { keys: std.ArrayList(u64) = .empty, gen: u64 = 0, shape: u64 = 0 };

    pub const default_bpm_range = [2]u32{ 68, 135 };

    /// `lo`-`hi` from now on; false (nothing changed) if it spans less than
    /// an octave or is out of 20-400.
    pub fn setBpmRange(l: *Library, lo: u32, hi: u32) bool {
        if (lo < 20 or hi > 400 or hi + 1 < 2 * lo) return false;
        l.bpm_range.store(lo | hi << 16, .release);
        _ = l.gen.fetchAdd(1, .release);
        return true;
    }

    pub fn bpmRange(l: *const Library) [2]u32 {
        const r = l.bpm_range.load(.acquire);
        return .{ r & 0xffff, r >> 16 };
    }

    /// `bpm` as the library shows it: halved or doubled into its range.
    pub fn shownBpm(l: *const Library, bpm: f32) f32 {
        return foldBpm(bpm, l.bpmRange());
    }

    fn foldBpm(bpm: f32, r: [2]u32) f32 {
        const lo: f32 = @floatFromInt(r[0]);
        // As shown, to a tenth: 139.96 would read 140.0.
        const top = @as(f32, @floatFromInt(r[1] + 1)) - 0.05;
        var b = bpm;
        if (!(b > 0)) return b;
        while (b >= top) b /= 2;
        while (b < lo and b * 2 < top) b *= 2;
        return b;
    }

    pub const no_key: u8 = 255;
    const no_style: u16 = std.math.maxInt(u16);
    /// Styles scored less are not shown, nor matched.
    const min_score: u8 = 50;

    /// What seyir-styles runs: the journal's V line.
    const model = "clap";
    /// CLAP's (seyir-styles --embed).
    pub const embedding_size = 512;
    pub const record = 2 * embedding_size;
    const embedding_b64 = std.base64.standard.Encoder.calcSize(record);

    fn StatsOf(comptime n: usize) type {
        return struct {
            sum: [n]f64 = @splat(0),
            sq: [n]f64 = @splat(0),
            count: f64 = 0,
        };
    }
    const Stats = StatsOf(embedding_size);

    const exts = [_][]const u8{ ".mp3", ".flac", ".wav", ".aif", ".aiff", ".m4a", ".aac", ".ogg", ".opus", ".alac" };

    /// The library of `root`, with what `cache` (a folder, its .seyir) knows
    /// of it; the tracks are those found last time until `start` walks the
    /// folder.
    pub fn open(gpa: Allocator, io: Io, root: []const u8, cache: []const u8) !*Library {
        const l = try gpa.create(Library);
        errdefer gpa.destroy(l);
        l.* = .{ .gpa = gpa, .io = io, .root = undefined, .arena = .init(gpa) };
        errdefer l.free();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const real = if (Io.Dir.cwd().realPathFile(io, root, &buf)) |n| buf[0..n] else |_| root;
        l.root = try l.arena.allocator().dupe(u8, std.mem.trimEnd(u8, real, "/"));
        try l.fold_at.append(gpa, 0);

        const cwd = Io.Dir.cwd();
        cwd.createDirPath(io, cache) catch {};
        const jpath = try std.fs.path.join(gpa, &.{ cache, "library.journal" });
        defer gpa.free(jpath);
        const epath = try std.fs.path.join(gpa, &.{ cache, "library.f16" });
        defer gpa.free(epath);
        const new_journal = if (cwd.access(io, jpath, .{})) false else |_| true;
        // One seyir keeps a library at a time; another only reads it.
        l.journal = cwd.createFile(io, jpath, .{ .read = true, .truncate = false, .lock = .exclusive, .lock_nonblocking = true }) catch |err| blk: {
            log.warn("{s}: {t}: nothing learnt is kept", .{ jpath, err });
            break :blk null;
        };
        if (l.journal != null) l.emb_file = cwd.createFile(io, epath, .{ .read = true, .truncate = false }) catch null;
        if (l.emb_file == null) l.emb_file = cwd.openFile(io, epath, .{}) catch null;

        const data = cwd.readFileAlloc(io, jpath, gpa, .unlimited) catch |err| switch (err) {
            error.FileNotFound => try gpa.alloc(u8, 0),
            else => return err,
        };
        defer gpa.free(data);
        // A line cut short by a crash goes.
        const whole = if (std.mem.lastIndexOfScalar(u8, data, '\n')) |n| n + 1 else 0;
        try l.replay(data[0..whole]);
        l.journal_len = whole;
        if (whole < data.len) if (l.journal) |f| f.setLength(io, whole) catch {};
        if (!l.clap_lines and l.journal != null) {
            l.append("V\t" ++ model ++ "\n");
            l.clap_lines = true;
        }
        if (new_journal) l.import(cache);
        l.recount();
        return l;
    }

    /// Into `to`, the folder a library keeps itself in, what `from` (where
    /// seyir kept every library's) knows of the tracks under `root`, by
    /// path under it, with their embeddings and lists (not another model's
    /// styles and moods); `from` is left as it was. False when `to` knows
    /// something already, or `from` nothing.
    pub fn adopt(gpa: Allocator, io: Io, root: []const u8, from: []const u8, to: []const u8) !bool {
        const cwd = Io.Dir.cwd();
        var src_dir = cwd.openDir(io, from, .{}) catch return false;
        defer src_dir.close(io);
        const data = src_dir.readFileAlloc(io, "library.journal", gpa, .unlimited) catch |err| switch (err) {
            error.FileNotFound => return false,
            else => return err,
        };
        defer gpa.free(data);
        var dst_dir = try cwd.createDirPathOpen(io, to, .{});
        defer dst_dir.close(io);
        if (dst_dir.access(io, "library.journal", .{})) return false else |_| {}
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const real = std.mem.trimEnd(u8, if (cwd.realPathFile(io, root, &buf)) |n| buf[0..n] else |_| root, "/");

        const src = src_dir.openFile(io, "library.f16", .{}) catch null;
        defer if (src) |f| f.close(io);
        const dst = try dst_dir.createFile(io, "library.f16", .{ .read = true });
        defer dst.close(io);
        // Old ids to new; none: not under the root, or a path twice.
        var map: std.ArrayList(u32) = .empty;
        defer map.deinit(gpa);
        var seen: std.StringHashMapUnmanaged(void) = .empty;
        defer seen.deinit(gpa);
        var out: Io.Writer.Allocating = .init(gpa);
        defer out.deinit();
        const w = &out.writer;
        var next: u32 = 0;
        var rec: [record]u8 = undefined;
        var clap = false;
        const whole = if (std.mem.lastIndexOfScalar(u8, data, '\n')) |n| n + 1 else 0;
        var lines = std.mem.splitScalar(u8, data[0..whole], '\n');
        while (lines.next()) |line| {
            if (line.len < 2 or line[1] != '\t') continue;
            const rest = line[2..];
            if (line[0] == 'T') {
                const in = rest.len > real.len + 1 and std.mem.startsWith(u8, rest, real) and rest[real.len] == '/';
                const twice = (try seen.getOrPut(gpa, rest)).found_existing;
                if (in and !twice) {
                    try w.print("T\t{s}\n", .{rest[real.len + 1 ..]});
                    try map.append(gpa, next);
                    next += 1;
                } else try map.append(gpa, none);
                continue;
            }
            if (line[0] == 'V') {
                clap = std.mem.eql(u8, rest, model);
                try w.print("{s}\n", .{line});
                continue;
            }
            if (!clap and (line[0] == 'S' or line[0] == 'M')) continue;
            const tab = std.mem.indexOfScalar(u8, rest, '\t') orelse rest.len;
            const old = std.fmt.parseInt(u32, rest[0..tab], 10) catch continue;
            if (old >= map.items.len or map.items[old] == none) continue;
            const id = map.items[old];
            const tail = rest[tab..];
            if (line[0] == 'S' and std.mem.startsWith(u8, tail, "\t1\t")) {
                const copied = if (src) |f| blk: {
                    const n = f.readPositionalAll(io, &rec, @as(u64, old) * record) catch break :blk false;
                    if (n < record) break :blk false;
                    dst.writePositionalAll(io, &rec, @as(u64, id) * record) catch break :blk false;
                    break :blk true;
                } else false;
                if (!copied) {
                    try w.print("S\t{d}\t0{s}\n", .{ id, tail[2..] });
                    continue;
                }
            }
            if (line[0] == 'N') continue;
            try w.print("{c}\t{d}{s}\n", .{ line[0], id, tail });
        }
        // The journal last: the embeddings it tells of are there first.
        try dst_dir.writeFile(io, .{ .sub_path = "library.journal.tmp", .data = out.written() });
        try dst_dir.rename("library.journal.tmp", dst_dir, "library.journal", io);
        if (dst_dir.access(io, "lists.tsv", .{})) {} else |_| src_dir.copyFile("lists.tsv", dst_dir, "lists.tsv", io, .{}) catch {};
        log.info("{d} tracks of {s} adopted from {s}", .{ next, real, from });
        return true;
    }

    /// Walks the folder, then analyses and (with `tools`) classifies what is
    /// not known yet, in the background. Again once that is done, for what
    /// walks found since.
    pub fn start(l: *Library, tools: Tools) void {
        l.tasks.concurrent(l.io, background, .{ l, tools }) catch |err| log.warn("no background work: {t}", .{err});
    }

    pub fn deinit(l: *Library) void {
        l.tasks.cancel(l.io);
        l.free();
        l.gpa.destroy(l);
    }

    fn free(l: *Library) void {
        const gpa = l.gpa;
        if (l.journal) |f| f.close(l.io);
        if (l.emb_file) |f| f.close(l.io);
        seyir.platform.unmap(gpa, l.emb_map);
        if (l.stats) |s| gpa.destroy(s);
        if (l.basis) |b| gpa.destroy(b);
        l.stems_want.deinit(gpa);
        l.stems_have.deinit(gpa);
        l.stems_audio.deinit(gpa);
        l.sounds.deinit(gpa);
        l.jc.index.deinit(gpa);
        l.jc.below.deinit(gpa);
        l.traits.level.deinit(gpa);
        l.traits.mood.deinit(gpa);
        l.stream_hashes.deinit(gpa);
        l.shown_sources.deinit(gpa);
        for (l.down_sources.items) |x| gpa.free(x);
        l.down_sources.deinit(gpa);
        l.down_want.deinit(gpa);
        l.paths.deinit(gpa);
        l.ids.deinit(gpa);
        l.moved.deinit(gpa);
        l.folded.deinit(gpa);
        l.fold_at.deinit(gpa);
        l.tag_folded.deinit(gpa);
        l.tag_at.deinit(gpa);
        l.tracks.deinit(gpa);
        l.labels.deinit(gpa);
        l.label_ids.deinit(gpa);
        l.view.deinit(gpa);
        l.walk.deinit(gpa);
        l.view_q.deinit(gpa);
        l.view_num.deinit(gpa);
        l.by_path.deinit(gpa);
        l.rank.deinit(gpa);
        l.by_name.deinit(gpa);
        for (&l.sorted) |*s| s.keys.deinit(gpa);
        l.arena.deinit();
    }

    // ── tracks ──────────────────────────────────────────

    /// Whether this seyir keeps what it learns (another may hold the library).
    pub fn keeps(l: *const Library) bool {
        return l.journal != null;
    }

    pub fn len(l: *Library) usize {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        return l.paths.items.len;
    }

    /// Track `id`'s path; it stays valid as long as the library.
    pub fn path(l: *Library, id: u32) []const u8 {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        return l.paths.items[id];
    }

    /// File name without its extension.
    pub fn name(l: *Library, id: u32) []const u8 {
        return baseName(l.path(id));
    }

    /// "Artist - Title" by its tags, else its file name, in `buf`.
    pub fn credit(l: *Library, id: u32, buf: []u8) []const u8 {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return "";
        const t = l.tracks.slice();
        const title = tag(t, id, 0);
        const artist = tag(t, id, 1);
        return (if (title.len == 0)
            std.fmt.bufPrint(buf, "{s}", .{baseName(l.paths.items[id])})
        else if (artist.len == 0)
            std.fmt.bufPrint(buf, "{s}", .{title})
        else
            std.fmt.bufPrint(buf, "{s} - {s}", .{ artist, title })) catch buf;
    }

    fn baseName(p: []const u8) []const u8 {
        const b = std.fs.path.basename(p);
        return b[0 .. b.len - std.fs.path.extension(b).len];
    }

    pub const Found = struct { bpm: f32, camelot: ?[]const u8 };

    /// The tempo and the Camelot code of the key the analysis found in the
    /// file at `p`, if the file still has the audio it was found in.
    pub fn analysisOf(l: *Library, p: []const u8) ?Found {
        const id = l.find(p) orelse return null;
        const found: struct { bpm: f32, key: u8, hash: u64 } = blk: {
            l.lock.lockSharedUncancelable(l.io);
            defer l.lock.unlockShared(l.io);
            if (id >= l.paths.items.len) return null;
            const f = l.flagsOf(id);
            if (f & Flag.analysed == 0 or f & Flag.hashed == 0) return null;
            break :blk .{ .bpm = l.tracks.items(.bpm)[id], .key = l.tracks.items(.key)[id], .hash = l.tracks.items(.hash)[id] };
        };
        const h = seyir_tags.audioHash(l.io, p) catch return null;
        if (h != found.hash) return null;
        return .{ .bpm = found.bpm, .camelot = if (found.key == no_key) null else camelotName(found.key) };
    }

    pub fn find(l: *Library, p: []const u8) ?u32 {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        return l.ids.get(p);
    }

    /// The track at `p`, absolute or under the root, or that was there
    /// before it moved.
    pub fn lookup(l: *Library, p: []const u8) ?u32 {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const a = l.absolute(&buf, p);
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        return l.ids.get(a) orelse l.moved.get(a);
    }

    /// Track `id`'s path as the journal and lists keep it.
    pub fn keptPath(l: *Library, id: u32) []const u8 {
        return l.relative(l.path(id));
    }

    fn under(l: *const Library, p: []const u8) bool {
        return p.len > l.root.len + 1 and std.mem.startsWith(u8, p, l.root) and p[l.root.len] == '/';
    }

    /// Under the root, relative: the library moves with its folder.
    fn relative(l: *const Library, p: []const u8) []const u8 {
        return if (l.under(p)) p[l.root.len + 1 ..] else p;
    }

    fn absolute(l: *const Library, buf: *[std.fs.max_path_bytes]u8, p: []const u8) []const u8 {
        if (std.fs.path.isAbsolute(p)) return p;
        return std.fmt.bufPrint(buf, "{s}/{s}", .{ l.root, p }) catch p;
    }

    /// Track `id`'s file is now at `p`; the caller holds `lock` (or is
    /// alone), and refolds after.
    fn move(l: *Library, id: u32, p: []const u8) !void {
        if (id >= l.paths.items.len or l.ids.contains(p)) return;
        const gpa = l.gpa;
        const own = try l.arena.allocator().dupe(u8, p);
        try l.ids.ensureUnusedCapacity(gpa, 1);
        try l.moved.ensureUnusedCapacity(gpa, 1);
        const old = l.paths.items[id];
        if (l.ids.get(old) == id) _ = l.ids.remove(old);
        _ = l.moved.remove(own);
        l.moved.putAssumeCapacity(old, id);
        l.ids.putAssumeCapacity(own, id);
        l.paths.items[id] = own;
        const f = l.flagsPtr(id);
        f.* = (f.* & ~Flag.hidden) | @as(u16, if (l.under(own) or isStream(own)) 0 else Flag.outside);
    }

    /// Folds every path again; the caller holds `lock` (or is alone).
    fn refold(l: *Library) !void {
        const gpa = l.gpa;
        l.folded.clearRetainingCapacity();
        l.fold_at.shrinkRetainingCapacity(1);
        for (l.paths.items) |p| {
            try fold(gpa, &l.folded, l.relative(p));
            try l.folded.append(gpa, '\n');
            try l.fold_at.append(gpa, @intCast(l.folded.items.len));
        }
    }

    /// Adds a track; the caller holds `lock` (or is alone) and journals it.
    fn add(l: *Library, p: []const u8) !u32 {
        const gpa = l.gpa;
        const id: u32 = @intCast(l.paths.items.len);
        const own = try l.arena.allocator().dupe(u8, p);
        const stream = isStream(own);
        const in = l.under(own) or stream;
        try l.paths.ensureUnusedCapacity(gpa, 1);
        try l.tracks.ensureUnusedCapacity(gpa, 1);
        try l.fold_at.ensureUnusedCapacity(gpa, 1);
        const gop = try l.ids.getOrPut(gpa, own);
        // A path twice (a journal written by hand): the second one stays hidden.
        const dup = gop.found_existing;
        if (!dup) gop.value_ptr.* = id;
        try fold(gpa, &l.folded, l.relative(own));
        try l.folded.append(gpa, '\n');
        l.paths.appendAssumeCapacity(own);
        l.tracks.appendAssumeCapacity(.{ .flags = if (in and !dup) 0 else Flag.outside });
        l.fold_at.appendAssumeCapacity(@intCast(l.folded.items.len));
        if (stream) l.streams += 1;
        return id;
    }

    fn flagsPtr(l: *Library, id: u32) *u16 {
        return &l.tracks.items(.flags)[id];
    }

    fn flagsOf(l: *Library, id: u32) u16 {
        return @atomicLoad(u16, l.flagsPtr(id), .acquire);
    }

    /// Sets `bit`, counting it for a shown track the first time; the caller
    /// holds `lock` shared.
    fn mark(l: *Library, id: u32, bit: u16, counter: ?*std.atomic.Value(u32)) void {
        const old = @atomicRmw(u16, l.flagsPtr(id), .Or, bit, .acq_rel);
        if (old & bit == 0 and old & Flag.hidden == 0) if (counter) |c| {
            _ = c.fetchAdd(1, .monotonic);
        };
        _ = l.gen.fetchAdd(1, .release);
    }

    fn setAnalysis(l: *Library, id: u32, bpm: f32, key: u8) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return;
        l.tracks.items(.bpm)[id] = bpm;
        l.tracks.items(.key)[id] = key;
        l.mark(id, Flag.analysed, &l.analysed);
    }

    /// Beats found ahead for track `id`, its audio's hash and their bpm (0:
    /// the analysis' kept).
    fn setBeaten(l: *Library, id: u32, bpm: f32, audio_id: u64) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return;
        if (bpm > 0) l.tracks.items(.bpm)[id] = bpm;
        l.tracks.items(.audio)[id] = audio_id;
        l.mark(id, Flag.beaten, &l.beaten);
    }

    pub fn hashOf(l: *Library, id: u32) u64 {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        return if (id < l.paths.items.len and l.flagsOf(id) & Flag.hashed != 0) l.tracks.items(.hash)[id] else 0;
    }

    fn setAudio(l: *Library, id: u32, audio_id: u64) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return;
        l.tracks.items(.audio)[id] = audio_id;
    }

    /// Files found ahead before the id was the file's audio (marks.trackId;
    /// `audio` then hashed the decoded audio, which MP3 decoding on ARM and
    /// on x86 does not quite agree on): moved to the file's id, once.
    fn adoptIds(l: *Library, tools: Tools) Io.Cancelable!void {
        const io = l.io;
        const gpa = l.gpa;
        const paths = [_]?[]const u8{ tools.marks, if (tools.beats) |p| p.dir else null, if (tools.sections) |p| p.dir else null, tools.kept_stems, tools.cached_stems };
        var dirs: [paths.len]?Io.Dir = @splat(null);
        defer for (dirs) |d| if (d) |x| x.close(io);
        var kept: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer kept.deinit(gpa);
        for (paths, &dirs) |p, *d| {
            const dir = Io.Dir.cwd().openDir(io, p orelse continue, .{ .iterate = true }) catch continue;
            d.* = dir;
            var it = dir.iterate();
            while (it.next(io) catch null) |e| {
                if (e.kind != .file or e.name.len < 17 or e.name[16] != '.') continue;
                kept.put(gpa, std.fmt.parseInt(u64, e.name[0..16], 16) catch continue, {}) catch return;
            }
        }
        var tracks: usize = 0;
        var files: usize = 0;
        var id: u32 = 0;
        while (true) : (id += 1) {
            const old, var new = blk: {
                l.lock.lockSharedUncancelable(io);
                defer l.lock.unlockShared(io);
                if (id >= l.paths.items.len) break :blk .{ @as(u64, 1), @as(u64, 1) };
                if (isStream(l.paths.items[id])) break :blk .{ @as(u64, 0), @as(u64, 0) };
                const t = l.tracks.slice();
                const f = l.flagsOf(id);
                if (f & Flag.beaten == 0 or t.items(.audio)[id] == 0) break :blk .{ @as(u64, 0), @as(u64, 0) };
                break :blk .{ t.items(.audio)[id], if (f & Flag.hashed != 0) t.items(.hash)[id] else 0 };
            };
            if (old == 1 and new == 1) break;
            if (old == 0 or old == new) continue;
            if (new == 0) {
                l.hashOne(id);
                new = l.hashOf(id);
                if (new == 0) continue;
            }
            if (kept.contains(old)) for (dirs) |d| {
                files += seyir.marks.adopt(io, d orelse continue, old, new);
            };
            l.setAudio(id, new);
            l.appendFmt("U\t{d}\t{x:0>16}\n", .{ id, new });
            tracks += 1;
            if (tracks % 256 == 0) try io.checkCancel();
        }
        if (tracks > 0) log.info("{d} tracks now known by their file's audio, {d} files moved", .{ tracks, files });
    }

    fn setEnds(l: *Library, id: u32, ends: [2]f32, beat: u8) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return;
        l.tracks.items(.ends)[id] = ends;
        l.tracks.items(.beat)[id] = beat;
        _ = l.gen.fetchAdd(1, .release);
    }

    /// The hash of track `id`'s audio as the decks find it, once its beats
    /// are found ahead; 0 before.
    pub fn audio(l: *Library, id: u32) u64 {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        return if (id < l.paths.items.len) l.tracks.items(.audio)[id] else 0;
    }

    fn setSectioned(l: *Library, id: u32, stems: bool) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return;
        if (stems) l.mark(id, Flag.stemmed, null);
        l.mark(id, Flag.sectioned, &l.sectioned);
    }

    fn setEnergy(l: *Library, id: u32, e: Energy) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return;
        l.tracks.items(.energy)[id] = e;
        l.mark(id, Flag.energized, null);
    }

    /// "title\x1fartist\x1falbum\x1flabel".
    fn setTags(l: *Library, id: u32, year: u16, packed_tags: []const u8) void {
        const own = blk: {
            l.lock.lockUncancelable(l.io);
            defer l.lock.unlock(l.io);
            break :blk l.arena.allocator().dupe(u8, packed_tags) catch return;
        };
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return;
        l.tracks.items(.year)[id] = year;
        l.tracks.items(.tags)[id] = own;
        _ = l.tags_gen.fetchAdd(1, .monotonic);
        l.mark(id, Flag.tagged, null);
    }

    fn readTags(l: *Library, id: u32) void {
        // Before the tags: an edit while they are read is found by the next walk.
        const when = modified(l.io, Io.Dir.cwd(), l.path(id));
        var t: seyir_tags.Tags = undefined;
        seyir_tags.read(l.io, l.path(id), &t) catch {};
        var buf: [1100]u8 = undefined;
        const packed_tags = std.fmt.bufPrint(&buf, "{s}\x1f{s}\x1f{s}\x1f{s}", .{ t.title, t.artist, t.album, t.label }) catch return;
        l.setTags(id, t.year, packed_tags);
        l.setTagTime(id, when);
        var line: [1240]u8 = undefined;
        var w: Io.Writer = .fixed(&line);
        w.print("G\t{d}\t{d}\t{s}\t{s}\t{s}\t{s}\n", .{ id, t.year, t.title, t.artist, t.album, t.label }) catch return;
        if (when != 0) w.print("W\t{d}\t{d}\n", .{ id, when }) catch return;
        l.append(w.buffered());
    }

    fn setTagTime(l: *Library, id: u32, ns: i64) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id < l.paths.items.len) l.tracks.items(.tag_time)[id] = ns;
    }

    /// `sub`'s modification time in ns; 0 if it cannot be had.
    fn modified(io: Io, dir: Io.Dir, sub: []const u8) i64 {
        const st = dir.statFile(io, sub, .{}) catch return 0;
        return std.math.cast(i64, st.mtime.nanoseconds) orelse 0;
    }

    /// Track `id`'s tag `k` (0 title, 1 artist, 2 album, 3 label).
    fn tag(t: TrackSlice, id: u32, k: usize) []const u8 {
        var it = std.mem.splitScalar(u8, t.items(.tags)[id], tag_sep);
        var j: usize = 0;
        while (it.next()) |x| : (j += 1) if (j == k) return x;
        return "";
    }

    fn setFeels(l: *Library, id: u32, v: [feels_n]u8) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return;
        l.tracks.items(.feels)[id] = v;
        l.mark(id, Flag.mooded, null);
    }

    fn setHash(l: *Library, id: u32, h: u64) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return;
        l.tracks.items(.hash)[id] = h;
        l.mark(id, Flag.hashed, null);
        // A folder's track with a server's audio: the server's is not shown.
        if (l.streams > 0 and !isStream(l.paths.items[id])) if (l.stream_hashes.get(h)) |s| {
            if (@atomicRmw(u16, l.flagsPtr(s), .Or, Flag.outside, .acq_rel) & Flag.outside == 0) _ = l.shape.fetchAdd(1, .release);
        };
    }

    fn hashOne(l: *Library, id: u32) void {
        const h = seyir_tags.audioHash(l.io, l.path(id)) catch |err| return log.warn("{s}: no hash: {t}", .{ l.path(id), err });
        l.setHash(id, h);
        l.appendFmt("H\t{d}\t{x:0>16}\n", .{ id, h });
    }

    fn setKbps(l: *Library, id: u32, v: u16) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return;
        l.tracks.items(.kbps)[id] = v;
    }

    fn kbpsOf(l: *Library, id: u32) u16 {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        return if (id < l.paths.items.len) l.tracks.items(.kbps)[id] else kbps_unknown;
    }

    fn readKbps(l: *Library, id: u32) Io.Cancelable!void {
        const v = seyir_tags.kbps(l.io, l.path(id)) catch |err| switch (err) {
            error.Canceled => return error.Canceled,
            // Gone: read when it is back.
            error.FileNotFound => return,
            else => kbps_unknown,
        };
        l.setKbps(id, v);
        l.appendFmt("K\t{d}\t{d}\n", .{ id, v });
    }

    /// Every track's bitrate not read yet: those found before it was kept.
    fn kbpsWorker(l: *Library) Io.Cancelable!void {
        var n: usize = 0;
        const t0 = Io.Timestamp.now(l.io, .awake);
        var id: u32 = 0;
        while (id < l.len()) : (id += 1) {
            if (l.flagsOf(id) & Flag.hidden != 0 or l.kbpsOf(id) != 0 or isStream(l.path(id))) continue;
            try l.readKbps(id);
            n += 1;
        }
        if (n > 0) log.info("bitrates of {d} tracks read in {d:.0} s", .{ n, @as(f64, @floatFromInt(t0.untilNow(l.io, .awake).toNanoseconds())) / 1e9 });
    }

    /// The feels' probabilities, "0.123\t…" (empty: could not be had).
    fn parseFeels(text: []const u8) [feels_n]u8 {
        var v: [feels_n]u8 = @splat(no_feel);
        var it = std.mem.splitScalar(u8, text, '\t');
        for (&v) |*x| {
            const p = std.fmt.parseFloat(f32, it.next() orelse return @splat(no_feel)) catch return @splat(no_feel);
            x.* = @intFromFloat(@round(std.math.clamp(p, 0, 1) * 250));
        }
        return v;
    }

    fn journalEnergy(l: *Library, id: u32, e: Energy) void {
        l.appendFmt("E\t{d}\t{d:.4}\t{d:.4}\t{d:.4}\t{d:.4}\n", .{ id, e.flux, e.kick, e.low, e.high });
    }

    /// `styles`: "Category---Style:score;…", best first.
    fn setStyles(l: *Library, id: u32, styles: []const u8, embedded: bool) void {
        var sid: [3]u16 = @splat(no_style);
        var score: [3]u8 = @splat(0);
        var n: usize = 0;
        var it = std.mem.splitScalar(u8, styles, ';');
        while (it.next()) |e| {
            if (n == 3) break;
            const c = std.mem.lastIndexOfScalar(u8, e, ':') orelse continue;
            const s = std.fmt.parseFloat(f32, e[c + 1 ..]) catch continue;
            sid[n] = l.intern(e[0..c]) catch continue;
            score[n] = @intFromFloat(@round(std.math.clamp(s, 0, 1) * 250));
            n += 1;
        }
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        if (id >= l.paths.items.len) return;
        l.tracks.items(.styles)[id] = sid;
        l.tracks.items(.scores)[id] = score;
        l.mark(id, Flag.styled, &l.styled);
        if (embedded) l.mark(id, Flag.embedded, &l.embedded);
    }

    fn intern(l: *Library, label: []const u8) !u16 {
        {
            l.lock.lockSharedUncancelable(l.io);
            defer l.lock.unlockShared(l.io);
            if (l.label_ids.get(label)) |id| return id;
        }
        l.lock.lockUncancelable(l.io);
        defer l.lock.unlock(l.io);
        const gop = try l.label_ids.getOrPut(l.gpa, label);
        if (!gop.found_existing) {
            errdefer _ = l.label_ids.remove(label);
            if (l.labels.items.len == no_style) return error.TooManyStyles;
            const own = try l.arena.allocator().dupe(u8, label);
            try l.labels.append(l.gpa, own);
            gop.key_ptr.* = own;
            gop.value_ptr.* = @intCast(l.labels.items.len - 1);
        }
        return gop.value_ptr.*;
    }

    /// Counts the shown tracks again; the caller holds `lock` (or is alone).
    fn recount(l: *Library) void {
        var c: [7]u32 = @splat(0);
        for (l.tracks.items(.flags)) |f| {
            if (f & Flag.outside != 0) continue;
            if (f & Flag.missing != 0) {
                c[4] += 1;
                continue;
            }
            c[0] += 1;
            if (f & Flag.analysed != 0) c[1] += 1;
            if (f & Flag.styled != 0) c[2] += 1;
            if (f & Flag.embedded != 0) c[3] += 1;
            if (f & Flag.beaten != 0) c[5] += 1;
            if (f & Flag.sectioned != 0) c[6] += 1;
        }
        l.total.store(c[0], .monotonic);
        l.analysed.store(c[1], .monotonic);
        l.styled.store(c[2], .monotonic);
        l.embedded.store(c[3], .monotonic);
        l.missing.store(c[4], .monotonic);
        l.beaten.store(c[5], .monotonic);
        l.sectioned.store(c[6], .monotonic);
        _ = l.shape.fetchAdd(1, .release);
        _ = l.gen.fetchAdd(1, .release);
    }

    // ── journal ─────────────────────────────────────────
    //
    //   T path                 a track, under the root unless absolute;
    //                          ids count from 0 in order
    //   P id path              its file moved there
    //   H id hash              its audio's hash (tags.audioHash), in hex
    //   A id bpm camelot       analysed ("0 -": could not be)
    //   S id embedded styles   classified (embedded: 1 if its embedding is in
    //                          the .f16 file, written before this line)
    //   E id flux kick low high  its energy (all 0: could not be measured)
    //   G id year title artist album label  its tags (year 0: unknown)
    //   W id ns                its file's modification time when they were
    //                          read: a walk that finds it later, or none,
    //                          reads them again
    //   M id voice bright dance happy sad aggressive relaxed party
    //                          seyir-styles' feels (none: could not be)
    //   V model                the S and M lines after it are that model's;
    //                          those of another (MAEST's and EffNet's before
    //                          "clap") are not read, their tracks done again
    //   B id bpm hex           seyir-beats' beats kept, their bpm (0: the
    //                          analysis' stands) and the hash of the audio
    //                          they are kept under (-: none)
    //   C id [+|-]             seyir-sections' sections kept (+: and its
    //                          stems; -: could not be)
    //   R id start end bars    the tempo its beats start and end at (-1: too
    //                          few), its beats a bar + 128 on a constant
    //                          grid (255: none; missing in older lines)
    //   K id kbps              its average bitrate (65535 lossless, 65534
    //                          unknown)

    fn replay(l: *Library, data: []const u8) !void {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        var moves = false;
        defer if (moves) l.refold() catch {};
        var lines = std.mem.splitScalar(u8, data, '\n');
        while (lines.next()) |line| try l.replayLine(line, &path_buf, &moves);
    }

    /// One line of the journal; T and P when the caller holds `lock` (or is
    /// alone), and refolds after a move.
    fn replayLine(l: *Library, line: []const u8, path_buf: *[std.fs.max_path_bytes]u8, moves: *bool) !void {
        if (line.len < 2 or line[1] != '\t') return;
        const rest = line[2..];
        switch (line[0]) {
            'T' => _ = try l.add(l.absolute(path_buf, rest)),
            'P' => {
                const tab = std.mem.indexOfScalar(u8, rest, '\t') orelse return;
                const id = std.fmt.parseInt(u32, rest[0..tab], 10) catch return;
                try l.move(id, l.absolute(path_buf, rest[tab + 1 ..]));
                moves.* = true;
            },
            'H' => {
                const tab = std.mem.indexOfScalar(u8, rest, '\t') orelse return;
                const id = std.fmt.parseInt(u32, rest[0..tab], 10) catch return;
                l.setHash(id, std.fmt.parseInt(u64, rest[tab + 1 ..], 16) catch return);
            },
            'K' => {
                const tab = std.mem.indexOfScalar(u8, rest, '\t') orelse return;
                const id = std.fmt.parseInt(u32, rest[0..tab], 10) catch return;
                l.setKbps(id, std.fmt.parseInt(u16, rest[tab + 1 ..], 10) catch return);
            },
            'W' => {
                const tab = std.mem.indexOfScalar(u8, rest, '\t') orelse return;
                const id = std.fmt.parseInt(u32, rest[0..tab], 10) catch return;
                l.setTagTime(id, std.fmt.parseInt(i64, rest[tab + 1 ..], 10) catch return);
            },
            'A' => {
                var f = std.mem.splitScalar(u8, rest, '\t');
                const id = std.fmt.parseInt(u32, f.next() orelse return, 10) catch return;
                const bpm = std.fmt.parseFloat(f32, f.next() orelse return) catch return;
                l.setAnalysis(id, bpm, camelotCode(f.next() orelse return));
            },
            'V' => l.clap_lines = std.mem.eql(u8, rest, model),
            'S' => {
                if (!l.clap_lines) return;
                var f = std.mem.splitScalar(u8, rest, '\t');
                const id = std.fmt.parseInt(u32, f.next() orelse return, 10) catch return;
                const e = f.next() orelse return;
                l.setStyles(id, f.rest(), std.mem.eql(u8, e, "1"));
            },
            'G' => {
                var f = std.mem.splitScalar(u8, rest, '\t');
                const id = std.fmt.parseInt(u32, f.next() orelse return, 10) catch return;
                const year = std.fmt.parseInt(u16, f.next() orelse return, 10) catch return;
                var buf: [1100]u8 = undefined;
                var w: Io.Writer = .fixed(&buf);
                var k: usize = 0;
                while (f.next()) |x| : (k += 1) {
                    if (k > 0) w.writeByte(tag_sep) catch break;
                    w.writeAll(x) catch break;
                }
                l.setTags(id, year, w.buffered());
            },
            'M' => {
                if (!l.clap_lines) return;
                const tab = std.mem.indexOfScalar(u8, rest, '\t') orelse rest.len;
                const id = std.fmt.parseInt(u32, rest[0..tab], 10) catch return;
                l.setFeels(id, parseFeels(if (tab < rest.len) rest[tab + 1 ..] else ""));
            },
            'B' => {
                var f = std.mem.splitScalar(u8, rest, '\t');
                const id = std.fmt.parseInt(u32, f.next() orelse return, 10) catch return;
                const bpm = std.fmt.parseFloat(f32, f.next() orelse return) catch return;
                // Kept before the hash was: found again, for it.
                const hex = f.next() orelse return;
                // Found before soxr and float32 products (no "2"): found again.
                if (!std.mem.eql(u8, f.next() orelse "", "2")) return;
                l.setBeaten(id, bpm, std.fmt.parseInt(u64, hex, 16) catch 0);
            },
            'U' => {
                const tab = std.mem.indexOfScalar(u8, rest, '\t') orelse return;
                const id = std.fmt.parseInt(u32, rest[0..tab], 10) catch return;
                l.setAudio(id, std.fmt.parseInt(u64, rest[tab + 1 ..], 16) catch return);
            },
            'R' => {
                var f = std.mem.splitScalar(u8, rest, '\t');
                const id = std.fmt.parseInt(u32, f.next() orelse return, 10) catch return;
                const a = std.fmt.parseFloat(f32, f.next() orelse return) catch return;
                const b = std.fmt.parseFloat(f32, f.next() orelse return) catch return;
                // Kept before the bars were: 0, found again.
                const beat = if (f.next()) |x| std.fmt.parseInt(u8, x, 10) catch 0 else 0;
                l.setEnds(id, .{ a, b }, beat);
            },
            'C' => {
                var f = std.mem.splitScalar(u8, rest, '\t');
                const id = std.fmt.parseInt(u32, f.next() orelse return, 10) catch return;
                l.setSectioned(id, std.mem.eql(u8, f.next() orelse "", "+"));
            },
            'E' => {
                var f = std.mem.splitScalar(u8, rest, '\t');
                const id = std.fmt.parseInt(u32, f.next() orelse return, 10) catch return;
                var v: [4]f32 = undefined;
                const ok = for (&v) |*x| {
                    x.* = std.fmt.parseFloat(f32, f.next() orelse break false) catch break false;
                } else true;
                if (ok) l.setEnergy(id, .{ .flux = v[0], .kick = v[1], .low = v[2], .high = v[3] });
            },
            else => {},
        }
    }

    fn append(l: *Library, bytes: []const u8) void {
        const f = l.journal orelse return;
        l.journal_lock.lockUncancelable(l.io);
        defer l.journal_lock.unlock(l.io);
        f.writePositionalAll(l.io, bytes, l.journal_len) catch |err| return log.warn("journal: {t}", .{err});
        l.journal_len += bytes.len;
    }

    /// Where the journal's whole lines end: what a follower may read of it.
    pub fn journalEnd(l: *Library) u64 {
        l.journal_lock.lockUncancelable(l.io);
        defer l.journal_lock.unlock(l.io);
        return l.journal_len;
    }

    fn appendFmt(l: *Library, comptime fmt: []const u8, args: anytype) void {
        var buf: [1024]u8 = undefined;
        l.append(std.fmt.bufPrint(&buf, fmt, args) catch return);
    }

    /// The track at `p`, added and journalled if new.
    fn getOrAdd(l: *Library, p: []const u8) !u32 {
        if (l.find(p)) |id| return id;
        l.lock.lockUncancelable(l.io);
        defer l.lock.unlock(l.io);
        if (l.ids.get(p)) |id| return id;
        const id = try l.add(p);
        l.appendFmt("T\t{s}\n", .{l.relative(p)});
        return id;
    }

    /// What seyir kept before the journal: library.tsv (its styles.tsv was
    /// MAEST's, found again).
    fn import(l: *Library, cache: []const u8) void {
        const gpa = l.gpa;
        const cwd = Io.Dir.cwd();
        var n: usize = 0;
        const lp = std.fs.path.join(gpa, &.{ cache, "library.tsv" }) catch return;
        defer gpa.free(lp);
        if (cwd.readFileAlloc(l.io, lp, gpa, .unlimited)) |data| {
            defer gpa.free(data);
            var lines = std.mem.tokenizeScalar(u8, data, '\n');
            while (lines.next()) |line| {
                // bpm, camelot, key, path
                var f = std.mem.splitScalar(u8, line, '\t');
                const bpm = std.fmt.parseFloat(f32, f.next() orelse continue) catch continue;
                const cam = f.next() orelse continue;
                _ = f.next() orelse continue;
                const id = l.getOrAdd(f.rest()) catch continue;
                l.setAnalysis(id, bpm, camelotCode(cam));
                l.appendFmt("A\t{d}\t{d:.2}\t{s}\n", .{ id, bpm, camelotName(camelotCode(cam)) });
                n += 1;
            }
        } else |_| {}
        if (n > 0) log.info("imported {d} analysed tracks from {s}", .{ n, lp });
    }

    /// seyir-styles' answer for track `id`: styles, and its embedding in
    /// base64 float16 (or empty).
    fn classified(l: *Library, id: u32, styles: []const u8, b64: []const u8) void {
        var e: [record]u8 align(8) = undefined;
        const embedded = b64.len == embedding_b64 and l.emb_file != null and blk: {
            std.base64.standard.Decoder.decode(&e, b64) catch break :blk false;
            l.emb_file.?.writePositionalAll(l.io, &e, @as(u64, id) * record) catch |err| {
                log.warn("embeddings: {t}", .{err});
                break :blk false;
            };
            break :blk true;
        };
        if (embedded) {
            l.emb_lock.lockUncancelable(l.io);
            defer l.emb_lock.unlock(l.io);
            if (l.stats) |s| {
                const v: []const f16 = std.mem.bytesAsSlice(f16, &e);
                addStats(s, v);
                l.keepSound(id, v);
            }
        }
        l.setStyles(id, styles, embedded);
        var buf: [512]u8 = undefined;
        l.append(std.fmt.bufPrint(&buf, "S\t{d}\t{d}\t{s}\n", .{ id, @intFromBool(embedded), styles }) catch return);
    }

    // ── servers' tracks (follow.zig) ─────────────────────

    /// A server's track: //<the server's name>/<its path there>.
    pub fn isStream(p: []const u8) bool {
        return p.len > 2 and p[0] == '/' and p[1] == '/';
    }

    /// The server a stream track's path names.
    pub fn sourceOf(p: []const u8) []const u8 {
        const end = std.mem.indexOfScalarPos(u8, p, 2, '/') orelse p.len;
        return p[2..end];
    }

    /// The servers whose tracks are shown: those followed and not hidden.
    pub fn showSources(l: *Library, names: []const []const u8) !void {
        {
            l.lock.lockUncancelable(l.io);
            defer l.lock.unlock(l.io);
            l.shown_sources.clearRetainingCapacity();
            for (names) |n| try l.shown_sources.append(l.gpa, try l.arena.allocator().dupe(u8, n));
        }
        l.reshadow();
    }

    /// Server `server` answers, or not.
    pub fn setSourceDown(l: *Library, server: []const u8, down: bool) void {
        {
            l.lock.lockUncancelable(l.io);
            defer l.lock.unlock(l.io);
            const at = for (l.down_sources.items, 0..) |x, i| {
                if (std.mem.eql(u8, x, server)) break i;
            } else null;
            if (at) |i| {
                if (down) return;
                l.gpa.free(l.down_sources.swapRemove(i));
            } else {
                if (!down) return;
                const n = l.gpa.dupe(u8, server) catch return;
                l.down_sources.append(l.gpa, n) catch return l.gpa.free(n);
            }
        }
        _ = l.gen.fetchAdd(1, .release);
    }

    /// Where track `id` plays from now.
    pub fn reach(l: *Library, id: u32) Reach {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        return if (id < l.paths.items.len) l.reachOf(id) else .off;
    }

    /// As `reach`, with `lock` held.
    fn reachOf(l: *const Library, id: u32) Reach {
        const p = l.paths.items[id];
        if (!isStream(p)) return .local;
        const f = @atomicLoad(u16, &l.tracks.items(.flags)[id], .acquire);
        const h = if (f & Flag.hashed != 0) l.tracks.items(.hash)[id] else 0;
        if (h != 0) if (l.downloads) |d| if (d.f(d.ctx, h)) return .downloaded;
        const n = sourceOf(p);
        for (l.down_sources.items) |x| {
            if (!std.mem.eql(u8, x, n)) continue;
            const c = l.cached orelse return .off;
            return if (h != 0 and c.f(c.ctx, h)) .stream else .off;
        }
        return .stream;
    }

    /// The tracks of the lists to download (Lists), to follow.zig.
    pub fn wantDownloads(l: *Library, ids: []const u32) void {
        l.down_lock.lockUncancelable(l.io);
        defer l.down_lock.unlock(l.io);
        if (std.mem.eql(u32, l.down_want.items, ids)) return;
        l.down_want.clearRetainingCapacity();
        l.down_want.appendSlice(l.gpa, ids) catch log.warn("downloads wanted: out of memory", .{});
        _ = l.want_gen.fetchAdd(1, .release);
    }

    /// The tracks wanted downloaded, the caller's to free.
    pub fn downloadsWanted(l: *Library, gpa: std.mem.Allocator) ![]u32 {
        l.down_lock.lockUncancelable(l.io);
        defer l.down_lock.unlock(l.io);
        return gpa.dupe(u32, l.down_want.items);
    }

    /// Whether `hash` is the audio of a server's track here.
    pub fn isStreamHash(l: *Library, hash: u64) bool {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        return l.stream_hashes.contains(hash);
    }

    fn sourceShown(l: *const Library, p: []const u8) bool {
        const n = sourceOf(p);
        for (l.shown_sources.items) |x| if (std.mem.eql(u8, x, n)) return true;
        return false;
    }

    /// Shows each server's track but those of servers not shown, and those a
    /// folder has too (the same audio): they play from the folder.
    pub fn reshadow(l: *Library) void {
        if (l.streams == 0) return;
        const gpa = l.gpa;
        l.lock.lockUncancelable(l.io);
        defer l.lock.unlock(l.io);
        var local: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer local.deinit(gpa);
        const t = l.tracks.slice();
        for (l.paths.items, t.items(.flags), t.items(.hash)) |p, f, h| {
            if (isStream(p) or f & (Flag.hidden | Flag.hashed) != Flag.hashed) continue;
            local.put(gpa, h, {}) catch return;
        }
        l.stream_hashes.clearRetainingCapacity();
        for (l.paths.items, t.items(.flags), t.items(.hash), 0..) |p, *f, h, i| {
            if (!isStream(p)) continue;
            const hashed = @atomicLoad(u16, f, .acquire) & Flag.hashed != 0;
            if (hashed) l.stream_hashes.put(gpa, h, @intCast(i)) catch {};
            // A path twice: the first one only.
            const shown = l.ids.get(p) == @as(u32, @intCast(i)) and l.sourceShown(p) and !(hashed and local.contains(h));
            _ = if (shown) @atomicRmw(u16, f, .And, ~Flag.outside, .acq_rel) else @atomicRmw(u16, f, .Or, Flag.outside, .acq_rel);
        }
        l.recount();
    }

    /// The tracks of one source, for a view: the folder's (`server` null),
    /// or a server's.
    pub fn sourceScope(l: *Library, server: ?[]const u8, ids: *std.ArrayList(u32)) !Scope {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        for (l.paths.items, 0..) |p, i| {
            const mine = if (server) |n| isStream(p) and std.mem.eql(u8, sourceOf(p), n) else !isStream(p);
            if (mine) try ids.append(l.gpa, @intCast(i));
        }
        const h = std.hash.Wyhash.hash(1, server orelse "");
        return .{ .key = 1 << 62 | h >> 2, .ids = ids.items };
    }

    /// The tracks shown of each server in `names`, into `counts`; the
    /// folder's.
    pub fn countBySource(l: *Library, names: []const []const u8, counts: []u32) u32 {
        @memset(counts, 0);
        var local: u32 = 0;
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        for (l.paths.items, l.tracks.items(.flags)) |p, f| {
            if (@atomicLoad(u16, &f, .monotonic) & Flag.hidden != 0) continue;
            if (!isStream(p)) {
                local += 1;
                continue;
            }
            const n = sourceOf(p);
            for (names, counts) |x, *c| if (std.mem.eql(u8, x, n)) {
                c.* += 1;
                break;
            };
        }
        return local;
    }

    /// This home's ids of server `server`'s tracks, by theirs (none: not
    /// here) from the T lines of its `journal` as this home read it; how
    /// many of those are not here.
    pub fn streamIds(l: *Library, server: []const u8, journal: []const u8, map: *std.ArrayList(u32)) !usize {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        var lost: usize = 0;
        var it = std.mem.splitScalar(u8, journal, '\n');
        while (it.next()) |line| {
            if (line.len < 2 or line[0] != 'T' or line[1] != '\t') continue;
            const rest = line[2..];
            if (std.fs.path.isAbsolute(rest)) {
                try map.append(l.gpa, none);
                continue;
            }
            const id = l.lookup(std.fmt.bufPrint(&buf, "//{s}/{s}", .{ server, rest }) catch "");
            if (id == null) lost += 1;
            try map.append(l.gpa, id orelse none);
        }
        return lost;
    }

    /// What a server sent beside its lines: embeddings, by its ids.
    pub const Sent = struct {
        embeddings: *const std.AutoHashMapUnmanaged(u32, []const u8),
    };

    /// Whether journal `lines` end on `model`'s styles and moods (their last
    /// V line names it).
    pub fn modelLines(lines: []const u8) bool {
        var clap = false;
        var it = std.mem.splitScalar(u8, lines, '\n');
        while (it.next()) |line| if (line.len > 2 and line[0] == 'V' and line[1] == '\t') {
            clap = std.mem.eql(u8, line[2..], model);
        };
        return clap;
    }

    /// Server `server`'s journal lines, from where this home last read it,
    /// made this home's: its tracks added as //server/path, each line told
    /// with this home's ids (`map`: theirs to ours, grown by its tracks),
    /// applied and kept. The embeddings it `sent` go to our ids before the
    /// lines that tell of them; the files named by the audio (beats,
    /// sections) are in place already. Its styles and moods only where its
    /// lines so far are `model`'s (`theirs`, kept across calls by its V
    /// lines). Read again from the same place, the same lines change nothing.
    pub fn follow(l: *Library, server: []const u8, lines: []const u8, map: *std.ArrayList(u32), sent: Sent, theirs: *bool) !void {
        const gpa = l.gpa;
        var out: std.ArrayList(u8) = .empty;
        defer out.deinit(gpa);
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        var moves = false;
        var it = std.mem.splitScalar(u8, lines, '\n');
        while (it.next()) |line| {
            if (line.len < 2 or line[1] != '\t') continue;
            const rest = line[2..];
            if (line[0] == 'T') {
                // Theirs from outside their folder are not shown there.
                const p = if (std.fs.path.isAbsolute(rest)) null else std.fmt.bufPrint(&buf, "//{s}/{s}", .{ server, rest }) catch null;
                try map.append(gpa, if (p) |x| l.lookup(x) orelse try l.getOrAdd(x) else none);
                continue;
            }
            if (line[0] == 'V') {
                theirs.* = std.mem.eql(u8, rest, model);
                continue;
            }
            if (!theirs.* and (line[0] == 'S' or line[0] == 'M')) continue;
            const tab = std.mem.indexOfScalar(u8, rest, '\t') orelse rest.len;
            const sid = std.fmt.parseInt(u32, rest[0..tab], 10) catch continue;
            if (sid >= map.items.len or map.items[sid] == none) continue;
            const id = map.items[sid];
            const after = rest[tab..];
            const from = out.items.len;
            switch (line[0]) {
                'P' => {
                    if (after.len < 2) continue;
                    const p = std.fmt.bufPrint(&buf, "//{s}/{s}", .{ server, after[1..] }) catch continue;
                    l.lock.lockUncancelable(l.io);
                    defer l.lock.unlock(l.io);
                    try l.move(id, p);
                    moves = true;
                    try out.print(gpa, "P\t{d}\t{s}\n", .{ id, p });
                    continue;
                },
                'S' => {
                    const embedded = std.mem.startsWith(u8, after, "\t1\t");
                    if (embedded and !l.keepEmbedding(id, sent.embeddings.get(sid) orelse "")) {
                        try out.print(gpa, "S\t{d}\t0{s}\n", .{ id, after[2..] });
                    } else try out.print(gpa, "S\t{d}{s}\n", .{ id, after });
                },
                'N' => continue,
                // Its stems stay on the server.
                'C' => try out.print(gpa, "C\t{d}{s}\n", .{ id, if (std.mem.eql(u8, after, "\t+")) "" else after }),
                else => try out.print(gpa, "{c}\t{d}{s}\n", .{ line[0], id, after }),
            }
            try l.replayLine(out.items[from .. out.items.len - 1], &buf, &moves);
        }
        if (moves) {
            l.lock.lockUncancelable(l.io);
            defer l.lock.unlock(l.io);
            try l.refold();
        }
        l.append(out.items);
        l.reshadow();
    }

    /// A server's embedding of track `id`, `record` bytes; false if none.
    fn keepEmbedding(l: *Library, id: u32, bytes: []const u8) bool {
        const f = l.emb_file orelse return false;
        if (bytes.len != record) return false;
        var e: [record]u8 align(8) = undefined;
        @memcpy(&e, bytes);
        f.writePositionalAll(l.io, &e, @as(u64, id) * record) catch |err| {
            log.warn("embeddings: {t}", .{err});
            return false;
        };
        l.emb_lock.lockUncancelable(l.io);
        defer l.emb_lock.unlock(l.io);
        if (l.stats) |s| {
            const v: []const f16 = std.mem.bytesAsSlice(f16, &e);
            addStats(s, v);
            l.keepSound(id, v);
        }
        return true;
    }

    // ── the walk, and the work it leaves ────────────────

    fn background(l: *Library, tools: Tools) Io.Cancelable!void {
        l.rewind();
        l.scan() catch |err| {
            if (err == error.Canceled) return error.Canceled;
            log.warn("{s}: {t}", .{ l.root, err });
        };
        l.scanning.store(false, .release);
        // The orders by path and name, ready for the first page.
        l.query("", .i, false) catch {};
        try l.adoptIds(tools);
        const cpus = std.Thread.getCpuCount() catch 4;
        const n = std.math.clamp(cpus / 2, 2, 6);
        for (0..n) |k| {
            _ = l.analysing.fetchAdd(1, .acq_rel);
            l.tasks.concurrent(l.io, analysisWorker, .{ l, k }) catch {
                _ = l.analysing.fetchSub(1, .acq_rel);
                break;
            };
        }
        if (tools.styles != null) l.tasks.concurrent(l.io, modelWorker, .{ l, tools }) catch |err| log.warn("styles: {t}", .{err});
        l.tasks.concurrent(l.io, kbpsWorker, .{l}) catch |err| log.warn("bitrates: {t}", .{err});
        if (tools.beats) |p| l.beats_dir = p.dir;
        if (tools.beats != null or tools.sections != null) {
            l.prep = (if (tools.beats != null) Flag.beaten else 0) | (if (tools.sections != null) Flag.sectioned else 0) | (if (tools.stems != null) Flag.stemmed else 0);
            l.tasks.concurrent(l.io, prepareWorker, .{ l, tools }) catch |err| log.warn("analysis ahead: {t}", .{err});
        }
        if (tools.sections) |p| if (tools.kept_stems) |k| l.tasks.concurrent(l.io, stemsWorker, .{ l, p, k, tools.cached_stems }) catch |err| log.warn("no stems kept: {t}", .{err});
    }

    /// Every track claimable again, from the first: the workers left past
    /// the end, and over what failed.
    fn rewind(l: *Library) void {
        l.next_analysis.store(0, .monotonic);
        l.next_styles.store(0, .monotonic);
        l.next_moods.store(0, .monotonic);
        l.next_prep.store(0, .monotonic);
        l.unclaim(Flag.claimed_analysis | Flag.claimed_styles | Flag.claimed_moods | Flag.claimed_prep);
    }

    /// Adds what is new under the root, and flags what is not there any more.
    pub fn scan(l: *Library) !void {
        const io = l.io;
        const gpa = l.gpa;
        try l.walk_lock.lock(io);
        defer l.walk_lock.unlock(io);
        const t0 = Io.Timestamp.now(io, .awake);
        const known = l.len();
        var seen: std.DynamicBitSetUnmanaged = try .initEmpty(gpa, known);
        defer seen.deinit(gpa);
        var fresh: std.ArrayList(u8) = .empty;
        defer fresh.deinit(gpa);
        var added: usize = 0;
        var dir = try Io.Dir.cwd().openDir(io, l.root, .{ .iterate = true });
        defer dir.close(io);
        // Hidden folders (the library's own .seyir) are not walked.
        var walker = try dir.walkSelectively(gpa);
        defer walker.deinit();
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        // Each known track's file, and when it last changed.
        const Stamp = struct { id: u32, ns: i64 };
        var stamps: std.ArrayList(Stamp) = .empty;
        defer stamps.deinit(gpa);
        // Cut short, the walk flags nothing missing.
        var whole = true;
        while (true) {
            const e = walker.next(io) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                log.warn("{s}: {t}: the walk stops here", .{ l.root, err });
                whole = false;
                break;
            } orelse break;
            if (e.basename.len == 0 or e.basename[0] == '.') continue;
            // The set recorded: not a track to play.
            if (e.kind == .directory and std.mem.eql(u8, e.basename, seyir.record.folder)) continue;
            switch (e.kind) {
                .directory => {
                    walker.enter(io, e) catch |err| {
                        if (err == error.Canceled) return error.Canceled;
                        log.warn("{s}/{s}: {t}: not walked", .{ l.root, e.path, err });
                        whole = false;
                    };
                    continue;
                },
                .file, .sym_link, .unknown => {},
                else => continue,
            }
            if (!isAudio(e.basename)) continue;
            const p = std.fmt.bufPrint(&buf, "{s}/{s}", .{ l.root, e.path }) catch continue;
            if (l.find(p)) |id| {
                if (id < known) {
                    seen.set(id);
                    try stamps.append(gpa, .{ .id = id, .ns = modified(io, e.dir, e.basename) });
                }
                continue;
            }
            try fresh.appendSlice(gpa, p);
            try fresh.append(gpa, 0);
            // A first walk shows tracks as it finds them; a later one keeps
            // them until it knows which are known tracks moved.
            if (known == 0 and fresh.items.len > 1 << 20) added += try l.addAll(&fresh);
        }
        const moved = if (whole and known > 0) try l.rehome(&fresh, &seen, known) else 0;
        added += try l.addAll(&fresh);
        var retagged: usize = 0;
        {
            l.lock.lockUncancelable(io);
            defer l.lock.unlock(io);
            const flags = l.tracks.items(.flags);
            for (0..known) |i| {
                if (flags[i] & Flag.outside != 0 or isStream(l.paths.items[i])) continue;
                if (seen.isSet(i)) {
                    flags[i] &= ~Flag.missing;
                } else if (whole) flags[i] |= Flag.missing;
            }
            // Changed since its tags were read: read again, with the analysis.
            const times = l.tracks.items(.tag_time);
            for (stamps.items) |s| if (flags[s.id] & Flag.tagged != 0 and (times[s.id] == 0 or s.ns > times[s.id])) {
                flags[s.id] &= ~Flag.tagged;
                retagged += 1;
            };
            l.recount();
        }
        _ = l.found.fetchAdd(@intCast(added + moved + retagged), .release);
        // A folder's track gone: the server's with its audio is shown again.
        l.reshadow();
        const ms = @divTrunc(t0.untilNow(io, .awake).toNanoseconds(), std.time.ns_per_ms);
        log.info("{d} tracks in {s} ({d} new, {d} moved, {d} missing, {d} to read the tags of again), walked in {d} ms", .{ l.total.load(.monotonic), l.root, added, moved, l.missing.load(.monotonic), retagged, ms });
    }

    /// Of `fresh` (paths each ended by a 0), the files of tracks the walk
    /// missed, moved, renamed or retagged: given back their tracks, and
    /// taken out. Only what may be one is hashed.
    fn rehome(l: *Library, fresh: *std.ArrayList(u8), seen: *std.DynamicBitSetUnmanaged, known: usize) !usize {
        if (fresh.items.len == 0) return 0;
        const gpa = l.gpa;
        var gone: std.AutoHashMapUnmanaged(u64, u32) = .empty;
        defer gone.deinit(gpa);
        {
            l.lock.lockSharedUncancelable(l.io);
            defer l.lock.unlockShared(l.io);
            const t = l.tracks.slice();
            for (0..known) |i| {
                const f = @atomicLoad(u16, &t.items(.flags)[i], .acquire);
                if (seen.isSet(i) or f & (Flag.outside | Flag.hashed) != Flag.hashed or isStream(l.paths.items[i])) continue;
                try gone.put(gpa, t.items(.hash)[i], @intCast(i));
            }
        }
        if (gone.count() == 0) return 0;
        const Back = struct { id: u32, p: []const u8 };
        var back: std.ArrayList(Back) = .empty;
        defer back.deinit(gpa);
        var rest: std.ArrayList(u8) = .empty;
        defer rest.deinit(gpa);
        var it = std.mem.splitScalar(u8, fresh.items[0 .. fresh.items.len - 1], 0);
        while (it.next()) |p| {
            const h: ?u64 = if (gone.count() == 0) null else seyir_tags.audioHash(l.io, p) catch null;
            if (h) |x| if (gone.fetchRemove(x)) |kv| {
                try back.append(gpa, .{ .id = kv.value, .p = p });
                continue;
            };
            try rest.appendSlice(gpa, p);
            try rest.append(gpa, 0);
        }
        if (back.items.len == 0) return 0;
        var lines: std.ArrayList(u8) = .empty;
        defer lines.deinit(gpa);
        {
            l.lock.lockUncancelable(l.io);
            defer l.lock.unlock(l.io);
            for (back.items) |b| {
                try l.move(b.id, b.p);
                seen.set(b.id);
                try lines.print(gpa, "P\t{d}\t{s}\n", .{ b.id, l.relative(b.p) });
            }
            try l.refold();
        }
        l.append(lines.items);
        std.mem.swap(std.ArrayList(u8), fresh, &rest);
        return back.items.len;
    }

    /// Adds `paths` (each ended by a 0), journalled at once.
    fn addAll(l: *Library, paths: *std.ArrayList(u8)) !usize {
        if (paths.items.len == 0) return 0;
        var lines: std.ArrayList(u8) = .empty;
        defer lines.deinit(l.gpa);
        var n: usize = 0;
        {
            l.lock.lockUncancelable(l.io);
            defer l.lock.unlock(l.io);
            var it = std.mem.splitScalar(u8, paths.items[0 .. paths.items.len - 1], 0);
            while (it.next()) |p| {
                if (l.ids.contains(p)) continue;
                _ = try l.add(p);
                try lines.print(l.gpa, "T\t{s}\n", .{l.relative(p)});
                n += 1;
            }
            // In the order added, as ids count.
            l.append(lines.items);
            l.recount();
        }
        paths.clearRetainingCapacity();
        return n;
    }

    pub fn isAudio(basename: []const u8) bool {
        const ext = std.fs.path.extension(basename);
        for (exts) |x| if (std.ascii.eqlIgnoreCase(ext, x)) return true;
        return false;
    }

    /// The tracks a page shows: those not known yet go first. The caller
    /// holds `lock` shared.
    fn want(l: *Library, ids: []const u32) void {
        l.want_lock.lockUncancelable(l.io);
        defer l.want_lock.unlock(l.io);
        l.wanted_len = 0;
        for (ids) |id| {
            if (l.wanted_len == l.wanted.len) break;
            const f = l.flagsOf(id);
            if (f & Flag.analysed == 0 or f & Flag.energized == 0 or f & Flag.tagged == 0 or f & Flag.hashed == 0 or f & Flag.styled == 0 or f & Flag.mooded == 0 or f & l.prep != l.prep) {
                l.wanted[l.wanted_len] = id;
                l.wanted_len += 1;
            }
        }
    }

    /// The next track to analyse or classify, taken: a wanted one, else in
    /// order; done when all of `done` is set.
    fn claim(l: *Library, comptime done: u16, comptime taken: u16, next: *std.atomic.Value(u32)) ?u32 {
        return l.claimAfter(0, done, taken, next);
    }

    /// As `claim`, of the tracks with all of `need` set.
    fn claimAfter(l: *Library, need: u16, done: u16, taken: u16, next: *std.atomic.Value(u32)) ?u32 {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        {
            l.want_lock.lockUncancelable(l.io);
            defer l.want_lock.unlock(l.io);
            for (l.wanted[0..l.wanted_len]) |id| if (l.take(id, need, done, taken)) return id;
        }
        while (true) {
            const id = next.fetchAdd(1, .monotonic);
            if (id >= l.paths.items.len) return null;
            if (l.take(id, need, done, taken)) return id;
        }
    }

    fn take(l: *Library, id: u32, need: u16, done: u16, taken: u16) bool {
        // A server analyses its own.
        if (isStream(l.paths.items[id])) return false;
        const f = l.flagsOf(id);
        if (f & (Flag.hidden | taken) != 0 or f & done == done or f & need != need) return false;
        return @atomicRmw(u16, l.flagsPtr(id), .Or, taken, .acq_rel) & taken == 0;
    }

    fn analysisWorker(l: *Library, k: usize) Io.Cancelable!void {
        defer _ = l.analysing.fetchSub(1, .acq_rel);
        var n: usize = 0;
        const t0 = Io.Timestamp.now(l.io, .awake);
        while (true) {
            if (l.stopped(.analysis)) {
                try l.io.sleep(.fromSeconds(1), .awake);
                continue;
            }
            // Two at a time while the decks play.
            if (k >= 2) if (l.busy) |b| if (b.f(b.ctx)) {
                try l.io.sleep(.fromSeconds(1), .awake);
                continue;
            };
            const id = l.claim(Flag.analysed | Flag.energized | Flag.tagged | Flag.hashed, Flag.claimed_analysis, &l.next_analysis) orelse break;
            l.analyseOne(id) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                log.warn("{s}: {t}", .{ l.path(id), err });
                if (err != error.FileNotFound) {
                    if (l.flagsOf(id) & Flag.analysed == 0) {
                        l.setAnalysis(id, 0, no_key);
                        l.appendFmt("A\t{d}\t0\t-\n", .{id});
                    }
                    l.setEnergy(id, .{});
                    l.journalEnergy(id, .{});
                }
                continue;
            };
            n += 1;
        }
        if (k == 0 and n > 0) {
            const s = @as(f64, @floatFromInt(t0.untilNow(l.io, .awake).toNanoseconds())) / 1e9;
            log.info("analysed {d} tracks here in {d:.0} s", .{ n, s });
        }
    }

    fn analyseOne(l: *Library, id: u32) !void {
        const gpa = l.gpa;
        if (l.flagsOf(id) & Flag.tagged == 0) l.readTags(id);
        if (l.flagsOf(id) & Flag.hashed == 0) l.hashOne(id);
        if (l.kbpsOf(id) == 0) try l.readKbps(id);
        if (l.flagsOf(id) & (Flag.analysed | Flag.energized) == Flag.analysed | Flag.energized) return;
        var d = try seyir.decode.file(gpa, l.io, l.path(id));
        defer d.deinit(gpa);
        // Mixed down in place, the rest handed back before the analysis
        // takes its own memory: a third less at its peak.
        const mono = downmix(d.samples, d.channels);
        if (gpa.resize(d.samples, mono.len)) d.samples.len = mono.len;
        // Analysed before energy was measured: only that.
        if (l.flagsOf(id) & Flag.analysed != 0) {
            const e = try seyir.analysis.energyOf(gpa, l.io, mono, d.sample_rate);
            l.setEnergy(id, e);
            l.journalEnergy(id, e);
            return;
        }
        var a = try seyir.analysis.analyzeMono(gpa, l.io, mono, d.sample_rate, .{ .waveform_buckets = 1 });
        defer a.deinit(gpa);
        const key = camelotCode(a.key.camelot);
        l.setAnalysis(id, a.bpm, key);
        l.setEnergy(id, a.energy);
        l.appendFmt("A\t{d}\t{d:.2}\t{s}\n", .{ id, a.bpm, camelotName(key) });
        l.journalEnergy(id, a.energy);
    }

    /// The channels' mean, over the first frames of `x`; as
    /// analysis.analyzeInterleaved has it.
    fn downmix(x: []f32, channels: u16) []f32 {
        const ch: usize = @max(channels, 1);
        const n = x.len / ch;
        if (ch == 1) return x;
        for (0..n) |f| {
            var acc: f32 = 0;
            for (0..ch) |c| acc += x[f * ch + c];
            x[f] = acc / @as(f32, @floatFromInt(ch));
        }
        return x[0..n];
    }

    /// seyir-styles on up to `per_run` tracks at a time, so that the model is
    /// loaded once for many: their styles, sound and moods from one pass.
    fn modelWorker(l: *Library, tools: Tools) Io.Cancelable!void {
        l.sumEmbeddings() catch |err| log.warn("embeddings: {t}", .{err});
        const exe = tools.styles orelse return;
        const per_run = 64;
        const gpa = l.gpa;
        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(gpa);
        var batch: std.ArrayList(u32) = .empty;
        defer batch.deinit(gpa);
        // Per track of the batch: its moods are this run's to find.
        var felt: std.ArrayList(bool) = .empty;
        defer felt.deinit(gpa);
        while (true) {
            if (l.stopped(.styles) or !l.mayRun(.heavy)) {
                try l.io.sleep(.fromSeconds(1), .awake);
                continue;
            }
            batch.clearRetainingCapacity();
            felt.clearRetainingCapacity();
            argv.clearRetainingCapacity();
            argv.appendSlice(gpa, exe) catch return;
            argv.appendSlice(gpa, &.{ "--top", "5", "--embed", "--moods" }) catch return;
            while (batch.items.len < per_run) {
                const id = l.claim(Flag.styled, Flag.claimed_styles, &l.next_styles) orelse break;
                batch.append(gpa, id) catch return;
                felt.append(gpa, l.take(id, 0, Flag.mooded, Flag.claimed_moods)) catch return;
                argv.append(gpa, l.path(id)) catch return;
            }
            if (batch.items.len == 0) return;
            l.styleRun(argv.items, batch.items, felt.items) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                if (err == error.Stopped) continue;
                if (err == error.FileNotFound) {
                    log.warn("no styles: {s} not found (zig build styles)", .{exe[0]});
                } else log.warn("styles: {s}: {t}", .{ exe[0], err });
                return;
            };
        }
    }

    /// Ends `child` once the styles are stopped in Settings.
    fn mayRun(l: *const Library, w: spec.Work) bool {
        return if (l.spec) |x| x.mayRun(w) else true;
    }

    /// Asks `tool` for `file`, killing it if a deck starts where the models
    /// may not run while one plays: null then, the tool gone.
    fn askUnlessPlaying(l: *Library, tool: *Asker, file: []const u8, w: spec.Work) !?[]const u8 {
        var cut: std.atomic.Value(bool) = .init(false);
        var watch = if (tool.child.id) |pid| l.io.concurrent(cutter, .{ l, pid, &cut, w }) catch null else null;
        const answer = tool.ask(file);
        if (watch) |*f| f.cancel(l.io) catch {};
        if (cut.load(.acquire)) return null;
        return try answer;
    }

    fn cutter(l: *Library, pid: std.process.Child.Id, cut: *std.atomic.Value(bool), w: spec.Work) Io.Cancelable!void {
        while (l.mayRun(w)) try l.io.sleep(.fromMilliseconds(250), .awake);
        cut.store(true, .release);
        seyir.platform.kill(pid, false);
    }

    fn stopWith(l: *Library, child: *const std.process.Child) ?Io.Future(Io.Cancelable!void) {
        const pid = child.id orelse return null;
        return l.io.concurrent(stopper, .{ l, pid }) catch null;
    }

    fn stopper(l: *Library, pid: std.process.Child.Id) Io.Cancelable!void {
        while (!l.stopped(.styles) and l.mayRun(.heavy)) try l.io.sleep(.fromMilliseconds(500), .awake);
        seyir.platform.kill(pid, false);
    }

    /// A run stopped in Settings: the tracks it did not answer are claimed
    /// again once the styles start again.
    fn unclaimed(l: *Library, batch: []const u32, answered: *const std.DynamicBitSetUnmanaged) error{Stopped} {
        {
            l.lock.lockSharedUncancelable(l.io);
            defer l.lock.unlockShared(l.io);
            for (batch, 0..) |id, j| if (!answered.isSet(j)) {
                _ = @atomicRmw(u16, l.flagsPtr(id), .And, ~(Flag.claimed_styles | Flag.claimed_moods), .acq_rel);
            };
        }
        l.next_styles.store(0, .monotonic);
        l.next_moods.store(0, .monotonic);
        return error.Stopped;
    }

    // ── the analysis ahead ──────────────────────────────

    /// Beats (seyir-beats), then sections (seyir-sections, from stems split
    /// for them), of each analysed track not done yet, a track at a time and
    /// only while no deck plays: what a deck would otherwise find as the track
    /// loads, kept where it looks.
    /// Either stopped in Settings, the other goes on, and it resumes after.
    fn prepareWorker(l: *Library, tools: Tools) Io.Cancelable!void {
        if (tools.beats) |p| try l.fillEnds(p);
        // Two seyir-sections side by side, each finding sections while the
        // other splits, are a tenth faster than one; more are not. 2.5 GB
        // each, and a deck's stems would take half as long again beside both.
        const roomy = (std.process.totalSystemMemory() catch 0) >= 16 << 30;
        var beats = tools.beats != null;
        var sections = tools.sections != null;
        while (beats or sections) {
            if (beats and !l.stopped(.beats)) {
                beats = !try l.prepare(.beats, tools.beats.?, null, 1);
                l.unclaim(Flag.claimed_prep);
            } else if (sections and !l.stopped(.sections)) {
                sections = !try l.prepare(.sections, tools.sections.?, tools.stems, if (roomy) 2 else 1);
                l.unclaim(Flag.claimed_prep);
            } else try l.io.sleep(.fromSeconds(1), .awake);
        }
    }

    fn unclaimOne(l: *Library, id: u32, bit: u16) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        _ = @atomicRmw(u16, l.flagsPtr(id), .And, ~bit, .acq_rel);
    }

    fn unclaim(l: *Library, bit: u16) void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        for (l.tracks.items(.flags)) |*f| _ = @atomicRmw(u16, f, .And, ~bit, .acq_rel);
    }

    const Ahead = enum { beats, sections };

    /// With `workers` tools side by side, all but one only until a deck is
    /// loaded; false if stopped in Settings before all were done.
    fn prepare(l: *Library, which: Ahead, p: Prep, stems: ?[]const u8, workers: usize) Io.Cancelable!bool {
        var found: std.atomic.Value(usize) = .init(0);
        const t0 = Io.Timestamp.now(l.io, .awake);
        defer l.next_prep.store(0, .monotonic);
        const done = blk: {
            var beside: ?Io.Future(Io.Cancelable!bool) = if (workers > 1) l.io.concurrent(prepareWith, .{ l, which, p, stems, &found, true }) catch null else null;
            defer if (beside) |*f| {
                _ = f.cancel(l.io) catch false;
            };
            const done = try l.prepareWith(which, p, stems, &found, false);
            if (beside) |*f| _ = try f.await(l.io);
            break :blk done;
        };
        const n = found.load(.monotonic);
        if (n > 0) log.info("{t} of {d} tracks found ahead in {d:.0} s", .{ which, n, @as(f64, @floatFromInt(t0.untilNow(l.io, .awake).toNanoseconds())) / 1e9 });
        return done;
    }

    /// One tool's share of `prepare`, false if stopped; a `spare` one ends
    /// once a deck is loaded.
    fn prepareWith(l: *Library, which: Ahead, p: Prep, stems: ?[]const u8, found: *std.atomic.Value(usize), spare: bool) Io.Cancelable!bool {
        const io = l.io;
        const gpa = l.gpa;
        const done: u16 = if (which == .beats) Flag.beaten else Flag.sectioned | if (stems != null) Flag.stemmed else 0;
        var dir = Io.Dir.cwd().createDirPathOpen(io, p.dir, .{}) catch |err| {
            log.warn("{t} ahead: {s}: {t}", .{ which, p.dir, err });
            return true;
        };
        defer dir.close(io);
        var argv: std.ArrayList([]const u8) = .empty;
        defer argv.deinit(gpa);
        argv.appendSlice(gpa, p.tool) catch return true;
        argv.appendSlice(gpa, if (which == .beats) &.{ "--ids", p.dir } else &.{ "--split", "--out-dir", p.dir }) catch return true;
        if (stems) |s| {
            argv.appendSlice(gpa, &.{ "--keep-stems", s }) catch return true;
        } else if (which == .sections) {
            // Stems only the sections model hears: split faster and rougher.
            argv.appendSlice(gpa, &.{ "--speed", "1.5", "--overlap", "0" }) catch return true;
        }
        argv.append(gpa, "-") catch return true;

        var tool: Asker = undefined;
        var running = false;
        defer if (running) tool.end(io);
        // Answers missed in a row.
        var missed: usize = 0;
        while (true) {
            if (spare) if (l.unused) |u| if (!u.f(u.ctx)) return true;
            if (l.stopped(if (which == .beats) .beats else .sections)) return false;
            const wait = if (l.busy) |b| b.f(b.ctx) else false;
            if (wait or (which == .sections and l.stems_busy.load(.monotonic))) {
                if (running) tool.end(io);
                running = false;
                try io.sleep(.fromSeconds(1), .awake);
                continue;
            }
            const id = l.claimAfter(Flag.analysed, done, Flag.claimed_prep, &l.next_prep) orelse {
                if (l.analysing.load(.acquire) == 0) return true;
                // The tracks still being analysed come next.
                try io.sleep(.fromSeconds(2), .awake);
                l.next_prep.store(0, .monotonic);
                continue;
            };
            const file = l.path(id);
            if (std.mem.indexOfScalar(u8, file, '\n') != null) {
                l.prepared(which, dir, id, null, false);
                continue;
            }
            if (!running) {
                tool.start(io, argv.items) catch |err| {
                    log.warn("no {t} ahead: {s}: {t}", .{ which, p.tool[0], err });
                    return true;
                };
                running = true;
            }
            const answer = (l.askUnlessPlaying(&tool, file, if (which == .beats) .light else .heavy) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                tool.end(io);
                running = false;
                missed += 1;
                log.warn("{t} ahead: {s}: {t}", .{ which, file, err });
                if (missed == 3) {
                    log.warn("{t} ahead stopped: {s} failed 3 times in a row", .{ which, p.tool[0] });
                    return true;
                }
                continue;
            }) orelse {
                tool.end(io);
                running = false;
                l.unclaimOne(id, Flag.claimed_prep);
                l.next_prep.store(0, .monotonic);
                continue;
            };
            missed = 0;
            const tab = std.mem.lastIndexOfScalar(u8, answer, '\t') orelse answer.len;
            const hex = if (tab < answer.len) answer[tab + 1 ..] else "-";
            l.prepared(which, dir, id, if (std.mem.eql(u8, hex, "-")) null else hex, stems != null);
            const n = found.fetchAdd(1, .monotonic) + 1;
            if (n % 50 == 0) log.info("{t} ahead: {d} tracks", .{ which, n });
        }
    }

    /// Track `id` done ahead: its files named `hex` in `dir`, or none if it
    /// could not be.
    fn prepared(l: *Library, which: Ahead, dir: Io.Dir, id: u32, hex: ?[]const u8, stems: bool) void {
        switch (which) {
            .beats => {
                const b: Beaten = if (hex) |h| l.beatsOf(dir, h) else .{};
                const audio_id = if (hex) |h| std.fmt.parseInt(u64, h, 16) catch 0 else 0;
                l.setBeaten(id, b.bpm, audio_id);
                l.appendFmt("B\t{d}\t{d:.2}\t{s}\t2\n", .{ id, b.bpm, hex orelse "-" });
                if (hex != null) {
                    // -1: none to be found, so not looked for again.
                    const ends: [2]f32 = if (b.ends[0] > 0) b.ends else .{ -1, -1 };
                    l.setEnds(id, ends, b.beat);
                    l.appendFmt("R\t{d}\t{d:.2}\t{d:.2}\t{d}\n", .{ id, ends[0], ends[1], b.beat });
                }
            },
            .sections => {
                l.setSectioned(id, hex == null or stems);
                l.appendFmt("C\t{d}{s}\n", .{ id, if (hex == null) "\t-" else if (stems) "\t+" else "" });
            },
        }
    }

    // ── stems kept for gigs and crates ──────────────────

    /// The tracks whose stems are to be kept, instead of those before.
    pub fn wantStems(l: *Library, ids: []const u32) void {
        l.stems_lock.lockUncancelable(l.io);
        defer l.stems_lock.unlock(l.io);
        l.stems_want.clearRetainingCapacity();
        l.stems_want.appendSlice(l.gpa, ids) catch log.warn("stems wanted: out of memory", .{});
    }

    /// Whether track `id`'s stems are kept.
    pub fn stemsKept(l: *Library, id: u32) bool {
        const a = l.audio(id);
        l.stems_lock.lockUncancelable(l.io);
        defer l.stems_lock.unlock(l.io);
        const h = if (a != 0) a else l.stems_audio.get(id) orelse return false;
        return l.stems_have.contains(h);
    }

    /// Splits the stems of the tracks wanted, one at a time while no deck
    /// plays, with seyir-sections, which finds their sections too; keeps
    /// them in `kept` for good, named as the decks look for them. Those the
    /// decks split already are copied from `cached`. Settings does not stop
    /// it: the DJ asked for them.
    fn stemsWorker(l: *Library, p: Prep, kept: []const u8, cached: ?[]const u8) Io.Cancelable!void {
        const io = l.io;
        const gpa = l.gpa;
        const cwd = Io.Dir.cwd();
        var dir = cwd.createDirPathOpen(io, kept, .{ .open_options = .{ .iterate = true } }) catch |err| return log.warn("no stems kept: {s}: {t}", .{ kept, err });
        defer dir.close(io);
        l.haveStems(dir);
        const cache: ?Io.Dir = if (cached) |c| cwd.openDir(io, c, .{}) catch null else null;
        defer if (cache) |c| c.close(io);
        var sections = cwd.createDirPathOpen(io, p.dir, .{}) catch |err| return log.warn("no stems kept: {s}: {t}", .{ p.dir, err });
        defer sections.close(io);
        const argv = std.mem.concat(gpa, []const u8, &.{ p.tool, &.{ "--split", "--out-dir", p.dir, "--keep-stems", kept, "-" } }) catch return;
        defer gpa.free(argv);
        // Not asked again until seyir starts again.
        var failed: std.AutoHashMapUnmanaged(u32, void) = .empty;
        defer failed.deinit(gpa);
        var tool: Asker = undefined;
        var running = false;
        defer if (running) tool.end(io);
        defer l.stems_busy.store(false, .monotonic);
        while (true) {
            const id = l.nextStems(&failed) orelse {
                l.stems_busy.store(false, .monotonic);
                if (running) tool.end(io);
                running = false;
                try io.sleep(.fromSeconds(2), .awake);
                continue;
            };
            l.stems_busy.store(true, .monotonic);
            if (l.busy) |b| if (b.f(b.ctx)) {
                if (running) tool.end(io);
                running = false;
                try io.sleep(.fromSeconds(1), .awake);
                continue;
            };
            const a = l.audio(id);
            if (a != 0) if (cache) |c| if (copyStems(io, c, dir, a)) {
                l.keptStems(id, a);
                continue;
            };
            const file = l.path(id);
            if (!running) {
                tool.start(io, argv) catch |err| return log.warn("no stems kept: {s}: {t}", .{ p.tool[0], err });
                running = true;
            }
            const answer = (l.askUnlessPlaying(&tool, file, .heavy) catch |err| {
                if (err == error.Canceled) return error.Canceled;
                tool.end(io);
                running = false;
                log.warn("stems kept: {s}: {t}", .{ file, err });
                failed.put(gpa, id, {}) catch {};
                continue;
            }) orelse {
                tool.end(io);
                running = false;
                continue;
            };
            const tab = std.mem.lastIndexOfScalar(u8, answer, '\t') orelse answer.len;
            const hex = if (tab < answer.len) answer[tab + 1 ..] else "-";
            const h = std.fmt.parseInt(u64, hex, 16) catch {
                failed.put(gpa, id, {}) catch {};
                continue;
            };
            if (l.flagsOf(id) & Flag.sectioned == 0) l.prepared(.sections, sections, id, hex, false);
            l.keptStems(id, h);
        }
    }

    /// The first track wanted whose stems are not kept, nor failed.
    fn nextStems(l: *Library, failed: *const std.AutoHashMapUnmanaged(u32, void)) ?u32 {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        l.stems_lock.lockUncancelable(l.io);
        defer l.stems_lock.unlock(l.io);
        for (l.stems_want.items) |id| {
            if (id >= l.paths.items.len or failed.contains(id) or l.flagsOf(id) & Flag.hidden != 0 or isStream(l.paths.items[id])) continue;
            const a = l.tracks.items(.audio)[id];
            const h = if (a != 0) a else l.stems_audio.get(id) orelse return id;
            if (!l.stems_have.contains(h)) return id;
        }
        return null;
    }

    fn keptStems(l: *Library, id: u32, h: u64) void {
        {
            l.stems_lock.lockUncancelable(l.io);
            defer l.stems_lock.unlock(l.io);
            l.stems_have.put(l.gpa, h, {}) catch {};
            l.stems_audio.put(l.gpa, id, h) catch {};
        }
        _ = l.stems_gen.fetchAdd(1, .release);
    }

    /// The stems kept in `dir`, by the hash of their audio.
    fn haveStems(l: *Library, dir: Io.Dir) void {
        l.stems_lock.lockUncancelable(l.io);
        defer l.stems_lock.unlock(l.io);
        var it = dir.iterate();
        while (it.next(l.io) catch null) |e| {
            if (e.kind != .file or e.name.len != 22 or !std.mem.endsWith(u8, e.name, ".stems")) continue;
            const h = std.fmt.parseInt(u64, e.name[0..16], 16) catch continue;
            l.stems_have.put(l.gpa, h, {}) catch return;
        }
        _ = l.stems_gen.fetchAdd(1, .release);
    }

    /// Copies the stems of audio `h` from the decks' cache, if they are
    /// there and of the splitter the decks use.
    fn copyStems(io: Io, from: Io.Dir, to: Io.Dir, h: u64) bool {
        var buf: [32]u8 = undefined;
        const file = std.fmt.bufPrint(&buf, "{x:0>16}.stems", .{h}) catch return false;
        var magic: [8]u8 = undefined;
        {
            const f = from.openFile(io, file, .{}) catch return false;
            defer f.close(io);
            const n = f.readPositionalAll(io, &magic, 0) catch return false;
            if (n < magic.len or !std.mem.eql(u8, &magic, stemcache.magic)) return false;
        }
        from.copyFile(file, to, file, io, .{}) catch |err| {
            log.warn("stems kept: {s}: {t}", .{ file, err });
            return false;
        };
        return true;
    }

    const Beaten = struct { bpm: f32 = 0, ends: [2]f32 = .{ 0, 0 }, beat: u8 = beat_none };

    /// The bpm a deck takes from seyir-beats' beats in `dir`/`hex`.beats (0:
    /// none), the tempo they start and end at, and the bars and grid.
    fn beatsOf(l: *Library, dir: Io.Dir, hex: []const u8) Beaten {
        var buf: [64]u8 = undefined;
        const file = std.fmt.bufPrint(&buf, "{s}.beats", .{hex}) catch return .{};
        const n = (seyir.netbeats.read(l.gpa, l.io, dir, file) catch return .{}) orelse return .{};
        defer n.deinit(l.gpa);
        if (n.beats.len == 0) return .{};
        var a = seyir.track.unanalysed(44100, @floatCast(n.beats[n.beats.len - 1] + 1));
        defer a.deinit(l.gpa);
        a.useBeats(l.gpa, n) catch return .{};
        const beat: u8 = if (n.beats.len < 16) beat_none else a.meter | if (a.steady) beat_steady else 0;
        return .{ .bpm = a.bpm, .ends = endTempos(n.beats, a.bpm), .beat = beat };
    }

    /// The tempo each track found ahead before `endTempos` was starts and
    /// ends at, and its bars and grid, from its beats.
    fn fillEnds(l: *Library, p: Prep) Io.Cancelable!void {
        const io = l.io;
        var dir = Io.Dir.cwd().openDir(io, p.dir, .{}) catch return;
        defer dir.close(io);
        var filled: usize = 0;
        var id: u32 = 0;
        while (true) : (id += 1) {
            const audio_id: ?u64 = blk: {
                l.lock.lockSharedUncancelable(io);
                defer l.lock.unlockShared(io);
                if (id >= l.paths.items.len) return if (filled > 0) log.info("start and end tempo, bars of {d} tracks", .{filled});
                const t = l.tracks.slice();
                if (l.flagsOf(id) & Flag.beaten == 0 or (t.items(.ends)[id][0] != 0 and t.items(.beat)[id] != 0) or t.items(.audio)[id] == 0) break :blk null;
                break :blk t.items(.audio)[id];
            };
            var buf: [32]u8 = undefined;
            const b = l.beatsOf(dir, std.fmt.bufPrint(&buf, "{x:0>16}", .{audio_id orelse continue}) catch continue);
            const ends: [2]f32 = if (b.ends[0] > 0) b.ends else .{ -1, -1 };
            l.setEnds(id, ends, b.beat);
            l.appendFmt("R\t{d}\t{d:.2}\t{d:.2}\t{d}\n", .{ id, ends[0], ends[1], b.beat });
            filled += 1;
            if (filled % 256 == 0) try io.checkCancel();
        }
    }

    /// `felt`: the moods (--moods) are kept for the tracks set.
    fn styleRun(l: *Library, argv: []const []const u8, batch: []const u32, felt: []const bool) !void {
        const io = l.io;
        var child = try std.process.spawn(io, .{ .argv = argv, .stdin = .ignore, .stdout = .pipe, .stderr = .inherit });
        defer child.kill(io);
        var stop = l.stopWith(&child);
        defer if (stop) |*f| f.cancel(io) catch {};
        var buf: [16 << 10]u8 = undefined;
        var r = child.stdout.?.reader(io, &buf);
        var answered: std.DynamicBitSetUnmanaged = try .initEmpty(l.gpa, batch.len);
        defer answered.deinit(l.gpa);
        while (r.interface.takeDelimiter('\n') catch |err| switch (err) {
            error.ReadFailed => return r.err orelse error.ReadFailed,
            else => return err,
        }) |line| {
            // path, styles, embedding, feels, milliseconds
            const ms = std.mem.lastIndexOfScalar(u8, line, '\t') orelse continue;
            const m = std.mem.lastIndexOfScalar(u8, line[0..ms], '\t') orelse continue;
            const e = std.mem.lastIndexOfScalar(u8, line[0..m], '\t') orelse continue;
            const tab = std.mem.lastIndexOfScalar(u8, line[0..e], '\t') orelse continue;
            const id = l.find(line[0..tab]) orelse continue;
            const j = std.mem.indexOfScalar(u32, batch, id);
            if (j) |k| answered.set(k);
            l.classified(id, line[tab + 1 .. e], line[e + 1 .. m]);
            if (j) |k| if (felt[k]) {
                const feels = line[m + 1 .. ms];
                var out: [128]u8 = undefined;
                const tabbed = out[0..@min(feels.len, out.len)];
                _ = std.mem.replace(u8, feels[0..tabbed.len], " ", "\t", tabbed);
                l.setFeels(id, parseFeels(tabbed));
                l.appendFmt("M\t{d}{s}{s}\n", .{ id, if (tabbed.len > 0) "\t" else "", tabbed });
            };
        }
        const term = try child.wait(io);
        if (l.stopped(.styles) or !l.mayRun(.heavy)) return l.unclaimed(batch, &answered);
        if (!term.success()) return error.SeyirStylesFailed;
        // What it could not read is not asked again.
        for (batch, 0..) |id, j| if (!answered.isSet(j)) {
            l.setStyles(id, "", false);
            l.appendFmt("S\t{d}\t0\t\n", .{id});
            if (felt[j]) {
                l.setFeels(id, @splat(no_feel));
                l.appendFmt("M\t{d}\n", .{id});
            }
        };
    }

    // ── views ───────────────────────────────────────────

    /// Makes the view tracks matching every word of `q`, sorted.
    /// A word matches a track's path under the root, its key ("8a") or one
    /// of its styles; a "quoted" one, a style exactly. Case and accents do
    /// not count.
    pub fn query(l: *Library, q: []const u8, sort: Sort, desc: bool) !void {
        return l.queryIn(q, sort, desc, null);
    }

    /// `query`, among the tracks of `scope` only.
    pub fn queryIn(l: *Library, q: []const u8, sort: Sort, desc: bool, scope: ?Scope) !void {
        l.query_lock.lockUncancelable(l.io);
        defer l.query_lock.unlock(l.io);
        try l.queryLocked(q, sort, desc, scope);
    }

    fn queryLocked(l: *Library, q: []const u8, sort: Sort, desc: bool, scope: ?Scope) !void {
        const gpa = l.gpa;
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        const gen = l.gen.load(.acquire);
        const skey = if (scope) |s| s.key else 0;
        if (l.view_gen == gen and l.view_scope == skey and l.view_sort == sort and l.view_desc == desc and std.mem.eql(u8, l.view_q.items, q)) return;
        try l.orders();
        try l.foldTags();
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const words = try l.matchers(arena.allocator(), q);
        const n = l.paths.items.len;
        const t = l.tracks.slice();
        try l.listTraits(t);
        const rank = l.rank.items;
        l.view.clearRetainingCapacity();
        l.view_num.clearRetainingCapacity();
        const room = @max(l.by_path.items.len, if (scope) |s| s.ids.len else 0);
        try l.view.ensureTotalCapacity(gpa, room);
        if (scope != null) try l.view_num.ensureTotalCapacity(gpa, room);
        // Each shown member's number in the scope; twice in it, its first.
        var place: std.AutoHashMapUnmanaged(u32, u32) = .empty;
        if (scope) |s| for (s.ids, 1..) |id, j| {
            if (id >= n or rank[id] == none) continue;
            const gop = try place.getOrPut(arena.allocator(), id);
            if (!gop.found_existing) gop.value_ptr.* = @intCast(j);
        };
        if (scope != null and sort == .i) {
            const ids = scope.?.ids;
            for (0..ids.len) |j| {
                const at = if (desc) ids.len - 1 - j else j;
                const id = ids[at];
                if (id >= n or rank[id] == none) continue;
                for (words) |*w| {
                    if (!w.matches(l, t, id)) break;
                } else {
                    l.view.appendAssumeCapacity(id);
                    l.view_num.appendAssumeCapacity(@intCast(at + 1));
                }
            }
        } else {
            const order: []const u32 = switch (sort) {
                .i => l.by_path.items,
                .name => l.by_name.items,
                else => &.{},
            };
            const keys: []const u64 = if (order.len == 0 and l.by_path.items.len > 0) try l.sortedBy(sort) else &.{};
            const count = @max(order.len, keys.len);
            for (0..count) |j| {
                const at = if (desc) count - 1 - j else j;
                const id = if (order.len > 0) order[at] else l.by_path.items[@as(u32, @truncate(keys[at]))];
                if (id >= n) continue;
                const num: u32 = if (scope != null) (place.get(id) orelse continue) else 0;
                for (words) |*w| {
                    if (!w.matches(l, t, id)) break;
                } else {
                    l.view.appendAssumeCapacity(id);
                    if (scope != null) l.view_num.appendAssumeCapacity(num);
                }
            }
        }
        l.view_q.clearRetainingCapacity();
        try l.view_q.appendSlice(gpa, q);
        l.view_sort = sort;
        l.view_desc = desc;
        l.view_gen = gen;
        l.view_scope = skey;
        l.view_count.store(@intCast(l.view.items.len), .monotonic);
        l.placeCursor();
    }

    const Matcher = struct {
        /// Tracks whose path has the word; null for a quoted word.
        paths: ?std.DynamicBitSetUnmanaged,
        /// Styles whose name has (or, quoted, is) the word.
        styles: std.DynamicBitSetUnmanaged,
        key: u8,
        /// A word such as `bpm:120-126`: that alone (`only`).
        only: ?Only = null,

        fn matches(m: *const Matcher, l: *Library, t: std.MultiArrayList(Track).Slice, id: u32) bool {
            if (m.only) |o| return o.matches(l, t, id);
            if (m.paths) |p| if (p.isSet(id)) return true;
            if (m.key != no_key and t.items(.key)[id] == m.key) return true;
            for (t.items(.styles)[id], t.items(.scores)[id]) |s, sc| {
                if (s != no_style and sc >= min_score and s < m.styles.bit_length and m.styles.isSet(s)) return true;
            }
            return false;
        }
    };

    /// `bpm:120-126` (one tempo: within 3%), `key:8a` (`8a~`: and those
    /// that mix with it), `mood:happy|sad|aggressive|relaxed|party|dark|
    /// bright|vocal|inst`, `energy:5-7`, `beats:steady|drifts|4/4|3/4`,
    /// `kbps:0-128` (one bitrate: within 5%; lossless above any;
    /// `kbps:lossless` only those), `year:1990-1999` (`year:1990-`: and
    /// after).
    const Only = union(enum) {
        bpm: [2]f32,
        year: [2]f32,
        kbps: [2]f32,
        key: u8,
        mixes: u8,
        mood: u3,
        tone: u2,
        voice: u2,
        energy: [2]u8,
        steady: bool,
        meter: u8,

        fn parse(w: []const u8) ?Only {
            const c = std.mem.indexOfScalar(u8, w, ':') orelse return null;
            const k = w[0..c];
            const v = w[c + 1 ..];
            if (std.mem.eql(u8, k, "bpm")) {
                const r = range(v) orelse return null;
                return .{ .bpm = if (r[0] == r[1]) .{ r[0] * 0.97, r[0] * 1.03 } else r };
            }
            if (std.mem.eql(u8, k, "kbps")) {
                const inf = std.math.inf(f32);
                if (std.mem.eql(u8, v, "lossless")) return .{ .kbps = .{ inf, inf } };
                const r = range(v) orelse return null;
                return .{ .kbps = if (r[0] == r[1]) .{ r[0] * 0.95, r[0] * 1.05 } else r };
            }
            if (std.mem.eql(u8, k, "year")) return .{ .year = range(v) orelse return null };
            if (std.mem.eql(u8, k, "energy")) {
                const r = range(v) orelse return null;
                return .{ .energy = .{ @intFromFloat(std.math.clamp(r[0], 0, 10)), @intFromFloat(std.math.clamp(r[1], 0, 10)) } };
            }
            if (std.mem.eql(u8, k, "key")) {
                const mix = std.mem.endsWith(u8, v, "~");
                const code = camelotCode(if (mix) v[0 .. v.len - 1] else v);
                if (code == no_key) return null;
                return if (mix) .{ .mixes = code } else .{ .key = code };
            }
            if (std.mem.eql(u8, k, "mood")) {
                for (mood_feels, 1..) |f, j| if (std.mem.eql(u8, v, @tagName(f))) return .{ .mood = @intCast(j) };
                if (std.mem.eql(u8, v, "dark")) return .{ .tone = 1 };
                if (std.mem.eql(u8, v, "bright")) return .{ .tone = 2 };
                if (std.mem.eql(u8, v, "inst")) return .{ .voice = 1 };
                if (std.mem.eql(u8, v, "vocal")) return .{ .voice = 2 };
                return null;
            }
            if (std.mem.eql(u8, k, "beats")) {
                if (std.mem.eql(u8, v, "steady")) return .{ .steady = true };
                if (std.mem.eql(u8, v, "drifts")) return .{ .steady = false };
                if (v.len == 3 and v[1] == '/' and v[2] == '4' and (v[0] == '3' or v[0] == '4')) return .{ .meter = v[0] - '0' };
                return null;
            }
            return null;
        }

        /// "a-b", "a" or "a-" (no top).
        fn range(v: []const u8) ?[2]f32 {
            const d = std.mem.indexOfScalarPos(u8, v, 1, '-');
            const a = std.fmt.parseFloat(f32, if (d) |x| v[0..x] else v) catch return null;
            const b = if (d) |x| (if (x + 1 == v.len) std.math.inf(f32) else std.fmt.parseFloat(f32, v[x + 1 ..]) catch return null) else a;
            return .{ @min(a, b), @max(a, b) };
        }

        fn matches(o: Only, l: *Library, t: std.MultiArrayList(Track).Slice, id: u32) bool {
            const tr = &l.traits;
            const m: Mood = if (id < tr.mood.items.len) tr.mood.items[id] else .{};
            const beat = t.items(.beat)[id];
            const beaten = beat != 0 and beat != beat_none;
            return switch (o) {
                .bpm => |r| l.flagsOf(id) & Flag.analysed != 0 and l.shownBpm(t.items(.bpm)[id]) >= r[0] and l.shownBpm(t.items(.bpm)[id]) <= r[1],
                .kbps => |r| blk: {
                    const v = t.items(.kbps)[id];
                    if (v == 0 or v == kbps_unknown) break :blk false;
                    const x: f32 = if (v == kbps_lossless) std.math.inf(f32) else @floatFromInt(v);
                    break :blk x >= r[0] and x <= r[1];
                },
                .year => |r| blk: {
                    const y: f32 = @floatFromInt(t.items(.year)[id]);
                    break :blk y > 0 and y >= r[0] and y <= r[1];
                },
                .key => |k| t.items(.key)[id] == k,
                .mixes => |k| keysMix(t.items(.key)[id], k),
                .mood => |x| m.mood == x,
                .tone => |x| m.tone == x,
                .voice => |x| m.voice == x,
                .energy => |r| blk: {
                    const lv: u8 = if (id < tr.level.items.len) tr.level.items[id] else 0;
                    break :blk lv != 0 and lv >= r[0] and lv <= r[1];
                },
                .steady => |s| beaten and (beat & beat_steady != 0) == s,
                .meter => |n| beaten and beat & ~beat_steady == n,
            };
        }
    };

    fn matchers(l: *Library, a: Allocator, q: []const u8) ![]Matcher {
        var out: std.ArrayList(Matcher) = .empty;
        var i: usize = 0;
        while (i < q.len) {
            while (i < q.len and std.ascii.isWhitespace(q[i])) i += 1;
            if (i == q.len) break;
            const quoted = q[i] == '"';
            const from = i + @intFromBool(quoted);
            var end = from;
            while (end < q.len and (if (quoted) q[end] != '"' else !std.ascii.isWhitespace(q[end]))) end += 1;
            i = if (quoted and end < q.len) end + 1 else end;
            var w: std.ArrayList(u8) = .empty;
            try fold(a, &w, std.mem.trim(u8, q[from..end], " "));
            if (w.items.len == 0) continue;
            if (!quoted) if (Only.parse(w.items)) |o| {
                try out.append(a, .{ .paths = null, .styles = try .initEmpty(a, 0), .key = no_key, .only = o });
                continue;
            };
            var m: Matcher = .{ .paths = null, .styles = try .initEmpty(a, l.labels.items.len), .key = if (quoted) no_key else camelotCode(w.items) };
            for (l.labels.items, 0..) |label, s| {
                var sn: std.ArrayList(u8) = .empty;
                try fold(a, &sn, styleName(label));
                const hit = if (quoted) std.mem.eql(u8, sn.items, w.items) else contains(sn.items, w.items);
                if (hit) m.styles.set(s);
            }
            if (!quoted) m.paths = try l.pathsWith(a, w.items);
            try out.append(a, m);
        }
        return out.items;
    }

    /// The tracks whose folded path or tags have `w`: one pass over each.
    fn pathsWith(l: *Library, a: Allocator, w: []const u8) !std.DynamicBitSetUnmanaged {
        const n = l.paths.items.len;
        var set: std.DynamicBitSetUnmanaged = try .initEmpty(a, n);
        findAll(&set, l.folded.items, l.fold_at.items[0 .. n + 1], w);
        if (l.tag_at.items.len == n + 1) findAll(&set, l.tag_folded.items, l.tag_at.items, w);
        return set;
    }

    fn findAll(set: *std.DynamicBitSetUnmanaged, hay: []const u8, at: []const u32, w: []const u8) void {
        var pos: usize = 0;
        while (findFrom(hay, pos, w)) |hit| {
            const id = std.sort.upperBound(u32, at, @as(u32, @intCast(hit)), orderU32) - 1;
            set.set(id);
            pos = at[id + 1];
        }
    }

    /// Under `query_lock` and `lock` shared: `tag_folded` for the tags now.
    fn foldTags(l: *Library) !void {
        const gen = l.tags_gen.load(.monotonic);
        if (l.tag_fold_gen == gen and l.tag_at.items.len == l.paths.items.len + 1) return;
        const gpa = l.gpa;
        l.tag_folded.clearRetainingCapacity();
        l.tag_at.clearRetainingCapacity();
        try l.tag_at.append(gpa, 0);
        for (l.tracks.items(.tags)) |t| {
            const from = l.tag_folded.items.len;
            try fold(gpa, &l.tag_folded, t);
            for (l.tag_folded.items[from..]) |*c| if (c.* == tag_sep) {
                c.* = '\n';
            };
            try l.tag_folded.append(gpa, '\n');
            try l.tag_at.append(gpa, @intCast(l.tag_folded.items.len));
        }
        l.tag_fold_gen = gen;
    }

    fn orderU32(key: u32, item: u32) std.math.Order {
        return std.math.order(key, item);
    }

    /// Where `w` is in `hay` from `pos`: anchored on its first byte, which
    /// memchr finds fast, or Boyer-Moore-Horspool for longer words.
    fn findFrom(hay: []const u8, pos: usize, w: []const u8) ?usize {
        if (w.len > 4) return std.mem.indexOfPos(u8, hay, pos, w);
        var i = pos;
        while (i + w.len <= hay.len) {
            i = std.mem.indexOfScalarPos(u8, hay, i, w[0]) orelse return null;
            if (i + w.len > hay.len) return null;
            if (std.mem.eql(u8, hay[i + 1 ..][0 .. w.len - 1], w[1..])) return i;
            i += 1;
        }
        return null;
    }

    fn contains(hay: []const u8, w: []const u8) bool {
        return std.mem.indexOf(u8, hay, w) != null;
    }

    /// "Electronic---Deep House" → "Deep House".
    fn styleName(label: []const u8) []const u8 {
        return if (std.mem.indexOf(u8, label, "---")) |i| label[i + 3 ..] else label;
    }

    /// The orders by path and by name, after tracks came or went.
    fn orders(l: *Library) !void {
        const shape = l.shape.load(.acquire);
        if (l.orders_shape == shape) return;
        const gpa = l.gpa;
        const n = l.paths.items.len;
        const flags = l.tracks.items(.flags);
        l.by_path.clearRetainingCapacity();
        for (0..n) |i| if (flags[i] & Flag.hidden == 0) try l.by_path.append(gpa, @intCast(i));
        std.mem.sort(u32, l.by_path.items, @as(*const Library, l), lessPath);
        try l.rank.resize(gpa, n);
        @memset(l.rank.items, none);
        for (l.by_path.items, 0..) |id, r| l.rank.items[id] = @intCast(r);
        try l.by_name.resize(gpa, l.by_path.items.len);
        @memcpy(l.by_name.items, l.by_path.items);
        std.mem.sort(u32, l.by_name.items, @as(*const Library, l), lessName);
        l.orders_shape = shape;
    }

    fn foldedOf(l: *const Library, id: u32) []const u8 {
        return l.folded.items[l.fold_at.items[id] .. l.fold_at.items[id + 1] - 1];
    }

    fn lessPath(l: *const Library, a: u32, b: u32) bool {
        return switch (std.mem.order(u8, l.foldedOf(a), l.foldedOf(b))) {
            .lt => true,
            .gt => false,
            .eq => a < b,
        };
    }

    fn lessName(l: *const Library, a: u32, b: u32) bool {
        return switch (std.mem.order(u8, baseName(l.foldedOf(a)), baseName(l.foldedOf(b)))) {
            .lt => true,
            .gt => false,
            .eq => l.rank.items[a] < l.rank.items[b],
        };
    }

    /// Sort keys (key << 32 | rank) of the shown tracks by bpm, key or
    /// style, sorted; made again when anything changed.
    fn sortedBy(l: *Library, sort: Sort) ![]const u64 {
        const s = &l.sorted[@intFromEnum(sort) - @intFromEnum(Sort.bpm)];
        const gen = l.gen.load(.acquire);
        if (s.gen == gen and s.shape == l.orders_shape) return s.keys.items;
        const t = l.tracks.slice();
        // Styles by name, for sorting by the first one.
        var style_rank: []u32 = &.{};
        defer l.gpa.free(style_rank);
        if (sort == .style) {
            const ids = try l.gpa.alloc(u16, l.labels.items.len);
            defer l.gpa.free(ids);
            for (ids, 0..) |*x, j| x.* = @intCast(j);
            std.mem.sort(u16, ids, @as(*const Library, l), lessStyle);
            style_rank = try l.gpa.alloc(u32, ids.len);
            for (ids, 0..) |x, r| style_rank[x] = @intCast(r);
        }
        try s.keys.resize(l.gpa, l.by_path.items.len);
        for (s.keys.items, l.by_path.items, 0..) |*k, id, r| {
            const f = @atomicLoad(u16, &t.items(.flags)[id], .acquire);
            const v: u32 = switch (sort) {
                .bpm => if (f & Flag.analysed != 0 and t.items(.bpm)[id] > 0) @intFromFloat(@round(l.shownBpm(t.items(.bpm)[id]) * 100)) else none,
                .key => t.items(.key)[id],
                .style => blk: {
                    const st = t.items(.styles)[id];
                    break :blk if (st[0] != no_style and t.items(.scores)[id][0] >= min_score) style_rank[st[0]] else none;
                },
                else => unreachable,
            };
            k.* = @as(u64, v) << 32 | r;
        }
        std.mem.sort(u64, s.keys.items, {}, std.sort.asc(u64));
        s.gen = gen;
        s.shape = l.orders_shape;
        return s.keys.items;
    }

    fn lessStyle(l: *const Library, a: u16, b: u16) bool {
        return std.ascii.lessThanIgnoreCase(styleName(l.labels.items[a]), styleName(l.labels.items[b]));
    }

    /// Where the cursor is in the view.
    fn placeCursor(l: *Library) void {
        const c = l.cursor.load(.monotonic);
        const at = if (c == none) null else std.mem.indexOfScalar(u32, l.view.items, c);
        l.cursor_row.store(if (at) |r| @intCast(r) else none, .monotonic);
    }

    /// The knobs walk `ids`, the journey's picks a page shows.
    pub fn setWalk(l: *Library, ids: []const u32) !void {
        l.query_lock.lockUncancelable(l.io);
        defer l.query_lock.unlock(l.io);
        l.walk.clearRetainingCapacity();
        try l.walk.appendSlice(l.gpa, ids);
        l.walking = true;
    }

    /// The knobs walk the view again.
    pub fn stopWalk(l: *Library) void {
        l.query_lock.lockUncancelable(l.io);
        defer l.query_lock.unlock(l.io);
        l.walking = false;
    }

    /// Moves the cursor `by` rows of the view, or of the journey's picks
    /// (`setWalk`); off them, to the first.
    pub fn browse(l: *Library, by: i32) ?u32 {
        l.query_lock.lockUncancelable(l.io);
        defer l.query_lock.unlock(l.io);
        if (l.walking) {
            const v = l.walk.items;
            if (v.len == 0) return null;
            const at = if (std.mem.indexOfScalar(u32, v, l.cursor.load(.monotonic))) |r| step(r, by, v.len) else 0;
            l.cursor.store(v[at], .monotonic);
            l.placeCursor();
            return v[at];
        }
        if (l.view_gen == 0) l.queryLocked("", .i, false, null) catch return null;
        const v = l.view.items;
        if (v.len == 0) return null;
        const r = l.cursor_row.load(.monotonic);
        const at: usize = if (r == none or r >= v.len or v[r] != l.cursor.load(.monotonic)) 0 else step(r, by, v.len);
        l.cursor.store(v[at], .monotonic);
        l.cursor_row.store(@intCast(at), .monotonic);
        return v[at];
    }

    pub fn pick(l: *Library, id: u32) void {
        l.query_lock.lockUncancelable(l.io);
        defer l.query_lock.unlock(l.io);
        l.cursor.store(id, .monotonic);
        l.placeCursor();
    }

    pub fn viewLen(l: *Library) usize {
        l.query_lock.lockUncancelable(l.io);
        defer l.query_lock.unlock(l.io);
        return l.view.items.len;
    }

    fn step(at: usize, by: i32, n: usize) usize {
        return @intCast(std.math.clamp(@as(i64, @intCast(at)) + by, 0, @as(i64, @intCast(n)) - 1));
    }

    /// Rows `from` to `from + n` of the view `q` (see `queryIn`), as JSON:
    /// {"count", "from", "rows": [[id, number, name, bpm, camelot, key, styles,
    /// mood, tone, reach (`Reach`)], …],
    /// "decks": [the row of each of `decks`, or null]}; number in the scope
    /// if any, else in the library; bpm null until analysed, 0 if it could
    /// not be. Those not known yet are analysed and classified first.
    pub fn window(l: *Library, w: *Io.Writer, q: []const u8, sort: Sort, desc: bool, scope: ?Scope, from: usize, n: usize, decks: []const u32) !void {
        l.query_lock.lockUncancelable(l.io);
        defer l.query_lock.unlock(l.io);
        try l.queryLocked(q, sort, desc, scope);
        const v = l.view.items;
        const lo = @min(from, v.len);
        const hi = @min(from +| n, v.len);
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        try l.listTraits(l.tracks.slice());
        l.want(v[lo..hi]);
        try w.print("{{\"count\":{d},\"from\":{d},\"rows\":[", .{ v.len, lo });
        const nums = l.view_num.items;
        for (v[lo..hi], lo..) |id, j| {
            if (j > lo) try w.writeByte(',');
            try l.writeRow(w, id, if (nums.len == v.len) nums[j] else null);
        }
        try w.writeAll("],\"decks\":[");
        for (decks, 0..) |id, j| {
            if (j > 0) try w.writeByte(',');
            if (id < l.paths.items.len) try l.writeRow(w, id, null) else try w.writeAll("null");
        }
        try w.writeAll("]}");
    }

    /// Numbered `num`, else by its place in the library. Needs `orders` done.
    fn writeRow(l: *Library, w: *Io.Writer, id: u32, num: ?u32) !void {
        const t = l.tracks.slice();
        const f = @atomicLoad(u16, &t.items(.flags)[id], .acquire);
        var js: std.json.Stringify = .{ .writer = w };
        try js.beginArray();
        try js.write(id);
        const r = if (id < l.rank.items.len) l.rank.items[id] else none;
        try js.write(num orelse if (r == none) null else r + 1);
        try js.write(baseName(l.paths.items[id]));
        if (f & Flag.analysed == 0) try js.write(null) else try js.print("{d:.1}", .{l.shownBpm(t.items(.bpm)[id])});
        const k = t.items(.key)[id];
        try js.write(camelotName(k));
        try js.write(keyName(k));
        var buf: [512]u8 = undefined;
        try js.write(l.styleText(&buf, id));
        const m = if (id < l.traits.mood.items.len) l.traits.mood.items[id] else Mood{};
        try js.write(moodName(m));
        try js.write(toneName(m));
        try js.write(@intFromEnum(l.reachOf(id)));
        try js.endArray();
    }

    /// Track `id`'s styles as "Family---Style:score;…".
    fn styleText(l: *Library, buf: []u8, id: u32) []const u8 {
        const t = l.tracks.slice();
        var sw: Io.Writer = .fixed(buf);
        for (t.items(.styles)[id], t.items(.scores)[id], 0..) |s, sc, j| {
            if (s == no_style) break;
            if (j > 0) sw.writeByte(';') catch break;
            sw.print("{s}:{d:.3}", .{ l.labels.items[s], @as(f32, @floatFromInt(sc)) / 250 }) catch break;
        }
        return sw.buffered();
    }

    // ── sounds like ─────────────────────────────────────

    /// Up to `n` tracks that sound most like `ref` and mix with it at `bpm`
    /// (within 8%, half and double time too) in `key` (Camelot neighbours),
    /// `not` aside, best first, as JSON rows [id, name, bpm, camelot, likeness,
    /// styles]:
    /// the cosine of their embeddings, each dimension standardized over the
    /// library. Empty until `ref` is embedded.
    pub fn alike(l: *Library, w: *Io.Writer, ref: u32, bpm: f32, key: u8, not: u32, n: usize, on: Aspects) !void {
        const io = l.io;
        l.emb_lock.lockUncancelable(io);
        defer l.emb_lock.unlock(io);
        l.lock.lockSharedUncancelable(io);
        defer l.lock.unlockShared(io);
        const kept = try l.gpa.alloc(Cand, @max(n, keep));
        defer l.gpa.free(kept);
        var best: []const Cand = &.{};
        if (ref < l.paths.items.len and bpm > 0) {
            const embedded = l.flagsOf(ref) & Flag.embedded != 0 and l.stats != null and l.stats.?.count > 1;
            if (embedded) try l.mapEmbeddings();
            defer if (embedded) l.unmapEmbeddings();
            const sound = on.contains(.sound) and embedded and (@as(usize, ref) + 1) * record <= l.emb_map.len;
            var rest = on;
            rest.remove(.sound);
            rest.remove(.key);
            if (on.contains(.sound) and rest.count() == 0) {
                if (sound) best = l.rankAlike(kept, ref, bpm, key, not, on.contains(.key));
            } else best = try l.rankBy(kept, ref, bpm, key, not, on, sound);
        }
        try w.writeByte('[');
        const t = l.tracks.slice();
        for (best[0..@min(n, best.len)], 0..) |p, j| {
            if (j > 0) try w.writeByte(',');
            var js: std.json.Stringify = .{ .writer = w };
            try js.beginArray();
            try js.write(p.id);
            try js.write(baseName(l.paths.items[p.id]));
            try js.print("{d:.1}", .{l.shownBpm(t.items(.bpm)[p.id])});
            try js.write(camelotName(t.items(.key)[p.id]));
            try js.print("{d:.3}", .{p.score});
            var buf: [512]u8 = undefined;
            try js.write(l.styleText(&buf, p.id));
            try js.endArray();
        }
        try w.writeByte(']');
    }

    const V = @Vector(16, f32);

    /// The sounds rank them all, the full cosine the `kept.len` best; best
    /// first.
    fn rankAlike(l: *Library, kept: []Cand, ref: u32, bpm: f32, key: u8, not: u32, mix: bool) []Cand {
        var lk: Likeness = undefined;
        lk.init(l.stats.?, l.embedding(ref));
        const near = Near.init(l, ref);
        const t = l.tracks.slice();
        var best: Best = .{ .items = kept };
        const map_n = l.emb_map.len / record;
        for (0..l.paths.items.len) |i| {
            const id: u32 = @intCast(i);
            if (id == ref or id == not or id >= map_n) continue;
            const f = @atomicLoad(u16, &t.items(.flags)[id], .acquire);
            if (f & (Flag.embedded | Flag.analysed | Flag.hidden) != Flag.embedded | Flag.analysed) continue;
            const b = t.items(.bpm)[id];
            if (b <= 0 or @abs(bpmOff(b, bpm)) > 0.08 or (mix and !keysMix(t.items(.key)[id], key))) continue;
            const sim = if (near) |*nr| nr.of(l, id) orelse lk.of(l.embedding(id)) else lk.of(l.embedding(id));
            best.offer(.{ .id = id, .score = sim, .embedded = true });
        }
        for (best.items[0..best.n]) |*c| c.score = lk.of(l.embedding(c.id));
        return best.sorted();
    }

    /// Track `id` in full, as JSON {id, name, title, artist, album, year,
    /// label, bpm, ends: [start, end] (null: unknown), camelot, key, energy
    /// 1-10 (0: unknown), styles: [[label, score], …], feels: {voice, bright,
    /// dance, happy, sad, aggressive, relaxed, party: probability} (null:
    /// unknown), mood, tone, vocal (null: unknown), meter (null: unknown),
    /// steady, tempo: its tempo through the track (`tempoCurve`, null: no
    /// beats), drift}; null for no such track.
    pub fn info(l: *Library, w: *Io.Writer, id: u32) !void {
        const io = l.io;
        const gpa = l.gpa;
        const audio_id, const beat_bpm = blk: {
            l.lock.lockSharedUncancelable(io);
            defer l.lock.unlockShared(io);
            if (id >= l.paths.items.len) return w.writeAll("null");
            const t = l.tracks.slice();
            break :blk .{ if (l.flagsOf(id) & Flag.beaten != 0) t.items(.audio)[id] else 0, t.items(.bpm)[id] };
        };
        // Its beats read with no lock held.
        var curve: [curve_n]f32 = undefined;
        var drift: ?f32 = null;
        if (l.beats_dir) |bd| if (audio_id != 0) {
            var dir = Io.Dir.cwd().openDir(io, bd, .{}) catch null;
            defer if (dir) |*d| d.close(io);
            var buf: [32]u8 = undefined;
            const file = std.fmt.bufPrint(&buf, "{x:0>16}.beats", .{audio_id}) catch unreachable;
            if (dir) |d| if (seyir.netbeats.read(gpa, io, d, file) catch null) |nb| {
                defer nb.deinit(gpa);
                // The beats as a deck has them: a steady track's on its grid.
                if (nb.beats.len > 0) {
                    var a = seyir.track.unanalysed(44100, @floatCast(nb.beats[nb.beats.len - 1] + 1));
                    defer a.deinit(gpa);
                    a.useBeats(gpa, nb) catch {};
                    drift = try tempoCurve(gpa, a.beats, if (a.bpm > 0) a.bpm else beat_bpm, &curve);
                }
            };
        };
        l.emb_lock.lockUncancelable(io);
        defer l.emb_lock.unlock(io);
        l.lock.lockSharedUncancelable(io);
        defer l.lock.unlockShared(io);
        const t = l.tracks.slice();
        const jc = try l.journeyCache(t, false);
        var js: std.json.Stringify = .{ .writer = w };
        try js.beginObject();
        try js.objectField("id");
        try js.write(id);
        try js.objectField("name");
        try js.write(baseName(l.paths.items[id]));
        for ([_][]const u8{ "title", "artist", "album", "label" }, 0..) |f, k| {
            try js.objectField(f);
            try js.write(tag(t, id, k));
        }
        try js.objectField("year");
        try js.write(t.items(.year)[id]);
        try js.objectField("kbps");
        switch (t.items(.kbps)[id]) {
            0, kbps_unknown => try js.write(null),
            kbps_lossless => try js.write("lossless"),
            else => |v| try js.write(v),
        }
        try js.objectField("bpm");
        const bpm = t.items(.bpm)[id];
        // The ends and the curve move with the tempo shown.
        const by: f32 = if (bpm > 0) l.shownBpm(bpm) / bpm else 1;
        if (l.flagsOf(id) & Flag.analysed == 0 or bpm <= 0) try js.write(null) else try js.print("{d:.1}", .{bpm * by});
        try js.objectField("ends");
        const e = t.items(.ends)[id];
        if (e[0] > 0) try js.print("[{d:.1},{d:.1}]", .{ e[0] * by, e[1] * by }) else try js.write(null);
        try js.objectField("camelot");
        try js.write(camelotName(t.items(.key)[id]));
        try js.objectField("key");
        try js.write(keyName(t.items(.key)[id]));
        try js.objectField("energy");
        try js.write(level(jc.index.items, jc.index.items[id]));
        try js.objectField("styles");
        try js.beginArray();
        for (t.items(.styles)[id], t.items(.scores)[id]) |s, sc| if (s != no_style) {
            try js.beginArray();
            try js.write(l.labels.items[s]);
            try js.print("{d:.3}", .{@as(f32, @floatFromInt(sc)) / 250});
            try js.endArray();
        };
        try js.endArray();
        try js.objectField("feels");
        const fv = t.items(.feels)[id];
        if (fv[0] == no_feel) try js.write(null) else {
            try js.beginObject();
            for (fv, 0..) |v, f| {
                try js.objectField(@tagName(@as(Feel, @enumFromInt(f))));
                try js.print("{d:.3}", .{@as(f32, @floatFromInt(v)) / 250});
            }
            try js.endObject();
        }
        // The share of the tracks known below it, each feel: what its mood is read from.
        try js.objectField("ranks");
        if (fv[0] == no_feel) try js.write(null) else {
            var below: [fv.len]f32 = @splat(0);
            var known: f32 = 0;
            for (t.items(.feels)) |o| if (o[0] != no_feel) {
                known += 1;
                for (&below, o, fv) |*b, x, y| b.* += if (x < y) 1 else if (x == y) 0.5 else 0;
            };
            try js.beginObject();
            for (below, 0..) |b, f| {
                try js.objectField(@tagName(@as(Feel, @enumFromInt(f))));
                try js.print("{d:.3}", .{b / known});
            }
            try js.endObject();
        }
        const m = moodOf(&jc.fz, t, id);
        try js.objectField("mood");
        try js.write(moodName(m));
        try js.objectField("tone");
        try js.write(toneName(m));
        try js.objectField("vocal");
        if (m.voice == 0) try js.write(null) else try js.write(m.voice == 2);
        const beat = t.items(.beat)[id];
        const beaten = beat != 0 and beat != beat_none;
        try js.objectField("meter");
        if (beaten) try js.write(beat & ~beat_steady) else try js.write(null);
        try js.objectField("steady");
        if (beaten) try js.write(beat & beat_steady != 0) else try js.write(null);
        try js.objectField("tempo");
        if (drift != null) {
            try js.beginArray();
            for (curve) |x| try js.print("{d:.1}", .{x * by});
            try js.endArray();
        } else try js.write(null);
        try js.objectField("drift");
        if (drift) |d| try js.print("{d:.4}", .{d}) else try js.write(null);
        try js.endObject();
    }

    /// What the picks can be like the track on: `sound` (its embedding),
    /// `bpm` (the closer the better), `key` (only those that mix, the same
    /// one first), `beats` (bars and grid), `style`, `mood` (seyir-moods'
    /// eight) and `energy`.
    pub const Aspect = enum { sound, bpm, key, beats, style, mood, energy };
    pub const Aspects = std.EnumSet(Aspect);

    /// `rankAlike` on more than the sound: each aspect of `on` scored 0-1
    /// for every track within 8% (that mixes, with `key`), standardized over
    /// them and summed; each pick's score is then its aspects' mean.
    /// `sound`: the embeddings are mapped and `ref` has one.
    fn rankBy(l: *Library, kept: []Cand, ref: u32, bpm: f32, key: u8, not: u32, on: Aspects, sound: bool) ![]Cand {
        const gpa = l.gpa;
        const t = l.tracks.slice();
        const jc = try l.journeyCache(t, true);
        var used: [7]Aspect = undefined;
        var k: usize = 0;
        var it = on.iterator();
        while (it.next()) |a| if (a != .sound or sound) {
            used[k] = a;
            k += 1;
        };
        if (k == 0) return kept[0..0];
        var lk: Likeness = undefined;
        if (sound) lk.init(l.stats.?, l.embedding(ref));
        const near = if (sound) Near.init(l, ref) else null;
        var zr: [feels_n]?f32 = undefined;
        for (&zr, 0..) |*z, f| z.* = jc.fz.z(t, ref, @enumFromInt(f));
        const map_n = l.emb_map.len / record;
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        var raw: std.ArrayList(f32) = .empty;
        defer raw.deinit(gpa);
        for (0..l.paths.items.len) |i| {
            const id: u32 = @intCast(i);
            if (id == ref or id == not) continue;
            const f = @atomicLoad(u16, &t.items(.flags)[id], .acquire);
            if (f & (Flag.analysed | Flag.hidden) != Flag.analysed) continue;
            if (sound and (f & Flag.embedded == 0 or id >= map_n)) continue;
            const b = t.items(.bpm)[id];
            if (b <= 0 or @abs(bpmOff(b, bpm)) > 0.08) continue;
            if (on.contains(.key) and !keysMix(t.items(.key)[id], key)) continue;
            try ids.append(gpa, id);
            for (used[0..k]) |a| try raw.append(gpa, switch (a) {
                .sound => if (near) |*nr| nr.of(l, id) orelse lk.of(l.embedding(id)) else lk.of(l.embedding(id)),
                else => l.aspectScore(t, jc, &zr, a, ref, id, bpm, key),
            });
        }
        if (ids.items.len == 0) return kept[0..0];
        var mu: [7]f32 = @splat(0);
        var inv: [7]f32 = @splat(0);
        for (0..k) |j| {
            var s: f64 = 0;
            var ss: f64 = 0;
            for (0..ids.items.len) |r| {
                const x = raw.items[r * k + j];
                s += x;
                ss += x * x;
            }
            const m = s / @as(f64, @floatFromInt(ids.items.len));
            const sd = @sqrt(@max(ss / @as(f64, @floatFromInt(ids.items.len)) - m * m, 0));
            mu[j] = @floatCast(m);
            inv[j] = if (sd > 1e-6) @floatCast(1 / sd) else 0;
        }
        var best: Best = .{ .items = kept };
        for (ids.items, 0..) |id, r| {
            var z: f32 = 0;
            for (0..k) |j| z += (raw.items[r * k + j] - mu[j]) * inv[j];
            best.offer(.{ .id = id, .score = z, .embedded = sound });
        }
        const top = best.sorted();
        // The sound again, exact, for those kept, and their order by it.
        if (sound) {
            for (top) |*c| {
                var z: f32 = 0;
                for (used[0..k], 0..) |a, j| {
                    const x = if (a == .sound) lk.of(l.embedding(c.id)) else l.aspectScore(t, jc, &zr, a, ref, c.id, bpm, key);
                    z += (x - mu[j]) * inv[j];
                }
                c.score = z;
            }
            std.mem.sort(Cand, top, {}, Cand.better);
        }
        // The score shown: the aspects' mean.
        for (top) |*c| {
            var s: f32 = 0;
            for (used[0..k]) |a| s += if (a == .sound) @max(lk.of(l.embedding(c.id)), 0) else l.aspectScore(t, jc, &zr, a, ref, c.id, bpm, key);
            c.score = s / @as(f32, @floatFromInt(k));
        }
        return top;
    }

    /// Track `id` like `ref` on `a`, 0-1 (0.5: not known for one of them).
    fn aspectScore(l: *Library, t: TrackSlice, jc: *const JourneyCache, zr: *const [feels_n]?f32, a: Aspect, ref: u32, id: u32, bpm: f32, key: u8) f32 {
        _ = l;
        return switch (a) {
            .sound => 0,
            .bpm => 1 - @min(@abs(bpmOff(t.items(.bpm)[id], bpm)) / 0.08, 1),
            .key => if (t.items(.key)[id] == key) 1 else if (keysMix(t.items(.key)[id], key)) 0.5 else 0,
            .beats => blk: {
                const x = t.items(.beat)[ref];
                const y = t.items(.beat)[id];
                if (x == 0 or x == beat_none or y == 0 or y == beat_none) break :blk 0.5;
                break :blk @as(f32, if (x & ~beat_steady == y & ~beat_steady) 0.5 else 0) + @as(f32, if (x & beat_steady == y & beat_steady) 0.5 else 0);
            },
            .style => blk: {
                var total: f32 = 0;
                var shared: f32 = 0;
                for (t.items(.styles)[ref], t.items(.scores)[ref]) |s, sc| {
                    if (s == no_style or sc < min_score) continue;
                    total += @floatFromInt(sc);
                    for (t.items(.styles)[id], t.items(.scores)[id]) |s2, sc2| if (s2 == s) {
                        shared += @floatFromInt(@min(sc, sc2));
                    };
                }
                break :blk if (total > 0) shared / total else 0.5;
            },
            .mood => blk: {
                var d: f32 = 0;
                var m: f32 = 0;
                for (zr, 0..) |z, f| if (z) |x| if (jc.fz.z(t, id, @enumFromInt(f))) |y| {
                    d += @abs(x - y);
                    m += 1;
                };
                break :blk if (m > 0) 1 - @min(d / m / 2, 1) else 0.5;
            },
            .energy => blk: {
                const lx = energyLevel(jc, ref);
                const ly = energyLevel(jc, id);
                break :blk if (lx == 0 or ly == 0) 0.5 else 1 - @as(f32, @floatFromInt(@max(lx, ly) - @min(lx, ly))) / 9;
            },
        };
    }

    /// 1-10 as `level`, from the ranks `journeyCache(…, true)` keeps; 0 unknown.
    fn energyLevel(jc: *const JourneyCache, id: u32) u8 {
        if (id >= jc.index.items.len or std.math.isNan(jc.index.items[id]) or jc.known == 0) return 0;
        return @intCast(@min(10, 1 + jc.below.items[id] * 10 / jc.known));
    }

    /// The cosine of an embedding with one track's, each dimension
    /// standardized over the library.
    fn LikenessOf(comptime n: usize) type {
        return struct {
            centre: [n]f32 align(64),
            scale: [n]f32 align(64),
            r: [n]f32 align(64),
            rr: f32,

            const Lk = @This();

            fn init(lk: *Lk, s: *const StatsOf(n), ref: []const f16) void {
                for (&lk.centre, &lk.scale, s.sum, s.sq) |*c, *k, a, b| {
                    const mu = a / s.count;
                    c.* = @floatCast(mu);
                    k.* = @floatCast(1 / @sqrt(@max(b / s.count - mu * mu, 1e-12)));
                }
                for (&lk.r, ref[0..n], lk.centre, lk.scale) |*x, e, c, k| x.* = (e - c) * k;
                lk.rr = 0;
                for (lk.r) |x| lk.rr += x * x;
            }

            /// Embedding `x`, standardized, of length 1.
            fn unit(lk: *const Lk, x: []const f16, out: *[n]f32) void {
                var nn: f32 = 0;
                for (out, x[0..n], lk.centre, lk.scale) |*o, e, c, k| {
                    o.* = (e - c) * k;
                    nn += o.* * o.*;
                }
                const inv = 1 / @sqrt(@max(nn, 1e-12));
                for (out) |*o| o.* *= inv;
            }

            fn of(lk: *const Lk, x: []const f16) f32 {
                var dot: V = @splat(0);
                var nn: V = @splat(0);
                var k: usize = 0;
                while (k < n) : (k += 16) {
                    const xv: V = @floatCast(@as(@Vector(16, f16), x[k..][0..16].*));
                    const z = (xv - @as(V, lk.centre[k..][0..16].*)) * @as(V, lk.scale[k..][0..16].*);
                    dot += z * @as(V, lk.r[k..][0..16].*);
                    nn += z * z;
                }
                return @reduce(.Add, dot) / @sqrt(@max(@reduce(.Add, nn) * lk.rr, 1e-12));
            }
        };
    }
    const Likeness = LikenessOf(embedding_size);

    /// A track's sound in 64 numbers: its embedding standardized as 3,077
    /// reference tracks' (DJ mixes', ~/Music) and put on their 64 main axes.
    /// Centred on the library's mean, its cosine ranks candidates nearly as
    /// `Likeness` does, from 36 times less memory.
    const sound_dims = 64;
    const Sound = [sound_dims]f16;
    const SV = @Vector(sound_dims, f32);

    /// sound64.bin: o (64 f32), then W (embedding_size × 64 f16); a sound is
    /// Wᵀx − o.
    const Basis = struct {
        w: [embedding_size][sound_dims]f32,
        o: [sound_dims]f32,

        fn make(gpa: Allocator) !*Basis {
            const raw = @embedFile("sound64.bin");
            comptime std.debug.assert(raw.len == 4 * sound_dims + 2 * sound_dims * embedding_size);
            const b = try gpa.create(Basis);
            for (&b.o, 0..) |*x, k| x.* = @bitCast(std.mem.readInt(u32, raw[4 * k ..][0..4], .little));
            const w = raw[4 * sound_dims ..];
            for (&b.w, 0..) |*row, i| for (row, 0..) |*x, k| {
                x.* = @as(f16, @bitCast(std.mem.readInt(u16, w[2 * (i * sound_dims + k) ..][0..2], .little)));
            };
            return b;
        }

        /// The sound of `e`, an embedding or a mean of them.
        fn of(b: *const Basis, comptime T: type, e: []const T) SV {
            var acc: SV = @splat(0);
            for (e, &b.w) |x, row| acc = @mulAdd(SV, @splat(@as(f32, @floatCast(x))), row, acc);
            return acc - @as(SV, b.o);
        }
    };

    /// The caller holds `emb_lock`, the stats summed.
    fn keepSound(l: *Library, id: u32, e: []const f16) void {
        if (id >= l.sounds.items.len) l.sounds.appendNTimes(l.gpa, @splat(0), id + 1 - l.sounds.items.len) catch return;
        l.sounds.items[id] = @as(@Vector(sound_dims, f16), @floatCast(l.basis.?.of(f16, e)));
    }

    /// The cosine of sounds with one track's, centred on the library's mean.
    const Near = struct {
        mean: SV,
        r: SV,
        rr: f32,

        /// Null if `ref` has no sound.
        fn init(l: *const Library, ref: u32) ?Near {
            if (ref >= l.sounds.items.len) return null;
            const s = l.stats.?;
            var c: [embedding_size]f32 = undefined;
            for (&c, s.sum) |*x, a| x.* = @floatCast(a / s.count);
            const mean = l.basis.?.of(f32, &c);
            const r = unpack(&l.sounds.items[ref]) - mean;
            return .{ .mean = mean, .r = r, .rr = @reduce(.Add, r * r) };
        }

        fn of(nr: *const Near, l: *const Library, id: u32) ?f32 {
            if (id >= l.sounds.items.len) return null;
            const z = unpack(&l.sounds.items[id]) - nr.mean;
            return @reduce(.Add, z * nr.r) / @sqrt(@max(@reduce(.Add, z * z) * nr.rr, 1e-12));
        }

        fn unpack(x: *const Sound) SV {
            return @floatCast(@as(@Vector(sound_dims, f16), x.*));
        }
    };

    /// The `items.len` best candidates offered (by score, then the lower
    /// id), the worst on top.
    const Best = struct {
        items: []Cand,
        n: usize = 0,

        fn worse(a: Cand, b: Cand) bool {
            return a.score < b.score or (a.score == b.score and a.id > b.id);
        }

        fn offer(h: *Best, c: Cand) void {
            var at: usize = undefined;
            if (h.n < h.items.len) {
                at = h.n;
                h.n += 1;
                while (at > 0 and worse(c, h.items[(at - 1) / 2])) : (at = (at - 1) / 2) h.items[at] = h.items[(at - 1) / 2];
            } else {
                if (h.n == 0 or !worse(h.items[0], c)) return;
                at = 0;
                while (true) {
                    var k = 2 * at + 1;
                    if (k >= h.n) break;
                    if (k + 1 < h.n and worse(h.items[k + 1], h.items[k])) k += 1;
                    if (!worse(h.items[k], c)) break;
                    h.items[at] = h.items[k];
                    at = k;
                }
            }
            h.items[at] = c;
        }

        /// Best first.
        fn sorted(h: *Best) []Cand {
            std.mem.sort(Cand, h.items[0..h.n], {}, Cand.better);
            return h.items[0..h.n];
        }
    };

    // ── journey ─────────────────────────────────────────

    /// Where the DJ wants the night to go from the track playing, and what
    /// the next one should also be.
    pub const Course = struct {
        go: Go = .hold,
        key: KeyMove = .any,
        vocals: Vocals = .any,
        fresh: Fresh = .any,
        tempo: Tempo = .any,
        /// Only tracks with this style among theirs (`styleId`).
        style: u16 = no_style,
        /// Tracks played (in a history) before: for `fresh`.
        played: []const u32 = &.{},
        /// Only these tracks.
        only: ?*const std.DynamicBitSetUnmanaged = null,
    };
    /// `peak`: towards the library's most energetic; `switch`: another style.
    pub const Go = enum { hold, lift, peak, ease, @"switch" };
    /// `mix`: a Camelot neighbour.
    pub const KeyMove = enum { any, mix };
    pub const Fresh = enum { any, new, known };
    pub const Vocals = enum { any, vocal, inst };
    /// `near`: within `near_bpm` of the track playing, half or double time too.
    pub const Tempo = enum { any, near };
    pub const near_bpm = 4;

    /// What DJs weigh going from one track to the next, in logits, fitted on
    /// 2,021 transitions of 151 real mixes (README, Journey): sound most,
    /// then style and tempo; the same energy and a compatible key next to
    /// nothing. Fitted on MAEST's sound and styles, kept for CLAP's.
    const Weights = struct { sound: f32, tempo: f32, style: f32 };
    const learned: Weights = .{ .sound = 6.4, .tempo = -14, .style = 2.5 };
    /// A track with no styles yet, as alike as two tracks in tempo usually are.
    const unknown_style: f32 = 0.3;
    /// On top, how hard an intent pushes the energy, the tempo it aims at
    /// (a fraction off) and the energy (standard deviations from the
    /// track's).
    const Aim = struct { energy: f32, off: f32, de: f32 };
    fn aimOf(go: Go) Aim {
        return switch (go) {
            .hold => .{ .energy = 0.5, .off = 0, .de = 0 },
            .lift => .{ .energy = 1.5, .off = 0.02, .de = 0.8 },
            .peak => .{ .energy = 2, .off = 0.02, .de = 0 },
            .ease => .{ .energy = 1.5, .off = -0.02, .de = -0.8 },
            .@"switch" => .{ .energy = 0.3, .off = 0, .de = 0 },
        };
    }

    /// Up to `n` tracks to go to from `ref` on `course`: within 12% of its
    /// tempo (half and double time too), not in `not`, each scored on how
    /// it sounds, its tempo, energy, style, key, vocals and freshness, as
    /// much as the course makes each count, and each unlike the ones before
    /// it. JSON {"root": row, "picks": [row, …]}; a row is [id, name, bpm,
    /// camelot, energy 1-10 (0: unknown), style, title, artist, year (0:
    /// unknown), label, vocals (null: unknown), "dark"/"bright"/"", its mood
    /// or "", the tempo it starts and ends at (null: unknown)]. Tempi are
    /// compared from where `ref` ends to where each starts.
    /// `picks`, when given, gets the picks' ids too.
    pub fn journey(l: *Library, w: *Io.Writer, ref: u32, course: Course, not: []const u32, n: usize, picks: ?*std.ArrayList(u32)) !void {
        return l.journeyTo(.{ .json = .{ .w = w, .ids = picks } }, ref, course, not, n);
    }

    /// `journey`'s picks, their ids.
    pub fn journeyIds(l: *Library, out: *std.ArrayList(u32), ref: u32, course: Course, not: []const u32, n: usize) !void {
        return l.journeyTo(.{ .ids = out }, ref, course, not, n);
    }

    const JourneyOut = union(enum) { json: struct { w: *Io.Writer, ids: ?*std.ArrayList(u32) }, ids: *std.ArrayList(u32) };

    fn journeyTo(l: *Library, out: JourneyOut, ref: u32, course: Course, not: []const u32, n: usize) !void {
        const io = l.io;
        const gpa = l.gpa;
        l.emb_lock.lockUncancelable(io);
        defer l.emb_lock.unlock(io);
        l.lock.lockSharedUncancelable(io);
        defer l.lock.unlockShared(io);
        if (ref >= l.paths.items.len) return switch (out) {
            .json => |x| x.w.writeAll("{\"root\":null,\"picks\":[]}"),
            .ids => {},
        };
        const t = l.tracks.slice();
        const count = l.paths.items.len;
        const jc = try l.journeyCache(t, course.go == .peak);
        var skip: std.DynamicBitSetUnmanaged = try .initEmpty(gpa, count);
        defer skip.deinit(gpa);
        for (not) |id| if (id < count) skip.set(id);
        var played: std.DynamicBitSetUnmanaged = try .initEmpty(gpa, count);
        defer played.deinit(gpa);
        for (course.played) |id| if (id < count) played.set(id);

        const lk = try gpa.create(Likeness);
        defer gpa.destroy(lk);
        var mapped = false;
        defer if (mapped) l.unmapEmbeddings();
        var likeable = false;
        if (l.flagsOf(ref) & Flag.embedded != 0 and l.stats != null and l.stats.?.count > 1) {
            try l.mapEmbeddings();
            mapped = true;
            if ((@as(usize, ref) + 1) * record <= l.emb_map.len) {
                lk.init(l.stats.?, l.embedding(ref));
                likeable = true;
            }
        }
        const map_n = if (likeable) l.emb_map.len / record else 0;
        const near: ?Near = if (likeable) Near.init(l, ref) else null;

        const sc: Scorer = .{ .t = t, .jc = jc, .course = course, .aim = aimOf(course.go), .ref = ref, .played = &played, .w = learned };
        // Mixed out where it ends, the next one in where it starts.
        const rbpm = tempoAt(t, ref, 1);
        const kept = try gpa.alloc(Cand, if (near != null or !likeable) @min(keep, count) else count);
        defer gpa.free(kept);
        var best: Best = .{ .items = kept };
        // The sounds rank them all; the full cosine scores the best again.
        if (l.flagsOf(ref) & Flag.analysed != 0 and rbpm > 0) for (0..count) |i| {
            const id: u32 = @intCast(i);
            if (id == ref or skip.isSet(id)) continue;
            const f = l.flagsOf(id);
            if (f & (Flag.analysed | Flag.hidden) != Flag.analysed) continue;
            if (t.items(.bpm)[id] <= 0) continue;
            if (course.style != no_style and !hasStyle(t.items(.styles)[id], t.items(.scores)[id], course.style)) continue;
            if (course.only) |o| if (id >= o.bit_length or !o.isSet(id)) continue;
            const off = bpmOff(tempoAt(t, id, 0), rbpm);
            if (@abs(off) > 0.12) continue;
            // 4 bpm itself is near: in f32, 120 against 124 comes out a hair over.
            if (course.tempo == .near and @abs(off) * rbpm > near_bpm + 0.01) continue;
            const embedded = f & Flag.embedded != 0 and id < map_n;
            const sim: f32 = if (!embedded) 0 else if (near) |*nr| nr.of(l, id) orelse lk.of(l.embedding(id)) else lk.of(l.embedding(id));
            best.offer(.{ .id = id, .score = sc.score(id, off, sim, false), .embedded = embedded });
        };
        for (best.items[0..best.n]) |*c| {
            const sim: f32 = if (c.embedded) lk.of(l.embedding(c.id)) else 0;
            c.score = sc.score(c.id, bpmOff(tempoAt(t, c.id, 0), rbpm), sim, true);
        }
        const ranked = best.sorted();
        const picks = try gpa.alloc(Cand, @min(n, ranked.len));
        defer gpa.free(picks);
        try l.diverse(lk, likeable, sc.w, ranked[0..@min(ranked.len, 64)], picks);

        const w = switch (out) {
            .json => |x| blk: {
                if (x.ids) |ids| for (picks) |c| try ids.append(gpa, c.id);
                break :blk x.w;
            },
            .ids => |ids| {
                for (picks) |c| try ids.append(gpa, c.id);
                return;
            },
        };
        try w.writeAll("{\"root\":");
        try l.journeyRow(w, t, jc, ref);
        try w.writeAll(",\"picks\":[");
        for (picks, 0..) |c, j| {
            if (j > 0) try w.writeByte(',');
            try l.journeyRow(w, t, jc, c.id);
        }
        try w.writeAll("]}");
    }

    // ── crates from words ───────────────────────────────

    /// A crate to make, part after part: each part's tracks those the
    /// search box finds, in an order to mix them in.
    pub const Plan = struct {
        parts: []const Part,
        key: KeyMove = .any,
        vocals: Vocals = .any,
        fresh: Fresh = .any,
        played: []const u32 = &.{},
        /// The first track; none: the first part's where its arc starts.
        start: ?u32 = null,
    };

    pub const Part = struct {
        /// Search words, all holding; dropped when they leave fewer tracks
        /// than `n`.
        query: []const u8 = "",
        /// Any of these styles (as the search box quotes one); none: any.
        styles: []const []const u8 = &.{},
        n: usize = 15,
        /// Spread evenly over the part: lift, hold, peak, ease warms up,
        /// peaks, then comes down.
        arc: []const Go = &.{.hold},
    };

    /// How a part went: how many tracks it had to pick from, whether its
    /// query was dropped for too few, how many it took.
    pub const PartOut = struct { pool: usize = 0, loose: bool = false, picks: usize = 0 };

    /// `p`'s tracks into `out`, none of `not`, each the journey's pick from
    /// the one before among its part's tracks; a part's first, when none
    /// of those is within 12% of the last, where its pool starts. A part
    /// ends early when that happens inside it. `got`: one a part.
    pub fn plan(l: *Library, out: *std.ArrayList(u32), p: Plan, not: []const u32, got: []PartOut) !void {
        const gpa = l.gpa;
        var arena: std.heap.ArenaAllocator = .init(gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var taken: std.DynamicBitSetUnmanaged = try .initEmpty(a, l.len());
        for (not) |id| if (id < taken.bit_length) taken.set(id);
        if (p.start) |s| if (s < taken.bit_length) {
            try out.append(gpa, s);
            taken.set(s);
        };
        for (p.parts, got) |part, *g| {
            var pool = try l.partPool(a, part.query, part.styles);
            if (part.query.len > 0 and pool.count() < part.n) {
                pool = try l.partPool(a, "", part.styles);
                g.loose = true;
            }
            var it = taken.iterator(.{});
            while (it.next()) |i| pool.unset(i);
            g.pool = pool.count();
            const arc: []const Go = if (part.arc.len == 0) &.{.hold} else part.arc;
            var course: Course = .{ .key = p.key, .vocals = p.vocals, .fresh = p.fresh, .played = p.played, .only = &pool };
            while (g.picks < part.n) {
                course.go = arc[g.picks * arc.len / part.n];
                const before = out.items.len;
                if (out.items.len > 0) try l.journeyIds(out, out.getLast(), course, &.{}, 1);
                if (out.items.len == before) {
                    if (g.picks > 0) break;
                    const first = (try l.opener(&pool, course.go)) orelse break;
                    try out.append(gpa, first);
                }
                taken.set(out.getLast());
                pool.unset(out.getLast());
                g.picks += 1;
            }
        }
    }

    /// The tracks matching `words` and any of `styles`.
    fn partPool(l: *Library, a: Allocator, words: []const u8, styles: []const []const u8) !std.DynamicBitSetUnmanaged {
        if (styles.len == 0) {
            var m = try l.matching(words);
            defer m.deinit(l.gpa);
            return m.clone(a);
        }
        var pool: std.DynamicBitSetUnmanaged = try .initEmpty(a, l.len());
        for (styles) |st| {
            var m = try l.matching(try std.fmt.allocPrint(a, "{s} \"{s}\"", .{ words, st }));
            defer m.deinit(l.gpa);
            pool.setUnion(m);
        }
        return pool;
    }

    /// JSON [row, …] for `ids`, rows as `journey`'s.
    pub fn rowsJson(l: *Library, w: *Io.Writer, ids: []const u32) !void {
        l.emb_lock.lockUncancelable(l.io);
        defer l.emb_lock.unlock(l.io);
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        const t = l.tracks.slice();
        const jc = try l.journeyCache(t, false);
        try w.writeByte('[');
        for (ids, 0..) |id, j| {
            if (j > 0) try w.writeByte(',');
            if (id < l.paths.items.len) try l.journeyRow(w, t, jc, id) else try w.writeAll("null");
        }
        try w.writeByte(']');
    }

    /// The styles the shown tracks have: their short names, folded and as
    /// shown, once each.
    pub fn styleWords(l: *Library, a: Allocator) ![]const [2][]const u8 {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        const t = l.tracks.slice();
        const had = try a.alloc(bool, l.labels.items.len);
        @memset(had, false);
        for (0..l.paths.items.len) |i| {
            const id: u32 = @intCast(i);
            if (l.flagsOf(id) & (Flag.analysed | Flag.hidden) != Flag.analysed) continue;
            for (t.items(.styles)[id], t.items(.scores)[id]) |st, k| {
                if (st != no_style and k >= min_score and st < had.len) had[st] = true;
            }
        }
        var out: std.ArrayList([2][]const u8) = .empty;
        for (l.labels.items, had) |label, h| if (h) {
            const shown = try a.dupe(u8, styleName(label));
            var f: std.ArrayList(u8) = .empty;
            try fold(a, &f, shown);
            for (out.items) |x| {
                if (std.mem.eql(u8, x[0], f.items)) break;
            } else try out.append(a, .{ f.items, shown });
        };
        return out.items;
    }

    /// The shown tracks matching every word of `q` as the search box reads them.
    fn matching(l: *Library, q: []const u8) !std.DynamicBitSetUnmanaged {
        l.query_lock.lockUncancelable(l.io);
        defer l.query_lock.unlock(l.io);
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        try l.orders();
        try l.foldTags();
        const t = l.tracks.slice();
        try l.listTraits(t);
        var arena: std.heap.ArenaAllocator = .init(l.gpa);
        defer arena.deinit();
        const words = try l.matchers(arena.allocator(), q);
        var set: std.DynamicBitSetUnmanaged = try .initEmpty(l.gpa, l.paths.items.len);
        for (0..l.paths.items.len) |i| {
            const id: u32 = @intCast(i);
            if (l.flagsOf(id) & Flag.hidden != 0) continue;
            for (words) |*m| {
                if (!m.matches(l, t, id)) break;
            } else set.set(id);
        }
        return set;
    }

    /// The pool's track to start from: at a tempo many of them are near (so
    /// the chain goes on), its energy low in the pool to lift or peak, high
    /// to ease, else middling.
    fn opener(l: *Library, pool: *const std.DynamicBitSetUnmanaged, go: Go) !?u32 {
        const gpa = l.gpa;
        l.emb_lock.lockUncancelable(l.io);
        defer l.emb_lock.unlock(l.io);
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        const t = l.tracks.slice();
        const jc = try l.journeyCache(t, false);
        const Seed = struct { id: u32, bpm: f32, energy: f32, near: u32 = 0, rank: f32 = 0.5 };
        var seeds: std.ArrayList(Seed) = .empty;
        defer seeds.deinit(gpa);
        var it = pool.iterator(.{});
        while (it.next()) |i| {
            const id: u32 = @intCast(i);
            if (l.flagsOf(id) & Flag.analysed == 0) continue;
            const b = tempoAt(t, id, 0);
            if (b <= 0) continue;
            try seeds.append(gpa, .{ .id = id, .bpm = l.shownBpm(b), .energy = jc.index.items[id] });
        }
        if (seeds.items.len == 0) return null;
        const s = seeds.items;
        std.mem.sort(Seed, s, {}, struct {
            fn less(_: void, a: Seed, b: Seed) bool {
                return a.bpm < b.bpm or (a.bpm == b.bpm and a.id < b.id);
            }
        }.less);
        // How many within 4%, both ways.
        var lo: usize = 0;
        var hi: usize = 0;
        var most: u32 = 1;
        for (s) |*x| {
            while (s[lo].bpm < x.bpm * 0.96) lo += 1;
            while (hi < s.len and s[hi].bpm <= x.bpm * 1.04) hi += 1;
            x.near = @intCast(hi - lo);
            most = @max(most, x.near);
        }
        // Each one's energy as a share of the pool's below it.
        var known: std.ArrayList(f32) = .empty;
        defer known.deinit(gpa);
        for (s) |x| if (!std.math.isNan(x.energy)) try known.append(gpa, x.energy);
        std.sort.pdq(f32, known.items, {}, std.sort.asc(f32));
        const nk: f32 = @floatFromInt(@max(known.items.len, 1));
        for (s) |*x| if (!std.math.isNan(x.energy)) {
            x.rank = @as(f32, @floatFromInt(std.sort.lowerBound(f32, known.items, x.energy, orderF32))) / nk;
        };
        const aim: f32 = switch (go) {
            .lift, .peak => 0.15,
            .ease => 0.85,
            .hold, .@"switch" => 0.5,
        };
        var best: ?Seed = null;
        var best_score: f32 = -std.math.inf(f32);
        for (s) |x| {
            const off = if (std.math.isNan(x.energy)) 0.5 else @abs(x.rank - aim);
            const score = @as(f32, @floatFromInt(x.near)) / @as(f32, @floatFromInt(most)) - 2 * off;
            if (score > best_score or (score == best_score and x.id < best.?.id)) {
                best = x;
                best_score = score;
            }
        }
        return best.?.id;
    }

    /// The style labelled `label` ("Family---Style"), if a track has had it.
    pub fn styleId(l: *Library, label: []const u8) ?u16 {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        return l.label_ids.get(label);
    }

    /// JSON [[label, tracks], …], the most tracks first: the styles the
    /// shown tracks have among theirs, as `Course.style` counts them.
    pub fn styleCounts(l: *Library, w: *Io.Writer) !void {
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        const t = l.tracks.slice();
        const n = try l.gpa.alloc(u32, l.labels.items.len);
        defer l.gpa.free(n);
        @memset(n, 0);
        for (0..l.paths.items.len) |i| {
            const id: u32 = @intCast(i);
            if (l.flagsOf(id) & (Flag.analysed | Flag.hidden) != Flag.analysed) continue;
            for (t.items(.styles)[id], t.items(.scores)[id]) |s, k| {
                if (s != no_style and k >= min_score and s < n.len) n[s] += 1;
            }
        }
        const ids = try l.gpa.alloc(u16, n.len);
        defer l.gpa.free(ids);
        for (ids, 0..) |*x, j| x.* = @intCast(j);
        std.mem.sort(u16, ids, n, struct {
            fn more(c: []const u32, a: u16, b: u16) bool {
                return c[a] > c[b];
            }
        }.more);
        var js: std.json.Stringify = .{ .writer = w };
        try js.beginArray();
        for (ids) |s| {
            if (n[s] == 0) break;
            try js.beginArray();
            try js.write(l.labels.items[s]);
            try js.write(n[s]);
            try js.endArray();
        }
        try js.endArray();
    }

    /// JSON [level, …]: each track's energy 1-10 as journey rows show it
    /// (0: unknown).
    pub fn energies(l: *Library, w: *Io.Writer, ids: []const u32) !void {
        l.emb_lock.lockUncancelable(l.io);
        defer l.emb_lock.unlock(l.io);
        l.lock.lockSharedUncancelable(l.io);
        defer l.lock.unlockShared(l.io);
        const t = l.tracks.slice();
        const jc = try l.journeyCache(t, false);
        const index = jc.index.items;
        var js: std.json.Stringify = .{ .writer = w };
        try js.beginArray();
        for (ids) |id| try js.write(if (id < index.len) level(index, index[id]) else 0);
        try js.endArray();
    }

    /// How many candidates the sounds keep for the full cosine: the same
    /// picks as scoring them all, on the pilot's tracks and on 276,300 made
    /// from them (README, Journey).
    const keep = 1024;

    const Scorer = struct {
        t: TrackSlice,
        jc: *const JourneyCache,
        course: Course,
        aim: Aim,
        ref: u32,
        played: *const std.DynamicBitSetUnmanaged,
        w: Weights,

        /// Track `id`'s, `off` from the tempo, `sim` its sound's likeness;
        /// `full`: the same song's and artist's too (their tags are slower).
        fn score(sc: *const Scorer, id: u32, off: f32, sim: f32, comptime full: bool) f32 {
            const t = sc.t;
            const ref = sc.ref;
            const aim = sc.aim;
            const course = sc.course;
            const index = sc.jc.index.items;
            // Each push in -1..1, 1 the best.
            const energy: f32 = if (std.math.isNan(index[id]) or std.math.isNan(index[ref])) -0.3 else if (course.go == .peak) peak: {
                const top = @as(f32, @floatFromInt(sc.jc.below.items[id])) / @as(f32, @floatFromInt(@max(sc.jc.known, 1)));
                // Not down from where the night is.
                break :peak 2 * top - 1 - @as(f32, if (index[id] < index[ref]) 0.5 else 0);
            } else move: {
                const d = index[id] - index[ref];
                // Lifting or easing, the energy has to go that way.
                if (aim.de != 0 and d * std.math.sign(aim.de) < 0.1) break :move -1;
                break :move std.math.clamp(1 - @abs(d - aim.de) / 0.6, -1, 1);
            };
            const style = styleCos(t, ref, id);
            const w = sc.w;
            var sum = w.tempo * @abs(off - aim.off) + aim.energy * energy;
            // Nor the tempo much the other way.
            if (aim.off * off < 0 and @abs(off) > 0.02) sum -= 1;
            if (course.go == .@"switch") {
                sum += 0.5 * w.sound * sim + 0.8 - 1.6 * style;
            } else {
                sum += w.sound * sim + w.style * style;
            }
            if (course.key == .mix) sum += @as(f32, if (keysMix(t.items(.key)[id], t.items(.key)[ref])) 1 else -1);
            const voice = t.items(.feels)[id][@intFromEnum(Feel.voice)];
            if (course.vocals != .any) {
                const v: f32 = if (voice == no_feel) -0.3 else std.math.clamp((@as(f32, @floatFromInt(voice)) - 125) / 125, -1, 1);
                sum += 0.9 * if (course.vocals == .vocal) v else -v;
            }
            switch (course.fresh) {
                .any => {},
                .new => sum += 0.9 * @as(f32, if (sc.played.isSet(id)) -1 else 0.3),
                .known => sum += 0.9 * @as(f32, if (sc.played.isSet(id)) 1 else -0.5),
            }
            // Another version of the same song is not where a night goes,
            // nor the same artist twice running.
            if (full) {
                if (sameSong(t, ref, id)) sum -= 1 else if (sameTag(t, ref, id, 1)) sum -= 0.1;
            }
            return sum;
        }
    };

    /// What a journey needs of the whole library, made again when `gen`
    /// moves; guarded by `emb_lock`.
    const JourneyCache = struct {
        gen: u64 = 0,
        tracks: usize = 0,
        /// `energyIndex`.
        index: std.ArrayList(f32) = .empty,
        /// How many energies are known, and how many below each track's
        /// (once `ranked`).
        known: u32 = 0,
        below: std.ArrayList(u32) = .empty,
        ranked: bool = false,
        fz: FeelNorm = .{},
    };

    /// The caller holds `emb_lock`, and `lock` shared.
    fn journeyCache(l: *Library, t: TrackSlice, ranks: bool) !*const JourneyCache {
        const gpa = l.gpa;
        const jc = &l.jc;
        const gen = l.gen.load(.acquire);
        const count = l.paths.items.len;
        if (jc.gen != gen or jc.tracks != count) {
            jc.gen = 0;
            try jc.index.resize(gpa, count);
            l.energyIndex(t, jc.index.items);
            jc.known = 0;
            for (jc.index.items) |x| jc.known += @intFromBool(!std.math.isNan(x));
            jc.fz = l.feelNorm(t);
            jc.ranked = false;
            jc.gen = gen;
            jc.tracks = count;
        }
        if (ranks and !jc.ranked) {
            const sorted = try gpa.alloc(f32, jc.known);
            defer gpa.free(sorted);
            var k: usize = 0;
            for (jc.index.items) |x| if (!std.math.isNan(x)) {
                sorted[k] = x;
                k += 1;
            };
            std.sort.pdq(f32, sorted, {}, std.sort.asc(f32));
            try jc.below.resize(gpa, count);
            for (jc.below.items, jc.index.items) |*b, x| b.* = if (std.math.isNan(x)) 0 else @intCast(std.sort.lowerBound(f32, sorted, x, orderF32));
            jc.ranked = true;
        }
        return jc;
    }

    fn orderF32(a: f32, b: f32) std.math.Order {
        return std.math.order(a, b);
    }

    /// Each feel's mean and spread over the library, in logits: the models'
    /// probabilities sit where the library puts them (brightness within
    /// 0.40-0.48 for most of a techno one, danceability above 0.9).
    const FeelNorm = struct {
        mu: [feels_n]f32 = @splat(0),
        k: [feels_n]f32 = @splat(0),

        fn z(fz: *const FeelNorm, t: TrackSlice, id: u32, f: Feel) ?f32 {
            const i = @intFromEnum(f);
            const v = t.items(.feels)[id][i];
            if (v == no_feel or fz.k[i] == 0) return null;
            return (logit(v) - fz.mu[i]) * fz.k[i];
        }
    };

    fn logit(v: u8) f32 {
        const p = std.math.clamp(@as(f32, @floatFromInt(v)) / 250, 0.004, 0.996);
        return @log(p / (1 - p));
    }

    /// The caller holds `lock` shared.
    fn feelNorm(l: *Library, t: TrackSlice) FeelNorm {
        var sum: [feels_n]f64 = @splat(0);
        var sq: [feels_n]f64 = @splat(0);
        var count: f64 = 0;
        var logits: [256]f32 = undefined;
        for (&logits, 0..) |*y, v| y.* = logit(@intCast(v));
        for (t.items(.feels)[0..l.paths.items.len], 0..) |v, i| {
            if (v[0] == no_feel or l.flagsOf(@intCast(i)) & Flag.hidden != 0) continue;
            for (v, &sum, &sq) |x, *a, *b| {
                const y = logits[x];
                a.* += y;
                b.* += y * y;
            }
            count += 1;
        }
        var fz: FeelNorm = .{};
        if (count < 2) return fz;
        for (&fz.mu, &fz.k, sum, sq) |*m, *k, a, b| {
            const mean = a / count;
            m.* = @floatCast(mean);
            k.* = @floatCast(1 / @sqrt(@max(b / count - mean * mean, 1e-6)));
        }
        return fz;
    }

    const Cand = struct {
        id: u32,
        score: f32,
        embedded: bool,

        fn better(_: void, a: Cand, b: Cand) bool {
            return a.score > b.score or (a.score == b.score and a.id < b.id);
        }
    };

    /// The best of `best` (sorted) into `out`, each next one paying for how
    /// much it sounds like one already in: no five takes of one record.
    fn diverse(l: *Library, lk: *const Likeness, likeable: bool, w: Weights, best: []const Cand, out: []Cand) !void {
        if (out.len == 0) return;
        if (!likeable) return @memcpy(out, best[0..out.len]);
        const gpa = l.gpa;
        const units = try gpa.alloc([embedding_size]f32, best.len);
        defer gpa.free(units);
        for (best, units) |c, *u| if (c.embedded) lk.unit(l.embedding(c.id), u);
        const taken = try gpa.alloc(bool, best.len);
        defer gpa.free(taken);
        @memset(taken, false);
        var chosen: [64]usize = undefined;
        for (out, 0..) |*o, j| {
            var at: usize = 0;
            var top = -std.math.inf(f32);
            for (best, 0..) |c, i| {
                if (taken[i]) continue;
                var near: f32 = 0;
                if (c.embedded) for (chosen[0..j]) |q| {
                    if (best[q].embedded) near = @max(near, dotUnits(&units[i], &units[q]));
                };
                const sc = c.score - 0.5 * w.sound * near;
                if (sc > top) {
                    top = sc;
                    at = i;
                }
            }
            taken[at] = true;
            chosen[j] = at;
            o.* = best[at];
        }
    }

    fn dotUnits(a: *const [embedding_size]f32, b: *const [embedding_size]f32) f32 {
        var acc: V = @splat(0);
        var k: usize = 0;
        while (k < embedding_size) : (k += 16) acc += @as(V, a[k..][0..16].*) * @as(V, b[k..][0..16].*);
        return @reduce(.Add, acc);
    }

    /// The same artist and title, versions in brackets aside.
    fn sameSong(t: TrackSlice, a: u32, b: u32) bool {
        if (!sameTag(t, a, b, 1)) return false;
        const x = songTitle(tag(t, a, 0));
        return x.len > 0 and std.ascii.eqlIgnoreCase(x, songTitle(tag(t, b, 0)));
    }

    fn songTitle(title: []const u8) []const u8 {
        const end = std.mem.indexOfAny(u8, title, "([") orelse title.len;
        return std.mem.trim(u8, title[0..end], " ");
    }

    /// Both tracks' tag `k` known and the same, case aside.
    fn sameTag(t: TrackSlice, a: u32, b: u32, k: usize) bool {
        const x = tag(t, a, k);
        return x.len > 0 and std.ascii.eqlIgnoreCase(x, tag(t, b, k));
    }

    /// How alike two tracks' styles are, 0-1: the cosine of their best
    /// three's scores.
    fn styleCos(t: TrackSlice, a: u32, b: u32) f32 {
        const sa = t.items(.styles)[a];
        const ka = t.items(.scores)[a];
        const sb = t.items(.styles)[b];
        const kb = t.items(.scores)[b];
        if (sa[0] == no_style or sb[0] == no_style) return unknown_style;
        var dot: f32 = 0;
        var na: f32 = 0;
        var nb: f32 = 0;
        for (sa, ka) |x, p| if (x != no_style) {
            const fp: f32 = @floatFromInt(p);
            na += fp * fp;
            for (sb, kb) |y, q| if (y == x) {
                dot += fp * @as(f32, @floatFromInt(q));
            };
        };
        for (sb, kb) |y, q| if (y != no_style) {
            const fq: f32 = @floatFromInt(q);
            nb += fq * fq;
        };
        if (na == 0 or nb == 0) return unknown_style;
        return dot / @sqrt(na * nb);
    }

    fn hasStyle(s: [3]u16, k: [3]u8, x: u16) bool {
        for (s, k) |y, c| if (y == x and c >= min_score) return true;
        return false;
    }

    const TrackSlice = std.MultiArrayList(Track).Slice;

    /// Each track's energy in standard deviations from the library's mean
    /// (nan: unknown): its tempo's z-score (folded into 80-160) plus its
    /// aggressiveness' (seyir-moods; none yet counts as the mean). Of the
    /// measures seyir has, the two DJs keep steadiest from one track to the
    /// next and raise most over a set (README, Journey). The caller holds
    /// `lock` shared.
    fn energyIndex(l: *Library, t: TrackSlice, index: []f32) void {
        const n = index.len;
        @memset(index, std.math.nan(f32));
        var sum: f64 = 0;
        var sq: f64 = 0;
        var count: f64 = 0;
        for (0..n) |i| {
            const b = l.foldedBpm(t, @intCast(i)) orelse continue;
            sum += b;
            sq += b * b;
            count += 1;
        }
        if (count < 2) return;
        const mu = sum / count;
        const k = 1 / @sqrt(@max(sq / count - mu * mu, 1e-12));
        const fz = l.feelNorm(t);
        var isum: f64 = 0;
        var isq: f64 = 0;
        for (0..n) |i| {
            const id: u32 = @intCast(i);
            const b = l.foldedBpm(t, id) orelse continue;
            const z = (b - mu) * k + (fz.z(t, id, .aggressive) orelse 0);
            index[i] = @floatCast(z);
            isum += z;
            isq += z * z;
        }
        const im = isum / count;
        const isd: f32 = @floatCast(@sqrt(@max(isq / count - im * im, 1e-12)));
        for (index) |*x| if (!std.math.isNan(x.*)) {
            x.* = (x.* - @as(f32, @floatCast(im))) / isd;
        };
    }

    fn foldedBpm(l: *Library, t: TrackSlice, id: u32) ?f64 {
        if (l.flagsOf(id) & (Flag.analysed | Flag.hidden) != Flag.analysed) return null;
        var bpm: f64 = t.items(.bpm)[id];
        if (bpm <= 0) return null;
        while (bpm >= 160) bpm /= 2;
        while (bpm < 80) bpm *= 2;
        return bpm;
    }

    /// Track `id`'s mood: the most of `mood_feels` a spread or more above the
    /// library's; its tone, a spread off; its voice, from seyir-moods'.
    fn moodOf(fz: *const FeelNorm, t: TrackSlice, id: u32) Mood {
        var m: Mood = .{};
        var top: f32 = 1;
        for (mood_feels, 1..) |f, k| if (fz.z(t, id, f)) |x| if (x >= top) {
            top = x;
            m.mood = @intCast(k);
        };
        if (fz.z(t, id, .bright)) |x| m.tone = if (x <= -1) 1 else if (x >= 1) 2 else 0;
        const v = t.items(.feels)[id][@intFromEnum(Feel.voice)];
        if (v != no_feel) m.voice = if (v >= 125) 2 else 1;
        return m;
    }

    fn moodName(m: Mood) []const u8 {
        return if (m.mood == 0) "" else @tagName(mood_feels[m.mood - 1]);
    }

    fn toneName(m: Mood) []const u8 {
        return switch (m.tone) {
            1 => "dark",
            2 => "bright",
            else => "",
        };
    }

    /// The caller holds `query_lock`, and `lock` shared.
    fn listTraits(l: *Library, t: TrackSlice) !void {
        const tr = &l.traits;
        const gen = l.gen.load(.acquire);
        const n = l.paths.items.len;
        if (tr.gen == gen and tr.tracks == n) return;
        const gpa = l.gpa;
        try tr.level.resize(gpa, n);
        try tr.mood.resize(gpa, n);
        const index = try gpa.alloc(f32, n);
        defer gpa.free(index);
        l.energyIndex(t, index);
        var sorted: std.ArrayList(f32) = .empty;
        defer sorted.deinit(gpa);
        for (index) |x| if (!std.math.isNan(x)) try sorted.append(gpa, x);
        std.sort.pdq(f32, sorted.items, {}, std.sort.asc(f32));
        for (tr.level.items, index) |*lv, x| {
            lv.* = if (std.math.isNan(x)) 0 else @intCast(@min(10, 1 + std.sort.lowerBound(f32, sorted.items, x, orderF32) * 10 / sorted.items.len));
        }
        const fz = l.feelNorm(t);
        for (tr.mood.items, 0..) |*m, i| m.* = moodOf(&fz, t, @intCast(i));
        tr.gen = gen;
        tr.tracks = n;
    }

    /// 1-10: where `x` falls among the energies known, by tenths; 0 unknown.
    fn level(index: []const f32, x: f32) u8 {
        if (std.math.isNan(x)) return 0;
        var below: usize = 0;
        var n: usize = 0;
        for (index) |v| {
            if (std.math.isNan(v)) continue;
            n += 1;
            if (v < x) below += 1;
        }
        return @intCast(@min(10, 1 + below * 10 / n));
    }

    fn journeyRow(l: *Library, w: *Io.Writer, t: TrackSlice, jc: *const JourneyCache, id: u32) !void {
        const index = jc.index.items;
        const fz = &jc.fz;
        var js: std.json.Stringify = .{ .writer = w };
        try js.beginArray();
        try js.write(id);
        try js.write(baseName(l.paths.items[id]));
        const bpm = t.items(.bpm)[id];
        if (l.flagsOf(id) & Flag.analysed == 0 or bpm <= 0) try js.write(null) else try js.print("{d:.1}", .{bpm});
        try js.write(camelotName(t.items(.key)[id]));
        try js.write(level(index, index[id]));
        const s = t.items(.styles)[id][0];
        if (s != no_style and t.items(.scores)[id][0] >= min_score) {
            const label = l.labels.items[s];
            const at = std.mem.indexOf(u8, label, "---");
            try js.write(if (at) |x| label[x + 3 ..] else label);
        } else try js.write("");
        try js.write(tag(t, id, 0));
        try js.write(tag(t, id, 1));
        try js.write(t.items(.year)[id]);
        try js.write(tag(t, id, 3));
        const m = moodOf(fz, t, id);
        if (m.voice == 0) try js.write(null) else try js.write(m.voice == 2);
        try js.write(toneName(m));
        try js.write(moodName(m));
        for (t.items(.ends)[id]) |e| if (e > 0) try js.print("{d:.1}", .{e}) else try js.write(null);
        try js.endArray();
    }

    fn embedding(l: *const Library, id: u32) []const f16 {
        return @alignCast(std.mem.bytesAsSlice(f16, l.emb_map[@as(usize, id) * record ..][0..record]));
    }

    /// Maps the embeddings file; the caller holds `emb_lock`.
    fn mapEmbeddings(l: *Library) !void {
        const f = l.emb_file orelse return;
        const size: usize = @intCast(try f.length(l.io));
        if (size <= l.emb_map.len) return;
        l.unmapEmbeddings();
        if (size == 0) return;
        l.emb_map = try seyir.platform.map(l.gpa, l.io, f, size);
    }

    fn unmapEmbeddings(l: *Library) void {
        seyir.platform.unmap(l.gpa, l.emb_map);
        l.emb_map = &.{};
    }

    /// The sums `alike` standardizes with, over the embeddings known, and
    /// their sounds; then each new one adds to them. Read, not mapped: the
    /// pages stay out of seyir's memory.
    fn sumEmbeddings(l: *Library) !void {
        const io = l.io;
        const gpa = l.gpa;
        const t0 = Io.Timestamp.now(io, .awake);
        const s = try gpa.create(Stats);
        errdefer gpa.destroy(s);
        s.* = .{};
        var have: std.DynamicBitSetUnmanaged = .{};
        defer have.deinit(gpa);
        {
            l.lock.lockSharedUncancelable(io);
            defer l.lock.unlockShared(io);
            const flags = l.tracks.items(.flags);
            have = try .initEmpty(gpa, flags.len);
            for (flags, 0..) |*f, i| if (@atomicLoad(u16, f, .acquire) & Flag.embedded != 0) have.set(i);
        }
        // Read without `emb_lock`: journeys go on meanwhile, without sounds.
        const basis = l.basis orelse try Basis.make(gpa);
        errdefer if (l.basis == null) gpa.destroy(basis);
        var sounds: std.ArrayList(Sound) = .empty;
        errdefer sounds.deinit(gpa);
        try sounds.appendNTimes(gpa, @splat(0), have.bit_length);
        if (l.emb_file) |f| {
            const per: usize = 256;
            const buf = try gpa.alignedAlloc(u8, .@"64", per * record);
            defer gpa.free(buf);
            var at: usize = 0;
            while (at < have.bit_length) : (at += per) {
                const n: usize = @min(per, have.bit_length - at);
                const got = try f.readPositionalAll(io, buf[0 .. n * record], @as(u64, at) * record);
                for (0..@min(n, got / record)) |j| if (have.isSet(at + j)) {
                    const e: []const f16 = @alignCast(std.mem.bytesAsSlice(f16, buf[j * record ..][0..record]));
                    addStats(s, e);
                    sounds.items[at + j] = @as(@Vector(sound_dims, f16), @floatCast(basis.of(f16, e)));
                };
            }
        }
        l.emb_lock.lockUncancelable(io);
        defer l.emb_lock.unlock(io);
        l.basis = basis;
        if (l.stats) |old| gpa.destroy(old);
        l.stats = s;
        l.sounds.deinit(gpa);
        l.sounds = sounds;
        if (s.count > 0) log.info("{d} embeddings summed in {d} ms", .{ s.count, @divTrunc(t0.untilNow(io, .awake).toNanoseconds(), std.time.ns_per_ms) });
    }

    fn addStats(s: anytype, e: []const f16) void {
        s.count += 1;
        for (&s.sum, &s.sq, e) |*a, *b, x| {
            const v: f64 = x;
            a.* += v;
            b.* += v * v;
        }
    }
};

/// The tempo of the first and of the last 64 of `beats` (seconds), each
/// the median of the tempo over 8 beats put on `bpm`'s octave (or 3:2);
/// none with under 160 beats. One track in seven starts more than 2% off
/// its one tempo (README, Journey).
pub fn endTempos(beats: []const f64, bpm: f32) [2]f32 {
    const span = 8;
    const n = 64;
    if (beats.len < 160 or bpm <= 0) return .{ 0, 0 };
    var out: [2]f32 = undefined;
    for (&out, [_]usize{ 0, beats.len - span - n }) |*o, from| {
        var loc: [n]f32 = undefined;
        // Each on the octave first: a stretch counted at half time would
        // otherwise pull the median off.
        for (&loc, from..) |*x, k| x.* = onOctave(@floatCast(60 * span / @max(beats[k + span] - beats[k], 1e-3)), bpm);
        std.mem.sort(f32, &loc, {}, std.sort.asc(f32));
        o.* = (loc[n / 2 - 1] + loc[n / 2]) / 2;
    }
    return out;
}

pub const curve_n = 48;

/// `beats`' tempo through the track into `out`: `curve_n` medians of the
/// tempo over 8 beats (on `bpm`'s octave, as `endTempos`), and the share of
/// `bpm` the middle 80% of those tempi span; null with too few beats.
pub fn tempoCurve(gpa: Allocator, beats: []const f32, bpm: f32, out: *[curve_n]f32) !?f32 {
    const span = 8;
    if (beats.len < span + 2 * curve_n or bpm <= 0) return null;
    const loc = try gpa.alloc(f32, beats.len - span);
    defer gpa.free(loc);
    for (loc, 0..) |*x, k| x.* = onOctave(60 * span / @max(beats[k + span] - beats[k], 1e-3), bpm);
    for (out, 0..) |*o, p| {
        const seg = loc[p * loc.len / curve_n .. (p + 1) * loc.len / curve_n];
        std.mem.sort(f32, seg, {}, std.sort.asc(f32));
        o.* = seg[seg.len / 2];
    }
    std.mem.sort(f32, loc, {}, std.sort.asc(f32));
    return (loc[loc.len * 9 / 10] - loc[loc.len / 10]) / bpm;
}

/// `x` doubled, halved or at 3:2 when that brings it within 8% of `ref`.
fn onOctave(x: f32, ref: f32) f32 {
    var best = x;
    for ([_]f32{ 2, 0.5, 1.5, 2.0 / 3.0 }) |k| {
        const o = @abs(x * k / ref - 1);
        if (o < 0.08 and o < @abs(best / ref - 1)) best = x * k;
    }
    return best;
}

/// The tempo track `id` is mixed in at (`at` 0) or out at (1): where its
/// beats start or end, else its one tempo.
fn tempoAt(t: Library.TrackSlice, id: u32, at: u1) f32 {
    const e = t.items(.ends)[id][at];
    return if (e > 0) e else t.items(.bpm)[id];
}

/// Off by this share, counting half and double time.
pub fn bpmOff(bpm: f32, ref: f32) f32 {
    var best = std.math.inf(f32);
    for ([_]f32{ 0.5, 1, 2 }) |m| {
        const o = bpm * m / ref - 1;
        if (@abs(o) < @abs(best)) best = o;
    }
    return best;
}

/// Camelot neighbours: the same, one step round the wheel, or the other letter.
pub fn keysMix(a: u8, b: u8) bool {
    if (a >= 24 or b >= 24) return false;
    const na = a / 2;
    const nb = b / 2;
    if (a % 2 == b % 2) {
        const d = (na + 12 - nb) % 12;
        return d == 0 or d == 1 or d == 11;
    }
    return na == nb;
}

/// "8A" (any case) → 14; `no_key` for anything else.
pub fn camelotCode(s: []const u8) u8 {
    if (s.len < 2 or s.len > 3) return Library.no_key;
    const n = std.fmt.parseInt(u8, s[0 .. s.len - 1], 10) catch return Library.no_key;
    const letter = std.ascii.toUpper(s[s.len - 1]);
    if (n < 1 or n > 12 or (letter != 'A' and letter != 'B')) return Library.no_key;
    return (n - 1) * 2 + @intFromBool(letter == 'B');
}

/// A tool answering a line on stdout for each path on its stdin.
const Asker = struct {
    child: std.process.Child,
    in: Io.File.Writer,
    out: Io.File.Reader,
    in_buf: [std.fs.max_path_bytes + 1]u8,
    out_buf: [std.fs.max_path_bytes + 64]u8,

    /// `a` stays where it is until `end`.
    fn start(a: *Asker, io: Io, argv: []const []const u8) !void {
        a.child = try std.process.spawn(io, .{ .argv = argv, .stdin = .pipe, .stdout = .pipe, .stderr = .inherit });
        a.in = a.child.stdin.?.writerStreaming(io, &a.in_buf);
        a.out = a.child.stdout.?.readerStreaming(io, &a.out_buf);
    }

    /// Its answer for `path`, good until the next.
    fn ask(a: *Asker, path: []const u8) ![]const u8 {
        send(&a.in.interface, path) catch return a.in.err orelse error.WriteFailed;
        return (a.out.interface.takeDelimiter('\n') catch |err| switch (err) {
            error.ReadFailed => return a.out.err orelse error.ReadFailed,
            else => return err,
        }) orelse error.EndOfStream;
    }

    fn send(w: *Io.Writer, path: []const u8) Io.Writer.Error!void {
        try w.writeAll(path);
        try w.writeByte('\n');
        try w.flush();
    }

    fn end(a: *Asker, io: Io) void {
        a.child.kill(io);
    }
};

const camelot_names = blk: {
    var names: [24][]const u8 = undefined;
    for (0..24) |c| names[c] = std.fmt.comptimePrint("{d}{c}", .{ c / 2 + 1, @as(u8, if (c % 2 == 1) 'B' else 'A') });
    break :blk names;
};

pub fn camelotName(code: u8) []const u8 {
    return if (code < 24) camelot_names[code] else "";
}

/// The keys of the Camelot wheel, as the analysis names them.
const key_names = blk: {
    const notes = [12][]const u8{ "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B" };
    // Camelot number of each tonic, minor (A) and major (B).
    const minor = [12]u8{ 5, 12, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10 };
    const major = [12]u8{ 8, 3, 10, 5, 12, 7, 2, 9, 4, 11, 6, 1 };
    var names: [24][]const u8 = undefined;
    for (0..12) |t| {
        names[(minor[t] - 1) * 2] = notes[t] ++ " minor";
        names[(major[t] - 1) * 2 + 1] = notes[t] ++ " major";
    }
    break :blk names;
};

pub fn keyName(code: u8) []const u8 {
    return if (code < 24) key_names[code] else "";
}

/// Lower case, accents off (Latin letters), combining marks dropped, curly
/// quotes, dashes and no-break spaces plain: what a search matches on.
pub fn fold(gpa: Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.ensureUnusedCapacity(gpa, s.len);
    var i: usize = 0;
    while (i < s.len) {
        const c = s[i];
        if (c < 0x80) {
            out.appendAssumeCapacity(std.ascii.toLower(c));
            i += 1;
            continue;
        }
        // No-break space, dashes and curly quotes as typed on a keyboard;
        // phones type ’ for '.
        if (c == 0xC2 and i + 1 < s.len and s[i + 1] == 0xA0) {
            out.appendAssumeCapacity(' ');
            i += 2;
            continue;
        }
        if (c == 0xE2 and i + 2 < s.len and s[i + 1] == 0x80) {
            const plain: ?u8 = switch (s[i + 2]) {
                0x90...0x95 => '-',
                0x98, 0x99, 0x9B, 0xB2 => '\'',
                0x9C, 0x9D => '"',
                else => null,
            };
            if (plain) |p| {
                out.appendAssumeCapacity(p);
                i += 3;
                continue;
            }
        }
        if (i + 1 < s.len and c >= 0xC3 and c <= 0xCD and s[i + 1] & 0xC0 == 0x80) {
            const cp = (@as(u21, c & 0x1F) << 6) | (s[i + 1] & 0x3F);
            // Combining diacritical marks (decomposed names, as macOS writes some).
            if (cp >= 0x300 and cp <= 0x36F) {
                i += 2;
                continue;
            }
            if (cp >= 0xC0 and cp <= 0x17F) {
                const base = latin[cp - 0xC0];
                if (base != '-') {
                    const two: ?[]const u8 = switch (cp) {
                        0xC6, 0xE6 => "ae",
                        0xDE, 0xFE => "th",
                        0xDF => "ss",
                        0x132, 0x133 => "ij",
                        0x152, 0x153 => "oe",
                        else => null,
                    };
                    if (two) |t| try out.appendSlice(gpa, t) else out.appendAssumeCapacity(base);
                    i += 2;
                    continue;
                }
            }
        }
        try out.append(gpa, c);
        i += 1;
    }
}

/// U+00C0 to U+017F without their accents; '?' two letters, '-' kept.
const latin = "aaaaaa?ceeeeiiii" ++ "dnooooo-ouuuuy??" ++ "aaaaaa?ceeeeiiii" ++ "dnooooo-ouuuuy?y" ++
    "aaaaaaccccccccdd" ++ "ddeeeeeeeeeegggg" ++ "gggghhhhiiiiiiii" ++ "ii??jjkkklllllll" ++
    "lllnnnnnnnnnoooo" ++ "oo??rrrrrrssssss" ++ "ssttttttuuuuuuuu" ++ "uuuuwwyyyzzzzzzs";

comptime {
    std.debug.assert(latin.len == 0x180 - 0xC0);
}

// ── tests ───────────────────────────────────────────────

const testing = std.testing;

fn folded(s: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    try fold(testing.allocator, &out, s);
    return out.toOwnedSlice(testing.allocator);
}

test "a search ignores case and accents, composed or not" {
    const cases = [_][2][]const u8{
        .{ "Röyksopp – Été", "royksopp - ete" },
        .{ "Ete\u{301}", "ete" },
        .{ "Işık Ğüç", "isik guc" },
        .{ "Æther Straße Œuvre", "aether strasse oeuvre" },
        .{ "Łódź ×2", "lodz ×2" },
        .{ "L\u{2019}amour \u{2013} Don\u{2019}t\u{a0}Go\u{2010}Go \u{201c}x\u{201d}", "l'amour - don't go-go \"x\"" },
        .{ "日本", "日本" },
    };
    for (cases) |c| {
        const got = try folded(c[0]);
        defer testing.allocator.free(got);
        try testing.expectEqualStrings(c[1], got);
    }
}

test "tempos shown halved or doubled into the range" {
    const r = Library.default_bpm_range;
    for ([_][2]f32{ .{ 180, 90 }, .{ 200, 100 }, .{ 135.4, 135.4 }, .{ 135.97, 67.985 }, .{ 136, 68 }, .{ 280, 70 }, .{ 55, 110 }, .{ 30, 120 }, .{ 65, 130 }, .{ 68, 68 }, .{ 0, 0 } }) |x|
        try std.testing.expectApproxEqAbs(x[1], Library.foldBpm(x[0], r), 1e-4);
}

test "Camelot codes, names and neighbours" {
    try testing.expectEqual(@as(u8, 14), camelotCode("8A"));
    try testing.expectEqual(@as(u8, 15), camelotCode("8b"));
    try testing.expectEqual(Library.no_key, camelotCode("13A"));
    try testing.expectEqual(Library.no_key, camelotCode("dub"));
    try testing.expectEqualStrings("12B", camelotName(23));
    try testing.expectEqualStrings("A minor", keyName(camelotCode("8A")));
    try testing.expectEqualStrings("C major", keyName(camelotCode("8B")));
    try testing.expectEqualStrings("E major", keyName(camelotCode("12B")));
    try testing.expect(keysMix(camelotCode("8A"), camelotCode("9A")));
    try testing.expect(keysMix(camelotCode("1A"), camelotCode("12A")));
    try testing.expect(keysMix(camelotCode("8A"), camelotCode("8B")));
    try testing.expect(!keysMix(camelotCode("8A"), camelotCode("9B")));
    try testing.expect(!keysMix(camelotCode("8A"), Library.no_key));
}

/// A library of `files` under a temporary folder, its cache beside.
const TestLib = struct {
    tmp: testing.TmpDir,
    root: []u8,
    cache: []u8,

    fn init(files: []const []const u8) !TestLib {
        var tmp = testing.tmpDir(.{});
        errdefer tmp.cleanup();
        for (files) |f| {
            if (std.fs.path.dirname(f)) |d| try tmp.dir.createDirPath(testing.io, d);
            (try tmp.dir.createFile(testing.io, f, .{})).close(testing.io);
        }
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const n = try tmp.dir.realPath(testing.io, &buf);
        const root = try std.fs.path.join(testing.allocator, &.{ buf[0..n], "music" });
        errdefer testing.allocator.free(root);
        const cache = try std.fs.path.join(testing.allocator, &.{ buf[0..n], "cache" });
        return .{ .tmp = tmp, .root = root, .cache = cache };
    }

    fn open(t: *TestLib) !*Library {
        return Library.open(testing.allocator, testing.io, t.root, t.cache);
    }

    fn deinit(t: *TestLib) void {
        testing.allocator.free(t.root);
        testing.allocator.free(t.cache);
        t.tmp.cleanup();
    }
};

fn viewNames(l: *Library, buf: [][]const u8) [][]const u8 {
    const n = @min(buf.len, l.view.items.len);
    for (buf[0..n], l.view.items[0..n]) |*b, id| b.* = l.name(id);
    return buf[0..n];
}

fn expectView(l: *Library, want: []const []const u8) !void {
    var buf: [16][]const u8 = undefined;
    const got = viewNames(l, &buf);
    try testing.expectEqual(want.len, l.view.items.len);
    for (want, got) |w, g| try testing.expectEqualStrings(w, g);
}

test "the walk finds tracks, the journal keeps them, a new walk sees what went" {
    var t = try TestLib.init(&.{ "music/b/Zed.mp3", "music/a/Été.flac", "music/a/cover.jpg", "music/.hidden.mp3", "music/.seyir/sections/x.in.wav" });
    defer t.deinit();
    {
        const l = try t.open();
        defer l.deinit();
        try l.scan();
        try testing.expectEqual(@as(u32, 2), l.total.load(.monotonic));
        try l.query("", .i, false);
        try expectView(l, &.{ "Été", "Zed" });
        // A record cut short by a crash.
        l.append("A\t0\t12");
    }
    try t.tmp.dir.deleteFile(testing.io, "music/b/Zed.mp3");
    {
        const l = try t.open();
        defer l.deinit();
        // Known before the walk.
        try testing.expectEqual(@as(u32, 2), l.total.load(.monotonic));
        try l.scan();
        try testing.expectEqual(@as(u32, 1), l.total.load(.monotonic));
        try testing.expectEqual(@as(u32, 1), l.missing.load(.monotonic));
        try l.query("", .i, false);
        try expectView(l, &.{"Été"});
    }
}

test "a file changed since its tags were read, or never stamped, has them read again" {
    const io = testing.io;
    var t = try TestLib.init(&.{ "music/a.mp3", "music/b.mp3" });
    defer t.deinit();
    // A title, then silence.
    const id3 = struct {
        fn of(title: []const u8, buf: []u8) []const u8 {
            const n = title.len + 1;
            const head = std.fmt.bufPrint(buf, "ID3\x03\x00\x00\x00\x00\x00{c}TIT2\x00\x00\x00{c}\x00\x00\x00{s}", .{ @as(u8, @intCast(10 + n)), @as(u8, @intCast(n)), title }) catch unreachable;
            @memset(buf[head.len..], 0);
            return buf;
        }
    }.of;
    var buf: [512]u8 = undefined;
    try t.tmp.dir.writeFile(io, .{ .sub_path = "music/a.mp3", .data = id3("One", &buf) });
    try t.tmp.dir.writeFile(io, .{ .sub_path = "music/b.mp3", .data = id3("Bee", &buf) });
    {
        const l = try t.open();
        defer l.deinit();
        try l.scan();
        for (0..2) |i| l.readTags(@intCast(i));
        try testing.expectEqualStrings("One", Library.tag(l.tracks.slice(), l.lookup("a.mp3").?, 0));
        try testing.expect(l.tracks.items(.tag_time)[0] != 0);
    }
    {
        const l = try t.open();
        defer l.deinit();
        try l.scan();
        // Not changed since: kept.
        for (0..2) |i| try testing.expect(l.flagsOf(@intCast(i)) & Library.Flag.tagged != 0);
        // As a journal from before the stamps, and a file retagged since its stamp.
        const a = l.lookup("a.mp3").?;
        const b = l.lookup("b.mp3").?;
        l.appendFmt("W\t{d}\t0\nW\t{d}\t1\n", .{ a, b });
    }
    try t.tmp.dir.writeFile(io, .{ .sub_path = "music/b.mp3", .data = id3("Two", &buf) });
    {
        const l = try t.open();
        defer l.deinit();
        try l.scan();
        const b = l.lookup("b.mp3").?;
        for (0..2) |i| try testing.expect(l.flagsOf(@intCast(i)) & Library.Flag.tagged == 0);
        l.readTags(b);
        try testing.expectEqualStrings("Two", Library.tag(l.tracks.slice(), b, 0));
        try testing.expect(l.flagsOf(b) & Library.Flag.tagged != 0);
    }
}

test "style likeness: the cosine of the best three's scores" {
    var t = try TestLib.init(&.{ "music/a.mp3", "music/b.mp3", "music/c.mp3", "music/d.mp3" });
    defer t.deinit();
    const l = try t.open();
    defer l.deinit();
    try l.scan();
    l.setStyles(0, "Electronic---Deep House:0.6;Electronic---Techno:0.3", false);
    l.setStyles(1, "Electronic---Techno:0.5;Electronic---Deep House:0.1", false);
    l.setStyles(3, "Rock---Punk:0.8", false);
    const ts = l.tracks.slice();
    try std.testing.expectApproxEqAbs(@as(f32, 1), Library.styleCos(ts, 0, 0), 1e-5);
    try std.testing.expectApproxEqAbs(@as(f32, 0.614), Library.styleCos(ts, 0, 1), 1e-3);
    try std.testing.expectEqual(@as(f32, 0), Library.styleCos(ts, 0, 3));
    try std.testing.expectEqual(Library.unknown_style, Library.styleCos(ts, 0, 2));
}

test "a journey kept near the tempo: within 4 bpm, half time too" {
    var t = try TestLib.init(&.{ "music/Ref.mp3", "music/Up2.mp3", "music/Up3.mp3", "music/Up5.mp3", "music/Down4.mp3", "music/Half.mp3" });
    defer t.deinit();
    const l = try t.open();
    defer l.deinit();
    try l.scan();
    var ids: [6]u32 = undefined;
    for (&ids, [_][]const u8{ "Ref", "Up2", "Up3", "Up5", "Down4", "Half" }, [_]f32{ 124, 126, 127.5, 129, 120, 62.5 }) |*x, n, bpm| {
        x.* = for (0..l.len()) |i| {
            if (std.mem.eql(u8, l.name(@intCast(i)), n)) break @intCast(i);
        } else unreachable;
        l.setAnalysis(x.*, bpm, camelotCode("8A"));
    }
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(std.testing.allocator);
    try l.journeyIds(&out, ids[0], .{}, &.{}, 10);
    try std.testing.expect(std.mem.indexOfScalar(u32, out.items, ids[3]) != null);
    out.clearRetainingCapacity();
    try l.journeyIds(&out, ids[0], .{ .tempo = .near }, &.{}, 10);
    std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
    var want = [_]u32{ ids[1], ids[2], ids[4], ids[5] };
    std.mem.sort(u32, &want, {}, std.sort.asc(u32));
    try std.testing.expectEqualSlices(u32, &want, out.items);
}

test "views: words, keys and styles filter, columns sort, the knobs walk them" {
    var t = try TestLib.init(&.{ "music/Label/Alpha - Deep One.mp3", "music/Label/Beta - Night.mp3", "music/Other/Gamma - Deep Two.mp3" });
    defer t.deinit();
    const l = try t.open();
    defer l.deinit();
    try l.scan();
    const id = struct {
        fn of(lib: *Library, n: []const u8) u32 {
            for (0..lib.len()) |i| if (std.mem.eql(u8, lib.name(@intCast(i)), n)) return @intCast(i);
            unreachable;
        }
    }.of;
    l.setAnalysis(id(l, "Alpha - Deep One"), 126, camelotCode("8A"));
    l.setAnalysis(id(l, "Beta - Night"), 122, camelotCode("3B"));
    l.setStyles(id(l, "Beta - Night"), "Electronic---Deep House:0.6;Electronic---Techno:0.3", false);
    l.setStyles(id(l, "Gamma - Deep Two"), "Electronic---Techno:0.5;Electronic---Deep House:0.1", false);

    try l.query("deep", .i, false);
    // Beta by its style.
    try expectView(l, &.{ "Alpha - Deep One", "Beta - Night", "Gamma - Deep Two" });
    try l.query("label deep", .i, false);
    try expectView(l, &.{ "Alpha - Deep One", "Beta - Night" });
    try l.query("8a", .i, false);
    try expectView(l, &.{"Alpha - Deep One"});
    // Tags, as typed on a phone: no capitals, no accents, a curly apostrophe.
    l.setTags(id(l, "Gamma - Deep Two"), 2001, "D\u{e9}j\u{e0} L'\u{c9}t\u{e9}\x1fAzzido Da Bass\x1f\x1f");
    try l.query("azzido d\u{e9}j\u{e0}", .i, false);
    try expectView(l, &.{"Gamma - Deep Two"});
    try l.query("L\u{2019}ETE", .i, false);
    try expectView(l, &.{"Gamma - Deep Two"});
    // Words that are one thing only: a tempo range, keys, bars.
    try l.query("bpm:120-124", .i, false);
    try expectView(l, &.{"Beta - Night"});
    try l.query("bpm:126", .i, false);
    try expectView(l, &.{"Alpha - Deep One"});
    try l.query("bpm:124-", .i, false);
    try expectView(l, &.{"Alpha - Deep One"});
    l.setKbps(id(l, "Alpha - Deep One"), 320);
    l.setKbps(id(l, "Beta - Night"), 131);
    l.setKbps(id(l, "Gamma - Deep Two"), Library.kbps_lossless);
    try l.query("kbps:0-128", .i, false);
    try expectView(l, &.{});
    try l.query("kbps:128", .i, false);
    try expectView(l, &.{"Beta - Night"});
    try l.query("kbps:256-", .i, false);
    try expectView(l, &.{ "Alpha - Deep One", "Gamma - Deep Two" });
    try l.query("kbps:lossless", .i, false);
    try expectView(l, &.{"Gamma - Deep Two"});
    try l.query("key:7a~", .i, false);
    try expectView(l, &.{"Alpha - Deep One"});
    try l.query("key:7a", .i, false);
    try expectView(l, &.{});
    try l.query("deep beats:steady", .i, false);
    try expectView(l, &.{});
    try l.query("\"techno\"", .i, false);
    try expectView(l, &.{ "Beta - Night", "Gamma - Deep Two" });
    try l.query("\"tech\"", .i, false);
    try expectView(l, &.{});
    try l.query("", .bpm, false);
    // Not analysed last.
    try expectView(l, &.{ "Beta - Night", "Alpha - Deep One", "Gamma - Deep Two" });
    try l.query("", .bpm, true);
    try expectView(l, &.{ "Gamma - Deep Two", "Alpha - Deep One", "Beta - Night" });
    try l.query("", .style, false);
    try expectView(l, &.{ "Beta - Night", "Gamma - Deep Two", "Alpha - Deep One" });
    try l.query("", .name, true);
    try expectView(l, &.{ "Gamma - Deep Two", "Beta - Night", "Alpha - Deep One" });

    // The knobs walk the view; off it, they start at its first row.
    try testing.expectEqual(id(l, "Gamma - Deep Two"), l.browse(1).?);
    try testing.expectEqual(id(l, "Beta - Night"), l.browse(1).?);
    try testing.expectEqual(id(l, "Alpha - Deep One"), l.browse(5).?);
    try l.query("night", .i, false);
    try testing.expectEqual(none, l.cursor_row.load(.monotonic));
    try testing.expectEqual(id(l, "Beta - Night"), l.browse(-1).?);
    try testing.expectEqual(@as(u32, 0), l.cursor_row.load(.monotonic));
    try l.query("nothing like it", .i, false);
    try testing.expectEqual(@as(?u32, null), l.browse(1));
    // A journey's picks shown: the knobs walk them instead, until the view again.
    const picks = [_]u32{ id(l, "Gamma - Deep Two"), id(l, "Alpha - Deep One") };
    try l.setWalk(&picks);
    try testing.expectEqual(picks[0], l.browse(1).?);
    try testing.expectEqual(picks[1], l.browse(1).?);
    try testing.expectEqual(picks[1], l.browse(3).?);
    try testing.expectEqual(picks[0], l.browse(-1).?);
    l.stopWalk();
    try testing.expectEqual(@as(?u32, null), l.browse(1));

    var buf: [512]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    try l.window(&w, "", .bpm, false, null, 1, 5, &.{none});
    var want_buf: [512]u8 = undefined;
    const want = try std.fmt.bufPrint(&want_buf, "{{\"count\":3,\"from\":1,\"rows\":[[{d},1,\"Alpha - Deep One\",126.0,\"8A\",\"A minor\",\"\",\"\",\"\",0],[{d},3,\"Gamma - Deep Two\",null,\"\",\"\",\"Electronic---Techno:0.500;Electronic---Deep House:0.100\",\"\",\"\",0]],\"decks\":[null]}}", .{ id(l, "Alpha - Deep One"), id(l, "Gamma - Deep Two") });
    try testing.expectEqualStrings(want, w.buffered());

    // A list: its order and numbers; words and columns apply within it.
    const ids = [_]u32{ id(l, "Gamma - Deep Two"), id(l, "Alpha - Deep One") };
    try l.queryIn("", .i, false, .{ .key = 1, .ids = &ids });
    try expectView(l, &.{ "Gamma - Deep Two", "Alpha - Deep One" });
    try testing.expectEqualSlices(u32, &.{ 1, 2 }, l.view_num.items);
    try l.queryIn("alpha", .i, false, .{ .key = 1, .ids = &ids });
    try expectView(l, &.{"Alpha - Deep One"});
    try l.queryIn("", .name, false, .{ .key = 1, .ids = &ids });
    try expectView(l, &.{ "Alpha - Deep One", "Gamma - Deep Two" });
    try testing.expectEqualSlices(u32, &.{ 2, 1 }, l.view_num.items);
    try l.query("", .name, false);
    try testing.expectEqual(@as(usize, 3), l.view.items.len);
}

test "what is learnt survives a restart" {
    var t = try TestLib.init(&.{ "music/a.mp3", "music/b.mp3" });
    defer t.deinit();
    var e: [Library.record]u8 = undefined;
    for (std.mem.bytesAsSlice(f16, &e), 0..) |*x, k| x.* = @floatFromInt(k % 7);
    var b64: [Library.embedding_b64]u8 = undefined;
    _ = std.base64.standard.Encoder.encode(&b64, &e);
    {
        const l = try t.open();
        defer l.deinit();
        try l.scan();
        l.setAnalysis(1, 128.5, camelotCode("11B"));
        l.appendFmt("A\t{d}\t{d:.2}\t{s}\n", .{ 1, 128.5, "11B" });
        l.classified(1, "Electronic---Techno:0.7", &b64);
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        var beats: [64]f64 = undefined;
        for (&beats, 0..) |*x, k| x.* = 0.5 + @as(f64, @floatFromInt(k)) * 0.5;
        try seyir.netbeats.write(testing.io, tmp.dir, "00ab.beats", &beats, &.{ 0.5, 2.5, 4.5 });
        l.prepared(.beats, tmp.dir, 1, "00ab", false);
        l.prepared(.beats, tmp.dir, 0, null, false);
        l.prepared(.sections, tmp.dir, 1, "00ab", true);
        l.prepared(.sections, tmp.dir, 0, null, false);
    }
    const l = try t.open();
    defer l.deinit();
    // Found ahead: the bpm seyir-beats' beats give, not the analysis'.
    try testing.expectEqual(@as(f32, 120), l.tracks.items(.bpm)[1]);
    try testing.expectEqual(@as(u64, 0xab), l.audio(1));
    try testing.expectEqual(@as(u64, 0), l.audio(0));
    // Too few beats to say where it starts and ends: not looked for again.
    try testing.expectEqual([2]f32{ -1, -1 }, l.tracks.items(.ends)[1]);
    try testing.expectEqual([2]f32{ 0, 0 }, l.tracks.items(.ends)[0]);
    try testing.expectEqual(@as(u8, 4 | Library.beat_steady), l.tracks.items(.beat)[1]);
    try testing.expectEqual(@as(u32, 2), l.beaten.load(.monotonic));
    try testing.expectEqual(@as(u32, 2), l.sectioned.load(.monotonic));
    try testing.expect(l.flagsOf(1) & Library.Flag.stemmed != 0);
    try testing.expectEqual(@as(u32, 1), l.analysed.load(.monotonic));
    try testing.expectEqual(@as(u32, 1), l.embedded.load(.monotonic));
    try testing.expectEqualStrings("11B", camelotName(l.tracks.items(.key)[1]));
    try testing.expectEqualStrings("Electronic---Techno", l.labels.items[l.tracks.items(.styles)[1][0]]);
    try l.sumEmbeddings();
    try testing.expectEqual(@as(f64, 1), l.stats.?.count);
    try l.mapEmbeddings();
    try testing.expectEqualSlices(u8, &e, std.mem.sliceAsBytes(l.embedding(1)));
}

test "another model's styles and moods are found again; CLAP's are kept" {
    var t = try TestLib.init(&.{ "music/a.mp3", "music/b.mp3" });
    defer t.deinit();
    const feels = "0.1\t0.2\t0.3\t0.4\t0.5\t0.6\t0.7\t0.8";
    try t.tmp.dir.createDirPath(testing.io, "cache");
    const old = try std.fmt.allocPrint(testing.allocator, "T\t{s}/a.mp3\nT\t{s}/b.mp3\nS\t0\t0\tElectronic---Techno:0.900\nM\t0\t{s}\n", .{ t.root, t.root, feels });
    defer testing.allocator.free(old);
    try t.tmp.dir.writeFile(testing.io, .{ .sub_path = "cache/library.journal", .data = old });
    {
        const l = try t.open();
        defer l.deinit();
        try testing.expect(l.flagsOf(0) & (Library.Flag.styled | Library.Flag.mooded) == 0);
        l.setStyles(1, "Electronic---House:0.800", false);
        l.appendFmt("S\t1\t0\tElectronic---House:0.800\n", .{});
        l.setFeels(1, Library.parseFeels(feels));
        l.appendFmt("M\t1\t{s}\n", .{feels});
    }
    const l = try t.open();
    defer l.deinit();
    try testing.expect(l.flagsOf(0) & (Library.Flag.styled | Library.Flag.mooded) == 0);
    try testing.expect(l.flagsOf(1) & Library.Flag.styled != 0 and l.flagsOf(1) & Library.Flag.mooded != 0);
    const journal = try t.tmp.dir.readFileAlloc(testing.io, "cache/library.journal", testing.allocator, .unlimited);
    defer testing.allocator.free(journal);
    try testing.expectEqual(@as(usize, 1), std.mem.count(u8, journal, "V\tclap\n"));
}

test "the tempo a track starts and ends at, on its own tempo's octave" {
    // 400 beats speeding up evenly from 120 to 126 BPM, the first 70
    // counted at half time.
    var beats: [400]f64 = undefined;
    var at: f64 = 0;
    for (&beats, 0..) |*x, k| {
        x.* = at;
        at += 60 / (120 + 6 * @as(f64, @floatFromInt(k)) / 399);
    }
    var half: [365]f64 = undefined;
    for (half[0..35], 0..) |*x, k| x.* = beats[2 * k];
    @memcpy(half[35..], beats[70..]);
    const e = endTempos(&beats, 123);
    try testing.expectApproxEqAbs(@as(f32, 120.7), e[0], 0.2);
    try testing.expectApproxEqAbs(@as(f32, 125.3), e[1], 0.2);
    const h = endTempos(&half, 123);
    try testing.expectApproxEqAbs(@as(f32, 120.7), h[0], 0.5);
    try testing.expectEqual([2]f32{ 0, 0 }, endTempos(beats[0..100], 123));
}

test "the best kept: by score, ties to the lower id" {
    var items: [3]Library.Cand = undefined;
    var best: Library.Best = .{ .items = &items };
    for ([_]f32{ 0.1, 0.5, 0.3, 0.5, 0.9, 0.2, 0.5 }, 0..) |s, i| best.offer(.{ .id = @intCast(i), .score = s, .embedded = false });
    var ids: [3]u32 = undefined;
    for (best.sorted(), &ids) |c, *id| id.* = c.id;
    try testing.expectEqualSlices(u32, &.{ 4, 1, 3 }, &ids);
}

test "sounds like: the closest that mix, each dimension standardized" {
    var t = try TestLib.init(&.{ "music/ref.mp3", "music/close.mp3", "music/far.mp3", "music/off-key.mp3", "music/slow.mp3" });
    defer t.deinit();
    const l = try t.open();
    defer l.deinit();
    try l.scan();
    const id = struct {
        fn of(lib: *Library, n: []const u8) u32 {
            for (0..lib.len()) |i| if (std.mem.eql(u8, lib.name(@intCast(i)), n)) return @intCast(i);
            unreachable;
        }
    }.of;
    // A large shared offset on every dimension: standardizing removes it.
    const shapes = [_]struct { []const u8, f16, f32, []const u8 }{
        .{ "ref", 1, 126, "8A" },   .{ "close", 0.8, 127, "9A" },  .{ "far", -1, 125, "8B" },
        .{ "off-key", 1, 126, "3A" }, .{ "slow", 1, 100, "8A" },
    };
    try l.sumEmbeddings();
    for (shapes) |s| {
        var e: [Library.record]u8 = undefined;
        for (std.mem.bytesAsSlice(f16, &e), 0..) |*x, k| x.* = 100 + (if (k % 2 == 0) s[1] else -s[1]);
        var b64: [Library.embedding_b64]u8 = undefined;
        _ = std.base64.standard.Encoder.encode(&b64, &e);
        l.setAnalysis(id(l, s[0]), s[2], camelotCode(s[3]));
        l.classified(id(l, s[0]), "", &b64);
    }
    try testing.expectEqual(@as(u32, 5), l.embedded.load(.monotonic));
    var buf: [512]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    const by_sound = Library.Aspects.initMany(&.{ .sound, .key });
    try l.alike(&w, id(l, "ref"), 126, camelotCode("8A"), none, 5, by_sound);
    const parsed = try std.json.parseFromSlice([][6]std.json.Value, testing.allocator, w.buffered(), .{});
    defer parsed.deinit();
    const rows = parsed.value;
    try testing.expectEqual(@as(usize, 2), rows.len);
    try testing.expectEqualStrings("close", rows[0][1].string);
    try testing.expect(rows[0][4].float > 0.9);
    try testing.expectEqualStrings("far", rows[1][1].string);
    try testing.expect(rows[1][4].float < -0.9);
    // Not the track on the other deck.
    w = .fixed(&buf);
    try l.alike(&w, id(l, "ref"), 126, camelotCode("8A"), id(l, "close"), 1, by_sound);
    try testing.expect(std.mem.indexOf(u8, w.buffered(), "\"far\"") != null);
}

test "a library goes where its folder goes; a file moved and retagged keeps its track and lists" {
    const Lists = @import("lists.zig").Lists;
    const gpa = testing.allocator;
    const io = testing.io;
    var tmp = testing.tmpDir(.{});
    defer tmp.cleanup();
    var sound: [3][40_000]u8 = undefined;
    for (&sound, 0..) |*x, k| for (x, 0..) |*b, i| {
        b.* = @truncate((i + k * 7) *% 2654435761 >> 13);
    };
    try tmp.dir.createDirPath(io, "music/a");
    try tmp.dir.writeFile(io, .{ .sub_path = "music/a/One.mp3", .data = &sound[0] });
    try tmp.dir.writeFile(io, .{ .sub_path = "music/a/Two.mp3", .data = &sound[1] });
    try tmp.dir.writeFile(io, .{ .sub_path = "music/Three.mp3", .data = &sound[2] });
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    const paths = struct {
        fn of(b: []const u8, folder: []const u8) ![2][]u8 {
            const root = try std.fs.path.join(gpa, &.{ b, folder });
            return .{ root, try std.fs.path.join(gpa, &.{ root, ".seyir" }) };
        }
    }.of;

    const first = try paths(base, "music");
    defer for (first) |p| gpa.free(p);
    var gig: u32 = undefined;
    // Numbered as the walk finds them, in the file system's order.
    var two_id: u32 = undefined;
    {
        const lib = try Library.open(gpa, io, first[0], first[1]);
        defer lib.deinit();
        try lib.scan();
        try testing.expectEqual(@as(u32, 3), lib.total.load(.monotonic));
        for (0..3) |i| lib.hashOne(@intCast(i));
        const two = lib.lookup("a/Two.mp3").?;
        two_id = two;
        lib.appendFmt("A\t{d}\t124.00\t8A\n", .{two});
        const ls = try Lists.open(gpa, io, lib, first[1]);
        defer ls.deinit();
        gig = try ls.create(.gig, "Rex");
        try testing.expect(try ls.add(gig, two));
    }

    // The folder copied elsewhere; there, Two moved and retagged.
    try tmp.dir.rename("music", tmp.dir, "copy", io);
    try tmp.dir.createDirPath(io, "copy/b");
    const tagged = try std.mem.concat(gpa, u8, &.{ "ID3\x03\x00\x00\x00\x00\x00\x05TIT2x", &sound[1] });
    defer gpa.free(tagged);
    try tmp.dir.writeFile(io, .{ .sub_path = "copy/b/Two (edit).mp3", .data = tagged });
    try tmp.dir.deleteFile(io, "copy/a/Two.mp3");
    const second = try paths(base, "copy");
    defer for (second) |p| gpa.free(p);
    for (0..2) |_| {
        const lib = try Library.open(gpa, io, second[0], second[1]);
        defer lib.deinit();
        const ls = try Lists.open(gpa, io, lib, second[1]);
        defer ls.deinit();
        try lib.scan();
        try testing.expectEqual(@as(u32, 3), lib.total.load(.monotonic));
        try testing.expectEqual(@as(u32, 0), lib.missing.load(.monotonic));
        const two = lib.lookup("b/Two (edit).mp3").?;
        try testing.expectEqual(@as(f32, 124), lib.tracks.items(.bpm)[two]);
        try testing.expectEqual(gig, ls.items.items[0].id);
        try testing.expectEqualSlices(u32, &.{two}, ls.items.items[0].tracks.items);
        try lib.query("edit", .i, false);
        try testing.expectEqual(@as(usize, 1), lib.view.items.len);
    }
    const journal = try tmp.dir.readFileAlloc(io, "copy/.seyir/library.journal", gpa, .unlimited);
    defer gpa.free(journal);
    try testing.expectEqual(@as(usize, 3), std.mem.count(u8, journal, "T\t"));
    var moved: [64]u8 = undefined;
    try testing.expect(std.mem.indexOf(u8, journal, try std.fmt.bufPrint(&moved, "P\t{d}\tb/Two (edit).mp3\n", .{two_id})) != null);
    try testing.expect(std.mem.indexOf(u8, journal, base) == null);
}

test "a library adopts what the old cache knew of its tracks, embeddings and lists" {
    const gpa = testing.allocator;
    const io = testing.io;
    const record = Library.record;
    var t = try TestLib.init(&.{ "music/a.mp3", "music/b.mp3" });
    defer t.deinit();
    try t.tmp.dir.createDirPath(io, "cache");
    var j: std.ArrayList(u8) = .empty;
    defer j.deinit(gpa);
    try j.print(gpa, "T\t/elsewhere/x.mp3\nT\t{s}/b.mp3\nT\t{s}/a.mp3\nT\t{s}/b.mp3\n", .{ t.root, t.root, t.root });
    // MAEST's style, before the V line: not adopted.
    try j.appendSlice(gpa, "S\t1\t1\tElectronic---Disco:0.700\nV\tclap\n");
    try j.appendSlice(gpa, "A\t0\t100.00\t1A\nA\t1\t128.00\t8A\nS\t1\t1\tElectronic---Techno:0.900\nS\t2\t1\tElectronic---House:0.800\nM\t2\nA\t3\t");
    try t.tmp.dir.writeFile(io, .{ .sub_path = "cache/library.journal", .data = j.items });
    var emb: [3 * record]u8 = undefined;
    for (&emb, 0..) |*b, i| b.* = @truncate(i / record + 1);
    // Track 2's embedding is cut short: it is not had.
    try t.tmp.dir.writeFile(io, .{ .sub_path = "cache/library.f16", .data = emb[0 .. 2 * record + 10] });
    const lists = try std.fmt.allocPrint(gpa, "L\t1\tgig\t0\t0\tRex\n\t{s}/b.mp3\n\t/elsewhere/x.mp3\n", .{t.root});
    defer gpa.free(lists);
    try t.tmp.dir.writeFile(io, .{ .sub_path = "cache/lists.tsv", .data = lists });

    const kept = try std.fs.path.join(gpa, &.{ t.root, ".seyir" });
    defer gpa.free(kept);
    try testing.expect(try Library.adopt(gpa, io, t.root, t.cache, kept));
    try testing.expect(!try Library.adopt(gpa, io, t.root, t.cache, kept));
    const journal = try t.tmp.dir.readFileAlloc(io, "music/.seyir/library.journal", gpa, .unlimited);
    defer gpa.free(journal);
    try testing.expectEqualStrings("T\tb.mp3\nT\ta.mp3\nV\tclap\nA\t0\t128.00\t8A\nS\t0\t1\tElectronic---Techno:0.900\nS\t1\t0\tElectronic---House:0.800\nM\t1\n", journal);
    const embs = try t.tmp.dir.readFileAlloc(io, "music/.seyir/library.f16", gpa, .unlimited);
    defer gpa.free(embs);
    try testing.expectEqualSlices(u8, emb[record .. 2 * record], embs);

    const l = try Library.open(gpa, io, t.root, kept);
    defer l.deinit();
    try l.scan();
    try testing.expectEqual(@as(u32, 2), l.total.load(.monotonic));
    try testing.expectEqual(@as(u32, 1), l.embedded.load(.monotonic));
    const ls = try @import("lists.zig").Lists.open(gpa, io, l, kept);
    defer ls.deinit();
    try testing.expectEqualSlices(u32, &.{0}, ls.items.items[0].tracks.items);
}

test "a server's tracks join the home: told by our ids, shown unless a folder has their audio, the same lines twice change nothing; its server down, only those in the cache play" {
    var t = try TestLib.init(&.{"music/a.mp3"});
    defer t.deinit();
    const gpa = testing.allocator;
    var e: [Library.record]u8 = undefined;
    for (std.mem.bytesAsSlice(f16, &e), 0..) |*x, k| x.* = @floatFromInt(k % 5);
    var embeddings: std.AutoHashMapUnmanaged(u32, []const u8) = .empty;
    defer embeddings.deinit(gpa);
    try embeddings.put(gpa, 2, &e);
    const sent: Library.Sent = .{ .embeddings = &embeddings };
    // An older server's style first: not taken.
    const theirs = "T\tx/one.mp3\nT\t/elsewhere/two.mp3\nT\tx/three.flac\nS\t0\t0\tElectronic---Disco:0.7\nV\tclap\n" ++
        "H\t0\t00000000000000aa\nH\t2\t00000000000000bb\nA\t1\t99.00\t1A\nA\t2\t124.00\t8A\nS\t2\t1\tElectronic---Techno:0.7\nC\t2\t+\nP\t2\ty/three.flac\n";
    try testing.expect(Library.modelLines(theirs));
    try testing.expect(!Library.modelLines(theirs[0..std.mem.indexOf(u8, theirs, "V\t").?]));
    {
        const l = try t.open();
        defer l.deinit();
        try l.scan();
        l.setHash(0, 0xaa);
        l.appendFmt("H\t{d}\t{x:0>16}\n", .{ 0, 0xaa });
        try l.showSources(&.{"srv"});
        var map: std.ArrayList(u32) = .empty;
        defer map.deinit(gpa);
        var clap = false;
        try l.follow("srv", theirs, &map, sent, &clap);
        try testing.expectEqualSlices(u32, &.{ 1, none, 2 }, map.items);
        try testing.expect(clap and l.flagsOf(1) & Library.Flag.styled == 0 and l.flagsOf(2) & Library.Flag.embedded != 0);
        try testing.expectEqualStrings("//srv/y/three.flac", l.path(2));
        try testing.expectEqual(@as(f32, 124), l.tracks.items(.bpm)[2]);
        try testing.expectEqualStrings("8A", camelotName(l.tracks.items(.key)[2]));
        // Its stems stay on the server.
        try testing.expect(l.flagsOf(2) & Library.Flag.sectioned != 0 and l.flagsOf(2) & Library.Flag.stemmed == 0);
        // The folder's a.mp3 has one.mp3's audio: one shows, from the folder.
        try testing.expectEqual(@as(u32, 2), l.total.load(.monotonic));
        try testing.expect(l.flagsOf(1) & Library.Flag.outside != 0);
        // Not ours to analyse.
        try testing.expect(!l.take(2, 0, Library.Flag.analysed | Library.Flag.tagged, Library.Flag.claimed_analysis));
        // Read again from the start: the same tracks.
        map.clearRetainingCapacity();
        clap = false;
        try l.follow("srv", theirs, &map, sent, &clap);
        try testing.expectEqualSlices(u32, &.{ 1, none, 2 }, map.items);
        try testing.expectEqual(@as(usize, 3), l.len());
        try testing.expectEqual(Library.Reach.local, l.reach(0));
        try testing.expectEqual(Library.Reach.stream, l.reach(2));
        l.setSourceDown("srv", true);
        try testing.expectEqual(Library.Reach.off, l.reach(2));
        var kept: u64 = 0xbb;
        l.cached = .{ .ctx = &kept, .f = struct {
            fn f(ctx: *anyopaque, h: u64) bool {
                return h == @as(*u64, @ptrCast(@alignCast(ctx))).*;
            }
        }.f };
        try testing.expectEqual(Library.Reach.stream, l.reach(2));
        kept = 0;
        try testing.expectEqual(Library.Reach.off, l.reach(2));
        // Downloaded: it plays, its server down or not.
        var home: u64 = 0xbb;
        l.downloads = .{ .ctx = &home, .f = struct {
            fn f(ctx: *anyopaque, h: u64) bool {
                return h == @as(*u64, @ptrCast(@alignCast(ctx))).*;
            }
        }.f };
        try testing.expectEqual(Library.Reach.downloaded, l.reach(2));
        try testing.expect(l.isStreamHash(0xbb) and !l.isStreamHash(0xcc));
        l.downloads = null;
        l.setSourceDown("srv", false);
        try testing.expectEqual(Library.Reach.stream, l.reach(2));
        // Hidden: only the folder's.
        try l.showSources(&.{});
        try testing.expectEqual(@as(u32, 1), l.total.load(.monotonic));
    }
    const l = try t.open();
    defer l.deinit();
    var map: std.ArrayList(u32) = .empty;
    defer map.deinit(gpa);
    try testing.expectEqual(@as(usize, 0), try l.streamIds("srv", theirs, &map));
    try testing.expectEqualSlices(u32, &.{ 1, none, 2 }, map.items);
    try testing.expectEqualStrings("//srv/y/three.flac", l.path(2));
    try testing.expect(l.flagsOf(2) & Library.Flag.embedded != 0);
    try l.mapEmbeddings();
    try testing.expectEqualSlices(u8, &e, std.mem.sliceAsBytes(l.embedding(2)));
}
