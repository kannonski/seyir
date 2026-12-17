//! A library's servers (docs/domain.md, Library): each one's journal,
//! followed from where this home last read it (`seyir --serve`, GET
//! /v1/sync), becomes this home's (Library.follow): its tracks are stream
//! tracks, its analysis this home's, the files its lines speak of kept with
//! the home's own. Nothing goes back: a server is only read.
//!
//! In the home's .seyir: sources.tsv (name, address, password, shown: one
//! server a line) and sources/<name>.journal, the server's journal as read
//! so far, whose length says where to read on from; downloads/, the audio
//! of the servers' tracks of the gigs and crates to download.

const std = @import("std");
const moved = @import("moved.zig");
const Library = @import("library.zig").Library;
const pack = @import("pack.zig");
const Cache = @import("audiocache.zig").Cache;
const Io = std.Io;
const http = std.http;
const log = std.log.scoped(.follow);

/// Seconds the server may hold a request for news, and how long one may
/// take before it is given up as lost (a laptop asleep, another Wi-Fi).
const wait_s = 25;
const lost_s = 90;
/// Seconds before downloads that failed are tried again.
const retry_s = 600;
/// Seconds a track's audio may come without a byte before it is given up.
const stall_s = 15;
/// Milliseconds between two looks at a track's audio coming.
const look_ms = 20;
/// Bytes of audio read between two words of how far it is.
const piece = 256 << 10;
/// The largest track fetched: a WAV of an hour and a half.
const max_audio = 1 << 30;

pub const State = enum(u8) { connecting, online, offline, refused };

pub const Follower = struct {
    gpa: std.mem.Allocator,
    io: Io,
    lib: *Library,
    kept: []const u8,
    /// Its name here (the start of its tracks' paths), address, password.
    name: []const u8,
    url: []const u8,
    token: []const u8,
    shown: bool,
    state: std.atomic.Value(State) = .init(.connecting),
    /// Its journal: how much this home has read, and how much there is.
    read: std.atomic.Value(u64) = .init(0),
    end: std.atomic.Value(u64) = .init(0),
    download: std.atomic.Value(bool) = .init(false),
    tracks: std.atomic.Value(u32) = .init(0),
    copy: ?Io.File = null,
    journal_id: u64 = 0,
    /// This home's id of each of its tracks, by its id; read by loads
    /// under `map_lock`.
    map: std.ArrayList(u32) = .empty,
    map_lock: Io.Mutex = .init,
    /// Its lines read so far are this seyir's model's (Library.follow).
    clap: bool = false,

    fn open(f: *Follower) !void {
        const io = f.io;
        const gpa = f.gpa;
        var dir = try Io.Dir.cwd().createDirPathOpen(io, f.kept, .{});
        defer dir.close(io);
        try dir.createDirPath(io, "sources");
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const p = try std.fmt.bufPrint(&buf, "sources/{s}.journal", .{f.name});
        f.copy = try dir.createFile(io, p, .{ .read = true, .truncate = false });
        const data = try dir.readFileAlloc(io, p, gpa, .unlimited);
        defer gpa.free(data);
        const whole = pack.wholeLines(data);
        f.journal_id = pack.journalId(data[0..whole]);
        f.clap = Library.modelLines(data[0..whole]);
        const lost = try f.lib.streamIds(f.name, data[0..whole], &f.map);
        // Read before this home's journal was lost: read again, from the start.
        if (lost > 0) {
            log.info("{s}: {d} of its tracks unknown here: read again", .{ f.name, lost });
            try f.restart();
        } else {
            f.read.store(whole, .release);
            f.tracks.store(@intCast(f.map.items.len), .monotonic);
            if (whole < data.len) try f.copy.?.setLength(io, whole);
        }
    }

    fn restart(f: *Follower) !void {
        try f.copy.?.setLength(f.io, 0);
        f.map_lock.lockUncancelable(f.io);
        f.map.clearRetainingCapacity();
        f.clap = false;
        f.map_lock.unlock(f.io);
        f.journal_id = 0;
        f.read.store(0, .release);
    }

    fn deinit(f: *Follower) void {
        if (f.copy) |c| c.close(f.io);
        f.map.deinit(f.gpa);
    }

    /// Follows until canceled; offline, it tries again, less and less often.
    fn run(f: *Follower) Io.Cancelable!void {
        var client: http.Client = .{ .allocator = f.gpa, .io = f.io };
        defer client.deinit();
        var pause: u64 = 2;
        while (true) {
            const ok = try f.watched(&client);
            if (ok) {
                pause = 2;
                continue;
            }
            try f.io.sleep(.fromSeconds(@intCast(pause)), .awake);
            pause = @min(pause * 2, 60);
        }
    }

    /// One request, given up after `lost_s`; false if it failed.
    fn watched(f: *Follower, client: *http.Client) Io.Cancelable!bool {
        var g: Io.Group = .init;
        var done: std.atomic.Value(bool) = .init(false);
        var ok = false;
        g.concurrent(f.io, step, .{ f, client, &ok, &done }) catch return false;
        var waited: u32 = 0;
        while (!done.load(.acquire) and waited < lost_s) : (waited += 1) f.io.sleep(.fromSeconds(1), .awake) catch |err| {
            g.cancel(f.io);
            return err;
        };
        g.cancel(f.io);
        if (!done.load(.acquire)) f.setState(.offline, "no answer");
        return ok;
    }

    fn step(f: *Follower, client: *http.Client, ok: *bool, done: *std.atomic.Value(bool)) Io.Cancelable!void {
        defer done.store(true, .release);
        f.sync(client) catch |err| switch (err) {
            error.Canceled => return error.Canceled,
            error.Refused => return f.setState(.refused, "wrong password"),
            else => return f.setState(.offline, @errorName(err)),
        };
        ok.* = true;
    }

    fn setState(f: *Follower, s: State, why: []const u8) void {
        const was = f.state.swap(s, .acq_rel);
        if (was == s) return;
        if (s == .online) log.info("{s}: online", .{f.name}) else log.info("{s}: {t}: {s}", .{ f.name, s, why });
        f.lib.setSourceDown(f.name, s == .offline or s == .refused);
    }

    /// Reads on from where this home is in the server's journal: what it
    /// has, or waits for news.
    fn sync(f: *Follower, client: *http.Client) !void {
        const gpa = f.gpa;
        const from = f.read.load(.acquire);
        var url_buf: [1024]u8 = undefined;
        // The first answer at once: whether it is there.
        const wait: u32 = if (f.state.load(.acquire) == .online) wait_s else 0;
        const url = if (from == 0)
            try std.fmt.bufPrint(&url_buf, "{s}/v1/sync?from=0&wait={d}", .{ f.url, wait })
        else
            try std.fmt.bufPrint(&url_buf, "{s}/v1/sync?from={d}&journal={x:0>16}&wait={d}", .{ f.url, from, f.journal_id, wait });
        var auth_buf: [512]u8 = undefined;
        var req = try client.request(.GET, try std.Uri.parse(url), .{
            .headers = .{ .authorization = .{ .override = try std.fmt.bufPrint(&auth_buf, "Bearer {s}", .{f.token}) } },
            .redirect_behavior = .unhandled,
        });
        defer req.deinit();
        try req.sendBodiless();
        var res = try req.receiveHead(&.{});
        switch (res.head.status) {
            .ok => {},
            .unauthorized => return error.Refused,
            // Another journal, or one that went back: read it all again.
            .conflict => {
                log.info("{s}: its journal changed: read again", .{f.name});
                try f.restart();
                return;
            },
            else => return error.BadStatus,
        }
        var journal_id: u64 = 0;
        var end: u64 = 0;
        var hs = res.head.iterateHeaders();
        while (hs.next()) |h| {
            if (ours(h.name, "journal")) journal_id = std.fmt.parseInt(u64, h.value, 16) catch 0;
            if (ours(h.name, "end")) end = std.fmt.parseInt(u64, h.value, 10) catch 0;
            if (ours(h.name, "download")) f.download.store(std.mem.eql(u8, h.value, "1"), .release);
        }
        var body: std.Io.Writer.Allocating = .init(gpa);
        defer body.deinit();
        var transfer: [64]u8 = undefined;
        _ = res.reader(&transfer).streamRemaining(&body.writer) catch |err| switch (err) {
            error.ReadFailed => return res.bodyErr().?,
            else => |e| return e,
        };
        try f.take(body.written(), journal_id);
        f.end.store(end, .release);
        f.setState(.online, "");
    }

    /// A pack from the server, made this home's: the files first, then the
    /// lines that tell of them, then the copy of its journal that says so.
    fn take(f: *Follower, bytes: []const u8, journal_id: u64) !void {
        const gpa = f.gpa;
        const io = f.io;
        var embeddings: std.AutoHashMapUnmanaged(u32, []const u8) = .empty;
        defer embeddings.deinit(gpa);
        var lines: []const u8 = "";
        var dir = try Io.Dir.cwd().createDirPathOpen(io, f.kept, .{});
        defer dir.close(io);
        var r: pack.Reader = .{ .bytes = bytes };
        while (try r.next()) |part| switch (part.kind) {
            .journal => lines = part.data[0..pack.wholeLines(part.data)],
            .embedding => try embeddings.put(gpa, std.fmt.parseInt(u32, part.name, 10) catch continue, part.data),
            .beats => keepFile(io, dir, "beats", part.name, ".beats", part.data),
            .sections => keepFile(io, dir, "sections", part.name, ".sections", part.data),
            _ => {},
        };
        if (lines.len == 0) return;
        {
            f.map_lock.lockUncancelable(io);
            defer f.map_lock.unlock(io);
            try f.lib.follow(f.name, lines, &f.map, .{ .embeddings = &embeddings }, &f.clap);
        }
        const at = f.read.load(.acquire);
        try f.copy.?.writePositionalAll(io, lines, at);
        if (at == 0) f.journal_id = if (journal_id != 0) journal_id else pack.journalId(lines);
        f.read.store(at + lines.len, .release);
        f.tracks.store(@intCast(f.map.items.len), .monotonic);
    }

    /// The server's id of this home's track `home`.
    fn serverId(f: *Follower, home: u32) ?u32 {
        f.map_lock.lockUncancelable(f.io);
        defer f.map_lock.unlock(f.io);
        for (f.map.items, 0..) |h, i| if (h == home) return @intCast(i);
        return null;
    }

    fn get(f: *Follower, id: u32, p: *Progress, out: *anyerror!Audio, done: *std.atomic.Value(bool)) Io.Cancelable!void {
        defer done.store(true, .release);
        if (f.getAudio(id, p)) |a| out.* = a else |err| {
            if (err == error.Canceled) return error.Canceled;
            out.* = err;
        }
    }

    /// GET /v1/audio of its track `id`, whole.
    fn getAudio(f: *Follower, id: u32, p: *Progress) !Audio {
        var client: http.Client = .{ .allocator = f.gpa, .io = f.io };
        defer client.deinit();
        var url_buf: [1024]u8 = undefined;
        const url = try std.fmt.bufPrint(&url_buf, "{s}/v1/audio?id={d}", .{ f.url, id });
        var auth_buf: [512]u8 = undefined;
        var req = try client.request(.GET, try std.Uri.parse(url), .{
            .headers = .{ .authorization = .{ .override = try std.fmt.bufPrint(&auth_buf, "Bearer {s}", .{f.token}) } },
            .redirect_behavior = .unhandled,
        });
        defer req.deinit();
        try req.sendBodiless();
        var res = try req.receiveHead(&.{});
        switch (res.head.status) {
            .ok => {},
            .unauthorized => return error.Refused,
            .not_found => return error.NotOnServer,
            else => return error.BadStatus,
        }
        var keep = false;
        var hs = res.head.iterateHeaders();
        while (hs.next()) |h| if (ours(h.name, "download")) {
            keep = std.mem.eql(u8, h.value, "1");
        };
        const total = res.head.content_length orelse return error.NoLength;
        if (total > max_audio) return error.TooBig;
        p.total.store(total, .monotonic);
        const bytes = try f.gpa.alloc(u8, @intCast(total));
        errdefer f.gpa.free(bytes);
        var transfer: [64]u8 = undefined;
        const r = res.reader(&transfer);
        var got: usize = 0;
        while (got < bytes.len) {
            const n = r.readSliceShort(bytes[got..@min(bytes.len, got + piece)]) catch |err| switch (err) {
                error.ReadFailed => return res.bodyErr().?,
            };
            if (n == 0) return error.Truncated;
            got += n;
            p.got.store(got, .monotonic);
        }
        return .{ .bytes = bytes, .keep = keep };
    }
};

/// How a track's audio comes from its server, for its deck to show: wanted
/// while `asked` is `gen` (no other load asked of the deck since).
pub const Progress = struct {
    got: std.atomic.Value(u64) = .init(0),
    total: std.atomic.Value(u64) = .init(0),
    asked: *const std.atomic.Value(u64),
    gen: u64,

    fn wanted(p: *const Progress) bool {
        return p.asked.load(.monotonic) == p.gen;
    }
};

/// A server's track's file, whole (the caller's to free), and whether the
/// server lets it be kept.
pub const Audio = struct { bytes: []u8, keep: bool };

/// A file the server's lines speak of, by its name there (the audio's
/// hash): kept unless this home has one already.
fn keepFile(io: Io, dir: Io.Dir, sub: []const u8, name: []const u8, ext: []const u8, data: []const u8) void {
    if (name.len != 16 + ext.len or !std.mem.endsWith(u8, name, ext)) return;
    _ = std.fmt.parseInt(u64, name[0..16], 16) catch return;
    var buf: [128]u8 = undefined;
    const p = std.fmt.bufPrint(&buf, "{s}/{s}", .{ sub, name }) catch return;
    if (dir.access(io, p, .{})) return else |_| {}
    dir.createDirPath(io, sub) catch {};
    const tmp = std.fmt.bufPrint(buf[p.len..], "{s}.part", .{p}) catch return;
    dir.writeFile(io, .{ .sub_path = tmp, .data = data }) catch |err| return log.warn("{s}: {t}", .{ p, err });
    dir.rename(tmp, dir, p, io) catch |err| log.warn("{s}: {t}", .{ p, err });
}

/// The servers a library follows, from its sources.tsv.
pub const Sources = struct {
    gpa: std.mem.Allocator,
    io: Io,
    lib: *Library,
    kept: []const u8,
    lock: Io.Mutex = .init,
    list: std.ArrayList(*Follower) = .empty,
    arena: std.heap.ArenaAllocator,
    tasks: Io.Group = .init,
    /// The home's downloads and this computer's cache (audiocache.zig),
    /// once `download` runs.
    downloads: ?*Cache = null,
    cache: ?*Cache = null,

    pub fn open(gpa: std.mem.Allocator, io: Io, lib: *Library, kept: []const u8) !*Sources {
        const s = try gpa.create(Sources);
        s.* = .{ .gpa = gpa, .io = io, .lib = lib, .kept = kept, .arena = .init(gpa) };
        // Another seyir keeps this library: it follows them.
        if (!lib.keeps()) return s;
        var dir = Io.Dir.cwd().openDir(io, kept, .{}) catch return s.started();
        defer dir.close(io);
        const data = dir.readFileAlloc(io, "sources.tsv", gpa, .limited(1 << 20)) catch return s.started();
        defer gpa.free(data);
        var lines = std.mem.tokenizeScalar(u8, data, '\n');
        while (lines.next()) |line| {
            var it = std.mem.splitScalar(u8, line, '\t');
            const name = it.next() orelse continue;
            const url = it.next() orelse continue;
            const token = it.next() orelse continue;
            const shown = !std.mem.eql(u8, it.next() orelse "1", "0");
            s.addFollower(name, url, token, shown) catch |err| log.warn("{s}: {t}", .{ name, err });
        }
        return s.started();
    }

    fn started(s: *Sources) !*Sources {
        try s.showShown();
        for (s.list.items) |f| s.tasks.concurrent(s.io, Follower.run, .{f}) catch |err| log.warn("{s}: not followed: {t}", .{ f.name, err });
        return s;
    }

    pub fn deinit(s: *Sources) void {
        s.tasks.cancel(s.io);
        for (s.list.items) |f| {
            f.deinit();
            s.gpa.destroy(f);
        }
        s.list.deinit(s.gpa);
        s.arena.deinit();
        s.gpa.destroy(s);
    }

    fn addFollower(s: *Sources, name: []const u8, url: []const u8, token: []const u8, shown: bool) !void {
        const a = s.arena.allocator();
        const f = try s.gpa.create(Follower);
        errdefer s.gpa.destroy(f);
        f.* = .{ .gpa = s.gpa, .io = s.io, .lib = s.lib, .kept = s.kept, .name = try a.dupe(u8, name), .url = try a.dupe(u8, url), .token = try a.dupe(u8, token), .shown = shown };
        errdefer f.deinit();
        try f.open();
        try s.list.append(s.gpa, f);
    }

    fn showShown(s: *Sources) !void {
        var names: std.ArrayList([]const u8) = .empty;
        defer names.deinit(s.gpa);
        for (s.list.items) |f| if (f.shown) try names.append(s.gpa, f.name);
        try s.lib.showSources(names.items);
    }

    fn save(s: *Sources) !void {
        var out: std.Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        for (s.list.items) |f| try out.writer.print("{s}\t{s}\t{s}\t{d}\n", .{ f.name, f.url, f.token, @intFromBool(f.shown) });
        var dir = try Io.Dir.cwd().createDirPathOpen(s.io, s.kept, .{});
        defer dir.close(s.io);
        try dir.writeFile(s.io, .{ .sub_path = "sources.tsv.tmp", .data = out.written() });
        try dir.rename("sources.tsv.tmp", dir, "sources.tsv", s.io);
    }

    /// Adds the server at `address` (https:// unless said), once it answers
    /// to `token`: its name, or why not.
    pub fn add(s: *Sources, address: []const u8, token: []const u8) ![]const u8 {
        const a = s.arena.allocator();
        const trimmed = std.mem.trimEnd(u8, std.mem.trim(u8, address, " \t"), "/");
        const url = if (std.mem.indexOf(u8, trimmed, "://") == null) try std.fmt.allocPrint(a, "https://{s}", .{trimmed}) else try a.dupe(u8, trimmed);
        const about = try ask(s.gpa, s.io, url, token);
        defer s.gpa.free(about.name);
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        for (s.list.items) |f| if (std.mem.eql(u8, f.url, url)) return error.AlreadyFollowed;
        const name = try s.freeName(about.name);
        try s.addFollower(name, url, token, true);
        const f = s.list.items[s.list.items.len - 1];
        f.download.store(about.download, .release);
        try s.save();
        try s.showShown();
        try s.tasks.concurrent(s.io, Follower.run, .{f});
        log.info("{s}: followed at {s}", .{ name, url });
        return f.name;
    }

    /// The server's name, made a folder's (no slash) and not one taken.
    fn freeName(s: *Sources, want: []const u8) ![]const u8 {
        const a = s.arena.allocator();
        const base = try a.dupe(u8, if (want.len == 0) "server" else want);
        for (base) |*c| if (c.* == '/' or c.* == '\\' or c.* == '\t' or c.* == '\n' or c.* < ' ') {
            c.* = '-';
        };
        var name = base;
        var k: usize = 2;
        while (s.find(name) != null) : (k += 1) name = try std.fmt.allocPrint(a, "{s}-{d}", .{ base, k });
        return name;
    }

    fn find(s: *Sources, name: []const u8) ?*Follower {
        for (s.list.items) |f| if (std.mem.eql(u8, f.name, name)) return f;
        return null;
    }

    /// Downloads into `downloads` the servers' tracks of the gigs and crates
    /// that want them (Library.wantDownloads), one at a time, from the cache
    /// if it has them, else from servers that answer and allow it; and
    /// lets go of those no list wants any more.
    pub fn download(s: *Sources, downloads: *Cache, cache: ?*Cache) void {
        if (!s.lib.keeps()) return;
        s.downloads = downloads;
        s.cache = cache;
        s.tasks.concurrent(s.io, downloader, .{s}) catch |err| log.warn("no downloads: {t}", .{err});
    }

    fn downloader(s: *Sources) Io.Cancelable!void {
        const gpa = s.gpa;
        // Those that would not come, tried again when the lists change, or
        // after a while.
        var failed: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer failed.deinit(gpa);
        var forgiven = Io.Timestamp.now(s.io, .awake);
        var pruned: u64 = 0;
        while (true) {
            const gen = s.lib.want_gen.load(.acquire);
            if (gen != pruned or forgiven.untilNow(s.io, .awake).toNanoseconds() > retry_s * std.time.ns_per_s) {
                failed.clearRetainingCapacity();
                forgiven = Io.Timestamp.now(s.io, .awake);
            }
            const more = s.downloadOne(gen != pruned, &failed) catch |err| switch (err) {
                error.Canceled => return error.Canceled,
                else => blk: {
                    log.warn("downloads: {t}", .{err});
                    break :blk false;
                },
            };
            pruned = gen;
            if (more) continue;
            // A server may come back meanwhile.
            var waited: u32 = 0;
            while (s.lib.want_gen.load(.acquire) == gen and waited < 30) : (waited += 1) try s.io.sleep(.fromSeconds(1), .awake);
        }
    }

    /// One track downloaded (true), after the downloads no list wants are
    /// let go if `prune`.
    fn downloadOne(s: *Sources, prune: bool, failed: *std.AutoHashMapUnmanaged(u64, void)) !bool {
        const gpa = s.gpa;
        const io = s.io;
        const d = s.downloads.?;
        const want = try s.lib.downloadsWanted(gpa);
        defer gpa.free(want);
        var wanted: std.AutoHashMapUnmanaged(u64, void) = .empty;
        defer wanted.deinit(gpa);
        var next: ?struct { id: u32, hash: u64 } = null;
        for (want) |id| {
            const path = s.lib.path(id);
            if (!Library.isStream(path)) continue;
            const h = s.lib.hashOf(id);
            if (h == 0) continue;
            try wanted.put(gpa, h, {});
            if (next != null or d.has(h) or failed.contains(h)) continue;
            const cached = if (s.cache) |c| c.has(h) else false;
            if (cached or s.allows(path)) next = .{ .id = id, .hash = h };
        }
        if (prune) {
            const kept = try d.ids(gpa);
            defer gpa.free(kept);
            var gone: usize = 0;
            // Only a server's track's: what this home does not know stays.
            for (kept) |h| if (!wanted.contains(h) and s.lib.isStreamHash(h)) {
                d.remove(h);
                gone += 1;
            };
            if (gone > 0) {
                log.info("{d} downloads no list wants: gone", .{gone});
                s.downloaded();
            }
        }
        const t = next orelse return false;
        const path = try gpa.dupe(u8, s.lib.path(t.id));
        defer gpa.free(path);
        if (s.cache) |c| if (c.file(gpa, t.hash)) |p| {
            defer gpa.free(p);
            if (Io.Dir.cwd().readFileAlloc(io, p, gpa, .unlimited)) |bytes| {
                defer gpa.free(bytes);
                d.keep(t.hash, path, bytes);
                s.downloaded();
                return true;
            } else |_| {}
        };
        var never: std.atomic.Value(u64) = .init(1);
        var p: Progress = .{ .asked = &never, .gen = 1 };
        const a = s.fetch(path, t.id, &p) catch |err| switch (err) {
            error.Canceled => return error.Canceled,
            else => {
                log.warn("{s}: not downloaded: {t}", .{ path, err });
                try failed.put(gpa, t.hash, {});
                return true;
            },
        };
        defer gpa.free(a.bytes);
        if (!a.keep) {
            try failed.put(gpa, t.hash, {});
            return true;
        }
        d.keep(t.hash, path, a.bytes);
        log.info("{s}: downloaded, {d:.1} MB", .{ path, @as(f64, @floatFromInt(a.bytes.len)) / 1e6 });
        s.downloaded();
        return true;
    }

    /// Whether the server of the track at `path` answers and lets it be kept.
    fn allows(s: *Sources, path: []const u8) bool {
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        const f = s.find(Library.sourceOf(path)) orelse return false;
        return f.state.load(.acquire) == .online and f.download.load(.acquire);
    }

    /// The pages see downloads come or go.
    fn downloaded(s: *Sources) void {
        _ = s.lib.down_gen.fetchAdd(1, .release);
        _ = s.lib.gen.fetchAdd(1, .release);
    }

    /// This home's track `id`, at `path` (Library.isStream), from its server,
    /// whole: error.Replaced as soon as another load is asked of the deck,
    /// error.Stalled after `stall_s` without a byte.
    pub fn fetch(s: *Sources, path: []const u8, id: u32, p: *Progress) !Audio {
        const io = s.io;
        const f = blk: {
            s.lock.lockUncancelable(io);
            defer s.lock.unlock(io);
            break :blk s.find(Library.sourceOf(path)) orelse return error.NotFollowed;
        };
        const sid = f.serverId(id) orelse return error.NotOnServer;
        var out: anyerror!Audio = error.Canceled;
        var done: std.atomic.Value(bool) = .init(false);
        var g: Io.Group = .init;
        try g.concurrent(io, Follower.get, .{ f, sid, p, &out, &done });
        var last: u64 = 0;
        var quiet: u32 = 0;
        const why: anyerror = while (!done.load(.acquire)) {
            io.sleep(.fromMilliseconds(look_ms), .awake) catch break error.Canceled;
            if (!p.wanted()) break error.Replaced;
            const got = p.got.load(.monotonic);
            if (got != last) {
                last = got;
                quiet = 0;
            } else {
                quiet += 1;
                if (quiet >= stall_s * 1000 / look_ms) break error.Stalled;
            }
        } else {
            g.cancel(io);
            return out;
        };
        g.cancel(io);
        if (out) |a| s.gpa.free(a.bytes) else |_| {}
        return why;
    }

    /// Shows server `name`'s tracks, or not.
    pub fn show(s: *Sources, name: []const u8, shown: bool) !void {
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        const f = s.find(name) orelse return error.NotFound;
        f.shown = shown;
        try s.save();
        try s.showShown();
    }

    /// {"folder": {"name", "drive", "tracks"}, "servers": [{"name", "url", "shown",
    /// "state", "read", "end", "tracks", "download"}, …]}: the tracks shown
    /// of each, and how far this home has read each server's journal.
    pub fn json(s: *Sources, w: *std.Io.Writer) !void {
        s.lock.lockUncancelable(s.io);
        defer s.lock.unlock(s.io);
        var names: std.ArrayList([]const u8) = .empty;
        defer names.deinit(s.gpa);
        for (s.list.items) |f| try names.append(s.gpa, f.name);
        const counts = try s.gpa.alloc(u32, names.items.len);
        defer s.gpa.free(counts);
        const local = s.lib.countBySource(names.items, counts);
        try w.print("{{\"folder\":{{\"name\":{f},\"drive\":{},\"tracks\":{d}}},\"servers\":[", .{ std.json.fmt(folderName(s.lib.root), .{}), std.mem.startsWith(u8, s.lib.root, "/Volumes/"), local });
        for (s.list.items, counts, 0..) |f, n, i| {
            if (i > 0) try w.writeByte(',');
            try w.print("{{\"name\":{f},\"url\":{f},\"shown\":{},\"state\":\"{t}\",\"read\":{d},\"end\":{d},\"tracks\":{d},\"download\":{}}}", .{
                std.json.fmt(f.name, .{}), std.json.fmt(f.url, .{}), f.shown, f.state.load(.acquire),
                f.read.load(.acquire),     f.end.load(.acquire),     n,       f.download.load(.acquire),
            });
        }
        try w.writeAll("]}");
    }
};

/// A drive's name for a folder on one (/Volumes/T7/Music: T7), else its own.
fn folderName(root: []const u8) []const u8 {
    if (std.mem.startsWith(u8, root, "/Volumes/")) {
        const rest = root["/Volumes/".len..];
        return rest[0 .. std.mem.indexOfScalar(u8, rest, '/') orelse rest.len];
    }
    return std.fs.path.basename(root);
}

/// Header x-seyir-`what`, or x-djinn-`what` from a server not updated since the rename.
fn ours(name: []const u8, what: []const u8) bool {
    for ([_][]const u8{ "x-seyir-", "x-" ++ moved.old_name ++ "-" }) |p| {
        if (name.len == p.len + what.len and std.ascii.startsWithIgnoreCase(name, p) and std.ascii.eqlIgnoreCase(name[p.len..], what)) return true;
    }
    return false;
}

pub const About = struct { name: []u8, download: bool };

/// GET /v1 of the server at `url`: its name and whether it lets tracks be
/// downloaded.
pub fn ask(gpa: std.mem.Allocator, io: Io, url: []const u8, token: []const u8) !About {
    var client: http.Client = .{ .allocator = gpa, .io = io };
    defer client.deinit();
    var url_buf: [1024]u8 = undefined;
    var auth_buf: [512]u8 = undefined;
    var body: std.Io.Writer.Allocating = .init(gpa);
    defer body.deinit();
    const res = try client.fetch(.{
        .location = .{ .url = try std.fmt.bufPrint(&url_buf, "{s}/v1", .{url}) },
        .headers = .{ .authorization = .{ .override = try std.fmt.bufPrint(&auth_buf, "Bearer {s}", .{token}) } },
        .response_writer = &body.writer,
    });
    switch (res.status) {
        .ok => {},
        .unauthorized => return error.Refused,
        .not_found => return error.NotASeyirServer,
        else => return error.BadStatus,
    }
    const About_ = struct { name: []const u8, download: bool = false };
    const parsed = std.json.parseFromSlice(About_, gpa, body.written(), .{ .ignore_unknown_fields = true }) catch return error.NotASeyirServer;
    defer parsed.deinit();
    return .{ .name = try gpa.dupe(u8, parsed.value.name), .download = parsed.value.download };
}
