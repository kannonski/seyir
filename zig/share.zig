//! `seyir --serve DIR`: a library kept on a server (docs/domain.md, Library).
//! The server analyses it as the decks would, walks the folder again when
//! something lands in it (Linux) or now and then, and lets every seyir that
//! has it as a source follow
//! it: its journal and the files its lines speak of (GET /v1/sync, as
//! pack.zig parts), and its tracks' audio (GET /v1/audio, with ranges).
//! Nothing a follower does comes back: a server is only read.

const std = @import("std");
const builtin = @import("builtin");
const Library = @import("library.zig").Library;
const pack = @import("pack.zig");
const Io = std.Io;
const http = std.http;
const Request = http.Server.Request;
const log = std.log.scoped(.serve);

pub const Options = struct {
    /// What followers call it.
    name: []const u8,
    /// Whether followers may keep its tracks (Download, the cache); if not,
    /// they hold what they play in memory only.
    download: bool = true,
    /// Asked of every request but /healthz, as "Authorization: Bearer";
    /// none: anyone may follow.
    token: ?[]const u8 = null,
    /// Minutes between walks of the folder when nothing told of a change:
    /// on Linux a watch does, a few seconds after files land; POST
    /// /v1/rescan does too.
    rescan: u32 = 60,
};

/// Journal sent at most at once: a follower far behind asks again.
const max_chunk = 1 << 20;
/// Longest a follower waits for news on one request.
const max_wait_s = 300;
/// Quiet after the last file landed before the walk: a copy may go on.
const settle_s = 5;

pub const Share = struct {
    gpa: std.mem.Allocator,
    io: Io,
    lib: *Library,
    tools: Library.Tools,
    opts: Options,
    /// The library's .seyir folder.
    kept: []const u8,
    token_hash: ?[32]u8 = null,
    journal_id: std.atomic.Value(u64) = .init(0),
    poke: std.atomic.Value(bool) = .init(false),
    /// How many of `walk`'s walks found something: work for `analyse`.
    news: std.atomic.Value(u32) = .init(0),
    tasks: Io.Group = .init,

    pub fn init(gpa: std.mem.Allocator, io: Io, lib: *Library, tools: Library.Tools, kept: []const u8, opts: Options) Share {
        var s: Share = .{ .gpa = gpa, .io = io, .lib = lib, .tools = tools, .kept = kept, .opts = opts };
        if (opts.token) |t| s.token_hash = hash(t);
        return s;
    }

    /// Analyses, and serves on `address`, until canceled.
    pub fn run(s: *Share, address: Io.net.IpAddress) !void {
        defer s.tasks.cancel(s.io);
        try s.tasks.concurrent(s.io, analyse, .{s});
        try s.tasks.concurrent(s.io, walk, .{s});
        if (builtin.os.tag == .linux) s.tasks.concurrent(s.io, watch, .{s}) catch |err| log.warn("no watch on {s}: {t}", .{ s.lib.root, err });
        var listener = try address.listen(s.io, .{ .reuse_address = true });
        defer listener.deinit(s.io);
        log.info("{s}: {s} on {f}{s}", .{ s.opts.name, s.lib.root, address, if (s.token_hash == null) ", open to anyone" else "" });
        while (true) {
            const stream = listener.accept(s.io) catch |err| switch (err) {
                error.ConnectionAborted, error.ProtocolFailure => continue,
                else => return err,
            };
            s.tasks.concurrent(s.io, connection, .{ s, stream }) catch {
                log.warn("no thread for a new connection", .{});
                stream.close(s.io);
            };
        }
    }

    /// The library's work until none is left, then again once walks found
    /// more.
    fn analyse(s: *Share) Io.Cancelable!void {
        while (true) {
            const news = s.news.load(.acquire);
            const t0 = Io.Timestamp.now(s.io, .awake);
            s.lib.scanning.store(true, .release);
            s.lib.start(s.tools);
            try s.lib.tasks.await(s.io);
            log.info("{d} tracks: nothing left to analyse ({d:.0} s)", .{ s.lib.len(), @as(f64, @floatFromInt(t0.untilNow(s.io, .awake).toNanoseconds())) / 1e9 });
            while (s.news.load(.acquire) == news) try s.io.sleep(.fromSeconds(1), .awake);
        }
    }

    /// A walk when asked (the watch, POST /v1/rescan), or after `rescan`
    /// minutes: what it adds is followed at once, while the work goes on.
    fn walk(s: *Share) Io.Cancelable!void {
        while (true) {
            var waited: u64 = 0;
            while (waited < @as(u64, s.opts.rescan) * 60 and !s.poke.swap(false, .acq_rel)) : (waited += 1)
                try s.io.sleep(.fromSeconds(1), .awake);
            const found = s.lib.found.load(.acquire);
            s.lib.scan() catch |err| {
                if (err == error.Canceled) return error.Canceled;
                log.warn("{s}: {t}", .{ s.lib.root, err });
            };
            if (s.lib.found.load(.acquire) != found) _ = s.news.fetchAdd(1, .release);
        }
    }

    /// Asks for a walk once audio files stop landing in the folder, or
    /// leaving it. inotify watches one folder, not those below: each one,
    /// and each new one.
    fn watch(s: *Share) Io.Cancelable!void {
        const linux = std.os.linux;
        const rc = linux.inotify_init1(linux.IN.NONBLOCK | linux.IN.CLOEXEC);
        if (linux.errno(rc) != .SUCCESS) return log.warn("no watch on {s}: {t}", .{ s.lib.root, linux.errno(rc) });
        var w: Watch = .{ .gpa = s.gpa, .io = s.io, .fd = @intCast(rc) };
        defer w.deinit();
        w.tree(s.lib.root);
        log.info("watching {d} folders of {s}", .{ w.dirs.count(), s.lib.root });
        var buf: [64 * 1024]u8 align(@alignOf(linux.inotify_event)) = undefined;
        var due: ?Io.Timestamp = null;
        while (true) {
            var fds = [_]linux.pollfd{.{ .fd = w.fd, .events = linux.POLL.IN, .revents = 0 }};
            _ = linux.poll(&fds, fds.len, 1000);
            try s.io.checkCancel();
            while (true) {
                const n = linux.read(w.fd, &buf, buf.len);
                if (linux.errno(n) != .SUCCESS) break;
                if (w.events(buf[0..n])) due = Io.Timestamp.now(s.io, .awake).addDuration(.fromSeconds(settle_s));
            }
            if (due) |d| if (Io.Timestamp.now(s.io, .awake).nanoseconds >= d.nanoseconds) {
                due = null;
                s.poke.store(true, .release);
            };
        }
    }

    fn connection(s: *Share, stream: Io.net.Stream) void {
        defer stream.close(s.io);
        var in_buf: [16 * 1024]u8 = undefined;
        var out_buf: [64 * 1024]u8 = undefined;
        var in = stream.reader(s.io, &in_buf);
        var out = stream.writer(s.io, &out_buf);
        var hs = http.Server.init(&in.interface, &out.interface);
        while (true) {
            var req = hs.receiveHead() catch return;
            s.route(&req) catch |err| return log.debug("connection: {t}", .{err});
        }
    }

    fn route(s: *Share, req: *Request) !void {
        const target = req.head.target;
        const path = target[0 .. std.mem.findScalar(u8, target, '?') orelse target.len];
        const query = target[path.len..];
        const get = req.head.method == .GET or req.head.method == .HEAD;
        if (get and eql(path, "/healthz")) return text(req, .ok, "ok");
        if (!s.allowed(req)) return req.respond("", .{ .status = .unauthorized, .extra_headers = &.{.{ .name = "www-authenticate", .value = "Bearer" }} });
        if (get and eql(path, "/v1")) return s.about(req);
        if (get and eql(path, "/v1/sync")) return s.sync(req, query);
        if (get and eql(path, "/v1/audio")) return s.audio(req, query);
        if (req.head.method == .POST and eql(path, "/v1/rescan")) {
            s.poke.store(true, .release);
            return text(req, .accepted, "walking the folder");
        }
        return text(req, .not_found, "not found");
    }

    fn allowed(s: *Share, req: *Request) bool {
        const want = s.token_hash orelse return true;
        var it = req.iterateHeaders();
        while (it.next()) |h| {
            if (!std.ascii.eqlIgnoreCase(h.name, "authorization")) continue;
            const prefix = "Bearer ";
            if (h.value.len <= prefix.len or !std.ascii.eqlIgnoreCase(h.value[0..prefix.len], prefix)) return false;
            return std.crypto.timing_safe.eql([32]u8, hash(h.value[prefix.len..]), want);
        }
        return false;
    }

    /// GET /v1: {name, download, journal, end, tracks}.
    fn about(s: *Share, req: *Request) !void {
        var id_buf: [16]u8 = undefined;
        const body = try std.json.Stringify.valueAlloc(s.gpa, .{
            .name = s.opts.name,
            .download = s.opts.download,
            .journal = hex(&id_buf, s.journalId()),
            .end = s.lib.journalEnd(),
            .tracks = s.lib.len(),
        }, .{});
        defer s.gpa.free(body);
        try req.respond(body, .{ .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
            .{ .name = "cache-control", .value = "no-store" },
        } });
    }

    /// The first line's hash, which never changes once written.
    fn journalId(s: *Share) u64 {
        const known = s.journal_id.load(.acquire);
        if (known != 0) return known;
        const f = s.lib.journal orelse return 0;
        var head: [4096]u8 = undefined;
        const n = f.readPositionalAll(s.io, &head, 0) catch return 0;
        const id = pack.journalId(head[0..n]);
        if (id != 0) s.journal_id.store(id, .release);
        return id;
    }

    /// GET /v1/sync?from=N&journal=ID[&wait=S]: the journal from byte N of
    /// journal ID (its first request: from=0, no ID) to the end, or the first
    /// `max_chunk` of it in whole lines, with the files its lines speak of.
    /// x-seyir-end is where the journal ends now (the follower asks on from
    /// where these lines end), x-seyir-more whether there is more already,
    /// x-seyir-download whether tracks may be kept; with nothing new, it
    /// waits up to S seconds for some.
    /// 409: that place means nothing here (another journal): start again.
    fn sync(s: *Share, req: *Request, query: []const u8) !void {
        const f = s.lib.journal orelse return text(req, .service_unavailable, "the library is kept by another seyir");
        const from = std.fmt.parseInt(u64, queryParam(query, "from") orelse "0", 10) catch return text(req, .bad_request, "from?");
        const wait = @min(std.fmt.parseInt(u32, queryParam(query, "wait") orelse "0", 10) catch 0, max_wait_s);
        const id = s.journalId();
        var end = s.lib.journalEnd();
        if (from > 0) {
            const theirs = std.fmt.parseInt(u64, queryParam(query, "journal") orelse "", 16) catch 0;
            var last: [1]u8 = undefined;
            const at_line = from <= end and (f.readPositionalAll(s.io, &last, from - 1) catch 0) == 1 and last[0] == '\n';
            if (theirs != id or !at_line) return text(req, .conflict, "another journal: start again from 0");
        }
        var waited: u32 = 0;
        while (end == from and waited < wait * 4) : (waited += 1) {
            try s.io.sleep(.fromMilliseconds(250), .awake);
            end = s.lib.journalEnd();
        }
        const chunk = try s.gpa.alloc(u8, @min(end - from, max_chunk));
        defer s.gpa.free(chunk);
        const n = try f.readPositionalAll(s.io, chunk, from);
        const lines = chunk[0..pack.wholeLines(chunk[0..n])];
        const next = from + lines.len;

        var id_buf: [16]u8 = undefined;
        var end_buf: [20]u8 = undefined;
        var buf: [64 * 1024]u8 = undefined;
        var body = try req.respondStreaming(&buf, .{ .respond_options = .{ .extra_headers = &.{
            .{ .name = "content-type", .value = "application/octet-stream" },
            .{ .name = "cache-control", .value = "no-store" },
            .{ .name = "x-seyir-journal", .value = hex(&id_buf, id) },
            .{ .name = "x-seyir-end", .value = std.fmt.bufPrint(&end_buf, "{d}", .{end}) catch unreachable },
            .{ .name = "x-seyir-more", .value = if (next < end) "1" else "0" },
            .{ .name = "x-seyir-download", .value = if (s.opts.download) "1" else "0" },
        } } });
        const w = &body.writer;
        try pack.write(w, .journal, "", lines);
        var it = std.mem.splitScalar(u8, lines, '\n');
        while (it.next()) |line| try s.files(w, line);
        try body.end();
    }

    /// The files journal line `line` speaks of, as parts.
    fn files(s: *Share, w: *Io.Writer, line: []const u8) !void {
        if (line.len < 3 or line[1] != '\t') return;
        var fields = std.mem.splitScalar(u8, line[2..], '\t');
        const id = std.fmt.parseInt(u32, fields.next() orelse return, 10) catch return;
        var name_buf: [32]u8 = undefined;
        const name = std.fmt.bufPrint(&name_buf, "{d}", .{id}) catch unreachable;
        switch (line[0]) {
            'S' => if (eql(fields.next() orelse "", "1")) {
                var e: [Library.record]u8 = undefined;
                if (s.lib.emb_file) |file| if ((file.readPositionalAll(s.io, &e, @as(u64, id) * Library.record) catch 0) == e.len)
                    try pack.write(w, .embedding, name, &e);
            },
            'B' => {
                _ = fields.next();
                const h = fields.next() orelse return;
                if (h.len != 16) return;
                try s.keyed(w, .beats, "beats", std.fmt.bufPrint(&name_buf, "{s}.beats", .{h}) catch return);
            },
            'C' => if (!eql(fields.next() orelse "", "-")) {
                // Named by the audio's hash, which the beats set too.
                const known = s.lib.audio(id);
                const audio_id = if (known != 0) known else s.lib.hashOf(id);
                if (audio_id == 0) return;
                try s.keyed(w, .sections, "sections", std.fmt.bufPrint(&name_buf, "{x:0>16}.sections", .{audio_id}) catch unreachable);
            },
            else => {},
        }
    }

    fn keyed(s: *Share, w: *Io.Writer, kind: pack.Kind, dir: []const u8, name: []const u8) !void {
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = std.fmt.bufPrint(&path_buf, "{s}/{s}/{s}", .{ s.kept, dir, name }) catch return;
        const data = Io.Dir.cwd().readFileAlloc(s.io, path, s.gpa, .limited(16 << 20)) catch return;
        defer s.gpa.free(data);
        try pack.write(w, kind, name, data);
    }

    /// GET /v1/audio?id=N: track N's file, or the range asked of it.
    fn audio(s: *Share, req: *Request, query: []const u8) !void {
        const id = std.fmt.parseInt(u32, queryParam(query, "id") orelse "", 10) catch return text(req, .bad_request, "id?");
        if (id >= s.lib.len()) return text(req, .not_found, "no such track");
        const path = s.lib.path(id);
        const file = Io.Dir.cwd().openFile(s.io, path, .{}) catch return text(req, .not_found, "not on the server any more");
        defer file.close(s.io);
        const size = try file.length(s.io);
        var size_buf: [40]u8 = undefined;
        var start: u64 = 0;
        var last: u64 = size -| 1;
        var ranged = false;
        if (header(req, "range")) |r| if (parseRange(r, size)) |x| {
            start, last = x;
            ranged = true;
        } else return req.respond("", .{ .status = .range_not_satisfiable, .extra_headers = &.{
            .{ .name = "content-range", .value = std.fmt.bufPrint(&size_buf, "bytes */{d}", .{size}) catch unreachable },
        } });
        const len = if (size == 0) 0 else last - start + 1;
        var headers: [4]http.Header = .{
            .{ .name = "content-type", .value = mimeOf(path) },
            .{ .name = "accept-ranges", .value = "bytes" },
            .{ .name = "x-seyir-download", .value = if (s.opts.download) "1" else "0" },
            .{ .name = "content-range", .value = std.fmt.bufPrint(&size_buf, "bytes {d}-{d}/{d}", .{ start, last, size }) catch unreachable },
        };
        var buf: [64 * 1024]u8 = undefined;
        var body = try req.respondStreaming(&buf, .{ .content_length = len, .respond_options = .{
            .status = if (ranged) .partial_content else .ok,
            .extra_headers = headers[0 .. if (ranged) 4 else 3],
        } });
        if (len > 0 and req.head.method != .HEAD) {
            var read_buf: [64 * 1024]u8 = undefined;
            var fr = file.reader(s.io, &read_buf);
            try fr.seekTo(start);
            _ = try body.writer.sendFileAll(&fr, .limited(len));
        }
        try body.end();
    }
};

/// "bytes=A-B", "bytes=A-" or "bytes=-N" against a file of `size` bytes:
/// its first and last byte; null if it asks for none of them.
/// The folders an inotify instance watches, by their watch.
const Watch = struct {
    gpa: std.mem.Allocator,
    io: Io,
    fd: i32,
    dirs: std.AutoHashMapUnmanaged(i32, []u8) = .empty,
    full: bool = false,

    const linux = std.os.linux;
    const mask = linux.IN.CLOSE_WRITE | linux.IN.MOVED_TO | linux.IN.MOVED_FROM | linux.IN.CREATE | linux.IN.DELETE | linux.IN.ONLYDIR;

    fn deinit(w: *Watch) void {
        var it = w.dirs.valueIterator();
        while (it.next()) |p| w.gpa.free(p.*);
        w.dirs.deinit(w.gpa);
        _ = linux.close(w.fd);
    }

    /// `path` and the folders below it, but hidden ones (the library's .seyir).
    fn tree(w: *Watch, path: []const u8) void {
        w.add(path) catch return;
        var dir = Io.Dir.cwd().openDir(w.io, path, .{ .iterate = true }) catch return;
        defer dir.close(w.io);
        var it = dir.iterate();
        while (it.next(w.io) catch null) |e| {
            if (e.kind != .directory or e.name[0] == '.') continue;
            const sub = std.fs.path.join(w.gpa, &.{ path, e.name }) catch continue;
            defer w.gpa.free(sub);
            w.tree(sub);
        }
    }

    fn add(w: *Watch, path: []const u8) !void {
        const z = try w.gpa.dupeSentinel(u8, path, 0);
        defer w.gpa.free(z);
        const rc = linux.inotify_add_watch(w.fd, z, mask);
        switch (linux.errno(rc)) {
            .SUCCESS => {},
            .NOSPC => {
                if (!w.full) log.warn("{s} and more not watched: raise fs.inotify.max_user_watches; walks still find them", .{path});
                w.full = true;
                return error.NoSpaceLeft;
            },
            else => |e| {
                log.warn("{s}: not watched: {t}", .{ path, e });
                return error.Unexpected;
            },
        }
        const gop = try w.dirs.getOrPut(w.gpa, @intCast(rc));
        if (gop.found_existing) w.gpa.free(gop.value_ptr.*);
        gop.value_ptr.* = try w.gpa.dupe(u8, path);
    }

    /// Follows new folders; true if audio came or went.
    fn events(w: *Watch, bytes: []const u8) bool {
        var changed = false;
        var at: usize = 0;
        while (at + @sizeOf(linux.inotify_event) <= bytes.len) {
            const ev: *const linux.inotify_event = @ptrCast(@alignCast(bytes[at..].ptr));
            at += @sizeOf(linux.inotify_event) + ev.len;
            // Events were lost: only a walk knows what landed.
            if (ev.mask & linux.IN.Q_OVERFLOW != 0) {
                changed = true;
                continue;
            }
            if (ev.mask & linux.IN.IGNORED != 0) {
                if (w.dirs.fetchRemove(ev.wd)) |kv| w.gpa.free(kv.value);
                continue;
            }
            const name = ev.getName() orelse continue;
            if (name.len == 0 or name[0] == '.') continue;
            if (ev.mask & linux.IN.ISDIR != 0) {
                if (ev.mask & (linux.IN.CREATE | linux.IN.MOVED_TO) != 0) if (w.dirs.get(ev.wd)) |parent| {
                    const sub = std.fs.path.join(w.gpa, &.{ parent, name }) catch continue;
                    defer w.gpa.free(sub);
                    w.tree(sub);
                };
                // A folder moved in or out may hold tracks; one just made, not yet.
                if (ev.mask & linux.IN.CREATE == 0) changed = true;
            } else if (ev.mask & linux.IN.CREATE == 0 and Library.isAudio(name)) changed = true;
        }
        return changed;
    }
};

fn parseRange(value: []const u8, size: u64) ?struct { u64, u64 } {
    const spec = std.mem.trim(u8, value, " ");
    if (!std.mem.startsWith(u8, spec, "bytes=") or size == 0) return null;
    const r = spec["bytes=".len..];
    const dash = std.mem.findScalar(u8, r, '-') orelse return null;
    if (std.mem.findScalar(u8, r, ',') != null) return null;
    if (dash == 0) {
        const n = std.fmt.parseInt(u64, r[1..], 10) catch return null;
        if (n == 0) return null;
        return .{ size - @min(n, size), size - 1 };
    }
    const a = std.fmt.parseInt(u64, r[0..dash], 10) catch return null;
    if (a >= size) return null;
    const b = if (dash + 1 == r.len) size - 1 else @min(std.fmt.parseInt(u64, r[dash + 1 ..], 10) catch return null, size - 1);
    if (b < a) return null;
    return .{ a, b };
}

fn header(req: *Request, name: []const u8) ?[]const u8 {
    var it = req.iterateHeaders();
    while (it.next()) |h| if (std.ascii.eqlIgnoreCase(h.name, name)) return h.value;
    return null;
}

fn mimeOf(path: []const u8) []const u8 {
    const types = [_][2][]const u8{
        .{ ".flac", "audio/flac" },     .{ ".mp3", "audio/mpeg" }, .{ ".wav", "audio/wav" },
        .{ ".aif", "audio/aiff" },      .{ ".aiff", "audio/aiff" }, .{ ".m4a", "audio/mp4" },
        .{ ".ogg", "audio/ogg" },       .{ ".opus", "audio/ogg" },
    };
    const ext = std.fs.path.extension(path);
    for (types) |t| if (std.ascii.eqlIgnoreCase(ext, t[0])) return t[1];
    return "application/octet-stream";
}

fn hash(token: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(token, &out, .{});
    return out;
}

fn hex(buf: *[16]u8, v: u64) []const u8 {
    return std.fmt.bufPrint(buf, "{x:0>16}", .{v}) catch unreachable;
}

fn text(req: *Request, status: http.Status, body: []const u8) !void {
    try req.respond(body, .{ .status = status, .extra_headers = &.{.{ .name = "content-type", .value = "text/plain" }} });
}

fn queryParam(query: []const u8, key: []const u8) ?[]const u8 {
    var it = std.mem.tokenizeAny(u8, query, "?&");
    while (it.next()) |kv| {
        const eq = std.mem.findScalar(u8, kv, '=') orelse continue;
        if (eql(kv[0..eq], key)) return kv[eq + 1 ..];
    }
    return null;
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

test parseRange {
    try std.testing.expectEqual(.{ @as(u64, 0), @as(u64, 99) }, parseRange("bytes=0-", 100).?);
    try std.testing.expectEqual(.{ @as(u64, 10), @as(u64, 19) }, parseRange("bytes=10-19", 100).?);
    try std.testing.expectEqual(.{ @as(u64, 90), @as(u64, 99) }, parseRange("bytes=90-500", 100).?);
    try std.testing.expectEqual(.{ @as(u64, 80), @as(u64, 99) }, parseRange("bytes=-20", 100).?);
    try std.testing.expectEqual(null, parseRange("bytes=100-", 100));
    try std.testing.expectEqual(null, parseRange("bytes=5-4", 100));
    try std.testing.expectEqual(null, parseRange("bytes=0-1,5-6", 100));
    try std.testing.expectEqual(null, parseRange("items=0-1", 100));
}
