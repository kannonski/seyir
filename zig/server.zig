//! Control plane for the page, on std.http:
//!
//! Only the page on this computer and the phones paired with it may use
//! these; anyone else on the network gets the page and the pairing (guard.zig):
//!
//!   POST /api/quit      seyir stops (its own computer's page only)
//!   GET  /api/pair      {"paired", "desk"}: whether this browser may
//!   POST /api/pair      {"code"}: the code Settings → Phones shows; paired,
//!                       a cookie holds its token
//!   GET  /api/phones    {"address", "code", "phones": [{"id", "name", "since"}, …]}
//!                       the code to pair with (a new one when none is good)
//!                       and the phones paired; this computer's page only
//!   POST /api/phones    {"forget": id}: that phone unpaired, its page closed
//!   GET  /ws            WebSocket: commands in, state out at 30 Hz, each followed
//!                       by the stems' waveform blocks split since (`stemPieces`)
//!   POST /upload/:deck  multipart file → decode, analyse, load
//!   GET  /track/:deck   the loaded track's analysis, its bands for a waveform
//!   GET  /sections/:deck  its sections (allin1), once found
//!   GET  /stems/:deck   each stem's waveform, once the stems are all in
//!   GET  /api/status    one state message
//!   GET  /api/devices   output devices and the open one
//!   POST /api/device    {"device": name} → switch output
//!   GET  /api/library?q=&sort=&desc=&from=&n=[&list=ID|&src=NAME][&walk=0]  rows of the library (src: one server's, empty: the folder's)
//!                       (or of a list) filtered and sorted, which the browse knobs then
//!                       walk unless walk=0 (Library.window)
//!   POST /api/library?i=ID[&deck=a|b]  → cursor to track ID, loaded onto the deck
//!   GET  /api/library/alike?i=ID&bpm=&key=8A[&not=ID][&n=5][&on=sound,key]  the n
//!                       tracks most like ID on those aspects that mix with it
//!                       (Library.alike, Library.Aspect)
//!   GET  /api/library/track?i=ID  everything about track ID (Library.info)
//!   GET  /api/library/peek?i=ID[&wave=1]  track ID as a deck would find it, before
//!                       it is loaded: its beats, bar 1s and sections, kept ahead; with
//!                       wave, decoded and analysed for its waveform too
//!   GET  /api/journey?i=ID[&n=5][&energy=up|keep|down][&tempo=…][&key=mix|up]
//!                       [&style=stay|drift|jump][&fresh=new|known][&era=up|keep|down]
//!                       [&from=artist|label][&vocals=vocal|inst][&tone=up|keep|down]
//!                       [&dance=…][&mood=happy|sad|aggressive|relaxed|party][&style=LABEL][&not=ID,…]  the tracks
//!                       to go to from ID on that course, the decks' and tonight's
//!                       aside (Library.journey); with walk=1 the browse knobs walk them
//!   GET  /api/styles    [[label, tracks], …] the styles a journey can keep to
//!   GET  /api/tonight   {"first", "last", "energy": [1-10, …]} tonight's history
//!                       (null, [] before the first track)
//!   GET  /api/places    {"playing", "places": [{"path", "name", "where", "tracks",
//!                       "here", "on"}, …]} the library folders known, the open one first
//!   POST /api/places    {"path"} or {"choose": true}: that folder becomes the
//!                       library; seyir starts again on it ({"restart"})
//!   GET  /api/sources   {"folder": {"name", "tracks"}, "servers": [{"name", "url",
//!                       "shown", "state", "read", "end", "tracks", "download"}, …]}
//!                       the library's folder and the servers it follows (follow.zig)
//!   POST /api/sources   {"address", "password"}: that server followed, {"name"}
//!   POST /api/sources/show {"name", "shown"}: its tracks shown or not
//!   GET  /api/lists     gigs, crates and histories (Lists.json)
//!   POST /api/lists     {"op": new|rename|delete|add|remove|stems|download|serato, "list", "kind", "name", "track", "on"}
//!   GET  /api/words?t=  the crate those words make (words.zig, Library.plan);
//!                       `GET /api/library?plan=1` lists it
//!   POST /api/words/keep {"name"}  that crate kept: {"id"}
//!   GET  /api/import    {"serato": [{"dir", "crates"}, …]} the Serato libraries found
//!   POST /api/import?from=serato|rekordbox[&grid=1]  (rekordbox: the body is
//!                       its rekordbox.xml) crates, cues and loops brought in
//!                       where seyir has none, bar 1 from the grid with `grid`:
//!                       {"crates", "added", "tracks", "hot", "cues", "loops",
//!                       "bar_ones", "missing"} (import.zig)
//!   GET  /*             the web app, embedded at build time

const std = @import("std");
const seyir = @import("seyir");
const output = @import("output.zig");
const stemcache = @import("stemcache.zig");
const Stream = @import("stemstream.zig").Stream;
const streamload = @import("streamload.zig");
const beatcache = @import("beatcache.zig");
const sectioncache = @import("sectioncache.zig");
const spec = @import("spec.zig");
const Library = @import("library.zig").Library;
const words_mod = @import("words.zig");
const places = @import("places.zig");
const config = @import("config.zig");
const lan = @import("lan.zig");
const guard = @import("guard.zig");
const tls = @import("tls.zig");
const Names = @import("names.zig").Names;
const lib_none = @import("library.zig").none;
const Lists = @import("lists.zig").Lists;
const follow = @import("follow.zig");
const Sources = follow.Sources;
const AudioCache = @import("audiocache.zig").Cache;
const serato = @import("serato.zig");
const import_ = @import("import.zig");
const web_files = @import("web").files;
/// transitions/*.json, as one list.
const shared_transitions = blk: {
    var json: []const u8 = "[";
    for (@import("transitions").files, 0..) |f, i| json = json ++ (if (i > 0) "," else "") ++ @embedFile("transitions/" ++ f);
    break :blk json ++ "]";
};
const Io = std.Io;
const http = std.http;
const Allocator = std.mem.Allocator;
const Engine = seyir.engine.Engine;
const Request = http.Server.Request;
const log = std.log.scoped(.server);

pub const version = "0.1.0";

/// The DJ's hot cues, the track's sections, or its stems.
/// `scratch`: the scratch sounds to load; `techniques`: the pads scratch.
pub const PadMode = enum(u8) { cues, sections, stems, scratch, techniques };
const no_sound: u8 = 0xff;
const max_upload = 2 << 30; // a long WAV is ~1 GB

pub const Server = struct {
    gpa: Allocator,
    io: Io,
    engine: *Engine,
    out: *output.Output,
    /// Changes whenever the served page does; the page reloads itself when
    /// the state stream reports another one.
    build: [16]u8,
    index_html: []u8,
    tasks: Io.Group = .init,
    /// Where tracks' marks are kept; null if it could not be opened.
    marks_dir: ?Io.Dir = null,
    /// Each deck's track's marks as last saved or loaded. Guarded by
    /// `engine.lock`.
    baseline: [2]?Kept = .{ null, null },
    stems: ?stemcache.Cache = null,
    /// Stems onto the decks, split as they play; from `serve` on.
    stream: ?Stream = null,
    /// What this computer may do while a deck plays, measured as it starts.
    spec: spec.Spec,
    beats: ?beatcache.Cache = null,
    /// What a controller browses, if any.
    library: ?*Library = null,
    /// Who may drive seyir.
    guard: guard.Guard,
    /// The page by this computer's name on the LAN (`<host>.local`).
    address: []const u8 = "",
    /// HTTPS for phones once names.zig has a name and a certificate, on this
    /// port; from Let's Encrypt's test service when staging.
    https_port: u16 = 8443,
    https_staging: bool = false,
    /// The certificate new connections take. One renewed replaces it; the
    /// old is kept, as connections may still hold it: a few KB in 60 days.
    tls_creds: std.atomic.Value(?*const tls.Creds) = .init(null),
    https: struct {
        lock: Io.Mutex = .init,
        /// `https://<name>:<port>`, for the LAN address in `ip`.
        url: [256]u8 = undefined,
        url_len: usize = 0,
        ip: [15]u8 = undefined,
        ip_len: usize = 0,
    } = .{},
    /// The controller seyir drives, while it does.
    controller: std.atomic.Value(?[*:0]const u8) = .init(null),
    /// The library track each deck holds, if it holds one.
    lib_ids: [2]std.atomic.Value(u32) = @splat(.init(lib_none)),
    /// What the library knows of the track streaming onto each deck, shown
    /// until its analysis is. Under `Engine.lock`.
    hints: [2]Hint = @splat(.{}),
    /// Loads onto each deck so far.
    loads: [2]std.atomic.Value(u32) = @splat(.init(0)),
    /// Loads asked of each deck so far: the last asked goes on it.
    asked: [2]std.atomic.Value(u64) = @splat(.init(0)),
    /// The load (`asked`) that makes each deck a double of the other, 0 for none.
    doubles: [2]std.atomic.Value(u64) = @splat(.init(0)),
    /// What each deck's pads play, the page's and the Rane's alike.
    pad_mode: [2]std.atomic.Value(PadMode) = @splat(.init(.cues)),
    /// Which eight techniques each deck's pads hold (scratch.onPad).
    technique_page: [2]std.atomic.Value(u8) = @splat(.init(0)),
    /// The effects the page's rack and the Rane's FX section share.
    rack: seyir.rack.Rack = .{},
    /// The scratch sounds' file names in config_dir/scratch, by pad, under
    /// `sound_lock`.
    sound_names: [seyir.bank.len]?[]u8 = @splat(null),
    sound_lock: Io.Mutex = .init,
    /// Bit k: pad k has a sound.
    bank_mask: std.atomic.Value(u8) = .init(0),
    /// The pad whose sound each deck has on it, `no_sound` for none.
    deck_sound: [2]std.atomic.Value(u8) = @splat(.init(no_sound)),
    /// The set recorded, from the engine's tap.
    recorder: seyir.record.Recorder,
    /// Changes whenever a deck's track or its analysis does: the page then
    /// asks for its waveform.
    tracks_shown: [2]std.atomic.Value(u32) = @splat(.init(0)),
    deck_locks: [2]Io.Mutex = @splat(.init),
    lists: ?*Lists = null,
    sources: ?*Sources = null,
    /// Servers' tracks played here, kept a while where their server allows;
    /// and those downloaded into the home.
    audio_cache: ?*AudioCache = null,
    downloads: ?*AudioCache = null,
    /// A server's track on its way to each deck, under `fetch_lock`.
    fetches: [2]Fetching = @splat(.{}),
    fetch_lock: Io.Mutex = .init,
    sections: ?sectioncache.Cache = null,
    /// Each deck's track's sections, as far as known, and how often they
    /// changed, for the page to ask again. Under `engine.lock`.
    secs: [2]Secs = @splat(.{}),
    secs_gen: [2]u32 = .{ 0, 0 },
    /// Changes when the transitions kept do: the page asks for them again.
    tr_gen: std.atomic.Value(u32) = .init(0),
    /// seyir-sections is running.
    finding: std.atomic.Value(bool) = .init(false),
    /// The library folders known (places.zig), and the one opened even if
    /// it could not be.
    places_file: ?[]const u8 = null,
    /// Where the output device picked is kept (config.zig).
    config_dir: ?[]const u8 = null,
    library_root: ?[]const u8 = null,
    home: ?[]const u8 = null,
    port: u16 = 0,
    /// The crate words made last (`/api/words`), till kept: the list with
    /// `plan=1`. Under `plan_lock`.
    plan_ids: std.ArrayList(u32) = .empty,
    plan_gen: u64 = 0,
    plan_lock: Io.Mutex = .init,
    /// Another library was picked: `serve` returns for seyir to start again.
    restart: std.atomic.Value(bool) = .init(false),
    /// Quit from a page: `serve` returns, and seyir with it.
    quitting: std.atomic.Value(bool) = .init(false),

    const Secs = struct {
        /// The track looked at; 0 for none.
        id: u64 = 0,
        state: enum { waiting, finding, ready, failed } = .waiting,
        list: []sectioncache.Section = &.{},
    };

    const Kept = struct { id: u64, saved: seyir.marks.Saved };
    /// `kept`: where gigs' and crates' stems are kept for good, looked in
    /// first.
    pub const StemsConfig = struct { path: []const u8, tool: []const []const u8, kept: ?[]const u8 = null };
    pub const BeatsConfig = StemsConfig;
    pub const SectionsConfig = struct { path: []const u8, stems_path: []const u8, kept_stems: ?[]const u8 = null, tool: []const []const u8 };

    pub fn init(gpa: Allocator, io: Io, engine: *Engine, out: *output.Output, marks_path: ?[]const u8, stems: ?StemsConfig, beats: ?BeatsConfig, sections: ?SectionsConfig) !Server {
        var h = std.hash.Wyhash.init(0);
        for (assets) |a| h.update(a.data);
        var build: [16]u8 = undefined;
        _ = std.fmt.bufPrint(&build, "{x:0>16}", .{h.final()}) catch unreachable;
        const marks_dir: ?Io.Dir = if (marks_path) |p| Io.Dir.cwd().createDirPathOpen(io, p, .{}) catch |err| blk: {
            log.warn("marks are not kept: {s}: {t}", .{ p, err });
            break :blk null;
        } else null;
        const cache: ?stemcache.Cache = if (stems) |c| if (Io.Dir.cwd().createDirPathOpen(io, c.path, .{})) |dir|
            .{ .dir = dir, .tool = c.tool, .kept = if (c.kept) |k| Io.Dir.cwd().createDirPathOpen(io, k, .{}) catch null else null }
        else |err| blk: {
            log.warn("no stems: {s}: {t}", .{ c.path, err });
            break :blk null;
        } else null;
        // Found from the stems: none without them.
        const section_cache: ?sectioncache.Cache = if (sections) |c| if (cache == null) null else if (Io.Dir.cwd().createDirPathOpen(io, c.path, .{})) |dir|
            .{ .dir = dir, .path = c.path, .stems_path = c.stems_path, .kept_stems = c.kept_stems, .tool = c.tool }
        else |err| blk: {
            log.warn("no sections: {s}: {t}", .{ c.path, err });
            break :blk null;
        } else null;
        const beat_cache: ?beatcache.Cache = if (beats) |c| if (Io.Dir.cwd().createDirPathOpen(io, c.path, .{})) |dir|
            .{ .dir = dir, .path = c.path, .tool = c.tool, .sections = if (section_cache) |x| x.dir else null }
        else |err| blk: {
            log.warn("analysis beats only: {s}: {t}", .{ c.path, err });
            break :blk null;
        } else null;
        return .{
            .gpa = gpa,
            .io = io,
            .engine = engine,
            .out = out,
            .build = build,
            .index_html = try std.mem.replaceOwned(u8, gpa, asset("index.html").?.data, "__BUILD__", &build),
            .marks_dir = marks_dir,
            .stems = cache,
            .beats = beat_cache,
            .sections = section_cache,
            .spec = .{ .engine = engine },
            .recorder = .{ .gpa = gpa, .io = io, .tap = &engine.rec },
            .guard = .init(gpa, io, null),
        };
    }

    fn measure(s: *Server) void {
        s.spec.measure(s.gpa, s.io, if (s.stems) |c| c.tool else null);
    }

    pub fn deinit(s: *Server) void {
        s.tasks.cancel(s.io);
        for (s.sound_names) |n| if (n) |x| s.gpa.free(x);
        s.recorder.deinit();
        if (s.stream) |*x| x.deinit();
        s.flushMarks();
        if (s.marks_dir) |d| d.close(s.io);
        if (s.stems) |c| {
            c.dir.close(s.io);
            if (c.kept) |k| k.close(s.io);
        }
        if (s.beats) |c| c.dir.close(s.io);
        if (s.sections) |c| c.dir.close(s.io);
        for (s.secs) |x| s.gpa.free(x.list);
        s.plan_ids.deinit(s.gpa);
        s.guard.deinit();
        s.gpa.free(s.index_html);
    }

    /// Accepts connections until canceled or `restart`; each runs as its
    /// own task.
    pub fn serve(s: *Server, address: Io.net.IpAddress) !void {
        if (s.stems) |*c| {
            s.stream = .init(s.gpa, s.io, s.engine, c, c.tool);
            s.stream.?.config_dir = s.config_dir;
            s.stream.?.spec = &s.spec;
        }
        if (s.beats) |*b| b.spec = &s.spec;
        s.tasks.concurrent(s.io, measure, .{s}) catch s.spec.tier.store(.offline, .release);
        if (s.stream) |*x| x.start();
        if (s.marks_dir != null) s.tasks.concurrent(s.io, keepMarks, .{s}) catch log.warn("marks are not kept: no thread", .{});
        s.tasks.concurrent(s.io, freeRetired, .{s}) catch log.warn("replaced tracks are freed only on the next command: no thread", .{});
        s.tasks.concurrent(s.io, watchSound, .{s}) catch {};
        if (s.lists != null) s.tasks.concurrent(s.io, keepHistory, .{s}) catch log.warn("no history: no thread", .{});
        if (s.config_dir) |d| s.tasks.concurrent(s.io, keepHttps, .{ s, d }) catch log.warn("no https: no thread", .{});
        s.tasks.concurrent(s.io, keepRecording, .{s}) catch log.warn("no recording: no thread", .{});
        if (s.config_dir) |d| s.findSounds(d);
        var listener = try address.listen(s.io, .{ .reuse_address = true });
        defer listener.deinit(s.io);
        while (true) {
            const stream = listener.accept(s.io) catch |err| switch (err) {
                error.ConnectionAborted, error.ProtocolFailure => continue,
                else => return err,
            };
            if (s.restart.load(.acquire) or s.quitting.load(.acquire)) return stream.close(s.io);
            s.tasks.concurrent(s.io, connection, .{ s, stream }) catch {
                log.warn("no thread for a new connection", .{});
                stream.close(s.io);
            };
        }
    }

    fn connection(s: *Server, stream: Io.net.Stream) void {
        defer stream.close(s.io);
        var in_buf: [16 * 1024]u8 = undefined;
        var out_buf: [16 * 1024]u8 = undefined;
        var in = stream.reader(s.io, &in_buf);
        var out = stream.writer(s.io, &out_buf);
        var hs = http.Server.init(&in.interface, &out.interface);
        s.exchange(&hs, stream.socket.address, false);
    }

    fn secureConnection(s: *Server, stream: Io.net.Stream) void {
        defer stream.close(s.io);
        const creds = s.tls_creds.load(.acquire) orelse return;
        const c = tls.Conn.create(s.gpa, s.io, stream, creds) catch |err| return log.warn("https: {t}", .{err});
        defer c.destroy(s.gpa);
        var hs = http.Server.init(&c.reader, &c.writer);
        s.exchange(&hs, stream.socket.address, true);
    }

    fn exchange(s: *Server, hs: *http.Server, peer: Io.net.IpAddress, secure: bool) void {
        while (true) {
            var req = hs.receiveHead() catch return;
            // Ends the connection after a WebSocket closes, too.
            s.route(&req, peer, secure) catch |err| return log.debug("connection: {t}", .{err});
        }
    }

    /// The name and certificate kept (names.zig): the name follows the LAN
    /// address, a minute behind; the certificate is looked at twice a day.
    /// HTTPS is served once there is one, and phones are sent there.
    fn keepHttps(s: *Server, config_dir: []const u8) void {
        var n = (Names.open(s.gpa, s.io, config_dir, s.https_staging) catch |err| return log.warn("https: {t}", .{err})) orelse
            return log.info("https: no names Worker set up (cloud/README.md): phones use http", .{});
        defer n.deinit();
        var st: HttpsState = .{};
        defer if (st.listener) |*l| l.deinit(s.io);
        // Let's Encrypt allows few failures an hour: tried again later each time.
        var wait: i64 = 60;
        while (true) {
            if (s.httpsStep(&n, &st)) |_| {
                if (wait > 60) log.info("https: working again", .{});
                wait = 60;
            } else |err| {
                if (wait == 60) log.warn("https: {t}: phones use http until it works", .{err});
                wait = @min(wait * 2, std.time.s_per_hour);
            }
            s.io.sleep(.fromSeconds(wait), .awake) catch return;
        }
    }

    const HttpsState = struct {
        listener: ?Io.net.Server = null,
        until: u64 = 0,
        checked: i64 = 0,
        /// The LAN address the Worker last named.
        ip: [15]u8 = undefined,
        ip_len: usize = 0,
        name: [200]u8 = undefined,
        name_len: usize = 0,
    };

    fn httpsStep(s: *Server, n: *Names, st: *HttpsState) !void {
        var ip_buf: [15]u8 = undefined;
        const ip = lan.address(&ip_buf) orelse return error.NoLanAddress;
        if (!std.mem.eql(u8, st.ip[0..st.ip_len], ip)) {
            const name = try n.address();
            if (name.len > st.name.len) return error.NameTooLong;
            @memcpy(st.name[0..name.len], name);
            st.name_len = name.len;
            @memcpy(st.ip[0..ip.len], ip);
            st.ip_len = ip.len;
        }
        const now: i64 = @intCast(@divFloor(Io.Timestamp.now(s.io, .real).nanoseconds, std.time.ns_per_s));
        if (now - st.checked >= 12 * std.time.s_per_hour) {
            const u = try n.certify();
            if (u != st.until) {
                const d = try n.tlsDir();
                defer s.gpa.free(d);
                s.tls_creds.store(try tls.Creds.load(s.gpa, s.io, d), .release);
                st.until = u;
                log.info("https: certificate good for {d} days", .{@divFloor(@as(i64, @intCast(u)) - now, std.time.s_per_day)});
            }
            st.checked = now;
        }
        if (st.listener == null) {
            const at: Io.net.IpAddress = .{ .ip4 = .unspecified(s.https_port) };
            st.listener = try at.listen(s.io, .{ .reuse_address = true });
            try s.tasks.concurrent(s.io, acceptSecure, .{ s, &st.listener.? });
        }
        s.https.lock.lockUncancelable(s.io);
        defer s.https.lock.unlock(s.io);
        if (std.mem.eql(u8, s.https.ip[0..s.https.ip_len], ip)) return;
        const url = try std.fmt.bufPrint(&s.https.url, "https://{s}:{d}", .{ st.name[0..st.name_len], s.https_port });
        s.https.url_len = url.len;
        @memcpy(s.https.ip[0..ip.len], ip);
        s.https.ip_len = ip.len;
        log.info("phones: {s}", .{url});
    }

    fn acceptSecure(s: *Server, listener: *Io.net.Server) void {
        while (true) {
            const stream = listener.accept(s.io) catch |err| switch (err) {
                error.ConnectionAborted, error.ProtocolFailure => continue,
                else => return log.warn("https: {t}", .{err}),
            };
            s.tasks.concurrent(s.io, secureConnection, .{ s, stream }) catch {
                log.warn("no thread for a new connection", .{});
                stream.close(s.io);
            };
        }
    }

    fn route(s: *Server, req: *Request, peer: Io.net.IpAddress, secure: bool) !void {
        const target = req.head.target;
        const path = target[0 .. std.mem.findScalar(u8, target, '?') orelse target.len];
        const get = req.head.method == .GET;
        const post = req.head.method == .POST;
        if (controls(path)) {
            const from: guard.From = .of(req, peer);
            const who = s.guard.who(from) orelse return refuse(req, .forbidden, "another site's page");
            if (eql(path, "/api/pair")) {
                if (get) return s.pairState(req, who);
                if (post) return s.pairPhone(req, who, from.agent, secure);
            }
            if (who == .none) return refuse(req, .unauthorized, "not paired: Settings → Phones on seyir");
            if (eql(path, "/api/quit") and post) {
                if (who != .desk) return refuse(req, .forbidden, "seyir is quit on its own computer");
                return s.quit(req);
            }
            if (eql(path, "/api/phones")) {
                if (who != .desk) return refuse(req, .forbidden, "phones are paired on seyir's own computer");
                if (get) return s.phonesGet(req);
                if (post) return s.phonesForget(req);
            }
            if (eql(path, "/ws")) return switch (req.upgradeRequested()) {
                .websocket => |key| s.webSocket(req, key orelse return text(req, .bad_request, "missing sec-websocket-key"), who),
                else => text(req, .bad_request, "websocket only"),
            };
        }
        if (get and eql(path, "/api/status")) return s.status(req);
        if (get and eql(path, "/api/devices")) return s.devices(req);
        if (get and eql(path, "/api/settings")) return s.settings(req);
        if (post and eql(path, "/api/device")) return s.setDevice(req);
        if (get and eql(path, "/api/library")) return s.libraryWindow(req, target[path.len..]);
        if (post and eql(path, "/api/library")) return s.libraryPick(req, target[path.len..]);
        if (get and eql(path, "/api/library/alike")) return s.libraryAlike(req, target[path.len..]);
        if (get and eql(path, "/api/library/track")) return s.libraryTrack(req, target[path.len..]);
        if (get and eql(path, "/api/library/peek")) return s.libraryPeek(req, target[path.len..]);
        if (get and eql(path, "/api/journey")) return s.journey(req, target[path.len..]);
        if (get and eql(path, "/api/words")) return s.words(req, target[path.len..]);
        if (post and eql(path, "/api/words/keep")) return s.wordsKeep(req);
        if (get and eql(path, "/api/styles")) return s.styles(req);
        if (get and eql(path, "/api/tonight")) return s.tonight(req);
        if (get and eql(path, "/api/places")) return s.placesGet(req);
        if (post and eql(path, "/api/places")) return s.placesPick(req);
        if (get and eql(path, "/api/lists")) return s.listsGet(req);
        if (get and eql(path, "/api/sources")) return s.sourcesGet(req);
        if (post and eql(path, "/api/sources")) return s.sourcesAdd(req);
        if (post and eql(path, "/api/sources/show")) return s.sourcesShow(req);
        if (get and eql(path, "/api/transitions")) return s.transitionsGet(req);
        if (get and eql(path, "/api/scratches")) return s.scratchesGet(req);
        if (post and eql(path, "/api/sounds")) return s.soundAdd(req, target[path.len..]);
        if (post and eql(path, "/api/sounds/forget")) return s.soundForget(req);
        if (get and eql(path, "/api/transitions/shared")) return respondJson(req, shared_transitions);
        if (post and eql(path, "/api/transitions")) return s.transitionsPut(req);
        if (post and eql(path, "/api/lists")) return s.listsChange(req);
        if (get and eql(path, "/api/import")) return s.importGet(req);
        if (post and eql(path, "/api/import")) return s.importRun(req, target[path.len..]);
        if (get and std.mem.startsWith(u8, path, "/track/")) return s.track(req, deckOf(path["/track/".len..]) orelse return badDeck(req));
        if (get and std.mem.startsWith(u8, path, "/stems/")) return s.stemWave(req, deckOf(path["/stems/".len..]) orelse return badDeck(req));
        if (get and std.mem.startsWith(u8, path, "/sections/")) return s.sectionList(req, deckOf(path["/sections/".len..]) orelse return badDeck(req));
        if (post and std.mem.startsWith(u8, path, "/upload/")) return s.upload(req, deckOf(path["/upload/".len..]) orelse return badDeck(req));
        if (get or req.head.method == .HEAD) return s.file(req, if (path.len <= 1) "index.html" else path[1..]);
        return text(req, .method_not_allowed, "method not allowed");
    }

    // WebSocket

    fn webSocket(s: *Server, req: *Request, key: []const u8, who: guard.Who) !void {
        var ws = try req.respondWebSocket(.{ .key = key });
        try ws.flush();
        // The push task is the only writer while this one reads; it closes a forgotten phone's.
        var gone: std.atomic.Value(bool) = .init(false);
        var push = try s.io.concurrent(pushState, .{ s, &ws, who, &gone });
        const err = while (true) {
            const msg = ws.readSmallMessage() catch |err| break err;
            if (gone.load(.acquire)) break error.ConnectionClose;
            if (msg.opcode == .text) s.command(msg.data);
        };
        push.cancel(s.io) catch {};
        if (err == error.ConnectionClose and !gone.load(.acquire)) ws.writeMessage("", .connection_close) catch {};
        return error.WebSocketClosed;
    }

    fn pushState(s: *Server, ws: *http.Server.WebSocket, who: guard.Who, gone: *std.atomic.Value(bool)) Io.Cancelable!void {
        var buf: [8192]u8 = undefined;
        var sent: [2]StemsSent = .{ .{}, .{} };
        defer for (&sent) |*x| x.deinit(s.gpa);
        var out: Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        var ends: std.ArrayList(usize) = .empty;
        defer ends.deinit(s.gpa);
        var tick: u32 = 0;
        while (true) : (tick +%= 1) {
            if (who == .phone and tick % 30 == 0 and !s.guard.paired(who.phone)) {
                gone.store(true, .release);
                ws.writeMessage("", .connection_close) catch {};
                return;
            }
            var w: Io.Writer = .fixed(&buf);
            out.clearRetainingCapacity();
            ends.clearRetainingCapacity();
            s.writeState(&w, .{ .sent = &sent, .out = &out, .ends = &ends }) catch |err| {
                log.err("state: {t}", .{err});
                return;
            };
            ws.writeMessage(w.buffered(), .text) catch return;
            var from: usize = 0;
            for (ends.items) |end| {
                ws.writeMessage(out.written()[from..end], .binary) catch return;
                from = end;
            }
            try s.io.sleep(.fromMilliseconds(33), .awake);
        }
    }

    /// The blocks of a deck's stems a connection has had.
    const StemsSent = struct {
        shown: u32 = 0,
        stems: ?*const seyir.engine.Stems = null,
        bits: []u64 = &.{},

        fn deinit(x: *StemsSent, gpa: Allocator) void {
            gpa.free(x.bits);
            x.* = .{};
        }
    };

    /// Binary messages to follow a state message, each ending at one of `ends`.
    const Pieces = struct {
        sent: *[2]StemsSent,
        out: *Io.Writer.Allocating,
        ends: *std.ArrayList(usize),
    };

    /// Under `e.lock`: deck `d`'s stems waveform where split since the last
    /// message, a message per run of blocks: kind 1, deck, parts, 0, then
    /// u32s (little endian) track as shown, points, rate (f32), from, count,
    /// then each part's `count` points (`StemWave`).
    fn stemPieces(s: *Server, d: u1, t: ?*seyir.engine.Track, p: Pieces) !void {
        const Stems = seyir.engine.Stems;
        const x = &p.sent[d];
        const st = if (t) |tr| tr.stems.load(.acquire) else null;
        const now = s.tracks_shown[d].load(.monotonic);
        if (st != x.stems or now != x.shown) {
            x.deinit(s.gpa);
            x.shown = now;
            if (st) |y| {
                x.bits = try s.gpa.alloc(u64, (Stems.blocks(y.len()) + 63) / 64);
                @memset(x.bits, 0);
            }
            x.stems = st;
        }
        const y = st orelse return;
        const wave = y.wave;
        if (wave.points == 0) return;
        const per = Stems.block / seyir.analysis.envelope_hop;
        const n = Stems.blocks(y.len());
        const whole = y.complete.load(.acquire);
        const fresh = struct {
            fn f(z: *const Stems, all: bool, bits: []const u64, k: usize) bool {
                return bits[k / 64] & (@as(u64, 1) << @intCast(k % 64)) == 0 and (all or z.has(k));
            }
        }.f;
        var k: usize = 0;
        while (k < n) {
            if (!fresh(y, whole, x.bits, k)) {
                k += 1;
                continue;
            }
            const k0 = k;
            while (k < n and fresh(y, whole, x.bits, k)) : (k += 1) x.bits[k / 64] |= @as(u64, 1) << @intCast(k % 64);
            const from = k0 * per;
            const to = @min(k * per, wave.points);
            if (to <= from) continue;
            const w = &p.out.writer;
            try w.writeAll(&.{ 1, @as(u8, d), @intCast(seyir.analysis.StemWave.names.len), 0 });
            for ([_]u32{ now, @intCast(wave.points), @bitCast(wave.rate), @intCast(from), @intCast(to - from) }) |v| try w.writeInt(u32, v, .little);
            for (0..seyir.analysis.StemWave.names.len) |i| try w.writeAll(wave.part(i)[from..to]);
            try p.ends.append(s.gpa, p.out.written().len);
        }
    }

    const Command = struct {
        type: enum { play, pause, gain, trim, pitch, keylock, sync, handover, seek, eq, filter, fx, stem, stem_preset, pad_mode, rack, paddle, sound, scratch, scratch_feel, technique_page, xfade, master, quantize, stem_echo, level_match, cue, hotcue, hotcue_clear, loop, loop_scale, loop_in, loop_out, reloop, bar, bar_one, jump, load, unload, double, plan, plan_cancel, plan_ride, analysis, sections, bpm_range, record },
        deck: ?enum { a, b } = null,
        value: ?f32 = null,
        on: ?bool = null,
        /// A jump lands at once, on `at` itself, instead of on the next beat.
        now: bool = false,
        secs: ?f32 = null,
        band: ?enum { low, mid, high } = null,
        fx: ?seyir.fx.Kind = null,
        beats: ?f32 = null,
        /// `rack`: the slot, 0 to 5; none for every armed one. `sound`: the
        /// scratch pad's.
        slot: ?u8 = null,
        /// `rack`: steps longer the beats go, or shorter when negative.
        /// `technique_page`: pages on, or back when negative.
        step: ?i8 = null,
        pads: ?PadMode = null,
        /// `rack` with `fx` and no slot: that effect among the favourites or not.
        fav: ?bool = null,
        stem: ?seyir.engine.Stem = null,
        preset: ?seyir.engine.StemPreset = null,
        kind: ?seyir.plan.Kind = null,
        /// Beats of a deck's grid.
        at: ?f64 = null,
        entry: ?f64 = null,
        /// A file on the host, for testing without uploads.
        path: ?[]const u8 = null,
        /// What `analysis` starts (`on`) or stops.
        pass: ?Library.Pass = null,
        /// `sections`: the deck's track's, as the DJ made them; none goes
        /// back to those found.
        list: ?[]const Mine = null,
        /// `sections`: the deck's track as the page saw it (`DeckState.track`).
        track: ?u32 = null,
        /// `bpm_range`: the tempos the library shows, whole bpm.
        range: ?[2]u32 = null,
        /// `plan` of kind custom: the id of one of the transitions kept.
        transition: ?[]const u8 = null,
        /// `plan` of kind scratch: its techniques (scratch.zig), in turn,
        /// repeated to take up `beats`.
        session: ?[]const []const u8 = null,
        /// `record`: the file's name, without its extension.
        name: ?[]const u8 = null,
        /// `scratch`: the technique held for the deck; none lets go.
        technique: ?[]const u8 = null,
        /// `scratch_feel`: how fast the deck's technique's strokes go and
        /// how far each takes the record, 1 as written.
        velocity: ?f32 = null,
        length: ?f32 = null,
    };

    const Mine = struct { start: f32, label: []const u8 = "" };

    pub fn command(s: *Server, json: []const u8) void {
        var buf: [16384]u8 = undefined;
        var fba: std.heap.FixedBufferAllocator = .init(&buf);
        const c = std.json.parseFromSliceLeaky(Command, fba.allocator(), json, .{ .ignore_unknown_fields = true }) catch |err| {
            log.warn("bad command {s}: {t}", .{ json, err });
            return;
        };
        s.apply(c) catch |err| log.warn("bad command {s}: {t}", .{ json, err });
    }

    fn apply(s: *Server, c: Command) !void {
        const e = s.engine;
        switch (c.type) {
            .xfade => return e.setXfade(c.value orelse return error.MissingValue),
            .master => return e.setMaster(c.value orelse return error.MissingValue),
            .quantize => return e.quantize.store(c.on orelse return error.MissingValue, .monotonic),
            .stem_echo => return s.setStemEcho(c.on orelse return error.MissingValue),
            .level_match => return s.setLevelMatch(c.on orelse return error.MissingValue),
            .plan_cancel => return e.cancelPlan(),
            // value: how far through by hand, 0 to 1; none: on by its beats
            .plan_ride => return e.ridePlan(c.value),
            .analysis => return s.setAnalysis(c.pass orelse return error.MissingValue, c.on orelse return error.MissingValue),
            .bpm_range => return s.setBpmRange(c.range orelse return error.MissingValue),
            .rack => return s.setRack(c),
            .sound => return s.loadSound(@intFromEnum(c.deck orelse return error.MissingDeck), c.slot orelse return error.MissingValue),
            .record => return s.setRecord(c.on orelse return error.MissingValue, c.name),
            else => {},
        }
        const d: u1 = @intFromEnum(c.deck orelse return error.MissingDeck);
        const deck = &e.decks[d];
        switch (c.type) {
            // on: false pauses, so one button can toggle
            .play => e.play(d, c.on orelse true),
            .pause => e.play(d, false),
            .gain => deck.setGain(c.value orelse return error.MissingValue),
            .trim => deck.setTrim(c.value orelse return error.MissingValue),
            .pitch => deck.setPitch(c.value orelse return error.MissingValue),
            .keylock => deck.keylock.store(c.on orelse return error.MissingValue, .monotonic),
            .sync => e.setSync(d, c.on orelse return error.MissingValue),
            // value: beats of the leader's the tempo glides over
            .handover => e.handover(d, c.value orelse return error.MissingValue),
            .seek => e.seekSecs(d, c.secs orelse return error.MissingValue),
            // on: pressed or released
            .cue => e.cue(d, c.on orelse return error.MissingValue),
            // value: the slot, 1 to 8
            .hotcue => e.hotCue(d, try slot(c.value), false),
            .hotcue_clear => e.hotCue(d, try slot(c.value), true),
            // value: beats
            .loop => e.loop(d, c.value orelse return error.MissingValue),
            // value: times as long, the loop that plays (½, 2)
            .loop_scale => e.scaleLoop(d, c.value orelse return error.MissingValue),
            .loop_in => e.loopIn(d),
            .loop_out => e.loopOut(d),
            .reloop => e.reloop(d),
            // value: beats bar 1 moves later, -1 or 1
            .bar => e.shiftBar(d, std.math.lossyCast(i8, c.value orelse return error.MissingValue)),
            // at: the grid beat that is bar 1 from there on; on false drops it
            .bar_one => e.barOne(d, c.at orelse return error.MissingValue, c.on orelse true),
            // at: the grid beat to go on from, on the deck's next beat, or
            // now from it (cued there if stopped); none drops the jump waiting
            .jump => e.barJump(d, c.at, c.now),
            // value: -1 (low-pass closed) to 1 (high-pass open), 0 off
            .filter => deck.setFilter(c.value orelse return error.MissingValue),
            .stem => deck.setStem(c.stem orelse return error.MissingStem, c.value orelse return error.MissingValue),
            .stem_preset => deck.toggleStemPreset(c.preset orelse return error.MissingValue),
            .pad_mode => s.setPadMode(d, c.pads orelse return error.MissingValue),
            // on: the deck's paddle, its armed effects on or off
            .paddle => s.rack.engage(s.io, &e.decks, d, c.on orelse return error.MissingValue),
            // fx: which; any of on, value (amount, 0 to 1) and beats
            .fx => {
                if (c.on == null and c.value == null and c.beats == null) return error.MissingValue;
                deck.setFx(c.fx orelse return error.MissingFx, c.on, c.value, c.beats);
            },
            .eq => deck.setEq(@intFromEnum(c.band orelse return error.MissingValue), c.value orelse return error.MissingValue),
            .load => {
                const path = try s.gpa.dupe(u8, c.path orelse return error.MissingValue);
                s.tasks.concurrent(s.io, loadPath, .{ s, d, s.ask(d), path }) catch {
                    s.gpa.free(path);
                    return error.NoThread;
                };
            },
            .unload => s.unload(d),
            .double => _ = s.double(d),
            .sections => try s.editSections(d, c.track, c.list),
            // deck: the one coming in; at: the outgoing deck's bar, none
            // for its next; entry: the incoming deck's bar landing there;
            // beats: how long both play
            .plan => {
                const kind = c.kind orelse return error.MissingKind;
                var beats: f64 = c.beats orelse if (kind == .cut) 0 else return error.MissingValue;
                const shape: seyir.plan.Shape = switch (kind) {
                    .custom => try s.transition(c.transition orelse return error.MissingValue),
                    .scratch => .{ .session = try session(c.session orelse return error.MissingValue, beats) },
                    else => .{},
                };
                // Whole techniques: as long as they take.
                if (kind == .scratch) beats = seyir.scratch.length(&shape.session);
                e.startPlan(.{
                    .kind = kind,
                    .to = d,
                    .at = c.at,
                    .entry = c.entry orelse return error.MissingValue,
                    .beats = beats,
                    .shape = &shape,
                });
            },
            .xfade, .master, .quantize, .stem_echo, .level_match, .plan_cancel, .plan_ride, .analysis, .bpm_range, .rack, .sound, .record => unreachable,
            .scratch_feel => deck.setScratchFeel(c.velocity, c.length),
            .technique_page => s.stepTechniquePage(d, c.step orelse 1),
            .scratch => deck.scratch.store(if (c.technique) |t| seyir.scratch.find(t) orelse return error.BadTechnique else seyir.scratch.none, .monotonic),
        }
    }

    /// Techniques `names` to take up `beats` before a bar the record is let
    /// go on: none that ends the track.
    fn session(names: []const []const u8, beats: f64) !seyir.scratch.Session {
        var ids: [seyir.scratch.max_session]u8 = undefined;
        if (names.len == 0 or names.len > ids.len) return error.BadSession;
        for (names, ids[0..names.len]) |n, *id| {
            id.* = seyir.scratch.find(n) orelse return error.NoSuchTechnique;
            if (seyir.scratch.library[id.*].out) return error.BadSession;
        }
        return seyir.scratch.fill(ids[0..names.len], beats);
    }

    /// Kept transition `id`'s shape.
    fn transition(s: *Server, id: []const u8) !seyir.plan.Shape {
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const d = s.config_dir orelse return error.NoTransitions;
        const json = try seyir.transitions.load(arena.allocator(), s.io, d);
        return try seyir.transitions.find(arena.allocator(), json, id) orelse error.NoSuchTransition;
    }

    /// The scratch techniques, as scratch.zig writes them.
    fn scratchesGet(s: *Server, req: *Request) !void {
        const body = try std.json.Stringify.valueAlloc(s.gpa, seyir.scratch.library, .{});
        defer s.gpa.free(body);
        return respondJson(req, body);
    }

    /// The scratch sounds kept, the first `bank.len` by name onto the pads.
    fn findSounds(s: *Server, config_dir: []const u8) void {
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const p = std.fmt.bufPrint(&buf, "{s}/{s}", .{ config_dir, seyir.bank.dir }) catch return;
        var dir = Io.Dir.cwd().openDir(s.io, p, .{ .iterate = true }) catch return;
        defer dir.close(s.io);
        var names: std.ArrayList([]u8) = .empty;
        defer names.deinit(s.gpa);
        var it = dir.iterate();
        while (it.next(s.io) catch null) |x| if (x.kind == .file and seyir.bank.audio(x.name)) {
            const n = s.gpa.dupe(u8, x.name) catch break;
            names.append(s.gpa, n) catch {
                s.gpa.free(n);
                break;
            };
        };
        std.mem.sort([]u8, names.items, {}, struct {
            fn lt(_: void, a: []u8, b: []u8) bool {
                return std.ascii.lessThanIgnoreCase(a, b);
            }
        }.lt);
        for (names.items, 0..) |n, i| {
            if (i >= seyir.bank.len) {
                s.gpa.free(n);
                continue;
            }
            s.sound_names[i] = n;
            _ = s.bank_mask.fetchOr(@as(u8, 1) << @intCast(i), .monotonic);
        }
    }

    /// Deck `d`'s pads play `mode`, here and on the Rane; a technique they
    /// held lets go.
    /// The deck's pads `by` pages of techniques on, round from the last to the first.
    pub fn stepTechniquePage(s: *Server, d: u1, by: i32) void {
        const n: i32 = seyir.scratch.pad_pages;
        s.technique_page[d].store(@intCast(@mod(@as(i32, s.technique_page[d].load(.monotonic)) + by, n)), .monotonic);
    }

    pub fn setPadMode(s: *Server, d: u1, mode: PadMode) void {
        if (s.pad_mode[d].swap(mode, .monotonic) == .techniques and mode != .techniques)
            s.engine.decks[d].scratch.store(seyir.scratch.none, .monotonic);
    }

    /// Pad `at`'s sound onto deck `d` as its track; not over a track playing.
    pub fn loadSound(s: *Server, d: u1, at: u8) !void {
        if (at >= seyir.bank.len) return error.BadSlot;
        const dir = s.config_dir orelse return error.NoConfig;
        if (s.engine.decks[d].playing.load(.monotonic) and s.deck_sound[d].load(.monotonic) == no_sound)
            return log.warn("deck {c} is playing: stop it to load a scratch sound", .{@as(u8, 'a') + @as(u8, d)});
        var buf: [std.fs.max_path_bytes]u8 = undefined;
        const path = blk: {
            s.sound_lock.lockUncancelable(s.io);
            defer s.sound_lock.unlock(s.io);
            const n = s.sound_names[at] orelse return;
            break :blk try std.fmt.bufPrint(&buf, "{s}/{s}/{s}", .{ dir, seyir.bank.dir, n });
        };
        s.loadFile(d, path);
    }

    /// The pad of the sound at `path`, if it is one.
    fn soundOf(s: *Server, path: []const u8) u8 {
        const dir = s.config_dir orelse return no_sound;
        const folder = std.fs.path.dirname(path) orelse return no_sound;
        if (!std.mem.eql(u8, std.fs.path.dirname(folder) orelse "", dir) or !std.mem.eql(u8, std.fs.path.basename(folder), seyir.bank.dir)) return no_sound;
        s.sound_lock.lockUncancelable(s.io);
        defer s.sound_lock.unlock(s.io);
        for (s.sound_names, 0..) |n, i| if (n) |x| if (std.mem.eql(u8, x, std.fs.path.basename(path))) return @intCast(i);
        return no_sound;
    }

    /// A file sent as the body, `?name=` its name: kept in the scratch
    /// folder, into the bank's slot of that name, else its first empty one.
    fn soundAdd(s: *Server, req: *Request, query: []const u8) !void {
        const d = s.config_dir orelse return text(req, .not_found, "no config folder");
        var raw_buf: [256]u8 = undefined;
        const raw = queryParam(query, "name") orelse return text(req, .bad_request, "expected ?name=");
        if (raw.len > raw_buf.len) return text(req, .bad_request, "name too long");
        @memcpy(raw_buf[0..raw.len], raw);
        var name_buf: [128]u8 = undefined;
        const name = fileName(std.Uri.percentDecodeInPlace(raw_buf[0..raw.len]), &name_buf);
        if (!seyir.bank.audio(name)) return text(req, .unsupported_media_type, "not a sound file");
        const at: u8 = blk: {
            s.sound_lock.lockUncancelable(s.io);
            defer s.sound_lock.unlock(s.io);
            for (s.sound_names, 0..) |n, i| if (n) |x| if (std.ascii.eqlIgnoreCase(x, name)) break :blk @intCast(i);
            for (s.sound_names, 0..) |n, i| if (n == null) break :blk @intCast(i);
            return text(req, .conflict, "the bank is full: take a sound out first");
        };
        var buf: [4096]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        const body = r.allocRemaining(s.gpa, .limited(seyir.bank.max_bytes)) catch |err| switch (err) {
            error.StreamTooLong => return text(req, .payload_too_large, "too long for a scratch sound"),
            else => return err,
        };
        defer s.gpa.free(body);
        var decoded = seyir.decode.memory(s.gpa, s.io, body, name) catch |err| return text(req, .unsupported_media_type, @errorName(err));
        decoded.deinit(s.gpa);
        var path_buf: [std.fs.max_path_bytes]u8 = undefined;
        const folder = try std.fmt.bufPrint(&path_buf, "{s}/{s}", .{ d, seyir.bank.dir });
        const cwd = Io.Dir.cwd();
        cwd.createDirPath(s.io, folder) catch |err| log.warn("scratch sound not kept: {t}", .{err});
        var file_buf: [std.fs.max_path_bytes]u8 = undefined;
        const file_path = try std.fmt.bufPrint(&file_buf, "{s}/{s}", .{ folder, name });
        cwd.writeFile(s.io, .{ .sub_path = file_path, .data = body }) catch |err| return text(req, .internal_server_error, @errorName(err));
        {
            const owned = try s.gpa.dupe(u8, name);
            s.sound_lock.lockUncancelable(s.io);
            defer s.sound_lock.unlock(s.io);
            if (s.sound_names[at]) |old| s.gpa.free(old);
            s.sound_names[at] = owned;
        }
        _ = s.bank_mask.fetchOr(@as(u8, 1) << @intCast(at), .monotonic);
        log.info("scratch sound {d}: {s}", .{ at + 1, name });
        var out: [32]u8 = undefined;
        return respondJson(req, try std.fmt.bufPrint(&out, "{{\"slot\":{d}}}", .{at}));
    }

    /// `{"slot": n}`: that sound out of the bank and its file deleted.
    fn soundForget(s: *Server, req: *Request) !void {
        var buf: [256]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        var body_buf: [256]u8 = undefined;
        var w: Io.Writer = .fixed(&body_buf);
        _ = r.streamRemaining(&w) catch return text(req, .payload_too_large, "body too large");
        var fba_buf: [512]u8 = undefined;
        var fba: std.heap.FixedBufferAllocator = .init(&fba_buf);
        const c = std.json.parseFromSliceLeaky(struct { slot: u8 }, fba.allocator(), w.buffered(), .{ .ignore_unknown_fields = true }) catch
            return text(req, .bad_request, "expected {\"slot\": n}");
        if (c.slot >= seyir.bank.len) return text(req, .bad_request, "no such slot");
        const name = blk: {
            s.sound_lock.lockUncancelable(s.io);
            defer s.sound_lock.unlock(s.io);
            const n = s.sound_names[c.slot] orelse return text(req, .not_found, "no sound there");
            s.sound_names[c.slot] = null;
            break :blk n;
        };
        defer s.gpa.free(name);
        _ = s.bank_mask.fetchAnd(~(@as(u8, 1) << @intCast(c.slot)), .monotonic);
        // A deck keeps it loaded, as a track.
        for (&s.deck_sound) |*x| _ = x.cmpxchgStrong(c.slot, no_sound, .monotonic, .monotonic);
        if (s.config_dir) |d| {
            var path_buf: [std.fs.max_path_bytes]u8 = undefined;
            const p = try std.fmt.bufPrint(&path_buf, "{s}/{s}/{s}", .{ d, seyir.bank.dir, name });
            Io.Dir.cwd().deleteFile(s.io, p) catch |err| log.warn("{s}: {t}", .{ p, err });
        }
        return respondJson(req, "{}");
    }

    fn transitionsGet(s: *Server, req: *Request) !void {
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const d = s.config_dir orelse return respondJson(req, "[]");
        return respondJson(req, try seyir.transitions.load(arena.allocator(), s.io, d));
    }

    /// The page's whole list of transitions, kept for the next launch.
    fn transitionsPut(s: *Server, req: *Request) !void {
        const d = s.config_dir orelse return text(req, .not_found, "no config folder");
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var buf: [1024]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        const body = try a.alloc(u8, seyir.transitions.max_bytes);
        var w: Io.Writer = .fixed(body);
        _ = r.streamRemaining(&w) catch return text(req, .payload_too_large, "body too large");
        seyir.transitions.save(a, s.io, d, w.buffered()) catch |err| {
            log.warn("transitions not kept: {t}", .{err});
            return text(req, .bad_request, "bad transitions");
        };
        _ = s.tr_gen.fetchAdd(1, .monotonic);
        return respondJson(req, "{}");
    }

    fn slot(value: ?f32) !u3 {
        const v = value orelse return error.MissingValue;
        if (!(v >= 1 and v <= seyir.engine.hot_cues)) return error.BadSlot;
        return @intFromFloat(v - 1);
    }

    /// Decodes, analyses and loads `path` onto deck `d`, in the background.
    pub fn loadFile(s: *Server, d: u1, path: []const u8) void {
        const p = s.gpa.dupe(u8, path) catch return;
        s.tasks.concurrent(s.io, loadPath, .{ s, d, s.ask(d), p }) catch s.gpa.free(p);
    }

    /// Instant double: deck `d` gets the other deck's track, then goes on
    /// from where that one is, playing if it plays, at its pitch. Not while
    /// `d` plays.
    pub fn double(s: *Server, d: u1) bool {
        const lib = s.library orelse return false;
        if (s.engine.decks[d].playing.load(.monotonic)) {
            log.warn("deck {c} is playing: stop it to double", .{@as(u8, 'a') + @as(u8, d)});
            return false;
        }
        const id = s.lib_ids[1 - d].load(.monotonic);
        if (id == lib_none or id >= lib.len()) return false;
        const path = s.gpa.dupe(u8, lib.path(id)) catch return false;
        const gen = s.ask(d);
        s.doubles[d].store(gen, .monotonic);
        s.tasks.concurrent(s.io, loadPath, .{ s, d, gen, path }) catch {
            s.gpa.free(path);
            return false;
        };
        return true;
    }

    /// Deck `d`'s load `gen` is all decoded: if it was a double, the deck
    /// goes on from the other's place.
    pub fn wholeIn(s: *Server, d: u1, gen: u64) void {
        if (s.doubles[d].cmpxchgStrong(gen, 0, .monotonic, .monotonic) != null) return;
        if (s.asked[d].load(.monotonic) != gen) return;
        const o = 1 - d;
        if (s.lib_ids[o].load(.monotonic) != s.lib_ids[d].load(.monotonic)) return;
        const from = &s.engine.decks[o];
        const to = &s.engine.decks[d];
        to.setPitch(from.pitch.load(.monotonic));
        to.keylock.store(from.keylock.load(.monotonic), .monotonic);
        s.engine.double(d);
        log.info("deck {c}: a double of deck {c}", .{ @as(u8, 'a') + @as(u8, d), @as(u8, 'a') + @as(u8, o) });
    }

    /// Empties deck `d` unless it plays, dropping a load still on its way;
    /// its marks are saved first.
    fn unload(s: *Server, d: u1) void {
        s.deck_locks[d].lockUncancelable(s.io);
        defer s.deck_locks[d].unlock(s.io);
        if (s.engine.decks[d].playing.load(.monotonic)) return;
        _ = s.ask(d);
        s.flushMarks();
        s.engine.unload(d);
        if (s.stream) |*x| x.drop(d);
        s.lib_ids[d].store(lib_none, .monotonic);
        s.deck_sound[d].store(no_sound, .monotonic);
        _ = s.loads[d].fetchAdd(1, .monotonic);
        s.shown(d);
    }

    /// A load of deck `d` asked for: its number, as `load` takes it.
    fn ask(s: *Server, d: u1) u64 {
        return s.asked[d].fetchAdd(1, .monotonic) + 1;
    }

    fn loadPath(s: *Server, d: u1, gen: u64, path: []u8) void {
        defer s.gpa.free(path);
        if (Library.isStream(path)) return s.loadStream(d, gen, path);
        s.loadFrom(d, gen, .{ .lib = path, .file = path });
    }

    fn loadFrom(s: *Server, d: u1, gen: u64, from: streamload.Src) void {
        const streamed = streamload.load(s, d, gen, from) catch |err| switch (err) {
            error.Replaced => return,
            else => return log.err("{s}: {t}", .{ from.lib, err }),
        };
        if (streamed) return;
        const t0 = Io.Timestamp.now(s.io, .awake);
        const name = std.fs.path.basename(from.lib);
        var decoded = (if (from.bytes) |b| seyir.decode.memory(s.gpa, s.io, b, name) else seyir.decode.file(s.gpa, s.io, from.file.?)) catch |err| return log.err("{s}: {t}", .{ from.lib, err });
        defer decoded.deinit(s.gpa);
        const old = seyir.marks.decodedId(decoded.samples, decoded.channels, decoded.sample_rate);
        const id = (if (from.bytes) |b| seyir.marks.trackIdOf(s.io, b) else seyir.marks.trackId(s.io, from.file.?)) catch old;
        s.adoptKept(old, id);
        _ = s.load(d, gen, decoded, id, name, t0) catch |err| switch (err) {
            error.Replaced => return,
            else => return log.err("{s}: {t}", .{ from.lib, err }),
        };
        s.landed(d, from.lib);
        s.wholeIn(d, gen);
    }

    /// A server's track onto deck `d`: downloaded, or from the cache, else
    /// whole from its server, the deck showing how far it is; kept in the
    /// cache after if the server allows, else only in memory.
    fn loadStream(s: *Server, d: u1, gen: u64, path: []const u8) void {
        const name = std.fs.path.basename(path);
        const lib = s.library orelse return;
        const i = lib.find(path) orelse return s.fetchFailed(d, gen, name, "not in the library");
        const hash = lib.hashOf(i);
        for ([_]?*AudioCache{ s.downloads, s.audio_cache }) |kept| if (kept) |c| if (c.file(s.gpa, hash)) |p| {
            defer s.gpa.free(p);
            return s.loadFrom(d, gen, .{ .lib = path, .file = p });
        };
        if (lib.reach(i) == .off) return s.fetchFailed(d, gen, name, "server offline");
        const sources = s.sources orelse return s.fetchFailed(d, gen, name, "not followed");
        var p: follow.Progress = .{ .asked = &s.asked[d], .gen = gen };
        {
            s.fetch_lock.lockUncancelable(s.io);
            defer s.fetch_lock.unlock(s.io);
            const f = &s.fetches[d];
            f.gen = gen;
            f.name_len = @min(name.len, f.name_buf.len);
            @memcpy(f.name_buf[0..f.name_len], name[0..f.name_len]);
            f.progress = &p;
            f.failed = "";
        }
        const t0 = Io.Timestamp.now(s.io, .awake);
        const audio = sources.fetch(path, i, &p);
        {
            s.fetch_lock.lockUncancelable(s.io);
            defer s.fetch_lock.unlock(s.io);
            s.fetches[d].progress = null;
        }
        const a = audio catch |err| switch (err) {
            error.Replaced, error.Canceled => return,
            else => {
                log.warn("{s}: {t}", .{ path, err });
                return s.fetchFailed(d, gen, name, switch (err) {
                    error.Refused => "wrong password",
                    error.NotOnServer => "not on the server any more",
                    error.Stalled => "no answer",
                    error.TooBig => "too big",
                    error.OutOfMemory => "out of memory",
                    error.BadStatus, error.NoLength => "server error",
                    error.Truncated, error.EndOfStream, error.ConnectionResetByPeer, error.BrokenPipe => "cut off",
                    else => "server offline",
                });
            },
        };
        defer s.gpa.free(a.bytes);
        log.info("deck {c}: {s} came, {d:.1} MB in {d:.0} ms", .{ @as(u8, 'a') + d, name, @as(f64, @floatFromInt(a.bytes.len)) / 1e6, @as(f64, @floatFromInt(t0.untilNow(s.io, .awake).toNanoseconds())) / 1e6 });
        if (a.keep) if (s.audio_cache) |c| if (hash != 0) c.keep(hash, name, a.bytes);
        s.loadFrom(d, gen, .{ .lib = path, .bytes = a.bytes });
    }

    /// Deck `d` says load `gen` of `name` did not come, and why, a while.
    fn fetchFailed(s: *Server, d: u1, gen: u64, name: []const u8, why: []const u8) void {
        log.warn("deck {c}: {s}: {s}", .{ @as(u8, 'a') + d, name, why });
        s.fetch_lock.lockUncancelable(s.io);
        defer s.fetch_lock.unlock(s.io);
        const f = &s.fetches[d];
        f.gen = gen;
        f.name_len = @min(name.len, f.name_buf.len);
        @memcpy(f.name_buf[0..f.name_len], name[0..f.name_len]);
        f.progress = null;
        f.failed = why;
        f.failed_at = Io.Timestamp.now(s.io, .awake);
    }

    /// Deck `d` got the file at `path` (null: uploaded).
    pub fn landed(s: *Server, d: u1, path: ?[]const u8) void {
        const lib = if (path) |p| if (s.library) |l| l.find(p) orelse lib_none else lib_none else lib_none;
        s.lib_ids[d].store(lib, .monotonic);
        s.deck_sound[d].store(if (path) |p| s.soundOf(p) else no_sound, .monotonic);
        _ = s.loads[d].fetchAdd(1, .monotonic);
    }

    pub const Hint = struct {
        track: ?*const seyir.engine.Track = null,
        serial: u64 = 0,
        bpm: f32 = 0,
        key: ?seyir.analysis.KeyResult = null,
    };

    /// Deck `d`'s track `t`, not analysed yet, has the library's `bpm` and `key`.
    pub fn hint(s: *Server, d: u1, t: *const seyir.engine.Track, bpm: f32, key: ?seyir.analysis.KeyResult) void {
        s.engine.lock.lockUncancelable(s.io);
        defer s.engine.lock.unlock(s.io);
        s.hints[d] = .{ .track = t, .serial = t.serial, .bpm = bpm, .key = key };
    }

    /// Deck `d`'s hint while its track `t` is not analysed. Call with `Engine.lock`.
    fn hintOf(s: *const Server, d: u1, t: ?*const seyir.engine.Track) ?Hint {
        const x = t orelse return null;
        const h = s.hints[d];
        if (h.track != x or h.serial != x.serial or x.analysed.load(.acquire)) return null;
        return h;
    }

    pub fn shown(s: *Server, d: u1) void {
        _ = s.tracks_shown[d].fetchAdd(1, .monotonic);
    }

    /// Puts `t` on deck `d` for load `gen`, the marks of what it held kept:
    /// error.Replaced (`t` destroyed) when a later load was asked,
    /// error.SampleRateChanged (`t` still the caller's) when the output
    /// switched rate.
    pub fn place(s: *Server, d: u1, gen: u64, t: *seyir.engine.Track) !void {
        s.deck_locks[d].lockUncancelable(s.io);
        defer s.deck_locks[d].unlock(s.io);
        if (s.asked[d].load(.monotonic) != gen) {
            t.destroy(s.gpa);
            return error.Replaced;
        }
        s.flushMarks();
        {
            s.engine.lock.lockUncancelable(s.io);
            defer s.engine.lock.unlock(s.io);
            // A track still streaming in has no id yet.
            s.baseline[d] = if (t.id != 0) .{ .id = t.id, .saved = .of(t) } else null;
        }
        try s.engine.load(d, t);
        s.shown(d);
    }

    /// Builds the track at the engine's rate and loads it, rebuilding if the
    /// output switched rate meanwhile. Its stems come meanwhile, from its cue
    /// on. The track may be freed as soon as another load replaces it, so read
    /// it under `engine.lock` only. `gen` is from `ask`: a load asked of the
    /// deck later goes on it instead, error.Replaced.
    /// Files kept for a track under its id from before marks.trackId was
    /// its file's (`old`), moved to its id in every folder the decks use.
    pub fn adoptKept(s: *Server, old: u64, new: u64) void {
        if (old == new) return;
        var moved: usize = 0;
        if (s.marks_dir) |dir| moved += seyir.marks.adopt(s.io, dir, old, new);
        if (s.beats) |c| moved += seyir.marks.adopt(s.io, c.dir, old, new);
        if (s.sections) |c| moved += seyir.marks.adopt(s.io, c.dir, old, new);
        if (s.stems) |c| {
            moved += seyir.marks.adopt(s.io, c.dir, old, new);
            if (c.kept) |k| moved += seyir.marks.adopt(s.io, k, old, new);
        }
        if (moved > 0) log.info("{d} files kept under {x:0>16} now under {x:0>16}", .{ moved, old, new });
    }

    fn load(s: *Server, d: u1, gen: u64, decoded: seyir.track.Decoded, id: u64, name: []const u8, t0: Io.Timestamp) !*seyir.engine.Track {
        const saved: ?seyir.marks.Saved = if (s.marks_dir) |dir| seyir.marks.load(s.gpa, s.io, dir, id) else null;
        errdefer if (s.stream) |*x| x.unload(d, gen);
        // Asked for while the track is built.
        var asking = if (s.stream) |*x| s.io.async(Stream.want, .{ x, d, gen, id, decoded, if (saved) |v| v.cue orelse firstSound(decoded) else firstSound(decoded) }) else null;
        defer if (asking) |*f| f.await(s.io);
        const t = while (true) {
            const t = try seyir.track.build(s.gpa, s.io, decoded, id, name, s.engine.sample_rate.load(.monotonic), if (s.beats) |*c| c.source() else null);
            if (saved) |v| v.apply(t);
            s.place(d, gen, t) catch |err| switch (err) {
                error.SampleRateChanged => {
                    t.destroy(s.gpa);
                    continue;
                },
                else => return err,
            };
            break t;
        };
        log.info("deck {c}: {s} decoded whole, in {d:.0} ms", .{ @as(u8, 'a') + d, name, @as(f64, @floatFromInt(t0.untilNow(s.io, .awake).toNanoseconds())) / 1e6 });
        if (asking) |*f| {
            f.await(s.io);
            asking = null;
            s.stream.?.attach(d, gen, id, t);
        }
        return t;
    }

    /// Seconds into `decoded` its sound starts, as the cue point does.
    fn firstSound(decoded: seyir.track.Decoded) f64 {
        for (decoded.samples, 0..) |x, i| if (@abs(x) > 1e-3) return @as(f64, @floatFromInt(i / decoded.channels)) / @as(f64, @floatFromInt(decoded.sample_rate));
        return 0;
    }

    /// Each deck's stems come from where it plays.
    fn followDecks(s: *Server) void {
        const x = if (s.stream) |*x| x else return;
        for (0..2) |i| {
            const d: u1 = @intCast(i);
            const now = blk: {
                s.engine.lock.lockUncancelable(s.io);
                defer s.engine.lock.unlock(s.io);
                const t = s.engine.loaded[d] orelse break :blk null;
                break :blk .{ t.id, s.engine.positionSecs(d) };
            } orelse continue;
            x.moved(d, now[0], now[1]);
        }
    }

    fn stemsState(s: *Server, d: u1, id: u64) []const u8 {
        const x = if (s.stream) |*x| x else return "unavailable";
        const st = x.state(d);
        return if (st.id == id) @tagName(st.state) else "none";
    }

    // Sections

    /// Each deck's sections: kept ones at once, else found once its stems are
    /// in, a track at a time.
    fn findSections(s: *Server) void {
        const c = if (s.sections) |*c| c else return;
        for (0..2) |i| {
            const d: u1 = @intCast(i);
            const id = blk: {
                s.engine.lock.lockUncancelable(s.io);
                defer s.engine.lock.unlock(s.io);
                const t = s.engine.loaded[d] orelse break :blk null;
                if (t.id == 0 or !t.analysed.load(.acquire)) break :blk null;
                if (s.secs[d].id == t.id and s.secs[d].state != .waiting) break :blk null;
                break :blk t.id;
            } orelse continue;
            const fresh = blk: {
                s.engine.lock.lockUncancelable(s.io);
                defer s.engine.lock.unlock(s.io);
                break :blk s.secs[d].id != id;
            };
            if (fresh) {
                const kept = c.read(s.gpa, s.io, id) catch |err| blk: {
                    log.warn("sections: {t}", .{err});
                    break :blk null;
                };
                s.setSections(d, id, if (kept) |k| .{ .id = id, .state = .ready, .list = k } else .{ .id = id });
                if (kept != null) continue;
            }
            if (!std.mem.eql(u8, s.stemsState(d, id), "ready") or !s.spec.mayRun(.heavy) or s.finding.swap(true, .acquire)) continue;
            s.setSections(d, id, .{ .id = id, .state = .finding });
            s.tasks.concurrent(s.io, sectionsOf, .{ s, d, id }) catch {
                s.finding.store(false, .release);
                s.setSections(d, id, .{ .id = id, .state = .failed });
            };
        }
    }

    /// Deck `d`'s sections become `x` if it still holds track `id`; `x.list`
    /// is the server's then, else freed.
    fn setSections(s: *Server, d: u1, id: u64, x: Secs) void {
        const placed = blk: {
            s.engine.lock.lockUncancelable(s.io);
            defer s.engine.lock.unlock(s.io);
            const t = s.engine.loaded[d] orelse break :blk false;
            if (t.id != id) break :blk false;
            s.gpa.free(s.secs[d].list);
            s.secs[d] = x;
            s.secs_gen[d] +%= 1;
            break :blk true;
        };
        if (!placed) s.gpa.free(x.list);
    }

    /// Deck `d`'s track's sections as the DJ made them, kept with the track;
    /// null goes back to those found. Refused when deck `d` has loaded
    /// another track since the page saw track number `seen`.
    fn editSections(s: *Server, d: u1, seen: ?u32, list: ?[]const Mine) !void {
        const c = if (s.sections) |*c| c else return error.NoSections;
        const id = blk: {
            s.engine.lock.lockUncancelable(s.io);
            defer s.engine.lock.unlock(s.io);
            const t = s.engine.loaded[d] orelse return error.NoTrack;
            if (seen) |n| if (n != s.tracks_shown[d].load(.monotonic)) return error.TrackChanged;
            break :blk t.id;
        };
        // Still streaming in: no id to keep them under yet.
        if (id == 0) return error.NoTrack;
        if (list) |l| {
            var mine: [64]sectioncache.Section = undefined;
            if (l.len == 0 or l.len > mine.len) return error.BadSections;
            for (l, mine[0..l.len]) |x, *m| {
                const known = sectioncache.labelOf(x.label);
                // Unnamed: a label the page does not colour.
                m.* = .{ .start = x.start, .label = known orelse "start", .p = if (known != null) 1 else 0, .strength = 1 };
            }
            try c.keepMine(s.io, id, mine[0..l.len]);
        } else try c.keepMine(s.io, id, null);
        // Found before club names, so found again once the stems are in.
        const fresh = try c.read(s.gpa, s.io, id) orelse {
            for (0..2) |i| s.setSections(@intCast(i), id, .{ .id = id });
            return;
        };
        defer s.gpa.free(fresh);
        for (0..2) |i| {
            const copy = s.gpa.dupe(sectioncache.Section, fresh) catch continue;
            s.setSections(@intCast(i), id, .{ .id = id, .state = .ready, .list = copy });
        }
    }

    /// Under `engine.lock`: deck `d`'s sections as pads, as the page shows
    /// them; as many as `out` holds.
    pub fn padsLocked(s: *const Server, d: u1, out: []sectioncache.Pad) []sectioncache.Pad {
        const t = s.engine.loaded[d] orelse return out[0..0];
        const x = &s.secs[d];
        if (x.id != t.id or x.state != .ready) return out[0..0];
        const g = t.beatGrid();
        if (!g.ok()) return out[0..0];
        const first = firstBar(t) orelse return out[0..0];
        const Bars = struct {
            t: *const seyir.engine.Track,
            pub fn near(b: @This(), secs: f32) f64 {
                const beat = b.t.beatGrid().at(@as(f64, secs) * @as(f64, @floatFromInt(b.t.sample_rate)));
                const bar = b.t.inBar(beat) orelse return beat;
                const start = beat - bar.at;
                return if (bar.at >= bar.len / 2) start + bar.len else start;
            }
        };
        const end = g.at(@floatFromInt(t.frames));
        const last = end - (t.inBar(end) orelse return out[0..0]).at;
        return sectioncache.pads(x.list, Bars{ .t = t }, first, last, out);
    }

    /// The grid beat bar 1 starts on, as the page counts bars: back from the
    /// DJ's first bar 1, else the analysis' first bar moved by the shift.
    fn firstBar(t: *const seyir.engine.Track) ?f64 {
        var one: ?f64 = null;
        for (0..seyir.engine.bar_ones) |i| if (t.barOneBeat(i)) |b| {
            if (one == null or b < one.?) one = b;
        };
        if (one) |o| return @mod(o, @as(f64, @floatFromInt(t.analysis.meter)));
        const dn = t.analysis.downbeats;
        if (dn.len < 2) return null;
        return @as(f64, @floatFromInt(dn[0])) + @as(f64, @floatFromInt(t.marks.bar_shift.load(.monotonic)));
    }

    fn sectionsOf(s: *Server, d: u1, id: u64) void {
        defer s.finding.store(false, .release);
        const c = &s.sections.?;
        var rate: u32 = 0;
        const mono = blk: {
            s.engine.lock.lockUncancelable(s.io);
            defer s.engine.lock.unlock(s.io);
            const t = s.engine.loaded[d] orelse return;
            if (t.id != id) return;
            const m = s.gpa.alloc(f32, t.frames) catch return;
            for (m, 0..) |*v, k| v.* = (t.samples[2 * k] + t.samples[2 * k + 1]) / 2;
            rate = t.sample_rate;
            break :blk m;
        };
        defer s.gpa.free(mono);
        const t0 = Io.Timestamp.now(s.io, .awake);
        const list = c.find(s.gpa, s.io, id, mono, rate) catch |err| {
            log.warn("no sections: {t}", .{err});
            for (0..2) |i| s.setSections(@intCast(i), id, .{ .id = id, .state = .failed });
            return;
        };
        defer s.gpa.free(list);
        log.info("sections in {d:.1} s", .{@as(f64, @floatFromInt(t0.untilNow(s.io, .awake).toNanoseconds())) / 1e9});
        for (0..2) |i| {
            const copy = s.gpa.dupe(sectioncache.Section, list) catch continue;
            s.setSections(@intCast(i), id, .{ .id = id, .state = .ready, .list = copy });
        }
    }

    // Marks

    /// The engine frees the tracks the audio thread let go of only when sent
    /// a command; after a load nothing may follow (330 MB held after six).
    fn freeRetired(s: *Server) void {
        while (true) {
            s.io.sleep(.fromMilliseconds(250), .awake) catch return;
            s.engine.collect();
            s.followDecks();
            s.findSections();
        }
    }

    /// Dropouts into the log, with whether the render was too slow for its
    /// block or the audio thread was woken late.
    fn watchSound(s: *Server) void {
        var was = s.out.stats();
        while (true) {
            s.io.sleep(.fromSeconds(10), .awake) catch return;
            const now = s.out.stats();
            const n = (now.late -| was.late) + (now.underruns -| was.underruns);
            was = now;
            if (n == 0) continue;
            const rt = if (s.out.sched()) |x| x.policy != 0 else true;
            log.warn("the sound dropped out {d}× in 10 s: the render took up to {d:.0}% of its block, callbacks up to {d:.1} ms apart{s}", .{
                n, now.max_load * 100, now.max_gap_ms, if (rt) "" else "; the audio thread has no realtime priority",
            });
        }
    }

    /// A library track a deck plays for a minute goes into the history.
    fn keepHistory(s: *Server) void {
        const lists = s.lists.?;
        var heard: [2]struct { n: u32 = 0, secs: u32 = 0 } = @splat(.{});
        while (true) {
            s.io.sleep(.fromMilliseconds(1000), .awake) catch return;
            for (&heard, 0..) |*h, d| {
                const n = s.loads[d].load(.monotonic);
                if (n != h.n) h.* = .{ .n = n };
                const id = s.lib_ids[d].load(.monotonic);
                if (id == lib_none or !s.engine.decks[d].playing.load(.monotonic)) continue;
                h.secs += 1;
                if (h.secs != 60) continue;
                const now = Io.Clock.real.now(s.io);
                lists.played(id, @intCast(@divFloor(now.nanoseconds, std.time.ns_per_s)));
            }
        }
    }

    /// The set from now into `~/Music/seyir Recordings/<name>.wav`, or no
    /// more. Not with a mixer in hardware: nothing here hears its mix.
    fn setRecord(s: *Server, on: bool, name: ?[]const u8) !void {
        if (!on) return s.recorder.stop();
        const e = s.engine;
        if (e.split.load(.monotonic)) return error.MixedInHardware;
        const home = s.home orelse return error.NoHome;
        var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
        const dir = try std.fmt.bufPrint(&dir_buf, "{s}/Music/{s}", .{ home, seyir.record.folder });
        var name_buf: [120]u8 = undefined;
        const n = fileName(name orelse "", &name_buf);
        try s.recorder.start(dir, n, e.sample_rate.load(.monotonic));
        log.info("recording into {s}/{s}.wav", .{ dir, n });
    }

    /// While recording: the tap into the file, and each track as it is
    /// heard (playing, its fader and the crossfader up) into the tracklist.
    fn keepRecording(s: *Server) void {
        const e = s.engine;
        const r = &s.recorder;
        // The load each deck's track came with, once in the tracklist.
        var noted: [2]?u32 = .{ null, null };
        while (true) {
            s.io.sleep(.fromMilliseconds(100), .awake) catch return;
            const rate = r.rateIf() orelse {
                noted = .{ null, null };
                continue;
            };
            r.pump();
            if (e.split.load(.monotonic) or e.sample_rate.load(.monotonic) != rate) {
                r.stopFor("the output changed");
                continue;
            }
            const xg = seyir.mixer.xfadeGains(e.xfade.load(.monotonic));
            for (&noted, 0..) |*x, d| {
                const k = &e.decks[d];
                const n = s.loads[d].load(.monotonic);
                if (x.* == n or !k.playing.load(.monotonic) or k.gain.load(.monotonic) * xg[d] < 0.1) continue;
                x.* = n;
                var buf: [512]u8 = undefined;
                const id = s.lib_ids[d].load(.monotonic);
                const said = if (s.library) |lib| (if (id != lib_none) lib.credit(id, &buf) else "") else "";
                r.note(if (said.len > 0) said else s.deckName(@intCast(d), &buf)) catch |err| log.warn("tracklist: {t}", .{err});
            }
        }
    }

    /// The file name of deck `d`'s track, in `buf`.
    fn deckName(s: *Server, d: u1, buf: []u8) []const u8 {
        s.engine.lock.lockUncancelable(s.io);
        defer s.engine.lock.unlock(s.io);
        const t = s.engine.loaded[d] orelse return "";
        const n = @min(t.name.len, buf.len);
        @memcpy(buf[0..n], t.name[0..n]);
        return buf[0..n];
    }

    fn keepMarks(s: *Server) void {
        while (true) {
            s.io.sleep(.fromMilliseconds(500), .awake) catch return;
            s.flushMarks();
        }
    }

    /// Saves the marks of each loaded track that changed since loaded or
    /// last saved.
    fn flushMarks(s: *Server) void {
        const dir = s.marks_dir orelse return;
        var todo: [2]?Kept = .{ null, null };
        {
            s.engine.lock.lockUncancelable(s.io);
            defer s.engine.lock.unlock(s.io);
            for (&todo, &s.baseline, s.engine.loaded) |*w, *kept, loaded| {
                const t = loaded orelse continue;
                const b = if (kept.*) |*k| k else continue;
                if (b.id != t.id) continue;
                const now: seyir.marks.Saved = .of(t);
                if (now.eql(b.saved)) continue;
                b.saved = now;
                w.* = b.*;
            }
        }
        for (todo) |w| if (w) |k| seyir.marks.save(s.io, dir, k.id, k.saved) catch |err| log.warn("saving marks: {t}", .{err});
    }

    // State

    const DeckMsg = struct {
        playing: bool,
        gain: f32,
        trim: f32,
        /// Its track's loudness, LUFS, once measured.
        lufs: ?f32,
        pitch: f32,
        keylock: bool,
        sync: bool,
        eq: [3]f32,
        filter: f32,
        fx: FxMsg,
        /// none, splitting, ready, failed or unavailable
        stems: []const u8,
        /// none, waiting (for the stems), finding, ready or failed
        sections: []const u8,
        /// Changes when the sections do: the page asks for them again.
        sections_gen: u32,
        stem_levels: struct { drums: f32, bass: f32, vocals: f32, other: f32 },
        pads: PadMode,
        /// The scratch technique held for it, and how it plays: 1 as written.
        scratch: ?[]const u8,
        scratch_velocity: f32,
        scratch_length: f32,
        /// Which eight techniques its pads hold.
        technique_page: u8,
        /// The pad whose scratch sound the deck has loaded, if one is.
        sound: ?u8,
        loaded: bool,
        /// Changes with the track or its analysis.
        track: u32,
        name: []const u8,
        position_secs: f32,
        /// How fast the position moves, for a display to move it on.
        rate: f32,
        duration_secs: f32,
        bpm: f32,
        key: []const u8,
        camelot: []const u8,
        cue_secs: ?f32,
        hotcues_secs: [seyir.engine.hot_cues]?f32,
        loop_in_secs: ?f32,
        loop_out_secs: ?f32,
        looping: bool,
        /// Beats bar 1 is moved later than the analysis' (modulo 12).
        bar_shift: u8,
        /// The grid beats the DJ made bar 1 (Marks.bar_one), null where unset.
        bar_one: [seyir.engine.bar_ones]?f64,
        /// Beats a bar.
        meter: u8,
        /// The grid beat a jump waits for the next bar to go on from.
        jump_to: ?f32,
        fetch: ?FetchMsg,
        /// Where its track plays from (Library.Reach).
        reach: u8,
    };

    /// A server's track coming: its bytes so far of how many, or why it
    /// did not come.
    const FetchMsg = struct { name: []const u8, got: u64, total: u64, failed: []const u8 };

    const Fetching = struct {
        /// The load it is for; 0: none.
        gen: u64 = 0,
        name_buf: [128]u8 = undefined,
        name_len: usize = 0,
        progress: ?*const follow.Progress = null,
        failed: []const u8 = "",
        failed_at: Io.Timestamp = .zero,
    };

    /// Seconds a fetch that failed says so on its deck.
    const failed_shown_s = 8;

    /// Deck `d`'s fetch, if the page is to show it. Call with `fetch_lock`.
    fn fetchMsg(s: *Server, d: u1) ?FetchMsg {
        const f = &s.fetches[d];
        if (f.gen == 0 or f.gen != s.asked[d].load(.monotonic)) return null;
        const name = f.name_buf[0..f.name_len];
        if (f.progress) |p| return .{ .name = name, .got = p.got.load(.monotonic), .total = p.total.load(.monotonic), .failed = "" };
        if (f.failed.len == 0 or f.failed_at.untilNow(s.io, .awake).toNanoseconds() > failed_shown_s * std.time.ns_per_s) return null;
        return .{ .name = name, .got = 0, .total = 0, .failed = f.failed };
    }

    const FxMsg = std.enums.EnumFieldStruct(seyir.fx.Kind, seyir.fx.Ctl, null);

    fn fxMsg(k: *const seyir.engine.Deck) FxMsg {
        var m: FxMsg = undefined;
        inline for (@typeInfo(seyir.fx.Kind).@"enum".field_names, 0..) |name, i| {
            const c = &k.fx[i];
            @field(m, name) = .{ .on = c.on.load(.monotonic), .amount = c.amount.load(.monotonic), .beats = c.beats.load(.monotonic) };
        }
        return m;
    }

    fn writeState(s: *Server, w: *Io.Writer, pieces: ?Pieces) !void {
        const e = s.engine;
        var device_buf: [256]u8 = undefined;
        const device = s.out.deviceName(&device_buf);
        var key_bufs: [2][32]u8 = undefined;
        var taken_bufs: [2][seyir.plan.controls][]const u8 = undefined;
        var session_names: [seyir.scratch.max_session][]const u8 = undefined;
        var sound_bufs: [seyir.bank.len][128]u8 = undefined;
        var sounds: [seyir.bank.len]?[]const u8 = @splat(null);
        {
            s.sound_lock.lockUncancelable(s.io);
            defer s.sound_lock.unlock(s.io);
            for (s.sound_names, &sounds, &sound_bufs) |n, *o, *b| if (n) |x| {
                const k = @min(x.len, b.len);
                @memcpy(b[0..k], x[0..k]);
                o.* = b[0..k];
            };
        }
        var rec_buf: [256]u8 = undefined;
        const rec = s.recorder.view(&rec_buf);
        // Outside the engine's lock: the library's is taken with it only after.
        var reaches: [2]Library.Reach = @splat(.local);
        if (s.library) |lib| for (&reaches, &s.lib_ids) |*r, *id| {
            const i = id.load(.monotonic);
            if (i != lib_none and i < lib.len()) r.* = lib.reach(i);
        };
        e.lock.lockUncancelable(s.io);
        defer e.lock.unlock(s.io);
        var decks: [2]DeckMsg = undefined;
        for (&decks, &key_bufs, 0..) |*m, *key_buf, i| {
            const d: u1 = @intCast(i);
            const k = &e.decks[d];
            const t = e.loaded[d];
            const known = s.hintOf(d, t);
            const key = if (known) |x| x.key else if (t) |x| x.analysis.key else null;
            m.* = .{
                .playing = k.playing.load(.monotonic),
                .gain = k.gain.load(.monotonic),
                .trim = k.trim.load(.monotonic),
                .lufs = if (t) |x| if (x.analysed.load(.acquire)) if (x.analysis.level) |l| l.lufs else null else null else null,
                .pitch = k.pitch.load(.monotonic),
                .keylock = k.keylock.load(.monotonic),
                .sync = k.sync.load(.monotonic),
                .eq = .{ k.eq[0].load(.monotonic), k.eq[1].load(.monotonic), k.eq[2].load(.monotonic) },
                .filter = k.filter.load(.monotonic),
                .fx = fxMsg(k),
                .stems = if (t) |x| s.stemsState(@intCast(d), x.id) else "none",
                .sections = if (t) |x| if (s.sections != null and s.secs[d].id == x.id) @tagName(s.secs[d].state) else "none" else "none",
                .sections_gen = s.secs_gen[d],
                .stem_levels = .{ .drums = k.stems[0].load(.monotonic), .bass = k.stems[1].load(.monotonic), .vocals = k.stems[2].load(.monotonic), .other = k.stems[3].load(.monotonic) },
                .pads = s.pad_mode[d].load(.monotonic),
                .scratch = blk: {
                    const x = e.decks[d].scratch.load(.monotonic);
                    break :blk if (x < seyir.scratch.library.len) seyir.scratch.library[x].name else null;
                },
                .scratch_velocity = k.scr_speed.load(.monotonic),
                .technique_page = s.technique_page[d].load(.monotonic),
                .scratch_length = k.scr_length.load(.monotonic),
                .sound = blk: {
                    const x = s.deck_sound[d].load(.monotonic);
                    break :blk if (x < seyir.bank.len) x else null;
                },
                .loaded = t != null,
                .track = s.tracks_shown[d].load(.monotonic),
                .name = if (t) |x| x.name else "",
                .position_secs = e.positionSecs(d),
                .rate = k.rate.load(.monotonic),
                .duration_secs = if (t) |x| x.durationSecs() else 0,
                .bpm = if (known) |x| x.bpm else if (t) |x| x.analysis.bpm else 0,
                .key = if (key) |x| try std.fmt.bufPrint(key_buf, "{s} {s}", .{ x.tonic, x.mode }) else "",
                .camelot = if (key) |x| x.camelot else "",
                .cue_secs = markSecs(t, if (t) |x| &x.marks.cue else null),
                .hotcues_secs = undefined,
                .loop_in_secs = markSecs(t, if (t) |x| &x.marks.loop_in else null),
                .loop_out_secs = markSecs(t, if (t) |x| &x.marks.loop_out else null),
                .looping = if (t) |x| x.marks.looping.load(.monotonic) else false,
                .bar_shift = if (t) |x| x.marks.bar_shift.load(.monotonic) else 0,
                .bar_one = undefined,
                .meter = if (t) |x| x.analysis.meter else 4,
                .jump_to = if (std.math.isNan(k.jump_to.load(.monotonic))) null else k.jump_to.load(.monotonic),
                .fetch = blk: {
                    s.fetch_lock.lockUncancelable(s.io);
                    defer s.fetch_lock.unlock(s.io);
                    break :blk s.fetchMsg(d);
                },
                .reach = if (t != null) @intFromEnum(reaches[d]) else 0,
            };
            for (&m.hotcues_secs, 0..) |*h, j| h.* = markSecs(t, if (t) |x| &x.marks.hot[j] else null);
            for (&m.bar_one, 0..) |*h, j| h.* = if (t) |x| x.barOneBeat(j) else null;
            if (pieces) |p| try s.stemPieces(d, t, p);
        }
        try writeJson(w, .{
            .version = @as([]const u8, version),
            .build = @as([]const u8, &s.build),
            .sample_rate = e.sample_rate.load(.monotonic),
            .device = device,
            .xfade = e.xfade.load(.monotonic),
            .master = e.master.load(.monotonic),
            .quantize = e.quantize.load(.monotonic),
            .stem_echo = e.decks[0].stem_echo.load(.monotonic),
            .level_match = e.level_match.load(.monotonic),
            .transitions = s.tr_gen.load(.monotonic),
            .rack = s.rack.view(s.io),
            .sounds = sounds,
            .computer = ComputerMsg{
                .tier = s.spec.tier.load(.acquire),
                .speed = if (s.spec.liveFor(.light) != null) s.spec.speed else null,
                .engine = if (s.spec.liveFor(.light) != null) s.spec.splitter else "",
                .memory_gb = @intCast(s.spec.memory >> 30),
                .need = spec.need,
                .need_gb = spec.memory_needed >> 30,
                .light_gb = spec.memory_light >> 30,
                .live_stems = if (s.stream) |*x| x.liveState() else null,
            },
            .levels = .{ .a = e.meters[0].take(), .b = e.meters[1].take(), .master = e.meters[2].take(), .hot = e.master_hot.load(.monotonic) },
            .decks = .{ .a = decks[0], .b = decks[1] },
            .plan = planMsg(e, &taken_bufs, &session_names),
            .record = .{ .can = !e.split.load(.monotonic), .on = rec.on, .secs = rec.secs, .file = rec.file, .gaps = rec.gaps, .failed = rec.failed },
            .library = if (s.library) |l| @as(?LibraryMsg, .{
                .cursor = opt(l.cursor.load(.monotonic)),
                .row = opt(l.cursor_row.load(.monotonic)),
                .count = l.view_count.load(.monotonic),
                .total = l.total.load(.monotonic),
                .analysed = l.analysed.load(.monotonic),
                .styled = l.styled.load(.monotonic),
                .embedded = l.embedded.load(.monotonic),
                .beats = if (l.prep & Library.Flag.beaten != 0) l.beaten.load(.monotonic) else null,
                .sections = if (l.prep & Library.Flag.sectioned != 0) l.sectioned.load(.monotonic) else null,
                .missing = l.missing.load(.monotonic),
                .scanning = l.scanning.load(.monotonic),
                .off = .{ .analysis = l.stopped(.analysis), .styles = l.stopped(.styles), .beats = l.stopped(.beats), .sections = l.stopped(.sections) },
                .gen = l.gen.load(.monotonic),
                .bpm = l.bpmRange(),
                .decks = .{ opt(s.lib_ids[0].load(.monotonic)), opt(s.lib_ids[1].load(.monotonic)) },
                .lists = if (s.lists) |ls| ls.gen.load(.monotonic) + l.stems_gen.load(.monotonic) + l.down_gen.load(.monotonic) else 0,
            }) else null,
        });
    }

    /// Which models run while a deck plays (spec.zig), and what decided it.
    const ComputerMsg = struct { tier: spec.Tier, speed: ?f32, engine: []const u8, memory_gb: u32, need: f32, need_gb: u64, light_gb: u64, live_stems: ?@import("stemstream.zig").Live };

    /// The plan armed or running: `at` and `beat` in the outgoing deck's
    /// beats, `beat` < 0 until it starts; `taken`, the controls the DJ took.
    const PlanMsg = struct {
        state: seyir.engine.PlanState,
        kind: seyir.plan.Kind,
        to: enum { a, b },
        at: ?f32,
        entry: f64,
        beats: f64,
        beat: f32,
        taken: struct { a: []const []const u8, b: []const []const u8 },
        /// dB: the incoming deck's trim, then its lows, mids and highs.
        match: ?[4]f32,
        /// Kind custom: which of the transitions kept.
        transition: ?[]const u8,
        /// Kind scratch: its techniques, in turn.
        session: ?[]const []const u8,
        /// Where the DJ's hand has it, 0 to 1; null while its beats run it.
        ride: ?f32,
    };

    /// Under `e.lock`.
    fn planMsg(e: *seyir.engine.Engine, bufs: *[2][seyir.plan.controls][]const u8, names: *[seyir.scratch.max_session][]const u8) ?PlanMsg {
        const state = e.plan_state.load(.monotonic);
        const p = e.plan_sent orelse return null;
        if (state == .idle) return null;
        const at = e.plan_at.load(.monotonic);
        const bits = e.plan_taken.load(.monotonic);
        var taken: [2][]const []const u8 = undefined;
        for (bufs, &taken, 0..) |*buf, *t, d| {
            var n: usize = 0;
            for (std.meta.fieldNames(seyir.plan.Control), 0..) |name, c| {
                if (bits >> @intCast(16 * d + c) & 1 == 0) continue;
                buf[n] = name;
                n += 1;
            }
            t.* = buf[0..n];
        }
        return .{
            .state = state,
            .kind = e.plan_kind.load(.monotonic),
            .to = @enumFromInt(p.to),
            .at = if (std.math.isNan(at)) null else at,
            .entry = p.entry,
            .beats = p.beats,
            .beat = e.plan_beat.load(.monotonic),
            .taken = .{ .a = taken[0], .b = taken[1] },
            .match = blk: {
                var m: [4]f32 = undefined;
                for (&m, &e.plan_match) |*x, *v| x.* = v.load(.monotonic);
                break :blk if (std.math.isNan(m[0])) null else m;
            },
            // In the engine's copy: held under the lock while written out.
            .transition = if (e.plan_kind.load(.monotonic) == .custom) std.mem.sliceTo(&e.plan_sent.?.shape.id, 0) else null,
            .session = if (p.kind == .scratch) blk: {
                var n: usize = 0;
                for (p.shape.session) |i| {
                    if (i == seyir.scratch.none) break;
                    names[n] = seyir.scratch.library[i].name;
                    n += 1;
                }
                break :blk names[0..n];
            } else null,
            .ride = blk: {
                const x = e.plan_ride.load(.monotonic);
                break :blk if (std.math.isNan(x)) null else x;
            },
        };
    }

    /// The cursor's track and its row in the view the knobs walk; `count`
    /// rows in it; `gen` changes with anything a row shows, `lists` with
    /// any list.
    const LibraryMsg = struct {
        cursor: ?u32,
        row: ?u32,
        count: u32,
        total: u32,
        analysed: u32,
        styled: u32,
        embedded: u32,
        /// Found ahead, if they are.
        beats: ?u32,
        sections: ?u32,
        missing: u32,
        scanning: bool,
        /// The passes stopped in Settings.
        off: struct { analysis: bool, styles: bool, beats: bool, sections: bool },
        gen: u64,
        /// The tempos shown, whole bpm.
        bpm: [2]u32,
        decks: [2]?u32,
        lists: u64,
    };

    fn opt(id: u32) ?u32 {
        return if (id == lib_none) null else id;
    }

    fn markSecs(t: ?*const seyir.engine.Track, mark: ?*const std.atomic.Value(u64)) ?f32 {
        const v = (mark orelse return null).load(.monotonic);
        if (v == seyir.engine.unset) return null;
        return @floatCast(@as(f64, @floatFromInt(v)) / @as(f64, @floatFromInt(seyir.engine.fp_one)) / @as(f64, @floatFromInt(t.?.sample_rate)));
    }

    fn status(s: *Server, req: *Request) !void {
        var buf: [8192]u8 = undefined;
        var w: Io.Writer = .fixed(&buf);
        try s.writeState(&w, null);
        try respondJson(req, w.buffered());
    }

    // Library

    fn libraryWindow(s: *Server, req: *Request, query: []const u8) !void {
        const lib = s.library orelse return text(req, .not_found, "no library");
        var q_buf: [1024]u8 = undefined;
        const raw = queryParam(query, "q") orelse "";
        if (raw.len > q_buf.len) return text(req, .bad_request, "q too long");
        @memcpy(q_buf[0..raw.len], raw);
        const q = std.Uri.percentDecodeInPlace(q_buf[0..raw.len]);
        const sort = std.meta.stringToEnum(Library.Sort, queryParam(query, "sort") orelse "i") orelse return text(req, .bad_request, "sort?");
        const desc = eql(queryParam(query, "desc") orelse "0", "1");
        const from = std.fmt.parseInt(usize, queryParam(query, "from") orelse "0", 10) catch return text(req, .bad_request, "from?");
        const n = std.fmt.parseInt(usize, queryParam(query, "n") orelse "100", 10) catch return text(req, .bad_request, "n?");
        var members: std.ArrayList(u32) = .empty;
        defer members.deinit(s.gpa);
        const scope: ?Library.Scope = if (eql(queryParam(query, "plan") orelse "", "1")) blk: {
            s.plan_lock.lockUncancelable(s.io);
            defer s.plan_lock.unlock(s.io);
            try members.appendSlice(s.gpa, s.plan_ids.items);
            break :blk .{ .key = 1 << 63 | s.plan_gen, .ids = members.items };
        } else if (queryParam(query, "list")) |x| blk: {
            const lists = s.lists orelse return text(req, .not_found, "no lists");
            const id = std.fmt.parseInt(u32, x, 10) catch return text(req, .bad_request, "list?");
            const key = try lists.members(id, s.gpa, &members) orelse return text(req, .not_found, "no such list");
            break :blk .{ .key = key, .ids = members.items };
        } else if (queryParam(query, "src")) |x| blk: {
            var name_buf: [256]u8 = undefined;
            if (x.len > name_buf.len) return text(req, .bad_request, "src?");
            @memcpy(name_buf[0..x.len], x);
            const name = std.Uri.percentDecodeInPlace(name_buf[0..x.len]);
            break :blk try lib.sourceScope(if (name.len == 0) null else name, &members);
        } else null;
        var out: Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        try lib.window(&out.writer, q, sort, desc, scope, from, @min(n, 1000), &.{ s.lib_ids[0].load(.monotonic), s.lib_ids[1].load(.monotonic) });
        if (!eql(queryParam(query, "walk") orelse "", "0")) lib.stopWalk();
        try respondJson(req, out.written());
    }

    fn listsGet(s: *Server, req: *Request) !void {
        const lists = s.lists orelse return text(req, .not_found, "no lists");
        var out: Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        try lists.json(&out.writer);
        try respondJson(req, out.written());
    }

    fn sourcesGet(s: *Server, req: *Request) !void {
        const sources = s.sources orelse return respondJson(req, "{\"folder\":null,\"servers\":[]}");
        var out: Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        try sources.json(&out.writer);
        try respondJson(req, out.written());
    }

    fn sourcesAdd(s: *Server, req: *Request) !void {
        const sources = s.sources orelse return text(req, .not_found, "no library");
        var buf: [1024]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        var body_buf: [2048]u8 = undefined;
        var body: Io.Writer = .fixed(&body_buf);
        _ = r.streamRemaining(&body) catch return text(req, .payload_too_large, "body too large");
        var fba_buf: [4096]u8 = undefined;
        var fba: std.heap.FixedBufferAllocator = .init(&fba_buf);
        const c = std.json.parseFromSliceLeaky(struct { address: []const u8, password: []const u8 = "" }, fba.allocator(), body.buffered(), .{ .ignore_unknown_fields = true }) catch return text(req, .bad_request, "address?");
        const name = sources.add(c.address, c.password) catch |err| return text(req, .bad_request, switch (err) {
            error.Refused => "wrong password",
            error.AlreadyFollowed => "already followed",
            error.NotASeyirServer => "not a seyir server",
            error.UnknownHostName, error.ConnectionRefused, error.NetworkUnreachable, error.HostUnreachable => "no answer",
            else => @errorName(err),
        });
        var out: Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        try out.writer.print("{{\"name\":{f}}}", .{std.json.fmt(name, .{})});
        try respondJson(req, out.written());
    }

    fn sourcesShow(s: *Server, req: *Request) !void {
        const sources = s.sources orelse return text(req, .not_found, "no library");
        var buf: [1024]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        var body_buf: [1024]u8 = undefined;
        var body: Io.Writer = .fixed(&body_buf);
        _ = r.streamRemaining(&body) catch return text(req, .payload_too_large, "body too large");
        var fba_buf: [2048]u8 = undefined;
        var fba: std.heap.FixedBufferAllocator = .init(&fba_buf);
        const c = std.json.parseFromSliceLeaky(struct { name: []const u8, shown: bool }, fba.allocator(), body.buffered(), .{ .ignore_unknown_fields = true }) catch return text(req, .bad_request, "name, shown?");
        sources.show(c.name, c.shown) catch |err| return text(req, .not_found, @errorName(err));
        try respondJson(req, "{}");
    }

    fn listsChange(s: *Server, req: *Request) !void {
        const lists = s.lists orelse return text(req, .not_found, "no lists");
        var buf: [1024]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        var body_buf: [1024]u8 = undefined;
        var body: Io.Writer = .fixed(&body_buf);
        _ = r.streamRemaining(&body) catch return text(req, .payload_too_large, "body too large");
        var fba_buf: [4096]u8 = undefined;
        var fba: std.heap.FixedBufferAllocator = .init(&fba_buf);
        const c = std.json.parseFromSliceLeaky(struct {
            op: enum { new, rename, delete, add, remove, stems, download, serato },
            list: ?u32 = null,
            kind: ?@import("lists.zig").Kind = null,
            name: ?[]const u8 = null,
            track: ?u32 = null,
            on: bool = true,
        }, fba.allocator(), body.buffered(), .{ .ignore_unknown_fields = true }) catch return text(req, .bad_request, "bad change");
        const missing = "list, kind, name or track missing";
        const list = c.list orelse if (c.op == .new) 0 else return text(req, .bad_request, missing);
        switch (c.op) {
            .new => {
                const id = lists.create(c.kind orelse return text(req, .bad_request, missing), c.name orelse "") catch |err| return listError(req, err);
                var b: [32]u8 = undefined;
                return respondJson(req, try std.fmt.bufPrint(&b, "{{\"id\":{d}}}", .{id}));
            },
            .rename => lists.rename(list, c.name orelse "") catch |err| return listError(req, err),
            .delete => lists.remove(list) catch |err| return listError(req, err),
            .add => if (!(lists.add(list, c.track orelse return text(req, .bad_request, missing)) catch |err| return listError(req, err)))
                return text(req, .conflict, "already there"),
            .remove => lists.drop(list, c.track orelse return text(req, .bad_request, missing)) catch |err| return listError(req, err),
            .stems => lists.setStems(list, c.on) catch |err| return listError(req, err),
            .download => lists.setDownload(list, c.on) catch |err| return listError(req, err),
            .serato => return s.toSerato(req, lists, list),
        }
        try text(req, .ok, "ok");
    }

    fn listError(req: *Request, err: anyerror) !void {
        return text(req, .bad_request, switch (err) {
            error.EmptyName => "a name, please",
            error.ReadOnly => "another seyir keeps the lists",
            error.HistoryIsKept => "the history is what played",
            error.NoSuchList => "no such list",
            error.NoSuchTrack => "no such track",
            else => @errorName(err),
        });
    }

    fn libraryPick(s: *Server, req: *Request, query: []const u8) !void {
        const lib = s.library orelse return text(req, .not_found, "no library");
        const i = std.fmt.parseInt(u32, queryParam(query, "i") orelse return text(req, .bad_request, "i?"), 10) catch return text(req, .bad_request, "i?");
        if (i >= lib.len()) return text(req, .bad_request, "no such track");
        lib.pick(i);
        if (queryParam(query, "deck")) |name| {
            const d = deckOf(name) orelse return badDeck(req);
            if (s.engine.decks[d].playing.load(.monotonic)) return text(req, .conflict, "deck is playing: stop it to load");
            if (lib.reach(i) == .off) return text(req, .conflict, "its server is offline");
            log.info("deck {c} ← {s}", .{ @as(u8, 'a') + d, lib.name(i) });
            s.loadFile(d, lib.path(i));
        }
        try text(req, .ok, "ok");
    }

    fn journey(s: *Server, req: *Request, query: []const u8) !void {
        const lib = s.library orelse return text(req, .not_found, "no library");
        const i = std.fmt.parseInt(u32, queryParam(query, "i") orelse return text(req, .bad_request, "i?"), 10) catch return text(req, .bad_request, "i?");
        if (i >= lib.len()) return text(req, .bad_request, "no such track");
        const n = std.fmt.parseInt(usize, queryParam(query, "n") orelse "5", 10) catch return text(req, .bad_request, "n?");
        var course: Library.Course = .{};
        inline for (.{ "go", "key", "vocals", "fresh", "tempo" }) |name| if (queryParam(query, name)) |v| {
            @field(course, name) = std.meta.stringToEnum(@TypeOf(@field(course, name)), v) orelse return text(req, .bad_request, name ++ "?");
        };
        if (queryParam(query, "style")) |raw| if (raw.len > 0) {
            var buf: [256]u8 = undefined;
            if (raw.len > buf.len) return text(req, .bad_request, "style?");
            @memcpy(buf[0..raw.len], raw);
            // A style no track has: no picks rather than any style.
            course.style = lib.styleId(std.Uri.percentDecodeInPlace(buf[0..raw.len])) orelse return respondJson(req, "{\"root\":null,\"picks\":[]}");
        };
        var played: std.ArrayList(u32) = .empty;
        defer played.deinit(s.gpa);
        var not: std.ArrayList(u32) = .empty;
        defer not.deinit(s.gpa);
        for (&s.lib_ids) |*x| {
            const id = x.load(.monotonic);
            if (id != lib_none) try not.append(s.gpa, id);
        }
        if (s.lists) |ls| {
            const now = Io.Clock.real.now(s.io);
            _ = try ls.tonight(@intCast(@divFloor(now.nanoseconds, std.time.ns_per_s)), s.gpa, &not);
            if (course.fresh != .any) try ls.everPlayed(s.gpa, &played);
        }
        course.played = played.items;
        if (queryParam(query, "not")) |x| {
            var it = std.mem.tokenizeScalar(u8, x, ',');
            while (it.next()) |v| try not.append(s.gpa, std.fmt.parseInt(u32, v, 10) catch continue);
        }
        var out: Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        var picks: std.ArrayList(u32) = .empty;
        defer picks.deinit(s.gpa);
        const walk = eql(queryParam(query, "walk") orelse "", "1");
        try lib.journey(&out.writer, i, course, not.items, std.math.clamp(n, 1, 12), if (walk) &picks else null);
        if (walk) try lib.setWalk(picks.items);
        try respondJson(req, out.written());
    }

    /// GET /api/words?t=TEXT: the crate the words make, as `words.zig`
    /// reads them and `Library.plan` orders it: {name, n, vocals, key,
    /// unread, parts: [{styles, query, go, pool, loose, picks}], picks: [row, …]}.
    fn words(s: *Server, req: *Request, query: []const u8) !void {
        const lib = s.library orelse return text(req, .not_found, "no library");
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const raw = try a.dupe(u8, queryParam(query, "t") orelse "");
        std.mem.replaceScalar(u8, raw, '+', ' ');
        const said = std.Uri.percentDecodeInPlace(raw);
        const sw = try lib.styleWords(a);
        const folded = try a.alloc([]const u8, sw.len);
        for (folded, sw) |*f, x| f.* = x[0];
        const read = try words_mod.read(a, said, folded);
        const parts = try a.alloc(Library.Part, read.parts.len);
        for (parts, read.parts, 0..) |*p, wp, k| {
            const n = read.n / read.parts.len + @intFromBool(k < read.n % read.parts.len);
            p.* = .{ .query = wp.query, .styles = wp.styles, .n = n, .arc = try arcOf(a, wp.go, n) };
        }
        var not: std.ArrayList(u32) = .empty;
        for (&s.lib_ids) |*x| {
            const id = x.load(.monotonic);
            if (id != lib_none) try not.append(a, id);
        }
        var played: std.ArrayList(u32) = .empty;
        if (s.lists) |ls| {
            const now = Io.Clock.real.now(s.io);
            _ = try ls.tonight(@intCast(@divFloor(now.nanoseconds, std.time.ns_per_s)), a, &not);
            if (read.fresh != .any) try ls.everPlayed(a, &played);
        }
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(lib.gpa);
        const got = try a.alloc(Library.PartOut, parts.len);
        @memset(got, .{});
        try lib.plan(&ids, .{ .parts = parts, .key = read.key, .vocals = read.vocals, .fresh = read.fresh, .played = played.items }, not.items, got);
        {
            s.plan_lock.lockUncancelable(s.io);
            defer s.plan_lock.unlock(s.io);
            s.plan_ids.clearRetainingCapacity();
            try s.plan_ids.appendSlice(s.gpa, ids.items);
            s.plan_gen += 1;
        }

        var out: Io.Writer.Allocating = .init(a);
        var js: std.json.Stringify = .{ .writer = &out.writer };
        try js.beginObject();
        try js.objectField("name");
        try js.write(read.name);
        try js.objectField("n");
        try js.write(read.n);
        try js.objectField("vocals");
        try js.write(@tagName(read.vocals));
        try js.objectField("key");
        try js.write(@tagName(read.key));
        try js.objectField("unread");
        try js.write(read.unread);
        try js.objectField("parts");
        try js.beginArray();
        for (read.parts, got) |wp, g| {
            try js.beginObject();
            try js.objectField("styles");
            try js.beginArray();
            for (wp.styles) |st| for (sw) |x| if (std.mem.eql(u8, x[0], st)) {
                try js.write(x[1]);
                break;
            };
            try js.endArray();
            try js.objectField("query");
            try js.write(wp.query);
            try js.objectField("go");
            try js.write(@tagName(wp.go));
            try js.objectField("pool");
            try js.write(g.pool);
            try js.objectField("loose");
            try js.write(g.loose);
            try js.objectField("picks");
            try js.write(g.picks);
            try js.endObject();
        }
        try js.endArray();
        try js.objectField("picks");
        try js.beginWriteRaw();
        try lib.rowsJson(&out.writer, ids.items);
        js.endWriteRaw();
        try js.endObject();
        try respondJson(req, out.written());
    }

    /// POST /api/words/keep {"name"}: the crate the words made last, kept
    /// as a crate by that name: {"id"}.
    fn wordsKeep(s: *Server, req: *Request) !void {
        const lists = s.lists orelse return text(req, .not_found, "no lists");
        var buf: [1024]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        var body_buf: [1024]u8 = undefined;
        var body: Io.Writer = .fixed(&body_buf);
        _ = r.streamRemaining(&body) catch return text(req, .payload_too_large, "body too large");
        var fba_buf: [2048]u8 = undefined;
        var fba: std.heap.FixedBufferAllocator = .init(&fba_buf);
        const c = std.json.parseFromSliceLeaky(struct { name: []const u8 }, fba.allocator(), body.buffered(), .{ .ignore_unknown_fields = true }) catch return text(req, .bad_request, "name?");
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(s.gpa);
        {
            s.plan_lock.lockUncancelable(s.io);
            defer s.plan_lock.unlock(s.io);
            try ids.appendSlice(s.gpa, s.plan_ids.items);
        }
        if (ids.items.len == 0) return text(req, .bad_request, "no crate to keep");
        const id = lists.create(.crate, c.name) catch |err| return listError(req, err);
        _ = lists.addAll(id, ids.items) catch |err| return listError(req, err);
        var b: [32]u8 = undefined;
        return respondJson(req, try std.fmt.bufPrint(&b, "{{\"id\":{d}}}", .{id}));
    }

    /// The list as a Serato crate on each drive its tracks are on (serato.zig).
    fn toSerato(s: *Server, req: *Request, lists: *Lists, id: u32) !void {
        const lib = s.library orelse return text(req, .not_found, "no library");
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var ids: std.ArrayList(u32) = .empty;
        const name = try lists.named(id, a, &ids) orelse return text(req, .not_found, "no such list");
        if (ids.items.len == 0) return text(req, .bad_request, "an empty list");
        // Serato plays files: a server's tracks stay out.
        var files: std.ArrayList([]const u8) = .empty;
        for (ids.items) |t| {
            const p = lib.path(t);
            if (!Library.isStream(p)) try files.append(a, try a.dupe(u8, p));
        }
        if (files.items.len == 0) return text(req, .bad_request, "only servers' tracks: Serato cannot play them");
        const paths = files.items;
        const crate = try serato.safeName(a, name);
        var drives = serato.write(s.gpa, s.io, s.home orelse "", "/Volumes/", crate, paths) catch |err| return text(req, .conflict, switch (err) {
            error.CrateExists => "Serato has a crate by that name already",
            error.BadName => "a name Serato cannot keep",
            else => @errorName(err),
        });
        defer serato.freeDrives(s.gpa, &drives);
        var out: Io.Writer.Allocating = .init(a);
        for (drives.items) |d| if (d.tracks > 0) {
            const rest = if (std.mem.startsWith(u8, d.serato, "/Volumes/")) d.serato["/Volumes/".len..] else "";
            const at = if (rest.len > 0) rest[0 .. std.mem.indexOfScalar(u8, rest, '/') orelse rest.len] else "Mac";
            try out.writer.print("{s}{s} {d}", .{ if (out.written().len > 0) ", " else "Serato: ", at, d.tracks });
        };
        if (out.written().len == 0) return text(req, .conflict, "no Serato library on those drives");
        log.info("serato crate \"{s}\": {s}", .{ crate, out.written() });
        try text(req, .ok, out.written());
    }

    fn importGet(s: *Server, req: *Request) !void {
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var out: Io.Writer.Allocating = .init(a);
        var js: std.json.Stringify = .{ .writer = &out.writer };
        try js.beginObject();
        try js.objectField("serato");
        try js.beginArray();
        for (try serato.places(a, s.io, s.home orelse "", "/Volumes/")) |p| {
            try js.beginObject();
            try js.objectField("dir");
            try js.write(p.dir);
            try js.objectField("crates");
            try js.write((try serato.crates(a, s.io, p)).len);
            try js.endObject();
        }
        try js.endArray();
        try js.endObject();
        try respondJson(req, out.written());
    }

    fn importRun(s: *Server, req: *Request, query: []const u8) !void {
        const lib = s.library orelse return text(req, .not_found, "no library");
        const from = queryParam(query, "from") orelse "";
        const grid = eql(queryParam(query, "grid") orelse "", "1");
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const batch = if (eql(from, "serato")) blk: {
            const at = try serato.places(a, s.io, s.home orelse "", "/Volumes/");
            if (at.len == 0) return text(req, .not_found, "no Serato library here");
            break :blk try import_.fromSerato(a, s.io, lib, at);
        } else if (eql(from, "rekordbox")) blk: {
            var buf: [4096]u8 = undefined;
            const r = try req.readerExpectContinue(&buf);
            const xml = r.allocRemaining(a, .limited(1 << 30)) catch |err| switch (err) {
                error.StreamTooLong => return text(req, .payload_too_large, "file too large"),
                else => return err,
            };
            break :blk import_.fromRekordbox(a, xml) catch return text(req, .bad_request, "not a rekordbox.xml: in rekordbox, File › Export Collection in xml format");
        } else return text(req, .bad_request, "from serato or rekordbox");
        const r = try import_.apply(.{
            .gpa = s.gpa,
            .io = s.io,
            .lib = lib,
            .lists = s.lists,
            .marks = s.marks_dir,
            .deck = .{ .ctx = s, .take = importOnDeck },
        }, batch, grid);
        log.info("import from {s}: {d} crates (+{d} tracks), {d} tracks marked ({d} hot cues, {d} cues, {d} loops, {d} bar 1s), {d} not in the library", .{ from, r.crates, r.added, r.tracks, r.hot, r.cues, r.loops, r.bar_ones, r.missing });
        var out: Io.Writer.Allocating = .init(a);
        try std.json.Stringify.value(r, .{}, &out.writer);
        try respondJson(req, out.written());
    }

    /// A deck's track takes the marks imported for it, and keeps them.
    fn importOnDeck(ctx: *anyopaque, id: u64, f: import_.Found, grid: bool, r: *import_.Report) bool {
        const s: *Server = @ptrCast(@alignCast(ctx));
        const dir = s.marks_dir orelse return false;
        const saved = blk: {
            s.engine.lock.lockUncancelable(s.io);
            defer s.engine.lock.unlock(s.io);
            for (s.engine.loaded, &s.baseline) |loaded, *kept| {
                const t = loaded orelse continue;
                if (t.id != id) continue;
                var now: seyir.marks.Saved = .of(t);
                if (!import_.merge(&now, f, grid, r)) return true;
                now.apply(t);
                if (kept.*) |*k| if (k.id == id) {
                    k.saved = now;
                };
                break :blk now;
            }
            return false;
        };
        seyir.marks.save(s.io, dir, id, saved) catch |err| log.warn("saving marks: {t}", .{err});
        return true;
    }

    fn placesGet(s: *Server, req: *Request) !void {
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const list = try s.knownPlaces(a);
        var out: Io.Writer.Allocating = .init(a);
        var js: std.json.Stringify = .{ .writer = &out.writer };
        try js.beginObject();
        try js.objectField("playing");
        try js.write(s.anyPlaying());
        try js.objectField("places");
        try js.beginArray();
        for (list, 0..) |x, j| {
            const dir = std.fs.path.dirname(x.path) orelse "";
            const where = if (std.mem.startsWith(u8, dir, "/Volumes/"))
                dir["/Volumes/".len..]
            else if (s.home) |h| (if (std.mem.startsWith(u8, dir, h) and (dir.len == h.len or dir[h.len] == '/')) try std.fmt.allocPrint(a, "~{s}", .{dir[h.len..]}) else dir) else dir;
            const here = if (Io.Dir.cwd().access(s.io, x.path, .{})) true else |_| false;
            try js.write(.{
                .path = x.path,
                .name = std.fs.path.basename(x.path),
                .where = where,
                .tracks = x.tracks,
                .here = here,
                .on = j == 0 and s.library_root != null,
            });
        }
        try js.endArray();
        try js.endObject();
        try respondJson(req, out.written());
    }

    /// The library open first, the ones opened before, ~/Music, then the
    /// libraries on the disks connected.
    fn knownPlaces(s: *Server, a: Allocator) ![]places.Place {
        const kept = if (s.places_file) |f| places.load(a, s.io, f) catch &.{} else &.{};
        var list: std.ArrayList(places.Place) = .empty;
        if (s.library_root) |r| try list.append(a, .{ .path = r, .tracks = if (s.library) |l| l.total.load(.monotonic) else null });
        const music: []const u8 = if (s.home) |h| try std.fs.path.join(a, &.{ h, "Music" }) else "";
        var also: std.ArrayList(places.Place) = .empty;
        try also.append(a, .{ .path = music });
        try places.onDisks(a, s.io, &also);
        for ([_][]const places.Place{ kept, also.items }) |part| for (part) |x| {
            if (x.path.len == 0) continue;
            for (list.items) |y| {
                if (eql(x.path, y.path)) break;
            } else try list.append(a, x);
        };
        return list.items;
    }

    fn anyPlaying(s: *Server) bool {
        for (&s.engine.decks) |*d| if (d.playing.load(.monotonic)) return true;
        return false;
    }

    /// {"path"} or {"choose": true} (a folder dialog on this Mac): that
    /// folder becomes the library, seyir starting again on it.
    fn placesPick(s: *Server, req: *Request) !void {
        const file_path = s.places_file orelse return text(req, .not_found, "no config folder");
        var buf: [1024]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        var body_buf: [std.fs.max_path_bytes + 64]u8 = undefined;
        var body: Io.Writer = .fixed(&body_buf);
        _ = r.streamRemaining(&body) catch return text(req, .payload_too_large, "body too large");
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        const c = std.json.parseFromSliceLeaky(struct { path: ?[]const u8 = null, choose: bool = false }, a, body.buffered(), .{ .ignore_unknown_fields = true }) catch return text(req, .bad_request, "bad pick");
        if (s.anyPlaying()) return text(req, .conflict, "a deck is playing: stop it to switch");
        var chosen = c.path orelse "";
        if (c.choose) {
            const res = std.process.run(a, s.io, .{ .argv = &.{ "osascript", "-e", "POSIX path of (choose folder with prompt \"seyir library\" default location (path to music folder))" } }) catch |err| return text(req, .internal_server_error, @errorName(err));
            if (!res.term.success()) return respondJson(req, "{\"restart\":false}");
            chosen = std.mem.trim(u8, res.stdout, " \r\n");
        }
        while (chosen.len > 1 and chosen[chosen.len - 1] == '/') chosen = chosen[0 .. chosen.len - 1];
        if (!std.fs.path.isAbsolute(chosen)) return text(req, .bad_request, "path?");
        var dir = Io.Dir.cwd().openDir(s.io, chosen, .{}) catch return text(req, .not_found, "no such folder");
        dir.close(s.io);
        if (s.library_root) |x| if (eql(x, chosen)) return respondJson(req, "{\"restart\":false}");
        const list = try s.knownPlaces(a);
        var first: places.Place = .{ .path = chosen };
        for (list) |x| if (eql(x.path, chosen)) {
            first.tracks = x.tracks;
        };
        places.save(s.io, file_path, first, list) catch |err| return text(req, .internal_server_error, @errorName(err));
        log.info("library → {s}: starting again", .{chosen});
        s.restart.store(true, .release);
        try respondJson(req, "{\"restart\":true}");
        // Wakes `serve` from its accept.
        const self: Io.net.IpAddress = .{ .ip4 = .loopback(s.port) };
        if (self.connect(s.io, .{ .mode = .stream })) |x| x.close(s.io) else |_| {}
    }

    /// Stops seyir as the menu bar's Quit does, from a page.
    fn quit(s: *Server, req: *Request) !void {
        log.info("quit from a page", .{});
        s.quitting.store(true, .release);
        try respondJson(req, "{}");
        // Wakes `serve` from its accept.
        const self: Io.net.IpAddress = .{ .ip4 = .loopback(s.port) };
        if (self.connect(s.io, .{ .mode = .stream })) |x| x.close(s.io) else |_| {}
    }

    fn styles(s: *Server, req: *Request) !void {
        const lib = s.library orelse return text(req, .not_found, "no library");
        var out: Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        try lib.styleCounts(&out.writer);
        try respondJson(req, out.written());
    }

    fn tonight(s: *Server, req: *Request) !void {
        const lib = s.library orelse return text(req, .not_found, "no library");
        const ls = s.lists orelse return respondJson(req, "{\"first\":null,\"last\":null,\"energy\":[]}");
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(s.gpa);
        const now = Io.Clock.real.now(s.io);
        const span = try ls.tonight(@intCast(@divFloor(now.nanoseconds, std.time.ns_per_s)), s.gpa, &ids);
        var out: Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        const w = &out.writer;
        if (span) |x| try w.print("{{\"first\":{d},\"last\":{d},\"energy\":", .{ x[0], x[1] }) else try w.writeAll("{\"first\":null,\"last\":null,\"energy\":");
        try lib.energies(w, ids.items);
        try w.writeByte('}');
        try respondJson(req, out.written());
    }

    fn libraryAlike(s: *Server, req: *Request, query: []const u8) !void {
        const lib = s.library orelse return text(req, .not_found, "no library");
        const i = std.fmt.parseInt(u32, queryParam(query, "i") orelse return text(req, .bad_request, "i?"), 10) catch return text(req, .bad_request, "i?");
        const bpm = std.fmt.parseFloat(f32, queryParam(query, "bpm") orelse return text(req, .bad_request, "bpm?")) catch return text(req, .bad_request, "bpm?");
        const key = @import("library.zig").camelotCode(queryParam(query, "key") orelse "");
        const not = if (queryParam(query, "not")) |x| std.fmt.parseInt(u32, x, 10) catch lib_none else lib_none;
        const n = if (queryParam(query, "n")) |x| std.math.clamp(std.fmt.parseInt(usize, x, 10) catch 5, 1, 20) else 5;
        const Lib = @import("library.zig").Library;
        var on: Lib.Aspects = .initMany(&.{ .sound, .key });
        if (queryParam(query, "on")) |x| {
            on = .{};
            var it = std.mem.splitScalar(u8, x, ',');
            while (it.next()) |a| if (std.meta.stringToEnum(Lib.Aspect, a)) |v| on.insert(v);
            if (on.count() == 0) on.insert(.sound);
        }
        var out: Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        try lib.alike(&out.writer, i, bpm, key, not, n, on);
        try respondJson(req, out.written());
    }

    fn libraryTrack(s: *Server, req: *Request, query: []const u8) !void {
        const lib = s.library orelse return text(req, .not_found, "no library");
        const i = std.fmt.parseInt(u32, queryParam(query, "i") orelse return text(req, .bad_request, "i?"), 10) catch return text(req, .bad_request, "i?");
        var out: Io.Writer.Allocating = .init(s.gpa);
        defer out.deinit();
        try lib.info(&out.writer, i);
        try respondJson(req, out.written());
    }

    fn libraryPeek(s: *Server, req: *Request, query: []const u8) !void {
        const lib = s.library orelse return text(req, .not_found, "no library");
        const i = std.fmt.parseInt(u32, queryParam(query, "i") orelse return text(req, .bad_request, "i?"), 10) catch return text(req, .bad_request, "i?");
        if (i >= lib.len()) return text(req, .bad_request, "no such track");
        const id = lib.audio(i);
        if (id == 0) return text(req, .not_found, "not found ahead yet");
        const beats = if (s.beats) |*c| c else return text(req, .not_found, "no beats");
        const saved = if (s.marks_dir) |d| seyir.marks.load(s.gpa, s.io, d, id) else null;
        const secs = if (s.sections) |*c| c.read(s.gpa, s.io, id) catch null else null;
        defer if (secs) |x| s.gpa.free(x);
        var body: Io.Writer.Allocating = .init(s.gpa);
        defer body.deinit();
        if (queryParam(query, "wave") != null) {
            var decoded = seyir.decode.file(s.gpa, s.io, lib.path(i)) catch |err| return text(req, .unsupported_media_type, @errorName(err));
            defer decoded.deinit(s.gpa);
            var a = try seyir.track.analyse(s.gpa, s.io, decoded, id, beats.source(), null);
            defer a.deinit(s.gpa);
            try writePeek(&body.writer, lib.name(i), &a.analysis, saved, secs);
        } else {
            var buf: [32]u8 = undefined;
            var n = try seyir.netbeats.read(s.gpa, s.io, beats.dir, std.fmt.bufPrint(&buf, "{x:0>16}.beats", .{id}) catch unreachable) orelse
                return text(req, .not_found, "no beats kept");
            defer n.deinit(s.gpa);
            if (n.beats.len < 2) return text(req, .not_found, "no beats kept");
            if (beats.sections) |dir| n.peaks = beatcache.peaksOf(s.gpa, s.io, dir, id);
            // Till the last beat and one more: the audio's own end is not known undecoded.
            const last = n.beats[n.beats.len - 1];
            var a = seyir.track.unanalysed(44100, @floatCast(last + (last - n.beats[n.beats.len - 2])));
            defer a.deinit(s.gpa);
            try a.useBeats(s.gpa, n);
            try writePeek(&body.writer, lib.name(i), &a, saved, secs);
        }
        try respondJson(req, body.written());
    }

    fn writePeek(w: *Io.Writer, name: []const u8, a: *const seyir.analysis.Analysis, saved: ?seyir.marks.Saved, secs: ?[]const sectioncache.Section) !void {
        const m = saved orelse seyir.marks.Saved{};
        try writeJson(w, .{
            .name = name,
            .duration_secs = a.duration_secs,
            .bpm = a.bpm,
            .bar_shift = m.bar_shift,
            .bar_one = m.bar_one,
            .analysis = a.*,
            .sections = secs orelse &.{},
        });
    }

    // Tracks

    fn writeTrack(w: *Io.Writer, t: *const seyir.engine.Track) !void {
        const a = &t.analysis;
        var key_buf: [32]u8 = undefined;
        try writeJson(w, .{
            .name = t.name,
            .duration_secs = t.durationSecs(),
            .bpm = a.bpm,
            .key = try std.fmt.bufPrint(&key_buf, "{s} {s}", .{ a.key.tonic, a.key.mode }),
            .camelot = a.key.camelot,
            // Nothing draws from the 6000-point waveform: a third of the size.
            .analysis = blk: {
                var x = a.*;
                x.waveform = &.{};
                break :blk x;
            },
        });
    }

    fn track(s: *Server, req: *Request, d: u1) !void {
        var body: Io.Writer.Allocating = .init(s.gpa);
        defer body.deinit();
        {
            s.engine.lock.lockUncancelable(s.io);
            defer s.engine.lock.unlock(s.io);
            const t = s.engine.loaded[d] orelse return text(req, .not_found, "no track loaded");
            try writeTrack(&body.writer, t);
        }
        try respondJson(req, body.written());
    }

    /// How loud each stem of the deck's track is over time, once all in.
    fn stemWave(s: *Server, req: *Request, d: u1) !void {
        var body: Io.Writer.Allocating = .init(s.gpa);
        defer body.deinit();
        {
            s.engine.lock.lockUncancelable(s.io);
            defer s.engine.lock.unlock(s.io);
            const t = s.engine.loaded[d] orelse return text(req, .not_found, "no track loaded");
            const st = t.stems.load(.acquire) orelse return text(req, .not_found, "no stems");
            if (!st.complete.load(.acquire) or st.wave.points == 0) return text(req, .not_found, "stems still coming");
            try writeJson(&body.writer, st.wave);
        }
        try respondJson(req, body.written());
    }

    fn sectionList(s: *Server, req: *Request, d: u1) !void {
        var body: Io.Writer.Allocating = .init(s.gpa);
        defer body.deinit();
        {
            s.engine.lock.lockUncancelable(s.io);
            defer s.engine.lock.unlock(s.io);
            const t = s.engine.loaded[d] orelse return text(req, .not_found, "no track loaded");
            const x = s.secs[d];
            if (x.id != t.id or x.state != .ready) return text(req, .not_found, "no sections yet");
            try writeJson(&body.writer, x.list);
        }
        try respondJson(req, body.written());
    }

    fn upload(s: *Server, req: *Request, d: u1) !void {
        const gen = s.ask(d);
        var boundary_buf: [80]u8 = undefined;
        // Copied: the head's strings die once the body is read.
        const boundary = try std.fmt.bufPrint(&boundary_buf, "\r\n--{s}", .{
            multipartBoundary(req.head.content_type orelse "") orelse return text(req, .bad_request, "expected multipart/form-data"),
        });
        var buf: [4096]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        const body = r.allocRemaining(s.gpa, .limited(max_upload)) catch |err| switch (err) {
            error.StreamTooLong => return text(req, .payload_too_large, "file too large"),
            else => return err,
        };
        defer s.gpa.free(body);
        const part = multipartFile(body, boundary) orelse return text(req, .bad_request, "no file field");

        const t0 = Io.Timestamp.now(s.io, .awake);
        var decoded = seyir.decode.memory(s.gpa, s.io, part.data, part.name) catch |err|
            return text(req, .unsupported_media_type, @errorName(err));
        defer decoded.deinit(s.gpa);
        const old = seyir.marks.decodedId(decoded.samples, decoded.channels, decoded.sample_rate);
        const id = seyir.marks.trackIdOf(s.io, part.data) catch old;
        s.adoptKept(old, id);
        var json: Io.Writer.Allocating = .init(s.gpa);
        defer json.deinit();
        {
            const t = s.load(d, gen, decoded, id, part.name, t0) catch |err| switch (err) {
                error.Replaced => return text(req, .conflict, "replaced by another load"),
                else => return err,
            };
            s.landed(d, null);
            s.engine.lock.lockUncancelable(s.io);
            defer s.engine.lock.unlock(s.io);
            // Another upload may have replaced it already.
            if (s.engine.loaded[d] == t) try writeTrack(&json.writer, t);
        }
        if (json.written().len == 0) return text(req, .conflict, "replaced by another load");
        try respondJson(req, json.written());
    }

    // Devices

    fn devices(s: *Server, req: *Request) !void {
        var arena: std.heap.ArenaAllocator = .init(s.gpa);
        defer arena.deinit();
        const List = struct {
            arena: Allocator,
            names: std.ArrayList([]const u8) = .empty,
            fn add(l: *@This(), dev: output.Device) void {
                l.names.append(l.arena, l.arena.dupe(u8, dev.name) catch return) catch {};
            }
        };
        var l: List = .{ .arena = arena.allocator() };
        const r = output.list(&l, List.add);
        if (r != 0) return text(req, .internal_server_error, output.errorText(r));
        var name_buf: [256]u8 = undefined;
        var body: Io.Writer.Allocating = .init(s.gpa);
        defer body.deinit();
        try writeJson(&body.writer, .{ .devices = l.names.items, .current = s.out.deviceName(&name_buf) });
        try respondJson(req, body.written());
    }

    /// Where phones go: HTTPS by the name of the LAN address now, once
    /// named, else by the address itself, as phones can't resolve `.local`.
    fn lanUrl(s: *Server, buf: *[256]u8) []const u8 {
        var ip_buf: [15]u8 = undefined;
        const ip = lan.address(&ip_buf) orelse return s.address;
        {
            s.https.lock.lockUncancelable(s.io);
            defer s.https.lock.unlock(s.io);
            if (s.https.url_len > 0 and std.mem.eql(u8, s.https.ip[0..s.https.ip_len], ip)) {
                @memcpy(buf[0..s.https.url_len], s.https.url[0..s.https.url_len]);
                return buf[0..s.https.url_len];
            }
        }
        return std.fmt.bufPrint(buf, "http://{s}:{d}", .{ ip, s.port }) catch s.address;
    }

    /// By the LAN address alone, short enough to type.
    fn plainUrl(s: *Server, buf: *[256]u8) []const u8 {
        var ip_buf: [15]u8 = undefined;
        const ip = lan.address(&ip_buf) orelse return s.address;
        return std.fmt.bufPrint(buf, "http://{s}:{d}", .{ ip, s.port }) catch s.address;
    }

    fn pairState(s: *Server, req: *Request, who: guard.Who) !void {
        _ = s;
        return respondJson(req, switch (who) {
            .desk => "{\"paired\":true,\"desk\":true}",
            .phone => "{\"paired\":true,\"desk\":false}",
            .none => "{\"paired\":false,\"desk\":false}",
        });
    }

    fn pairPhone(s: *Server, req: *Request, who: guard.Who, agent: ?[]const u8, secure: bool) !void {
        if (who != .none) return s.pairState(req, who);
        var buf: [256]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        var body_buf: [256]u8 = undefined;
        var body: Io.Writer = .fixed(&body_buf);
        _ = r.streamRemaining(&body) catch return refuse(req, .payload_too_large, "body too large");
        var fba_buf: [512]u8 = undefined;
        var fba: std.heap.FixedBufferAllocator = .init(&fba_buf);
        const c = std.json.parseFromSliceLeaky(struct { code: []const u8 }, fba.allocator(), body.buffered(), .{ .ignore_unknown_fields = true }) catch return text(req, .bad_request, "code?");
        const tok = s.guard.pair(c.code, agent) catch |err| return switch (err) {
            error.NoCode => text(req, .forbidden, "That code was used or has expired: Settings → Phones on seyir shows a new one."),
            error.WrongCode => text(req, .forbidden, "Wrong code."),
            error.TooMany => text(req, .forbidden, "Too many phones paired: forget one in Settings → Phones."),
            else => text(req, .internal_server_error, @errorName(err)),
        };
        var cookie_buf: [160]u8 = undefined;
        // 400 days, the longest browsers keep a cookie.
        const cookie = try std.fmt.bufPrint(&cookie_buf, "{s}={s}; Path=/; Max-Age=34560000; HttpOnly; SameSite=Lax{s}", .{ guard.cookie, &tok, if (secure) "; Secure" else "" });
        try req.respond("{\"paired\":true,\"desk\":false}", .{ .extra_headers = &.{
            .{ .name = "content-type", .value = "application/json" },
            .{ .name = "cache-control", .value = "no-store" },
            .{ .name = "set-cookie", .value = cookie },
        } });
    }

    fn phonesGet(s: *Server, req: *Request) !void {
        var body: Io.Writer.Allocating = .init(s.gpa);
        defer body.deinit();
        var url_buf: [256]u8 = undefined;
        const w = &body.writer;
        try w.writeAll("{\"address\":");
        try std.json.Stringify.encodeJsonString(s.lanUrl(&url_buf), .{}, w);
        try w.writeAll(",\"plain\":");
        try std.json.Stringify.encodeJsonString(s.plainUrl(&url_buf), .{}, w);
        try w.print(",\"code\":\"{s}\",\"phones\":", .{&s.guard.showCode()});
        try s.guard.writePhones(w);
        try w.writeByte('}');
        try respondJson(req, body.written());
    }

    fn phonesForget(s: *Server, req: *Request) !void {
        var buf: [256]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        var body_buf: [256]u8 = undefined;
        var body: Io.Writer = .fixed(&body_buf);
        _ = r.streamRemaining(&body) catch return text(req, .payload_too_large, "body too large");
        var fba_buf: [512]u8 = undefined;
        var fba: std.heap.FixedBufferAllocator = .init(&fba_buf);
        const c = std.json.parseFromSliceLeaky(struct { forget: []const u8 }, fba.allocator(), body.buffered(), .{ .ignore_unknown_fields = true }) catch return text(req, .bad_request, "forget?");
        if (!s.guard.forget(c.forget)) return text(req, .not_found, "no such phone");
        try respondJson(req, "{}");
    }

    fn settings(s: *Server, req: *Request) !void {
        var body: Io.Writer.Allocating = .init(s.gpa);
        defer body.deinit();
        var url_buf: [256]u8 = undefined;
        const url = s.lanUrl(&url_buf);
        try writeJson(&body.writer, .{
            .library = if (s.library) |l| l.root else null,
            .address = url,
            .name = s.address,
            .controller = if (s.controller.load(.monotonic)) |c| std.mem.span(c) else null,
        });
        try respondJson(req, body.written());
    }

    /// Starts or stops pass `p`; those stopped stay so on the next launch.
    fn setAnalysis(s: *Server, p: Library.Pass, on: bool) !void {
        const l = s.library orelse return error.NoLibrary;
        l.setStopped(p, !on);
        const d = s.config_dir orelse return;
        var buf: [64]u8 = undefined;
        var w: Io.Writer = .fixed(&buf);
        for (std.enums.values(Library.Pass)) |x| if (l.stopped(x)) {
            if (w.end > 0) try w.writeByte(' ');
            try w.writeAll(@tagName(x));
        };
        config.write(s.io, d, "analysis", if (w.end > 0) w.buffered() else null) catch |err| log.warn("analysis not kept: {t}", .{err});
    }

    /// A rack slot's effect (fx), armed (on), amount (value), beats or
    /// step; without a slot, the amount or step of every armed one.
    fn setRack(s: *Server, c: Command) !void {
        const decks = &s.engine.decks;
        const i: ?usize = if (c.slot) |x| if (x < seyir.rack.slots) x else return error.BadSlot else null;
        if (i) |x| {
            if (c.fx) |k| s.rack.setKind(s.io, decks, x, k);
            if (c.on) |on| s.rack.arm(s.io, decks, x, on);
            if (c.beats) |b| s.rack.setBeats(s.io, decks, x, b);
            if (c.fx != null or c.on != null) s.keepRack();
        }
        if (c.value) |v| s.rack.setAmount(s.io, decks, i, v);
        if (c.step) |by| s.rack.stepBeats(s.io, decks, i, by);
        if (c.fav) |on| if (i == null) {
            s.rack.setFav(s.io, c.fx orelse return error.MissingValue, on);
            s.keepRack();
        };
    }

    /// Stem presets echo out what they turn off, or cut it; kept for the next launch.
    pub fn setStemEcho(s: *Server, on: bool) void {
        for (&s.engine.decks) |*k| k.stem_echo.store(on, .monotonic);
        const d = s.config_dir orelse return;
        config.write(s.io, d, "stem_echo", if (on) null else "off") catch |err| log.warn("stem echo not kept: {t}", .{err});
    }

    /// Armed mixes match the incoming track's level and tone, or leave them;
    /// kept for the next launch.
    pub fn setLevelMatch(s: *Server, on: bool) void {
        s.engine.level_match.store(on, .monotonic);
        const d = s.config_dir orelse return;
        config.write(s.io, d, "level_match", if (on) null else "off") catch |err| log.warn("level match not kept: {t}", .{err});
    }

    /// The rack's effects and those armed stay so on the next launch.
    pub fn keepRack(s: *Server) void {
        const d = s.config_dir orelse return;
        var buf: [256]u8 = undefined;
        config.write(s.io, d, "fx", s.rack.line(s.io, &buf)) catch |err| log.warn("fx rack not kept: {t}", .{err});
    }

    /// The tempos the library shows; they stay so on the next launch.
    fn setBpmRange(s: *Server, r: [2]u32) !void {
        const l = s.library orelse return error.NoLibrary;
        if (!l.setBpmRange(r[0], r[1])) return error.BadRange;
        const d = s.config_dir orelse return;
        var buf: [32]u8 = undefined;
        const line = std.fmt.bufPrint(&buf, "{d} {d}", .{ r[0], r[1] }) catch unreachable;
        config.write(s.io, d, "bpm", line) catch |err| log.warn("bpm range not kept: {t}", .{err});
    }

    fn setDevice(s: *Server, req: *Request) !void {
        var buf: [1024]u8 = undefined;
        const r = try req.readerExpectContinue(&buf);
        var body_buf: [1024]u8 = undefined;
        var body: Io.Writer = .fixed(&body_buf);
        _ = r.streamRemaining(&body) catch return text(req, .payload_too_large, "body too large");
        var fba_buf: [2048]u8 = undefined;
        var fba: std.heap.FixedBufferAllocator = .init(&fba_buf);
        const json = std.json.parseFromSliceLeaky(struct { device: ?[]const u8 = null }, fba.allocator(), body.buffered(), .{ .ignore_unknown_fields = true }) catch
            return text(req, .bad_request, "expected {\"device\": name}");
        const name = if (json.device) |n| if (n.len > 0) n else null else null;
        log.info("switching output to {s}", .{name orelse "the default device"});
        s.out.switchDevice(name, s.out.cfg.period_frames) catch |err| return text(req, .internal_server_error, @errorName(err));
        // Opened as asked, it is the next launch's too; the default otherwise.
        if (s.config_dir) |d| config.write(s.io, d, "device", if (s.out.cfg.device != null) name else null) catch |err| log.warn("output device not kept: {t}", .{err});
        try req.respond("", .{ .status = .accepted });
    }

    // Web app

    fn file(s: *Server, req: *Request, path: []const u8) !void {
        const a = asset(path) orelse return text(req, .not_found, "not found");
        try req.respond(if (eql(path, "index.html")) s.index_html else a.data, .{ .extra_headers = &.{
            .{ .name = "content-type", .value = a.mime },
            .{ .name = "cache-control", .value = "no-cache" },
        } });
    }
};

const Asset = struct { path: []const u8, data: []const u8, mime: []const u8 };

const assets = blk: {
    @setEvalBranchQuota(10_000);
    var list: [web_files.len]Asset = undefined;
    for (web_files, &list) |path, *a| a.* = .{ .path = path, .data = @embedFile("web/" ++ path), .mime = mimeOf(path) };
    break :blk list;
};

fn asset(path: []const u8) ?Asset {
    for (assets) |a| if (eql(a.path, path)) return a;
    return null;
}

fn mimeOf(path: []const u8) []const u8 {
    const types = [_][2][]const u8{
        .{ ".html", "text/html; charset=utf-8" },
        .{ ".js", "text/javascript" },
        .{ ".css", "text/css; charset=utf-8" },
        .{ ".wasm", "application/wasm" },
        .{ ".svg", "image/svg+xml" },
        .{ ".webmanifest", "application/manifest+json" },
    };
    for (types) |t| if (eql(std.fs.path.extension(path), t[0])) return t[1];
    return "application/octet-stream";
}

fn deckOf(name: []const u8) ?u1 {
    if (name.len != 1) return null;
    return switch (name[0]) {
        'a', 'A' => 0,
        'b', 'B' => 1,
        else => null,
    };
}

fn badDeck(req: *Request) !void {
    return text(req, .bad_request, "deck must be 'a' or 'b'");
}

/// What a phone needs pairing for: all but the page itself.
fn controls(path: []const u8) bool {
    const starts = std.mem.startsWith;
    return eql(path, "/ws") or starts(u8, path, "/api/") or starts(u8, path, "/track/") or
        starts(u8, path, "/stems/") or starts(u8, path, "/sections/") or starts(u8, path, "/upload/");
}

/// Then the connection ends: a body sent along is not read.
fn refuse(req: *Request, status: http.Status, why: []const u8) !void {
    try req.respond(why, .{ .status = status, .keep_alive = false, .extra_headers = &.{.{ .name = "content-type", .value = "text/plain" }} });
    return error.Refused;
}

fn text(req: *Request, status: http.Status, body: []const u8) !void {
    try req.respond(body, .{ .status = status, .extra_headers = &.{.{ .name = "content-type", .value = "text/plain" }} });
}

fn respondJson(req: *Request, body: []const u8) !void {
    try req.respond(body, .{ .extra_headers = &.{
        .{ .name = "content-type", .value = "application/json" },
        .{ .name = "cache-control", .value = "no-cache" },
    } });
}

/// JSON with f32s in their shortest form and non-finite numbers as null,
/// like serde_json (std.json widens f32 to f64 digits and has no rule for NaN).
pub fn writeJson(w: *Io.Writer, v: anytype) !void {
    var js: std.json.Stringify = .{ .writer = w };
    try jsonValue(&js, v);
}

fn jsonValue(js: *std.json.Stringify, v: anytype) std.json.Stringify.Error!void {
    switch (@typeInfo(@TypeOf(v))) {
        .float => if (std.math.isFinite(v)) try js.print("{}", .{v}) else try js.write(null),
        .@"struct" => |info| {
            if (@hasDecl(@TypeOf(v), "jsonStringify")) return v.jsonStringify(js);
            try js.beginObject();
            inline for (info.field_names) |name| {
                try js.objectField(name);
                try jsonValue(js, @field(v, name));
            }
            try js.endObject();
        },
        .array => try jsonArray(js, &v),
        .pointer => |p| if (p.size == .slice and p.child != u8) try jsonArray(js, v) else try js.write(v),
        else => try js.write(v),
    }
}

fn jsonArray(js: *std.json.Stringify, items: anytype) std.json.Stringify.Error!void {
    try js.beginArray();
    for (items) |x| try jsonValue(js, x);
    try js.endArray();
}

fn multipartBoundary(content_type: []const u8) ?[]const u8 {
    if (!std.ascii.startsWithIgnoreCase(content_type, "multipart/form-data")) return null;
    var b = content_type[(std.ascii.findIgnoreCase(content_type, "boundary=") orelse return null) + "boundary=".len ..];
    if (b.len > 0 and b[0] == '"') {
        b = b[1..];
        b = b[0 .. std.mem.findScalar(u8, b, '"') orelse return null];
    } else {
        b = std.mem.trim(u8, b[0 .. std.mem.findScalar(u8, b, ';') orelse b.len], " ");
    }
    return if (b.len == 0 or b.len > 70) null else b;
}

const Part = struct { name: []const u8, data: []const u8 };

/// The `file` field of a multipart/form-data body; `delimiter` is
/// "\r\n--" ++ boundary.
fn multipartFile(body: []const u8, delimiter: []const u8) ?Part {
    // The first boundary has no leading CRLF.
    var pos = (std.mem.find(u8, body, delimiter[2..]) orelse return null) + delimiter.len - 2;
    while (true) {
        if (std.mem.startsWith(u8, body[pos..], "--")) return null;
        const head_end = std.mem.findPos(u8, body, pos, "\r\n\r\n") orelse return null;
        const head = body[pos..head_end];
        const data_start = head_end + 4;
        const data_end = std.mem.findPos(u8, body, data_start, delimiter) orelse return null;
        if (std.ascii.findIgnoreCase(head, "name=\"file\"") != null)
            return .{ .name = headerParam(head, "filename=\"") orelse "track", .data = body[data_start..data_end] };
        pos = data_end + delimiter.len;
    }
}

fn headerParam(head: []const u8, key: []const u8) ?[]const u8 {
    const i = (std.mem.find(u8, head, key) orelse return null) + key.len;
    const end = std.mem.findScalarPos(u8, head, i, '"') orelse return null;
    return head[i..end];
}

/// `key`'s value in "?a=1&b=2".
/// A part's moves: lifting or easing a notch every third track, so an
/// hour's warm-up does not reach the top by its fourth.
fn arcOf(a: std.mem.Allocator, go: Library.Go, n: usize) ![]const Library.Go {
    const arc = try a.alloc(Library.Go, @max(n, 1));
    for (arc, 0..) |*x, i| x.* = switch (go) {
        .lift, .ease => if (i % 3 == 0) go else .hold,
        else => go,
    };
    return arc;
}

fn queryParam(query: []const u8, key: []const u8) ?[]const u8 {
    var it = std.mem.tokenizeAny(u8, query, "?&");
    while (it.next()) |kv| {
        const eq = std.mem.findScalar(u8, kv, '=') orelse continue;
        if (std.mem.eql(u8, kv[0..eq], key)) return kv[eq + 1 ..];
    }
    return null;
}

/// `name` as a file's: no path, nor what a file system refuses; "seyir" if
/// nothing is left.
fn fileName(name: []const u8, buf: []u8) []const u8 {
    var n: usize = 0;
    for (name) |c| {
        if (n == buf.len) break;
        buf[n] = if (c < 0x20 or std.mem.indexOfScalar(u8, "/\\:*?\"<>|", c) != null) '-' else c;
        n += 1;
    }
    const t = std.mem.trim(u8, buf[0..n], " .");
    return if (t.len == 0) "seyir" else t;
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

test multipartFile {
    const body = "--XyZ\r\nContent-Disposition: form-data; name=\"other\"\r\n\r\nx\r\n" ++
        "--XyZ\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a b.flac\"\r\nContent-Type: audio/flac\r\n\r\n" ++
        "fLaC\r\n--Xy\r\n\x00" ++ "\r\n--XyZ--\r\n";
    const p = multipartFile(body, "\r\n--XyZ").?;
    try std.testing.expectEqualStrings("a b.flac", p.name);
    try std.testing.expectEqualStrings("fLaC\r\n--Xy\r\n\x00", p.data);
    try std.testing.expectEqualStrings("XyZ", multipartBoundary("multipart/form-data; boundary=XyZ").?);
    try std.testing.expectEqualStrings("a;b", multipartBoundary("multipart/form-data; boundary=\"a;b\"").?);
}

test writeJson {
    var buf: [256]u8 = undefined;
    var w: Io.Writer = .fixed(&buf);
    const v: struct { a: f32, b: f32, c: []const f32, s: []const u8 } = .{ .a = 0.1, .b = -std.math.inf(f32), .c = &.{ 1.5, std.math.nan(f32) }, .s = "x\"" };
    try writeJson(&w, v);
    try std.testing.expectEqualStrings("{\"a\":0.1,\"b\":null,\"c\":[1.5,null],\"s\":\"x\\\"\"}", w.buffered());
}

test "a scratch transition takes the techniques named, in turn" {
    const s = try Server.session(&.{ "baby", "chirp", "clover" }, 8);
    for ([_][]const u8{ "baby", "chirp", "clover" }, s[0..3]) |n, i| try std.testing.expectEqual(seyir.scratch.find(n).?, i);
    try std.testing.expectError(error.NoSuchTechnique, Server.session(&.{ "baby", "nope" }, 8));
}

test {
    _ = stemcache;
    _ = sectioncache;
    _ = streamload;
    _ = @import("stemstream.zig");
    _ = @import("lan.zig");
}

test "every shared transition reads and plays" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const list = try seyir.transitions.parse(arena.allocator(), shared_transitions);
    try std.testing.expectEqual(@import("transitions").files.len, list.len);
    for (list) |t| _ = (try seyir.transitions.find(arena.allocator(), shared_transitions, t.id)) orelse return error.NoShape;
}
