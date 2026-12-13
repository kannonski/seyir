//! seyir: the engine host. Plays the two decks on an audio device and serves
//! the phone's web app and control plane.

const std = @import("std");
const builtin = @import("builtin");
const seyir = @import("seyir");
const output = @import("output.zig");
const Server = @import("server.zig").Server;
const Watcher = @import("controllers.zig").Watcher;
const Library = @import("library.zig").Library;
const Lists = @import("lists.zig").Lists;
const Sources = @import("follow.zig").Sources;
const seyir_audiocache = @import("audiocache.zig");
const AudioCache = seyir_audiocache.Cache;
const places = @import("places.zig");
const config = @import("config.zig");
const moved = @import("moved.zig");
const Names = @import("names.zig").Names;
const Share = @import("share.zig").Share;
const ShareOptions = @import("share.zig").Options;
const Io = std.Io;

const usage =
    \\usage: seyir [options]
    \\       seyir --list-devices
    \\       seyir --analyse DIR
    \\       seyir --serve DIR [--port N] [--name NAME] [--no-download] [--rescan MIN]
    \\       seyir --certify [--staging]
    \\
    \\  --port N         control plane port (default 8080)
    \\  --device NAME    output device, case-insensitive substring (default: the
    \\                   one picked in Settings, else the system's)
    \\  --rate HZ        sample rate (default: the device's)
    \\  --period FRAMES  frames per device period (default: 10 ms)
    \\  --periods N      periods in the device buffer (default: 3)
    \\  --exclusive      open the hardware directly (ALSA hw:, WASAPI exclusive)
    \\  --verbose        backend messages
    \\  --marks DIR      where tracks' cue points and loops are kept (default:
    \\                   the library's .seyir/marks)
    \\  --stems DIR      where tracks' stems are kept once seyir-stems --serve
    \\                   (zig build stems) splits them (default ~/.cache/seyir/stems)
    \\  --beats DIR      where tracks' beats and downbeats are kept, found by
    \\                   seyir-beats (zig build beats) when missing (default:
    \\                   the library's .seyir/beats); the analysis' beats when
    \\                   it fails
    \\  --no-controllers leave MIDI controllers alone (--no-rane too); otherwise
    \\                   one plugged in (a Rane ONE MKII, or one in controllers/)
    \\                   plays the decks, its sound card the output if it has
    \\                   one, and unplugged, the decks pause and the output
    \\                   goes back
    \\  --keep-stems     ahead, also keep each track's stems in the stems folder
    \\                   (about 150 MB a track; the oldest go past 20 GB)
    \\  --analyse DIR    no device, no page: find what the decks would find
    \\                   ahead for the library in DIR, keep it in its .seyir
    \\                   folder, and stop (a server's work)
    \\  --serve DIR      no device, no page: keep the library in DIR analysed,
    \\                   walking it again when files land in it (Linux) or
    \\                   every --rescan minutes (default 60),
    \\                   and serve it on --port to every seyir that adds it
    \\                   as a source, under --name (default: this computer's);
    \\                   --no-download: they hold its tracks in memory only.
    \\                   SEYIR_TOKEN in the environment: the password they need
    \\  --certify        name this computer on the LAN through the names Worker
    \\                   (cloud/, its address in ~/.config/seyir/names) and get
    \\                   the certificate for HTTPS from Let's Encrypt; --staging:
    \\                   from its test service, which browsers don't trust
    \\
    \\The library is the folder picked in Settings (kept in
    \\~/.config/seyir/libraries), ~/Music until one is. What seyir learns of its
    \\tracks is kept in its .seyir folder and goes where the folder goes. While
    \\no deck plays, each track's beats and sections are found ahead (those
    \\stopped in Settings are kept in ~/.config/seyir/analysis), and the stems
    \\of the gigs and crates asked for are kept in .seyir/stems.
    \\
;

/// Set by SIGINT or SIGTERM while the Rane is watched for.
var interrupted: std.atomic.Value(bool) = .init(false);

fn onSignal(_: c_int) callconv(.c) void {
    interrupted.store(true, .release);
}

pub fn main(init: std.process.Init) !void {
    return run(init, false);
}

/// `bundled`: the tools are in this binary (bundle.zig).
pub fn run(init: std.process.Init, bundled: bool) !void {
    if (!try play(init, bundled)) return;
    // Another library was picked: everything let go, start again on it.
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    const argv = try init.arena.allocator().dupe([]const u8, args);
    argv[0] = try std.process.executablePathAlloc(init.io, init.arena.allocator());
    return std.process.replace(init.io, .{ .argv = argv });
}

/// Plays and serves; true when it stopped for another library.
fn play(init: std.process.Init, bundled: bool) !bool {
    const io = init.io;
    // Threads blocked for good (library workers, stems, connections) count
    // against the pool's limit of a thread per core, past which `io.async`
    // runs inline: a load's analysis and resampling went one after another.
    const threaded: *std.Io.Threaded = @ptrCast(@alignCast(io.userdata.?));
    threaded.setAsyncLimit(.limited((std.Thread.getCpuCount() catch 4) + 24));
    const gpa: std.mem.Allocator = .{ .ptr = undefined, .vtable = &split_heap };
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var cfg: output.Config = .{};
    var port: u16 = 8080;
    const arena = init.arena.allocator();
    const home = seyir.platform.home(init.environ_map);
    const env = init.environ_map;
    const data_base = env.get("XDG_DATA_HOME") orelse if (home) |h| try std.fs.path.join(arena, &.{ h, ".local/share" }) else null;
    const cache_base = env.get("XDG_CACHE_HOME") orelse if (home) |h| try std.fs.path.join(arena, &.{ h, ".cache" }) else null;
    const data_dir = if (data_base) |x| try moved.dir(arena, io, x) else null;
    const cache_dir = if (cache_base) |x| try moved.dir(arena, io, x) else null;
    // Where marks and beats were kept before each library kept its own.
    var marks_path: ?[]const u8 = if (data_dir) |d| try std.fs.path.join(arena, &.{ d, "marks" }) else null;
    var stems_path: ?[]const u8 = if (cache_dir) |d| try std.fs.path.join(arena, &.{ d, "stems" }) else null;
    var beats_path: ?[]const u8 = if (cache_dir) |d| try std.fs.path.join(arena, &.{ d, "beats" }) else null;
    const audio_path: ?[]const u8 = if (cache_dir) |d| try std.fs.path.join(arena, &.{ d, "audio" }) else null;
    var marks_set = false;
    var beats_set = false;
    var rane = true;
    var keep_stems = false;
    var analyse_dir: ?[]const u8 = null;
    var serve_dir: ?[]const u8 = null;
    var certify = false;
    var staging = false;
    var name_buf: [256]u8 = undefined;
    var share: ShareOptions = .{ .name = seyir.platform.hostName(&name_buf), .token = env.get("SEYIR_TOKEN") orelse env.get("DJINN_TOKEN") };
    const config_dir = try config.dir(arena, io, env);
    const places_file = try places.file(arena, config_dir);
    const known = if (places_file) |f| places.load(arena, io, f) catch |err| blk: {
        std.log.warn("{s}: {t}", .{ f, err });
        break :blk &.{};
    } else &.{};
    const library_path: ?[]const u8 = if (known.len > 0) known[0].path else if (home) |h| try std.fs.path.join(arena, &.{ h, "Music" }) else null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (eql(a, "--no-rane") or eql(a, "--no-controllers")) {
            rane = false;
        } else if (eql(a, "--keep-stems")) {
            keep_stems = true;
        } else if (eql(a, "--analyse")) {
            analyse_dir = try value(args, &i);
        } else if (eql(a, "--serve")) {
            serve_dir = try value(args, &i);
        } else if (eql(a, "--certify")) {
            certify = true;
        } else if (eql(a, "--staging")) {
            staging = true;
        } else if (eql(a, "--name")) {
            share.name = try value(args, &i);
        } else if (eql(a, "--no-download")) {
            share.download = false;
        } else if (eql(a, "--rescan")) {
            share.rescan = try std.fmt.parseInt(u32, try value(args, &i), 10);
        } else if (eql(a, "--list-devices")) {
            const r = output.list({}, printDevice);
            if (r != 0) {
                std.log.err("audio output: {s}", .{output.errorText(r)});
                return error.AudioOutput;
            }
            return false;
        } else if (eql(a, "--exclusive")) {
            cfg.exclusive = 1;
        } else if (eql(a, "--verbose")) {
            cfg.verbose = 1;
        } else if (eql(a, "--device")) {
            cfg.device = (try value(args, &i)).ptr;
        } else if (eql(a, "--marks")) {
            marks_path = try value(args, &i);
            marks_set = true;
        } else if (eql(a, "--stems")) {
            stems_path = try value(args, &i);
        } else if (eql(a, "--beats")) {
            beats_path = try value(args, &i);
            beats_set = true;
        } else if (eql(a, "--port")) {
            port = try std.fmt.parseInt(u16, try value(args, &i), 10);
        } else if (eql(a, "--rate")) {
            cfg.sample_rate = try std.fmt.parseInt(u32, try value(args, &i), 10);
        } else if (eql(a, "--period")) {
            cfg.period_frames = try std.fmt.parseInt(u32, try value(args, &i), 10);
        } else if (eql(a, "--periods")) {
            cfg.periods = try std.fmt.parseInt(u32, try value(args, &i), 10);
        } else {
            return usageError();
        }
    }

    if (certify) {
        try certifyOnly(gpa, io, config_dir orelse return error.NoConfigFolder, staging);
        return false;
    }
    if (analyse_dir) |d| {
        try analyseOnly(init, gpa, bundled, d);
        return false;
    }
    if (serve_dir) |d| {
        try serveOnly(init, gpa, bundled, d, port, share);
        return false;
    }

    const saved_device = if (cfg.device != null) null else if (config_dir) |d| config.read(arena, io, d, "device") catch null else null;
    if (saved_device) |d| cfg.device = (try arena.dupeSentinel(u8, d, 0)).ptr;

    const kept: ?[]const u8 = if (library_path) |p| try moved.kept(arena, io, p) else null;
    if (kept) |k| {
        const was = cache_dir;
        const adopted = if (was) |w| Library.adopt(gpa, io, library_path.?, w, k) catch |err| blk: {
            std.log.warn("{s} not adopted: {t}", .{ w, err });
            break :blk false;
        } else false;
        const marks = try std.fs.path.join(arena, &.{ k, "marks" });
        const beats = try std.fs.path.join(arena, &.{ k, "beats" });
        if (adopted) {
            if (!marks_set) if (marks_path) |m| copyFiles(io, m, marks);
            if (!beats_set) if (beats_path) |b| copyFiles(io, b, beats);
        }
        if (!marks_set) marks_path = marks;
        if (!beats_set) beats_path = beats;
    }

    var engine: seyir.engine.Engine = .init(gpa, io);
    for (&engine.decks) |*k| k.keylock.store(true, .monotonic);
    const out = output.Output.open(gpa, io, &engine, cfg) catch |err| blk: {
        const d = saved_device orelse return err;
        std.log.warn("{s}, picked in Settings, is not there: the default output", .{d});
        var c = cfg;
        c.device = null;
        break :blk try output.Output.open(gpa, io, &engine, c);
    };
    defer out.close();
    try out.start();
    const info = out.info;
    std.log.info("output: {s} ({s}), {d} Hz, {d}ch, period {d} × {d}", .{ info.name, info.backend, info.sample_rate, info.channels, info.period_frames, info.periods });

    const kept_stems: ?[]const u8 = if (kept) |k| try std.fs.path.join(arena, &.{ k, "stems" }) else null;
    const stems: ?Server.StemsConfig = if (stems_path) |p| .{ .path = p, .tool = try tool(init, bundled, "stems"), .kept = kept_stems } else null;
    const beats: ?Server.BeatsConfig = if (beats_path) |p| .{ .path = p, .tool = try tool(init, bundled, "beats") } else null;

    const sections: ?Server.SectionsConfig = if (kept) |k| if (stems_path) |p| .{ .path = try std.fs.path.join(arena, &.{ k, "sections" }), .stems_path = p, .kept_stems = kept_stems, .tool = try tool(init, bundled, "sections") } else null else null;

    // Before the server and the sources, so freed after them.
    var audio_cache: ?*AudioCache = null;
    defer if (audio_cache) |c| c.deinit();
    var downloads: ?*AudioCache = null;
    defer if (downloads) |c| c.deinit();
    var server = try Server.init(gpa, io, &engine, out, marks_path, stems, beats, sections);
    defer server.deinit();
    server.places_file = places_file;
    server.config_dir = config_dir;
    server.guard.open(config_dir);
    server.library_root = library_path;
    server.home = home;
    server.port = port;
    if (config_dir) |d| if (config.read(arena, io, d, "fx") catch null) |line| server.rack.parse(line);
    if (config_dir) |d| if (config.read(arena, io, d, "stem_echo") catch null) |v| if (std.mem.eql(u8, v, "off")) for (&engine.decks) |*k| k.stem_echo.store(false, .monotonic);
    if (config_dir) |d| if (config.read(arena, io, d, "level_match") catch null) |v| if (std.mem.eql(u8, v, "off")) engine.level_match.store(false, .monotonic);

    var library: ?*Library = null;
    defer if (library) |l| l.deinit();
    var lists: ?*Lists = null;
    defer if (lists) |ls| ls.deinit();
    var sources: ?*Sources = null;
    defer if (sources) |x| x.deinit();
    var controller: Watcher = .{ .gpa = gpa, .io = io, .engine = &engine, .server = &server, .config_dir = config_dir, .interrupted = &interrupted };
    if (library_path) |p| if (kept) |cache| {
        library = Library.open(gpa, io, p, cache) catch |err| blk: {
            std.log.warn("library {s}: {t}", .{ p, err });
            break :blk null;
        };
        if (library) |l| {
            std.log.info("library: {d} tracks known in {s}", .{ l.total.load(.monotonic), l.root });
            controller.library = l;
            server.library = l;
            l.busy = .{ .ctx = &engine, .f = decksPlaying };
            l.spec = &server.spec;
            if (config_dir) |d| if (config.read(arena, io, d, "analysis") catch null) |off| {
                var it = std.mem.tokenizeScalar(u8, off, ' ');
                while (it.next()) |x| if (std.meta.stringToEnum(Library.Pass, x)) |pass| l.setStopped(pass, true);
            };
            if (config_dir) |d| if (config.read(arena, io, d, "bpm") catch null) |line| {
                var it = std.mem.tokenizeAny(u8, line, " \n");
                const lo = std.fmt.parseInt(u32, it.next() orelse "", 10) catch 0;
                const hi = std.fmt.parseInt(u32, it.next() orelse "", 10) catch 0;
                if (!l.setBpmRange(lo, hi)) std.log.warn("bpm range {s} not understood", .{line});
            };
            l.unused = .{ .ctx = &engine, .f = decksEmpty };
            lists = Lists.open(gpa, io, l, cache) catch |err| blk: {
                std.log.warn("no gigs or crates: {t}", .{err});
                break :blk null;
            };
            server.lists = lists;
            l.start(.{
                .styles = try tool(init, bundled, "styles"),
                .moods = try tool(init, bundled, "moods"),
                .beats = if (beats) |b| .{ .tool = b.tool, .dir = b.path } else null,
                .sections = if (sections) |c| .{ .tool = c.tool, .dir = c.path } else null,
                .stems = if (keep_stems) stems_path else null,
                .kept_stems = if (stems != null) kept_stems else null,
                .cached_stems = stems_path,
                .marks = marks_path,
            });
            if (audio_path) |p_| {
                audio_cache = AudioCache.open(gpa, io, p_, seyir_audiocache.max_bytes) catch |err| blk: {
                    std.log.warn("{s}: {t}", .{ p_, err });
                    break :blk null;
                };
                if (audio_cache) |c| {
                    server.audio_cache = c;
                    l.cached = .{ .ctx = c, .f = cachedAudio };
                }
            }
            sources = Sources.open(gpa, io, l, cache) catch |err| blk: {
                std.log.warn("no servers followed: {t}", .{err});
                break :blk null;
            };
            server.sources = sources;
            if (sources) |x| if (lists != null) {
                const dp = try std.fs.path.join(arena, &.{ cache, "downloads" });
                downloads = AudioCache.open(gpa, io, dp, null) catch |err| blk: {
                    std.log.warn("{s}: {t}", .{ dp, err });
                    break :blk null;
                };
                if (downloads) |c| {
                    server.downloads = c;
                    l.downloads = .{ .ctx = c, .f = cachedAudio };
                    x.download(c, audio_cache);
                }
            };
        }
    };
    if (rane) {
        seyir.platform.onQuit(onSignal);
        try controller.start();
    }
    defer controller.stop();
    var host_buf: [256]u8 = undefined;
    const host = seyir.platform.hostName(&host_buf);
    // macOS and Avahi answer for <hostname>.local on the LAN.
    server.https_staging = staging;
    server.address = try std.fmt.allocPrint(init.arena.allocator(), "http://{s}{s}:{d}", .{ host, if (std.mem.findScalar(u8, host, '.') == null) ".local" else "", port });
    var ip_buf: [15]u8 = undefined;
    if (@import("lan.zig").address(&ip_buf)) |ip|
        std.log.info("control plane: http://{s}:{d} ({s})", .{ ip, port, server.address })
    else
        std.log.info("control plane: {s}", .{server.address});
    try server.serve(try .parse("0.0.0.0", port));
    return server.restart.load(.acquire);
}

/// The library's analysis alone, as while no deck plays, until none is
/// left: tags, bpm and key, styles and moods, beats and sections.
fn analyseOnly(init: std.process.Init, gpa: std.mem.Allocator, bundled: bool, root: []const u8) !void {
    const io = init.io;
    const kept = try moved.kept(init.arena.allocator(), io, root);
    const l = try Library.open(gpa, io, root, kept);
    defer l.deinit();
    const t0 = Io.Timestamp.now(io, .awake);
    try timeEngines(init, gpa, bundled);
    l.start(try serverTools(init, bundled, kept));
    try l.tasks.await(io);
    std.log.info("{d} tracks in {s}: nothing left to analyse ({d:.0} s)", .{ l.total.load(.monotonic), root, @as(f64, @floatFromInt(t0.untilNow(io, .awake).toNanoseconds())) / 1e9 });
}

fn certifyOnly(gpa: std.mem.Allocator, io: Io, config_dir: []const u8, staging: bool) !void {
    var n = try Names.open(gpa, io, config_dir, staging) orelse {
        std.log.err("no names Worker: its address and access key go in {s}/names (cloud/README.md)", .{config_dir});
        return error.NoNamesWorker;
    };
    defer n.deinit();
    const name = try n.address();
    std.log.info("named {s}", .{name});
    const until = try n.certify();
    std.log.info("certificate good for {d} days", .{(until - @as(u64, @intCast(@divFloor(Io.Timestamp.now(io, .real).nanoseconds, std.time.ns_per_s)))) / std.time.s_per_day});
}

/// The library in `root` kept analysed and served to every seyir following it.
fn serveOnly(init: std.process.Init, gpa: std.mem.Allocator, bundled: bool, root: []const u8, port: u16, opts: ShareOptions) !void {
    const io = init.io;
    const kept = try moved.kept(init.arena.allocator(), io, root);
    const l = try Library.open(gpa, io, root, kept);
    defer l.deinit();
    if (l.journal == null) return error.LibraryKeptElsewhere;
    try timeEngines(init, gpa, bundled);
    var share: Share = .init(gpa, io, l, try serverTools(init, bundled, kept), kept, opts);
    try share.run(try .parse("0.0.0.0", port));
}

/// Each tool's engine, timed one tool at a time the first time: timed side by
/// side, as the work runs them, they slow each other unevenly.
fn timeEngines(init: std.process.Init, gpa: std.mem.Allocator, bundled: bool) !void {
    const arena = init.arena.allocator();
    for ([_][]const u8{ "stems", "beats", "styles", "moods", "sections" }) |name| {
        const argv = try std.mem.concat(arena, []const u8, &.{ try tool(init, bundled, name), &.{"--engine"} });
        if (std.process.run(gpa, init.io, .{ .argv = argv, .stdout_limit = .limited(4096), .stderr_limit = .limited(1 << 16) })) |res| {
            defer gpa.free(res.stdout);
            defer gpa.free(res.stderr);
            std.log.info("{s}: {s}", .{ name, std.mem.trim(u8, if (res.stdout.len > 0) res.stdout else res.stderr, " \r\n") });
        } else |err| std.log.warn("no {s} engine: {s}: {t}", .{ name, argv[0], err });
    }
}

/// A server's work: what the decks would find ahead, without stems kept.
fn serverTools(init: std.process.Init, bundled: bool, kept: []const u8) !Library.Tools {
    const arena = init.arena.allocator();
    return .{
        .styles = try tool(init, bundled, "styles"),
        .moods = try tool(init, bundled, "moods"),
        .beats = .{ .tool = try tool(init, bundled, "beats"), .dir = try std.fs.path.join(arena, &.{ kept, "beats" }) },
        .sections = .{ .tool = try tool(init, bundled, "sections"), .dir = try std.fs.path.join(arena, &.{ kept, "sections" }) },
        .marks = try std.fs.path.join(arena, &.{ kept, "marks" }),
    };
}

fn decksPlaying(ctx: *anyopaque) bool {
    const e: *seyir.engine.Engine = @ptrCast(@alignCast(ctx));
    for (&e.decks) |*d| if (d.playing.load(.monotonic)) return true;
    return false;
}

fn decksEmpty(ctx: *anyopaque) bool {
    const e: *seyir.engine.Engine = @ptrCast(@alignCast(ctx));
    e.lock.lockUncancelable(e.io);
    defer e.lock.unlock(e.io);
    return e.loaded[0] == null and e.loaded[1] == null;
}

fn cachedAudio(ctx: *anyopaque, hash: u64) bool {
    const c: *AudioCache = @ptrCast(@alignCast(ctx));
    return c.has(hash);
}

fn printDevice(_: void, d: output.Device) void {
    std.debug.print("{s} {s}\n", .{ if (d.default) "*" else " ", d.name });
}

/// What starts tool `name`: this binary and `name` when bundled, else
/// seyir-`name` next to this binary (in the folder of the highest CPU level
/// this computer runs, built with -Dlevels), else on PATH.
fn tool(init: std.process.Init, bundled: bool, name: []const u8) ![]const []const u8 {
    const a = init.arena.allocator();
    if (bundled) return a.dupe([]const u8, &.{ try std.process.executablePathAlloc(init.io, a), name });
    const exe = try std.fmt.allocPrint(a, "seyir-{s}", .{name});
    const dir = std.process.executableDirPathAlloc(init.io, a) catch return a.dupe([]const u8, &.{exe});
    for (cpuLevels(init.io)) |level| {
        const p = try std.fs.path.join(a, &.{ dir, level, exe });
        if (std.Io.Dir.cwd().access(init.io, p, .{})) |_| return a.dupe([]const u8, &.{p}) else |_| {}
    }
    const p = try std.fs.path.join(a, &.{ dir, exe });
    std.Io.Dir.cwd().access(init.io, p, .{}) catch return a.dupe([]const u8, &.{exe});
    return a.dupe([]const u8, &.{p});
}

/// build.zig's -Dlevels folders this CPU runs, highest first.
fn cpuLevels(io: std.Io) []const []const u8 {
    const names = [_][]const u8{ "x86-64-v4", "x86-64-v3", "x86-64-v2" };
    if (builtin.cpu.arch != .x86_64 or builtin.os.tag != .linux) return &.{};
    const f = (std.zig.system.resolveTargetQuery(io, .{}) catch return &.{}).cpu.features;
    const x86 = std.Target.x86;
    if (x86.featureSetHasAll(f, .{ .avx512f, .avx512bw, .avx512cd, .avx512dq, .avx512vl })) return &names;
    if (x86.featureSetHasAll(f, .{ .avx2, .bmi, .bmi2, .f16c, .fma, .lzcnt, .movbe, .xsave })) return names[1..];
    if (x86.featureSetHasAll(f, .{ .cx16, .popcnt, .sahf, .sse4_2, .ssse3 })) return names[2..];
    return &.{};
}

/// The files of `from` that `to` lacks, copied there.
fn copyFiles(io: std.Io, from: []const u8, to: []const u8) void {
    const cwd = std.Io.Dir.cwd();
    var src = cwd.openDir(io, from, .{ .iterate = true }) catch return;
    defer src.close(io);
    var dst = cwd.createDirPathOpen(io, to, .{}) catch |err| return std.log.warn("{s}: {t}", .{ to, err });
    defer dst.close(io);
    var n: usize = 0;
    var it = src.iterate();
    while (it.next(io) catch null) |e| {
        if (e.kind != .file or e.name[0] == '.') continue;
        if (dst.access(io, e.name, .{})) continue else |_| {}
        src.copyFile(e.name, dst, e.name, io, .{}) catch |err| {
            std.log.warn("{s}/{s}: {t}", .{ from, e.name, err });
            continue;
        };
        n += 1;
    }
    if (n > 0) std.log.info("{d} files of {s} copied to {s}", .{ n, from, to });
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

test {
    _ = @import("server.zig");
    _ = @import("library.zig");
    _ = @import("share.zig");
    _ = @import("guard.zig");
    _ = @import("moved.zig");
    _ = @import("names.zig");
    _ = @import("tls.zig");
    _ = @import("pack.zig");
    _ = @import("places.zig");
    _ = @import("config.zig");
    _ = @import("lists.zig");
    _ = @import("follow.zig");
    _ = @import("audiocache.zig");
    _ = @import("sectioncache.zig");
    _ = @import("spec.zig");
    _ = @import("serato.zig");
    _ = @import("rekordbox.zig");
    _ = @import("import.zig");
    _ = @import("words.zig");
    _ = @import("midi.zig");
    _ = @import("mapping.zig");
    _ = @import("controllers.zig");
    _ = @import("output.zig");
}

/// malloc for small blocks, the OS's pages for large ones: macOS malloc keeps
/// freed large blocks resident (3.4 GB once 314 tracks were analysed, with
/// no track loaded), and no call hands them back.
const split_heap: std.mem.Allocator.VTable = .{ .alloc = SplitHeap.alloc, .resize = SplitHeap.resize, .remap = SplitHeap.remap, .free = SplitHeap.free };

const SplitHeap = struct {
    const Alignment = std.mem.Alignment;
    const large = 1 << 20;

    fn of(len: usize) std.mem.Allocator {
        return if (len >= large) std.heap.page_allocator else std.heap.c_allocator;
    }
    fn alloc(_: *anyopaque, len: usize, a: Alignment, ra: usize) ?[*]u8 {
        return of(len).rawAlloc(len, a, ra);
    }
    fn resize(_: *anyopaque, m: []u8, a: Alignment, len: usize, ra: usize) bool {
        if ((m.len >= large) != (len >= large)) return false;
        return of(len).rawResize(m, a, len, ra);
    }
    fn remap(_: *anyopaque, m: []u8, a: Alignment, len: usize, ra: usize) ?[*]u8 {
        if ((m.len >= large) != (len >= large)) return null;
        return of(len).rawRemap(m, a, len, ra);
    }
    fn free(_: *anyopaque, m: []u8, a: Alignment, ra: usize) void {
        of(m.len).rawFree(m, a, ra);
    }
};

test "blocks moving between malloc and the OS's pages are freed by the one that gave them" {
    const gpa: std.mem.Allocator = .{ .ptr = undefined, .vtable = &split_heap };
    var b = try gpa.alloc(u8, 100);
    b[0] = 7;
    b = try gpa.realloc(b, SplitHeap.large * 2);
    b = try gpa.realloc(b, SplitHeap.large * 3);
    b = try gpa.realloc(b, 10);
    try std.testing.expectEqual(@as(u8, 7), b[0]);
    gpa.free(b);
}
