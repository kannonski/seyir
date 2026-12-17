//! seyir-eval FILE...: the engine's analysis of each file as TSV
//! (file, seconds, bpm, beat offset, tonic, mode, camelot, key confidence,
//! analysis ms, steady, track id as the host keeps it),
//! for scoring against reference annotations. DJ_NET=DIR takes the beats
//! seyir-beats kept in DIR/<name>.beats (--out-dir) instead, where there;
//! DJ_SECTIONS=DIR then moves bar 1 by the allin1 downbeats seyir-sections
//! kept in DIR/<id>.sections (--split --out-dir), as the host does.
//! DJ_BEATS=DIR writes the beats to DIR/<name>.f64 and the bars' first beats
//! to DIR/<name>.down, f32 seconds both, and the beats the engine plays to
//! (moved onto the kicks) to DIR/<name>.grid, f64.

const std = @import("std");
const seyir = @import("seyir");
const Io = std.Io;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var buf: [4096]u8 = undefined;
    var stdout = Io.File.stdout().writerStreaming(io, &buf);
    const w = &stdout.interface;
    for (args[1..]) |path| {
        var d = seyir.decode.file(gpa, io, path) catch |err| {
            std.debug.print("{s}: {t}\n", .{ path, err });
            continue;
        };
        defer d.deinit(gpa);
        const t0 = Io.Timestamp.now(io, .awake);
        var a = try seyir.analysis.analyzeInterleaved(gpa, io, d.samples, d.channels, d.sample_rate, .{});
        defer a.deinit(gpa);
        if (init.environ_map.get("DJ_NET")) |dir| {
            var nd = try Io.Dir.cwd().openDir(io, dir, .{});
            defer nd.close(io);
            const name = try std.fmt.allocPrint(gpa, "{s}.beats", .{std.fs.path.basename(path)});
            defer gpa.free(name);
            if (try seyir.netbeats.read(gpa, io, nd, name)) |found| {
                var net = found;
                defer net.deinit(gpa);
                if (init.environ_map.get("DJ_SECTIONS")) |sd| {
                    var sdir = try Io.Dir.cwd().openDir(io, sd, .{});
                    defer sdir.close(io);
                    var nb: [32]u8 = undefined;
                    net.peaks = try seyir.netbeats.readPeaks(gpa, io, sdir, std.fmt.bufPrint(&nb, "{x:0>16}.sections", .{try seyir.marks.trackId(io, path)}) catch unreachable);
                }
                try a.useBeats(gpa, net);
            }
        }
        const ms = @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).toNanoseconds() - t0.toNanoseconds())) / 1e6;
        const id = try seyir.marks.trackId(io, path);
        try w.print("{s}\t{d:.3}\t{d:.4}\t{d:.4}\t{s}\t{s}\t{s}\t{d:.3}\t{d:.0}\t{d}\t{x:0>16}\n", .{ path, a.duration_secs, a.bpm, a.beat_offset_secs, a.key.tonic, a.key.mode, a.key.camelot, a.key.confidence, ms, @intFromBool(a.steady), id });
        try w.flush();
        if (init.environ_map.get("DJ_BEATS")) |dir| {
            const name = try std.fmt.allocPrint(gpa, "{s}/{s}.f64", .{ dir, std.fs.path.basename(path) });
            defer gpa.free(name);
            try Io.Dir.cwd().writeFile(io, .{ .sub_path = name, .data = std.mem.sliceAsBytes(a.beats) });
            const down = try gpa.alloc(f32, a.downbeats.len);
            defer gpa.free(down);
            for (down, a.downbeats) |*t, k| t.* = a.beats[k];
            const down_name = try std.fmt.allocPrint(gpa, "{s}/{s}.down", .{ dir, std.fs.path.basename(path) });
            defer gpa.free(down_name);
            try Io.Dir.cwd().writeFile(io, .{ .sub_path = down_name, .data = std.mem.sliceAsBytes(down) });
            var kicks = try seyir.sync.KickEnvelope.init(gpa, io, d.samples, d.channels, d.sample_rate);
            defer kicks.deinit(gpa);
            const grid = try seyir.sync.onKicks(gpa, kicks, a.beats, a.steady);
            defer gpa.free(grid);
            const grid_name = try std.fmt.allocPrint(gpa, "{s}/{s}.grid", .{ dir, std.fs.path.basename(path) });
            defer gpa.free(grid_name);
            try Io.Dir.cwd().writeFile(io, .{ .sub_path = grid_name, .data = std.mem.sliceAsBytes(grid) });
        }
    }
}
