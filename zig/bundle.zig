//! seyir in one binary (zig build bundle): the host, and the tools it starts
//! as its own subcommands (`seyir stems --serve`), with their weights, MLX
//! and FFmpeg built in (and OpenBLAS on Linux).

const std = @import("std");
const builtin = @import("builtin");
const host = @import("main.zig");
const app = @import("app.zig");
/// Read by stems/store.zig.
pub const weights = @import("weights");

const tools = .{
    .{ "stems", @import("stems/main.zig") },
    .{ "beats", @import("stems/beats.zig") },
    .{ "styles", @import("stems/styles.zig") },
    .{ "sections", @import("stems/sections.zig") },
};

extern fn seyir_mlx_metallib(path: [*:0]const u8) void;

pub fn main(init: std.process.Init) !void {
    const argv = init.minimal.args.vector;
    if (argv.len > 1) inline for (tools) |t| if (std.mem.eql(u8, std.mem.sliceTo(argv[1], 0), t[0])) {
        if (builtin.os.tag == .macos) try metallib(init);
        var sub = init;
        sub.minimal.args.vector = argv[1..];
        return t[1].main(sub);
    };
    if (builtin.os.tag == .macos and app.launched(init)) return app.run(init, runHost);
    return host.run(init, true);
}

fn runHost(init: std.process.Init) anyerror!void {
    return host.run(init, true);
}

/// MLX loads its kernels from a file: written once, under its hash.
fn metallib(init: std.process.Init) !void {
    const io = init.io;
    const a = init.arena.allocator();
    const lib = @embedFile("mlx.metallib");
    const home = init.environ_map.get("HOME") orelse return error.NoHome;
    const dir = try std.fmt.allocPrint(a, "{s}/.cache/seyir", .{home});
    const path = try std.fmt.allocPrintSentinel(a, "{s}/mlx-{x:0>16}.metallib", .{ dir, std.hash.Wyhash.hash(0, lib) }, 0);
    const cwd = std.Io.Dir.cwd();
    if (cwd.access(io, path, .{})) |_| {} else |_| {
        try cwd.createDirPath(io, dir);
        // Another tool may be writing it too.
        const tmp = try std.fmt.allocPrint(a, "{s}.{d}", .{ path, std.c.getpid() });
        try cwd.writeFile(io, .{ .sub_path = tmp, .data = lib });
        try cwd.rename(tmp, cwd, path, io);
    }
    seyir_mlx_metallib(path);
}
