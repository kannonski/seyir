//! Which engine runs the models here: MLX where this build has it (Apple's
//! GPU, the CPU on Linux, or NVIDIA's GPU with an mlx-c built for CUDA), or
//! ONNX Runtime (CUDA, DirectML, Core ML, the CPU). Every tool takes
//! --backend; auto is the engine its own model ran fastest on here, timed the
//! first time it can run on more than one and kept (`choose`).

const std = @import("std");
const options = @import("build_options");
const ort = @import("ort.zig");
const store = @import("store.zig");
const Io = std.Io;

/// Built with mlx-c (zig build -Dmlx on Linux; always on macOS).
pub const has_mlx = options.mlx;

/// It takes the cores the sound needs too: ONNX Runtime's CPU, or MLX built
/// for it (Linux without -Dmlx).
pub fn onCpu(b: Backend) bool {
    return b == .cpu or (b == .mlx and options.mlx_cpu);
}

pub const Backend = enum { auto, mlx, cpu, coreml, cuda, directml };

pub const backends_usage =
    \\  --backend B      mlx (Apple GPU, the CPU on Linux, or NVIDIA with mlx-c
    \\                   built for CUDA), cuda (NVIDIA GPU), directml (GPU on
    \\                   Windows), coreml or cpu (ONNX Runtime), auto: the
    \\                   fastest of them here, timed the first time (default)
    \\  --threads N      ONNX Runtime's CPU threads (default: one a core)
    \\  --engine         no FILE: print the engine auto picks ("engine cpu"),
    \\                   timing them here the first time
    \\
;

pub fn provider(b: Backend) ?ort.Provider {
    return switch (b) {
        .auto, .mlx => null,
        .cpu => .cpu,
        .coreml => .coreml,
        .cuda => .cuda,
        .directml => .directml,
    };
}

/// Timed in this order; the first wins a tie.
pub const order = [_]Backend{ .mlx, .cuda, .directml, .coreml, .cpu };

pub const Pick = struct { backend: Backend, each: f64 };

/// What a tool runs its model on for `b`: for auto, the engine it ran fastest
/// on here. `t.can(b)` says whether the model's files for `b` are here and
/// `t.time(b)` how many seconds a piece takes on it; timed once, when more
/// than one engine can run the model, and kept as `name`'s pick.
pub fn choose(gpa: std.mem.Allocator, io: Io, arena: std.mem.Allocator, home: ?[]const u8, name: []const u8, b: Backend, t: anytype) Backend {
    if (b != .auto) return b;
    var can: [order.len]Backend = undefined;
    var n: usize = 0;
    {
        var rt: ?ort.Runtime = ort.Runtime.open(gpa, io, home) catch null;
        defer if (rt) |*r| r.close();
        for (order) |c| {
            const here = if (provider(c)) |p| (if (rt) |*r| r.offers(p) else false) else has_mlx;
            if (here and t.can(c)) {
                can[n] = c;
                n += 1;
            }
        }
    }
    if (n < 2) return if (n == 1) can[0] else if (has_mlx) .mlx else .cpu;
    const at = keptAt(io, arena, home, name);
    if (at) |k| if (readKept(io, arena, k)) |p| if (std.mem.findScalar(Backend, can[0..n], p.backend) != null) return p.backend;
    std.debug.print("{s}: timing the engines it runs on here, once\n", .{name});
    var best: ?Pick = null;
    for (can[0..n]) |c| {
        const each = t.time(c) catch |err| {
            std.debug.print("{t}: failed ({t})\n", .{ c, err });
            continue;
        };
        std.debug.print("{t}: {d:.0} ms\n", .{ c, each * 1000 });
        if (best == null or each < best.?.each) best = .{ .backend = c, .each = each };
    }
    const p = best orelse return can[0];
    if (at) |k| keep(io, arena, k, p);
    return p.backend;
}

/// `b`, or for auto seyir-stems' kept pick (whichever seyir-stems timed it),
/// else MLX where built in, else ONNX Runtime on the CPU: SCNet's engine.
pub fn resolve(io: Io, arena: std.mem.Allocator, home: ?[]const u8, b: Backend) Backend {
    if (b != .auto) return b;
    if (stemsPick(io, arena, home)) |k| if (k != .mlx or has_mlx) return k;
    return if (has_mlx) .mlx else .cpu;
}

fn stemsPick(io: Io, arena: std.mem.Allocator, home: ?[]const u8) ?Backend {
    const h = home orelse return null;
    const path = std.fmt.allocPrint(arena, "{s}/.cache/seyir/stems-engine", .{h}) catch return null;
    const f = store.read(io, arena, path, .limited(4096)) catch return null;
    // The last line: the build that timed it last.
    var last: ?[]const u8 = null;
    var lines = std.mem.tokenizeAny(u8, f.bytes, "\r\n");
    while (lines.next()) |l| last = l;
    var it = std.mem.tokenizeScalar(u8, last orelse return null, ' ');
    _ = it.next() orelse return null;
    const b = std.meta.stringToEnum(Backend, it.next() orelse return null) orelse return null;
    return if (b == .auto) null else b;
}

/// Where tool `name` keeps its pick: ~/.cache/seyir/<name>-engine, a line
/// "<id> <backend> <ms>" for each program that times it, the id being the
/// program's size and time, so that a new build times again.
pub const Kept = struct { path: []const u8, id: []const u8 };

pub fn keptAt(io: Io, arena: std.mem.Allocator, home: ?[]const u8, name: []const u8) ?Kept {
    const h = home orelse return null;
    const exe = std.process.executablePathAlloc(io, arena) catch return null;
    const st = Io.Dir.cwd().statFile(io, exe, .{}) catch return null;
    return .{
        .path = std.fmt.allocPrint(arena, "{s}/.cache/seyir/{s}-engine", .{ h, name }) catch return null,
        .id = std.fmt.allocPrint(arena, "{d}.{d}", .{ st.size, st.mtime.toNanoseconds() }) catch return null,
    };
}

fn ownLine(line: []const u8, id: []const u8) bool {
    return std.mem.startsWith(u8, line, id) and line.len > id.len and line[id.len] == ' ';
}

pub fn readKept(io: Io, arena: std.mem.Allocator, at: Kept) ?Pick {
    const f = store.read(io, arena, at.path, .limited(4096)) catch return null;
    var lines = std.mem.tokenizeAny(u8, f.bytes, "\r\n");
    const line = while (lines.next()) |l| {
        if (ownLine(l, at.id)) break l;
    } else return null;
    var it = std.mem.tokenizeScalar(u8, line[at.id.len..], ' ');
    const b = std.meta.stringToEnum(Backend, it.next() orelse return null) orelse return null;
    const ms = std.fmt.parseFloat(f64, it.next() orelse return null) catch return null;
    if (b == .auto or !(ms > 0)) return null;
    return .{ .backend = b, .each = ms / 1000 };
}

/// `p` as this program's line, after the last three of the others'.
pub fn keep(io: Io, arena: std.mem.Allocator, at: Kept, p: Pick) void {
    var others: [3][]const u8 = undefined;
    var n: usize = 0;
    if (store.read(io, arena, at.path, .limited(4096))) |f| {
        var lines = std.mem.tokenizeAny(u8, f.bytes, "\r\n");
        while (lines.next()) |l| {
            if (ownLine(l, at.id)) continue;
            if (n == others.len) {
                std.mem.copyForwards([]const u8, others[0 .. n - 1], others[1..n]);
                n -= 1;
            }
            others[n] = l;
            n += 1;
        }
    } else |_| {}
    var out: std.ArrayList(u8) = .empty;
    for (others[0..n]) |l| out.print(arena, "{s}\n", .{l}) catch return;
    out.print(arena, "{s} {t} {d:.1}\n", .{ at.id, p.backend, p.each * 1000 }) catch return;
    const cwd = Io.Dir.cwd();
    cwd.createDirPath(io, std.fs.path.dirname(at.path).?) catch {};
    cwd.writeFile(io, .{ .sub_path = at.path, .data = out.items }) catch |err| std.debug.print("engine not kept: {t}\n", .{err});
}

/// `n` samples of noise, what the timings run on.
pub fn noise(gpa: std.mem.Allocator, n: usize) ![]f32 {
    const x = try gpa.alloc(f32, n);
    var rng = std.Random.DefaultPrng.init(1);
    for (x) |*v| v.* = (rng.random().float(f32) - 0.5) * 0.2;
    return x;
}

pub fn since(io: Io, t0: Io.Timestamp) f64 {
    return @as(f64, @floatFromInt(Io.Timestamp.now(io, .awake).toNanoseconds() - t0.toNanoseconds())) / 1e9;
}

pub fn exists(io: Io, path: []const u8) bool {
    if (std.mem.startsWith(u8, path, store.builtin)) return store.embedded(path[store.builtin.len..]) != null;
    Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// ONNX Runtime, or why not, said once.
pub fn runtime(gpa: std.mem.Allocator, io: Io, home: ?[]const u8, p: ort.Provider) !ort.Runtime {
    var rt = ort.Runtime.open(gpa, io, home) catch |err| {
        std.debug.print("No ONNX Runtime found ({t}): put its library beside the tool or in ~/.cache/seyir/onnxruntime/, or set SEYIR_ORT.\n", .{err});
        return err;
    };
    if (!rt.offers(p)) {
        std.debug.print("This ONNX Runtime {s} has no {t}: get a build that does.\n", .{ rt.version, p });
        rt.close();
        return error.NoProvider;
    }
    return rt;
}

/// ~/.cache/seyir/`name`, a graph for ONNX Runtime, or how to make it.
pub fn graph(io: Io, arena: std.mem.Allocator, home: ?[]const u8, name: []const u8) ![]const u8 {
    const p = try std.fmt.allocPrint(arena, "{s}/.cache/seyir/{s}", .{ home orelse "~", name });
    if (Io.Dir.cwd().access(io, p, .{})) |_| return p else |_| {}
    std.debug.print("No {s} for ONNX Runtime: docs/porting.md says how to make it.\n", .{p});
    return error.NoGraph;
}

pub fn parseThreads(s: []const u8) !u32 {
    return std.fmt.parseInt(u32, s, 10) catch error.Usage;
}
