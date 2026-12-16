//! seyir-lite-bench: how fast the CPU stem model runs on one core here, on
//! untrained weights of its shape (no files needed).

const std = @import("std");
const builtin = @import("builtin");
const lite = @import("lite.zig");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const segment = 8 * lite.sample_rate;
    // Optional: dim depth heads head_dim mult hidden ratio level low.
    var cv = [9]usize{ 64, 6, 1, 64, 2, 128, 0, 0, 8 };
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    for (args[1..@min(args.len, 10)], 0..) |a, i| cv[i] = try std.fmt.parseInt(usize, a, 10);
    var f: lite.Formula = .{ .cfg = .{ .dim = cv[0], .depth = cv[1], .heads = cv[2], .head_dim = cv[3], .mult = cv[4], .hidden = cv[5], .ratio = cv[6] != 0, .level = cv[7] != 0, .low = cv[8] } };
    const m = try lite.Model.init(gpa, f.source(), segment);
    defer m.deinit();
    const Now = struct {
        io: std.Io,
        t0: std.Io.Timestamp,
        fn now(ctx: *anyopaque) f64 {
            const c: *@This() = @ptrCast(@alignCast(ctx));
            return @as(f64, @floatFromInt(c.t0.durationTo(std.Io.Timestamp.now(c.io, .awake)).toNanoseconds())) / 1e9;
        }
    };
    var clock: Now = .{ .io = io, .t0 = std.Io.Timestamp.now(io, .awake) };
    const input = try gpa.alloc(f32, 2 * segment);
    defer gpa.free(input);
    var rng = std.Random.DefaultPrng.init(1);
    for (input) |*x| x.* = (rng.random().float(f32) - 0.5) * 0.2;
    const out = try gpa.alloc(f32, 8 * segment);
    defer gpa.free(out);
    m.run(input, out);
    m.clock = .{ .ctx = &clock, .now = Now.now };
    var runs: usize = 0;
    const t0 = std.Io.Timestamp.now(io, .awake);
    var elapsed: f64 = 0;
    while (elapsed < 4) {
        m.run(input, out);
        runs += 1;
        elapsed = @as(f64, @floatFromInt(t0.durationTo(std.Io.Timestamp.now(io, .awake)).toNanoseconds())) / 1e9;
    }
    const each = elapsed / @as(f64, @floatFromInt(runs));
    // Segments of 8 s overlap by a quarter: each brings 6 s.
    std.debug.print("{s} ({s}): {d:.0} ms a segment, {d:.1}x real time on one core\n", .{ @tagName(builtin.cpu.arch), builtin.cpu.model.name, each * 1000, 6 / each });
    for (lite.phase_names, m.phases) |name, t| std.debug.print("  {s}: {d:.0} ms\n", .{ name, t / @as(f64, @floatFromInt(runs)) * 1000 });
}
