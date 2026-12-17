//! What a server sends a seyir that follows its library (`seyir --serve`,
//! GET /v1/sync): a piece of its journal and the files its lines speak of,
//! as parts one after another: a kind (`Kind`), a name (u8 length, then its
//! bytes) and the data (u32 length, little-endian, then its bytes).

const std = @import("std");

pub const Kind = enum(u8) {
    /// Journal lines, whole, from where the request said.
    journal = 'J',
    /// A track's CLAP embedding, named by its id on the server ('L', the
    /// label model's, is no more).
    embedding = 'E',
    /// A file of .seyir/beats, by its name there.
    beats = 'B',
    /// A file of .seyir/sections, by its name there.
    sections = 'C',
    _,
};

pub const Part = struct { kind: Kind, name: []const u8, data: []const u8 };

pub fn write(w: *std.Io.Writer, kind: Kind, name: []const u8, data: []const u8) std.Io.Writer.Error!void {
    std.debug.assert(name.len <= std.math.maxInt(u8));
    try w.writeByte(@intFromEnum(kind));
    try w.writeByte(@intCast(name.len));
    try w.writeAll(name);
    try w.writeInt(u32, @intCast(data.len), .little);
    try w.writeAll(data);
}

/// The parts of `bytes`, in order; error.Truncated past the last whole one.
pub const Reader = struct {
    bytes: []const u8,
    at: usize = 0,

    pub fn next(r: *Reader) error{Truncated}!?Part {
        if (r.at == r.bytes.len) return null;
        const b = r.bytes[r.at..];
        if (b.len < 2) return error.Truncated;
        const name_end = 2 + @as(usize, b[1]);
        if (b.len < name_end + 4) return error.Truncated;
        const len = std.mem.readInt(u32, b[name_end..][0..4], .little);
        const end = name_end + 4 + @as(usize, len);
        if (b.len < end) return error.Truncated;
        r.at += end;
        return .{ .kind = @enumFromInt(b[0]), .name = b[2..name_end], .data = b[name_end + 4 .. end] };
    }
};

/// Where `bytes` (journal from a line's start) stops being whole lines.
pub fn wholeLines(bytes: []const u8) usize {
    return if (std.mem.lastIndexOfScalar(u8, bytes, '\n')) |n| n + 1 else 0;
}

/// Which journal this is: its first line's hash, 0 while it has none. A
/// follower's place in another journal means nothing.
pub fn journalId(head: []const u8) u64 {
    const n = std.mem.findScalar(u8, head, '\n') orelse return 0;
    return std.hash.XxHash3.hash(0, head[0..n]) | 1;
}

test "parts go and come back" {
    var buf: [256]u8 = undefined;
    var w: std.Io.Writer = .fixed(&buf);
    try write(&w, .journal, "", "T\ta.flac\n");
    try write(&w, .beats, "00000000000000ff.beats", "xyz");
    var r: Reader = .{ .bytes = w.buffered() };
    const j = (try r.next()).?;
    try std.testing.expectEqual(Kind.journal, j.kind);
    try std.testing.expectEqualStrings("T\ta.flac\n", j.data);
    const b = (try r.next()).?;
    try std.testing.expectEqualStrings("00000000000000ff.beats", b.name);
    try std.testing.expectEqualStrings("xyz", b.data);
    try std.testing.expectEqual(null, try r.next());
    var cut: Reader = .{ .bytes = w.buffered()[0 .. w.buffered().len - 1] };
    _ = try cut.next();
    try std.testing.expectError(error.Truncated, cut.next());
}

test "whole lines and the journal's id" {
    try std.testing.expectEqual(@as(usize, 8), wholeLines("T\ta\nH\t0\nA\t1"));
    try std.testing.expectEqual(@as(usize, 0), wholeLines("T\ta"));
    try std.testing.expectEqual(@as(u64, 0), journalId("T\ta"));
    try std.testing.expect(journalId("T\ta\n") != 0);
    try std.testing.expectEqual(journalId("T\ta\nH\t0\n"), journalId("T\ta\nX"));
}
