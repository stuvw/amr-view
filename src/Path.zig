const std = @import("std");

const Allocator = std.mem.Allocator;
const Io = std.Io;

// TODO: Add "iterator" like `nextPoint` or something
pub const Path = @This();

pub const Point = extern struct {
    pos: [3]f32,
    dir: [3]f32,
    up: [3]f32,
};

points: []Point,

pub fn create(filename: []const u8, io: Io, allocator: Allocator) !Path {
    const cwd = Io.Dir.cwd();

    const file = try cwd.openFile(io, filename, .{});
    defer file.close(io);

    var reader = file.reader(io, &.{});

    const stat = try file.stat(io);
    const size = stat.size;

    const raw = try allocator.alloc(u8, size);
    defer allocator.free(raw);

    try reader.interface.readSliceAll(raw);

    var line_count = std.mem.count(u8, raw, "\n");

    if (!std.mem.endsWith(u8, raw, "\n")) {
        line_count += 1;
    }

    const points = try allocator.alloc(Point, line_count);
    errdefer allocator.free(points);

    var idx: usize = 0;
    var lines = std.mem.tokenizeScalar(u8, raw, '\n');

    while (lines.next()) |line| : (idx += 1) {
        points[idx] = try parseLine(line, idx + 1);
    }

    return .{ .points = points };
}

pub fn destroy(self: Path, allocator: Allocator) void {
    allocator.free(self.points);
}

fn parseLine(line: []const u8, line_num: usize) !Point {
    var point: Point = undefined;

    var vals = std.mem.splitScalar(u8, line, ' ');

    for (0..3) |i| {
        if (vals.next()) |val| {
            point.pos[i] = try std.fmt.parseFloat(f32, val);
        } else {
            std.log.err("Parsing path file failed: missing value for position[{d}] (line {d})", .{ i, line_num });
            return error.InvalidPathFile;
        }
    }

    for (0..3) |i| {
        if (vals.next()) |val| {
            point.dir[i] = try std.fmt.parseFloat(f32, val);
        } else {
            std.log.err("Parsing path file failed: missing value for direction[{d}] (line {d})", .{ i, line_num });
            return error.InvalidPathFile;
        }
    }

    for (0..3) |i| {
        if (vals.next()) |val| {
            point.up[i] = try std.fmt.parseFloat(f32, val);
        } else {
            std.log.err("Parsing path file failed: missing value for north[{d}] (line {d})", .{ i, line_num });
            return error.InvalidPathFile;
        }
    }

    return point;
}
