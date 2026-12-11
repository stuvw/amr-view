const std = @import("std");

const AMREngine = @import("AMREngine.zig");

const Args = @import("Args.zig");

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    var args: Args = undefined;
    try args.create(allocator, init);
    defer args.destroy();

    var engine = try AMREngine.create(allocator, io, args);
    defer engine.destroy();

    try engine.render();

    std.debug.print("\n", .{});
    std.log.info("Video written to {s}", .{args.video_file});
}
