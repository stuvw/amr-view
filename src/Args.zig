const std = @import("std");
const args = @import("args");

const VideoWriter = @import("VideoWriter.zig");
const ComputePipeline = @import("ComputePipeline.zig");

pub const Args = @This();

parser: args.ArgumentParser,
result: args.ParseResult,

data_file: []const u8,
path_file: []const u8,
cmap_file: []const u8,
video_file: []const u8,

frame_width: usize,
frame_height: usize,

fov: f32,
framerate: usize,

min_val: f32,
max_val: f32,

under_color: [4]f32,
over_color: [4]f32,
bad_color: [4]f32,

root_pos: [3]f32,
root_size: f32,

encoder: VideoWriter.Encoder,
hwaccel: VideoWriter.HWAccel,

mode: ComputePipeline.Mode,

pub fn create(self: *Args, allocator: std.mem.Allocator, init: std.process.Init) !void {
    try self.getParser(allocator);
    try self.setupArgs();
    try self.parseArgs(init);
    try self.getArgs();
}

pub fn destroy(self: *Args) void {
    self.parser.deinit();
    self.result.deinit();
}

fn getParser(self: *Args, allocator: std.mem.Allocator) !void {
    self.parser = try args.ArgumentParser.init(allocator, .{
        .name = "amr-view",
        .version = "0.6.0",
        .description = "A Zig and Vulkan based AMR dataset visualizer.",
    });
}

fn setupArgs(self: *Args) !void {
    try self.parser.addFileOption("colormap-file", .{
        .help = "Input colormap file",
        .required = true,
        .must_exist = true,
    });

    try self.parser.addFileOption("path-file", .{
        .help = "Input camera path file",
        .required = true,
        .must_exist = true,
    });

    try self.parser.addFileOption("data-file", .{
        .help = "Input simulation data file",
        .required = true,
        .must_exist = true,
    });

    try self.parser.addFileOption("video-file", .{
        .help = "Output video file",
        .default = "video.mp4",
    });

    try self.parser.addOption("width", .{
        .help = "Output video width",
        .value_type = .uint,
        .default = "1920",
    });

    try self.parser.addOption("height", .{
        .help = "Output video height",
        .value_type = .uint,
        .default = "1080",
    });

    try self.parser.addOption("fov", .{
        .help = "Output video FOV",
        .value_type = .float,
        .default = "60",
    });

    try self.parser.addOption("framerate", .{
        .help = "Output video framerate",
        .value_type = .uint,
        .default = "60",
    });

    try self.parser.addOption("min-val", .{
        .help = "Minimum value under which data is discarded",
        .value_type = .float,
        .default = "-3.0",
    });

    try self.parser.addOption("max-val", .{
        .help = "Maximum value over which data is discarded",
        .value_type = .float,
        .default = "3.0",
    });

    try self.parser.addListOption("over-color", .{
        .help = "RGBA color used when value the oveflows --max-val",
        .default = "1.0,1.0,1.0,1.0",
    });

    try self.parser.addListOption("under-color", .{
        .help = "RGBA color used when the value underflows --min-val",
        .default = "0.0,0.0,0.0,1.0",
    });

    try self.parser.addListOption("bad-color", .{
        .help = "RGBA color used when a rendering error occurs",
        .default = "0.0,0.0,0.0,0.0",
    });

    try self.parser.addOption("root-size", .{
        .help = "Size of the root node of the SVO",
        .value_type = .float,
        .default = "1.0",
    });

    try self.parser.addListOption("root-pos", .{
        .help = "Center position of the root node of the SVO",
        .default = "0.0,0.0,0.0",
    });

    try self.parser.addOption("encoder", .{
        .help = "Select video encoder. See README for more details",
        .choices = &.{ "x264", "x265", "av1" },
        .default = "x264",
        .value_type = .choice,
    });

    try self.parser.addOption("hwaccel", .{
        .help = "Select hardware acceleration. See README for more details",
        .choices = &.{ "none", "vulkan", "nvenc", "amf", "qsv", "vtb" },
        .default = "none",
        .value_type = .choice,
    });

    try self.parser.addOption("mode", .{
        .help = "Rendering mode",
        .choices = &.{ "normal", "vr180", "vr360" },
        .default = "normal",
        .value_type = .choice,
    });
}

fn parseArgs(self: *Args, init: std.process.Init) !void {
    self.result = try self.parser.parseProcess(init);
}

pub fn getArgs(self: *Args) !void {
    self.data_file = self.result.getString("data-file").?;
    self.path_file = self.result.getString("path-file").?;
    self.cmap_file = self.result.getString("colormap-file").?;
    self.video_file = self.result.getOrString("video-file", "video.mp4");

    self.frame_width = roundEven(self.result.getOrUint("width", 1920));
    self.frame_height = roundEven(self.result.getOrUint("height", 1080));
    self.fov = @floatCast(self.result.getOrFloat("fov", 60));
    self.framerate = self.result.getOrUint("framerate", 30);

    self.min_val = @floatCast(self.result.getOrFloat("min-val", -3.0));
    self.max_val = @floatCast(self.result.getOrFloat("max-val", 3.0));

    self.under_color = try parseArray(self.result.getArray("under-color"), 4, .{ 0.0, 0.0, 0.0, 1.0 });
    self.over_color = try parseArray(self.result.getArray("over-color"), 4, .{ 1.0, 1.0, 1.0, 1.0 });
    self.bad_color = try parseArray(self.result.getArray("bad-color"), 4, .{ 0.0, 0.0, 0.0, 0.0 });

    self.root_pos = try parseArray(self.result.getArray("root-pos"), 3, .{ 0.0, 0.0, 0.0 });
    self.root_size = @floatCast(self.result.getOrFloat("root-size", 1.0));

    self.encoder = self.result.getEnum(VideoWriter.Encoder, "encoder") orelse .x264;
    self.hwaccel = self.result.getEnum(VideoWriter.HWAccel, "hwaccel") orelse .none;

    self.mode = self.result.getEnum(ComputePipeline.Mode, "mode") orelse .normal;
}

fn parseArray(arr: ?[]const []const u8, comptime size: comptime_int, comptime default: [size]f32) ![size]f32 {
    if (arr) |a| {
        if (a.len != size) {
            return error.InvalidSize;
        }
        var ret: [size]f32 = undefined;

        for (0..size) |i| {
            ret[i] = try std.fmt.parseFloat(f32, a[i]);
        }

        return ret;
    } else {
        return default;
    }
}

fn roundEven(n: usize) usize {
    return (std.math.maxInt(usize) - 1) & n;
}
