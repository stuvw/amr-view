const std = @import("std");

const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const VideoWriter = @This();

pub const Encoder = enum { x264, x265, av1 };
pub const HWAccel = enum { none, vulkan, nvenc, amf, qsv, vtb };

io: Io,
ffmpeg_process: std.process.Child,

pub fn create(
    io: Io,
    allocator: Allocator,
    width: usize,
    height: usize,
    framerate: usize,
    video_file: []const u8,
    encoder: Encoder,
    hwaccel: HWAccel,
) !VideoWriter {
    var size_buf: [64]u8 = undefined;
    var fps_buf: [32]u8 = undefined;

    const base_cmd = [_][]const u8{
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-v",
        "error",
    };

    const input_args = [_][]const u8{
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-s",
        try std.fmt.bufPrint(&size_buf, "{d}x{d}", .{ width, height }),
        "-pix_fmt",
        "yuv420p",
        "-r",
        try std.fmt.bufPrint(&fps_buf, "{d}", .{framerate}),
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_range",
        "pc",
        "-i",
        "-",
    };

    const encoder_args: []const []const u8 = switch (hwaccel) {
        .none => switch (encoder) {
            .x264 => &.{ "-c:v", "libx264", "-crf", "22", "-preset", "fast" },
            .x265 => &.{ "-c:v", "libx265", "-crf", "22", "-preset", "fast" },
            .av1 => &.{ "-c:v", "libsvtav1", "-crf", "25", "-preset", "11", "-svtav1-params", "lp=6" },
        },
        .vulkan => switch (encoder) {
            .x264 => &.{ "-init_hw_device", "vulkan=vk:0", "-filter_hw_device", "vk", "-vf", "hwupload,libplacebo=format=nv12", "-c:v", "h264_vulkan", "-qp", "23", "-rc", "vbr", "-quality", "5", "-tune", "hq", "-usage", "transcode", "-content", "rendered" },
            .x265 => &.{ "-init_hw_device", "vulkan=vk:0", "-filter_hw_device", "vk", "-vf", "hwupload,libplacebo=format=nv12", "-c:v", "hevc_vulkan", "-qp", "23", "-rc", "vbr", "-quality", "5", "-tune", "hq", "-usage", "transcode", "-content", "rendered" },
            .av1 => &.{ "-init_hw_device", "vulkan=vk:0", "-filter_hw_device", "vk", "-vf", "hwupload,libplacebo=format=nv12", "-c:v", "av1_vulkan", "-qp", "25", "-rc", "vbr", "-quality", "5", "-tune", "hq", "-usage", "transcode", "-content", "rendered" },
        },
        .nvenc => switch (encoder) {
            .x264 => &.{ "-c:v", "h264_nvenc", "-cq", "23", "-rc", "vbr", "-qmin", "23", "-qmax", "30", "-preset", "p7", "-tune", "hq" },
            .x265 => &.{ "-c:v", "hevc_nvenc", "-cq", "23", "-rc", "vbr", "-qmin", "23", "-qmax", "30", "-preset", "p7", "-tune", "hq" },
            .av1 => &.{ "-c:v", "av1_nvenc", "-cq", "25", "-rc", "vbr", "-qmin", "25", "-qmax", "30", "-preset", "p7", "-tune", "hq" },
        },
        .amf => switch (encoder) {
            .x264 => &.{ "-c:v", "h264_amf", "-usage", "high_quality", "-quality", "quality", "-preset", "quality", "-rc", "cqp", "-qp_i", "22", "-qp_p", "22", "-qp_b", "22" },
            .x265 => &.{ "-c:v", "hevc_amf", "-usage", "high_quality", "-quality", "quality", "-preset", "quality", "-rc", "cqp", "-qp_i", "22", "-qp_p", "22" },
            .av1 => &.{ "-c:v", "av1_amf", "-usage", "high_quality", "-quality", "high_quality", "-preset", "quality", "-rc", "cqp", "-qp_i", "25", "-qp_p", "25", "-qp_b", "25" },
        },
        .qsv => switch (encoder) {
            .x264 => &.{ "-c:v", "h264_qsv", "-preset", "veryslow", "-global_quality", "22" },
            .x265 => &.{ "-c:v", "hevc_qsv", "-preset", "veryslow", "-global_quality", "22" },
            .av1 => &.{ "-c:v", "av1_qsv", "-preset", "veryslow", "-global_quality", "22" },
        },
        .vtb => switch (encoder) {
            .x264 => &.{ "-c:v", "h264_videotoolbox" },
            .x265 => &.{ "-c:v", "hevc_videotoolbox" },
            .av1 => return error.UnsupportedEncoder,
        },
    };

    const output_args = [_][]const u8{
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-color_range",
        "pc",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "0",
    };

    var args: std.ArrayList([]const u8) = .empty;
    defer args.deinit(allocator);

    try args.appendSlice(allocator, &base_cmd);

    try args.appendSlice(allocator, &input_args);

    try args.appendSlice(allocator, encoder_args);

    try args.appendSlice(allocator, &output_args);

    try args.append(allocator, video_file);

    const process = std.process.spawn(io, .{
        .argv = args.items,
        .stdin = .pipe,
    }) catch |err| switch (err) {
        error.FileNotFound => {
            std.log.err("FFmpeg not found. Make sure it is installed and on PATH", .{});
            return error.FFmpegNotFound;
        },
        else => return err,
    };

    return .{
        .ffmpeg_process = process,
        .io = io,
    };
}

pub fn write(self: VideoWriter, buffer: []const u8) !void {
    try self.ffmpeg_process.stdin.?.writeStreamingAll(self.io, buffer);
}

pub fn waitForFinish(self: *VideoWriter) !void {
    if (self.ffmpeg_process.stdin) |stdin| {
        stdin.close(self.io);
        self.ffmpeg_process.stdin = null;
    }
    _ = try self.ffmpeg_process.wait(self.io);
}

pub fn destroy(self: *VideoWriter) void {
    self.ffmpeg_process.kill(self.io);
}
