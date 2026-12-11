const std = @import("std");
const vk = @import("vulkan");

const VulkanContext = @import("VulkanContext.zig").VulkanContext;

const ComputePipeline = @import("ComputePipeline.zig");
const FrameManager = @import("FrameManager.zig");
const Colormap = @import("Colormap.zig");
const SVO = @import("SVO.zig");
const VideoWriter = @import("VideoWriter.zig");
const Path = @import("Path.zig");
const PushConstant = ComputePipeline.PushConstant;

const Args = @import("Args.zig");

const Allocator = std.mem.Allocator;
const Io = std.Io;

pub const AMREngine = @This();

allocator: Allocator,
io: Io,

ctx: VulkanContext,
cmd_pool: vk.CommandPool,
pipeline: ComputePipeline,

svo: SVO,
cmap: Colormap,
frame_mgr: FrameManager,
video_writer: VideoWriter,
path: Path,
push_constant: PushConstant,

pub fn create(allocator: Allocator, io: Io, args: Args) !AMREngine {
    const ctx = try VulkanContext.init(allocator, "amr-view");
    errdefer ctx.deinit();

    const cmd_pool = try createCommandPool(&ctx);
    errdefer destroyCommandPool(&ctx, cmd_pool);

    const upload_cmdbuf = try allocateUploadCommandBuffer(&ctx, cmd_pool);
    defer freeUploadCommandBuffer(&ctx, upload_cmdbuf, cmd_pool);

    const pipeline = try ComputePipeline.create(&ctx, args.mode);
    errdefer pipeline.destroy(&ctx);

    const svo = try SVO.create(&ctx, allocator, io, args.data_file, upload_cmdbuf);
    errdefer svo.destroy(&ctx, allocator);

    const cmap = try Colormap.create(&ctx, args.cmap_file, io, upload_cmdbuf);
    errdefer cmap.destroy(&ctx);

    const frames_in_flight = 2;

    const frame_mgr = try FrameManager.create(
        &ctx,
        allocator,
        frames_in_flight,
        .{
            .width = @intCast(args.frame_width),
            .height = @intCast(args.frame_height),
        },
        cmd_pool,
        pipeline.desc_set_layout,
        cmap.image_view,
        cmap.sampler,
        svo.chunk_ptr_buffer,
    );
    errdefer frame_mgr.destroy(&ctx, allocator, cmd_pool);

    const path = try Path.create(args.path_file, io, allocator);
    errdefer path.destroy(allocator);

    const video_writer = try VideoWriter.create(
        io,
        allocator,
        args.frame_width,
        args.frame_height,
        args.framerate,
        args.video_file,
        args.encoder,
        args.hwaccel,
    );

    const push_constant = PushConstant.create(
        args.root_pos,
        args.root_size,
        args.under_color,
        args.over_color,
        args.bad_color,
        svo.chunk_shift,
        @intCast(svo.chunks.len),
        std.math.tan(std.math.degreesToRadians(args.fov) / 2.0),
        args.min_val,
        args.max_val,
    );

    return .{
        .allocator = allocator,
        .io = io,

        .ctx = ctx,
        .cmd_pool = cmd_pool,
        .pipeline = pipeline,

        .svo = svo,
        .cmap = cmap,
        .frame_mgr = frame_mgr,
        .path = path,
        .video_writer = video_writer,
        .push_constant = push_constant,
    };
}

pub fn render(self: *AMREngine) !void {
    const start_time = std.Io.Clock.awake.now(self.io);

    const num_frames = self.path.points.len;

    for (self.path.points, 0..) |point, i| {
        const end_time = Io.Clock.awake.now(self.io);

        printProgress(start_time, end_time, num_frames, i + 1);

        try self.frame_mgr.waitOnCurrentFence(&self.ctx);

        if (i >= self.frame_mgr.frames_in_flight) {
            try self.video_writer.write(self.frame_mgr.getCurrentFrame());
        }

        self.push_constant.update(point.pos, point.dir, point.up);
        try self.frame_mgr.renderCurrentFrame(&self.ctx, self.pipeline, &self.push_constant);
    }

    // Flush (write) remaining frames

    const total_written_in_loop = if (num_frames >= self.frame_mgr.frames_in_flight) num_frames - self.frame_mgr.frames_in_flight else 0;
    var j = total_written_in_loop;

    while (j < num_frames) : (j += 1) {
        try self.frame_mgr.waitOnCurrentFence(&self.ctx);

        try self.video_writer.write(self.frame_mgr.getCurrentFrame());
    }

    try self.ctx.dev.deviceWaitIdle();

    try self.video_writer.waitForFinish();
}

pub fn destroy(self: *AMREngine) void {
    self.video_writer.destroy();
    self.path.destroy(self.allocator);
    self.frame_mgr.destroy(&self.ctx, self.allocator, self.cmd_pool);
    self.cmap.destroy(&self.ctx);
    self.svo.destroy(&self.ctx, self.allocator);
    self.pipeline.destroy(&self.ctx);
    destroyCommandPool(&self.ctx, self.cmd_pool);
    self.ctx.deinit();
}

fn createCommandPool(ctx: *const VulkanContext) !vk.CommandPool {
    return ctx.dev.createCommandPool(&.{
        .flags = .{ .reset_command_buffer = true },
        .queue_family_index = ctx.compute_queue.family,
    }, null);
}

fn destroyCommandPool(ctx: *const VulkanContext, cmd_pool: vk.CommandPool) void {
    ctx.dev.destroyCommandPool(cmd_pool, null);
}

fn allocateUploadCommandBuffer(ctx: *const VulkanContext, cmd_pool: vk.CommandPool) !vk.CommandBuffer {
    var cmdbuf: vk.CommandBuffer = undefined;

    try ctx.dev.allocateCommandBuffers(&.{
        .command_pool = cmd_pool,
        .command_buffer_count = 1,
        .level = .primary,
    }, @ptrCast(&cmdbuf));

    return cmdbuf;
}

fn freeUploadCommandBuffer(ctx: *const VulkanContext, upload_cmdbuf: vk.CommandBuffer, cmd_pool: vk.CommandPool) void {
    ctx.dev.freeCommandBuffers(cmd_pool, @ptrCast(&upload_cmdbuf));
}

fn printProgress(
    start_time: std.Io.Timestamp,
    end_time: std.Io.Timestamp,
    num_frames: usize,
    current_frame: usize,
) void {
    const progress_percentage = (@as(f64, @floatFromInt(current_frame)) / @as(f64, @floatFromInt(num_frames))) * 100.0;

    const progress_bar_size = 40;

    const white_esc = "\x1B[47m";
    const default_esc = "\x1B[49m";

    const whitespace: [(progress_bar_size + default_esc.len)]u8 = @splat(' ');
    var progress_buffer = (white_esc ++ whitespace).*;

    const num_progress_nodes: usize = @trunc(progress_percentage / (100.0 / @as(comptime_float, progress_bar_size)));

    @memcpy(
        progress_buffer[num_progress_nodes + white_esc.len .. num_progress_nodes + white_esc.len + default_esc.len],
        default_esc,
    );

    const raw_elapsed_s: u64 = @intCast(start_time.durationTo(end_time).toSeconds());
    const elapsed_h = raw_elapsed_s / std.time.s_per_hour;
    const elapsed_m = (raw_elapsed_s % std.time.s_per_hour) / std.time.s_per_min;
    const elapsed_s = (raw_elapsed_s % std.time.s_per_hour) % std.time.s_per_min;

    const average_fps = @as(f64, @floatFromInt(current_frame)) / @as(f64, @floatFromInt(raw_elapsed_s));

    const remaining_frames = num_frames - current_frame;
    const raw_remaining_s: u64 = @trunc(@as(f64, @floatFromInt(remaining_frames)) / (average_fps));
    const remaining_h = raw_remaining_s / std.time.s_per_hour;
    const remaining_m = (raw_remaining_s % std.time.s_per_hour) / std.time.s_per_min;
    const remaining_s = (raw_remaining_s % std.time.s_per_hour) % std.time.s_per_min;

    std.debug.print("\r{d:.0}%|{s}| {d}/{d} [ {d:02}:{d:02}:{d:02}<{d:02}:{d:02}:{d:02}, {d:.2}fps ]", .{
        progress_percentage,
        progress_buffer,
        current_frame,
        num_frames,
        elapsed_h,
        elapsed_m,
        elapsed_s,
        remaining_h,
        remaining_m,
        remaining_s,
        average_fps,
    });
}
