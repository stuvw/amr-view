const std = @import("std");
const vk = @import("vulkan");

const Allocator = std.mem.Allocator;

const VulkanContext = @import("VulkanContext.zig").VulkanContext;
const ComputePipeline = @import("ComputePipeline.zig");
const Frame = @import("Frame.zig");
const Colormap = @import("Colormap.zig");

pub const FrameManager = @This();

frames: []Frame,
desc_pool: vk.DescriptorPool,
current_frame_idx: usize,
frames_in_flight: usize,

pub fn create(
    ctx: *const VulkanContext,
    allocator: Allocator,
    frames_in_flight: usize,
    extent: vk.Extent2D,
    cmd_pool: vk.CommandPool,
    desc_set_layout: vk.DescriptorSetLayout,
    cmap_image_view: vk.ImageView,
    cmap_sampler: vk.Sampler,
    chunk_ptr_buffer: vk.Buffer,
) !FrameManager {
    const desc_pool = try createDescriptorPool(ctx, frames_in_flight);
    errdefer destroyDescriptorPool(ctx, desc_pool);

    const frames = try allocator.alloc(Frame, frames_in_flight);
    errdefer allocator.free(frames);

    for (frames) |*frame| {
        frame.* = try Frame.create(
            ctx,
            extent,
            cmd_pool,
            desc_pool,
            desc_set_layout,
            cmap_image_view,
            cmap_sampler,
            chunk_ptr_buffer,
        );
    }

    errdefer for (frames) |frame| {
        frame.destroy(ctx, cmd_pool, desc_pool);
    };

    return .{
        .frames = frames,
        .desc_pool = desc_pool,
        .current_frame_idx = 0,
        .frames_in_flight = frames_in_flight,
    };
}

pub fn destroy(self: FrameManager, ctx: *const VulkanContext, allocator: Allocator, cmd_pool: vk.CommandPool) void {
    for (self.frames) |frame| {
        frame.destroy(ctx, cmd_pool, self.desc_pool);
    }
    allocator.free(self.frames);
    destroyDescriptorPool(ctx, self.desc_pool);
}

pub fn waitOnCurrentFence(self: FrameManager, ctx: *const VulkanContext) !void {
    try self.frames[self.current_frame_idx].waitOnFence(ctx);
}

pub fn renderCurrentFrame(self: *FrameManager, ctx: *const VulkanContext, pipeline: ComputePipeline, push_constant: *const ComputePipeline.PushConstant) !void {
    try self.frames[self.current_frame_idx].render(ctx, pipeline, push_constant);

    self.current_frame_idx = (self.current_frame_idx + 1) % self.frames_in_flight;
}

pub fn getCurrentFrame(self: FrameManager) []const u8 {
    return self.frames[self.current_frame_idx].slice;
}

fn createDescriptorPool(ctx: *const VulkanContext, frames_in_flight: usize) !vk.DescriptorPool {
    return try ctx.dev.createDescriptorPool(&.{
        .max_sets = @intCast(frames_in_flight),
        .pool_size_count = 3,
        .p_pool_sizes = &[_]vk.DescriptorPoolSize{
            .{ .type = .combined_image_sampler, .descriptor_count = @intCast(frames_in_flight) },
            .{ .type = .storage_image, .descriptor_count = 3 * @as(u32, @intCast(frames_in_flight)) },
            .{ .type = .storage_buffer, .descriptor_count = @intCast(frames_in_flight) },
        },
        .flags = .{ .free_descriptor_set = true },
    }, null);
}

fn destroyDescriptorPool(ctx: *const VulkanContext, desc_pool: vk.DescriptorPool) void {
    ctx.dev.destroyDescriptorPool(desc_pool, null);
}
