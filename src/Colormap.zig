const std = @import("std");
const vk = @import("vulkan");

const Io = std.Io;

const VulkanContext = @import("VulkanContext.zig").VulkanContext;

pub const Colormap = @This();

image: vk.Image,
image_mem: vk.DeviceMemory,
image_view: vk.ImageView,
sampler: vk.Sampler,

pub fn create(ctx: *const VulkanContext, filename: []const u8, io: Io, upload_cmdbuf: vk.CommandBuffer) !Colormap {
    const cwd = std.Io.Dir.cwd();

    const upload_file = try cwd.openFile(io, filename, .{ .mode = .read_only });
    defer upload_file.close(io);

    const size_bytes = try getSize(io, upload_file, filename);
    const size = size_bytes / 4; // RGBA -> 4B/p

    const image = try createImage(ctx, size);
    errdefer destroyImage(ctx, image);
    const mem = try allocateImageMemory(ctx, image);
    errdefer freeImageMemory(ctx, mem);
    const view = try createImageView(ctx, image);
    errdefer destroyImageView(ctx, view);
    const sampler = try createSampler(ctx);
    errdefer destroySampler(ctx, sampler);

    const upload_fence = try createUploadFence(ctx);
    defer destroyUploadFence(ctx, upload_fence);
    const upload_buffer = try createUploadBuffer(ctx, size_bytes);
    defer destroyUploadBuffer(ctx, upload_buffer);
    const upload_mem = try allocateUploadBufferMemory(ctx, upload_buffer);
    defer freeUploadBufferMemory(ctx, upload_mem);
    const upload_slice = try mapUploadBufferMemory(ctx, upload_mem, size_bytes);
    defer unmapUploadBufferMemory(ctx, upload_mem);

    try loadFileIntoBuffer(io, upload_file, upload_slice);

    try ctx.dev.beginCommandBuffer(upload_cmdbuf, &.{});
    prepareImageForCopy(ctx, upload_cmdbuf, image);
    copyUploadBufferToImage(ctx, upload_cmdbuf, image, upload_buffer, size);
    prepareImageForCompute(ctx, upload_cmdbuf, image);
    try ctx.dev.endCommandBuffer(upload_cmdbuf);

    try ctx.dev.queueSubmit(
        ctx.compute_queue.handle,
        &[_]vk.SubmitInfo{.{
            .command_buffer_count = 1,
            .p_command_buffers = &.{upload_cmdbuf},
        }},
        upload_fence,
    );

    _ = try ctx.dev.waitForFences(&[_]vk.Fence{upload_fence}, .true, std.math.maxInt(u64));
    _ = try ctx.dev.queueWaitIdle(ctx.compute_queue.handle);

    return .{
        .image = image,
        .image_mem = mem,
        .image_view = view,
        .sampler = sampler,
    };
}

pub fn destroy(self: Colormap, ctx: *const VulkanContext) void {
    destroySampler(ctx, self.sampler);
    destroyImageView(ctx, self.image_view);
    freeImageMemory(ctx, self.image_mem);
    destroyImage(ctx, self.image);
}

fn createImage(ctx: *const VulkanContext, size: usize) !vk.Image {
    return try ctx.dev.createImage(&.{
        .image_type = .@"2d",
        .format = .r8g8b8a8_unorm,
        .extent = .{
            .width = @intCast(size),
            .height = 1,
            .depth = 1,
        },
        .mip_levels = 1,
        .array_layers = 1,
        .samples = .{ .@"1" = true },
        .tiling = .optimal,
        .usage = .{
            .transfer_dst = true,
            .sampled = true,
        },
        .sharing_mode = .exclusive,
        .initial_layout = .undefined,
    }, null);
}

fn destroyImage(ctx: *const VulkanContext, image: vk.Image) void {
    ctx.dev.destroyImage(image, null);
}

fn allocateImageMemory(ctx: *const VulkanContext, image: vk.Image) !vk.DeviceMemory {
    const reqs = ctx.dev.getImageMemoryRequirements(image);

    const mem = try ctx.allocate(reqs, .{ .device_local = true });

    try ctx.dev.bindImageMemory(image, mem, 0);

    return mem;
}

fn freeImageMemory(ctx: *const VulkanContext, image_mem: vk.DeviceMemory) void {
    ctx.dev.freeMemory(image_mem, null);
}

fn createImageView(ctx: *const VulkanContext, image: vk.Image) !vk.ImageView {
    return try ctx.dev.createImageView(&.{
        .image = image,
        .view_type = .@"2d",
        .format = .r8g8b8a8_unorm,
        .components = .{
            .r = .identity,
            .g = .identity,
            .b = .identity,
            .a = .identity,
        },
        .subresource_range = .{
            .aspect_mask = .{ .color = true },
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
        },
    }, null);
}

fn destroyImageView(ctx: *const VulkanContext, image_view: vk.ImageView) void {
    ctx.dev.destroyImageView(image_view, null);
}

fn createSampler(ctx: *const VulkanContext) !vk.Sampler {
    return try ctx.dev.createSampler(&.{
        .mag_filter = .nearest,
        .min_filter = .nearest,
        .mipmap_mode = .nearest,
        .address_mode_u = .clamp_to_edge,
        .address_mode_v = .clamp_to_edge,
        .address_mode_w = .clamp_to_edge,
        .mip_lod_bias = 0.0,
        .anisotropy_enable = .false,
        .max_anisotropy = 1.0,
        .compare_enable = .false,
        .compare_op = .always,
        .min_lod = 0.0,
        .max_lod = 1.0,
        .border_color = .float_opaque_black,
        .unnormalized_coordinates = .false,
    }, null);
}

fn destroySampler(ctx: *const VulkanContext, sampler: vk.Sampler) void {
    ctx.dev.destroySampler(sampler, null);
}

fn createUploadFence(ctx: *const VulkanContext) !vk.Fence {
    return try ctx.dev.createFence(&.{}, null);
}

fn destroyUploadFence(ctx: *const VulkanContext, upload_fence: vk.Fence) void {
    ctx.dev.destroyFence(upload_fence, null);
}

fn createUploadBuffer(ctx: *const VulkanContext, size_bytes: usize) !vk.Buffer {
    return try ctx.dev.createBuffer(&.{
        .size = size_bytes,
        .usage = .{ .transfer_src = true },
        .sharing_mode = .exclusive,
    }, null);
}

fn destroyUploadBuffer(ctx: *const VulkanContext, upload_buffer: vk.Buffer) void {
    ctx.dev.destroyBuffer(upload_buffer, null);
}

fn allocateUploadBufferMemory(ctx: *const VulkanContext, upload_buffer: vk.Buffer) !vk.DeviceMemory {
    const reqs = ctx.dev.getBufferMemoryRequirements(upload_buffer);

    const mem = try ctx.allocate(reqs, .{
        .host_visible = true,
        .host_coherent = true,
    });

    try ctx.dev.bindBufferMemory(upload_buffer, mem, 0);

    return mem;
}

fn freeUploadBufferMemory(ctx: *const VulkanContext, upload_mem: vk.DeviceMemory) void {
    ctx.dev.freeMemory(upload_mem, null);
}

fn mapUploadBufferMemory(ctx: *const VulkanContext, upload_mem: vk.DeviceMemory, size_bytes: usize) ![]u8 {
    const ptr = try ctx.dev.mapMemory(upload_mem, 0, size_bytes, .{});

    return @as([*]u8, @ptrCast(ptr))[0..size_bytes];
}

fn unmapUploadBufferMemory(ctx: *const VulkanContext, upload_mem: vk.DeviceMemory) void {
    ctx.dev.unmapMemory(upload_mem);
}

fn getSize(io: std.Io, upload_file: std.Io.File, filename: []const u8) !usize {
    const stat = try upload_file.stat(io);
    if (stat.size % 4 != 0) {
        std.log.err("file {s} has non multiple of 4 size {d}", .{ filename, stat.size });
        return error.InvalidFormat;
    }

    return stat.size;
}

fn loadFileIntoBuffer(io: std.Io, upload_file: std.Io.File, upload_slice: []u8) !void {
    var reader = upload_file.reader(io, &.{});
    try reader.interface.readSliceAll(upload_slice);
}

fn prepareImageForCopy(ctx: *const VulkanContext, cmdbuf: vk.CommandBuffer, image: vk.Image) void {
    const barrier_to_transfer = vk.ImageMemoryBarrier{
        .src_access_mask = .{},
        .dst_access_mask = .{ .transfer_write = true },
        .old_layout = .undefined,
        .new_layout = .transfer_dst_optimal,
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresource_range = .{
            .aspect_mask = .{ .color = true },
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
        },
    };
    ctx.dev.cmdPipelineBarrier(
        cmdbuf,
        .{ .top_of_pipe = true },
        .{ .transfer = true },
        .{},
        &.{},
        &.{},
        &.{barrier_to_transfer},
    );
}

fn copyUploadBufferToImage(ctx: *const VulkanContext, cmdbuf: vk.CommandBuffer, image: vk.Image, upload_buffer: vk.Buffer, size: usize) void {
    const region = vk.BufferImageCopy{
        .buffer_offset = 0,
        .buffer_row_length = 0,
        .buffer_image_height = 0,
        .image_subresource = .{
            .aspect_mask = .{ .color = true },
            .mip_level = 0,
            .base_array_layer = 0,
            .layer_count = 1,
        },
        .image_offset = .{
            .x = 0,
            .y = 0,
            .z = 0,
        },
        .image_extent = .{
            .width = @intCast(size),
            .height = 1,
            .depth = 1,
        },
    };
    ctx.dev.cmdCopyBufferToImage(
        cmdbuf,
        upload_buffer,
        image,
        .transfer_dst_optimal,
        &.{region},
    );
}

fn prepareImageForCompute(ctx: *const VulkanContext, cmdbuf: vk.CommandBuffer, image: vk.Image) void {
    const barrier = vk.ImageMemoryBarrier{
        .src_access_mask = .{ .transfer_write = true },
        .dst_access_mask = .{ .shader_read = true },
        .old_layout = .transfer_dst_optimal,
        .new_layout = .shader_read_only_optimal,
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresource_range = .{
            .aspect_mask = .{ .color = true },
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
        },
    };
    ctx.dev.cmdPipelineBarrier(
        cmdbuf,
        .{ .transfer = true },
        .{ .compute_shader = true },
        .{},
        &.{},
        &.{},
        &.{barrier},
    );
}
