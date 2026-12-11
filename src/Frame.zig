const std = @import("std");
const vk = @import("vulkan");

const VulkanContext = @import("VulkanContext.zig").VulkanContext;
const ComputePipeline = @import("ComputePipeline.zig");
const Colormap = @import("Colormap.zig");

pub const Frame = @This();

size_bytes: usize,
extent: vk.Extent2D,

image: vk.Image,
image_mem: vk.DeviceMemory,
image_view_y: vk.ImageView,
image_view_u: vk.ImageView,
image_view_v: vk.ImageView,

buffer: vk.Buffer,
buffer_mem: vk.DeviceMemory,
slice: []u8,

desc_set: vk.DescriptorSet,
cmdbuf: vk.CommandBuffer,
fence: vk.Fence,

pub fn create(
    ctx: *const VulkanContext,
    extent: vk.Extent2D,
    cmd_pool: vk.CommandPool,
    desc_pool: vk.DescriptorPool,
    desc_set_layout: vk.DescriptorSetLayout,
    cmap_image_view: vk.ImageView,
    cmap_sampler: vk.Sampler,
    chunk_ptr_buffer: vk.Buffer,
) !Frame {
    const size_bytes: usize = extent.width * extent.height + extent.width * extent.height / 2; // YUV420P -> 1.5B/p

    const image = try createImage(ctx, extent);
    errdefer destroyImage(ctx, image);
    const image_mem = try allocateImageMemory(ctx, image);
    errdefer freeImageMemory(ctx, image_mem);
    const image_view_y = try createImageViewY(ctx, image);
    errdefer destroyImageViewY(ctx, image_view_y);
    const image_view_u = try createImageViewU(ctx, image);
    errdefer destroyImageViewU(ctx, image_view_u);
    const image_view_v = try createImageViewV(ctx, image);
    errdefer destroyImageViewV(ctx, image_view_v);

    const buffer = try createBuffer(ctx, size_bytes);
    errdefer destroyBuffer(ctx, buffer);
    const buffer_mem = try allocateBufferMemory(ctx, buffer);
    errdefer freeBufferMemory(ctx, buffer_mem);
    const slice = try mapBufferMemory(ctx, buffer_mem, size_bytes);
    errdefer unmapBufferMemory(ctx, buffer_mem);

    const desc_set = try allocateDescriptorSet(ctx, desc_pool, desc_set_layout);
    errdefer freeDescriptorSet(ctx, desc_set, desc_pool);
    const cmdbuf = try allocateCommandBuffer(ctx, cmd_pool);
    errdefer freeCommandBuffer(ctx, cmdbuf, cmd_pool);
    const fence = try createFence(ctx);
    errdefer destroyFence(ctx, fence);

    updateDescriptorSet(
        ctx,
        desc_set,
        image_view_y,
        image_view_u,
        image_view_v,
        cmap_image_view,
        cmap_sampler,
        chunk_ptr_buffer,
    );

    return .{
        .size_bytes = size_bytes,
        .extent = extent,

        .image = image,
        .image_mem = image_mem,
        .image_view_y = image_view_y,
        .image_view_u = image_view_u,
        .image_view_v = image_view_v,

        .buffer = buffer,
        .buffer_mem = buffer_mem,
        .slice = slice,

        .desc_set = desc_set,
        .cmdbuf = cmdbuf,
        .fence = fence,
    };
}

pub fn destroy(self: Frame, ctx: *const VulkanContext, cmd_pool: vk.CommandPool, desc_pool: vk.DescriptorPool) void {
    destroyFence(ctx, self.fence);
    freeCommandBuffer(ctx, self.cmdbuf, cmd_pool);
    freeDescriptorSet(ctx, self.desc_set, desc_pool);

    unmapBufferMemory(ctx, self.buffer_mem);
    freeBufferMemory(ctx, self.buffer_mem);
    destroyBuffer(ctx, self.buffer);

    destroyImageViewV(ctx, self.image_view_v);
    destroyImageViewU(ctx, self.image_view_u);
    destroyImageViewY(ctx, self.image_view_y);
    freeImageMemory(ctx, self.image_mem);
    destroyImage(ctx, self.image);
}

pub fn render(self: Frame, ctx: *const VulkanContext, pipeline: ComputePipeline, push_constant: *const ComputePipeline.PushConstant) !void {
    try ctx.dev.resetFences(&[_]vk.Fence{self.fence});

    try ctx.dev.beginCommandBuffer(self.cmdbuf, &.{});

    pipeline.bindPipeline(ctx, self.cmdbuf);
    pipeline.bindDescriptorSet(ctx, self.cmdbuf, self.desc_set);
    pipeline.updateConstants(ctx, self.cmdbuf, push_constant);

    self.prepareImageForRender(ctx);
    self.dispatchRender(ctx);
    self.prepareImageForDownload(ctx);
    self.prepareBufferForDownload(ctx);
    self.dispatchDownload(ctx);
    self.prepareBufferForRead(ctx);

    try ctx.dev.endCommandBuffer(self.cmdbuf);

    try ctx.dev.queueSubmit(ctx.compute_queue.handle, &[_]vk.SubmitInfo{.{
        .command_buffer_count = 1,
        .p_command_buffers = &.{self.cmdbuf},
    }}, self.fence);
}

pub fn waitOnFence(self: Frame, ctx: *const VulkanContext) !void {
    _ = try ctx.dev.waitForFences(&.{self.fence}, .true, std.math.maxInt(u64));
}

fn createImage(ctx: *const VulkanContext, extent: vk.Extent2D) !vk.Image {
    return try ctx.dev.createImage(&.{
        .image_type = .@"2d",
        .format = .g8_b8_r8_3plane_420_unorm,
        .extent = .{
            .width = extent.width,
            .height = extent.height,
            .depth = 1,
        },
        .mip_levels = 1,
        .array_layers = 1,
        .samples = .{ .@"1" = true },
        .tiling = .optimal,
        .usage = .{
            .storage = true,
            .transfer_src = true,
        },
        .sharing_mode = .exclusive,
        .initial_layout = .undefined,
        .flags = .{
            .mutable_format = true,
            .extended_usage = true,
        },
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

fn createImageViewY(ctx: *const VulkanContext, image: vk.Image) !vk.ImageView {
    return try ctx.dev.createImageView(&.{
        .image = image,
        .view_type = .@"2d",
        .format = .r8_unorm,
        .components = .{
            .r = .identity,
            .g = .identity,
            .b = .identity,
            .a = .identity,
        },
        .subresource_range = .{
            .aspect_mask = .{
                .plane_0 = true,
            },
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
        },
    }, null);
}

fn destroyImageViewY(ctx: *const VulkanContext, image_view_y: vk.ImageView) void {
    ctx.dev.destroyImageView(image_view_y, null);
}

fn createImageViewU(ctx: *const VulkanContext, image: vk.Image) !vk.ImageView {
    return try ctx.dev.createImageView(&.{
        .image = image,
        .view_type = .@"2d",
        .format = .r8_unorm,
        .components = .{
            .r = .identity,
            .g = .identity,
            .b = .identity,
            .a = .identity,
        },
        .subresource_range = .{
            .aspect_mask = .{
                .plane_1 = true,
            },
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
        },
    }, null);
}

fn destroyImageViewU(ctx: *const VulkanContext, image_view_u: vk.ImageView) void {
    ctx.dev.destroyImageView(image_view_u, null);
}

fn createImageViewV(ctx: *const VulkanContext, image: vk.Image) !vk.ImageView {
    return ctx.dev.createImageView(&.{
        .image = image,
        .view_type = .@"2d",
        .format = .r8_unorm,
        .components = .{
            .r = .identity,
            .g = .identity,
            .b = .identity,
            .a = .identity,
        },
        .subresource_range = .{
            .aspect_mask = .{
                .plane_2 = true,
            },
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
        },
    }, null);
}

fn destroyImageViewV(ctx: *const VulkanContext, image_view_v: vk.ImageView) void {
    ctx.dev.destroyImageView(image_view_v, null);
}

fn createBuffer(ctx: *const VulkanContext, size_bytes: usize) !vk.Buffer {
    return try ctx.dev.createBuffer(&.{
        .size = size_bytes,
        .sharing_mode = .exclusive,
        .usage = .{ .transfer_dst = true },
    }, null);
}

fn destroyBuffer(ctx: *const VulkanContext, buffer: vk.Buffer) void {
    ctx.dev.destroyBuffer(buffer, null);
}

fn allocateBufferMemory(ctx: *const VulkanContext, buffer: vk.Buffer) !vk.DeviceMemory {
    const reqs = ctx.dev.getBufferMemoryRequirements(buffer);

    const mem = try ctx.allocate(reqs, .{
        .host_visible = true,
        .host_coherent = true,
    });

    try ctx.dev.bindBufferMemory(buffer, mem, 0);

    return mem;
}

fn freeBufferMemory(ctx: *const VulkanContext, buffer_mem: vk.DeviceMemory) void {
    ctx.dev.freeMemory(buffer_mem, null);
}

fn mapBufferMemory(ctx: *const VulkanContext, buffer_mem: vk.DeviceMemory, size_bytes: usize) ![]u8 {
    const ptr = try ctx.dev.mapMemory(buffer_mem, 0, size_bytes, .{});

    return @as([*]u8, @ptrCast(ptr))[0..size_bytes];
}

fn unmapBufferMemory(ctx: *const VulkanContext, buffer_mem: vk.DeviceMemory) void {
    ctx.dev.unmapMemory(buffer_mem);
}

fn allocateCommandBuffer(ctx: *const VulkanContext, cmd_pool: vk.CommandPool) !vk.CommandBuffer {
    var cmdbuf: vk.CommandBuffer = undefined;

    try ctx.dev.allocateCommandBuffers(&.{
        .command_pool = cmd_pool,
        .command_buffer_count = 1,
        .level = .primary,
    }, @ptrCast(&cmdbuf));

    return cmdbuf;
}

fn freeCommandBuffer(ctx: *const VulkanContext, cmdbuf: vk.CommandBuffer, cmd_pool: vk.CommandPool) void {
    ctx.dev.freeCommandBuffers(cmd_pool, @ptrCast(&cmdbuf));
}

fn createFence(ctx: *const VulkanContext) !vk.Fence {
    return try ctx.dev.createFence(&.{ .flags = .{ .signaled = true } }, null);
}

fn destroyFence(ctx: *const VulkanContext, fence: vk.Fence) void {
    ctx.dev.destroyFence(fence, null);
}

fn allocateDescriptorSet(ctx: *const VulkanContext, desc_pool: vk.DescriptorPool, desc_set_layout: vk.DescriptorSetLayout) !vk.DescriptorSet {
    var set: vk.DescriptorSet = .null;

    try ctx.dev.allocateDescriptorSets(
        &.{
            .descriptor_pool = desc_pool,
            .descriptor_set_count = 1,
            .p_set_layouts = @ptrCast(&desc_set_layout),
        },
        @ptrCast(&set),
    );

    return set;
}

fn freeDescriptorSet(ctx: *const VulkanContext, desc_set: vk.DescriptorSet, desc_pool: vk.DescriptorPool) void {
    ctx.dev.freeDescriptorSets(desc_pool, @ptrCast(&desc_set)) catch |err| {
        std.log.err("Freeing descriptor set failed: {}", .{err});
    };
}

fn updateDescriptorSet(
    ctx: *const VulkanContext,
    desc_set: vk.DescriptorSet,
    y_img_view: vk.ImageView,
    u_img_view: vk.ImageView,
    v_img_view: vk.ImageView,
    cmap_image_view: vk.ImageView,
    cmap_sampler: vk.Sampler,
    chunk_ptr_buffer: vk.Buffer,
) void {
    const y_plane_img_info = vk.DescriptorImageInfo{
        .image_view = y_img_view,
        .image_layout = .general,
        .sampler = .null,
    };
    const u_plane_img_info = vk.DescriptorImageInfo{
        .image_view = u_img_view,
        .image_layout = .general,
        .sampler = .null,
    };
    const v_plane_img_info = vk.DescriptorImageInfo{
        .image_view = v_img_view,
        .image_layout = .general,
        .sampler = .null,
    };
    const cmap_img_info = vk.DescriptorImageInfo{
        .sampler = cmap_sampler,
        .image_view = cmap_image_view,
        .image_layout = .shader_read_only_optimal,
    };
    const chunk_ptrs_buf_info = vk.DescriptorBufferInfo{
        .buffer = chunk_ptr_buffer,
        .offset = 0,
        .range = vk.WHOLE_SIZE,
    };

    ctx.dev.updateDescriptorSets(&[_]vk.WriteDescriptorSet{
        .{ // Binding 0: Output Y plane Image (writeonly image2D)
            .dst_set = desc_set,
            .dst_binding = 0,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .storage_image,
            .p_image_info = &.{y_plane_img_info},
            .p_buffer_info = &.{},
            .p_texel_buffer_view = &.{},
        },
        .{ // Binding 1: Output U plane Image (writeonly image2D)
            .dst_set = desc_set,
            .dst_binding = 1,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .storage_image,
            .p_image_info = &.{u_plane_img_info},
            .p_buffer_info = &.{},
            .p_texel_buffer_view = &.{},
        },
        .{ // Binding 2: Output V plane Image (writeonly image2D)
            .dst_set = desc_set,
            .dst_binding = 2,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .storage_image,
            .p_image_info = &.{v_plane_img_info},
            .p_buffer_info = &.{},
            .p_texel_buffer_view = &.{},
        },
        .{ // Binding 3: Colormap Texture (sampler2D)
            .dst_set = desc_set,
            .dst_binding = 3,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .combined_image_sampler,
            .p_image_info = &.{cmap_img_info},
            .p_buffer_info = &.{},
            .p_texel_buffer_view = &.{},
        },
        .{ // Binding 4: Octree Chunk Pointers
            .dst_set = desc_set,
            .dst_binding = 4,
            .dst_array_element = 0,
            .descriptor_count = 1,
            .descriptor_type = .storage_buffer,
            .p_buffer_info = &.{chunk_ptrs_buf_info},
            .p_image_info = &.{},
            .p_texel_buffer_view = &.{},
        },
    }, &.{});
}

fn prepareImageForRender(self: Frame, ctx: *const VulkanContext) void {
    const barrier_to_compute = vk.ImageMemoryBarrier{
        .image = self.image,
        .old_layout = .undefined,
        .new_layout = .general,
        .src_access_mask = .{},
        .dst_access_mask = .{ .shader_write = true },
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .subresource_range = .{
            .aspect_mask = .{ .color = true },
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
        },
    };

    ctx.dev.cmdPipelineBarrier(
        self.cmdbuf,
        .{ .top_of_pipe = true },
        .{ .compute_shader = true },
        .{},
        &.{},
        &.{},
        &.{barrier_to_compute},
    );
}

fn dispatchRender(self: Frame, ctx: *const VulkanContext) void {
    const group_x = (self.extent.width + 7) / 8;
    const group_y = (self.extent.height + 7) / 8;
    ctx.dev.cmdDispatch(self.cmdbuf, group_x, group_y, 1);
}

fn prepareImageForDownload(self: Frame, ctx: *const VulkanContext) void {
    const barrier_to_transfer = vk.ImageMemoryBarrier{
        .image = self.image,
        .old_layout = .general,
        .new_layout = .transfer_src_optimal,
        .src_access_mask = .{ .shader_write = true },
        .dst_access_mask = .{ .transfer_read = true },
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .subresource_range = .{
            .aspect_mask = .{ .color = true },
            .base_mip_level = 0,
            .level_count = 1,
            .base_array_layer = 0,
            .layer_count = 1,
        },
    };

    ctx.dev.cmdPipelineBarrier(
        self.cmdbuf,
        .{ .compute_shader = true },
        .{ .transfer = true },
        .{},
        &.{},
        &.{},
        &.{barrier_to_transfer},
    );
}

fn prepareBufferForDownload(self: Frame, ctx: *const VulkanContext) void {
    const barrier_to_transfer = vk.BufferMemoryBarrier{
        .size = vk.WHOLE_SIZE,
        .offset = 0,
        .buffer = self.buffer,
        .src_access_mask = .{},
        .dst_access_mask = .{ .transfer_write = true },
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
    };

    ctx.dev.cmdPipelineBarrier(
        self.cmdbuf,
        .{ .top_of_pipe = true },
        .{ .transfer = true },
        .{},
        &.{},
        &.{barrier_to_transfer},
        &.{},
    );
}

fn dispatchDownload(self: Frame, ctx: *const VulkanContext) void {
    const copy_regions = [_]vk.BufferImageCopy{
        .{
            .image_extent = .{
                .width = self.extent.width,
                .height = self.extent.height,
                .depth = 1,
            },
            .image_offset = .{
                .x = 0,
                .y = 0,
                .z = 0,
            },
            .buffer_offset = 0,
            .buffer_row_length = 0,
            .buffer_image_height = 0,
            .image_subresource = .{
                .aspect_mask = .{ .plane_0 = true },
                .mip_level = 0,
                .base_array_layer = 0,
                .layer_count = 1,
            },
        },
        .{
            .image_extent = .{
                .width = self.extent.width / 2,
                .height = self.extent.height / 2,
                .depth = 1,
            },
            .image_offset = .{
                .x = 0,
                .y = 0,
                .z = 0,
            },
            .buffer_offset = self.extent.width * self.extent.height,
            .buffer_row_length = 0,
            .buffer_image_height = 0,
            .image_subresource = .{
                .aspect_mask = .{ .plane_1 = true },
                .mip_level = 0,
                .base_array_layer = 0,
                .layer_count = 1,
            },
        },
        .{
            .image_extent = .{
                .width = self.extent.width / 2,
                .height = self.extent.height / 2,
                .depth = 1,
            },
            .image_offset = .{
                .x = 0,
                .y = 0,
                .z = 0,
            },
            .buffer_offset = self.extent.width * self.extent.height + (self.extent.width / 2) * (self.extent.height / 2),
            .buffer_row_length = 0,
            .buffer_image_height = 0,
            .image_subresource = .{
                .aspect_mask = .{ .plane_2 = true },
                .mip_level = 0,
                .base_array_layer = 0,
                .layer_count = 1,
            },
        },
    };

    ctx.dev.cmdCopyImageToBuffer(
        self.cmdbuf,
        self.image,
        .transfer_src_optimal,
        self.buffer,
        &copy_regions,
    );
}

fn prepareBufferForRead(self: Frame, ctx: *const VulkanContext) void {
    const barrier_to_host = vk.BufferMemoryBarrier{
        .size = vk.WHOLE_SIZE,
        .offset = 0,
        .buffer = self.buffer,
        .src_access_mask = .{ .transfer_write = true },
        .dst_access_mask = .{ .host_read = true },
        .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
        .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
    };

    ctx.dev.cmdPipelineBarrier(
        self.cmdbuf,
        .{ .transfer = true },
        .{ .host = true },
        .{},
        &.{},
        &.{barrier_to_host},
        &.{},
    );
}
