const vk = @import("vulkan");

const VulkanContext = @import("VulkanContext.zig").VulkanContext;

pub const ComputePipeline = @This();

const normal_shader_spv align(@alignOf(u32)) = @embedFile("./shaders/spirv/octree_traversal_normal.spv").*;
const vr180_shader_spv align(@alignOf(u32)) = @embedFile("./shaders/spirv/octree_traversal_vr180.spv").*;
const vr360_shader_spv align(@alignOf(u32)) = @embedFile("./shaders/spirv/octree_traversal_vr360.spv").*;

pub const Mode = enum {
    normal,
    vr180,
    vr360,
};

pub const PushConstant = extern struct {
    camera_pos: [3]f32,
    pad_1: u8 = undefined,
    camera_dir: [3]f32,
    pad_2: u8 = undefined,
    camera_right: [3]f32,
    pad_3: u8 = undefined,
    camera_up: [3]f32,
    pad_4: u8 = undefined,
    root_pos: [3]f32,
    root_size: f32,
    under_color: [4]f32,
    over_color: [4]f32,
    bad_color: [4]f32,
    chunk_shift: u64,
    num_chunks: u32,
    camera_fov: f32,
    min_val: f32,
    max_val: f32,

    pub fn create(
        root_pos: [3]f32,
        root_size: f32,
        under_color: [4]f32,
        over_color: [4]f32,
        bad_color: [4]f32,
        chunk_shift: u64,
        num_chunks: u32,
        camera_fov: f32,
        min_val: f32,
        max_val: f32,
    ) PushConstant {
        return .{
            .root_pos = root_pos,
            .root_size = root_size,
            .under_color = under_color,
            .over_color = over_color,
            .bad_color = bad_color,
            .chunk_shift = chunk_shift,
            .num_chunks = num_chunks,
            .camera_fov = camera_fov,
            .min_val = min_val,
            .max_val = max_val,
            .camera_pos = undefined,
            .camera_dir = undefined,
            .camera_right = undefined,
            .camera_up = undefined,
        };
    }

    pub fn update(
        self: *PushConstant,
        camera_pos: [3]f32,
        camera_dir: [3]f32,
        camera_up: [3]f32,
    ) void {
        self.camera_pos = camera_pos;
        self.camera_dir = camera_dir;
        self.camera_up = camera_up;

        self.camera_right = .{
            camera_dir[1] * camera_up[2] - camera_dir[2] * camera_up[1],
            camera_dir[2] * camera_up[0] - camera_dir[0] * camera_up[2],
            camera_dir[0] * camera_up[1] - camera_dir[1] * camera_up[0],
        };
    }
};

pipeline: vk.Pipeline,
pipeline_layout: vk.PipelineLayout,
desc_set_layout: vk.DescriptorSetLayout,

pub fn create(ctx: *const VulkanContext, mode: Mode) !ComputePipeline {
    const desc_set_layout = try createDescriptorSetLayout(ctx);
    errdefer destroyDescriptorSetLayout(ctx, desc_set_layout);

    const pipeline_layout = try createPipelineLayout(ctx, desc_set_layout);
    errdefer destroyPipelineLayout(ctx, pipeline_layout);

    const pipeline = try createPipeline(ctx, pipeline_layout, mode);
    errdefer destroyPipeline(ctx, pipeline);

    return .{
        .pipeline = pipeline,
        .pipeline_layout = pipeline_layout,
        .desc_set_layout = desc_set_layout,
    };
}

pub fn destroy(self: ComputePipeline, ctx: *const VulkanContext) void {
    destroyPipeline(ctx, self.pipeline);
    destroyPipelineLayout(ctx, self.pipeline_layout);
    destroyDescriptorSetLayout(ctx, self.desc_set_layout);
}

fn createDescriptorSetLayout(ctx: *const VulkanContext) !vk.DescriptorSetLayout {
    return try ctx.dev.createDescriptorSetLayout(&.{
        .binding_count = 5,
        .p_bindings = &[_]vk.DescriptorSetLayoutBinding{
            .{
                .binding = 0, // Y plane
                .descriptor_type = .storage_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 1, // U plane
                .descriptor_type = .storage_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 2, // V plane
                .descriptor_type = .storage_image,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 3, // colormap
                .descriptor_type = .combined_image_sampler,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
            .{
                .binding = 4, // chunk pointers
                .descriptor_type = .storage_buffer,
                .descriptor_count = 1,
                .stage_flags = .{ .compute = true },
            },
        },
    }, null);
}

fn destroyDescriptorSetLayout(ctx: *const VulkanContext, desc_set_layout: vk.DescriptorSetLayout) void {
    ctx.dev.destroyDescriptorSetLayout(desc_set_layout, null);
}

fn createPipelineLayout(ctx: *const VulkanContext, desc_set_layout: vk.DescriptorSetLayout) !vk.PipelineLayout {
    return try ctx.dev.createPipelineLayout(&.{
        .set_layout_count = 1,
        .p_set_layouts = &.{desc_set_layout},
        .push_constant_range_count = 1,
        .p_push_constant_ranges = &.{
            vk.PushConstantRange{
                .stage_flags = .{ .compute = true },
                .offset = 0,
                .size = @sizeOf(PushConstant),
            },
        },
    }, null);
}

fn destroyPipelineLayout(ctx: *const VulkanContext, pipeline_layout: vk.PipelineLayout) void {
    ctx.dev.destroyPipelineLayout(pipeline_layout, null);
}

fn createPipeline(ctx: *const VulkanContext, pipeline_layout: vk.PipelineLayout, mode: Mode) !vk.Pipeline {
    const shader_module = try ctx.dev.createShaderModule(&.{
        .code_size = switch (mode) {
            .normal => normal_shader_spv.len,
            .vr180 => vr180_shader_spv.len,
            .vr360 => vr360_shader_spv.len,
        },
        .p_code = switch (mode) {
            .normal => @ptrCast(&normal_shader_spv),
            .vr180 => @ptrCast(&vr180_shader_spv),
            .vr360 => @ptrCast(&vr360_shader_spv),
        },
    }, null);
    defer ctx.dev.destroyShaderModule(shader_module, null);

    var pipeline: vk.Pipeline = .null;

    _ = try ctx.dev.createComputePipelines(
        .null,
        &[_]vk.ComputePipelineCreateInfo{
            .{
                .flags = .{},
                .layout = pipeline_layout,
                .base_pipeline_index = -1,
                .base_pipeline_handle = .null,
                .stage = .{
                    .flags = .{},
                    .stage = .{ .compute = true },
                    .module = shader_module,
                    .p_name = "main",
                    .p_specialization_info = null,
                },
            },
        },
        null,
        (&pipeline)[0..1],
    );

    return pipeline;
}

fn destroyPipeline(ctx: *const VulkanContext, pipeline: vk.Pipeline) void {
    ctx.dev.destroyPipeline(pipeline, null);
}

pub fn bindPipeline(self: ComputePipeline, ctx: *const VulkanContext, cmdbuf: vk.CommandBuffer) void {
    ctx.dev.cmdBindPipeline(
        cmdbuf,
        .compute,
        self.pipeline,
    );
}

pub fn bindDescriptorSet(self: ComputePipeline, ctx: *const VulkanContext, cmdbuf: vk.CommandBuffer, desc_set: vk.DescriptorSet) void {
    ctx.dev.cmdBindDescriptorSets(
        cmdbuf,
        .compute,
        self.pipeline_layout,
        0,
        &.{desc_set},
        &.{},
    );
}

pub fn updateConstants(self: ComputePipeline, ctx: *const VulkanContext, cmdbuf: vk.CommandBuffer, pc: *const PushConstant) void {
    ctx.dev.cmdPushConstants(
        cmdbuf,
        self.pipeline_layout,
        .{ .compute = true },
        0,
        @sizeOf(PushConstant),
        @ptrCast(pc),
    );
}
