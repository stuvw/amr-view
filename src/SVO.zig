const std = @import("std");
const vk = @import("vulkan");

const Allocator = std.mem.Allocator;
const Io = std.Io;

const VulkanContext = @import("VulkanContext.zig").VulkanContext;

pub const SVO = @This();

pub const OctreeBranch = extern struct {
    child_idx: u32,
    child_mask: u32,
};

pub const OctreeLeaf = extern struct {
    qty: f32,
    w: f32,
};

pub const OctreeNode = extern union {
    branch: OctreeBranch,
    leaf: OctreeLeaf,
    raw: u64,
};

pub const SVOChunk = struct {
    size: usize,
    buffer: vk.Buffer,
    memory: vk.DeviceMemory,
    dev_addr: vk.DeviceAddress,

    pub fn create(ctx: *const VulkanContext, size: usize) !SVOChunk {
        const buffer = try createBuffer(ctx, size);
        errdefer destroyBuffer(ctx, buffer);
        const memory = try allocateBufferMemory(ctx, buffer);
        errdefer freeBufferMemory(ctx, memory);
        const bda = getBufferDeviceAddress(ctx, buffer);

        return .{
            .size = size,
            .buffer = buffer,
            .memory = memory,
            .dev_addr = bda,
        };
    }

    pub fn destroy(self: SVOChunk, ctx: *const VulkanContext) void {
        freeBufferMemory(ctx, self.memory);
        destroyBuffer(ctx, self.buffer);
    }

    pub fn upload(self: SVOChunk, ctx: *const VulkanContext, reader: *Io.File.Reader, upload_cmdbuf: vk.CommandBuffer, upload_buffer: vk.Buffer, upload_slice: []u8) !void {
        var num_bytes_left = self.size;
        var offset: usize = 0;

        const upload_fence = try ctx.dev.createFence(&.{}, null);
        defer ctx.dev.destroyFence(upload_fence, null);

        while (num_bytes_left > 0) {
            const num_bytes_to_copy = @min(upload_slice.len, num_bytes_left);

            try reader.interface.readSliceAll(upload_slice[0..num_bytes_to_copy]);

            // NOTE: cmdbuf has the reset_command_buffer set, no need to manually reset it here
            try ctx.dev.beginCommandBuffer(upload_cmdbuf, &.{ .flags = .{ .one_time_submit = true } });

            ctx.dev.cmdCopyBuffer(
                upload_cmdbuf,
                upload_buffer,
                self.buffer,
                &[_]vk.BufferCopy{.{
                    .src_offset = 0,
                    .dst_offset = offset,
                    .size = num_bytes_to_copy,
                }},
            );

            const buffer_barrier = vk.BufferMemoryBarrier{
                .src_access_mask = .{ .transfer_write = true },
                .dst_access_mask = .{ .shader_read = true },
                .src_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .dst_queue_family_index = vk.QUEUE_FAMILY_IGNORED,
                .buffer = self.buffer,
                .offset = offset,
                .size = num_bytes_to_copy,
            };

            ctx.dev.cmdPipelineBarrier(
                upload_cmdbuf,
                .{ .transfer = true },
                .{ .compute_shader = true },
                .{},
                &.{},
                &.{buffer_barrier},
                &.{},
            );

            try ctx.dev.endCommandBuffer(upload_cmdbuf);

            try ctx.dev.resetFences(&[_]vk.Fence{upload_fence});
            try ctx.dev.queueSubmit(ctx.compute_queue.handle, &[_]vk.SubmitInfo{.{
                .command_buffer_count = 1,
                .p_command_buffers = &.{upload_cmdbuf},
            }}, upload_fence);

            _ = try ctx.dev.waitForFences(&[_]vk.Fence{upload_fence}, .true, std.math.maxInt(u64));

            num_bytes_left -= num_bytes_to_copy;
            offset += num_bytes_to_copy;
        }

        _ = try ctx.dev.queueWaitIdle(ctx.compute_queue.handle);
    }

    fn createBuffer(ctx: *const VulkanContext, size: usize) !vk.Buffer {
        return try ctx.dev.createBuffer(&.{
            .size = size,
            .usage = .{
                .transfer_dst = true,
                .storage_buffer = true,
                .shader_device_address = true,
            },
            .sharing_mode = .exclusive,
        }, null);
    }

    fn destroyBuffer(ctx: *const VulkanContext, buffer: vk.Buffer) void {
        ctx.dev.destroyBuffer(buffer, null);
    }

    fn allocateBufferMemory(ctx: *const VulkanContext, buffer: vk.Buffer) !vk.DeviceMemory {
        const reqs = ctx.dev.getBufferMemoryRequirements(buffer);

        const mem = try ctx.allocate_bda(reqs, .{ .device_local = true });

        try ctx.dev.bindBufferMemory(buffer, mem, 0);

        return mem;
    }

    fn freeBufferMemory(ctx: *const VulkanContext, memory: vk.DeviceMemory) void {
        ctx.dev.freeMemory(memory, null);
    }

    fn getBufferDeviceAddress(ctx: *const VulkanContext, buffer: vk.Buffer) vk.DeviceAddress {
        return ctx.dev.getBufferDeviceAddress(&.{ .buffer = buffer });
    }
};

chunks: []SVOChunk,
chunk_size: vk.DeviceSize,
chunk_shift: vk.DeviceSize,
chunk_ptr_buffer: vk.Buffer,
chunk_ptr_buffer_mem: vk.DeviceMemory,

pub fn create(ctx: *const VulkanContext, allocator: Allocator, io: Io, filename: []const u8, upload_cmdbuf: vk.CommandBuffer) !SVO {
    const file = try openFile(filename, io);
    errdefer file.close(io);

    const file_size = try getFileSize(io, file);

    var file_reader = file.reader(io, &.{});

    const metadata = try SVOFileMetadata.create(allocator, &file_reader, file_size);
    defer metadata.destroy(allocator);

    metadata.print();

    const chunk_size =
        @as(u64, 1) << @intCast(std.math.log2(ctx.max_alloc_size));
    const chunk_shift = std.math.log2(chunk_size / @sizeOf(OctreeNode));

    const size_bytes = metadata.num_nodes * @sizeOf(OctreeNode);
    const num_full_chunks = size_bytes / chunk_size;
    const last_chunk_size = size_bytes % chunk_size;

    var num_chunks = num_full_chunks;
    if (last_chunk_size != 0) {
        num_chunks += 1;
    }

    const chunks = try allocator.alloc(SVOChunk, num_chunks);
    errdefer allocator.free(chunks);

    for (0..num_full_chunks) |i| {
        chunks[i] = try SVOChunk.create(ctx, chunk_size);
    }

    if (last_chunk_size != 0) {
        chunks[num_chunks - 1] = try SVOChunk.create(ctx, last_chunk_size);
    }

    errdefer for (chunks) |chunk| {
        chunk.destroy(ctx);
    };

    const chunk_ptr_buf = try createChunkPointerBuffer(ctx, num_chunks);
    errdefer destroyChunkPointerBuffer(ctx, chunk_ptr_buf);
    const chunk_ptr_mem = try allocateChunkPointerBufferMemory(ctx, chunk_ptr_buf);
    errdefer freeChunkPointerBufferMemory(ctx, chunk_ptr_mem);
    const chunk_ptr_slice = try mapChunkPointerBufferMemory(ctx, chunk_ptr_mem, num_chunks);
    errdefer unmapChunkPointerBufferMemory(ctx, chunk_ptr_mem);

    for (chunks, chunk_ptr_slice) |chunk, *ptr| {
        ptr.* = chunk.dev_addr;
    }

    // 128 MiB
    const upload_buffer_size = 128 * 1024 * 1024;

    const upload_buffer = try createUploadBuffer(ctx, upload_buffer_size);
    defer destroyUploadBuffer(ctx, upload_buffer);
    const upload_buffer_mem = try allocateUploadBufferMemory(ctx, upload_buffer);
    defer freeUploadBufferMemory(ctx, upload_buffer_mem);
    const upload_slice = try mapUploadBufferMemory(ctx, upload_buffer_mem, upload_buffer_size);
    defer unmapUploadBufferMemory(ctx, upload_buffer_mem);

    std.log.info("Uploading SVO to VRAM...", .{});

    for (chunks) |chunk| {
        try chunk.upload(ctx, &file_reader, upload_cmdbuf, upload_buffer, upload_slice);
    }

    return .{
        .chunks = chunks,
        .chunk_size = chunk_size,
        .chunk_shift = chunk_shift,
        .chunk_ptr_buffer = chunk_ptr_buf,
        .chunk_ptr_buffer_mem = chunk_ptr_mem,
    };
}

pub fn destroy(self: SVO, ctx: *const VulkanContext, allocator: Allocator) void {
    freeChunkPointerBufferMemory(ctx, self.chunk_ptr_buffer_mem);
    destroyChunkPointerBuffer(ctx, self.chunk_ptr_buffer);
    for (self.chunks) |chunk| {
        chunk.destroy(ctx);
    }
    allocator.free(self.chunks);
}

fn createChunkPointerBuffer(ctx: *const VulkanContext, num_chunks: usize) !vk.Buffer {
    return try ctx.dev.createBuffer(&.{
        .size = @sizeOf(vk.DeviceSize) * num_chunks,
        .usage = .{ .storage_buffer = true },
        .sharing_mode = .exclusive,
    }, null);
}

fn destroyChunkPointerBuffer(ctx: *const VulkanContext, chunk_ptr_buf: vk.Buffer) void {
    ctx.dev.destroyBuffer(chunk_ptr_buf, null);
}

fn allocateChunkPointerBufferMemory(ctx: *const VulkanContext, chunk_ptr_buf: vk.Buffer) !vk.DeviceMemory {
    const reqs = ctx.dev.getBufferMemoryRequirements(chunk_ptr_buf);

    const mem = try ctx.allocate(reqs, .{
        .device_local = true,
        .host_visible = true,
    });

    try ctx.dev.bindBufferMemory(chunk_ptr_buf, mem, 0);

    return mem;
}

fn freeChunkPointerBufferMemory(ctx: *const VulkanContext, mem: vk.DeviceMemory) void {
    ctx.dev.freeMemory(mem, null);
}

fn mapChunkPointerBufferMemory(ctx: *const VulkanContext, mem: vk.DeviceMemory, num_chunks: usize) ![]vk.DeviceSize {
    const ptr = try ctx.dev.mapMemory(mem, 0, num_chunks, .{});

    return @as([*]vk.DeviceSize, @ptrCast(@alignCast(ptr)))[0..num_chunks];
}

fn unmapChunkPointerBufferMemory(ctx: *const VulkanContext, mem: vk.DeviceMemory) void {
    ctx.dev.unmapMemory(mem);
}

fn createUploadBuffer(ctx: *const VulkanContext, size: usize) !vk.Buffer {
    return try ctx.dev.createBuffer(&.{
        .size = size,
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

fn freeUploadBufferMemory(ctx: *const VulkanContext, mem: vk.DeviceMemory) void {
    ctx.dev.freeMemory(mem, null);
}

fn mapUploadBufferMemory(ctx: *const VulkanContext, mem: vk.DeviceMemory, size: usize) ![]u8 {
    const ptr = try ctx.dev.mapMemory(mem, 0, size, .{});

    return @as([*]u8, @ptrCast(ptr))[0..size];
}

fn unmapUploadBufferMemory(ctx: *const VulkanContext, mem: vk.DeviceMemory) void {
    ctx.dev.unmapMemory(mem);
}

fn openFile(filename: []const u8, io: Io) !Io.File {
    if (!std.mem.endsWith(u8, filename, ".amrv")) {
        return error.InvalidFormat;
    }

    const cwd = Io.Dir.cwd();

    return try cwd.openFile(io, filename, .{});
}

fn getFileSize(io: Io, file: Io.File) !usize {
    const stat = try file.stat(io);
    return stat.size;
}

pub const SVOFileMetadata = struct {
    pub const Version = extern struct { major: u8, minor: u8, patch: u8 };

    version: Version,
    num_nodes: u64,
    num_branches: u64,
    num_leaves: u64,
    max_depth: u64,
    root_size: f32,
    root_pos: [3]f32,
    simulation_name: ?[]u8,
    field: ?[]u8,
    weight: ?[]u8,

    pub fn create(allocator: std.mem.Allocator, reader: *Io.File.Reader, file_size: usize) !SVOFileMetadata {
        var simulation_name: ?[]u8 = null;
        var num_nodes: u64 = 0;
        var num_branches: u64 = 0;
        var num_leaves: u64 = 0;
        var max_depth: u64 = 0;
        var root_size: f32 = 0;
        var root_pos: [3]f32 = .{ 0.0, 0.0, 0.0 };
        var field: ?[]u8 = null;
        var weight: ?[]u8 = null;
        var version: Version = undefined;

        const magic = "AMR-VIEW";
        var magic_buf: [magic.len]u8 = undefined;

        try reader.interface.readSliceAll(&magic_buf);

        if (!std.mem.eql(u8, magic, &magic_buf)) {
            return error.InvalidFormat;
        }

        try reader.interface.readSliceAll(std.mem.asBytes(&version));

        switch (version.major) {
            0 => {
                try switch (version.minor) {
                    1 => {
                        try reader.interface.discardAll(5);
                        try reader.interface.readSliceAll(std.mem.asBytes(&num_nodes));
                        try reader.interface.readSliceAll(std.mem.asBytes(&num_branches));
                        try reader.interface.readSliceAll(std.mem.asBytes(&num_leaves));
                        try reader.interface.readSliceAll(std.mem.asBytes(&max_depth));
                        try reader.interface.readSliceAll(std.mem.asBytes(&root_size));
                        try reader.interface.readSliceAll(std.mem.asBytes(&root_pos));
                    },
                    2 => {
                        try reader.interface.readSliceAll(std.mem.asBytes(&num_nodes));
                        try reader.interface.readSliceAll(std.mem.asBytes(&num_branches));
                        try reader.interface.readSliceAll(std.mem.asBytes(&num_leaves));
                        try reader.interface.readSliceAll(std.mem.asBytes(&max_depth));
                        try reader.interface.readSliceAll(std.mem.asBytes(&root_size));
                        try reader.interface.readSliceAll(std.mem.asBytes(&root_pos));

                        var sim_name_size: u64 = undefined;
                        try reader.interface.readSliceAll(std.mem.asBytes(&sim_name_size));
                        simulation_name = try allocator.alloc(u8, sim_name_size);
                        try reader.interface.readSliceAll(simulation_name.?);

                        var field_size: u64 = undefined;
                        try reader.interface.readSliceAll(std.mem.asBytes(&field_size));
                        field = try allocator.alloc(u8, field_size);
                        try reader.interface.readSliceAll(field.?);

                        var weight_size: u64 = undefined;
                        try reader.interface.readSliceAll(std.mem.asBytes(&weight_size));
                        weight = try allocator.alloc(u8, weight_size);
                        try reader.interface.readSliceAll(weight.?);
                    },
                    else => error.UnsupportedFile,
                };
            },
            else => return error.UnsupportedFile,
        }

        const header_size = reader.pos;

        if (file_size != header_size + num_nodes * @sizeOf(OctreeNode)) {
            return error.CorruptedFile;
        }

        return .{
            .version = version,
            .num_nodes = num_nodes,
            .num_branches = num_branches,
            .num_leaves = num_leaves,
            .max_depth = max_depth,
            .root_size = root_size,
            .root_pos = root_pos,
            .simulation_name = simulation_name,
            .field = field,
            .weight = weight,
        };
    }

    pub fn destroy(self: @This(), allocator: std.mem.Allocator) void {
        if (self.simulation_name) |n| {
            allocator.free(n);
        }
        if (self.field) |f| {
            allocator.free(f);
        }
        if (self.weight) |w| {
            allocator.free(w);
        }
    }

    pub fn print(self: @This()) void {
        std.log.info("File version: {d}.{d}.{d}", .{
            self.version.major,
            self.version.minor,
            self.version.patch,
        });
        std.log.info("{d} nodes ({d} branches + {d} leaves)", .{
            self.num_nodes,
            self.num_branches,
            self.num_leaves,
        });
        std.log.info("Cutout center: ({d},{d},{d})", .{
            self.root_pos[0],
            self.root_pos[1],
            self.root_pos[2],
        });
        std.log.info(
            "Cutout edge width: {d}",
            .{self.root_size},
        );
        std.log.info(
            "Max node depth: {d}",
            .{self.max_depth},
        );
        if (self.simulation_name) |name| {
            std.log.info("Simulation: {s}", .{name});
        }
        if (self.field) |field| {
            std.log.info("Field: {s}", .{field});
        }
        if (self.weight) |weight| {
            std.log.info("Weight: {s}", .{weight});
        }
    }
};
