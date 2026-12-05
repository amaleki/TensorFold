//! Owned affine or native lane projections; packed device views borrow these exact buffers.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");

pub const Projection = struct {
    w: cuda.DeviceBuffer,
    s: cuda.DeviceBuffer,
    b: cuda.DeviceBuffer,
    n: usize,
    k: usize,
    native: ?cuda.qmmf.Weight = null,

    pub fn free(self: *Projection) void {
        self.w.free();
        self.s.free();
        self.b.free();
    }

    pub fn empty(d: *const cuda.Driver) Projection {
        const z: cuda.DeviceBuffer = .{ .d = d, .ptr = 0, .len = 0 };
        return .{ .w = z, .s = z, .b = z, .n = 0, .k = 0 };
    }
};

/// Repack the checkpoint's BF16 bits without rounding or widening the resident weight.
pub fn dense(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    return denseAs(gpa, driver, t, .body);
}

/// Which BF16 projections TF_FLASHNEXT_DENSE_MXFP8 re-quantizes at load: 0 (default) none, 1 every dense projection but the
/// lm_head, all every one. Re-quantized weights are E4M3 with one UE8M0 scale per 32 inputs (what NVIDIA's Flash Next
/// checkpoint ships), read by the MXFP8 qmmf kernels at a little over half the bytes; the numerics change.
pub const Role = enum { body, head };

/// TF_FLASHNEXT_HEAD_FULL_MXFP8=1: beside the BF16 lm_head the two-stage head needs (cuda_head2.zig), an MXFP8 copy that
/// scores the passes needing whole rows (sampled draws, masks): greedy rows keep the exact two-stage head, the others read
/// half the bytes. About 0.5 GiB more on the device; whole-row scores are then the MXFP8 copy's, not the BF16 head's.
pub fn headFullMx() bool {
    const v = std.c.getenv("TF_FLASHNEXT_HEAD_FULL_MXFP8") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

pub fn requantize(role: Role) !bool {
    const v = std.mem.span(std.c.getenv("TF_FLASHNEXT_DENSE_MXFP8") orelse return false);
    if (std.mem.eql(u8, v, "0")) return false;
    if (std.mem.eql(u8, v, "1")) return role == .body;
    if (std.mem.eql(u8, v, "all")) return true;
    return error.BadDenseMxfp8;
}

/// One 32-input group of BF16 bits as E4M3 codes and the UE8M0 scale byte 2^(s-127) they share: the smallest power of two
/// that brings the group's largest magnitude to 448 or below, so no code saturates; a zero group keeps scale one.
pub fn quantGroup(bits: []const u16, codes: []u8) u8 {
    var amax: f32 = 0;
    for (bits) |b| amax = @max(amax, @abs(@as(f32, @bitCast(@as(u32, b) << 16))));
    if (amax == 0 or !std.math.isFinite(amax)) {
        for (codes, bits) |*c, b| c.* = core.exlr8.codec.e4m3FromF32(@bitCast(@as(u32, b) << 16));
        return 127;
    }
    const f = std.math.frexp(amax / 448.0);
    const e: i32 = std.math.clamp(if (f.significand > 0.5) f.exponent else f.exponent - 1, -127, 127);
    const inv = std.math.ldexp(@as(f32, 1), -e);
    for (codes, bits) |*c, b| c.* = core.exlr8.codec.e4m3FromF32(@as(f32, @bitCast(@as(u32, b) << 16)) * inv);
    return @intCast(e + 127);
}

fn mxRows(bytes: []const u8, codes: []u8, scales: []u8, k: usize, from: usize, to: usize) void {
    var bits: [32]u16 = undefined;
    for (from..to) |row| for (0..k / 32) |g| {
        const at = row * k + g * 32;
        for (&bits, 0..) |*v, i| v.* = std.mem.readInt(u16, bytes[(at + i) * 2 ..][0..2], .little);
        scales[row * (k / 32) + g] = quantGroup(&bits, codes[at..][0..32]);
    };
}

/// A BF16 [n, k] projection re-quantized to MXFP8 on the host (rows split across threads), then packed as `mxfp8` packs one.
pub fn denseMx(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor) !Projection {
    const n = t.dim(0);
    const k = t.dim(1);
    const codes = try gpa.alloc(u8, n * k);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, n * k / 32);
    defer gpa.free(scales);
    const workers = @min(16, @max(1, std.Thread.getCpuCount() catch 1));
    var threads: [16]?std.Thread = @splat(null);
    const step = (n + workers - 1) / workers;
    for (0..workers) |w| {
        const from = @min(n, w * step);
        const to = @min(n, from + step);
        if (from == to) continue;
        threads[w] = std.Thread.spawn(.{}, mxRows, .{ t.bytes, codes, scales, k, from, to }) catch blk: {
            mxRows(t.bytes, codes, scales, k, from, to);
            break :blk null;
        };
    }
    for (threads) |th| if (th) |h| h.join();
    return mxfp8(gpa, driver, .{ .dtype = .f8_e4m3, .rank = 2, .shape = .{ n, k, 1, 1, 1 }, .bytes = codes }, .{ .dtype = .u8, .rank = 2, .shape = .{ n, k / 32, 1, 1, 1 }, .bytes = scales });
}

pub fn denseAs(gpa: std.mem.Allocator, driver: *const cuda.Driver, t: core.safetensors.Tensor, role: Role) !Projection {
    if (t.rank != 2 or t.dtype != .bf16 or t.dim(0) == 0 or t.dim(1) == 0 or t.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = t.dim(0);
    const k = t.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (t.bytes.len != try std.math.mul(usize, count, 2)) return error.UnexpectedTensor;
    if (try requantize(role)) return denseMx(gpa, driver, t);
    const input = try gpa.alloc(u16, count);
    defer gpa.free(input);
    for (input, 0..) |*v, i| v.* = std.mem.readInt(u16, t.bytes[i * 2 ..][0..2], .little);
    const tiled = try gpa.alloc(u16, cuda.nvfp4.padded(n) * k);
    defer gpa.free(tiled);
    cuda.qmmf.packBf16(tiled, input, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, std.mem.sliceAsBytes(tiled));
    p.n = n;
    p.k = k;
    p.native = cuda.modelopt.bf16Weight(p.w.ptr, n, k);
    return p;
}

/// E4M3 codes and UE8M0 group-32 scales are permuted only; calibration metadata is not applied as another scale.
pub fn mxfp8(gpa: std.mem.Allocator, driver: *const cuda.Driver, w: core.safetensors.Tensor, s: core.safetensors.Tensor) !Projection {
    if (w.rank != 2 or w.dtype != .f8_e4m3 or w.dim(0) == 0 or w.dim(1) == 0 or w.dim(1) % 64 != 0)
        return error.UnexpectedTensor;
    const n = w.dim(0);
    const k = w.dim(1);
    const count = try std.math.mul(usize, n, k);
    if (w.bytes.len != count or !s.is(.u8, &.{ n, k / 32 }) or s.bytes.len != count / 32)
        return error.UnexpectedTensor;
    const codes = try gpa.alloc(u8, cuda.mxfp8.padded(n) * k);
    defer gpa.free(codes);
    const scales = try gpa.alloc(u8, codes.len / 32);
    defer gpa.free(scales);
    cuda.mxfp8.packCodes(codes, w.bytes, n, k);
    cuda.mxfp8.packScales(scales, s.bytes, n, k);
    var p = Projection.empty(driver);
    p.w = try cuda.DeviceBuffer.fromHost(driver, codes);
    errdefer p.w.free();
    p.s = try cuda.DeviceBuffer.fromHost(driver, scales);
    p.n = n;
    p.k = k;
    p.native = cuda.mxfp8.weight(p.w.ptr, p.s.ptr, n, k);
    return p;
}

test "MXFP8 groups: no code saturates, a power-of-two group round-trips exactly, zero keeps scale one" {
    var bits: [32]u16 = undefined;
    var codes: [32]u8 = undefined;
    for (&bits, 0..) |*b, i| b.* = @truncate(@as(u32, @bitCast(@as(f32, @floatFromInt(i)) - 15.5)) >> 16);
    const s = quantGroup(&bits, &codes);
    const scale = std.math.ldexp(@as(f32, 1), @as(i32, s) - 127);
    for (codes, bits) |c, b| {
        const x: f32 = @bitCast(@as(u32, b) << 16);
        const y = core.exlr8.codec.e4m3Value(c) * scale;
        try std.testing.expect(c & 0x7f != 0x7f and @abs(y - x) <= @abs(x) / 16 + 0x1p-20);
    }
    for (&bits, 0..) |*b, i| b.* = @truncate(@as(u32, @bitCast(std.math.ldexp(@as(f32, 1), @as(i32, @intCast(i % 8)) - 30))) >> 16);
    const p = quantGroup(&bits, &codes);
    for (codes, bits) |c, b| try std.testing.expectEqual(@as(f32, @bitCast(@as(u32, b) << 16)), core.exlr8.codec.e4m3Value(c) * std.math.ldexp(@as(f32, 1), @as(i32, p) - 127));
    @memset(&bits, 0);
    try std.testing.expectEqual(@as(u8, 127), quantGroup(&bits, &codes));
}
