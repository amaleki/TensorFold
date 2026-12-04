//! The checkpoint shape one build's Flash Next CUDA engine holds: Flash Next's own, or Qwen4-35B-A3B's.
//! The executable's root names the second one (`pub const flashnext_a3b = true`, from -Dflashnext-shape=a3b).

const std = @import("std");
const root = @import("root");

pub const Kind = enum { flash_next, a3b };

pub const kind: Kind = if (@hasDecl(root, "flashnext_a3b") and root.flashnext_a3b) .a3b else .flash_next;

/// What differs between the two checkpoints; every other constant follows from these or is common to both.
pub const Shape = struct {
    layers: usize,
    dims: usize,
    low: usize,
    experts: usize,
    /// Routed experts a token takes; its slots add the shared expert.
    top_k: usize,
    moe_w: usize,
    q_heads: usize,
    /// DeltaNet value heads (16 key heads either way).
    gdn_nv: usize,
    window: usize,
};

pub const flash_next: Shape = .{ .layers = 48, .dims = 2560, .low = 320, .experts = 512, .top_k = 10, .moe_w = 640, .q_heads = 24, .gdn_nv = 48, .window = 262144 };
pub const a3b: Shape = .{ .layers = 40, .dims = 2048, .low = 256, .experts = 256, .top_k = 8, .moe_w = 512, .q_heads = 16, .gdn_nv = 32, .window = 1048576 };

pub const shape: Shape = switch (kind) {
    .flash_next => flash_next,
    .a3b => a3b,
};

test "both shapes keep the layer pattern, the 256-column blocks and whole value heads a key head" {
    for ([_]Shape{ flash_next, a3b }) |s| {
        try std.testing.expectEqual(@as(usize, 0), s.layers % 4);
        try std.testing.expectEqual(@as(usize, 0), s.dims % 256);
        try std.testing.expectEqual(@as(usize, 0), s.low % 32);
        try std.testing.expectEqual(@as(usize, 0), s.moe_w % 32);
        try std.testing.expectEqual(@as(usize, 0), s.gdn_nv % 16);
        try std.testing.expectEqual(s.q_heads * 256, s.gdn_nv * 128);
    }
}
