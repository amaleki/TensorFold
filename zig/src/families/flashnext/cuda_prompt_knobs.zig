//! Prompt-pass switches read once at load (environment).
const std = @import("std");

/// TF_FLASHNEXT_PROMPT_MX128=N: MXFP8 projections N columns wide or more take the relaxed 128 x 128 MXFP8 tile in prompt
/// passes (default 1024); 0 keeps the exact kernels everywhere. The tile's rows are not the exact kernels' bits.
pub fn mx128MinN() usize {
    const v = std.c.getenv("TF_FLASHNEXT_PROMPT_MX128") orelse return 1024;
    return std.fmt.parseInt(usize, std.mem.span(v), 10) catch 1024;
}

/// TF_FLASHNEXT_PROMPT_SHARED_MX=1: a prompt pass's MXFP8 shared expert (gate, up and down) takes that relaxed tile too,
/// whatever its width. Off by default: the shared expert's prompt rows keep the exact kernels' bits.
pub fn sharedMx() bool {
    const v = std.c.getenv("TF_FLASHNEXT_PROMPT_SHARED_MX") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// TF_FLASHNEXT_QSA_TC=1: the prompt passes' indexer scores run on bf16 tensor cores (flashnext_qsa_tc.cuh). Same products,
/// another add order: a near-tie at the top-512 cut can go the other way. Off by default.
pub fn qsaTc() bool {
    const v = std.c.getenv("TF_FLASHNEXT_QSA_TC") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// TF_FLASHNEXT_GDN_WY=1: prompt passes of 128 rows or more run the DeltaNet recurrence chunkwise (fn_gdn_wy, flashnext_gdn_wy.cuh,
/// 16-row chunks in the WY form on bf16 tensor cores). Not the same bits as fn_gdn_fused: another order of sums. Off by default.
pub fn gdnWy() bool {
    const v = std.c.getenv("TF_FLASHNEXT_GDN_WY") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// The fewest rows of a pass that take fn_gdn_wy (shorter passes keep the sequential kernel).
pub const gdn_wy_min_rows: usize = 128;

/// TF_FLASHNEXT_MOE_B16=1: prompt passes of `moe_b16_min_rows` rows or more store the MoE slots (each routed expert's output and the shared
/// expert's) in bf16 instead of fp32: the down kernels write half the bytes and the write-back reads half. Each slot is rounded once to
/// bf16 before the weighted fp32 sum, so the layer's output differs by rounding; off by default.
pub fn moeB16() bool {
    const v = std.c.getenv("TF_FLASHNEXT_MOE_B16") orelse return false;
    return std.mem.eql(u8, std.mem.span(v), "1");
}

/// The fewest rows of a pass that take bf16 slots (decode, verify and short passes keep fp32).
pub const moe_b16_min_rows: usize = 256;

test "unset, the MXFP8 projections of 1,024 columns or more take the prompt tile" {
    if (std.c.getenv("TF_FLASHNEXT_PROMPT_MX128") == null) try std.testing.expectEqual(@as(usize, 1024), mx128MinN());
}
