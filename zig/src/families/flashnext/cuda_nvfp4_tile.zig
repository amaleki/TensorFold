//! Flash Next's NVFP4 expert tile: prompt tiles from factRows() rows, the 16-pair decode form below; same bits.
const std = @import("std");
const cuda = @import("cuda");

/// Rows from which NVFP4 experts take the prompt tiles (TF_FLASHNEXT_FACT_ROWS, 0 never), read once at load.
pub fn factRows() usize {
    // the startup check refused every malformed value already, so a plain default stands here
    const r = @import("sys").environment.read(usize, "TF_FLASHNEXT_FACT_ROWS", 64) catch 64;
    return if (r == 0) std.math.maxInt(usize) else r;
}

/// Pairs a routed item holds for an n-row pass: the prompt tile's, an expert's weights read once an item, or 16.
pub fn size(k: anytype, n: usize) usize {
    return if (n >= k.forms.fact_rows) cuda.experts.promptTile(.nvfp4) else 16;
}

/// Prompt tiles may select the K32 pipeline; decode calls take the decode form in equal waves; same bits.
/// `q`: the pass's NVFP4 rows scratch, which TF_FLASHNEXT_PROMPT_FP4_TC's tiles take (none: the W4A16 tiles).
/// The FP4 tiles take an epilogue at every pass size (decode and verify too): a row's W4A4 sums then do not depend on
/// the pass it lands in (chunking, cached prefixes, drafts), as the W4A16 forms' do not.
pub fn run(k: anytype, pt: usize, s: cuda.Stream, epi: cuda.experts.Epi, in: cuda.experts.Rows, l: cuda.experts.Layer, p: cuda.grouped.Plan, out: u64, items: usize, skip: i32, q: cuda.experts_tile.Rows4) !void {
    if (k.expert_tile) |*tile| if (tile.fp4Takes(epi) and q.codes != 0) return tile.run(s, epi, in, l, p, out, items, skip, q);
    if (pt != 16) if (k.expert_tile) |*tile| if (tile.takes(epi)) return tile.run(s, epi, in, l, p, out, items, skip, .{});
    const launch = if (pt == 16) &cuda.experts_waves.run else &cuda.experts.Nvfp4Experts.runFact;
    return launch(&k.nvfp4, s, epi, in, l, p, out, items, skip);
}

/// Whether the routed down of an n-row pass can store bf16 slots (TF_FLASHNEXT_MOE_B16): the prompt tile, the W4A16 down epilogue.
pub fn downB16(k: anytype, pt: usize) bool {
    if (pt == 16) return false;
    if (k.expert_tile) |*tile| return tile.takesDownB16();
    return false;
}

/// run(.down_f32) storing bf16 rows; only where downB16.
pub fn runDownB16(k: anytype, s: cuda.Stream, in: cuda.experts.Rows, l: cuda.experts.Layer, p: cuda.grouped.Plan, out: u64, items: usize, skip: i32) !void {
    const tile = if (k.expert_tile) |*t| t else return error.EpilogueNotBuilt;
    return tile.runDownB16(s, in, l, p, out, items, skip);
}

test {
    _ = @import("cuda_nvfp4_tile_test.zig");
}
