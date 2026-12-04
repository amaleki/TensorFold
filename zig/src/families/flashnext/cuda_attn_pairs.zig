//! A prompt pass's dense rows two a program (fn_attn_fused_pair): a tile's keys and values loaded once, the same bits.
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");
const Heads = @import("cuda_heads.zig").Heads;
const Pg = @import("cuda_glue.zig").Pg;

var setting: ?bool = null;

/// On by default (the same bits either way); TF_FLASHNEXT_ATTN_PAIRS=0: every prompt row its own program.
pub fn on() bool {
    // the startup check refused every malformed value already, so a plain default stands here
    if (setting == null) setting = @import("sys").environment.read(bool, "TF_FLASHNEXT_ATTN_PAIRS", true) catch true;
    return setting.?;
}

/// Rows [from, from + n) of a group: its pairs.
pub const Span = struct { from: usize, n: usize };

/// The pairs of `rows` rows from position `first`: the rows before the indexer selects, from an even position.
pub fn span(first: usize, rows: usize) Span {
    // a pair's rows end in the same 32-key tile: the first holds an odd count of keys, the second one more
    const dense = @min(rows, wt.dense_keys -| first);
    const from = @min(first & 1, dense);
    return .{ .from = from, .n = (dense - from) & ~@as(usize, 1) };
}

/// tri.attnFused over `rows` rows from position `first`: the pairs on their kernel, the rows around them as before.
pub fn fused(tri: anytype, q: u64, kc: u64, vc: u64, pos: u64, out: u64, ids: u64, nk: u64, sparse: u64, first: usize, rows: usize, h: Heads, pg: Pg) !void {
    if (comptime !@hasDecl(@TypeOf(tri), "attnFusedFrom")) return tri.attnFused(q, kc, vc, pos, out, ids, nk, sparse, rows, h, pg);
    const sp = span(first, rows);
    // the pair kernel's tile holds two rows of eight query heads a KV head, on contiguous caches
    if (sp.n == 0 or pg.pt != 0 or h.q != 8 * h.kv or !on()) return tri.attnFused(q, kc, vc, pos, out, ids, nk, sparse, rows, h, pg);
    if (sp.from > 0) try tri.attnFusedFrom(q, kc, vc, pos, out, ids, nk, sparse, h, 0, sp.from, false);
    try tri.attnFusedFrom(q, kc, vc, pos, out, ids, nk, sparse, h, sp.from, sp.n / 2, true);
    const done = sp.from + sp.n;
    if (done < rows) try tri.attnFusedFrom(q, kc, vc, pos, out, ids, nk, sparse, h, done, rows - done, false);
}

test "pairs: dense rows from an even position, two by two; the rest and every selected row alone" {
    const t = std.testing;
    try t.expectEqual(Span{ .from = 0, .n = 1024 }, span(0, 1024));
    try t.expectEqual(Span{ .from = 0, .n = 2 }, span(2048, 1024)); // positions 2048 and 2049; 2050 is left alone
    try t.expectEqual(Span{ .from = 1, .n = 2 }, span(2047, 1024));
    try t.expectEqual(Span{ .from = 1, .n = 0 }, span(2049, 1024));
    try t.expectEqual(Span{ .from = 0, .n = 0 }, span(2051, 1024));
    try t.expectEqual(Span{ .from = 0, .n = 0 }, span(4096, 1024));
    try t.expectEqual(Span{ .from = 1, .n = 298 }, span(7, 300));
    try t.expectEqual(Span{ .from = 0, .n = 0 }, span(6, 1));
    try t.expectEqual(Span{ .from = 1, .n = 0 }, span(7, 1));
}
