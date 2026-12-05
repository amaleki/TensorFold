//! The shared batched head and last-row write-back, split without changing launch arguments.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const HcKeep = batch.HcKeep;
const dims = wt.dims;
const wide = wt.wide;
const streams = wt.streams;
const vocab = wt.vocab;
const pss_n = batch.pss_n;
pub fn head(self: anytype, logits_host: ?[]u8) !void {
    const s = self.s;
    const n = self.rows;
    const mixer_keep: HcKeep = if (self.hooks.keep) |kp| kp.mixer else .{};
    switch (self.hooks.logits) {
        .none => {
            if (self.hooks.streams == 0 and mixer_keep.h == 0) return;
            try self.writeback(0, n);
            try self.copy(self.hooks.streams, s.h, n * wide * 2);
            if (mixer_keep.h != 0) try self.readoutKeep(self.m.mixer, 0, n, mixer_keep);
            return;
        },
        .all => {
            try self.writeback(0, n);
            try self.copy(self.hooks.streams, s.h, n * wide * 2);
            var row0: usize = 0;
            for (self.lanes) |l| {
                try self.copy(l.streams, s.h + row0 * wide * 2, l.rows * wide * 2);
                row0 += l.rows;
            }
            try self.readoutKeep(self.m.mixer, 0, n, mixer_keep);
            const out = if (self.hooks.logits_out != 0) self.hooks.logits_out else return error.UnexpectedTensor;
            if (if (logits_host == null) fast(self, n) else null) |h2| try h2.project(self, self.m.head.native.?, out, n, self.hooks.head_k) else try projectHeadAs(self, out, n, self.hooks.head_k != @import("cuda_batch_state.zig").head_sampled);
            row0 = 0;
            for (self.lanes) |l| {
                try self.copy(l.logits, out + row0 * vocab * 2, l.rows * vocab * 2);
                row0 += l.rows;
            }
            if (logits_host) |lh| {
                try self.complete();
                const d = self.stream.d;
                try cuda.memory.download(d, out + (n - 1) * vocab * 2, std.mem.sliceAsBytes(lh)[0 .. vocab * 2]);
            }
        },
        .last => {
            // the last row's streams, sums, gates and MoE slots moved to row 0, which keeps 16-byte alignment
            const r = n - 1;
            if (self.hooks.streams != 0) {
                // every row written back and kept, then the last row's streams and sums at row 0
                try self.writeback(0, n);
                try self.copy(self.hooks.streams, s.h, n * wide * 2);
                if (r > 0) {
                    try self.copy(s.h, s.h + r * wide * 2, wide * 2);
                    try self.copy(s.pss, s.pss + r * pss_n * 4, pss_n * 4);
                }
            } else if (r > 0) {
                try self.copy(s.h, s.h + r * wide * 2, wide * 2);
                try self.copy(s.pss, s.pss + r * pss_n * 4, pss_n * 4);
                try self.copy(s.inj, s.inj + r * streams * 2, streams * 2);
                const yb: usize = if (self.slots_b16) 2 else 4; // TF_FLASHNEXT_MOE_B16: the slots' rows are bf16
                try self.copy(s.y, s.y + r * s.slots * dims * yb, s.slots * dims * yb);
                try self.copy(s.wts, s.wts + r * s.slots * 4, s.slots * 4);
                if (self.pending_f32) try self.copy(s.moe_f32, s.moe_f32 + r * dims * 4, dims * 4);
            }
            if (self.hooks.streams == 0) try self.writeback(0, 1);
            try self.readout(self.m.mixer, 0, 1);
            try projectHeadAs(self, s.logits, 1, true); // a prompt's last row: one row, the exact head
            if (logits_host) |lh| {
                try self.complete();
                const d = self.stream.d;
                try cuda.memory.download(d, s.logits, std.mem.sliceAsBytes(lh)[0 .. vocab * 2]);
            }
        },
    }
}

/// The two-stage head for these rows: asked for, loaded, one GPU, the whole BF16 head on its one-slice lane tile.
fn fast(self: anytype, n: usize) ?*const @import("cuda_head2.zig").Head2 {
    const h2 = self.m.head2 orelse return null;
    const w = self.m.head.native orelse return null;
    if (self.hooks.head_k == 0 or self.hooks.head_k == @import("cuda_batch_state.zig").head_sampled or self.m.collective != null or self.m.head.n != vocab or n > @import("cuda_head2.zig").max_rows) return null;
    if (w.mode != .bf16 or w.scale != 1.0 or cuda.qmmf.slices(w) != 1 or n >= cuda.qmmf.prompt_rows) return null;
    return h2;
}

/// Column tiles keep their own reduction order; each gathered row restores global vocabulary order.
pub fn projectHead(self: anytype, out: u64, n: usize) !void {
    return projectHeadAs(self, out, n, true);
}

/// `exact`: every pass but one of sampled whole rows (Hooks.head_k == head_sampled) keeps the BF16 head, so a greedy
/// reply is the same drafted or not; only those sampled rows take TF_FLASHNEXT_HEAD_FULL_MXFP8's copy.
pub fn projectHeadAs(self: anytype, out: u64, n: usize, exact: bool) !void {
    const s = self.s;
    if (self.m.head.n == vocab) {
        const w = if (exact) self.m.head else self.m.head_full orelse self.m.head;
        _ = try self.lane(s.mixed, s.xsm, w, out, s.dummy, n, 1);
        return;
    }
    if (self.m.head.n != vocab / 2 or n > s.cap or n > s.head_rows) return error.UnexpectedTensor;
    const c = self.m.collective orelse return error.TensorParallelUnavailable;
    _ = try self.lane(s.mixed, s.xsm, self.m.head, s.head_local, s.dummy, n, 1);
    for (0..n) |r| try c.gather(self.stream, s.head_local + r * vocab, out + r * vocab * 2, vocab / 2);
}
