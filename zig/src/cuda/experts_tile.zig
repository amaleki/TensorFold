//! K32 shared expert staging preserves decode dots and scale FMAs; selected only by the Flash Next opt-in.
const std = @import("std");
const Module = @import("module.zig").Module;
const Function = @import("module.zig").Function;
const Driver = @import("driver.zig").Driver;
const Stream = @import("stream.zig").Stream;
const launch = @import("launch.zig");
const experts = @import("experts.zig");
const grouped = @import("grouped.zig");
pub const Mode = enum { off, up, both };
pub fn mode(value: ?[]const u8) !Mode {
    const v = value orelse return .off;
    if (std.mem.eql(u8, v, "0")) return .off;
    if (std.mem.eql(u8, v, "1")) return .up;
    if (std.mem.eql(u8, v, "2")) return .both;
    return error.BadPromptExpertTile;
}
/// TF_FLASHNEXT_PROMPT_FP4_TC: prompt tiles on the block-scaled FP4 mma (sm_121a), rows quantized to NVFP4 a pass.
/// 0 off (W4A16, the exact tiles), 1 gate/up only, 2 gate/up and down. Not bit-exact: an opt-in.
pub const Fp4 = enum(u8) { off = 0, up = 1, both = 2 };
pub fn fp4Mode(value: ?[]const u8) !Fp4 {
    const v = value orelse return .off;
    if (std.mem.eql(u8, v, "0")) return .off;
    if (std.mem.eql(u8, v, "1")) return .up;
    if (std.mem.eql(u8, v, "2")) return .both;
    return error.BadPromptFp4Tc;
}
/// The mode from the environment (an invalid value reads as off here; Kernels.load refuses it).
pub fn fp4Env() Fp4 {
    return fp4Mode(if (std.c.getenv("TF_FLASHNEXT_PROMPT_FP4_TC")) |v| std.mem.span(v) else null) catch .off;
}
/// A pass's NVFP4 rows scratch: codes [rows][k/2], e4m3 scales [rows][k/16], per-row factors [rows]; codes 0: none.
pub const Rows4 = struct {
    codes: u64 = 0,
    scales: u64 = 0,
    rowfac: u64 = 0,
    rows: usize = 0,
    pub fn withRows(q: Rows4, rows: usize) Rows4 {
        var r = q;
        r.rows = rows;
        return r;
    }
};

pub const Tile = struct {
    mod: Module,
    fns: [2]Function,
    resident: [2]usize,
    selection: Mode,
    fp4: Fp4 = .off,
    /// swiglu, down_f32, quant_rows
    fp4_fns: [3]Function = undefined,
    fp4_resident: [2]usize = .{ 0, 0 },
    /// The down tile storing bf16 rows (TF_FLASHNEXT_MOE_B16) and its resident blocks; loaded with the tile.
    down_b16: Function = undefined,
    down_b16_resident: usize = 0,
    pub const fp4_symbols = [3][:0]const u8{ "tf_nvfp4_fp4_swiglu", "tf_nvfp4_fp4_down_f32", "tf_nvfp4_quant_rows" };
    pub const fp4_shared = [2]u32{ 3 * (2048 + 256 + 4 * 2 * 2 * 576), 4 * (2048 + 256 + 4 * 2 * 576) };
    pub const symbols = [2][:0]const u8{ "tf_nvfp4_tile_swiglu", "tf_nvfp4_tile_down_f32" };
    pub const shared = [2]u32{ 4 * (4096 + 4 * 2 * 576), 3 * (4096 + 4 * 576) };
    pub fn load(d: *const Driver, sms: usize, selection: Mode, fp4: Fp4) !Tile {
        if (selection == .off and fp4 == .off) return error.PromptExpertTileDisabled;
        const kernels = @import("kernels.zig");
        if (!kernels.available) return error.BuiltWithoutKernels;
        var m = try Module.load(d, kernels.nvfp4_experts_tile);
        errdefer m.unload();
        var tile: Tile = .{ .mod = m, .fns = undefined, .resident = undefined, .selection = selection, .fp4 = fp4 };
        for (symbols, shared, &tile.fns, &tile.resident) |name, bytes, *f, *resident| {
            f.* = try m.function(name);
            resident.* = @max(1, try f.occupancy(128, bytes)) * sms;
        }
        tile.down_b16 = try m.function("tf_nvfp4_tile_down_b16");
        tile.down_b16_resident = @max(1, try tile.down_b16.occupancy(128, shared[1])) * sms;
        if (fp4 != .off) {
            for (fp4_symbols, &tile.fp4_fns) |name, *f| f.* = try m.function(name);
            for (fp4_shared, tile.fp4_fns[0..2], &tile.fp4_resident) |bytes, f, *resident| resident.* = @max(1, try f.occupancy(256, bytes)) * sms;
        }
        return tile;
    }
    pub fn unload(t: *Tile) void {
        t.mod.unload();
    }
    /// The W4A16 tile's epilogues (TF_FLASHNEXT_PROMPT_EXPERT_TILE).
    pub fn takes(t: *const Tile, epi: experts.Epi) bool {
        return t.selection != .off and (epi == .up or (epi == .down_f32 and t.selection == .both));
    }
    pub fn fp4Takes(t: *const Tile, epi: experts.Epi) bool {
        return t.fp4 != .off and (epi == .up or (epi == .down_f32 and t.fp4 == .both));
    }
    pub fn run(t: *const Tile, s: Stream, epi: experts.Epi, in: experts.Rows, l: experts.Layer, p: grouped.Plan, out: u64, items: usize, skip: i32, q: Rows4) !void {
        if (t.fp4Takes(epi) and q.codes != 0 and !(epi == .up and l.relu2)) return t.runFp4(s, epi, in, l, p, out, items, skip, q);
        if (!t.takes(epi) or (epi == .up and l.relu2)) return error.EpilogueNotBuilt;
        const gate = epi == .up;
        const index: usize = if (gate) 0 else 1;
        const n = if (gate) l.width else l.dims;
        const k = if (gate) l.dims else l.width;
        if (n == 0 or k == 0 or n % 32 != 0 or k % 32 != 0 or in.stride < k) return error.BadExpertShape;
        const grid = @min(items * ((n / 32 + 3) / 4), t.resident[index]);
        if (grid == 0) return;
        var a: launch.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(k / 32)));
        a.add(@as(i32, @intCast(n / 32)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(if (gate) l.limit else @as(f32, 0));
        a.add(skip);
        try launch.launch(t.fns[index], .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = 128 }, .shared = shared[index] }, s, &a);
    }
    /// Whether runDownB16 serves the down epilogue: the W4A16 tile takes it (TF_FLASHNEXT_PROMPT_EXPERT_TILE=2) and the FP4 tile does not.
    pub fn takesDownB16(t: *const Tile) bool {
        return t.selection == .both and !t.fp4Takes(.down_f32);
    }
    /// run(.down_f32) with the output rows in bf16 (each rounded once from the fp32 sums), the same plan, weights and sums.
    pub fn runDownB16(t: *const Tile, s: Stream, in: experts.Rows, l: experts.Layer, p: grouped.Plan, out: u64, items: usize, skip: i32) !void {
        if (!t.takesDownB16()) return error.EpilogueNotBuilt;
        const n = l.dims;
        const k = l.width;
        if (n == 0 or k == 0 or n % 32 != 0 or k % 32 != 0 or in.stride < k) return error.BadExpertShape;
        const grid = @min(items * ((n / 32 + 3) / 4), t.down_b16_resident);
        if (grid == 0) return;
        var a: launch.Args = .{};
        a.add(in.x);
        a.add(@as(i32, @intCast(in.stride)));
        a.add(@as(i32, 0));
        a.add(l.down);
        a.add(l.down_scale);
        a.add(@as(i32, @intCast(k / 32)));
        a.add(@as(i32, @intCast(n / 32)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(@as(f32, 0));
        a.add(skip);
        try launch.launch(t.down_b16, .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = 128 }, .shared = shared[1] }, s, &a);
    }
    /// The rows (q.rows of in.x) to NVFP4 in q, then the FP4 tile on them: same plan, weights and outputs as run.
    fn runFp4(t: *const Tile, s: Stream, epi: experts.Epi, in: experts.Rows, l: experts.Layer, p: grouped.Plan, out: u64, items: usize, skip: i32, q: Rows4) !void {
        const gate = epi == .up;
        const index: usize = if (gate) 0 else 1;
        const n = if (gate) l.width else l.dims;
        const k = if (gate) l.dims else l.width;
        if (n == 0 or k == 0 or n % 32 != 0 or k % 64 != 0 or in.stride < k) return error.BadExpertShape;
        if (q.rows == 0) return;
        var qa: launch.Args = .{};
        qa.add(in.x);
        qa.add(@as(i32, @intCast(in.stride)));
        qa.add(@as(i32, @intCast(q.rows)));
        qa.add(@as(i32, @intCast(k)));
        for ([_]u64{ q.codes, q.scales, q.rowfac }) |v| qa.add(v);
        try launch.launch(t.fp4_fns[2], .{ .grid = .{ .x = @intCast((q.rows + 7) / 8) }, .block = .{ .x = 256 } }, s, &qa);
        const grid = @min(items * ((n / 32 + 3) / 4), t.fp4_resident[index]);
        if (grid == 0) return;
        var a: launch.Args = .{};
        for ([_]u64{ q.codes, q.scales, q.rowfac }) |v| a.add(v);
        a.add(@as(i32, @intCast(if (gate) in.slots else 0)));
        a.add(@as(i32, @intCast(k)));
        a.add(if (gate) l.up else l.down);
        a.add(if (gate) l.up_scale else l.down_scale);
        a.add(@as(i32, @intCast(n / 32)));
        for ([_]u64{ p.items, p.counts, p.members, out }) |v| a.add(v);
        a.add(@as(i32, @intCast(n)));
        a.add(if (gate) l.limit else @as(f32, 0));
        a.add(skip);
        try launch.launch(t.fp4_fns[index], .{ .grid = .{ .x = @intCast(grid) }, .block = .{ .x = 256 }, .shared = fp4_shared[index] }, s, &a);
    }
};
test {
    _ = @import("experts_tile_test.zig");
}
