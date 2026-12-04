// Flash Next prompt attention on pairs of dense rows: fn_attn_fused's sums, a tile's keys and values loaded once.

// fn_attn_fused from row R0 of the pass's group (the rows around its pairs).
extern "C" __global__ void __launch_bounds__(128) fn_attn_fused_from(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                     const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                     float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                     const int* __restrict__ SPR, int H, int HK, int G, int CH,
                                                                     float SCALE, int IDW, int QSA, int R0) {
    attn_chunks<1, true, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, IDW, QSA, {}, R0);
}

// fn_attn_fused over pairs of dense rows from row R0 (an even position, eight query heads a KV head): each row's bits.
extern "C" __global__ void __launch_bounds__(128) fn_attn_fused_pair(const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ KC,
                                                                     const __nv_bfloat16* __restrict__ VC, const int* __restrict__ POS0,
                                                                     float* __restrict__ OUT, const int* __restrict__ IDS, const int* __restrict__ NKR,
                                                                     const int* __restrict__ SPR, int H, int HK, int G, int CH,
                                                                     float SCALE, int IDW, int QSA, int R0) {
    attn_chunks<1, true, true, false, true>(Q, KC, VC, POS0, OUT, nullptr, nullptr, IDS, NKR, SPR, H, HK, G, CH, 1, SCALE, IDW, QSA, {}, R0);
}
