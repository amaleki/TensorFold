// K32 expert staging adapted from MiaAI-Lab patch 0014; MIT notice in THIRD_PARTY_NOTICES.md.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "experts.cuh"
#include "common/fp_pairs.cuh"

namespace tf_nvfp4_tile {

constexpr int BLOCK4 = 36;
constexpr int XBYTES_PER_TILE = 2 * 32 * 16;

using tf_common::cp4;

using tf_common::fp4pair;

using tf_common::e4m3f;

__device__ __forceinline__ void mma0(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) { qmm_frag::mma0(d, a0, a1, a2, a3, b0, b1); }

template <int M>
struct WStage {
  uint4 w[M];
  uint4 s[M];
};

template <int M, int RT>
__device__ __forceinline__ void scompute(float (&acc)[M][RT][NTW][4], const WStage<M>& st, const char* xs, int lane) {
  uint4 xf[RT][2];
#pragma unroll
  for (int r = 0; r < RT; ++r)
#pragma unroll
    for (int h = 0; h < 2; ++h) xf[r][h] = *reinterpret_cast<const uint4*>(xs + (r * XBYTES_PER_TILE) + (h * 32 + lane) * 16);
  constexpr int NF = M * 2 * NTW;
  float pp[2][RT][4];
  float sc[2][2];
#pragma unroll
  for (int f = 0; f <= NF; ++f) {
    if (f < NF) {
      const int m = f / (2 * NTW), h = (f / NTW) & 1, j = f % NTW;
      const uint32_t word = comp(st.w[m], j);
      const uint32_t b0 = fp4pair(word, 8 * h), b1 = fp4pair(word, 8 * h + 4);
      const uint32_t sw = comp(st.s[m], 2 * h + (j >> 1));
      const int sh = (j & 1) * 16;
      sc[f & 1][0] = e4m3f((sw >> sh) & 0xFFu);
      sc[f & 1][1] = e4m3f((sw >> (sh + 8)) & 0xFFu);
#pragma unroll
      for (int r = 0; r < RT; ++r) mma0(pp[f & 1][r], xf[r][h].x, xf[r][h].y, xf[r][h].z, xf[r][h].w, b0, b1);
    }
    if (f > 0) {
      const int g = f - 1, m = g / (2 * NTW), j = g % NTW;
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        float(&a)[4] = acc[m][r][j];
        a[0] = fmaf(pp[g & 1][r][0], sc[g & 1][0], a[0]);
        a[1] = fmaf(pp[g & 1][r][1], sc[g & 1][1], a[1]);
        a[2] = fmaf(pp[g & 1][r][2], sc[g & 1][0], a[2]);
        a[3] = fmaf(pp[g & 1][r][3], sc[g & 1][1], a[3]);
      }
    }
  }
}

template <int M, int EPI, int WARPS, int RT, int S>
__device__ __forceinline__ void qchunk(char* smem, const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                       const uint4* blk, bool active, const float* __restrict__ scale, int e, int KG,
                                       const int* __restrict__ members, int first, int cnt, int r0, void* out, int N,
                                       int cb, float limit, int tid, int lane, int gq, int t, int wp) {
  constexpr int NT = WARPS * 32, CP = (RT * 256 + NT - 1) / NT;
  constexpr int WSLAB = M * BLOCK4 * 16, XBYTES = 4 * XBYTES_PER_TILE, STRIDE = XBYTES + WARPS * WSLAB;
  const __nv_bfloat16* csrc[CP];
  int cdst[CP];
  bool cok[CP];
#pragma unroll
  for (int i = 0; i < CP; ++i) {
    const int idx = tid + i * NT, rr = idx >> 4, w = idx & 15;
    cok[i] = idx < RT * 256 && r0 + rr < cnt;
    const int pr = cok[i] ? __ldg(members + first + r0 + rr) : 0;
    csrc[i] = X + (size_t)(slots ? pr / slots : pr) * x_stride + 2 * w;
    const int lane2 = (rr & 7) * 4 + ((w & 7) >> 1);
    cdst[i] = (rr >> 4) * XBYTES_PER_TILE + ((w >> 3) * 32 + lane2) * 16 + ((w & 1) * 2 + ((rr >> 3) & 1)) * 4;
  }
  auto stage = [&](int g, int slot) {
    char* base = smem + slot * STRIDE;
#pragma unroll
    for (int i = 0; i < CP; ++i)
      if (cok[i]) cp4(base + cdst[i], csrc[i] + g * 32);
    if (active) {
      const uint4* src = blk + (size_t)g * (M * BLOCK4);
      char* dst = base + XBYTES + wp * WSLAB;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        cp16(dst + (m * BLOCK4 + lane) * 16, src + m * BLOCK4 + lane);
        if (lane < 4) cp16(dst + (m * BLOCK4 + 32 + lane) * 16, src + m * BLOCK4 + 32 + lane);
      }
    }
  };
  bool v0[RT], v1[RT];
  int pr0[RT], pr1[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const int b = r0 + 16 * r;
    v0[r] = b + gq < cnt;
    v1[r] = b + gq + 8 < cnt;
    pr0[r] = v0[r] ? __ldg(members + first + b + gq) : 0;
    pr1[r] = v1[r] ? __ldg(members + first + b + gq + 8) : 0;
  }
  float acc[M][RT][NTW][4];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < NTW; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    if (s < KG) stage(s, s);
    cp_commit();
  }
  for (int g = 0; g < KG; ++g) {
    cp_wait<S - 2>();
    __syncthreads();
    if (g + S - 1 < KG) stage(g + S - 1, (g + S - 1) % S);
    cp_commit();
    if (active) {
      const char* base = smem + (g % S) * STRIDE;
      const char* wsm = base + XBYTES + wp * WSLAB;
      WStage<M> st;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        st.w[m] = *reinterpret_cast<const uint4*>(wsm + (m * BLOCK4 + lane) * 16);
        st.s[m] = *reinterpret_cast<const uint4*>(wsm + (m * BLOCK4 + 32 + t) * 16);
      }
      scompute<M, RT>(acc, st, base, lane);
    }
  }
  cp_wait<0>();
  __syncthreads();
  if (!active) return;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const float gs = __ldg(scale + e * M + m);
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < NTW; ++j)
#pragma unroll
        for (int q = 0; q < 4; ++q) acc[m][r][j][q] *= gs;
  }
#pragma unroll
  for (int r = 0; r < RT; ++r) epilogue<EPI, M, RT>(acc, r, out, N, cb * COLS + 2 * t, pr0[r], pr1[r], v0[r], v1[r], limit);
}

template <int M, int EPI, int WARPS, int RTMAX, int S>
__device__ __forceinline__ void tile_body(const __nv_bfloat16* __restrict__ X, int x_stride, int slots,
                                          const uint4* __restrict__ W, const float* __restrict__ scale, int KG, int NB,
                                          const int* __restrict__ items, const int* __restrict__ counts,
                                          const int* __restrict__ members, void* __restrict__ out, int N, float limit,
                                          int skip) {
  extern __shared__ __align__(16) char smem[];
  const int tid = threadIdx.x, lane = tid & 31, gq = lane >> 2, t = lane & 3, wp = tid >> 5;
  const int groups = (NB + WARPS - 1) / WARPS;
  const int units = __ldg(counts) * groups;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * WARPS + wp;
    const bool active = cb < NB;
    const uint4* blk = W + ((size_t)e * NB + (active ? cb : 0)) * (size_t)KG * (M * BLOCK4);
    for (int r0 = 0; r0 < cnt;) {
      const int rt = (cnt - r0 + 15) >> 4;
      if (RTMAX >= 4 && rt >= 4) {
        if constexpr (RTMAX >= 4)
          qchunk<M, EPI, WARPS, 4, S>(smem, X, x_stride, slots, blk, active, scale, e, KG, members, first, cnt, r0, out, N, cb, limit, tid, lane, gq, t, wp);
        r0 += 64;
      } else if (RTMAX >= 3 && rt == 3) {
        if constexpr (RTMAX >= 3)
          qchunk<M, EPI, WARPS, 3, S>(smem, X, x_stride, slots, blk, active, scale, e, KG, members, first, cnt, r0, out, N, cb, limit, tid, lane, gq, t, wp);
        r0 += 48;
      } else if (RTMAX >= 2 && rt >= 2) {
        if constexpr (RTMAX >= 2)
          qchunk<M, EPI, WARPS, 2, S>(smem, X, x_stride, slots, blk, active, scale, e, KG, members, first, cnt, r0, out, N, cb, limit, tid, lane, gq, t, wp);
        r0 += 32;
      } else {
        qchunk<M, EPI, WARPS, 1, S>(smem, X, x_stride, slots, blk, active, scale, e, KG, members, first, cnt, r0, out, N, cb, limit, tid, lane, gq, t, wp);
        r0 += 16;
      }
    }
  }
}

}

#define TF_TILE4(NAME, M, EPI, RT, S)                                                                              \
  extern "C" __global__ void __launch_bounds__(128)                                                              \
      NAME(const __nv_bfloat16* __restrict__ X, int x_stride, int slots, const uint4* __restrict__ W,             \
           const float* __restrict__ scale, int KG, int NB, const int* __restrict__ items,                        \
           const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out, int N,         \
           float limit, int skip) {                                                                              \
    tf_nvfp4_tile::tile_body<M, EPI, 4, RT, S>(X, x_stride, slots, W, scale, KG, NB, items, counts, members, \
                                                    out, N, limit, skip);                                        \
  }
TF_TILE4(tf_nvfp4_tile_swiglu, 2, 2, 4, 4)
TF_TILE4(tf_nvfp4_tile_down_f32, 1, 0, 2, 3)
// The same down tile storing bf16 rows (EPI 3: epilogue()'s plain bf16 store), TF_FLASHNEXT_MOE_B16.
TF_TILE4(tf_nvfp4_tile_down_b16, 1, 3, 2, 3)

// ---- Wave 3 ----
// TF_FLASHNEXT_PROMPT_FP4_TC (sm_121a): rows quantized to NVFP4 (tf_nvfp4_quant_rows) times the same packed weights
// on the block-scaled FP4 mma (mxf4nvf4, m16n8k64). Not bit-exact with the tiles above (W4A4, not W4A16): an opt-in.
// 8 warps a CTA; a warp pair shares one 32-column block's staged weights, warp q taking n8 tiles 2q, 2q + 1.
#include "mma4.cuh"
#include "nvfp4q.cuh"

namespace tf_nvfp4_tile2 {

using tf_nvfp4_tile::BLOCK4;
using tf_nvfp4_tile::XBYTES_PER_TILE;
using tf_common::cp4;
using tf_common::fp4pair;
using tf_common::e4m3f;

constexpr int WARPS = 8, CBS = WARPS / 2;

template <int EPI, int M, int RT>
__device__ __forceinline__ void epi2(const float (&acc)[M][RT][2][4], int r, void* out, int N, int col0, int pr0, int pr1,
                                     bool v0, bool v1, float limit) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    if (!(h ? v1 : v0)) continue;
    const size_t row = (size_t)(h ? pr1 : pr0) * N;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const int col = col0 + 8 * j;
      const float a0 = acc[0][r][j][2 * h], a1 = acc[0][r][j][2 * h + 1];
      if constexpr (EPI == 0) {
        *reinterpret_cast<float2*>(reinterpret_cast<float*>(out) + row + col) = make_float2(a0, a1);
      } else {
        const float o0 = swiglu(a0, acc[M - 1][r][j][2 * h], limit), o1 = swiglu(a1, acc[M - 1][r][j][2 * h + 1], limit);
        *reinterpret_cast<__nv_bfloat162*>(reinterpret_cast<__nv_bfloat16*>(out) + row + col) = __floats2bfloat162_rn(o0, o1);
      }
    }
  }
}

// ---- Track A: NVFP4 rows ----
// A row's codes, a 64-input step at a time (32 bytes): logical byte B at 8 * ((B >> 2) & 3) + 4 * (B >> 4) + (B & 3),
// so lane t's a0 / a2 are one 8-byte load. Logical input l of a 16-block is the block's input
// (l & 12) | (l & 1) << 1 | (l >> 1) & 1: the order the weights' bytes land in after prmt (fp4b below). A weight
// word's lane t holds inputs 4t .. 4t + 3 of each 16-block (the X staging above permutes k the same way).
// rowfac = 1 / g, g a power of two putting the row's amax / 6 at e4m3's top (448); block scales e4m3(g * amax_b / 6).
__device__ __forceinline__ int lphys(int l) { return (l & 12) | ((l & 1) << 1) | ((l >> 1) & 1); }

__device__ __forceinline__ float max_nan(float a, float b) { return (a > b || a != a) ? a : b; }

// lane (g, t)'s B register for one k32 group: source lanes 4g + 2(t & 1) and + 1, bytes (h, h + 2), h = t >> 1
__device__ __forceinline__ uint32_t fp4b(uint32_t wa, uint32_t wb, uint32_t sel) { return __byte_perm(wa, wb, sel); }

template <int EPI, int M, int RT>
__device__ __forceinline__ void epi4(float (&acc)[M][RT][2][4], int r, void* out, int N, int col0, int pr0, int pr1, bool v0,
                                     bool v1, float f0, float f1, float limit) {
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      acc[m][r][j][0] *= f0;
      acc[m][r][j][1] *= f0;
      acc[m][r][j][2] *= f1;
      acc[m][r][j][3] *= f1;
    }
  epi2<EPI, M, RT>(acc, r, out, N, col0, pr0, pr1, v0, v1, limit);
}

constexpr int XROW = 32;  // a row's step codes
template <int M, int RT>
struct Geo4 {
  static constexpr int XC = 64 * XROW, XS = 64 * 4, WSLAB = 2 * M * BLOCK4 * 16, STRIDE = XC + XS + CBS * WSLAB;
};

template <int M, int EPI, int RT, int S>
__device__ __forceinline__ void qchunk4(char* smem, const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xsc,
                                        const float* __restrict__ rowfac, int slots, int K, const uint4* blk, bool active,
                                        const float* __restrict__ scale, int e, int KS, const int* __restrict__ members,
                                        int first, int cnt, int r0, void* out, int N, int cb, float limit, int tid, int lane,
                                        int gq, int t, int c, int q) {
  using G = Geo4<M, RT>;
  // staging: rows (RT * 16) x (2 x 16 B codes + 4 B scales); thread tid takes row tid >> 1, half tid & 1
  const int srow = tid >> 1, shalf = tid & 1;
  const bool sok = srow < RT * 16 && r0 + srow < cnt;
  const int spr = sok ? __ldg(members + first + r0 + srow) : 0;
  const int sx = slots ? spr / slots : spr;
  const uint8_t* csrc = codes + (size_t)sx * (K / 2) + shalf * 16;
  const uint8_t* ssrc = xsc + (size_t)sx * (K / 16);
  auto stage = [&](int s, int slot) {
    char* base = smem + slot * G::STRIDE;
    if (sok) {
      cp16(base + srow * XROW + shalf * 16, csrc + s * 32);
      if (!shalf) cp4(base + G::XC + srow * 4, ssrc + s * 4);
    }
    if (active) {
      const uint4* src = blk + (size_t)s * (2 * M * BLOCK4);
      char* dst = base + G::XC + G::XS + c * G::WSLAB;
#pragma unroll
      for (int i = q * 32 + lane; i < 2 * M * BLOCK4; i += 64) cp16(dst + i * 16, src + i);
    }
  };
  bool v0[RT], v1[RT];
  int pr0[RT], pr1[RT];
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const int b = r0 + 16 * r;
    v0[r] = b + gq < cnt;
    v1[r] = b + gq + 8 < cnt;
    pr0[r] = v0[r] ? __ldg(members + first + b + gq) : 0;
    pr1[r] = v1[r] ? __ldg(members + first + b + gq + 8) : 0;
  }
  float acc[M][RT][2][4];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < 2; ++j) acc[m][r][j][0] = acc[m][r][j][1] = acc[m][r][j][2] = acc[m][r][j][3] = 0.f;
  // rows staged past cnt hold stale bytes: their sums are never stored, and a row's mma only reads its own row
  const uint32_t wsel = (t >> 1) ? 0x7531u : 0x6420u;
  const int bs = 2 * 0 + (gq & 1);
#pragma unroll
  for (int s = 0; s < S - 1; ++s) {
    if (s < KS) stage(s, s);
    cp_commit();
  }
  for (int s = 0; s < KS; ++s) {
    cp_wait<S - 2>();
    __syncthreads();
    if (s + S - 1 < KS) stage(s + S - 1, (s + S - 1) % S);
    cp_commit();
    if (active) {
      const char* base = smem + (s % S) * G::STRIDE;
      uint32_t a[RT][4], sa[RT];
#pragma unroll
      for (int r = 0; r < RT; ++r) {
        const uint2 lo = *reinterpret_cast<const uint2*>(base + (16 * r + gq) * XROW + 8 * t);
        const uint2 hi = *reinterpret_cast<const uint2*>(base + (16 * r + gq + 8) * XROW + 8 * t);
        a[r][0] = lo.x;
        a[r][1] = hi.x;
        a[r][2] = lo.y;
        a[r][3] = hi.y;
        sa[r] = *reinterpret_cast<const uint32_t*>(base + G::XC + (16 * r + gq + 8 * (t & 1)) * 4);
      }
      const char* wsm = base + G::XC + G::XS + c * G::WSLAB;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        uint32_t bw[2][2], sb[2][2];  // [k32 group][j]: B register, the group's two scale bytes (h0, h1)
#pragma unroll
        for (int gg = 0; gg < 2; ++gg) {
          const char* p = wsm + (gg * M + m) * BLOCK4 * 16;
          const uint4 A = *reinterpret_cast<const uint4*>(p + (4 * gq + 2 * (t & 1)) * 16);
          const uint4 B = *reinterpret_cast<const uint4*>(p + (4 * gq + 2 * (t & 1) + 1) * 16);
          const uint4 Sc = *reinterpret_cast<const uint4*>(p + 512 + (gq >> 1) * 16);
          // n8 tile j = 2q + jj: words j of the source lanes; scale words j >> 1 = q (h0) and 2 + q (h1)
          const uint32_t s0 = q ? Sc.y : Sc.x, s1 = q ? Sc.w : Sc.z;
#pragma unroll
          for (int jj = 0; jj < 2; ++jj) {
            const int j = 2 * q + jj;
            bw[gg][jj] = fp4b(comp(A, j), comp(B, j), wsel);
            const uint32_t b = 2 * jj + bs;  // byte (j & 1) * 2 + (g & 1)
            sb[gg][jj] = __byte_perm(s0, s1, b | ((b + 4) << 4));
          }
        }
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const uint32_t sbj = __byte_perm(sb[0][jj], sb[1][jj], 0x5410u);
#pragma unroll
          for (int r = 0; r < RT; ++r) mma4::mma_fp4(acc[m][r][jj], a[r], bw[0][jj], bw[1][jj], sa[r], sbj);
        }
      }
    }
  }
  cp_wait<0>();
  __syncthreads();
  if (!active) return;
#pragma unroll
  for (int m = 0; m < M; ++m) {
    const float gs = __ldg(scale + e * M + m);
#pragma unroll
    for (int r = 0; r < RT; ++r)
#pragma unroll
      for (int j = 0; j < 2; ++j)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[m][r][j][k] *= gs;
  }
#pragma unroll
  for (int r = 0; r < RT; ++r) {
    const float f0 = v0[r] ? __ldg(rowfac + (slots ? pr0[r] / slots : pr0[r])) : 0.f;
    const float f1 = v1[r] ? __ldg(rowfac + (slots ? pr1[r] / slots : pr1[r])) : 0.f;
    epi4<EPI, M, RT>(acc, r, out, N, cb * COLS + 16 * q + 2 * t, pr0[r], pr1[r], v0[r], v1[r], f0, f1, limit);
  }
}

template <int M, int EPI, int RTMAX, int S>
__device__ __forceinline__ void body4(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xsc,
                                      const float* __restrict__ rowfac, int slots, int K, const uint4* __restrict__ W,
                                      const float* __restrict__ scale, int NB, const int* __restrict__ items,
                                      const int* __restrict__ counts, const int* __restrict__ members, void* __restrict__ out,
                                      int N, float limit, int skip) {
  extern __shared__ __align__(16) char smem[];
  const int tid = threadIdx.x, lane = tid & 31, gq = lane >> 2, t = lane & 3, wp = tid >> 5, c = wp >> 1, q = wp & 1;
  const int groups = (NB + CBS - 1) / CBS, KS = K / 64;
  const int units = __ldg(counts) * groups;
  for (int unit = blockIdx.x; unit < units; unit += gridDim.x) {
    const int it = unit / groups, cg = unit - it * groups;
    const int e = __ldg(items + 3 * it), first = __ldg(items + 3 * it + 1), cnt = __ldg(items + 3 * it + 2);
    if (e == skip) continue;
    const int cb = cg * CBS + c;
    const bool active = cb < NB;
    const uint4* blk = W + ((size_t)e * NB + (active ? cb : 0)) * (size_t)(K / 32) * (M * BLOCK4);
    for (int r0 = 0; r0 < cnt;) {
      const int rt = (cnt - r0 + 15) >> 4;
      if (rt >= 4) {
        qchunk4<M, EPI, 4, S>(smem, codes, xsc, rowfac, slots, K, blk, active, scale, e, KS, members, first, cnt, r0, out, N, cb, limit, tid, lane, gq, t, c, q);
        r0 += 64;
      } else if (rt == 3) {
        qchunk4<M, EPI, 3, S>(smem, codes, xsc, rowfac, slots, K, blk, active, scale, e, KS, members, first, cnt, r0, out, N, cb, limit, tid, lane, gq, t, c, q);
        r0 += 48;
      } else if (rt == 2) {
        qchunk4<M, EPI, 2, S>(smem, codes, xsc, rowfac, slots, K, blk, active, scale, e, KS, members, first, cnt, r0, out, N, cb, limit, tid, lane, gq, t, c, q);
        r0 += 32;
      } else {
        qchunk4<M, EPI, 1, S>(smem, codes, xsc, rowfac, slots, K, blk, active, scale, e, KS, members, first, cnt, r0, out, N, cb, limit, tid, lane, gq, t, c, q);
        r0 += 16;
      }
    }
  }
}

}  // namespace tf_nvfp4_tile2

#define TF_TILE_FP4(NAME, M, EPI, S)                                                                               \
  extern "C" __global__ void __launch_bounds__(256, 2)                                                           \
      NAME(const uint8_t* __restrict__ codes, const uint8_t* __restrict__ xsc, const float* __restrict__ rowfac,   \
           int slots, int K, const uint4* __restrict__ W, const float* __restrict__ scale, int NB,                \
           const int* __restrict__ items, const int* __restrict__ counts, const int* __restrict__ members,        \
           void* __restrict__ out, int N, float limit, int skip) {                                               \
    tf_nvfp4_tile2::body4<M, EPI, 4, S>(codes, xsc, rowfac, slots, K, W, scale, NB, items, counts, members, out, N, limit, skip); \
  }
TF_TILE_FP4(tf_nvfp4_fp4_swiglu, 2, 2, 3)
TF_TILE_FP4(tf_nvfp4_fp4_down_f32, 1, 0, 4)

// rows x [rows][ldx] bf16 to NVFP4 codes [rows][K / 2] (the step order above), e4m3 scales [rows][K / 16], rowfac [rows]:
// a warp a row. K % 64 == 0.
extern "C" __global__ void __launch_bounds__(256)
    tf_nvfp4_quant_rows(const __nv_bfloat16* __restrict__ x, int ldx, int rows, int K, uint8_t* __restrict__ codes,
                        uint8_t* __restrict__ scales, float* __restrict__ rowfac) {
  const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (row >= rows) return;
  const __nv_bfloat16* src = x + (size_t)row * ldx;
  const int nb = K / 16;
  float amax = 0.f;
  for (int b = lane; b < nb; b += 32) {
    const uint4* p = reinterpret_cast<const uint4*>(src + b * 16);
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const uint4 u = p[v];
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        amax = tf_nvfp4_tile2::max_nan(amax, fabsf(__uint_as_float(w[i] << 16)));
        amax = tf_nvfp4_tile2::max_nan(amax, fabsf(__uint_as_float(w[i] & 0xFFFF0000u)));
      }
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) amax = tf_nvfp4_tile2::max_nan(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
  // g = 2^floor(log2(2688 / amax)), 1 for a zero or non-finite row
  float g = 1.f;
  if (amax > 0.f && amax < 3.0e38f) {
    int ex;
    frexpf(2688.f / amax, &ex);
    g = ldexpf(1.f, ex - 1);
  }
  if (lane == 0) rowfac[row] = 1.f / g;
  for (int b = lane; b < nb; b += 32) {
    float f[16];
    const uint4* p = reinterpret_cast<const uint4*>(src + b * 16);
#pragma unroll
    for (int v = 0; v < 2; ++v) {
      const uint4 u = p[v];
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        f[8 * v + 2 * i] = __uint_as_float(w[i] << 16);
        f[8 * v + 2 * i + 1] = __uint_as_float(w[i] & 0xFFFF0000u);
      }
    }
    float bm = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) bm = tf_nvfp4_tile2::max_nan(bm, fabsf(f[i]));
    const nvfp4q::Scale sc = nvfp4q::block_scale(bm, g);
    uint32_t wd[2] = {0u, 0u};
#pragma unroll
    for (int l = 0; l < 16; ++l) wd[l >> 3] |= nvfp4q::e2m1(f[tf_nvfp4_tile2::lphys(l)] * sc.mul) << (4 * (l & 7));
    // logical bytes 8 * (b & 3) .. + 7 of step b >> 2: two words at 8t + 4c, t = (2 (b & 3) + {0, 1}) & 3, c = (b & 3) >> 1
    const int bl = b & 3, cc = bl >> 1;
    uint8_t* dst = codes + (size_t)row * (K / 2) + (b >> 2) * 32;
    *reinterpret_cast<uint32_t*>(dst + 8 * ((2 * bl) & 3) + 4 * cc) = wd[0];
    *reinterpret_cast<uint32_t*>(dst + 8 * ((2 * bl + 1) & 3) + 4 * cc) = wd[1];
    scales[(size_t)row * nb + b] = static_cast<uint8_t>(sc.sf8);
  }
}
