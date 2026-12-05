// fn_qsa_scores on the bf16 tensor cores (TF_FLASHNEXT_QSA_TC, opt-in, NOT bit-exact): relu(q . k) summed over the four
// indexer heads, from m16n8k16 mma with fp32 accumulation. The products are the same bf16 x bf16 and the sums are fp32, but
// the add order differs from the shuffle tree's, so a score can move by an ulp or two and a near-tie at the top-512 cut can
// resolve the other way. 16 rows (64 mma rows = 16 rows x 4 heads) x 256 blocks a CTA, each warp 32 blocks.
namespace qsa_tc {
constexpr int DI = 128, HI = 4, RB = 16;
__device__ __forceinline__ void scores_body(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                                              const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    __shared__ __align__(16) __nv_bfloat16 qs[RB * HI][DI + 8];  // padded: conflict-free fragment reads
    const int r0 = blockIdx.x * RB, b0 = blockIdx.y * 256;
    const int pos0 = POS0[0];
    const int last = min(r0 + RB, rows) - 1;
    const int cmax = (pos0 + last + 1) / RATIO;
    if (cmax <= TOP || b0 >= cmax) return;
    for (int e = threadIdx.x; e < RB * HI * DI / 8; e += blockDim.x) {
        const int m = e / (DI / 8), c = e % (DI / 8), r = min(r0 + m / HI, rows - 1);
        *reinterpret_cast<uint4*>(&qs[m][c * 8]) = *reinterpret_cast<const uint4*>(IQ + (static_cast<long long>(r) * HI + (m % HI)) * DI + c * 8);
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int wb = b0 + warp * 32;
    if (wb >= cmax) return;
    uint32_t bf[4][16];  // 4 n-tiles x 8 k-steps x 2 regs: key (wb + 8 nt + g)'s dims 16 ks + 2t, + 8
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int b = min(wb + nt * 8 + g, cmax - 1);
        const uint32_t* kb = reinterpret_cast<const uint32_t*>(POOLED + static_cast<long long>(b) * DI);
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            bf[nt][2 * ks] = kb[ks * 8 + t];
            bf[nt][2 * ks + 1] = kb[ks * 8 + 4 + t];
        }
    }
    const float scale = __fsqrt_rn(static_cast<float>(DI));
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {  // 4 rows (16 mma rows) a tile
        uint32_t a[8][4];
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&qs[mt * 16 + g][ks * 16]);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&qs[mt * 16 + g + 8][ks * 16]);
            a[ks][0] = p0[t];
            a[ks][1] = p1[t];
            a[ks][2] = p0[4 + t];
            a[ks][3] = p1[4 + t];
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float c[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 8; ++ks)
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                             : "r"(a[ks][0]), "r"(a[ks][1]), "r"(a[ks][2]), "r"(a[ks][3]), "r"(bf[nt][2 * ks]), "r"(bf[nt][2 * ks + 1]));
#pragma unroll
            for (int i = 0; i < 4; ++i) c[i] = fmaxf(c[i], 0.0f);
#pragma unroll
            for (int i = 0; i < 4; ++i) {  // sum the four heads (lane bits 2, 3)
                c[i] = c[i] + __shfl_xor_sync(0xffffffffu, c[i], 4);
                c[i] = c[i] + __shfl_xor_sync(0xffffffffu, c[i], 8);
            }
            if ((g & 3) == 0) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = r0 + mt * 4 + (g >> 2) + 2 * half;
                    if (r >= rows) continue;
                    const int complete = (pos0 + r + 1) / RATIO;
                    if (complete <= TOP) continue;
                    const int b = wb + nt * 8 + 2 * t;
                    if (b < complete) SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(c[2 * half], scale);
                    if (b + 1 < complete) SC[static_cast<long long>(r) * NB + b + 1] = __fdiv_rn(c[2 * half + 1], scale);
                }
            }
        }
    }
}
__global__ void __launch_bounds__(256) scores(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                                              const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    scores_body(IQ, POOLED, POS0, SC, NB, RATIO, TOP, rows);
}
}  // namespace qsa_tc
