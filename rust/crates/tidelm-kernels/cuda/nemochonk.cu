// NemoChonk (Mistral 5 hybrid: 3-stream wide residual + GDP-3 linear attention + DSA Sparse MQA +
// clamped-ReLU^2 Shortcut LatentMoE) CUDA kernels for tideLM.
//
// Pure CUDA C++17 with a flat C ABI (stream-first, returns cudaGetLastError() as int, CUDA-graph
// capturable). Designed for sm_121a (DGX Spark GB10) and sm_80+.
//
// Mathematical reference: TandemEngine v0.23.0 (engine/models/nemochonk, mix_gdp, k_gdp/gdp.cu,
// residual_wide, exl3_relu2, index_dsa, attn_sparse_mqa).

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include <float.h>
#include <utility>

#define NC_ST static_cast<cudaStream_t>(stream)
#define NC_RET return static_cast<int>(cudaGetLastError())

namespace {

static int g_nc_pdl = 0;

template <typename... P, typename... A>
static inline void nc_launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, A&&... args) {
    cudaLaunchConfig_t c = {};
    c.gridDim = grid;
    c.blockDim = block;
    c.dynamicSmemBytes = smem;
    c.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at;
    c.numAttrs = g_nc_pdl ? 1 : 0;
    cudaLaunchKernelEx(&c, kernel, std::forward<A>(args)...);
}

__device__ __forceinline__ float b2f(__nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ void nc_mma_bf16(
    float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ __nv_bfloat16 f2b(float v) { return __float2bfloat16_rn(v); }
__device__ __forceinline__ float h2f(__half v) { return __half2float(v); }
__device__ __forceinline__ __half f2h(float v) { return __float2half_rn(v); }

__device__ __forceinline__ float nc_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float nc_silu(float x) { return x / (1.0f + __expf(-x)); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

template <int N>
__device__ __forceinline__ void warp_sum_vec(float (&v)[N]) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
#pragma unroll
        for (int i = 0; i < N; ++i) v[i] += __shfl_xor_sync(0xffffffffu, v[i], o);
    }
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    v = warp_sum(v);
    if (lane == 0) smem[warp] = v;
    __syncthreads();
    float total = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (warp == 0) {
        total = warp_sum(total);
        if (lane == 0) smem[0] = total;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ void load_bf16x4(const __nv_bfloat16* __restrict__ ptr, float (&dst)[4]) {
    const uint2 raw = *reinterpret_cast<const uint2*>(ptr);
    const __nv_bfloat162 a = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
    const __nv_bfloat162 b = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
    const float2 fa = __bfloat1622float2(a);
    const float2 fb = __bfloat1622float2(b);
    dst[0] = fa.x; dst[1] = fa.y; dst[2] = fb.x; dst[3] = fb.y;
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* __restrict__ ptr, const float (&src)[4]) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(src[0], src[1]);
    const __nv_bfloat162 b = __floats2bfloat162_rn(src[2], src[3]);
    uint2 raw;
    raw.x = *reinterpret_cast<const uint32_t*>(&a);
    raw.y = *reinterpret_cast<const uint32_t*>(&b);
    *reinterpret_cast<uint2*>(ptr) = raw;
}

__device__ __forceinline__ uint4 nc_ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// ============================================================================
// 1. Wide Residual (S = 3 streams, exact BF16 rounding boundaries)
// ============================================================================

__global__ void nc_wide_begin_kernel(
    const __nv_bfloat16* __restrict__ embed,
    __nv_bfloat16* __restrict__ R,
    int M, int S, int H
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)M * H;
    if (idx >= total) return;
    const int m = (int)(idx / H);
    const int h = (int)(idx - (int64_t)m * H);
    const __nv_bfloat16 val = embed[idx];
    for (int s = 0; s < S; ++s) {
        R[((int64_t)m * S + s) * H + h] = val;
    }
}

// Exact reference math:
//   factors[s] = bf16(sigmoid(f32(read_logit[s])))
//   x = bf16(sum_s factors[s] * f32(R[m, s, h]))
//   out[m, h] = bf16(f32(x) * rsqrt(mean(f32(x)^2) + eps) * f32(norm_w[h]))
__global__ void __launch_bounds__(256) nc_wide_read_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    int S, int H, float eps, long long out_stride
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    __shared__ float sh_sum[8];
    __shared__ float sh_fac[8];

    if (tid < S) {
        sh_fac[tid] = b2f(f2b(nc_sigmoid(b2f(read_logit[tid]))));
    }
    __syncthreads();

    const __nv_bfloat16* r_row = R + (int64_t)m * S * H;
    __nv_bfloat16* o_row = out + (int64_t)m * out_stride;

    if (H == 3072 && S == 3) {
        // 3072 / (256 * 4) = 3 vectorized chunks of 4 BF16s per thread — single pass, zero re-read of R!
        const float f0 = sh_fac[0], f1 = sh_fac[1], f2 = sh_fac[2];
        float reg[3][4];
        float sq = 0.0f;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int h = (c * 256 + tid) * 4;
            float r0[4], r1[4], r2[4];
            load_bf16x4(r_row + h, r0);
            load_bf16x4(r_row + 3072 + h, r1);
            load_bf16x4(r_row + 6144 + h, r2);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float x = b2f(f2b(f0 * r0[i] + f1 * r1[i] + f2 * r2[i]));
                reg[c][i] = x;
                sq += x * x;
            }
        }
        const float inv_rms = rsqrtf(block_sum_256(sq, sh_sum) / 3072.0f + eps);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int h = (c * 256 + tid) * 4;
            float nw[4], ov[4];
            load_bf16x4(norm_w + h, nw);
#pragma unroll
            for (int i = 0; i < 4; ++i) ov[i] = reg[c][i] * inv_rms * nw[i];
            store_bf16x4(o_row + h, ov);
        }
        return;
    }

    float sq = 0.0f;
    for (int h = tid; h < H; h += 256) {
        float mix = 0.0f;
#pragma unroll 3
        for (int s = 0; s < S; ++s) mix += sh_fac[s] * b2f(r_row[(int64_t)s * H + h]);
        float x = b2f(f2b(mix));
        sq += x * x;
    }
    const float inv_rms = rsqrtf(block_sum_256(sq, sh_sum) / (float)H + eps);

    for (int h = tid; h < H; h += 256) {
        float mix = 0.0f;
#pragma unroll 3
        for (int s = 0; s < S; ++s) mix += sh_fac[s] * b2f(r_row[(int64_t)s * H + h]);
        float x = b2f(f2b(mix));
        o_row[h] = f2b(x * inv_rms * b2f(norm_w[h]));
    }
}

// Exact reference math:
//   w[s] = 2.0 * sigmoid(f32(write_logit[s]))
//   a[s] = 1.0 - max_forget * sigmoid(-f32(retention_logit[s]))
//   R[m, s, h] = bf16(a[s] * f32(R[m, s, h]) + w[s] * f32(update[m, h]))
__global__ void nc_wide_write_kernel(
    __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ update2,
    const __nv_bfloat16* __restrict__ write_l,
    const __nv_bfloat16* __restrict__ ret_l,
    int M, int S, int H, float max_forget
) {
    __shared__ float sh_w[8];
    __shared__ float sh_a[8];
    if (threadIdx.x < S) {
        sh_w[threadIdx.x] = 2.0f * nc_sigmoid(b2f(write_l[threadIdx.x]));
        sh_a[threadIdx.x] = 1.0f - max_forget * nc_sigmoid(-b2f(ret_l[threadIdx.x]));
    }
    __syncthreads();

    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if ((H & 3) == 0) {
        const int H4 = H >> 2;
        const int64_t total4 = (int64_t)M * H4;
        if (idx >= total4) return;
        const int m = (int)(idx / H4);
        const int h = (int)((idx - (int64_t)m * H4) << 2);
        float u[4];
        load_bf16x4(update + (int64_t)m * H + h, u);
        if (update2 != nullptr) {
            float u2[4];
            load_bf16x4(update2 + (int64_t)m * H + h, u2);
#pragma unroll
            for (int i = 0; i < 4; ++i) u[i] = b2f(f2b(u[i] + u2[i]));
        }
        __nv_bfloat16* r_row = R + (int64_t)m * S * H;
        for (int s = 0; s < S; ++s) {
            const float a_s = sh_a[s], w_s = sh_w[s];
            __nv_bfloat16* rp = r_row + (int64_t)s * H + h;
            float rv[4], ov[4];
            load_bf16x4(rp, rv);
#pragma unroll
            for (int i = 0; i < 4; ++i) ov[i] = rv[i] * a_s + u[i] * w_s;
            store_bf16x4(rp, ov);
        }
        return;
    }
    const int64_t total = (int64_t)M * H;
    if (idx >= total) return;
    const int m = (int)(idx / H);
    const int h = (int)(idx - (int64_t)m * H);
    const float u = (update2 != nullptr) ? b2f(f2b(b2f(update[idx]) + b2f(update2[idx]))) : b2f(update[idx]);
    __nv_bfloat16* r_row = R + (int64_t)m * S * H;
    for (int s = 0; s < S; ++s) {
        const int64_t off = (int64_t)s * H + h;
        r_row[off] = f2b(b2f(r_row[off]) * sh_a[s] + u * sh_w[s]);
    }
}

// ============================================================================
// 2. GDP-3 (3-step Householder Gated Delta-Product linear attention)
// ============================================================================

__global__ void nc_gdp_conv1d_silu_kernel(
    const __nv_bfloat16* __restrict__ x,
    int64_t ldx,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ state,
    __nv_bfloat16* __restrict__ y,
    __nv_bfloat16* __restrict__ state_snaps,
    int64_t snap_stride,
    int T, int C
) {
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;

    const float w0 = b2f(w[(int64_t)c * 4 + 0]);
    const float w1 = b2f(w[(int64_t)c * 4 + 1]);
    const float w2 = b2f(w[(int64_t)c * 4 + 2]);
    const float w3 = b2f(w[(int64_t)c * 4 + 3]);

    __nv_bfloat16* st = state + (int64_t)c * 3;
    float s0 = b2f(st[0]);
    float s1 = b2f(st[1]);
    float s2 = b2f(st[2]);

    for (int t = 0; t < T; ++t) {
        const float cur = b2f(x[(int64_t)t * ldx + c]);
        const float conv = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, cur * w3)));
        y[(int64_t)t * C + c] = f2b(nc_silu(conv));
        s0 = s1;
        s1 = s2;
        s2 = cur;
        if (state_snaps && t + 1 < T) {
            __nv_bfloat16* sn = state_snaps + (int64_t)t * snap_stride + (int64_t)c * 3;
            sn[0] = f2b(s0); sn[1] = f2b(s1); sn[2] = f2b(s2);
        }
    }

    st[0] = f2b(s0);
    st[1] = f2b(s1);
    st[2] = f2b(s2);
}

__global__ void nc_gdp_decay_beta_kernel(
    const void* __restrict__ db_ptr,
    int db_is_f32,
    const __nv_bfloat16* __restrict__ a_log,
    const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ g_out,
    float* __restrict__ b_out,
    int M, int H, int K_h,
    int has_lb, float lower_bound
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int HB = H * K_h;
    const int stride = H + HB;
    if (m >= M) return;

    auto read_db = [&](int col) -> float {
        const int64_t off = (int64_t)m * stride + col;
        if (db_is_f32) return reinterpret_cast<const float*>(db_ptr)[off];
        return b2f(reinterpret_cast<const __nv_bfloat16*>(db_ptr)[off]);
    };

    if (tid < H) {
        const float dr = read_db(tid);
        const float al = b2f(a_log[tid]);
        const float dtb = b2f(dt_bias[tid]);
        const float x = dr + dtb;
        const float sp = (x > 20.0f) ? x : log1pf(__expf(fminf(x, 20.0f)));
        float g = -__expf(al) * sp;
        if (has_lb && g < lower_bound) g = lower_bound;
        g_out[(int64_t)m * H + tid] = g;
    }
    if (tid < HB) {
        const float br = read_db(H + tid);
        b_out[(int64_t)m * HB + tid] = nc_sigmoid(br);
    }
}

template <int KH, int BV, int TILE_T>
__global__ void __launch_bounds__(128) nc_gdp_recurrence_kernel(
    const __nv_bfloat16* __restrict__ Y,
    int64_t ldy,
    const float* __restrict__ G,
    const float* __restrict__ BETA,
    float* __restrict__ S,
    __nv_bfloat16* __restrict__ OUT,
    float* __restrict__ S_snaps,
    int64_t snap_stride,
    int T, int H, int DV, int q_dim, int k_dim
) {
    constexpr int DK = 128;
    constexpr int ROWS_PER_WARP = BV / 4;
    constexpr float INV_SQRT_DK = 0.08838834764831845f;

    const int h = (int)blockIdx.x;
    const int vb = (int)blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v0 = vb * BV + warp * ROWS_PER_WARP;
    const int k_lane = lane * 4;

    __shared__ float sh_qk[TILE_T][KH + 1][DK];
    __shared__ float sh_v[TILE_T][KH][BV];
    __shared__ float sh_eg[TILE_T];
    __shared__ float sh_beta[TILE_T][KH];

    float s[ROWS_PER_WARP][4];
    float* s_head = S + ((int64_t)h * DV + v0) * DK;
#pragma unroll
    for (int c = 0; c < ROWS_PER_WARP; ++c) {
        const float4 st = *reinterpret_cast<const float4*>(s_head + (int64_t)c * DK + k_lane);
        s[c][0] = st.x; s[c][1] = st.y; s[c][2] = st.z; s[c][3] = st.w;
    }

    const int64_t q_head_off = (int64_t)h * DK;
    const int64_t k_head_off = (int64_t)q_dim + (int64_t)h * KH * DK;
    const int64_t v_head_off = (int64_t)(q_dim + k_dim) + (int64_t)h * KH * DV + (int64_t)vb * BV;

    for (int t0 = 0; t0 < T; t0 += TILE_T) {
        const int n_tok = (t0 + TILE_T <= T) ? TILE_T : (T - t0);

        const int total_vecs = n_tok * (KH + 1);
        for (int vid = warp; vid < total_vecs; vid += 4) {
            const int lt = vid / (KH + 1);
            const int slot = vid - lt * (KH + 1);
            const __nv_bfloat16* row = Y + (int64_t)(t0 + lt) * ldy;
            const __nv_bfloat16* src = (slot == 0)
                ? (row + q_head_off + k_lane)
                : (row + k_head_off + (int64_t)(slot - 1) * DK + k_lane);
            float vec[4];
            load_bf16x4(src, vec);
            float sq = fmaf(vec[0], vec[0], fmaf(vec[1], vec[1], fmaf(vec[2], vec[2], vec[3] * vec[3])));
            float inv = rsqrtf(warp_sum(sq) + 1e-6f);
            if (slot == 0) inv *= INV_SQRT_DK;
            *reinterpret_cast<float4*>(&sh_qk[lt][slot][k_lane]) =
                make_float4(vec[0] * inv, vec[1] * inv, vec[2] * inv, vec[3] * inv);
        }

        const int total_v = n_tok * KH * BV;
        for (int idx = threadIdx.x; idx < total_v; idx += 128) {
            const int lt = idx / (KH * BV);
            const int rem = idx - lt * (KH * BV);
            const int kh = rem / BV;
            const int vc = rem - kh * BV;
            const __nv_bfloat16* row = Y + (int64_t)(t0 + lt) * ldy;
            sh_v[lt][kh][vc] = b2f(row[v_head_off + (int64_t)kh * DV + vc]);
        }
        if (threadIdx.x < n_tok) {
            const int lt = threadIdx.x;
            sh_eg[lt] = ::expf(G[(int64_t)(t0 + lt) * H + h]);
#pragma unroll
            for (int kh = 0; kh < KH; ++kh) {
                sh_beta[lt][kh] = BETA[((int64_t)(t0 + lt) * H + h) * KH + kh];
            }
        }
        __syncthreads();

        for (int lt = 0; lt < n_tok; ++lt) {
            const float eg = sh_eg[lt];
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                s[c][0] *= eg; s[c][1] *= eg; s[c][2] *= eg; s[c][3] *= eg;
            }
#pragma unroll
            for (int kh = 0; kh < KH; ++kh) {
                const float4 kf = *reinterpret_cast<const float4*>(&sh_qk[lt][kh + 1][k_lane]);
                const float beta_k = sh_beta[lt][kh];
                float dots[ROWS_PER_WARP];
#pragma unroll
                for (int c = 0; c < ROWS_PER_WARP; ++c) {
                    dots[c] = fmaf(s[c][0], kf.x, fmaf(s[c][1], kf.y, fmaf(s[c][2], kf.z, s[c][3] * kf.w)));
                }
                warp_sum_vec(dots);
#pragma unroll
                for (int c = 0; c < ROWS_PER_WARP; ++c) {
                    const float v_val = sh_v[lt][kh][warp * ROWS_PER_WARP + c];
                    const float delta = (v_val - dots[c]) * beta_k;
                    s[c][0] = fmaf(kf.x, delta, s[c][0]);
                    s[c][1] = fmaf(kf.y, delta, s[c][1]);
                    s[c][2] = fmaf(kf.z, delta, s[c][2]);
                    s[c][3] = fmaf(kf.w, delta, s[c][3]);
                }
            }
            const float4 qf = *reinterpret_cast<const float4*>(&sh_qk[lt][0][k_lane]);
            float out_r[ROWS_PER_WARP];
#pragma unroll
            for (int c = 0; c < ROWS_PER_WARP; ++c) {
                out_r[c] = fmaf(s[c][0], qf.x, fmaf(s[c][1], qf.y, fmaf(s[c][2], qf.z, s[c][3] * qf.w)));
            }
            warp_sum_vec(out_r);
            if (lane == 0) {
                __nv_bfloat16* dst = OUT + ((int64_t)(t0 + lt) * H + h) * DV + v0;
#pragma unroll
                for (int c = 0; c < ROWS_PER_WARP; ++c) dst[c] = f2b(out_r[c]);
            }
            if (S_snaps && (t0 + lt + 1 < T)) {
                float* sn_head = S_snaps + (int64_t)(t0 + lt) * snap_stride + ((int64_t)h * DV + v0) * DK;
#pragma unroll
                for (int c = 0; c < ROWS_PER_WARP; ++c) {
                    *reinterpret_cast<float4*>(sn_head + (int64_t)c * DK + k_lane) =
                        make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < ROWS_PER_WARP; ++c) {
        *reinterpret_cast<float4*>(s_head + (int64_t)c * DK + k_lane) =
            make_float4(s[c][0], s[c][1], s[c][2], s[c][3]);
    }
}

__global__ void __launch_bounds__(64) nc_gdp_gate_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ o,
    const __nv_bfloat16* __restrict__ z,
    int64_t ldz,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D, int G, float eps
) {
    const int m = (int)blockIdx.x;
    const int grp = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int col = grp * G + tid;
    __shared__ float sh_sq[2];

    float val = 0.0f;
    if (tid < G) {
        const float ov = b2f(o[(int64_t)m * D + col]);
        const float zv = b2f(z[(int64_t)m * ldz + col]);
        val = b2f(f2b(ov * nc_silu(zv)));
    }
    const float wsum = warp_sum(val * val);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sh_sq[warp] = wsum;
    __syncthreads();
    const float inv_rms = rsqrtf((sh_sq[0] + sh_sq[1]) / (float)G + eps);
    if (tid < G) {
        out[(int64_t)m * D + col] = f2b(val * inv_rms * b2f(w[col]));
    }
}

// ============================================================================
// 3. DSA Lightning Indexer & Sparse MQA (NoPE, H = 16, H_kv = 1, D = 256)
// ============================================================================

__global__ void __launch_bounds__(256) nc_layernorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int D, float eps
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    __shared__ float sh[8];
    const __nv_bfloat16* xr = x + (int64_t)m * D;
    __nv_bfloat16* orow = out + (int64_t)m * D;

    float sum = 0.0f;
    for (int i = tid; i < D; i += 256) sum += b2f(xr[i]);
    const float mean = block_sum_256(sum, sh) / (float)D;

    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        float d = b2f(xr[i]) - mean;
        sq += d * d;
    }
    const float inv = rsqrtf(block_sum_256(sq, sh) / (float)D + eps);

    for (int i = tid; i < D; i += 256) {
        orow[i] = f2b((b2f(xr[i]) - mean) * inv * b2f(w[i]) + b2f(b[i]));
    }
}

__device__ __forceinline__ int64_t kv_phys_pos(int j, const int32_t* __restrict__ page_table) {
    return page_table ? ((int64_t)page_table[j >> 8] * 256 + (j & 255)) : (int64_t)j;
}

__global__ void __launch_bounds__(128) nc_dsa_write_k_fp8_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    uint8_t* __restrict__ k_cache,
    float* __restrict__ ks_cache,
    const int32_t* __restrict__ page_table,
    int start_pos, const int32_t* __restrict__ pos_dev, int M
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (m >= M) return;
    const int sp = pos_dev ? *pos_dev : start_pos;
    const int64_t phys = kv_phys_pos(sp + m, page_table);
    __shared__ float sh_max[4];

    const float v = b2f(k_in[(int64_t)m * 128 + tid]);
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if ((tid & 31) == 0) sh_max[tid >> 5] = amax;
    __syncthreads();
    if (tid == 0) {
        float mx = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
        float raw_s = fmaxf(mx / 448.0f, 1e-12f);
        int exp_i = 0;
        float mant = frexpf(raw_s, &exp_i);
        float s = (mant > 0.5f) ? ldexpf(1.0f, exp_i) : ldexpf(1.0f, exp_i - 1);
        sh_max[0] = s;
        ks_cache[phys] = s;
    }
    __syncthreads();
    __nv_fp8_e4m3 q = __nv_fp8_e4m3(v / sh_max[0]);
    k_cache[phys * 128 + tid] = *reinterpret_cast<uint8_t*>(&q);
}

// Coalesced decode / small-M (M <= 8) DSA score kernel:
// 1 warp (32 lanes) per key j, each lane loads 4 consecutive FP8 bytes (128B coalesced line/warp)
// and reuses K across all M rows held in shared memory.
__global__ void __launch_bounds__(256) nc_dsa_scores_decode_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ w,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ ks_cache,
    const int32_t* __restrict__ page_table,
    float* __restrict__ scores_out,
    int M, int start_pos, const int32_t* __restrict__ pos_dev, int max_kv
) {
    constexpr float INV_SCALE = 0.08838834764831845f * 0.5f;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ __nv_bfloat16 sh_q[8][4][128];
    __shared__ float sh_w[8][4];

    const int q_total = M * 512;
    for (int i = tid; i < q_total; i += 256) {
        const int m = i >> 9;
        const int h = (i >> 7) & 3;
        const int d = i & 127;
        sh_q[m][h][d] = q[i];
    }
    if (tid < M * 4) {
        sh_w[tid >> 2][tid & 3] = b2f(w[tid]) * INV_SCALE;
    }
    __syncthreads();

    const int j = (int)blockIdx.x * 8 + warp;
    if (j >= max_kv) return;
    const int sp = pos_dev ? *pos_dev : start_pos;
    if (j > sp + M - 1) {
        if (lane < M) {
            scores_out[(int64_t)lane * max_kv + j] = -FLT_MAX;
        }
        return;
    }

    const int64_t phys = kv_phys_pos(j, page_table);
    const float ks = ks_cache[phys];
    const uint32_t k4 = reinterpret_cast<const uint32_t*>(k_cache + phys * 128)[lane];
    float kv[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        __nv_fp8_e4m3 e;
        *reinterpret_cast<uint8_t*>(&e) = (uint8_t)((k4 >> (i * 8)) & 0xffu);
        kv[i] = (float)e * ks;
    }

    const int d0 = lane * 4;
    for (int m = 0; m < M; ++m) {
        if (j > sp + m) {
            if (lane == 0) scores_out[(int64_t)m * max_kv + j] = -FLT_MAX;
            continue;
        }
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float kvi = kv[i];
            acc0 = fmaf(b2f(sh_q[m][0][d0 + i]), kvi, acc0);
            acc1 = fmaf(b2f(sh_q[m][1][d0 + i]), kvi, acc1);
            acc2 = fmaf(b2f(sh_q[m][2][d0 + i]), kvi, acc2);
            acc3 = fmaf(b2f(sh_q[m][3][d0 + i]), kvi, acc3);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            acc0 += __shfl_xor_sync(0xffffffffu, acc0, o);
            acc1 += __shfl_xor_sync(0xffffffffu, acc1, o);
            acc2 += __shfl_xor_sync(0xffffffffu, acc2, o);
            acc3 += __shfl_xor_sync(0xffffffffu, acc3, o);
        }
        if (lane == 0) {
            scores_out[(int64_t)m * max_kv + j] =
                sh_w[m][0] * fmaxf(acc0, 0.0f)
              + sh_w[m][1] * fmaxf(acc1, 0.0f)
              + sh_w[m][2] * fmaxf(acc2, 0.0f)
              + sh_w[m][3] * fmaxf(acc3, 0.0f);
        }
    }
}

// Prefill (M > 8) BF16 Tensor Core DSA score kernel (mma.sync.m16n8k16, FP32 accumulation):
// Tile BM=16 query rows x BN=32 keys per block (4 warps x 8 keys), coalesced 128B FP8 K loads.
// Every FP8 E4M3 value is exactly representable in BF16 (0 rounding error); power-of-2 ks is
// applied in FP32 after the MMA dot product.
__global__ void __launch_bounds__(128) nc_dsa_scores_prefill_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ w,
    const uint8_t* __restrict__ k_cache,
    const float* __restrict__ ks_cache,
    const int32_t* __restrict__ page_table,
    float* __restrict__ scores_out,
    int M, int start_pos, const int32_t* __restrict__ pos_dev, int max_kv
) {
    constexpr float INV_SCALE = 0.08838834764831845f * 0.5f;
    const int m0 = (int)blockIdx.x * 16;
    const int j0 = (int)blockIdx.y * 32;
    const int tid = (int)threadIdx.x;
    const int sp = pos_dev ? *pos_dev : start_pos;
    const int m_end = (m0 + 16 < M) ? (m0 + 16) : M;
    const int max_pos_tile = sp + (m_end - 1);

    if (j0 > max_pos_tile) {
        for (int idx = tid; idx < 16 * 32; idx += 128) {
            const int mr = idx >> 5;
            const int jr = idx & 31;
            if (m0 + mr < M && j0 + jr < max_kv) {
                scores_out[(int64_t)(m0 + mr) * max_kv + (j0 + jr)] = -FLT_MAX;
            }
        }
        return;
    }

    __shared__ __nv_bfloat16 sh_k[32][136];
    __shared__ float sh_ks[32];
    __shared__ __nv_bfloat16 sh_q[4][16][136];
    __shared__ float sh_w[16][4];

    // Coalesced load of 32 keys x 128B FP8 -> BF16 in shared memory (4 threads per key, 32B/thread)
    const int kr_idx = tid >> 2;
    const int kc = tid & 3;
    const int j_load = j0 + kr_idx;
    if (j_load < max_kv && j_load <= max_pos_tile) {
        const int64_t phys = kv_phys_pos(j_load, page_table);
        if (kc == 0) sh_ks[kr_idx] = ks_cache[phys];
        const uint4* src4 = reinterpret_cast<const uint4*>(k_cache + phys * 128 + kc * 32);
        const uint4 v0 = src4[0];
        const uint4 v1 = src4[1];
        const uint32_t words[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        __nv_bfloat16* dst = &sh_k[kr_idx][kc * 32];
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            const uint32_t w32 = words[wi];
#pragma unroll
            for (int bi = 0; bi < 4; ++bi) {
                __nv_fp8_e4m3 e;
                *reinterpret_cast<uint8_t*>(&e) = (uint8_t)((w32 >> (bi * 8)) & 0xffu);
                dst[wi * 4 + bi] = f2b((float)e);
            }
        }
    } else {
        if (kc == 0) sh_ks[kr_idx] = 0.0f;
        uint4* dst4 = reinterpret_cast<uint4*>(&sh_k[kr_idx][kc * 32]);
        const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
        dst4[0] = z4; dst4[1] = z4; dst4[2] = z4; dst4[3] = z4;
    }

    // Coalesced load of Q[m0..m0+15, 0..3, 0..127] into sh_q[h][mr][d]
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    for (int idx = tid; idx < 16 * 4 * 16; idx += 128) {
        const int u = idx & 15;
        const int h = (idx >> 4) & 3;
        const int mr = idx >> 6;
        uint4 val = z4;
        if (m0 + mr < M) {
            val = *reinterpret_cast<const uint4*>(q + ((int64_t)(m0 + mr) * 512 + h * 128 + u * 8));
        }
        *reinterpret_cast<uint4*>(&sh_q[h][mr][u * 8]) = val;
    }
    if (tid < 64) {
        const int mr = tid >> 2;
        const int h = tid & 3;
        sh_w[mr][h] = (m0 + mr < M) ? (b2f(w[(int64_t)(m0 + mr) * 4 + h]) * INV_SCALE) : 0.0f;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;
    const int k_row = warp * 8 + gid;
    const int c0 = warp * 8 + 2 * tg;
    const int c1 = c0 + 1;
    const float ks0 = sh_ks[c0];
    const float ks1 = sh_ks[c1];

    float sc0 = 0.0f, sc1 = 0.0f, sc2 = 0.0f, sc3 = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 128; k += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[h][gid][k + 2 * tg]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[h][gid + 8][k + 2 * tg]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[h][gid][k + 8 + 2 * tg]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[h][gid + 8][k + 8 + 2 * tg]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_k[k_row][k + 2 * tg]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_k[k_row][k + 8 + 2 * tg]);
            nc_mma_bf16(acc, a0, a1, a2, a3, b0, b1);
        }
        const float w_top = sh_w[gid][h];
        const float w_bot = sh_w[gid + 8][h];
        sc0 += w_top * fmaxf(acc[0] * ks0, 0.0f);
        sc1 += w_top * fmaxf(acc[1] * ks1, 0.0f);
        sc2 += w_bot * fmaxf(acc[2] * ks0, 0.0f);
        sc3 += w_bot * fmaxf(acc[3] * ks1, 0.0f);
    }

    const int m_top = m0 + gid;
    const int m_bot = m0 + gid + 8;
    const int j_c0 = j0 + c0;
    const int j_c1 = j0 + c1;
    if (m_top < M) {
        if (j_c0 < max_kv) scores_out[(int64_t)m_top * max_kv + j_c0] = (j_c0 <= sp + m_top) ? sc0 : -FLT_MAX;
        if (j_c1 < max_kv) scores_out[(int64_t)m_top * max_kv + j_c1] = (j_c1 <= sp + m_top) ? sc1 : -FLT_MAX;
    }
    if (m_bot < M) {
        if (j_c0 < max_kv) scores_out[(int64_t)m_bot * max_kv + j_c0] = (j_c0 <= sp + m_bot) ? sc2 : -FLT_MAX;
        if (j_c1 < max_kv) scores_out[(int64_t)m_bot * max_kv + j_c1] = (j_c1 <= sp + m_bot) ? sc3 : -FLT_MAX;
    }
}

__global__ void nc_smqa_write_kv_bf16_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int start_pos, int M
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)M * 256;
    if (idx >= total) return;
    const int m = (int)(idx >> 8);
    const int d = (int)(idx & 255);
    const int64_t dst = (int64_t)(start_pos + m) * 256 + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

__global__ void __launch_bounds__(128) nc_smqa_write_kv_fp8_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    uint8_t* __restrict__ k_cache,
    uint8_t* __restrict__ v_cache,
    float* __restrict__ ks_cache,
    float* __restrict__ vs_cache,
    const int32_t* __restrict__ page_table,
    int start_pos, const int32_t* __restrict__ pos_dev, int M
) {
    const int m = (int)blockIdx.x;
    const int g = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (m >= M) return;
    const int sp = pos_dev ? *pos_dev : start_pos;
    const int64_t phys = kv_phys_pos(sp + m, page_table);
    __shared__ float sh_k[4], sh_v[4];

    const int col = g * 128 + tid;
    const float kv = b2f(k[(int64_t)m * 256 + col]);
    const float vv = b2f(v[(int64_t)m * 256 + col]);
    float ak = fabsf(kv), av = fabsf(vv);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffu, ak, o));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffu, av, o));
    }
    if ((tid & 31) == 0) { sh_k[tid >> 5] = ak; sh_v[tid >> 5] = av; }
    __syncthreads();
    if (tid == 0) {
        float mk = fmaxf(fmaxf(sh_k[0], sh_k[1]), fmaxf(sh_k[2], sh_k[3]));
        float mv = fmaxf(fmaxf(sh_v[0], sh_v[1]), fmaxf(sh_v[2], sh_v[3]));
        float sk = fmaxf(mk / 448.0f, 1e-12f);
        float sv = fmaxf(mv / 448.0f, 1e-12f);
        sh_k[0] = sk; sh_v[0] = sv;
        ks_cache[phys * 2 + g] = sk;
        vs_cache[phys * 2 + g] = sv;
    }
    __syncthreads();
    __nv_fp8_e4m3 qk = __nv_fp8_e4m3(kv / sh_k[0]);
    __nv_fp8_e4m3 qv = __nv_fp8_e4m3(vv / sh_v[0]);
    const int64_t dst = phys * 256 + col;
    k_cache[dst] = *reinterpret_cast<uint8_t*>(&qk);
    v_cache[dst] = *reinterpret_cast<uint8_t*>(&qv);
}

__global__ void __launch_bounds__(256) nc_smqa_attn_kernel(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const float* __restrict__ ks_cache,
    const float* __restrict__ vs_cache,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ page_table,
    __nv_bfloat16* __restrict__ out,
    int start_pos, const int32_t* __restrict__ pos_dev, int H, int topk, int fp8, float scale
) {
    const int m = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    const int g = d >> 7;
    __shared__ float sh_sum[8];

    const float qv = b2f(q[((int64_t)m * H + h) * 256 + d]) * scale;
    const int sp = pos_dev ? *pos_dev : start_pos;
    const int pos = sp + m;
    const int n_steps = (topk_idx == nullptr) ? (pos + 1) : topk;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc = 0.0f;

    const uint8_t* kc_u8 = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t* vc_u8 = reinterpret_cast<const uint8_t*>(v_cache);
    const __nv_bfloat16* kc_bf = reinterpret_cast<const __nv_bfloat16*>(k_cache);
    const __nv_bfloat16* vc_bf = reinterpret_cast<const __nv_bfloat16*>(v_cache);

    for (int step = 0; step < n_steps; ++step) {
        const int j = (topk_idx == nullptr) ? step : topk_idx[(int64_t)m * topk + step];
        if (j < 0 || j > pos) continue;
        const int64_t phys = kv_phys_pos(j, page_table);
        float kv, vv;
        if (fp8) {
            __nv_fp8_e4m3 qk_e, qv_e;
            *reinterpret_cast<uint8_t*>(&qk_e) = kc_u8[phys * 256 + d];
            *reinterpret_cast<uint8_t*>(&qv_e) = vc_u8[phys * 256 + d];
            kv = (float)qk_e * ks_cache[phys * 2 + g];
            vv = (float)qv_e * vs_cache[phys * 2 + g];
        } else {
            kv = b2f(kc_bf[phys * 256 + d]);
            vv = b2f(vc_bf[phys * 256 + d]);
        }
        const float dot = block_sum_256(qv * kv, sh_sum);
        const float new_max = fmaxf(m_max, dot);
        const float alpha = __expf(m_max - new_max);
        const float p = __expf(dot - new_max);
        l_sum = l_sum * alpha + p;
        acc = acc * alpha + p * vv;
        m_max = new_max;
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[((int64_t)m * H + h) * 256 + d] = f2b(acc * inv_l);
}

// ============================================================================
// 4. Clamped ReLU^2, Sigmoid+Bias Top-K Router, LatentMoE Epilogue, RMSNorm
// ============================================================================

__global__ void nc_clamped_relu2_kernel(
    const __nv_bfloat16* __restrict__ in,
    __nv_bfloat16* __restrict__ out,
    int64_t n, float clamp_scale
) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float u = b2f(in[i]);
    if (u <= 0.0f) { out[i] = f2b(0.0f); return; }
    const float clamped = b2f(f2b(clamp_scale * tanhf(u / clamp_scale)));
    out[i] = f2b(clamped * clamped);
}

__global__ void __launch_bounds__(256) nc_route_sigmoid_bias_topk_kernel(
    const void* __restrict__ logits_ptr,
    int logits_is_f32,
    const float* __restrict__ bias,
    int32_t* __restrict__ ids_out,
    float* __restrict__ wts_out,
    int E, int K, float routed_scale
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    __shared__ float sh_score[512];
    __shared__ float sh_key[512];

    for (int e = tid; e < E; e += 256) {
        const int64_t off = (int64_t)m * E + e;
        const float l = logits_is_f32
            ? reinterpret_cast<const float*>(logits_ptr)[off]
            : b2f(reinterpret_cast<const __nv_bfloat16*>(logits_ptr)[off]);
        const float sc = nc_sigmoid(l);
        sh_score[e] = sc;
        sh_key[e] = sc + bias[e];
    }
    __syncthreads();

    if (tid == 0) {
        float wsum = 0.0f;
        int32_t chosen[16];
        float chosen_sc[16];
        for (int k = 0; k < K; ++k) {
            int best_e = 0;
            float best_v = -FLT_MAX;
            for (int e = 0; e < E; ++e) {
                float v = sh_key[e];
                if (v > best_v) { best_v = v; best_e = e; }
            }
            sh_key[best_e] = -FLT_MAX;
            chosen[k] = best_e;
            chosen_sc[k] = sh_score[best_e];
            wsum += chosen_sc[k];
        }
        const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < K; ++k) {
            ids_out[(int64_t)m * K + k] = chosen[k];
            wts_out[(int64_t)m * K + k] = chosen_sc[k] * inv;
        }
    }
}

__device__ __forceinline__ void fwht128_warp(float (&v)[4], int lane) {
    {
        float a = v[0] + v[1], b = v[0] - v[1];
        float c = v[2] + v[3], d = v[2] - v[3];
        v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float sgn = (lane & mask) ? -1.0f : 1.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float peer = __shfl_xor_sync(0xffffffffu, v[i], mask);
            v[i] = (sgn > 0.0f) ? (v[i] + peer) : (peer - v[i]);
        }
    }
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
#pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= INV_SQRT_128;
}

__global__ void __launch_bounds__(32) nc_moe_up_clamped_relu2_rot_in_kernel(
    const float* __restrict__ z,
    const int32_t* __restrict__ pick,
    const __half* __restrict__ up_svh,
    const __half* __restrict__ dn_suh,
    __half* __restrict__ xd,
    int P, int N, int sk, float clamp_scale
) {
    const int p = (int)blockIdx.x;
    const int blk = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (p >= P) return;
    const int e = pick[p];
    const int base = blk * 128 + lane * 4;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < sk; ++s) {
        const float* zp = z + (((int64_t)s * P + p) * N + base);
        v[0] += zp[0]; v[1] += zp[1]; v[2] += zp[2]; v[3] += zp[3];
    }

    fwht128_warp(v, lane);
    const __half* svh = up_svh + (int64_t)e * N + base;
    const __half* suh = dn_suh + (int64_t)e * N + base;
    const float inv_cs = 1.0f / clamp_scale;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float u = v[i] * h2f(svh[i]);
        float a = 0.0f;
        if (u > 0.0f) {
            float cl = b2f(f2b(clamp_scale * tanhf(u * inv_cs)));
            a = b2f(f2b(cl * cl));
        }
        v[i] = a * h2f(suh[i]);
    }
    fwht128_warp(v, lane);

    __half* dst = xd + (int64_t)p * N + base;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = f2h(v[i]);
}

// Fused EXL3 dense_out + clamped-ReLU^2 + dense_rot (for shared expert & dense MLP w1 -> w2).
// Bit-exact with exl3m_dense_out(bf16) -> nc_clamped_relu2_bf16 -> exl3m_dense_rot(bf16).
__global__ void __launch_bounds__(32) nc_exl3_dense_out_relu2_rot_kernel(
    const float* __restrict__ z,
    const __half* __restrict__ w1_svh,
    const __half* __restrict__ w2_suh,
    __half* __restrict__ out_xh,
    int rows, int N, int sk, float clamp_scale
) {
    const int r = (int)blockIdx.x;
    const int blk = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    if (r >= rows) return;
    const int base = blk * 128 + lane * 4;

    float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < sk; ++s) {
        const float* zp = z + (((int64_t)s * rows + r) * N + base);
        v[0] += zp[0]; v[1] += zp[1]; v[2] += zp[2]; v[3] += zp[3];
    }

    fwht128_warp(v, lane);
    const __half* svh = w1_svh + base;
    const __half* suh = w2_suh + base;
    const float inv_cs = 1.0f / clamp_scale;

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float u = b2f(f2b(v[i] * h2f(svh[i])));
        float a = 0.0f;
        if (u > 0.0f) {
            float cl = b2f(f2b(clamp_scale * tanhf(u * inv_cs)));
            a = b2f(f2b(cl * cl));
        }
        v[i] = a * h2f(suh[i]);
    }
    fwht128_warp(v, lane);

    __half* dst = out_xh + (int64_t)r * N + base;
#pragma unroll
    for (int i = 0; i < 4; ++i) dst[i] = f2h(v[i]);
}

__global__ void __launch_bounds__(256) nc_rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D, float eps
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    __shared__ float sh[8];
    const __nv_bfloat16* xr = x + (int64_t)m * D;
    __nv_bfloat16* orow = out + (int64_t)m * D;
    if (D == 3072) {
        float reg[3][4];
        float sq = 0.0f;
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int h = (c * 256 + tid) * 4;
            load_bf16x4(xr + h, reg[c]);
#pragma unroll
            for (int i = 0; i < 4; ++i) sq += reg[c][i] * reg[c][i];
        }
        const float inv = rsqrtf(block_sum_256(sq, sh) / 3072.0f + eps);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int h = (c * 256 + tid) * 4;
            float wv[4], ov[4];
            load_bf16x4(w + h, wv);
#pragma unroll
            for (int i = 0; i < 4; ++i) ov[i] = reg[c][i] * inv * wv[i];
            store_bf16x4(orow + h, ov);
        }
        return;
    }
    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) { float v = b2f(xr[i]); sq += v * v; }
    const float inv = rsqrtf(block_sum_256(sq, sh) / (float)D + eps);
    for (int i = tid; i < D; i += 256) orow[i] = f2b(b2f(xr[i]) * inv * b2f(w[i]));
}

__global__ void nc_add_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int64_t n
) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = f2b(b2f(a[i]) + b2f(b[i]));
}

__global__ void nc_embed_gather_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ tokens,
    __nv_bfloat16* __restrict__ out,
    int M, int H
) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)M * H;
    if (idx >= total) return;
    const int m = (int)(idx / H);
    const int h = (int)(idx - (int64_t)m * H);
    out[idx] = table[(int64_t)tokens[m] * H + h];
}


__device__ __forceinline__ uint32_t nc_fp32_order_key(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xffffffffu : 0x80000000u;
    return u ^ mask;
}

// Exact GPU 4-pass 8-bit FP32 radix-select top-K (ascending index order, -1 padded).
// Ties at the K-th value keep the lowest indices. Zero host sync; CUDA-graph capturable.
__global__ void __launch_bounds__(256) nc_dsa_topk_select_f32_kernel(
    const float* __restrict__ scores,
    int64_t ld_scores,
    int start_pos,
    const int32_t* __restrict__ pos_dev,
    int K,
    int32_t* __restrict__ out_idx
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sp = pos_dev ? *pos_dev : start_pos;
    const int len = sp + m + 1;

    const float* row = scores + (int64_t)m * ld_scores;
    int32_t* out = out_idx + (int64_t)m * K;

    if (len <= K) {
        for (int j = tid; j < K; j += 256) {
            out[j] = (j < len) ? j : -1;
        }
        return;
    }

    __shared__ int whist[8][256];
    __shared__ int hist[256];
    __shared__ uint32_t sh_prefix;
    __shared__ int sh_remaining;
    __shared__ int sh_warp_eq[8];
    __shared__ int sh_warp_tk[8];

    if (tid == 0) {
        sh_prefix = 0u;
        sh_remaining = K;
    }
    __syncthreads();

    uint32_t mask = 0u;
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix = sh_prefix;
        for (int i = tid; i < 8 * 256; i += 256) {
            (&whist[0][0])[i] = 0;
        }
        __syncthreads();

        int* my_hist = whist[warp];
        for (int j = tid; j < len; j += 256) {
            const uint32_t key = nc_fp32_order_key(row[j]);
            if ((key & mask) == prefix) {
                atomicAdd(&my_hist[(key >> shift) & 0xffu], 1);
            }
        }
        __syncthreads();

        int sum = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += whist[w][tid];
        hist[tid] = sum;
        __syncthreads();

        if (tid == 0) {
            int rem = sh_remaining;
            int acc = 0;
            int chosen = 0;
            for (int b = 255; b >= 0; --b) {
                int c = hist[b];
                if (acc + c >= rem) {
                    chosen = b;
                    break;
                }
                acc += c;
            }
            sh_remaining = rem - acc;
            sh_prefix = prefix | ((uint32_t)chosen << shift);
        }
        __syncthreads();
        mask |= (0xffu << shift);
    }

    const uint32_t thresh = sh_prefix;
    const int eq_budget = sh_remaining;
    int eq_written = 0;
    int out_written = 0;

    for (int base = 0; base < len; base += 256) {
        const int j = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (j < len) {
            const uint32_t key = nc_fp32_order_key(row[j]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }

        const unsigned eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        const int eq_lane_rank = __popc(eq_ballot & ((1u << lane) - 1u));
        if (lane == 0) sh_warp_eq[warp] = __popc(eq_ballot);
        __syncthreads();

        int eq_warp_base = 0;
        int eq_chunk_total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) eq_warp_base += sh_warp_eq[w];
            eq_chunk_total += sh_warp_eq[w];
        }
        const int eq_rank = eq_written + eq_warp_base + eq_lane_rank;
        const bool take = is_gt || (is_eq && (eq_rank < eq_budget));

        const unsigned tk_ballot = __ballot_sync(0xffffffffu, take);
        const int tk_lane_rank = __popc(tk_ballot & ((1u << lane) - 1u));
        if (lane == 0) sh_warp_tk[warp] = __popc(tk_ballot);
        __syncthreads();

        int tk_warp_base = 0;
        int tk_chunk_total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) tk_warp_base += sh_warp_tk[w];
            tk_chunk_total += sh_warp_tk[w];
        }
        if (take) {
            const int dst = out_written + tk_warp_base + tk_lane_rank;
            if (dst < K) out[dst] = j;
        }
        eq_written += eq_chunk_total;
        out_written += tk_chunk_total;
        __syncthreads();
    }
}

// Multi-SM Split-K Exact 4-Pass Radix Top-K (100% bit-exact identical to single-block kernel,
// parallelized across S=16..32 SMs per row for small M in decode / MTP verify).
// Workspace layout per row m (stride 512 int32):
//   [0..255]   : global 256-bin histogram
//   [256]      : prefix (uint32 bit-cast)
//   [257]      : remaining
//   [258..289] : split_gt[0..31]
//   [290..321] : split_eq[0..31]
__global__ void __launch_bounds__(256) nc_dsa_topk_split_init_kernel(
    int32_t* __restrict__ ws, int K
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    int32_t* row_ws = ws + m * 512;
    row_ws[tid] = 0;
    if (tid == 0) {
        row_ws[256] = 0;
        row_ws[257] = K;
    }
}

__global__ void __launch_bounds__(256) nc_dsa_topk_split_hist_kernel(
    const float* __restrict__ scores,
    int64_t ld_scores,
    int start_pos,
    const int32_t* __restrict__ pos_dev,
    int K,
    int num_splits,
    int pass,
    int32_t* __restrict__ ws
) {
    const int m = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int sp = pos_dev ? *pos_dev : start_pos;
    const int len = sp + m + 1;
    if (len <= K) return;

    const int chunk = (len + num_splits - 1) / num_splits;
    const int s_lo = s * chunk;
    const int s_hi = (s_lo + chunk < len) ? (s_lo + chunk) : len;
    if (s_lo >= s_hi) return;

    int32_t* row_ws = ws + m * 512;
    const uint32_t prefix = (uint32_t)row_ws[256];
    const int shift = 24 - pass * 8;
    const uint32_t mask = (pass == 0) ? 0u : (0xffffffffu << (32 - pass * 8));

    __shared__ int sh_hist[256];
    sh_hist[tid] = 0;
    __syncthreads();

    const float* row = scores + (int64_t)m * ld_scores;
    for (int j = s_lo + tid; j < s_hi; j += 256) {
        const uint32_t key = nc_fp32_order_key(row[j]);
        if ((key & mask) == prefix) {
            atomicAdd(&sh_hist[(key >> shift) & 0xffu], 1);
        }
    }
    __syncthreads();

    const int c = sh_hist[tid];
    if (c > 0) atomicAdd(&row_ws[tid], c);
}

__global__ void __launch_bounds__(256) nc_dsa_topk_split_reduce_kernel(
    int start_pos,
    const int32_t* __restrict__ pos_dev,
    int K,
    int pass,
    int32_t* __restrict__ ws
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int sp = pos_dev ? *pos_dev : start_pos;
    const int len = sp + m + 1;
    if (len <= K) return;

    int32_t* row_ws = ws + m * 512;
    __shared__ int sh_h[256];
    sh_h[tid] = row_ws[tid];
    row_ws[tid] = 0;
    __syncthreads();

    if (tid == 0) {
        const int shift = 24 - pass * 8;
        const uint32_t prefix = (uint32_t)row_ws[256];
        const int rem = row_ws[257];
        int acc = 0;
        int chosen = 0;
        for (int b = 255; b >= 0; --b) {
            int c = sh_h[b];
            if (acc + c >= rem) {
                chosen = b;
                break;
            }
            acc += c;
        }
        row_ws[256] = (int32_t)(prefix | ((uint32_t)chosen << shift));
        row_ws[257] = rem - acc;
    }
}

__global__ void __launch_bounds__(256) nc_dsa_topk_split_count_kernel(
    const float* __restrict__ scores,
    int64_t ld_scores,
    int start_pos,
    const int32_t* __restrict__ pos_dev,
    int K,
    int num_splits,
    int32_t* __restrict__ ws
) {
    const int m = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int sp = pos_dev ? *pos_dev : start_pos;
    const int len = sp + m + 1;
    if (len <= K) return;

    int32_t* row_ws = ws + m * 512;
    const uint32_t thresh = (uint32_t)row_ws[256];
    const int chunk = (len + num_splits - 1) / num_splits;
    const int s_lo = s * chunk;
    const int s_hi = (s_lo + chunk < len) ? (s_lo + chunk) : len;

    int gt = 0, eq = 0;
    const float* row = scores + (int64_t)m * ld_scores;
    for (int j = s_lo + tid; j < s_hi; j += 256) {
        const uint32_t key = nc_fp32_order_key(row[j]);
        if (key > thresh) ++gt;
        else if (key == thresh) ++eq;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    __shared__ int sh_gt[8], sh_eq[8];
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) {
        sh_gt[warp] = gt;
        sh_eq[warp] = eq;
    }
    __syncthreads();
    if (tid == 0) {
        int tot_gt = 0, tot_eq = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_gt += sh_gt[w];
            tot_eq += sh_eq[w];
        }
        row_ws[258 + s] = tot_gt;
        row_ws[290 + s] = tot_eq;
    }
}

__global__ void __launch_bounds__(256) nc_dsa_topk_split_scatter_kernel(
    const float* __restrict__ scores,
    int64_t ld_scores,
    int start_pos,
    const int32_t* __restrict__ pos_dev,
    int K,
    int num_splits,
    const int32_t* __restrict__ ws,
    int32_t* __restrict__ out_idx
) {
    const int m = (int)blockIdx.x;
    const int s = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sp = pos_dev ? *pos_dev : start_pos;
    const int len = sp + m + 1;
    int32_t* out = out_idx + (int64_t)m * K;

    if (len <= K) {
        if (s == 0) {
            for (int j = tid; j < K; j += 256) out[j] = (j < len) ? j : -1;
        }
        return;
    }

    const int chunk = (len + num_splits - 1) / num_splits;
    const int s_lo = s * chunk;
    const int s_hi = (s_lo + chunk < len) ? (s_lo + chunk) : len;
    if (s_lo >= s_hi) return;

    const int32_t* row_ws = ws + m * 512;
    const uint32_t thresh = (uint32_t)row_ws[256];
    const int eq_budget = row_ws[257];

    int eq_written = 0;
    int out_written = 0;
    for (int t = 0; t < s; ++t) {
        const int g = row_ws[258 + t];
        const int e = row_ws[290 + t];
        const int rem_eq = eq_budget - eq_written;
        const int take_e = (rem_eq > 0) ? ((e < rem_eq) ? e : rem_eq) : 0;
        out_written += g + take_e;
        eq_written += e;
    }

    __shared__ int sh_warp_eq[8];
    __shared__ int sh_warp_tk[8];
    const float* row = scores + (int64_t)m * ld_scores;

    for (int base = s_lo; base < s_hi; base += 256) {
        const int j = base + tid;
        bool is_gt = false;
        bool is_eq = false;
        if (j < s_hi) {
            const uint32_t key = nc_fp32_order_key(row[j]);
            is_gt = (key > thresh);
            is_eq = (key == thresh);
        }

        const unsigned eq_ballot = __ballot_sync(0xffffffffu, is_eq);
        const int eq_lane_rank = __popc(eq_ballot & ((1u << lane) - 1u));
        if (lane == 0) sh_warp_eq[warp] = __popc(eq_ballot);
        __syncthreads();

        int eq_warp_base = 0;
        int eq_chunk_total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) eq_warp_base += sh_warp_eq[w];
            eq_chunk_total += sh_warp_eq[w];
        }
        const int eq_rank = eq_written + eq_warp_base + eq_lane_rank;
        const bool take = is_gt || (is_eq && (eq_rank < eq_budget));

        const unsigned tk_ballot = __ballot_sync(0xffffffffu, take);
        const int tk_lane_rank = __popc(tk_ballot & ((1u << lane) - 1u));
        if (lane == 0) sh_warp_tk[warp] = __popc(tk_ballot);
        __syncthreads();

        int tk_warp_base = 0;
        int tk_chunk_total = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) tk_warp_base += sh_warp_tk[w];
            tk_chunk_total += sh_warp_tk[w];
        }
        if (take) {
            const int dst = out_written + tk_warp_base + tk_lane_rank;
            if (dst < K) out[dst] = j;
        }
        eq_written += eq_chunk_total;
        out_written += tk_chunk_total;
        __syncthreads();
    }
}

__global__ void __launch_bounds__(1024) nc_argmax_f32_kernel(
    const float* __restrict__ logits,
    int V,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_val
) {
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float best_v = -FLT_MAX;
    int best_i = 0;

    const int v4 = V >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(logits);
    for (int i = tid; i < v4; i += 1024) {
        const float4 x = l4[i];
        const int base = i << 2;
        if (x.x > best_v) { best_v = x.x; best_i = base; }
        if (x.y > best_v) { best_v = x.y; best_i = base + 1; }
        if (x.z > best_v) { best_v = x.z; best_i = base + 2; }
        if (x.w > best_v) { best_v = x.w; best_i = base + 3; }
    }
    const int tail_start = v4 << 2;
    for (int i = tail_start + tid; i < V; i += 1024) {
        const float x = logits[i];
        if (x > best_v) { best_v = x; best_i = i; }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sh_v[32];
    __shared__ int sh_i[32];
    if (lane == 0) {
        sh_v[warp] = best_v;
        sh_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0) {
        float bv = sh_v[lane];
        int bi = sh_i[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            *out_idx = bi;
            *out_val = bv;
        }
    }
}


// nc_mma_bf16 defined in helper section above

// BF16 Tensor Core Flash-MQA for H=16, H_kv=1, D=256 (FP8 E4M3 KV cache).
// All 16 query heads of token m share ONE K/V load and compute Q@K^T and P@V via mma.sync.m16n8k16.
// Supports both full causal attention (topk_idx == nullptr) and DSA top-K (topk_idx != nullptr),
// and both single-split (prefill) and Split-KV (decode, num_splits > 1).
__global__ void __launch_bounds__(256) nc_smqa_attn_flash_kernel(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
    const float* __restrict__ ks_cache,
    const float* __restrict__ vs_cache,
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ page_table,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_o,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    int start_pos,
    const int32_t* __restrict__ pos_dev,
    int topk,
    int num_splits,
    float scale
) {
    constexpr int LD = 264;
    const int m = (int)blockIdx.x;
    const int split = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;

    const int sp = pos_dev ? *pos_dev : start_pos;
    const int pos = sp + m;
    const int n_total = (topk_idx == nullptr) ? (pos + 1) : topk;

    const int chunk = (n_total + num_splits - 1) / num_splits;
    const int s_lo = split * chunk;
    const int s_hi = (s_lo + chunk < n_total) ? (s_lo + chunk) : n_total;

    if (s_lo >= s_hi) {
        if (num_splits > 1 && tid < 16) {
            const int64_t ms_idx = ((int64_t)m * num_splits + split) * 16 + tid;
            split_m[ms_idx] = -FLT_MAX;
            split_l[ms_idx] = 0.0f;
        }
        return;
    }

    __shared__ __nv_bfloat16 sh_q[16][LD];
    __shared__ __nv_bfloat16 sh_k[32][LD];
    __shared__ __nv_bfloat16 sh_v[32][LD];
    __shared__ float sh_s[2][16][32];
    __shared__ __nv_bfloat16 sh_p[16][32];
    __shared__ float sh_m[16];
    __shared__ float sh_l[16];
    __shared__ float sh_alpha[16];
    __shared__ int32_t sh_idx[32];

    const __nv_bfloat16* q_tok = q + (int64_t)m * 16 * 256;
    for (int h = 0; h < 16; ++h) {
        sh_q[h][tid] = q_tok[(int64_t)h * 256 + tid];
    }
    if (tid < 16) {
        sh_m[tid] = -FLT_MAX;
        sh_l[tid] = 0.0f;
    }
    __syncthreads();

    float o_acc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        o_acc[nt][0] = 0.0f; o_acc[nt][1] = 0.0f; o_acc[nt][2] = 0.0f; o_acc[nt][3] = 0.0f;
    }

    const int g_dim = tid >> 7;
    const int k_half = warp >> 2;
    const int qk_nt = warp & 3;
    const int d_base = warp * 32;

    for (int t0 = s_lo; t0 < s_hi; t0 += 32) {
        const int t_len = (t0 + 32 <= s_hi) ? 32 : (s_hi - t0);
        if (tid < 32) {
            if (tid < t_len) {
                const int j = (topk_idx == nullptr) ? (t0 + tid) : topk_idx[(int64_t)m * topk + t0 + tid];
                sh_idx[tid] = (j >= 0 && j <= pos) ? (int32_t)kv_phys_pos(j, page_table) : -1;
            } else {
                sh_idx[tid] = -1;
            }
        }
        __syncthreads();

        for (int r = 0; r < 32; ++r) {
            const int j = sh_idx[r];
            if (j >= 0) {
                __nv_fp8_e4m3 qk_e, qv_e;
                *reinterpret_cast<uint8_t*>(&qk_e) = k_cache[(int64_t)j * 256 + tid];
                *reinterpret_cast<uint8_t*>(&qv_e) = v_cache[(int64_t)j * 256 + tid];
                const float sk = ks_cache[(int64_t)j * 2 + g_dim];
                const float sv = vs_cache[(int64_t)j * 2 + g_dim];
                sh_k[r][tid] = f2b((float)qk_e * sk);
                sh_v[r][tid] = f2b((float)qv_e * sv);
            } else {
                sh_k[r][tid] = f2b(0.0f);
                sh_v[r][tid] = f2b(0.0f);
            }
        }
        __syncthreads();

        // Step 1: S[16, 32] = Q[16, 256] @ K[32, 256]^T
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int k_start = k_half * 128;
        const int k_end = k_start + 128;
        const int k_row = qk_nt * 8 + gid;
        for (int k = k_start; k < k_end; k += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_q[gid][k + 2 * tg]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][k + 2 * tg]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_q[gid][k + 8 + 2 * tg]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_q[gid + 8][k + 8 + 2 * tg]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_k[k_row][k + 2 * tg]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_k[k_row][k + 8 + 2 * tg]);
            nc_mma_bf16(s_acc, a0, a1, a2, a3, b0, b1);
        }
        sh_s[k_half][gid][qk_nt * 8 + 2 * tg] = s_acc[0];
        sh_s[k_half][gid][qk_nt * 8 + 2 * tg + 1] = s_acc[1];
        sh_s[k_half][gid + 8][qk_nt * 8 + 2 * tg] = s_acc[2];
        sh_s[k_half][gid + 8][qk_nt * 8 + 2 * tg + 1] = s_acc[3];
        __syncthreads();

        // Step 2: Online softmax (8 warps x 2 rows = 16 heads, 32 lanes = 32 KV slots)
        const bool valid = (sh_idx[lane] >= 0);
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int row = warp * 2 + rr;
            const float score = valid ? ((sh_s[0][row][lane] + sh_s[1][row][lane]) * scale) : -FLT_MAX;
            float tmax = score;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
            }
            const float old_m = sh_m[row];
            const float new_m = fmaxf(old_m, tmax);
            const float alpha = (new_m == -FLT_MAX) ? 1.0f : ((old_m == -FLT_MAX) ? 0.0f : __expf(old_m - new_m));
            const float p = (valid && new_m > -FLT_MAX) ? __expf(score - new_m) : 0.0f;
            const float tsum = warp_sum(p);
            sh_p[row][lane] = f2b(p);
            if (lane == 0) {
                sh_alpha[row] = alpha;
                sh_m[row] = new_m;
                sh_l[row] = sh_l[row] * alpha + tsum;
            }
        }
        __syncthreads();

        // Step 3: O[16, 256] = alpha * O + P[16, 32] @ V[32, 256]
        const float a_hi = sh_alpha[gid];
        const float a_lo = sh_alpha[gid + 8];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o_acc[nt][0] *= a_hi; o_acc[nt][1] *= a_hi;
            o_acc[nt][2] *= a_lo; o_acc[nt][3] *= a_lo;
        }
#pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sh_p[gid][ks + 2 * tg]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][ks + 2 * tg]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sh_p[gid][ks + 8 + 2 * tg]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sh_p[gid + 8][ks + 8 + 2 * tg]);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int d_col = d_base + nt * 8 + gid;
                const uint32_t v00 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&sh_v[ks + 2 * tg][d_col]));
                const uint32_t v01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&sh_v[ks + 2 * tg + 1][d_col]));
                const uint32_t b0 = v00 | (v01 << 16);
                const uint32_t v10 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&sh_v[ks + 8 + 2 * tg][d_col]));
                const uint32_t v11 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&sh_v[ks + 8 + 2 * tg + 1][d_col]));
                const uint32_t b1 = v10 | (v11 << 16);
                nc_mma_bf16(o_acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    if (num_splits == 1) {
        const float inv0 = (sh_l[gid] > 0.0f) ? (1.0f / sh_l[gid]) : 0.0f;
        const float inv1 = (sh_l[gid + 8] > 0.0f) ? (1.0f / sh_l[gid + 8]) : 0.0f;
        __nv_bfloat16* out_tok = out + (int64_t)m * 16 * 256;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = d_base + nt * 8 + 2 * tg;
            out_tok[(int64_t)gid * 256 + c0] = f2b(o_acc[nt][0] * inv0);
            out_tok[(int64_t)gid * 256 + c0 + 1] = f2b(o_acc[nt][1] * inv0);
            out_tok[(int64_t)(gid + 8) * 256 + c0] = f2b(o_acc[nt][2] * inv1);
            out_tok[(int64_t)(gid + 8) * 256 + c0 + 1] = f2b(o_acc[nt][3] * inv1);
        }
    } else {
        float* so = split_o + ((int64_t)m * num_splits + split) * 16 * 256;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int c0 = d_base + nt * 8 + 2 * tg;
            so[(int64_t)gid * 256 + c0] = o_acc[nt][0];
            so[(int64_t)gid * 256 + c0 + 1] = o_acc[nt][1];
            so[(int64_t)(gid + 8) * 256 + c0] = o_acc[nt][2];
            so[(int64_t)(gid + 8) * 256 + c0 + 1] = o_acc[nt][3];
        }
        if (tid < 16) {
            const int64_t ms_idx = ((int64_t)m * num_splits + split) * 16 + tid;
            split_m[ms_idx] = sh_m[tid];
            split_l[ms_idx] = sh_l[tid];
        }
    }
}

__global__ void __launch_bounds__(256) nc_smqa_splitkv_combine_kernel(
    const float* __restrict__ split_o,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    __nv_bfloat16* __restrict__ out,
    int num_splits
) {
    const int m = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int d = (int)threadIdx.x;

    float g_max = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        const float sm = split_m[((int64_t)m * num_splits + s) * 16 + h];
        if (sm > g_max) g_max = sm;
    }
    float g_l = 0.0f;
    float acc = 0.0f;
    if (g_max > -FLT_MAX) {
        for (int s = 0; s < num_splits; ++s) {
            const int64_t ms_idx = ((int64_t)m * num_splits + s) * 16 + h;
            const float sl = split_l[ms_idx];
            if (sl > 0.0f) {
                const float w = __expf(split_m[ms_idx] - g_max);
                g_l += sl * w;
                acc += split_o[ms_idx * 256 + d] * w;
            }
        }
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    out[((int64_t)m * 16 + h) * 256 + d] = f2b(acc * inv_l);
}


// ============================================================================
// 6. Native MTP Speculative Decoding Kernels (concat+norm, MXFP4 MoE, NVFP4 draft head, batched argmax)
// ============================================================================

__device__ __forceinline__ float nc_fp4_e2m1(uint32_t nib) {
    static constexpr float LUT[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return LUT[nib & 15u];
}

__device__ __forceinline__ float nc_e8m0_to_f32(uint8_t e) {
    return (e == 0) ? 0.0f : __uint_as_float((uint32_t)e << 23);
}

__device__ __forceinline__ float nc_fp4x8_dot_f32(uint32_t w32, const float* __restrict__ x8) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t h0, h1, h2, h3;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=r"(h0), "=r"(h1), "=r"(h2), "=r"(h3) : "r"(w32));
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&h2));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&h3));
    float s = fmaf(x8[0], f0.x, fmaf(x8[1], f0.y, 0.0f));
    s = fmaf(x8[2], f1.x, fmaf(x8[3], f1.y, s));
    s = fmaf(x8[4], f2.x, fmaf(x8[5], f2.y, s));
    s = fmaf(x8[6], f3.x, fmaf(x8[7], f3.y, s));
    return s;
#else
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        s = fmaf(x8[k], nc_fp4_e2m1(w32 & 15u), s);
        w32 >>= 4;
    }
    return s;
#endif
}

__global__ void __launch_bounds__(256) nc_mtp_concat_norm_bf16_kernel(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ norm_e,
    const __nv_bfloat16* __restrict__ norm_h,
    __nv_bfloat16* __restrict__ out_2h,
    int H, float eps
) {
    const int m = (int)blockIdx.x;
    const int part = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    __shared__ float sh[8];

    const __nv_bfloat16* src = (part == 0)
        ? (embed_table + (int64_t)token_ids[m] * H)
        : (h_in + (int64_t)m * H);
    const __nv_bfloat16* w = (part == 0) ? norm_e : norm_h;
    __nv_bfloat16* dst = out_2h + ((int64_t)m * 2 + part) * H;

    float sq = 0.0f;
    for (int i = tid; i < H; i += 256) {
        const float v = b2f(src[i]);
        sq += v * v;
    }
    const float inv = rsqrtf(block_sum_256(sq, sh) / (float)H + eps);
    for (int i = tid; i < H; i += 256) {
        dst[i] = f2b(b2f(src[i]) * inv * b2f(w[i]));
    }
}

__global__ void __launch_bounds__(256) nc_mxfp4_moe_w1_relu2_kernel(
    const __nv_bfloat16* __restrict__ x_768,
    const uint8_t* __restrict__ w1_all,
    const uint8_t* __restrict__ s1_all,
    const int32_t* __restrict__ ids,
    __nv_bfloat16* __restrict__ out_4096,
    int slots, float clamp_scale
) {
    __shared__ float sh_x[768];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n = (int)blockIdx.x * 8 + warp;
    const int p = (int)blockIdx.y;
    const int m = p / slots;
    const int e = ids[p];

    if (tid < 192) {
        float tmp[4];
        load_bf16x4(x_768 + (int64_t)m * 768 + tid * 4, tmp);
        sh_x[tid * 4 + 0] = tmp[0];
        sh_x[tid * 4 + 1] = tmp[1];
        sh_x[tid * 4 + 2] = tmp[2];
        sh_x[tid * 4 + 3] = tmp[3];
    }
    __syncthreads();

    float acc = 0.0f;
    if (lane < 24) {
        const int64_t row_off = ((int64_t)e * 4096 + n);
        const float sc = nc_e8m0_to_f32(s1_all[row_off * 24 + lane]);
        const uint4 wv = nc_ld_cs_u4(w1_all + row_off * 384 + lane * 16);
        const float* xp = sh_x + lane * 32;
        float bsum = nc_fp4x8_dot_f32(wv.x, xp)
                   + nc_fp4x8_dot_f32(wv.y, xp + 8)
                   + nc_fp4x8_dot_f32(wv.z, xp + 16)
                   + nc_fp4x8_dot_f32(wv.w, xp + 24);
        acc = bsum * sc;
    }
    const float dot = warp_sum(acc);
    if (lane == 0) {
        float y = 0.0f;
        if (dot > 0.0f) {
            const float c = b2f(f2b(clamp_scale * tanhf(dot / clamp_scale)));
            y = c * c;
        }
        out_4096[(int64_t)p * 4096 + n] = f2b(y);
    }
}

__global__ void __launch_bounds__(256) nc_mxfp4_moe_w2_combine_kernel(
    const __nv_bfloat16* __restrict__ h_4096,
    const uint8_t* __restrict__ w2_all,
    const uint8_t* __restrict__ s2_all,
    const int32_t* __restrict__ ids,
    const float* __restrict__ wts,
    __nv_bfloat16* __restrict__ out_768,
    int slots
) {
    __shared__ float sh_h[4096];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d0 = (int)blockIdx.x * 16 + warp * 2;
    const int m = (int)blockIdx.y;

    float total0 = 0.0f, total1 = 0.0f;
    for (int s = 0; s < slots; ++s) {
        const int p = m * slots + s;
        const int e = ids[p];
        const float wt = wts[p];
        const __nv_bfloat16* hp = h_4096 + (int64_t)p * 4096;

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const int off = (c * 256 + tid) * 4;
            float tmp[4];
            load_bf16x4(hp + off, tmp);
            sh_h[off + 0] = tmp[0];
            sh_h[off + 1] = tmp[1];
            sh_h[off + 2] = tmp[2];
            sh_h[off + 3] = tmp[3];
        }
        __syncthreads();

        const int64_t r0 = (int64_t)e * 768 + d0;
        const int64_t r1 = r0 + 1;
        const uint8_t* wrow0 = w2_all + r0 * 2048;
        const uint8_t* srow0 = s2_all + r0 * 128;
        const uint8_t* wrow1 = w2_all + r1 * 2048;
        const uint8_t* srow1 = s2_all + r1 * 128;

        float acc0 = 0.0f, acc1 = 0.0f;
#pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int b = lane + rep * 32;
            const float* xp = sh_h + b * 32;
            const float sc0 = nc_e8m0_to_f32(srow0[b]);
            const uint4 wv0 = nc_ld_cs_u4(wrow0 + b * 16);
            acc0 += (nc_fp4x8_dot_f32(wv0.x, xp)
                   + nc_fp4x8_dot_f32(wv0.y, xp + 8)
                   + nc_fp4x8_dot_f32(wv0.z, xp + 16)
                   + nc_fp4x8_dot_f32(wv0.w, xp + 24)) * sc0;

            const float sc1 = nc_e8m0_to_f32(srow1[b]);
            const uint4 wv1 = nc_ld_cs_u4(wrow1 + b * 16);
            acc1 += (nc_fp4x8_dot_f32(wv1.x, xp)
                   + nc_fp4x8_dot_f32(wv1.y, xp + 8)
                   + nc_fp4x8_dot_f32(wv1.z, xp + 16)
                   + nc_fp4x8_dot_f32(wv1.w, xp + 24)) * sc1;
        }
        const float dot0 = warp_sum(acc0);
        const float dot1 = warp_sum(acc1);
        if (lane == 0) {
            total0 += wt * dot0;
            total1 += wt * dot1;
        }
        __syncthreads();
    }
    if (lane == 0) {
        out_768[(int64_t)m * 768 + d0] = f2b(total0);
        out_768[(int64_t)m * 768 + d0 + 1] = f2b(total1);
    }
}

__global__ void __launch_bounds__(256) nc_nvfp4_gemv_f32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w_u8,
    const uint8_t* __restrict__ scale_fp8,
    float scale2,
    float* __restrict__ out_f32,
    int N, int K
) {
    __shared__ float sh_x[3072];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n0 = (int)blockIdx.x * 16 + warp * 2;
    const int m = (int)blockIdx.y;

    const __nv_bfloat16* xrow = x + (int64_t)m * K;
    if (K == 3072) {
#pragma unroll
        for (int c = 0; c < 3; ++c) {
            const int off = (c * 256 + tid) * 4;
            float tmp[4];
            load_bf16x4(xrow + off, tmp);
            sh_x[off + 0] = tmp[0];
            sh_x[off + 1] = tmp[1];
            sh_x[off + 2] = tmp[2];
            sh_x[off + 3] = tmp[3];
        }
    } else {
        for (int i = tid; i < K; i += 256) sh_x[i] = b2f(xrow[i]);
    }
    __syncthreads();

    if (n0 >= N) return;
    const int n_pairs = K >> 5;
    const int n_blocks = K >> 4;
    const uint8_t* wrow0 = w_u8 + (int64_t)n0 * (K >> 1);
    const uint8_t* srow0 = scale_fp8 + (int64_t)n0 * n_blocks;
    const bool has_n1 = (n0 + 1) < N;
    const uint8_t* wrow1 = has_n1 ? (wrow0 + (K >> 1)) : wrow0;
    const uint8_t* srow1 = has_n1 ? (srow0 + n_blocks) : srow0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int bp = lane; bp < n_pairs; bp += 32) {
        const float* xp = sh_x + bp * 32;
        const uint16_t sp0 = *reinterpret_cast<const uint16_t*>(srow0 + bp * 2);
        __nv_fp8_e4m3 se0a, se0b;
        *reinterpret_cast<uint8_t*>(&se0a) = (uint8_t)(sp0 & 0xFFu);
        *reinterpret_cast<uint8_t*>(&se0b) = (uint8_t)(sp0 >> 8);
        const uint4 wv0 = nc_ld_cs_u4(wrow0 + bp * 16);
        acc0 += (nc_fp4x8_dot_f32(wv0.x, xp) + nc_fp4x8_dot_f32(wv0.y, xp + 8)) * (float)se0a
              + (nc_fp4x8_dot_f32(wv0.z, xp + 16) + nc_fp4x8_dot_f32(wv0.w, xp + 24)) * (float)se0b;

        if (has_n1) {
            const uint16_t sp1 = *reinterpret_cast<const uint16_t*>(srow1 + bp * 2);
            __nv_fp8_e4m3 se1a, se1b;
            *reinterpret_cast<uint8_t*>(&se1a) = (uint8_t)(sp1 & 0xFFu);
            *reinterpret_cast<uint8_t*>(&se1b) = (uint8_t)(sp1 >> 8);
            const uint4 wv1 = nc_ld_cs_u4(wrow1 + bp * 16);
            acc1 += (nc_fp4x8_dot_f32(wv1.x, xp) + nc_fp4x8_dot_f32(wv1.y, xp + 8)) * (float)se1a
                  + (nc_fp4x8_dot_f32(wv1.z, xp + 16) + nc_fp4x8_dot_f32(wv1.w, xp + 24)) * (float)se1b;
        }
    }
    const float dot0 = warp_sum(acc0);
    const float dot1 = warp_sum(acc1);
    if (lane == 0) {
        out_f32[(int64_t)m * N + n0] = dot0 * scale2;
        if (has_n1) out_f32[(int64_t)m * N + n0 + 1] = dot1 * scale2;
    }
}

__global__ void __launch_bounds__(1024) nc_argmax_f32_batched_kernel(
    const float* __restrict__ logits,
    int V,
    const int32_t* __restrict__ idx_map,
    int32_t* __restrict__ out_idx,
    float* __restrict__ out_val
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + (int64_t)m * V;

    float best_v = -FLT_MAX;
    int best_i = 0;

    const int v4 = V >> 2;
    const float4* l4 = reinterpret_cast<const float4*>(row);
    for (int i = tid; i < v4; i += 1024) {
        const float4 x = l4[i];
        const int base = i << 2;
        if (x.x > best_v) { best_v = x.x; best_i = base; }
        if (x.y > best_v) { best_v = x.y; best_i = base + 1; }
        if (x.z > best_v) { best_v = x.z; best_i = base + 2; }
        if (x.w > best_v) { best_v = x.w; best_i = base + 3; }
    }
    const int tail_start = v4 << 2;
    for (int i = tail_start + tid; i < V; i += 1024) {
        const float x = row[i];
        if (x > best_v) { best_v = x; best_i = i; }
    }

#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, o);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float sh_v[32];
    __shared__ int sh_i[32];
    if (lane == 0) { sh_v[warp] = best_v; sh_i[warp] = best_i; }
    __syncthreads();

    if (warp == 0) {
        float bv = sh_v[lane];
        int bi = sh_i[lane];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            out_idx[m] = idx_map ? idx_map[bi] : bi;
            out_val[m] = bv;
        }
    }
}

} // namespace

extern "C" {

int nc_set_pdl(int on) { g_nc_pdl = on ? 1 : 0; return 0; }

int nc_embed_gather_bf16(void* stream, const void* table, const void* tokens, void* out, int M, int H) {
    const int64_t n = (int64_t)M * H;
    if (n <= 0) return 0;
    nc_launch(nc_embed_gather_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(table), static_cast<const int32_t*>(tokens),
              static_cast<__nv_bfloat16*>(out), M, H);
    NC_RET;
}

int nc_wide_begin_bf16(void* stream, const void* embed, void* R, int M, int S, int H) {
    const int64_t n = (int64_t)M * H;
    if (n <= 0) return 0;
    nc_launch(nc_wide_begin_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(embed), static_cast<__nv_bfloat16*>(R), M, S, H);
    NC_RET;
}

int nc_wide_read_rmsnorm_bf16(void* stream, const void* R, const void* read_logit, const void* norm_w, void* out, int M, int S, int H, float eps) {
    if (M <= 0) return 0;
    nc_launch(nc_wide_read_rmsnorm_kernel, dim3((unsigned)M), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(R), static_cast<const __nv_bfloat16*>(read_logit),
              static_cast<const __nv_bfloat16*>(norm_w), static_cast<__nv_bfloat16*>(out), S, H, eps, (long long)H);
    NC_RET;
}

// DFlash2 "block_readout" tap (TensorFold contract): the tap of target block bi is the NEXT block's
// normed mixer input (x_mixer = rmsnorm(readout(R, blocks[bi+1].read), blocks[bi+1].norm)) and, for
// the last block, h_final = rmsnorm(readout(R, head.read), final_norm). Same kernel/bits as the
// forward's own read, stored into slot tap_slot of the packed [M, num_taps, H] tap rows.
extern "C" int nc_wide_read_rmsnorm_tap_bf16(void* stream, const void* R, const void* read_logit, const void* norm_w,
                                            void* out_taps, int M, int S, int H, float eps, int num_taps, int tap_slot) {
    if (M <= 0) return 0;
    nc_launch(nc_wide_read_rmsnorm_kernel, dim3((unsigned)M), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(R), static_cast<const __nv_bfloat16*>(read_logit),
              static_cast<const __nv_bfloat16*>(norm_w),
              static_cast<__nv_bfloat16*>(out_taps) + (int64_t)tap_slot * H, S, H, eps, (long long)num_taps * H);
    NC_RET;
}

int nc_wide_write_bf16(void* stream, void* R, const void* update, const void* write_logit, const void* ret_logit, int M, int S, int H, float max_forget) {
    if (M <= 0 || H <= 0) return 0;
    const int64_t n = ((H & 3) == 0) ? ((int64_t)M * (H >> 2)) : ((int64_t)M * H);
    nc_launch(nc_wide_write_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, NC_ST,
              static_cast<__nv_bfloat16*>(R), static_cast<const __nv_bfloat16*>(update),
              static_cast<const __nv_bfloat16*>(nullptr),
              static_cast<const __nv_bfloat16*>(write_logit), static_cast<const __nv_bfloat16*>(ret_logit),
              M, S, H, max_forget);
    NC_RET;
}

int nc_wide_write_add_bf16(void* stream, void* R, const void* update, const void* update2, const void* write_logit, const void* ret_logit, int M, int S, int H, float max_forget) {
    if (M <= 0 || H <= 0) return 0;
    const int64_t n = ((H & 3) == 0) ? ((int64_t)M * (H >> 2)) : ((int64_t)M * H);
    nc_launch(nc_wide_write_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, NC_ST,
              static_cast<__nv_bfloat16*>(R), static_cast<const __nv_bfloat16*>(update),
              static_cast<const __nv_bfloat16*>(update2),
              static_cast<const __nv_bfloat16*>(write_logit), static_cast<const __nv_bfloat16*>(ret_logit),
              M, S, H, max_forget);
    NC_RET;
}

int nc_gdp_conv1d_silu_bf16(void* stream, const void* x, int64_t ldx, const void* w, void* state, void* y, int T, int C) {
    if (T <= 0 || C <= 0) return 0;
    nc_launch(nc_gdp_conv1d_silu_kernel, dim3((unsigned)((C + 255) / 256)), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(x), ldx, static_cast<const __nv_bfloat16*>(w),
              static_cast<__nv_bfloat16*>(state), static_cast<__nv_bfloat16*>(y),
              nullptr, (int64_t)0, T, C);
    NC_RET;
}

int nc_gdp_conv1d_silu_snap_bf16(void* stream, const void* x, int64_t ldx, const void* w, void* state, void* y, void* state_snaps, int64_t snap_stride, int T, int C) {
    if (T <= 0 || C <= 0) return 0;
    nc_launch(nc_gdp_conv1d_silu_kernel, dim3((unsigned)((C + 255) / 256)), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(x), ldx, static_cast<const __nv_bfloat16*>(w),
              static_cast<__nv_bfloat16*>(state), static_cast<__nv_bfloat16*>(y),
              static_cast<__nv_bfloat16*>(state_snaps), snap_stride, T, C);
    NC_RET;
}

int nc_gdp_decay_beta_f32(void* stream, const void* db, int db_is_f32, const void* a_log, const void* dt_bias, void* g_out, void* b_out, int M, int H, int K_h, int has_lb, float lower_bound) {
    if (M <= 0) return 0;
    const int threads = (H * K_h > 128) ? 256 : 128;
    nc_launch(nc_gdp_decay_beta_kernel, dim3((unsigned)M), dim3((unsigned)threads), 0, NC_ST,
              db, db_is_f32, static_cast<const __nv_bfloat16*>(a_log), static_cast<const __nv_bfloat16*>(dt_bias),
              static_cast<float*>(g_out), static_cast<float*>(b_out), M, H, K_h, has_lb, lower_bound);
    NC_RET;
}

int nc_gdp_recurrence_snap_bf16(void* stream, const void* y, int64_t ldy, const void* g, const void* beta, void* S, void* out, void* s_snaps, int64_t snap_stride, int T, int H, int DV, int K_h, int q_dim, int k_dim) {
    if (T <= 0) return 0;
    if (K_h == 3 && (DV % 16) == 0) {
        nc_launch(nc_gdp_recurrence_kernel<3, 16, 8>, dim3((unsigned)H, (unsigned)(DV / 16)), dim3(128), 0, NC_ST,
                  static_cast<const __nv_bfloat16*>(y), ldy, static_cast<const float*>(g),
                  static_cast<const float*>(beta), static_cast<float*>(S),
                  static_cast<__nv_bfloat16*>(out), static_cast<float*>(s_snaps), snap_stride, T, H, DV, q_dim, k_dim);
    } else if (K_h == 1 && (DV % 16) == 0) {
        nc_launch(nc_gdp_recurrence_kernel<1, 16, 8>, dim3((unsigned)H, (unsigned)(DV / 16)), dim3(128), 0, NC_ST,
                  static_cast<const __nv_bfloat16*>(y), ldy, static_cast<const float*>(g),
                  static_cast<const float*>(beta), static_cast<float*>(S),
                  static_cast<__nv_bfloat16*>(out), static_cast<float*>(s_snaps), snap_stride, T, H, DV, q_dim, k_dim);
    } else {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    NC_RET;
}

int nc_gdp_recurrence_bf16(void* stream, const void* y, int64_t ldy, const void* g, const void* beta, void* S, void* out, int T, int H, int DV, int K_h, int q_dim, int k_dim) {
    return nc_gdp_recurrence_snap_bf16(stream, y, ldy, g, beta, S, out, nullptr, 0, T, H, DV, K_h, q_dim, k_dim);
}

int nc_gdp_gate_rmsnorm_bf16(void* stream, const void* o, const void* z, int64_t ldz, const void* w, void* out, int M, int D, int G, float eps) {
    if (M <= 0 || G <= 0 || (D % G) != 0) return 0;
    nc_launch(nc_gdp_gate_rmsnorm_kernel, dim3((unsigned)M, (unsigned)(D / G)), dim3(64), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(o), static_cast<const __nv_bfloat16*>(z), ldz,
              static_cast<const __nv_bfloat16*>(w), static_cast<__nv_bfloat16*>(out), D, G, eps);
    NC_RET;
}

int nc_layernorm_bf16(void* stream, const void* x, const void* w, const void* b, void* out, int M, int D, float eps) {
    if (M <= 0) return 0;
    nc_launch(nc_layernorm_kernel, dim3((unsigned)M), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),
              static_cast<const __nv_bfloat16*>(b), static_cast<__nv_bfloat16*>(out), D, eps);
    NC_RET;
}

int nc_dsa_write_k_fp8(void* stream, const void* k_in, void* k_cache, void* ks_cache, const void* page_table, int start_pos, const void* pos_dev, int M) {
    if (M <= 0) return 0;
    nc_launch(nc_dsa_write_k_fp8_kernel, dim3((unsigned)M), dim3(128), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(k_in), static_cast<uint8_t*>(k_cache),
              static_cast<float*>(ks_cache), static_cast<const int32_t*>(page_table),
              start_pos, static_cast<const int32_t*>(pos_dev), M);
    NC_RET;
}

int nc_dsa_scores_f32(void* stream, const void* q, const void* w, const void* k_cache, const void* ks_cache, const void* page_table, void* scores_out, int M, int start_pos, const void* pos_dev, int max_kv) {
    if (M <= 0 || max_kv <= 0) return 0;
    if (M <= 8) {
        nc_launch(nc_dsa_scores_decode_kernel, dim3((unsigned)((max_kv + 7) / 8)), dim3(256), 0, NC_ST,
            static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(w),
            static_cast<const uint8_t*>(k_cache), static_cast<const float*>(ks_cache),
            static_cast<const int32_t*>(page_table), static_cast<float*>(scores_out),
            M, start_pos, static_cast<const int32_t*>(pos_dev), max_kv);
    } else {
        nc_launch(nc_dsa_scores_prefill_tc_kernel, dim3((unsigned)((M + 15) / 16), (unsigned)((max_kv + 31) / 32)), dim3(128), 0, NC_ST,
            static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(w),
            static_cast<const uint8_t*>(k_cache), static_cast<const float*>(ks_cache),
            static_cast<const int32_t*>(page_table), static_cast<float*>(scores_out),
            M, start_pos, static_cast<const int32_t*>(pos_dev), max_kv);
    }
    NC_RET;
}

int nc_dsa_topk_select_f32_ws(void* stream, const void* scores, int64_t ld_scores, int M, int start_pos, const void* pos_dev, int K, void* out_idx, void* ws) {
    if (M <= 0 || K <= 0) return 0;
    if (ws != nullptr && M <= 8 && ld_scores >= 8192) {
        const int num_splits = (M == 1) ? 32 : 16;
        int32_t* ws_i32 = static_cast<int32_t*>(ws);
        nc_launch(nc_dsa_topk_split_init_kernel, dim3((unsigned)M), dim3(256), 0, NC_ST, ws_i32, K);
        for (int pass = 0; pass < 4; ++pass) {
            nc_launch(nc_dsa_topk_split_hist_kernel, dim3((unsigned)M, (unsigned)num_splits), dim3(256), 0, NC_ST,
                static_cast<const float*>(scores), ld_scores, start_pos,
                static_cast<const int32_t*>(pos_dev), K, num_splits, pass, ws_i32);
            nc_launch(nc_dsa_topk_split_reduce_kernel, dim3((unsigned)M), dim3(256), 0, NC_ST,
                start_pos, static_cast<const int32_t*>(pos_dev), K, pass, ws_i32);
        }
        nc_launch(nc_dsa_topk_split_count_kernel, dim3((unsigned)M, (unsigned)num_splits), dim3(256), 0, NC_ST,
            static_cast<const float*>(scores), ld_scores, start_pos,
            static_cast<const int32_t*>(pos_dev), K, num_splits, ws_i32);
        nc_launch(nc_dsa_topk_split_scatter_kernel, dim3((unsigned)M, (unsigned)num_splits), dim3(256), 0, NC_ST,
            static_cast<const float*>(scores), ld_scores, start_pos,
            static_cast<const int32_t*>(pos_dev), K, num_splits, ws_i32, static_cast<int32_t*>(out_idx));
    } else {
        nc_launch(nc_dsa_topk_select_f32_kernel, dim3((unsigned)M), dim3(256), 0, NC_ST,
            static_cast<const float*>(scores), ld_scores, start_pos,
            static_cast<const int32_t*>(pos_dev), K, static_cast<int32_t*>(out_idx));
    }
    NC_RET;
}

int nc_dsa_topk_select_f32(void* stream, const void* scores, int64_t ld_scores, int M, int start_pos, const void* pos_dev, int K, void* out_idx) {
    return nc_dsa_topk_select_f32_ws(stream, scores, ld_scores, M, start_pos, pos_dev, K, out_idx, nullptr);
}

int nc_smqa_write_kv_bf16(void* stream, const void* k, const void* v, void* k_cache, void* v_cache, int start_pos, int M) {
    const int64_t n = (int64_t)M * 256;
    if (n <= 0) return 0;
    nc_launch(nc_smqa_write_kv_bf16_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(k), static_cast<const __nv_bfloat16*>(v),
              static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache), start_pos, M);
    NC_RET;
}

int nc_smqa_write_kv_fp8(void* stream, const void* k, const void* v, void* k_cache, void* v_cache, void* ks_cache, void* vs_cache, const void* page_table, int start_pos, const void* pos_dev, int M) {
    if (M <= 0) return 0;
    nc_launch(nc_smqa_write_kv_fp8_kernel, dim3((unsigned)M, 2), dim3(128), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(k), static_cast<const __nv_bfloat16*>(v),
              static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
              static_cast<float*>(ks_cache), static_cast<float*>(vs_cache),
              static_cast<const int32_t*>(page_table),
              start_pos, static_cast<const int32_t*>(pos_dev), M);
    NC_RET;
}

int nc_smqa_attn_bf16(void* stream, const void* q, const void* k_cache, const void* v_cache, const void* ks_cache, const void* vs_cache, const void* topk_idx, const void* page_table, void* out, int M, int start_pos, const void* pos_dev, int H, int topk, int fp8, float scale) {
    if (M <= 0) return 0;
    if (H == 16 && fp8) {
        nc_launch(nc_smqa_attn_flash_kernel, dim3((unsigned)M, 1), dim3(256), 0, NC_ST,
                  static_cast<const __nv_bfloat16*>(q),
                  static_cast<const uint8_t*>(k_cache), static_cast<const uint8_t*>(v_cache),
                  static_cast<const float*>(ks_cache), static_cast<const float*>(vs_cache),
                  static_cast<const int32_t*>(topk_idx), static_cast<const int32_t*>(page_table),
                  static_cast<__nv_bfloat16*>(out),
                  nullptr, nullptr, nullptr,
                  start_pos, static_cast<const int32_t*>(pos_dev), topk, 1, scale);
        NC_RET;
    }
    nc_launch(nc_smqa_attn_kernel, dim3((unsigned)M, (unsigned)H), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(q), k_cache, v_cache,
              static_cast<const float*>(ks_cache), static_cast<const float*>(vs_cache),
              static_cast<const int32_t*>(topk_idx), static_cast<const int32_t*>(page_table),
              static_cast<__nv_bfloat16*>(out),
              start_pos, static_cast<const int32_t*>(pos_dev), H, topk, fp8, scale);
    NC_RET;
}

int nc_smqa_attn_splitkv_bf16(void* stream, const void* q, const void* k_cache, const void* v_cache, const void* ks_cache, const void* vs_cache, const void* topk_idx, const void* page_table, void* out, void* split_o, void* split_m, void* split_l, int M, int start_pos, const void* pos_dev, int topk, int num_splits, float scale) {
    if (M <= 0 || num_splits <= 0) return 0;
    nc_launch(nc_smqa_attn_flash_kernel, dim3((unsigned)M, (unsigned)num_splits), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(q),
              static_cast<const uint8_t*>(k_cache), static_cast<const uint8_t*>(v_cache),
              static_cast<const float*>(ks_cache), static_cast<const float*>(vs_cache),
              static_cast<const int32_t*>(topk_idx), static_cast<const int32_t*>(page_table),
              static_cast<__nv_bfloat16*>(out),
              static_cast<float*>(split_o), static_cast<float*>(split_m), static_cast<float*>(split_l),
              start_pos, static_cast<const int32_t*>(pos_dev), topk, num_splits, scale);
    if (num_splits > 1) {
        nc_launch(nc_smqa_splitkv_combine_kernel, dim3((unsigned)M, 16), dim3(256), 0, NC_ST,
                  static_cast<const float*>(split_o), static_cast<const float*>(split_m),
                  static_cast<const float*>(split_l), static_cast<__nv_bfloat16*>(out), num_splits);
    }
    NC_RET;
}

int nc_argmax_f32(void* stream, const void* logits_f32, int V, void* out_idx, void* out_val) {
    if (V <= 0) return 0;
    nc_launch(nc_argmax_f32_kernel, dim3(1), dim3(1024), 0, NC_ST,
              static_cast<const float*>(logits_f32), V,
              static_cast<int32_t*>(out_idx), static_cast<float*>(out_val));
    NC_RET;
}

int nc_clamped_relu2_bf16(void* stream, const void* in, void* out, int64_t n, float clamp_scale) {
    if (n <= 0) return 0;
    nc_launch(nc_clamped_relu2_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(in), static_cast<__nv_bfloat16*>(out), n, clamp_scale);
    NC_RET;
}

int nc_route_sigmoid_bias_topk(void* stream, const void* logits, int logits_is_f32, const void* bias, void* ids_out, void* wts_out, int M, int E, int K, float routed_scale) {
    if (M <= 0) return 0;
    nc_launch(nc_route_sigmoid_bias_topk_kernel, dim3((unsigned)M), dim3(256), 0, NC_ST,
              logits, logits_is_f32, static_cast<const float*>(bias),
              static_cast<int32_t*>(ids_out), static_cast<float*>(wts_out), E, K, routed_scale);
    NC_RET;
}

int nc_moe_up_clamped_relu2_rot_in(void* stream, const void* z, const void* pick, const void* up_svh, const void* dn_suh, void* xd, int P, int N, int sk, float clamp_scale) {
    if (P <= 0 || N <= 0 || (N % 128) != 0) return 0;
    nc_launch(nc_moe_up_clamped_relu2_rot_in_kernel, dim3((unsigned)P, (unsigned)(N / 128)), dim3(32), 0, NC_ST,
              static_cast<const float*>(z), static_cast<const int32_t*>(pick),
              static_cast<const __half*>(up_svh), static_cast<const __half*>(dn_suh),
              static_cast<__half*>(xd), P, N, sk, clamp_scale);
    NC_RET;
}

int nc_exl3_dense_out_relu2_rot(void* stream, const void* z, const void* w1_svh, const void* w2_suh, void* out_xh, int rows, int N, int sk, float clamp_scale) {
    if (rows <= 0 || N <= 0 || (N % 128) != 0) return 0;
    nc_launch(nc_exl3_dense_out_relu2_rot_kernel, dim3((unsigned)rows, (unsigned)(N / 128)), dim3(32), 0, NC_ST,
              static_cast<const float*>(z), static_cast<const __half*>(w1_svh),
              static_cast<const __half*>(w2_suh), static_cast<__half*>(out_xh), rows, N, sk, clamp_scale);
    NC_RET;
}

int nc_rmsnorm_bf16(void* stream, const void* x, const void* w, void* out, int M, int D, float eps) {
    if (M <= 0) return 0;
    nc_launch(nc_rmsnorm_kernel, dim3((unsigned)M), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(w),
              static_cast<__nv_bfloat16*>(out), D, eps);
    NC_RET;
}

int nc_add_bf16(void* stream, const void* a, const void* b, void* out, int64_t n) {
    if (n <= 0) return 0;
    nc_launch(nc_add_bf16_kernel, dim3((unsigned)((n + 255) / 256)), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(a), static_cast<const __nv_bfloat16*>(b),
              static_cast<__nv_bfloat16*>(out), n);
    NC_RET;
}


int nc_mtp_concat_norm_bf16(void* stream, const void* embed_table, const void* token_ids, const void* h_in, const void* norm_e, const void* norm_h, void* out_2h, int M, int H, float eps) {
    if (M <= 0) return 0;
    nc_launch(nc_mtp_concat_norm_bf16_kernel, dim3((unsigned)M, 2), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(embed_table), static_cast<const int32_t*>(token_ids),
              static_cast<const __nv_bfloat16*>(h_in), static_cast<const __nv_bfloat16*>(norm_e),
              static_cast<const __nv_bfloat16*>(norm_h), static_cast<__nv_bfloat16*>(out_2h), H, eps);
    NC_RET;
}

int nc_mxfp4_moe_w1_relu2_bf16(void* stream, const void* x_768, const void* w1_all, const void* s1_all, const void* ids, void* out_4096, int M, int slots, float clamp_scale) {
    if (M <= 0) return 0;
    nc_launch(nc_mxfp4_moe_w1_relu2_kernel, dim3(4096 / 8, (unsigned)(M * slots)), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(x_768), static_cast<const uint8_t*>(w1_all),
              static_cast<const uint8_t*>(s1_all), static_cast<const int32_t*>(ids),
              static_cast<__nv_bfloat16*>(out_4096), slots, clamp_scale);
    NC_RET;
}

int nc_mxfp4_moe_w2_combine_bf16(void* stream, const void* h_4096, const void* w2_all, const void* s2_all, const void* ids, const void* wts, void* out_768, int M, int slots) {
    if (M <= 0) return 0;
    nc_launch(nc_mxfp4_moe_w2_combine_kernel, dim3(768 / 16, (unsigned)M), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(h_4096), static_cast<const uint8_t*>(w2_all),
              static_cast<const uint8_t*>(s2_all), static_cast<const int32_t*>(ids),
              static_cast<const float*>(wts), static_cast<__nv_bfloat16*>(out_768), slots);
    NC_RET;
}

int nc_nvfp4_gemv_f32(void* stream, const void* x, const void* w_u8, const void* scale_fp8, float scale2, void* out_f32, int M, int N, int K) {
    if (M <= 0 || N <= 0) return 0;
    nc_launch(nc_nvfp4_gemv_f32_kernel, dim3((unsigned)((N + 15) / 16), (unsigned)M), dim3(256), 0, NC_ST,
              static_cast<const __nv_bfloat16*>(x), static_cast<const uint8_t*>(w_u8),
              static_cast<const uint8_t*>(scale_fp8), scale2, static_cast<float*>(out_f32), N, K);
    NC_RET;
}

int nc_argmax_f32_batched(void* stream, const void* logits_f32, int M, int V, const void* idx_map, void* out_idx, void* out_val) {
    if (M <= 0 || V <= 0) return 0;
    nc_launch(nc_argmax_f32_batched_kernel, dim3((unsigned)M), dim3(1024), 0, NC_ST,
              static_cast<const float*>(logits_f32), V, static_cast<const int32_t*>(idx_map),
              static_cast<int32_t*>(out_idx), static_cast<float*>(out_val));
    NC_RET;
}

} // extern "C"

__global__ void __launch_bounds__(256) nc_mtp_init_step0_kernel(
    const __nv_bfloat16* __restrict__ h_last,
    __nv_bfloat16* __restrict__ mtp_h_in,
    const int32_t* __restrict__ mtp_tok,
    int32_t* __restrict__ verify_tokens,
    int H
) {
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        verify_tokens[0] = mtp_tok[0];
    }
    const int h4 = H >> 2;
    const uint2* src = reinterpret_cast<const uint2*>(h_last);
    uint2* dst = reinterpret_cast<uint2*>(mtp_h_in);
    for (int i = tid; i < h4; i += 256) {
        dst[i] = src[i];
    }
}

__global__ void __launch_bounds__(256) nc_mtp_chain_step_kernel(
    const int32_t* __restrict__ draft_id,
    int32_t* __restrict__ mtp_tok,
    int32_t* __restrict__ verify_tokens,
    int32_t* __restrict__ mtp_pos_dev,
    const __nv_bfloat16* __restrict__ mtp_h_out,
    __nv_bfloat16* __restrict__ mtp_h_in,
    int step_idx,
    int copy_h,
    int H
) {
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        const int32_t d = draft_id[0];
        verify_tokens[step_idx + 1] = d;
        if (copy_h) {
            mtp_tok[0] = d;
            mtp_pos_dev[0] += 1;
        }
    }
    if (copy_h) {
        const int h4 = H >> 2;
        const uint2* src = reinterpret_cast<const uint2*>(mtp_h_out);
        uint2* dst = reinterpret_cast<uint2*>(mtp_h_in);
        for (int i = tid; i < h4; i += 256) {
            dst[i] = src[i];
        }
    }
}

extern "C" int nc_mtp_init_step0(
    cudaStream_t stream,
    const void* h_last,
    void* mtp_h_in,
    const void* mtp_tok,
    void* verify_tokens,
    int H
) {
    nc_mtp_init_step0_kernel<<<1, 256, 0, stream>>>(
        (const __nv_bfloat16*)h_last, (__nv_bfloat16*)mtp_h_in,
        (const int32_t*)mtp_tok, (int32_t*)verify_tokens, H);
    return (int)cudaGetLastError();
}

extern "C" int nc_mtp_chain_step(
    cudaStream_t stream,
    const void* draft_id,
    void* mtp_tok,
    void* verify_tokens,
    void* mtp_pos_dev,
    const void* mtp_h_out,
    void* mtp_h_in,
    int step_idx,
    int copy_h,
    int H
) {
    nc_mtp_chain_step_kernel<<<1, 256, 0, stream>>>(
        (const int32_t*)draft_id, (int32_t*)mtp_tok, (int32_t*)verify_tokens,
        (int32_t*)mtp_pos_dev, (const __nv_bfloat16*)mtp_h_out, (__nv_bfloat16*)mtp_h_in,
        step_idx, copy_h, H);
    return (int)cudaGetLastError();
}


// =============================================================================
// Pixtral Vision Encoder Kernels (Mistral 5 / NemoChonk)
// =============================================================================

__global__ void __launch_bounds__(256) nc_vision_rope2d_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    int h_grid,
    int w_grid,
    int num_heads,
    int head_dim,
    float rope_theta
) {
    const int tok = (int)blockIdx.x;
    const int head = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int half = head_dim >> 1;
    const int quarter = half >> 1;
    if (tid >= half) return;

    const int r = tok / w_grid;
    const int c = tok % w_grid;
    float angle;
    if (tid < quarter) {
        const float exp_f = (float)(4 * tid) / (float)head_dim;
        angle = (float)r / powf(rope_theta, exp_f);
    } else {
        const int kw = tid - quarter;
        const float exp_f = (float)(4 * kw + 2) / (float)head_dim;
        angle = (float)c / powf(rope_theta, exp_f);
    }
    float sv, cv;
    sincosf(angle, &sv, &cv);

    const int64_t base = ((int64_t)tok * num_heads + head) * head_dim + 2 * tid;
    const float q0 = b2f(q[base]);
    const float q1 = b2f(q[base + 1]);
    q[base]     = f2b(q0 * cv - q1 * sv);
    q[base + 1] = f2b(q1 * cv + q0 * sv);

    const float k0 = b2f(k[base]);
    const float k1 = b2f(k[base + 1]);
    k[base]     = f2b(k0 * cv - k1 * sv);
    k[base + 1] = f2b(k1 * cv + k0 * sv);
}

// FlashAttention-2 BF16 Tensor Core kernel for Pixtral ViT bidirectional self-attention (D = 128).
// BM = 64 queries/block (4 warps x 16 rows), BN = 64 KV tile in shared memory, Q/S/P/O in registers,
// online softmax in FP32 without materializing the N x N score matrix.
__global__ void __launch_bounds__(128) nc_vision_attn_flash_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int N,
    int H,
    float scale
) {
    const int m_block = (int)blockIdx.x * 64;
    const int h = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tg = lane & 3;

    const int64_t stride = (int64_t)H * 128;
    const int m_warp = m_block + warp * 16;
    const int row0 = m_warp + gid;
    const int row1 = m_warp + gid + 8;

    // Padded stride 136 BF16 (= 68 u32 = 17 x 16B): 16B-aligned uint4 loads & 0 bank conflicts on K.
    __shared__ __align__(16) __nv_bfloat16 sh_k[64][136];
    __shared__ __align__(16) __nv_bfloat16 sh_v[64][136];

    // Load Q_warp[16, 128] once into registers (8 k-tiles of 16, 4 u32 regs each).
    uint32_t q_frag[8][4];
    const __nv_bfloat16* q_row0 = (row0 < N) ? (q + (int64_t)row0 * stride + h * 128) : nullptr;
    const __nv_bfloat16* q_row1 = (row1 < N) ? (q + (int64_t)row1 * stride + h * 128) : nullptr;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        const int col = ks * 16 + 2 * tg;
        q_frag[ks][0] = q_row0 ? *reinterpret_cast<const uint32_t*>(q_row0 + col) : 0u;
        q_frag[ks][1] = q_row1 ? *reinterpret_cast<const uint32_t*>(q_row1 + col) : 0u;
        q_frag[ks][2] = q_row0 ? *reinterpret_cast<const uint32_t*>(q_row0 + col + 8) : 0u;
        q_frag[ks][3] = q_row1 ? *reinterpret_cast<const uint32_t*>(q_row1 + col + 8) : 0u;
    }

    // Output accumulator O[16, 128] in FP32 registers (16 n-tiles of 8).
    float o_acc[16][4];
#pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.0f;
        o_acc[nt][1] = 0.0f;
        o_acc[nt][2] = 0.0f;
        o_acc[nt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f, l1 = 0.0f;

    const int c_vec = tid & 15;     // 0..15 -> 8 BF16s per uint4 (covers D = 128)
    const int r_base = tid >> 4;    // 0..7
    const __nv_bfloat16* k_head = k + h * 128 + c_vec * 8;
    const __nv_bfloat16* v_head = v + h * 128 + c_vec * 8;

    for (int j0 = 0; j0 < N; j0 += 64) {
        // Coalesced uint4 load of K[64, 128] and V[64, 128] into shared memory.
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int r = r_base + it * 8;
            const int kj = j0 + r;
            if (kj < N) {
                *reinterpret_cast<uint4*>(&sh_k[r][c_vec * 8]) =
                    *reinterpret_cast<const uint4*>(k_head + (int64_t)kj * stride);
                *reinterpret_cast<uint4*>(&sh_v[r][c_vec * 8]) =
                    *reinterpret_cast<const uint4*>(v_head + (int64_t)kj * stride);
            } else {
                *reinterpret_cast<uint4*>(&sh_k[r][c_vec * 8]) = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(&sh_v[r][c_vec * 8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        // 1. S[16, 64] = Q_warp[16, 128] @ K_tile[64, 128]^T via mma.sync.m16n8k16
        float s_acc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int col = ks * 16 + 2 * tg;
            const uint32_t a0 = q_frag[ks][0];
            const uint32_t a1 = q_frag[ks][1];
            const uint32_t a2 = q_frag[ks][2];
            const uint32_t a3 = q_frag[ks][3];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int k_row = nt * 8 + gid;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh_k[k_row][col]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh_k[k_row][col + 8]);
                nc_mma_bf16(s_acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }

        // 2. Online softmax in FP32 registers (reduce across the 4 lanes in the same gid group).
        float tmax0 = -FLT_MAX;
        float tmax1 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            const int j_c0 = j0 + nt * 8 + 2 * tg;
            const int j_c1 = j_c0 + 1;
            s_acc[nt][0] = (j_c0 < N) ? (s_acc[nt][0] * scale) : -FLT_MAX;
            s_acc[nt][1] = (j_c1 < N) ? (s_acc[nt][1] * scale) : -FLT_MAX;
            s_acc[nt][2] = (j_c0 < N) ? (s_acc[nt][2] * scale) : -FLT_MAX;
            s_acc[nt][3] = (j_c1 < N) ? (s_acc[nt][3] * scale) : -FLT_MAX;
            tmax0 = fmaxf(tmax0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            tmax1 = fmaxf(tmax1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 1));
        tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffffu, tmax0, 2));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 1));
        tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffffu, tmax1, 2));

        const float m0_new = fmaxf(m0, tmax0);
        const float m1_new = fmaxf(m1, tmax1);
        const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : expf(m0 - m0_new);
        const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : expf(m1 - m1_new);
        m0 = m0_new;
        m1 = m1_new;

#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha0;
            o_acc[nt][1] *= alpha0;
            o_acc[nt][2] *= alpha1;
            o_acc[nt][3] *= alpha1;
        }

        float l0_tile = 0.0f;
        float l1_tile = 0.0f;
        uint32_t p_frag[4][4];
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int nt0 = ks * 2;
            const int nt1 = nt0 + 1;
            const int j00 = j0 + nt0 * 8 + 2 * tg;
            const int j01 = j00 + 1;
            const int j10 = j0 + nt1 * 8 + 2 * tg;
            const int j11 = j10 + 1;
            const float p00 = (j00 < N) ? expf(s_acc[nt0][0] - m0) : 0.0f;
            const float p01 = (j01 < N) ? expf(s_acc[nt0][1] - m0) : 0.0f;
            const float p02 = (j00 < N) ? expf(s_acc[nt0][2] - m1) : 0.0f;
            const float p03 = (j01 < N) ? expf(s_acc[nt0][3] - m1) : 0.0f;
            const float p10 = (j10 < N) ? expf(s_acc[nt1][0] - m0) : 0.0f;
            const float p11 = (j11 < N) ? expf(s_acc[nt1][1] - m0) : 0.0f;
            const float p12 = (j10 < N) ? expf(s_acc[nt1][2] - m1) : 0.0f;
            const float p13 = (j11 < N) ? expf(s_acc[nt1][3] - m1) : 0.0f;
            l0_tile += (p00 + p01) + (p10 + p11);
            l1_tile += (p02 + p03) + (p12 + p13);

            const __nv_bfloat162 ba0 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 ba1 = __floats2bfloat162_rn(p02, p03);
            const __nv_bfloat162 ba2 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 ba3 = __floats2bfloat162_rn(p12, p13);
            p_frag[ks][0] = *reinterpret_cast<const uint32_t*>(&ba0);
            p_frag[ks][1] = *reinterpret_cast<const uint32_t*>(&ba1);
            p_frag[ks][2] = *reinterpret_cast<const uint32_t*>(&ba2);
            p_frag[ks][3] = *reinterpret_cast<const uint32_t*>(&ba3);
        }
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 1);
        l0_tile += __shfl_xor_sync(0xffffffffu, l0_tile, 2);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 1);
        l1_tile += __shfl_xor_sync(0xffffffffu, l1_tile, 2);
        l0 = l0 * alpha0 + l0_tile;
        l1 = l1 * alpha1 + l1_tile;

        // 3. O[16, 128] += P[16, 64] @ V_tile[64, 128] via mma.sync.m16n8k16
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = ks * 16;
            const uint32_t a0 = p_frag[ks][0];
            const uint32_t a1 = p_frag[ks][1];
            const uint32_t a2 = p_frag[ks][2];
            const uint32_t a3 = p_frag[ks][3];
#pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int d_col = nt * 8 + gid;
                const uint32_t v00 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&sh_v[k_off + 2 * tg][d_col]));
                const uint32_t v01 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&sh_v[k_off + 2 * tg + 1][d_col]));
                const uint32_t b0 = v00 | (v01 << 16);
                const uint32_t v10 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&sh_v[k_off + 8 + 2 * tg][d_col]));
                const uint32_t v11 = (uint32_t)(*reinterpret_cast<const uint16_t*>(&sh_v[k_off + 8 + 2 * tg + 1][d_col]));
                const uint32_t b1 = v10 | (v11 << 16);
                nc_mma_bf16(o_acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize by l_sum and store BF16 output.
    const float inv0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (row0 < N) {
        __nv_bfloat16* out0 = out + (int64_t)row0 * stride + h * 128;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int c = nt * 8 + 2 * tg;
            const __nv_bfloat162 bv = __floats2bfloat162_rn(o_acc[nt][0] * inv0, o_acc[nt][1] * inv0);
            *reinterpret_cast<uint32_t*>(&out0[c]) = *reinterpret_cast<const uint32_t*>(&bv);
        }
    }
    if (row1 < N) {
        __nv_bfloat16* out1 = out + (int64_t)row1 * stride + h * 128;
#pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            const int c = nt * 8 + 2 * tg;
            const __nv_bfloat162 bv = __floats2bfloat162_rn(o_acc[nt][2] * inv1, o_acc[nt][3] * inv1);
            *reinterpret_cast<uint32_t*>(&out1[c]) = *reinterpret_cast<const uint32_t*>(&bv);
        }
    }
}

__global__ void nc_vision_swiglu_kernel(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int64_t n
) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = b2f(gate[i]);
    const float silu = g / (1.0f + expf(-g));
    out[i] = f2b(silu * b2f(up[i]));
}

__global__ void nc_vision_patch_merge_kernel(
    const __nv_bfloat16* __restrict__ inp,
    __nv_bfloat16* __restrict__ out,
    int h_grid,
    int w_grid,
    int d
) {
    const int mh = h_grid >> 1;
    const int mw = w_grid >> 1;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)mh * mw * d * 4;
    if (idx >= total) return;

    const int feat = (int)(idx % (d * 4));
    const int blk = (int)(idx / (d * 4));
    const int bh = blk / mw;
    const int bw = blk % mw;
    const int c = feat >> 2;
    const int sub = feat & 3;
    const int dy = sub >> 1;
    const int dx = sub & 1;

    const int r = bh * 2 + dy;
    const int col = bw * 2 + dx;
    out[idx] = inp[(int64_t)(r * w_grid + col) * d + c];
}

__global__ void nc_vision_gelu_tanh_kernel(__nv_bfloat16* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = b2f(x[i]);
    constexpr float K = 0.7978845608028654f;
    const float t = tanhf(K * (v + 0.044715f * v * v * v));
    x[i] = f2b(0.5f * v * (1.0f + t));
}

__global__ void nc_add_residual_kernel(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f2b(b2f(dst[i]) + b2f(src[i]));
}

extern "C" int nc_vision_rope2d_bf16(void* stream, void* q, void* k, int h_grid, int w_grid, int num_heads, int head_dim, float rope_theta) {
    const int n = h_grid * w_grid;
    if (n <= 0) return 0;
    nc_vision_rope2d_kernel<<<dim3((unsigned)n, (unsigned)num_heads), dim3((unsigned)(head_dim / 2)), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(q), static_cast<__nv_bfloat16*>(k),
        h_grid, w_grid, num_heads, head_dim, rope_theta);
    return (int)cudaGetLastError();
}

extern "C" int nc_vision_attn_bf16(void* stream, const void* q, const void* k, const void* v, void* out, int N, int H, float scale) {
    if (N <= 0) return 0;
    const unsigned grid_m = (unsigned)((N + 63) / 64);
    nc_vision_attn_flash_kernel<<<dim3(grid_m, (unsigned)H), dim3(128), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(q), static_cast<const __nv_bfloat16*>(k),
        static_cast<const __nv_bfloat16*>(v), static_cast<__nv_bfloat16*>(out),
        N, H, scale);
    return (int)cudaGetLastError();
}

extern "C" int nc_vision_swiglu_bf16(void* stream, const void* gate, const void* up, void* out, int64_t n) {
    if (n <= 0) return 0;
    nc_vision_swiglu_kernel<<<dim3((unsigned)((n + 255) / 256)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(gate), static_cast<const __nv_bfloat16*>(up),
        static_cast<__nv_bfloat16*>(out), n);
    return (int)cudaGetLastError();
}

extern "C" int nc_vision_patch_merge_bf16(void* stream, const void* inp, void* out, int h_grid, int w_grid, int d) {
    const int64_t total = (int64_t)(h_grid >> 1) * (w_grid >> 1) * d * 4;
    if (total <= 0) return 0;
    nc_vision_patch_merge_kernel<<<dim3((unsigned)((total + 255) / 256)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16*>(inp), static_cast<__nv_bfloat16*>(out),
        h_grid, w_grid, d);
    return (int)cudaGetLastError();
}

extern "C" int nc_vision_gelu_tanh_bf16(void* stream, void* x, int64_t n) {
    if (n <= 0) return 0;
    nc_vision_gelu_tanh_kernel<<<dim3((unsigned)((n + 255) / 256)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(x), n);
    return (int)cudaGetLastError();
}

extern "C" int nc_add_residual_bf16(void* stream, void* dst, const void* src, int64_t n) {
    if (n <= 0) return 0;
    nc_add_residual_kernel<<<dim3((unsigned)((n + 255) / 256)), dim3(256), 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16*>(dst), static_cast<const __nv_bfloat16*>(src), n);
    return (int)cudaGetLastError();
}


// Pack MTP round outputs (verify_tokens[0..m], verify_ids[0..m], verify_vals[0..m]) into a single
// 16-word buffer inside the CUDA graph so decode_session_mtp performs 1 D2H transfer instead of 3.
__global__ void nc_mtp_pack_round_out_kernel(
    const int32_t* __restrict__ tokens,
    const int32_t* __restrict__ verify_ids,
    const float* __restrict__ verify_vals,
    int32_t* __restrict__ pack_out,
    int verify_m
) {
    const int i = (int)threadIdx.x;
    if (i < verify_m) {
        pack_out[i] = tokens[i];
        pack_out[5 + i] = verify_ids[i];
        pack_out[10 + i] = __float_as_int(verify_vals[i]);
    }
}

extern "C" int nc_mtp_pack_round_out(
    void* stream,
    const void* tokens,
    const void* verify_ids,
    const void* verify_vals,
    void* pack_out,
    int verify_m
) {
    if (verify_m <= 0 || verify_m > 5) return 0;
    nc_launch(nc_mtp_pack_round_out_kernel, dim3(1), dim3(16), 0, NC_ST,
        static_cast<const int32_t*>(tokens),
        static_cast<const int32_t*>(verify_ids),
        static_cast<const float*>(verify_vals),
        static_cast<int32_t*>(pack_out),
        verify_m);
    NC_RET;
}

// GPU batched temperature + top-p nucleus sampler (1 block of 256 threads per row, 0 CPU logits download).
// When temp <= 0.0f, performs exact argmax (lowest index on tie).
__global__ void __launch_bounds__(256) nc_sample_topp_f32_batched_kernel(
    const float* __restrict__ logits,
    int V,
    const float* __restrict__ temps,
    const float* __restrict__ top_ps,
    const uint64_t* __restrict__ seeds,
    int32_t* __restrict__ out_ids
) {
    const int m = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* row = logits + (int64_t)m * V;
    const float temp = temps[m];
    const float top_p = top_ps[m];

    __shared__ float sh_f[8];
    __shared__ int32_t sh_i[8];

    // Pass 1: find max logit (and argmax index)
    float local_max = -FLT_MAX;
    int32_t local_idx = 0;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v > local_max || (v == local_max && i < local_idx)) {
            local_max = v;
            local_idx = i;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, local_max, o);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, local_idx, o);
        if (ov > local_max || (ov == local_max && oi < local_idx)) {
            local_max = ov;
            local_idx = oi;
        }
    }
    if (lane == 0) {
        sh_f[warp] = local_max;
        sh_i[warp] = local_idx;
    }
    __syncthreads();
    if (tid == 0) {
        float bm = sh_f[0];
        int32_t bi = sh_i[0];
        for (int w = 1; w < 8; ++w) {
            if (sh_f[w] > bm || (sh_f[w] == bm && sh_i[w] < bi)) {
                bm = sh_f[w];
                bi = sh_i[w];
            }
        }
        sh_f[0] = bm;
        sh_i[0] = bi;
    }
    __syncthreads();

    if (temp <= 0.0f) {
        if (tid == 0) out_ids[m] = sh_i[0];
        return;
    }

    const float max_l = sh_f[0];
    const float inv_t = 1.0f / fmaxf(temp, 1e-5f);
    const float cutoff_l = max_l - 18.0f * fmaxf(temp, 1e-5f);

    // Pass 2: sum_exp
    float s_exp = 0.0f;
    for (int i = tid; i < V; i += 256) {
        const float v = row[i];
        if (v >= cutoff_l) s_exp += __expf((v - max_l) * inv_t);
    }
    s_exp = warp_sum(s_exp);
    if (lane == 0) sh_f[warp] = s_exp;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sh_f[w];
        sh_f[0] = fmaxf(tot, 1e-20f);
    }
    __syncthreads();
    const float inv_sum = 1.0f / sh_f[0];

    // Pass 3: bisection for top-p nucleus threshold (if top_p < 0.9999f)
    float p_thresh = 0.0f;
    float nuc_sum = 1.0f;
    if (top_p > 0.0f && top_p < 0.9999f) {
        float lo = 0.0f;
        float hi = inv_sum; // max_prob = exp(0) / sum_exp = inv_sum
        for (int it = 0; it < 12; ++it) {
            const float mid = 0.5f * (lo + hi);
            float mass = 0.0f;
            for (int i = tid; i < V; i += 256) {
                const float v = row[i];
                if (v >= cutoff_l) {
                    const float p = __expf((v - max_l) * inv_t) * inv_sum;
                    if (p >= mid) mass += p;
                }
            }
            mass = warp_sum(mass);
            if (lane == 0) sh_f[warp] = mass;
            __syncthreads();
            if (tid == 0) {
                float tot = 0.0f;
                for (int w = 0; w < 8; ++w) tot += sh_f[w];
                sh_f[0] = tot;
            }
            __syncthreads();
            if (sh_f[0] >= top_p) {
                lo = mid;
                nuc_sum = sh_f[0];
            } else {
                hi = mid;
            }
        }
        p_thresh = lo;
    }

    // Pass 4: draw uniform u in [0, nuc_sum) from SplitMix64(seeds[m]) and select token
    uint64_t z = seeds[m] + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    const float u = ((float)(z >> 40) * (1.0f / 16777216.0f)) * fmaxf(nuc_sum, 1e-12f);

    // Block-level scan across V in 256-wide chunks to find the exact CDF crossing
    __shared__ float sh_warp_sum[8];
    __shared__ int32_t sh_chosen;
    if (tid == 0) sh_chosen = -1;
    __syncthreads();

    float running = 0.0f;
    for (int base = 0; base < V; base += 256) {
        if (sh_chosen >= 0) break;
        const int i = base + tid;
        float p = 0.0f;
        if (i < V) {
            const float v = row[i];
            if (v >= cutoff_l) {
                const float pi = __expf((v - max_l) * inv_t) * inv_sum;
                if (pi >= p_thresh) p = pi;
            }
        }
        // Inclusive warp scan
        float w_val = p;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const float up = __shfl_up_sync(0xffffffffu, w_val, o);
            if (lane >= o) w_val += up;
        }
        if (lane == 31) sh_warp_sum[warp] = w_val;
        __syncthreads();

        float warp_base = running;
        float chunk_tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) warp_base += sh_warp_sum[w];
            chunk_tot += sh_warp_sum[w];
        }
        const float cdf_hi = warp_base + w_val;
        const float cdf_lo = cdf_hi - p;
        if (p > 0.0f && u >= cdf_lo && u < cdf_hi) {
            atomicCAS(&sh_chosen, -1, i);
        }
        running += chunk_tot;
        __syncthreads();
    }
    if (tid == 0) {
        out_ids[m] = (sh_chosen >= 0) ? sh_chosen : sh_i[0];
    }
}

extern "C" int nc_sample_topp_f32_batched(
    void* stream,
    const void* logits,
    int M,
    int V,
    const void* temps,
    const void* top_ps,
    const void* seeds,
    void* out_ids
) {
    if (M <= 0 || V <= 0) return 0;
    nc_launch(nc_sample_topp_f32_batched_kernel, dim3((unsigned)M), dim3(256), 0, NC_ST,
        static_cast<const float*>(logits), V,
        static_cast<const float*>(temps),
        static_cast<const float*>(top_ps),
        static_cast<const uint64_t*>(seeds),
        static_cast<int32_t*>(out_ids));
    NC_RET;
}


// DFlash2 block_readout tap capture: reduces Wide Residual R [M, S, H] into out_taps [M, num_taps, H] at slot tap_slot.
// mode 0 = "block_readout" (exact sigmoid(read_logit[s]) weighted sum, without final RMSNorm)
// mode 1 = "mean" (1/S mean across streams)
// mode 2 = "stream0" (stream 0 copy)
__global__ void __launch_bounds__(256) nc_wide_readout_tap_kernel(
    const __nv_bfloat16* __restrict__ R,
    const __nv_bfloat16* __restrict__ read_logit,
    __nv_bfloat16* __restrict__ out_taps,
    int M, int S, int H, int num_taps, int tap_slot, int mode
) {
    __shared__ float sh_fac[8];
    if (threadIdx.x < S) {
        if (mode == 0) {
            sh_fac[threadIdx.x] = b2f(f2b(nc_sigmoid(b2f(read_logit[threadIdx.x]))));
        } else if (mode == 1) {
            sh_fac[threadIdx.x] = 1.0f / (float)S;
        } else {
            sh_fac[threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    const int m = (int)blockIdx.x;
    const int h = (int)blockIdx.y * 256 + (int)threadIdx.x;
    if (m >= M || h >= H) return;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        acc += sh_fac[s] * b2f(R[((int64_t)m * S + s) * H + h]);
    }
    out_taps[((int64_t)m * num_taps + tap_slot) * H + h] = f2b(acc);
}

extern "C" int nc_wide_readout_tap_bf16(
    void* stream,
    const void* R,
    const void* read_logit,
    void* out_taps,
    int M, int S, int H, int num_taps, int tap_slot, int mode
) {
    if (M <= 0 || H <= 0) return 0;
    nc_launch(nc_wide_readout_tap_kernel, dim3((unsigned)M, (unsigned)((H + 255) / 256)), dim3(256), 0, NC_ST,
        static_cast<const __nv_bfloat16*>(R),
        static_cast<const __nv_bfloat16*>(read_logit),
        static_cast<__nv_bfloat16*>(out_taps),
        M, S, H, num_taps, tap_slot, mode);
    NC_RET;
}


// ============================================================================
// Canonical stochastic sampler: ONE law for every stochastic path (batched decode,
// DFlash2 rejection sampling), entirely on the GPU, deterministic for a given seed.
//
// Law for a row x[0..V) with (T, top_k, top_p, min_p), T > 0 (T <= 0: argmax, first index):
//   z_i = (x_i - max x) / T over finite x_i; every filter keeps { i : x_i >= t } (ties kept):
//   top_k (0 < k < V): t_k = the k-th largest x;
//   top_p (0 < p < 1): t_p = the largest t >= t_k with  sum_{x_i >= t} e^z_i >= p * sum_{x_i >= t_k} e^z_i
//                      (nucleus of the top-k-renormalised distribution);
//   min_p (> 0):       t_m = max x + T ln(min_p)  (p_i >= min_p * p_max);
//   kept = { x_i >= max(t_k, t_p, t_m) },  P(i) = e^z_i / S,  S = sum_kept e^z_i.
// No implicit top-k cap. Draws: Gumbel-max over kept (argmax z_i - ln E_i, E_i ~ Exp(1) from a
// counter-based hash of (seed, stream, i)), so a draw is one parallel pass, no sort, no scan.
// ============================================================================
namespace ncs {
constexpr int CT = 1024;
constexpr int NW = CT / 32;

__device__ __forceinline__ unsigned f2key(float x) {
    const unsigned u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ unsigned long long mix64(unsigned long long z) {
    z += 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
__device__ __forceinline__ unsigned hash32(unsigned long long seed, unsigned long long stream, unsigned idx) {
    return (unsigned)(mix64(seed ^ mix64((stream << 32) ^ (unsigned long long)idx ^ 0x5851f42d4c957f2dULL)) >> 32);
}
// u in (0, 1)
__device__ __forceinline__ float unif(unsigned long long seed, unsigned long long stream, unsigned idx) {
    return ((float)(hash32(seed, stream, idx) >> 8) + 0.5f) * (1.0f / 16777216.0f);
}
// E ~ Exp(1) = -ln u, accurate at both ends (32-bit u)
__device__ __forceinline__ float exp1(unsigned long long seed, unsigned long long stream, unsigned idx) {
    const unsigned r = hash32(seed, stream, idx);
    if (r < 0x80000000u) return -logf(((float)r + 0.5f) * 2.3283064365386963e-10f);
    const float v = ((float)(0xffffffffu - r) + 0.5f) * 2.3283064365386963e-10f;
    return -log1pf(-v);
}

__device__ __forceinline__ float block_max(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    if (w == 0) {
        float x = (l < NW) ? red[l] : -INFINITY;
        for (int o = 16; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o));
        if (l == 0) red[0] = x;
    }
    __syncthreads();
    return red[0];
}
// deterministic: fixed shuffle tree, then warp sums added in warp order
__device__ __forceinline__ float block_sum(float v, float* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        float x = 0.0f;
        for (int i = 0; i < NW; ++i) x += red[i];
        red[0] = x;
    }
    __syncthreads();
    return red[0];
}
__device__ __forceinline__ unsigned block_count(unsigned v, unsigned* red) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) red[w] = v;
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned x = 0;
        for (int i = 0; i < NW; ++i) x += red[i];
        red[0] = x;
    }
    __syncthreads();
    return red[0];
}
// (value, index) argmax, ties to the smaller index
__device__ __forceinline__ void block_argmax(float& v, int& idx, float* redv, int* redi) {
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, v, o);
        const int oi = __shfl_xor_sync(0xffffffffu, idx, o);
        if (ov > v || (ov == v && (unsigned)oi < (unsigned)idx)) { v = ov; idx = oi; }
    }
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31;
    __syncthreads();
    if (l == 0) { redv[w] = v; redi[w] = idx; }
    __syncthreads();
    if (w == 0) {
        float x = (l < NW) ? redv[l] : -INFINITY;
        int xi = (l < NW) ? redi[l] : -1;
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, x, o);
            const int oi = __shfl_xor_sync(0xffffffffu, xi, o);
            if (ov > x || (ov == x && (unsigned)oi < (unsigned)xi)) { x = ov; xi = oi; }
        }
        if (l == 0) { redv[0] = x; redi[0] = xi; }
    }
    __syncthreads();
    v = redv[0];
    idx = redi[0];
}

struct Stats { float mx; unsigned thr; float lnS; float T; };

// Row statistics of the canonical law (block of CT threads, every thread gets the result).
__device__ Stats row_stats(const float* __restrict__ x, int V, float T, int top_k, float top_p, float min_p,
                           float* red, unsigned* redu) {
    Stats st;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < V; i += CT) {
        const float v = x[i];
        if (isfinite(v)) mx = fmaxf(mx, v);
    }
    mx = block_max(mx, red);
    st.mx = mx;
    st.T = T;
    st.lnS = 0.0f;
    if (!(T > 0.0f) || !isfinite(mx)) { st.thr = isfinite(mx) ? f2key(mx) : 0u; return st; }
    const float inv_t = 1.0f / T;
    const unsigned kmax = f2key(mx);
    unsigned thr_k = 0u;
    if (top_k > 0 && top_k < V) {
        unsigned lo = 0u, hi = kmax;        // largest t with count(key >= t) >= top_k
        while (lo < hi) {
            const unsigned mid = lo + (unsigned)(((unsigned long long)hi - lo + 1ULL) >> 1);
            unsigned c = 0;
            for (int i = threadIdx.x; i < V; i += CT) {
                const float v = x[i];
                c += (isfinite(v) && f2key(v) >= mid) ? 1u : 0u;
            }
            c = block_count(c, redu);
            if (c >= (unsigned)top_k) lo = mid; else hi = mid - 1u;
        }
        thr_k = lo;
    }
    unsigned thr_p = thr_k;
    if (top_p > 0.0f && top_p < 1.0f) {
        float zk = 0.0f;
        for (int i = threadIdx.x; i < V; i += CT) {
            const float v = x[i];
            if (isfinite(v) && f2key(v) >= thr_k) zk += __expf((v - mx) * inv_t);
        }
        zk = block_sum(zk, red);
        const float target = top_p * zk;
        unsigned lo = thr_k, hi = kmax;     // largest t >= thr_k with mass(key >= t) >= target
        while (lo < hi) {
            const unsigned mid = lo + (unsigned)(((unsigned long long)hi - lo + 1ULL) >> 1);
            float m = 0.0f;
            for (int i = threadIdx.x; i < V; i += CT) {
                const float v = x[i];
                if (isfinite(v) && f2key(v) >= mid) m += __expf((v - mx) * inv_t);
            }
            m = block_sum(m, red);
            if (m >= target) lo = mid; else hi = mid - 1u;
        }
        thr_p = lo;
    }
    unsigned thr = thr_k > thr_p ? thr_k : thr_p;
    if (min_p > 0.0f) {
        const unsigned tm = (min_p >= 1.0f) ? kmax : f2key(mx + T * logf(min_p));
        if (tm > thr) thr = tm;
    }
    float S = 0.0f;
    for (int i = threadIdx.x; i < V; i += CT) {
        const float v = x[i];
        if (isfinite(v) && f2key(v) >= thr) S += __expf((v - mx) * inv_t);
    }
    S = block_sum(S, red);
    st.thr = thr;
    st.lnS = logf(S);
    return st;
}

// log P(i) under the canonical law, -inf when filtered out
__device__ __forceinline__ float log_p(float v, const Stats& st) {
    if (!isfinite(v) || f2key(v) < st.thr) return -INFINITY;
    return (v - st.mx) / st.T - st.lnS;
}

// One draw from P (ncand == 0) or from the rejection residual max(P - q, 0) over the sorted
// candidate list (cid ascending, cq their draft probabilities). Returns -1 if the residual is empty.
__device__ int gumbel_draw(const float* __restrict__ x, int V, const Stats& st, unsigned long long seed,
                           unsigned long long stream, const int* cid, const float* cq, int ncand,
                           float* redv, int* redi) {
    if (!(st.T > 0.0f)) {
        // argmax, first index
        float best = -INFINITY; int bi = 0x7fffffff;
        for (int i = threadIdx.x; i < V; i += CT) {
            const float v = x[i];
            if (isfinite(v) && (v > best)) { best = v; bi = i; }
        }
        block_argmax(best, bi, redv, redi);
        return bi == 0x7fffffff ? 0 : bi;
    }
    float best = -INFINITY; int bi = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += CT) {
        float lp = log_p(x[i], st);
        if (lp == -INFINITY) continue;
        if (ncand > 0) {
            int lo = 0, hi = ncand - 1, at = -1;
            while (lo <= hi) {
                const int mid = (lo + hi) >> 1;
                if (cid[mid] == i) { at = mid; break; }
                if (cid[mid] < i) lo = mid + 1; else hi = mid - 1;
            }
            if (at >= 0) {
                const float r = __expf(lp) - cq[at];
                if (!(r > 0.0f)) continue;
                lp = logf(r);
            }
        }
        const float g = lp - logf(exp1(seed, stream, (unsigned)i));
        if (g > best) { best = g; bi = i; }
    }
    block_argmax(best, bi, redv, redi);
    return (best == -INFINITY) ? -1 : bi;
}
}  // namespace ncs

// Batched decode draw, one block a row, per-row (T, top_k, top_p, min_p, seed).
__global__ void __launch_bounds__(1024) nc_canon_sample_rows_kernel(
    const float* __restrict__ logits, int V, const float* __restrict__ temps, const float* __restrict__ top_ps,
    const int* __restrict__ top_ks, const float* __restrict__ min_ps, const unsigned long long* __restrict__ seeds,
    int* __restrict__ out_ids) {
    __shared__ float red[32];
    __shared__ unsigned redu[32];
    __shared__ int redi[32];
    const int row = blockIdx.x;
    const float* x = logits + (size_t)row * V;
    const ncs::Stats st = ncs::row_stats(x, V, temps[row], top_ks[row], top_ps[row], min_ps[row], red, redu);
    int tok = ncs::gumbel_draw(x, V, st, seeds[row], 0x5A3D1ULL, nullptr, nullptr, 0, red, redi);
    if (threadIdx.x == 0) out_ids[row] = tok < 0 ? 0 : tok;
}

// Per-row statistics for speculative verification (rows = verify_m), one law for all rows.
__global__ void __launch_bounds__(1024) nc_spec_row_stats_kernel(
    const float* __restrict__ logits, int V, float T, int top_k, float top_p, float min_p, float4* __restrict__ out) {
    __shared__ float red[32];
    __shared__ unsigned redu[32];
    const int row = blockIdx.x;
    const ncs::Stats st = ncs::row_stats(logits + (size_t)row * V, V, T, top_k, top_p, min_p, red, redu);
    if (threadIdx.x == 0) out[row] = make_float4(st.mx, __uint_as_float(st.thr), st.lnS, st.T);
}

// Speculative acceptance on the GPU. greedy: longest prefix with draft[j] == argmax_ids[j], bonus =
// argmax_ids[acc]. Stochastic (lossless): accept draft j with prob min(1, P_j(d)/q_j(d)); at the first
// rejection draw from max(P_j - q_j, 0), else the bonus from P_steps. Packs, for one small D2H:
// out[0] = accepted, out[1] = committed token after the accepted drafts, out[2] = its logit (bits),
// out[3 + j] = draft[j], out[3 + steps + j] = logit of draft[j] (bits), j < steps.
__global__ void __launch_bounds__(1024) nc_spec_accept_kernel(
    const float* __restrict__ logits, int V, int steps, const int* __restrict__ draft,
    const int* __restrict__ cand_ids, const float* __restrict__ q_probs, int K, const float4* __restrict__ stats,
    unsigned long long seed, int greedy, const int* __restrict__ argmax_ids, const float* __restrict__ argmax_vals,
    int* __restrict__ out) {
    __shared__ float redv[32];
    __shared__ int redi[32];
    __shared__ int s_cid[64];
    __shared__ float s_cq[64];
    __shared__ int s_acc, s_ncand;
    const int tid = threadIdx.x;
    if (tid < steps) {
        const int d = draft[tid];
        out[3 + tid] = d;
        out[3 + steps + tid] = __float_as_int(logits[(size_t)tid * V + d]);
    }
    if (greedy) {
        if (tid == 0) {
            int acc = 0;
            while (acc < steps && draft[acc] == argmax_ids[acc]) ++acc;
            out[0] = acc;
            out[1] = argmax_ids[acc];
            out[2] = __float_as_int(argmax_vals[acc]);
        }
        return;
    }
    if (tid == 0) {
        int acc = 0;
        for (; acc < steps; ++acc) {
            const float4 s4 = stats[acc];
            const ncs::Stats st{s4.x, __float_as_uint(s4.y), s4.z, s4.w};
            const int d = draft[acc];
            const float p = __expf(ncs::log_p(logits[(size_t)acc * V + d], st));
            float q = 0.0f;
            for (int c = 0; c < K; ++c)
                if (cand_ids[acc * K + c] == d) q += q_probs[acc * K + c];
            const float u = ncs::unif(seed, 0xACCE97ULL, (unsigned)acc);
            if (!(u * q < p)) break;      // accept iff u < p / q
        }
        s_acc = acc;
        int n = 0;
        if (acc < steps) {
            for (int c = 0; c < K && c < 64; ++c) {
                const int id = cand_ids[acc * K + c];
                const float qv = q_probs[acc * K + c];
                int at = -1;
                for (int t = 0; t < n; ++t) if (s_cid[t] == id) { at = t; break; }
                if (at >= 0) { s_cq[at] += qv; continue; }
                int pos = n++;
                while (pos > 0 && s_cid[pos - 1] > id) { s_cid[pos] = s_cid[pos - 1]; s_cq[pos] = s_cq[pos - 1]; --pos; }
                s_cid[pos] = id; s_cq[pos] = qv;
            }
        }
        s_ncand = n;
    }
    __syncthreads();
    const int row = s_acc;
    const float4 s4 = stats[row];
    const ncs::Stats st{s4.x, __float_as_uint(s4.y), s4.z, s4.w};
    const float* x = logits + (size_t)row * V;
    int tok = ncs::gumbel_draw(x, V, st, seed, 0xB0005ULL + (unsigned long long)row, s_cid, s_cq, s_ncand, redv, redi);
    if (tok < 0)   // residual numerically empty (P == q): draw from P
        tok = ncs::gumbel_draw(x, V, st, seed, 0xB0105ULL + (unsigned long long)row, nullptr, nullptr, 0, redv, redi);
    if (tid == 0) {
        if (tok < 0) tok = 0;
        out[0] = row;
        out[1] = tok;
        out[2] = __float_as_int(x[tok]);
    }
}

extern "C" int nc_canon_sample_rows(void* stream, const void* logits, int rows, int V, const void* temps,
                                    const void* top_ps, const void* top_ks, const void* min_ps, const void* seeds,
                                    void* out_ids) {
    if (rows <= 0) return 0;
    nc_launch(nc_canon_sample_rows_kernel, dim3((unsigned)rows), dim3(1024), 0, NC_ST,
              static_cast<const float*>(logits), V, static_cast<const float*>(temps),
              static_cast<const float*>(top_ps), static_cast<const int*>(top_ks), static_cast<const float*>(min_ps),
              static_cast<const unsigned long long*>(seeds), static_cast<int*>(out_ids));
    NC_RET;
}

extern "C" int nc_spec_accept(void* stream, const void* logits, int V, int steps, const void* draft,
                              const void* cand_ids, const void* q_probs, int K, void* stats, float T, int top_k,
                              float top_p, float min_p, unsigned long long seed, int greedy, const void* argmax_ids,
                              const void* argmax_vals, void* out) {
    if (steps < 0 || K > 64) return 1;
    if (!greedy) {
        nc_launch(nc_spec_row_stats_kernel, dim3((unsigned)(steps + 1)), dim3(1024), 0, NC_ST,
                  static_cast<const float*>(logits), V, T, top_k, top_p, min_p, static_cast<float4*>(stats));
    }
    nc_launch(nc_spec_accept_kernel, dim3(1), dim3(1024), 0, NC_ST,
              static_cast<const float*>(logits), V, steps, static_cast<const int*>(draft),
              static_cast<const int*>(cand_ids), static_cast<const float*>(q_probs), K,
              static_cast<const float4*>(stats), seed, greedy, static_cast<const int*>(argmax_ids),
              static_cast<const float*>(argmax_vals), static_cast<int*>(out));
    NC_RET;
}
