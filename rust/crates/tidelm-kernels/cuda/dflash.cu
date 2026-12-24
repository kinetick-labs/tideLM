// GLM-5.3-Flash's DFlash2 drafter: taps, norms + rope, the two-tap convs, SwiGLU, ring and block
// attention, the selector's top-16, and the small combiner kernels the drafter's layers need.
//
// Ported from kinetick-labs/TensorFold's zig/kernels/cuda/glm_dflash.cu (ours, itself after
// z-lab/dflash, MIT), kernel by kernel and signature by signature, so the two files can be read
// side by side. What changed here: the symbols carry a glm_df_ prefix (one shared library), the
// comments name our buffers, and the linears the drafter owns (qkv, o, gate/up, down, the selector
// projections, the head) are NOT here -- they go through this crate's bf16 GEMM, since the drafter
// is served in bf16 (2.2 GB) rather than TensorFold's 4-bit staging.
//
// Constants are the checkpoint's (models/glm53-dflash2/config.json): hidden 4096, 32 q heads, 8 kv
// heads, head_dim 128, block 8, conv kernel 2 over groups of 16 channels, sliding window 2048.
//
// The ring: one layer's K then V, [WIN][KVW] bf16 each, layers one after another, per row.
#include <cuda_bf16.h>
#include <stdint.h>

namespace {

constexpr int D = 4096;
constexpr int HD = 128;
constexpr int KVH = 8;
constexpr int QH = 32;
constexpr int KVW = KVH * HD;  // 1024
constexpr int WIN = 2048;      // the sliding window (and the ring's slots)
constexpr int BLOCK = 8;       // tokens a draft block proposes
constexpr int GROUP = 16;      // channels sharing one dynamic tap weight
constexpr int GROUPS = D / GROUP;
constexpr int CH = 16;         // key chunks of the chunked attention (glm_df_attn_part)

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 tobf(float x) { return __float2bfloat16_rn(x); }

// The ring of one layer: K then V, [WIN][KVW] each, layers one after another.
__device__ __forceinline__ __nv_bfloat16* ringK(uint64_t base, int layer) {
    return reinterpret_cast<__nv_bfloat16*>(base) + (long long)layer * 2 * WIN * KVW;
}
__device__ __forceinline__ __nv_bfloat16* ringV(uint64_t base, int layer) { return ringK(base, layer) + (long long)WIN * KVW; }

// Qwen3's per-head RMSNorm then rotate-half RoPE of one head (64 threads: dims d and d + 64), in
// place or to out.
__device__ __forceinline__ void normRope(const __nv_bfloat16* x, const __nv_bfloat16* w, float eps, long long pos, float theta,
                                         __nv_bfloat16* out, float* red) {
    const int d = threadIdx.x;  // 0..63
    const float a = bf(x[d]), b = bf(x[d + 64]);
    float s = a * a + b * b;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((d & 31) == 0) red[d >> 5] = s;
    __syncthreads();
    const float rinv = rsqrtf((red[0] + red[1]) / HD + eps);
    __syncthreads();
    const float na = bf(tobf(bf(w[d]) * bf(tobf(a * rinv))));
    const float nb = bf(tobf(bf(w[d + 64]) * bf(tobf(b * rinv))));
    const float inv = powf(theta, -(float)(2 * d) / HD);
    const float ang = (float)pos * inv;
    const float c = cosf(ang), sn = sinf(ang);
    out[d] = tobf(na * c - nb * sn);
    out[d + 64] = tobf(nb * c + na * sn);
}
}  // namespace

// A target layer's residual, its 4 streams' mean (mode 0) or stream 0 (mode 1), into column block
// `slot` of the taps buffer [rows][5][D]. NOTE: the 4-stream assumption is TensorFold's reading of
// the target's residual; our forward must hand over the same [rows][4 * D] capture or the drafter
// sees a different input than it was trained on (see docs/dflash2-drafter.md, phase 1).
extern "C" __global__ void glm_df_tap(const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int slot, int mode) {
    const int r = blockIdx.x;
    const __nv_bfloat16* xr = x + (long long)r * 4 * D;
    __nv_bfloat16* o = out + (long long)r * 5 * D + (long long)slot * D;
    for (int d = blockIdx.y * 1024 + threadIdx.x; d < (blockIdx.y + 1) * 1024; d += blockDim.x) {
        if (mode == 1) {
            o[d] = xr[d];
            continue;
        }
        const float a = ((bf(xr[d]) + bf(xr[D + d])) + bf(xr[2 * D + d])) + bf(xr[3 * D + d]);
        o[d] = tobf(a / 4.0f);
    }
}

// The block's queries (fused qkv, stride ldq) normed and rotated at pos[r] into q, keys into kb,
// values into vb. grid (rows, QH + KVH).
extern "C" __global__ void glm_df_block_qkv(const __nv_bfloat16* __restrict__ qkv, int ldq, const __nv_bfloat16* __restrict__ qn,
                                            const __nv_bfloat16* __restrict__ kn, const int* __restrict__ pos, float eps,
                                            float theta, __nv_bfloat16* __restrict__ q, __nv_bfloat16* __restrict__ kb,
                                            __nv_bfloat16* __restrict__ vb) {
    __shared__ float red[2];
    const int r = blockIdx.x, h = blockIdx.y;
    const __nv_bfloat16* row = qkv + (long long)r * ldq;
    if (h < QH) {
        normRope(row + h * HD, qn, eps, pos[r], theta, q + (long long)r * QH * HD + h * HD, red);
    } else {
        const int kh = h - QH;
        normRope(row + QH * HD + kh * HD, kn, eps, pos[r], theta, kb + (long long)r * KVW + kh * HD, red);
        const __nv_bfloat16* v = row + QH * HD + KVW + kh * HD;
        __nv_bfloat16* vo = vb + (long long)r * KVW + kh * HD;
        vo[threadIdx.x] = v[threadIdx.x];
        vo[threadIdx.x + 64] = v[threadIdx.x + 64];
    }
}

// Context rows' keys and values (k | v) normed, rotated at pos[r], into rings[r] at slot pos % WIN
// of `layer`. grid (rows, KVH).
extern "C" __global__ void glm_df_ctx_kv(const __nv_bfloat16* __restrict__ kv, const __nv_bfloat16* __restrict__ kn,
                                         const int* __restrict__ pos, const uint64_t* __restrict__ rings, int layer,
                                         float eps, float theta) {
    __shared__ float red[2];
    const int r = blockIdx.x, kh = blockIdx.y;
    // `rings` holds one ring a stream, and rows are stream-major (BLOCK a stream): indexing it by
    // the row read past its end as soon as a block had more than one stream's worth of rows.
    const int s = r / BLOCK;
    const long long p = pos[r];
    const int slot = (int)(p % WIN);
    const __nv_bfloat16* row = kv + (long long)r * 2 * KVW;
    normRope(row + kh * HD, kn, eps, p, theta, ringK(rings[s], layer) + (long long)slot * KVW + kh * HD, red);
    __nv_bfloat16* vo = ringV(rings[s], layer) + (long long)slot * KVW + kh * HD;
    vo[threadIdx.x] = row[KVW + kh * HD + threadIdx.x];
    vo[threadIdx.x + 64] = row[KVW + kh * HD + threadIdx.x + 64];
}

// Two-tap dynamic causal conv over a block: y[t] = sum_o (base[o] + dyn[t][o][c / 16]) * z[t - o];
// add or store. grid (rows, D / 1024).
extern "C" __global__ void glm_df_conv(const __nv_bfloat16* __restrict__ z, const __nv_bfloat16* __restrict__ dyn, int which,
                                       const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ out, int add) {
    const int r = blockIdx.x, t = r % BLOCK;
    const __nv_bfloat16* dr = dyn + (long long)r * 4 * GROUPS + which * 2 * GROUPS;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x) {
        const int g = c / GROUP;
        float y = (bf(base[c]) + bf(dr[g])) * bf(z[(long long)r * D + c]);
        if (t > 0) y += (bf(base[D + c]) + bf(dr[GROUPS + g])) * bf(z[(long long)(r - 1) * D + c]);
        __nv_bfloat16* o = out + (long long)r * D + c;
        *o = add ? tobf(bf(*o) + bf(tobf(y))) : tobf(y);
    }
}

// SwiGLU over [gate | up] rows (width F each): bf16(bf16(silu(g)) * u). grid (rows, ceil(F / 1024)).
extern "C" __global__ void glm_df_swiglu(const __nv_bfloat16* __restrict__ gu, __nv_bfloat16* __restrict__ out, int F) {
    const int r = blockIdx.x;
    const __nv_bfloat16* g = gu + (long long)r * 2 * F;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024 && c < F; c += blockDim.x) {
        const float x = bf(g[c]);
        const float s = bf(tobf(x / (1.0f + expf(-x))));
        out[(long long)r * F + c] = tobf(s * bf(g[F + c]));
    }
}

// Each block's 8 rows attend to their ring's window (max(from, p - 2047) .. start - 1) and all 8
// block keys. grid (blocks, KVH).
extern "C" __global__ void __launch_bounds__(256) glm_df_attn(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kb,
                                                              const __nv_bfloat16* __restrict__ vb, const uint64_t* __restrict__ rings,
                                                              const long long* __restrict__ starts,
                                                              const long long* __restrict__ froms, int layer, float scale,
                                                              __nv_bfloat16* __restrict__ o) {
    const int s = blockIdx.x, kh = blockIdx.y;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = s * BLOCK + j;
    const long long start = starts[s], p = start + j;
    long long lo = p - (WIN - 1);
    if (lo < froms[s]) lo = froms[s];
    if (lo < 0) lo = 0;
    float qv[4][4], m[4], l[4], acc[4][4];
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* qh = q + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4;
        for (int i = 0; i < 4; ++i) qv[h][i] = bf(qh[i]) * scale;
        m[h] = -INFINITY;
        l[h] = 0.f;
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.f;
    }
    const __nv_bfloat16* K = ringK(rings[s], layer);
    const __nv_bfloat16* V = ringV(rings[s], layer);
    const long long n_ctx = start > lo ? start - lo : 0;
    for (long long n = 0; n < n_ctx + BLOCK; ++n) {
        const __nv_bfloat16 *kr, *vr;
        if (n < n_ctx) {
            const int slot = (int)((lo + n) % WIN);
            kr = K + (long long)slot * KVW + kh * HD + lane * 4;
            vr = V + (long long)slot * KVW + kh * HD + lane * 4;
        } else {
            const long long rb = (long long)s * BLOCK + (n - n_ctx);
            kr = kb + rb * KVW + kh * HD + lane * 4;
            vr = vb + rb * KVW + kh * HD + lane * 4;
        }
        float kf[4], vf[4];
        for (int i = 0; i < 4; ++i) {
            kf[i] = bf(kr[i]);
            vf[i] = bf(vr[i]);
        }
        for (int h = 0; h < 4; ++h) {
            float d = qv[h][0] * kf[0] + qv[h][1] * kf[1] + qv[h][2] * kf[2] + qv[h][3] * kf[3];
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
            const float mn = fmaxf(m[h], d);
            const float corr = __expf(m[h] - mn), pe = __expf(d - mn);
            l[h] = l[h] * corr + pe;
            for (int i = 0; i < 4; ++i) acc[h][i] = acc[h][i] * corr + pe * vf[i];
            m[h] = mn;
        }
    }
    for (int h = 0; h < 4; ++h) {
        __nv_bfloat16* oh = o + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4;
        const float inv = 1.0f / l[h];
        for (int i = 0; i < 4; ++i) oh[i] = tobf(acc[h][i] * inv);
    }
}

// glm_df_attn split over CH key chunks (running max, sum, fp32 output), merged by glm_df_attn_merge:
// not latency-bound, and the long-window case is what the drafter spends a draft's time in.
extern "C" __global__ void __launch_bounds__(256) glm_df_attn_part(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ kb, const __nv_bfloat16* __restrict__ vb,
    const uint64_t* __restrict__ rings, const long long* __restrict__ starts, const long long* __restrict__ froms, int layer,
    float scale, float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    const int s = blockIdx.x, kh = blockIdx.y, c = blockIdx.z;
    const int j = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = s * BLOCK + j;
    const long long start = starts[s], p = start + j;
    long long lo = p - (WIN - 1);
    if (lo < froms[s]) lo = froms[s];
    if (lo < 0) lo = 0;
    const long long n_ctx = start > lo ? start - lo : 0;
    const long long T = n_ctx + BLOCK, L = (T + CH - 1) / CH;
    const long long n0 = (long long)c * L, n1 = n0 + L < T ? n0 + L : T;
    float qv[4][4], m[4], l[4], acc[4][4];
    for (int h = 0; h < 4; ++h) {
        const __nv_bfloat16* qh = q + (long long)r * QH * HD + (kh * 4 + h) * HD + lane * 4;
        for (int i = 0; i < 4; ++i) qv[h][i] = bf(qh[i]) * scale;
        m[h] = -INFINITY;
        l[h] = 0.f;
        for (int i = 0; i < 4; ++i) acc[h][i] = 0.f;
    }
    const __nv_bfloat16* K = ringK(rings[s], layer);
    const __nv_bfloat16* V = ringV(rings[s], layer);
    for (long long n = n0; n < n1; ++n) {
        const __nv_bfloat16 *kr, *vr;
        if (n < n_ctx) {
            const int slot = (int)((lo + n) % WIN);
            kr = K + (long long)slot * KVW + kh * HD + lane * 4;
            vr = V + (long long)slot * KVW + kh * HD + lane * 4;
        } else {
            const long long rb = (long long)s * BLOCK + (n - n_ctx);
            kr = kb + rb * KVW + kh * HD + lane * 4;
            vr = vb + rb * KVW + kh * HD + lane * 4;
        }
        float kf[4], vf[4];
        for (int i = 0; i < 4; ++i) {
            kf[i] = bf(kr[i]);
            vf[i] = bf(vr[i]);
        }
        for (int h = 0; h < 4; ++h) {
            float d = qv[h][0] * kf[0] + qv[h][1] * kf[1] + qv[h][2] * kf[2] + qv[h][3] * kf[3];
            for (int off = 16; off > 0; off >>= 1) d += __shfl_xor_sync(0xffffffffu, d, off);
            const float mn = fmaxf(m[h], d);
            const float corr = __expf(m[h] - mn), pe = __expf(d - mn);
            l[h] = l[h] * corr + pe;
            for (int i = 0; i < 4; ++i) acc[h][i] = acc[h][i] * corr + pe * vf[i];
            m[h] = mn;
        }
    }
    for (int h = 0; h < 4; ++h) {
        const long long at = ((long long)r * QH + kh * 4 + h) * CH + c;
        float* pa = pacc + at * HD + lane * 4;
        for (int i = 0; i < 4; ++i) pa[i] = acc[h][i];
        if (lane == 0) {
            pm[at] = m[h];   // -inf with l = 0 for a chunk past the row's keys: the merge weighs it 0
            pl[at] = l[h];
        }
    }
}

// The chunks' partials of row r, head h into o[r][h] (bf16). grid (rows, QH), 128 threads (a thread
// a dim).
extern "C" __global__ void glm_df_attn_merge(const float* __restrict__ pm, const float* __restrict__ pl, const float* __restrict__ pacc,
                                             __nv_bfloat16* __restrict__ o) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const long long base = ((long long)r * QH + h) * CH;
    float m = -INFINITY;
    for (int c = 0; c < CH; ++c) m = fmaxf(m, pm[base + c]);
    float l = 0.f, a = 0.f;
    for (int c = 0; c < CH; ++c) {
        const float w = __expf(pm[base + c] - m);
        l += pl[base + c] * w;
        a += pacc[(base + c) * HD + d] * w;
    }
    o[(long long)r * QH * HD + h * HD + d] = tobf(a / l);
}

// x += y (bf16 rows of D). grid (rows, D / 1024).
extern "C" __global__ void glm_df_add(__nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ y) {
    const long long r = blockIdx.x;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x)
        x[r * D + c] = tobf(bf(x[r * D + c]) + bf(y[r * D + c]));
}

// The split down's fp32 partials g[world][rows][D] summed in rank order into bf16 out[rows][D].
// Kept for world = 1 too: the caller passes one part and the loop does not run.
extern "C" __global__ void glm_df_sumn(const float* __restrict__ g, __nv_bfloat16* __restrict__ out, int R, int world) {
    const long long r = blockIdx.x;
    for (int c = blockIdx.y * 1024 + threadIdx.x; c < (blockIdx.y + 1) * 1024; c += blockDim.x) {
        const long long i = r * D + c;
        float s = g[i];
        for (int k = 1; k < world; ++k) s += g[(long long)k * R * D + i];
        out[i] = tobf(s);
    }
}

// A row's top 16 logits as global ids and fp32 values: per-chunk part, then merge; ties keep low id.
// This is the block drafter's candidate set, one row a position of the block.
namespace {
constexpr int CHUNK_COLS = 4096;
constexpr int TOP = 16;

__device__ __forceinline__ bool better(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

// The block's best (value, index) of sv/si [n] (256 threads), the winner's slot cleared to -inf.
__device__ void takeBest(float* sv, int* si, int n, float* rv, int* ri, float* outv, int* outi) {
    float bv = -INFINITY;
    int bi = 0x7fffffff, bs = -1;
    for (int j = threadIdx.x; j < n; j += blockDim.x)
        if (better(sv[j], si[j], bv, bi)) { bv = sv[j]; bi = si[j]; bs = j; }
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o), os = __shfl_xor_sync(0xffffffffu, bs, o);
        if (better(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
    }
    const int w = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { rv[w] = bv; ri[w] = bi; ri[8 + w] = bs; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = 0;
        for (int k = 1; k < (int)(blockDim.x >> 5); ++k)
            if (better(rv[k], ri[k], rv[best], ri[best])) best = k;
        *outv = rv[best];
        *outi = ri[best];
        if (ri[8 + best] >= 0) sv[ri[8 + best]] = -INFINITY;
    }
    __syncthreads();
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256) glm_df_top16_part(const __nv_bfloat16* __restrict__ logits, int cols, int offset,
                                                                    float* __restrict__ pv, int* __restrict__ pi) {
    __shared__ float sv[CHUNK_COLS];
    __shared__ int si[CHUNK_COLS];
    __shared__ float rv[8];
    __shared__ int ri[16];
    const int r = blockIdx.x, c0 = blockIdx.y * CHUNK_COLS;
    const int n = min(CHUNK_COLS, cols - c0);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = bf(logits[(long long)r * cols + c0 + j]);
        si[j] = offset + c0 + j;
    }
    __syncthreads();
    const long long base = ((long long)r * gridDim.y + blockIdx.y) * TOP;
    for (int t = 0; t < TOP; ++t) takeBest(sv, si, n, rv, ri, pv + base + t, pi + base + t);
}

extern "C" __global__ void __launch_bounds__(256) glm_df_top16_merge(const float* __restrict__ pv, const int* __restrict__ pi,
                                                                     int chunks, int* __restrict__ out) {
    __shared__ float sv[64 * TOP];
    __shared__ int si[64 * TOP];
    __shared__ float rv[8];
    __shared__ int ri[16];
    __shared__ float ov[TOP];
    __shared__ int oi[TOP];
    const int r = blockIdx.x, n = chunks * TOP;
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = pv[(long long)r * n + j];
        si[j] = pi[(long long)r * n + j];
    }
    __syncthreads();
    for (int t = 0; t < TOP; ++t) takeBest(sv, si, n, rv, ri, ov + t, oi + t);
    if (threadIdx.x < TOP) {
        out[r * 2 * TOP + threadIdx.x] = oi[threadIdx.x];
        out[r * 2 * TOP + TOP + threadIdx.x] = __float_as_int(ov[threadIdx.x]);
    }
}

// A row's sums over each 64-column group, fp32 [rows][k / 64]: the input a 4-bit linear's kernel
// wants. The drafter is served in bf16 here, so nothing in this crate calls it today; it stays
// because a 4-bit drafter is the obvious next step for a 2.2 GB checkpoint and the port is where
// the two files stay comparable.
extern "C" __global__ void glm_df_gsum(const __nv_bfloat16* __restrict__ x, int ldx, int k, float* __restrict__ xs) {
    const int r = blockIdx.x, groups = k / 64;
    const __nv_bfloat16* xr = x + (long long)r * ldx;
    for (int g = threadIdx.x; g < groups; g += blockDim.x) {
        float s = 0.f;
        for (int i = 0; i < 64; ++i) s += bf(xr[g * 64 + i]);
        xs[(long long)r * groups + g] = s;
    }
}

// ---- launchers: C ABI, stream first, cudaGetLastError() returned as int, no allocation ----------
//
// Same shape as glm.cu's, so the Rust FFI (src/dflash.rs) reads like the rest of the crate: the
// caller passes semantic counts and the launcher derives the grid. Block sizes are the kernels'
// own requirements: 64 threads where normRope maps dim d to threadIdx.x (d and d + 64), 128 where a
// thread owns one head dim, 256 everywhere the body strides by blockDim.x.

static inline int df_check() { return (int)cudaGetLastError(); }

extern "C" int glm_df_launch_tap(cudaStream_t st, const void* x, void* out, int rows, int slot, int mode) {
    glm_df_tap<<<dim3(rows, D / 1024), 256, 0, st>>>((const __nv_bfloat16*)x, (__nv_bfloat16*)out, slot, mode);
    return df_check();
}

// The window capture: the same mean of four streams as glm_df_tap, but written at the row's own
// position in a [WIN][5][D] ring instead of at its index in the pass. The prefill is the only place
// the last WIN rows of a sequence exist as residuals, and the drafter's seed needs exactly those.
extern "C" __global__ void glm_df_tap_ring(const __nv_bfloat16* __restrict__ x, const int* __restrict__ pos,
                                           __nv_bfloat16* __restrict__ out, int slot, int rows, int base, int win) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int p = pos[base + r];
    if (p < 0) return;
    const __nv_bfloat16* xr = x + (long long)r * 4 * D;
    __nv_bfloat16* o = out + ((long long)(p % win) * 5 + slot) * D;
    for (int d = blockIdx.y * 1024 + threadIdx.x; d < (blockIdx.y + 1) * 1024; d += blockDim.x) {
        const float a = ((bf(xr[d]) + bf(xr[D + d])) + bf(xr[2 * D + d])) + bf(xr[3 * D + d]);
        o[d] = tobf(a / 4.0f);
    }
}

extern "C" int glm_df_launch_tap_ring(cudaStream_t st, const void* x, const void* pos, void* out,
                                      int rows, int base, int slot, int win) {
    glm_df_tap_ring<<<dim3(rows, D / 1024), 256, 0, st>>>((const __nv_bfloat16*)x, (const int*)pos,
                                                         (__nv_bfloat16*)out, slot, rows, base, win);
    return df_check();
}

extern "C" int glm_df_launch_block_qkv(cudaStream_t st, const void* qkv, int ldq, const void* qn, const void* kn,
                                       const void* pos, int rows, float eps, float theta, void* q, void* kb, void* vb) {
    glm_df_block_qkv<<<dim3(rows, QH + KVH), 64, 0, st>>>((const __nv_bfloat16*)qkv, ldq, (const __nv_bfloat16*)qn,
                                                          (const __nv_bfloat16*)kn, (const int*)pos, eps, theta,
                                                          (__nv_bfloat16*)q, (__nv_bfloat16*)kb, (__nv_bfloat16*)vb);
    return df_check();
}

extern "C" int glm_df_launch_ctx_kv(cudaStream_t st, const void* kv, const void* kn, const void* pos, const void* rings,
                                    int layer, int rows, float eps, float theta) {
    glm_df_ctx_kv<<<dim3(rows, KVH), 64, 0, st>>>((const __nv_bfloat16*)kv, (const __nv_bfloat16*)kn, (const int*)pos,
                                                  (const uint64_t*)rings, layer, eps, theta);
    return df_check();
}

extern "C" int glm_df_launch_conv(cudaStream_t st, const void* z, const void* dyn, int which, const void* base, void* out,
                                  int rows, int add) {
    glm_df_conv<<<dim3(rows, D / 1024), 256, 0, st>>>((const __nv_bfloat16*)z, (const __nv_bfloat16*)dyn, which,
                                                      (const __nv_bfloat16*)base, (__nv_bfloat16*)out, add);
    return df_check();
}

extern "C" int glm_df_launch_swiglu(cudaStream_t st, const void* gu, void* out, int rows, int F) {
    glm_df_swiglu<<<dim3(rows, (F + 1023) / 1024), 256, 0, st>>>((const __nv_bfloat16*)gu, (__nv_bfloat16*)out, F);
    return df_check();
}

extern "C" int glm_df_launch_attn(cudaStream_t st, const void* q, const void* kb, const void* vb, const void* rings,
                                  const void* starts, const void* froms, int blocks, int layer, float scale, void* o) {
    glm_df_attn<<<dim3(blocks, KVH), 256, 0, st>>>((const __nv_bfloat16*)q, (const __nv_bfloat16*)kb,
                                                   (const __nv_bfloat16*)vb, (const uint64_t*)rings,
                                                   (const long long*)starts, (const long long*)froms, layer, scale,
                                                   (__nv_bfloat16*)o);
    return df_check();
}

extern "C" int glm_df_launch_attn_part(cudaStream_t st, const void* q, const void* kb, const void* vb, const void* rings,
                                       const void* starts, const void* froms, int blocks, int layer, float scale, int chunks,
                                       void* pm, void* pl, void* pacc) {
    glm_df_attn_part<<<dim3(blocks, KVH, chunks), 256, 0, st>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)kb, (const __nv_bfloat16*)vb, (const uint64_t*)rings,
        (const long long*)starts, (const long long*)froms, layer, scale, (float*)pm, (float*)pl, (float*)pacc);
    return df_check();
}

extern "C" int glm_df_launch_attn_merge(cudaStream_t st, const void* pm, const void* pl, const void* pacc, int rows, void* o) {
    glm_df_attn_merge<<<dim3(rows, QH), 128, 0, st>>>((const float*)pm, (const float*)pl, (const float*)pacc,
                                                      (__nv_bfloat16*)o);
    return df_check();
}

extern "C" int glm_df_launch_add(cudaStream_t st, void* x, const void* y, int rows) {
    glm_df_add<<<dim3(rows, D / 1024), 256, 0, st>>>((__nv_bfloat16*)x, (const __nv_bfloat16*)y);
    return df_check();
}

extern "C" int glm_df_launch_sumn(cudaStream_t st, const void* g, void* out, int rows, int world) {
    glm_df_sumn<<<dim3(rows, D / 1024), 256, 0, st>>>((const float*)g, (__nv_bfloat16*)out, rows, world);
    return df_check();
}

extern "C" int glm_df_launch_top16_part(cudaStream_t st, const void* logits, int rows, int cols, int offset, void* pv,
                                        void* pi) {
    glm_df_top16_part<<<dim3(rows, (cols + CHUNK_COLS - 1) / CHUNK_COLS), 256, 0, st>>>(
        (const __nv_bfloat16*)logits, cols, offset, (float*)pv, (int*)pi);
    return df_check();
}

extern "C" int glm_df_launch_top16_merge(cudaStream_t st, const void* pv, const void* pi, int rows, int chunks, void* out) {
    glm_df_top16_merge<<<dim3(rows), 256, 0, st>>>((const float*)pv, (const int*)pi, chunks, (int*)out);
    return df_check();
}

extern "C" int glm_df_launch_gsum(cudaStream_t st, const void* x, int ldx, int rows, int k, void* xs) {
    glm_df_gsum<<<dim3(rows), 128, 0, st>>>((const __nv_bfloat16*)x, ldx, k, (float*)xs);
    return df_check();
}

// The same chunked top-16 over an fp32 logits row: the target's head is fp32 here (the drafter's
// block is scored by the target, which is where the logits already land).
extern "C" __global__ void __launch_bounds__(256) glm_df_top16_part_f32(const float* __restrict__ logits, int cols,
                                                                       int offset, float* __restrict__ pv,
                                                                       int* __restrict__ pi) {
    __shared__ float sv[CHUNK_COLS];
    __shared__ int si[CHUNK_COLS];
    __shared__ float rv[8];
    __shared__ int ri[16];
    const int r = blockIdx.x, c0 = blockIdx.y * CHUNK_COLS;
    const int n = min(CHUNK_COLS, cols - c0);
    for (int j = threadIdx.x; j < n; j += blockDim.x) {
        sv[j] = logits[(long long)r * cols + c0 + j];
        si[j] = offset + c0 + j;
    }
    __syncthreads();
    const long long base = ((long long)r * gridDim.y + blockIdx.y) * TOP;
    for (int t = 0; t < TOP; ++t) takeBest(sv, si, n, rv, ri, pv + base + t, pi + base + t);
}

extern "C" int glm_df_launch_top16_part_f32(cudaStream_t st, const void* logits, int rows, int cols, int offset, void* pv,
                                            void* pi) {
    glm_df_top16_part_f32<<<dim3(rows, (cols + CHUNK_COLS - 1) / CHUNK_COLS), 256, 0, st>>>(
        (const float*)logits, cols, offset, (float*)pv, (int*)pi);
    return df_check();
}

// The candidate selector, one block a stream. The chain is sequential -- the next step's
// predecessor is this step's pick -- so this is one launch a step, over the streams' current row.
// pg = predecessor_codebook[prev] * g over the ranks; each candidate scores its successor row,
// value + pg . succ[id], and the winner is the draft.
extern "C" __global__ void __launch_bounds__(256) glm_df_select(const __nv_bfloat16* __restrict__ pred,
                                                                const __nv_bfloat16* __restrict__ succ,
                                                                const __nv_bfloat16* __restrict__ g,
                                                                const int* __restrict__ cand,
                                                                const int* __restrict__ prev,
                                                                const int* __restrict__ rsel, int* __restrict__ out,
                                                                int rank) {
    __shared__ float pg[256];
    __shared__ float sc[TOP];
    const int s = blockIdx.x, r = rsel[s], p = prev[s];
    const __nv_bfloat16* gr = g + (long long)r * rank;
    const __nv_bfloat16* pr = pred + (long long)p * rank;
    for (int c = threadIdx.x; c < rank; c += blockDim.x) pg[c] = bf(pr[c]) * bf(gr[c]);
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    for (int i = warp; i < TOP; i += nw) {
        const int id = cand[r * 2 * TOP + i];
        const __nv_bfloat16* sr = succ + (long long)id * rank;
        float a = 0.f;
        for (int c = lane; c < rank; c += 32) a += pg[c] * bf(sr[c]);
        for (int o = 16; o > 0; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
        if (lane == 0) sc[i] = a + __int_as_float(cand[r * 2 * TOP + TOP + i]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int best = 0;
        for (int i = 1; i < TOP; ++i)
            if (sc[i] > sc[best]) best = i;
        out[s] = cand[r * 2 * TOP + best];
    }
}

// The target's head leaves f32 logits (tidalm-glm's act.head, [HEAD_ROWS][vl]); the block's
// scoring kernel reads bf16. One cast, rows x vocab, 2.4 MB at rows 8 and vocab 154880.
extern "C" __global__ void glm_df_cast_bf16_k(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, long long n) {
    for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long long)gridDim.x * blockDim.x)
        dst[i] = (__nv_bfloat16)src[i];
}

extern "C" int glm_df_launch_cast_bf16(cudaStream_t st, const void* src, void* dst, long long n) {
    const int thread = 256;
    int blocks = (int)((n + thread - 1) / thread);
    if (blocks > 4096) blocks = 4096;
    glm_df_cast_bf16_k<<<blocks, thread, 0, st>>>((const float*)src, (__nv_bfloat16*)dst, n);
    return df_check();
}

extern "C" int glm_df_launch_select(cudaStream_t st, const void* pred, const void* succ, const void* g, const void* cand,
                                    const void* prev, const void* rsel, void* out, int streams, int rank) {
    glm_df_select<<<dim3(streams), 256, 0, st>>>((const __nv_bfloat16*)pred, (const __nv_bfloat16*)succ,
                                                (const __nv_bfloat16*)g, (const int*)cand, (const int*)prev,
                                                (const int*)rsel, (int*)out, rank);
    return df_check();
}


// ============================================================================
// Generic DFlash2 kernels (config-driven D, QH, KVH, HD, K, group_size, top_k,
// sliding-window ring + full-attention linear KV, optional NoPE layers, and
// single-launch CandidateSelector walk with greedy + stochastic proposal).
// ============================================================================

namespace df2 {

__device__ __forceinline__ float bf(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 tobf(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ void norm_maybe_rope_128(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    float eps,
    long long pos,
    float theta,
    int use_rope,
    __nv_bfloat16* out,
    float* red
) {
    const int d = threadIdx.x;  // 0..63
    const float a = bf(x[d]), b = bf(x[d + 64]);
    float s = a * a + b * b;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((d & 31) == 0) red[d >> 5] = s;
    __syncthreads();
    const float rinv = rsqrtf((red[0] + red[1]) / 128.0f + eps);
    __syncthreads();
    const float na = bf(tobf(bf(w[d]) * bf(tobf(a * rinv))));
    const float nb = bf(tobf(bf(w[d + 64]) * bf(tobf(b * rinv))));
    if (use_rope) {
        const float inv = powf(theta, -(float)(2 * d) / 128.0f);
        const float ang = (float)pos * inv;
        const float c = cosf(ang), sn = sinf(ang);
        out[d] = tobf(na * c - nb * sn);
        out[d + 64] = tobf(nb * c + na * sn);
    } else {
        out[d] = tobf(na);
        out[d + 64] = tobf(nb);
    }
}

__global__ void __launch_bounds__(256) rmsnorm_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int D,
    float eps
) {
    __shared__ float red[8];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (long long)r * D;
    __nv_bfloat16* orow = out + (long long)r * D;
    float s = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = bf(xr[d]);
        s += v * v;
    }
    for (int o = 16; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if ((tid & 31) == 0) red[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += red[i];
        red[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    const float rinv = red[0];
    for (int d = tid; d < D; d += 256) {
        orow[d] = tobf(bf(w[d]) * bf(tobf(bf(xr[d]) * rinv)));
    }
}

__global__ void __launch_bounds__(64) block_qkv_k(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ qn,
    const __nv_bfloat16* __restrict__ kn,
    long long pos_start,
    int QH,
    int KVH,
    float eps,
    float theta,
    int use_rope,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ kb_out,
    __nv_bfloat16* __restrict__ vb_out
) {
    __shared__ float red[2];
    const int r = blockIdx.x;
    const int h = blockIdx.y;
    const long long pos = pos_start + r;
    const int kvw = KVH * 128;
    if (h < QH) {
        const __nv_bfloat16* src = q_in + (long long)r * (QH * 128) + h * 128;
        __nv_bfloat16* dst = q_out + (long long)r * (QH * 128) + h * 128;
        norm_maybe_rope_128(src, qn, eps, pos, theta, use_rope, dst, red);
    } else {
        const int kh = h - QH;
        const __nv_bfloat16* ksrc = k_in + (long long)r * kvw + kh * 128;
        __nv_bfloat16* kdst = kb_out + (long long)r * kvw + kh * 128;
        norm_maybe_rope_128(ksrc, kn, eps, pos, theta, use_rope, kdst, red);
        const __nv_bfloat16* vsrc = v_in + (long long)r * kvw + kh * 128;
        __nv_bfloat16* vdst = vb_out + (long long)r * kvw + kh * 128;
        vdst[threadIdx.x] = vsrc[threadIdx.x];
        vdst[threadIdx.x + 64] = vsrc[threadIdx.x + 64];
    }
}

__global__ void __launch_bounds__(64) ctx_kv_write_k(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ kn,
    long long pos_start,
    int KVH,
    float eps,
    float theta,
    int use_rope,
    long long kv_cap,
    int is_ring,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache
) {
    __shared__ float red[2];
    const int r = blockIdx.x;
    const int kh = blockIdx.y;
    const long long pos = pos_start + r;
    const long long slot = is_ring ? (pos % kv_cap) : pos;
    if (!is_ring && slot >= kv_cap) return;
    const int kvw = KVH * 128;
    const __nv_bfloat16* ksrc = k_in + (long long)r * kvw + kh * 128;
    __nv_bfloat16* kdst = k_cache + slot * kvw + kh * 128;
    norm_maybe_rope_128(ksrc, kn, eps, pos, theta, use_rope, kdst, red);
    const __nv_bfloat16* vsrc = v_in + (long long)r * kvw + kh * 128;
    __nv_bfloat16* vdst = v_cache + slot * kvw + kh * 128;
    vdst[threadIdx.x] = vsrc[threadIdx.x];
    vdst[threadIdx.x + 64] = vsrc[threadIdx.x + 64];
}

__global__ void __launch_bounds__(256) dyn_conv_k(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ dyn_w,
    const __nv_bfloat16* __restrict__ base_kernel,
    const __nv_bfloat16* __restrict__ residual_in,
    __nv_bfloat16* __restrict__ out,
    int D,
    int block_len,
    int K,
    int group_size,
    int which,
    int add_residual
) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (c >= D) return;
    const int t = r % block_len;
    const int G = D / group_size;
    const int g = c / group_size;
    const __nv_bfloat16* dyn_row = dyn_w + ((long long)r * 2 + which) * ((long long)K * G);
    const __nv_bfloat16* base_w = base_kernel + (long long)which * ((long long)K * D);
    float acc = 0.0f;
    const int max_o = (t < K - 1) ? t : (K - 1);
    for (int o = 0; o <= max_o; ++o) {
        const float w = bf(base_w[(long long)o * D + c]) + bf(dyn_row[(long long)o * G + g]);
        acc += w * bf(x[(long long)(r - o) * D + c]);
    }
    const long long idx = (long long)r * D + c;
    if (add_residual) {
        out[idx] = tobf(bf(residual_in[idx]) + bf(tobf(acc)));
    } else {
        out[idx] = tobf(acc);
    }
}

__global__ void __launch_bounds__(256) swiglu_sep_k(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int inter
) {
    const int r = blockIdx.x;
    const int c = blockIdx.y * 256 + threadIdx.x;
    if (c >= inter) return;
    const long long idx = (long long)r * inter + c;
    const float g = bf(gate[idx]);
    const float s = bf(tobf(g / (1.0f + expf(-g))));
    out[idx] = tobf(s * bf(up[idx]));
}

// 4 warps (128 threads) per (q_idx, q_head), HD = 128 (each lane owns 4 dims: lane, lane+32, lane+64, lane+96).
__global__ void __launch_bounds__(128) attn_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kb,
    const __nv_bfloat16* __restrict__ vb,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    long long ctx_len,
    long long kv_cap,
    int is_ring,
    int sliding_window,
    int is_causal,
    int block_len,
    int QH,
    int KVH,
    float scale,
    __nv_bfloat16* __restrict__ out
) {
    const int q_idx = blockIdx.x;
    const int qh = blockIdx.y;
    const int kvh = qh / (QH / KVH);
    const int kvw = KVH * 128;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const __nv_bfloat16* qrow = q + (long long)q_idx * (QH * 128) + qh * 128;
    const float q0 = bf(qrow[lane]);
    const float q1 = bf(qrow[lane + 32]);
    const float q2 = bf(qrow[lane + 64]);
    const float q3 = bf(qrow[lane + 96]);

    float m = -1e30f;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    const long long query_pos = ctx_len + q_idx;
    long long p_lo = 0;
    if (sliding_window > 0) {
        const long long w_lo = query_pos - (long long)sliding_window + 1;
        if (w_lo > 0) p_lo = w_lo;
    }
    if (is_ring && ctx_len - kv_cap > p_lo) {
        p_lo = ctx_len - kv_cap;
    }
    const long long p_hi = is_ring ? ctx_len : ((ctx_len < kv_cap) ? ctx_len : kv_cap);

    for (long long p = p_lo + warp; p < p_hi; p += 4) {
        const long long slot = is_ring ? (p % kv_cap) : p;
        const __nv_bfloat16* kr = k_cache + slot * kvw + kvh * 128;
        const __nv_bfloat16* vr = v_cache + slot * kvw + kvh * 128;
        float dot = q0 * bf(kr[lane]) + q1 * bf(kr[lane + 32]) + q2 * bf(kr[lane + 64]) + q3 * bf(kr[lane + 96]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        dot *= scale;
        const float mn = fmaxf(m, dot);
        const float ea = expf(m - mn);
        const float eb = expf(dot - mn);
        l = l * ea + eb;
        a0 = a0 * ea + eb * bf(vr[lane]);
        a1 = a1 * ea + eb * bf(vr[lane + 32]);
        a2 = a2 * ea + eb * bf(vr[lane + 64]);
        a3 = a3 * ea + eb * bf(vr[lane + 96]);
        m = mn;
    }

    const int b_hi = is_causal ? (q_idx + 1) : block_len;
    for (int b = warp; b < b_hi; b += 4) {
        const __nv_bfloat16* kr = kb + (long long)b * kvw + kvh * 128;
        const __nv_bfloat16* vr = vb + (long long)b * kvw + kvh * 128;
        float dot = q0 * bf(kr[lane]) + q1 * bf(kr[lane + 32]) + q2 * bf(kr[lane + 64]) + q3 * bf(kr[lane + 96]);
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
        dot *= scale;
        const float mn = fmaxf(m, dot);
        const float ea = expf(m - mn);
        const float eb = expf(dot - mn);
        l = l * ea + eb;
        a0 = a0 * ea + eb * bf(vr[lane]);
        a1 = a1 * ea + eb * bf(vr[lane + 32]);
        a2 = a2 * ea + eb * bf(vr[lane + 64]);
        a3 = a3 * ea + eb * bf(vr[lane + 96]);
        m = mn;
    }

    __shared__ float sm[4];
    __shared__ float sl[4];
    __shared__ float sa[4][128];
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
    sa[warp][lane] = a0;
    sa[warp][lane + 32] = a1;
    sa[warp][lane + 64] = a2;
    sa[warp][lane + 96] = a3;
    __syncthreads();

    const int d = threadIdx.x;  // 0..127
    float gm = fmaxf(fmaxf(sm[0], sm[1]), fmaxf(sm[2], sm[3]));
    float gl = 0.0f;
    float ga = 0.0f;
    for (int w = 0; w < 4; ++w) {
        if (sl[w] > 0.0f) {
            const float ew = expf(sm[w] - gm);
            gl += sl[w] * ew;
            ga += sa[w][d] * ew;
        }
    }
    __nv_bfloat16* orow = out + (long long)q_idx * (QH * 128) + qh * 128;
    orow[d] = tobf(gl > 0.0f ? (ga / gl) : 0.0f);
}

// Split-K GQA attention for the DFlash2 block (flash-decoding layout): one CTA per (kv head, key split)
// serves ALL block_len x (QH/KVH) query vectors of that kv head, so every context K/V row is read from
// memory once per kv head (attn_k re-read it once per query row and q head: 48x at B=16, the 8K-context
// cliff). Key tiles of 64 rows staged in shared memory; each warp owns up to 6 query vectors with an
// online softmax; split partials (m, l, acc[128]) merged in fixed split order by attn_merge_k.
// Same masking as attn_k: per query row b, context keys [max(sliding lo, ring lo), p_hi) and block keys
// [0, block_len) (causal: <= b). The last split (index nsplit_ctx) is the block's own keys.
constexpr int AT_TILE = 64;
constexpr int AT_KSTR = 65;      // words a staged K row: 64 bf16x2 + 1 pad (conflict-free per-lane rows)
constexpr int AT_MAXG = 48;      // query vectors a kv head (16 rows x 3 heads)
constexpr int AT_QPW = AT_MAXG / 8;

__device__ __forceinline__ float2 bf2f2(uint32_t w) {
    return make_float2(__uint_as_float(w << 16), __uint_as_float(w & 0xffff0000u));
}

__global__ void __launch_bounds__(256) attn_gqa_split_k(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kb,
    const __nv_bfloat16* __restrict__ vb,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    long long ctx_len, long long kv_cap, int is_ring, int sliding_window, int is_causal,
    int block_len, int QH, int KVH, float scale,
    long long p_base, long long p_hi, long long keys_per_split, int nsplit_ctx,
    float* __restrict__ part_ml, float* __restrict__ part_acc
) {
    __shared__ uint32_t sK[AT_TILE * AT_KSTR];
    __shared__ uint32_t sV[AT_TILE * 64];
    __shared__ uint32_t sQ[AT_MAXG * 64];
    const int kvh = blockIdx.x;
    const int split = blockIdx.y;
    const int grp = QH / KVH;
    const int G = block_len * grp;
    const int NQ = block_len * QH;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int kvw = KVH * 128;

    for (int idx = tid; idx < G * 64; idx += 256) {
        const int g = idx >> 6, w = idx & 63;
        const int b = g / grp, hq = kvh * grp + g % grp;
        sQ[idx] = reinterpret_cast<const uint32_t*>(q + (long long)b * (QH * 128) + hq * 128)[w];
    }

    const bool blk = split == nsplit_ctx;
    long long k0, k1;
    if (blk) { k0 = 0; k1 = block_len; }
    else {
        k0 = p_base + (long long)split * keys_per_split;
        k1 = k0 + keys_per_split;
        if (k1 > p_hi) k1 = p_hi;
    }

    float m[AT_QPW], l[AT_QPW], acc[AT_QPW][4];
    long long lo_q[AT_QPW];
    int row_q[AT_QPW];
#pragma unroll
    for (int i = 0; i < AT_QPW; ++i) {
        m[i] = -INFINITY; l[i] = 0.0f;
        acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;
        const int g = warp + 8 * i;
        const int b = g < G ? g / grp : 0;
        row_q[i] = b;
        long long lo = 0;
        if (sliding_window > 0) {
            const long long w_lo = ctx_len + b - (long long)sliding_window + 1;
            if (w_lo > lo) lo = w_lo;
        }
        if (is_ring && ctx_len - kv_cap > lo) lo = ctx_len - kv_cap;
        lo_q[i] = lo;
    }

    for (long long t0 = k0; t0 < k1; t0 += AT_TILE) {
        const int n = (int)((k1 - t0) < AT_TILE ? (k1 - t0) : AT_TILE);
        __syncthreads();
        for (int idx = tid; idx < n * 64; idx += 256) {
            const int key = idx >> 6, w = idx & 63;
            const uint32_t* kr;
            const uint32_t* vr;
            if (blk) {
                kr = reinterpret_cast<const uint32_t*>(kb + (long long)(t0 + key) * kvw + kvh * 128);
                vr = reinterpret_cast<const uint32_t*>(vb + (long long)(t0 + key) * kvw + kvh * 128);
            } else {
                const long long p = t0 + key;
                const long long slot = is_ring ? (p % kv_cap) : p;
                kr = reinterpret_cast<const uint32_t*>(k_cache + slot * kvw + kvh * 128);
                vr = reinterpret_cast<const uint32_t*>(v_cache + slot * kvw + kvh * 128);
            }
            sK[key * AT_KSTR + w] = kr[w];
            sV[key * 64 + w] = vr[w];
        }
        __syncthreads();
#pragma unroll
        for (int i = 0; i < AT_QPW; ++i) {
            const int g = warp + 8 * i;
            if (g >= G) break;
            const uint32_t* qw = sQ + g * 64;
            const uint32_t* kr0 = sK + lane * AT_KSTR;
            const uint32_t* kr1 = sK + (lane + 32) * AT_KSTR;
            float d0 = 0.0f, d1 = 0.0f;
#pragma unroll 8
            for (int w = 0; w < 64; ++w) {
                const float2 qq = bf2f2(qw[w]);
                const float2 a = bf2f2(kr0[w]);
                const float2 c = bf2f2(kr1[w]);
                d0 = fmaf(qq.x, a.x, fmaf(qq.y, a.y, d0));
                d1 = fmaf(qq.x, c.x, fmaf(qq.y, c.y, d1));
            }
            bool v0, v1;
            if (blk) {
                v0 = lane < n && (!is_causal || lane <= row_q[i]);
                v1 = lane + 32 < n && (!is_causal || lane + 32 <= row_q[i]);
            } else {
                v0 = lane < n && t0 + lane >= lo_q[i];
                v1 = lane + 32 < n && t0 + lane + 32 >= lo_q[i];
            }
            const float s0 = v0 ? d0 * scale : -INFINITY;
            const float s1 = v1 ? d1 * scale : -INFINITY;
            float mt = fmaxf(s0, s1);
            for (int o = 16; o > 0; o >>= 1) mt = fmaxf(mt, __shfl_xor_sync(0xffffffffu, mt, o));
            if (mt == -INFINITY) continue;
            const float mn = fmaxf(m[i], mt);
            const float alpha = __expf(m[i] - mn);
            const float p0 = v0 ? __expf(s0 - mn) : 0.0f;
            const float p1 = v1 ? __expf(s1 - mn) : 0.0f;
            l[i] = l[i] * alpha + p0 + p1;
            float a0 = acc[i][0] * alpha, a1 = acc[i][1] * alpha, a2 = acc[i][2] * alpha, a3 = acc[i][3] * alpha;
            for (int k = 0; k < n; ++k) {
                const float pk = __shfl_sync(0xffffffffu, k < 32 ? p0 : p1, k & 31);
                const uint2 vv = *reinterpret_cast<const uint2*>(sV + k * 64 + 2 * lane);
                const float2 x01 = bf2f2(vv.x), x23 = bf2f2(vv.y);
                a0 = fmaf(pk, x01.x, a0); a1 = fmaf(pk, x01.y, a1);
                a2 = fmaf(pk, x23.x, a2); a3 = fmaf(pk, x23.y, a3);
            }
            acc[i][0] = a0; acc[i][1] = a1; acc[i][2] = a2; acc[i][3] = a3;
            m[i] = mn;
        }
    }

#pragma unroll
    for (int i = 0; i < AT_QPW; ++i) {
        const int g = warp + 8 * i;
        if (g >= G) break;
        float lt = l[i];
        for (int o = 16; o > 0; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
        const int b = g / grp, hq = kvh * grp + g % grp;
        const long long qi = (long long)split * NQ + (long long)b * QH + hq;
        if (lane == 0) {
            part_ml[qi * 2] = m[i];
            part_ml[qi * 2 + 1] = lt;
        }
        *reinterpret_cast<float4*>(part_acc + qi * 128 + 4 * lane) = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
    }
}

// Merge the split partials of each (row, q head) in split order; layout of out as attn_k's.
__global__ void __launch_bounds__(128) attn_merge_k(const float* __restrict__ part_ml, const float* __restrict__ part_acc,
                                                     int nsplit, int NQ, __nv_bfloat16* __restrict__ out) {
    const int qi = blockIdx.x, d = threadIdx.x;
    float gm = -INFINITY;
    for (int s = 0; s < nsplit; ++s) gm = fmaxf(gm, part_ml[((long long)s * NQ + qi) * 2]);
    float gl = 0.0f, ga = 0.0f;
    if (gm != -INFINITY) {
        for (int s = 0; s < nsplit; ++s) {
            const float ms = part_ml[((long long)s * NQ + qi) * 2];
            if (ms == -INFINITY) continue;
            const float e = __expf(ms - gm);
            gl += part_ml[((long long)s * NQ + qi) * 2 + 1] * e;
            ga += part_acc[((long long)s * NQ + qi) * 128 + d] * e;
        }
    }
    out[(long long)qi * 128 + d] = tobf(gl > 0.0f ? (ga / gl) : 0.0f);
}

// Exact chunked top-K (K <= 32) over f32 logits [rows, vocab].
__global__ void __launch_bounds__(256) topk_f32_part_k(
    const float* __restrict__ logits,
    int vocab,
    int chunks,
    int top_k,
    float* __restrict__ part_vals,
    int* __restrict__ part_ids
) {
    __shared__ float sw_v[8];
    __shared__ int sw_i[8];
    __shared__ int picked_ids[32];
    const int r = blockIdx.x;
    const int ch = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk_sz = (vocab + chunks - 1) / chunks;
    const int c0 = ch * chunk_sz;
    const int c1 = (c0 + chunk_sz < vocab) ? (c0 + chunk_sz) : vocab;
    const float* row = logits + (long long)r * vocab;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e38f;
        int best_i = vocab;
        for (int c = c0 + tid; c < c1; c += 256) {
            bool used = false;
            for (int p = 0; p < k; ++p) {
                if (picked_ids[p] == c) { used = true; break; }
            }
            if (!used) {
                const float v = row[c];
                if (v > best_v || (v == best_v && c < best_i)) {
                    best_v = v;
                    best_i = c;
                }
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, o);
            const int oi = __shfl_down_sync(0xffffffffu, best_i, o);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            sw_v[warp] = best_v;
            sw_i[warp] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sw_v[0];
            int bi = sw_i[0];
            for (int w = 1; w < 8; ++w) {
                if (sw_v[w] > bv || (sw_v[w] == bv && sw_i[w] < bi)) {
                    bv = sw_v[w];
                    bi = sw_i[w];
                }
            }
            picked_ids[k] = bi;
            const long long out_off = ((long long)r * chunks + ch) * top_k + k;
            part_vals[out_off] = bv;
            part_ids[out_off] = bi;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256) topk_f32_merge_k(
    const float* __restrict__ part_vals,
    const int* __restrict__ part_ids,
    int total_cands,
    int top_k,
    float* __restrict__ out_vals,
    int* __restrict__ out_ids
) {
    __shared__ float sw_v[8];
    __shared__ int sw_i[8];
    __shared__ int sw_p[8];
    __shared__ int picked_pos[32];
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float* pv = part_vals + (long long)r * total_cands;
    const int* pi = part_ids + (long long)r * total_cands;

    for (int k = 0; k < top_k; ++k) {
        float best_v = -1e38f;
        int best_i = 0x7fffffff;
        int best_pos = -1;
        for (int idx = tid; idx < total_cands; idx += 256) {
            bool used = false;
            for (int p = 0; p < k; ++p) {
                if (picked_pos[p] == idx) { used = true; break; }
            }
            if (!used) {
                const float v = pv[idx];
                const int id = pi[idx];
                if (v > best_v || (v == best_v && id < best_i)) {
                    best_v = v;
                    best_i = id;
                    best_pos = idx;
                }
            }
        }
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, best_v, o);
            const int oi = __shfl_down_sync(0xffffffffu, best_i, o);
            const int op = __shfl_down_sync(0xffffffffu, best_pos, o);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
                best_pos = op;
            }
        }
        if (lane == 0) {
            sw_v[warp] = best_v;
            sw_i[warp] = best_i;
            sw_p[warp] = best_pos;
        }
        __syncthreads();
        if (tid == 0) {
            float bv = sw_v[0];
            int bi = sw_i[0];
            int bp = sw_p[0];
            for (int w = 1; w < 8; ++w) {
                if (sw_v[w] > bv || (sw_v[w] == bv && sw_i[w] < bi)) {
                    bv = sw_v[w];
                    bi = sw_i[w];
                    bp = sw_p[w];
                }
            }
            picked_pos[k] = bp;
            out_vals[(long long)r * top_k + k] = bv;
            out_ids[(long long)r * top_k + k] = bi;
        }
        __syncthreads();
    }
}

// Single-launch sequential CandidateSelector walk over all steps (= block_size - 1) draft positions.
__global__ void __launch_bounds__(256) selector_walk_k(
    const __nv_bfloat16* __restrict__ pred_cb,
    const __nv_bfloat16* __restrict__ succ_cb,
    const __nv_bfloat16* __restrict__ sel_z,
    const float* __restrict__ cand_vals,
    const int* __restrict__ cand_ids,
    int anchor_token,
    int steps,
    int top_k,
    int rank,
    float temperature,
    unsigned long long seed,
    int* __restrict__ out_tokens,
    float* __restrict__ out_probs
) {
    __shared__ float pg[512];
    __shared__ float scores[64];
    __shared__ int cur_pred;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) cur_pred = anchor_token;
    __syncthreads();

    unsigned long long rng = seed ? seed : 0x9e3779b97f4a7c15ULL;

    for (int pos = 0; pos < steps; ++pos) {
        const int p = cur_pred;
        const __nv_bfloat16* pr = pred_cb + (long long)p * rank;
        const __nv_bfloat16* zr = sel_z + (long long)pos * rank;
        for (int r = tid; r < rank; r += 256) {
            pg[r] = bf(pr[r]) * bf(zr[r]);
        }
        __syncthreads();

        for (int k = warp; k < top_k; k += 8) {
            const int cid = cand_ids[(long long)pos * top_k + k];
            const __nv_bfloat16* sr = succ_cb + (long long)cid * rank;
            float dot = 0.0f;
            for (int r = lane; r < rank; r += 32) {
                dot += pg[r] * bf(sr[r]);
            }
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_down_sync(0xffffffffu, dot, o);
            if (lane == 0) {
                scores[k] = cand_vals[(long long)pos * top_k + k] + dot;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int pick_k = 0;
            if (temperature <= 0.0f) {
                float best_s = scores[0];
                for (int k = 1; k < top_k; ++k) {
                    if (scores[k] > best_s) {
                        best_s = scores[k];
                        pick_k = k;
                    }
                }
            } else {
                float max_s = scores[0];
                for (int k = 1; k < top_k; ++k) {
                    if (scores[k] > max_s) max_s = scores[k];
                }
                const float inv_t = 1.0f / fmaxf(temperature, 1e-5f);
                float sum_p = 0.0f;
                for (int k = 0; k < top_k; ++k) {
                    scores[k] = expf((scores[k] - max_s) * inv_t);
                    sum_p += scores[k];
                }
                const float inv_sum = (sum_p > 0.0f) ? (1.0f / sum_p) : (1.0f / (float)top_k);
                for (int k = 0; k < top_k; ++k) {
                    scores[k] *= inv_sum;
                    if (out_probs != nullptr) {
                        out_probs[(long long)pos * top_k + k] = scores[k];
                    }
                }
                rng ^= rng >> 12;
                rng ^= rng << 25;
                rng ^= rng >> 27;
                const unsigned long long rv = rng * 0x2545F4914F6CDD1DULL;
                const float u = (float)(rv >> 40) * (1.0f / 16777216.0f);
                float cdf = 0.0f;
                pick_k = top_k - 1;
                for (int k = 0; k < top_k; ++k) {
                    cdf += scores[k];
                    if (u < cdf) {
                        pick_k = k;
                        break;
                    }
                }
            }
            cur_pred = cand_ids[(long long)pos * top_k + pick_k];
            out_tokens[pos] = cur_pred;
        }
        __syncthreads();
    }
}

}  // namespace df2

extern "C" int df2_launch_rmsnorm(cudaStream_t st, const void* x, const void* w, void* out, int rows, int D, float eps) {
    if (rows <= 0) return 0;
    df2::rmsnorm_k<<<dim3((unsigned)rows), 256, 0, st>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)w, (__nv_bfloat16*)out, D, eps);
    return df_check();
}

extern "C" int df2_launch_block_qkv(cudaStream_t st, const void* q_in, const void* k_in, const void* v_in,
                                    const void* qn, const void* kn, long long pos_start, int rows, int QH, int KVH,
                                    float eps, float theta, int use_rope, void* q_out, void* kb_out, void* vb_out) {
    if (rows <= 0) return 0;
    df2::block_qkv_k<<<dim3((unsigned)rows, (unsigned)(QH + KVH)), 64, 0, st>>>(
        (const __nv_bfloat16*)q_in, (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in,
        (const __nv_bfloat16*)qn, (const __nv_bfloat16*)kn, pos_start, QH, KVH, eps, theta, use_rope,
        (__nv_bfloat16*)q_out, (__nv_bfloat16*)kb_out, (__nv_bfloat16*)vb_out);
    return df_check();
}

extern "C" int df2_launch_ctx_kv_write(cudaStream_t st, const void* k_in, const void* v_in, const void* kn,
                                       long long pos_start, int rows, int KVH, float eps, float theta, int use_rope,
                                       long long kv_cap, int is_ring, void* k_cache, void* v_cache) {
    if (rows <= 0) return 0;
    df2::ctx_kv_write_k<<<dim3((unsigned)rows, (unsigned)KVH), 64, 0, st>>>(
        (const __nv_bfloat16*)k_in, (const __nv_bfloat16*)v_in, (const __nv_bfloat16*)kn,
        pos_start, KVH, eps, theta, use_rope, kv_cap, is_ring,
        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache);
    return df_check();
}

extern "C" int df2_launch_dyn_conv(cudaStream_t st, const void* x, const void* dyn_w, const void* base_kernel,
                                   const void* residual_in, void* out, int rows, int D, int block_len, int K,
                                   int group_size, int which, int add_residual) {
    if (rows <= 0) return 0;
    df2::dyn_conv_k<<<dim3((unsigned)rows, (unsigned)((D + 255) / 256)), 256, 0, st>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)dyn_w, (const __nv_bfloat16*)base_kernel,
        (const __nv_bfloat16*)residual_in, (__nv_bfloat16*)out, D, block_len, K, group_size, which, add_residual);
    return df_check();
}

extern "C" int df2_launch_swiglu_sep(cudaStream_t st, const void* gate, const void* up, void* out, int rows, int inter) {
    if (rows <= 0) return 0;
    df2::swiglu_sep_k<<<dim3((unsigned)rows, (unsigned)((inter + 255) / 256)), 256, 0, st>>>(
        (const __nv_bfloat16*)gate, (const __nv_bfloat16*)up, (__nv_bfloat16*)out, inter);
    return df_check();
}

extern "C" int df2_launch_attn(cudaStream_t st, const void* q, const void* kb, const void* vb,
                               const void* k_cache, const void* v_cache, long long ctx_len, long long kv_cap,
                               int is_ring, int sliding_window, int is_causal, int block_len, int QH, int KVH,
                               float scale, void* out) {
    if (block_len <= 0) return 0;
    df2::attn_k<<<dim3((unsigned)block_len, (unsigned)QH), 128, 0, st>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)kb, (const __nv_bfloat16*)vb,
        (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache,
        ctx_len, kv_cap, is_ring, sliding_window, is_causal, block_len, QH, KVH, scale, (__nv_bfloat16*)out);
    return df_check();
}

// Split-K GQA attention (attn_gqa_split_k + attn_merge_k); part_ml [max_splits][block_len*QH][2],
// part_acc [max_splits][block_len*QH][128] f32. Returns -1 (nothing launched) when the shape is not
// covered (head_dim != 128 implied, > 48 query vectors a kv head): the caller falls back to attn_k.
extern "C" int df2_launch_attn_split(cudaStream_t st, const void* q, const void* kb, const void* vb,
                                     const void* k_cache, const void* v_cache, long long ctx_len, long long kv_cap,
                                     int is_ring, int sliding_window, int is_causal, int block_len, int QH, int KVH,
                                     float scale, void* part_ml, void* part_acc, int max_splits, void* out) {
    if (block_len <= 0) return 0;
    if (KVH <= 0 || QH % KVH != 0 || block_len * (QH / KVH) > df2::AT_MAXG || max_splits < 2) return -1;
    const long long p_hi = is_ring ? ctx_len : (ctx_len < kv_cap ? ctx_len : kv_cap);
    long long p_base = 0;
    if (sliding_window > 0 && ctx_len - (long long)sliding_window + 1 > p_base) p_base = ctx_len - (long long)sliding_window + 1;
    if (is_ring && ctx_len - kv_cap > p_base) p_base = ctx_len - kv_cap;
    const long long nkeys = p_hi > p_base ? p_hi - p_base : 0;
    int nsplit_ctx = 0;
    long long kps = 256;
    if (nkeys > 0) {
        long long ns = (nkeys + 255) / 256;
        if (ns > max_splits - 1) ns = max_splits - 1;
        kps = (nkeys + ns - 1) / ns;
        kps = (kps + df2::AT_TILE - 1) / df2::AT_TILE * df2::AT_TILE;
        nsplit_ctx = (int)((nkeys + kps - 1) / kps);
    }
    const int nsplit = nsplit_ctx + 1;
    df2::attn_gqa_split_k<<<dim3((unsigned)KVH, (unsigned)nsplit), 256, 0, st>>>(
        (const __nv_bfloat16*)q, (const __nv_bfloat16*)kb, (const __nv_bfloat16*)vb,
        (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, ctx_len, kv_cap, is_ring, sliding_window,
        is_causal, block_len, QH, KVH, scale, p_base, p_hi, kps, nsplit_ctx, (float*)part_ml, (float*)part_acc);
    int rc = df_check();
    if (rc != 0) return rc;
    df2::attn_merge_k<<<dim3((unsigned)(block_len * QH)), 128, 0, st>>>(
        (const float*)part_ml, (const float*)part_acc, nsplit, block_len * QH, (__nv_bfloat16*)out);
    return df_check();
}

extern "C" int df2_launch_topk_f32(cudaStream_t st, const void* logits_f32, int rows, int vocab, int chunks, int top_k,
                                   void* part_vals, void* part_ids, void* out_vals, void* out_ids) {
    if (rows <= 0) return 0;
    df2::topk_f32_part_k<<<dim3((unsigned)rows, (unsigned)chunks), 256, 0, st>>>(
        (const float*)logits_f32, vocab, chunks, top_k, (float*)part_vals, (int*)part_ids);
    int rc = df_check();
    if (rc != 0) return rc;
    df2::topk_f32_merge_k<<<dim3((unsigned)rows), 256, 0, st>>>(
        (const float*)part_vals, (const int*)part_ids, chunks * top_k, top_k, (float*)out_vals, (int*)out_ids);
    return df_check();
}

extern "C" int df2_launch_selector_walk(cudaStream_t st, const void* pred_cb, const void* succ_cb, const void* sel_z,
                                        const void* cand_vals, const void* cand_ids, int anchor_token, int steps,
                                        int top_k, int rank, float temperature, unsigned long long seed,
                                        void* out_tokens, void* out_probs) {
    if (steps <= 0) return 0;
    df2::selector_walk_k<<<dim3(1), 256, 0, st>>>(
        (const __nv_bfloat16*)pred_cb, (const __nv_bfloat16*)succ_cb, (const __nv_bfloat16*)sel_z,
        (const float*)cand_vals, (const int*)cand_ids, anchor_token, steps, top_k, rank,
        temperature, seed, (int*)out_tokens, (float*)out_probs);
    return df_check();
}
