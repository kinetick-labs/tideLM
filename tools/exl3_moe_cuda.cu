// EXL3 routed-expert decode kernels.
//
// Ported from TensorFold's src/tensorfold/cuda/exl3/{decode.cuh, experts_grouped.cuh, experts.cu}
// (Apache-2.0), which follow ExLlamaV3's trellis format (MIT, Copyright (c) 2025 Turboderp).  The
// device arithmetic -- tile decode, codebook, mma, the 128-point Walsh-Hadamard butterfly -- is
// theirs verbatim; the launchers, the arena-slot routing and the C ABI are this repo's.  NOT ported:
// TensorFold's DSV41 x3ld.cu/loads.py ("GLM patch 0580", AGPL-lineage) -- the load schedule here is
// the plain grouped kernel.
//
// Pipeline for one MoE call (see tools/exl3_moe_cuda.py):
//   group   : distinct arena slots in the call -> uids/members (<= maxm rows a slot)
//   rot_in  : Xh = fp16((x * suh) @ H) for gate and up, per member row
//   grouped : Z = Xh @ W_q, trellis decoded into mma fragments in registers
//   gateup  : sum splits, rotate, * svh, SwiGLU limit 10, then Xd = fp16((act * suh_d) @ H)
//   down    : Zd = Xd @ W_q(down) then rotate * svh_d and the top-k weighted combine
// Every shape is static and data-independent: no host sync, so this is CUDA-graph capturable.

#include <type_traits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <utility>

// EXL3_STREAM=1: decode's trellis words load evict-first (load_word); a benchmark switch, off: the
// kernels gain 1-3% (routed) to 7-12% (the small dense matrices), ~1% of a decode pass
#ifndef EXL3_STREAM
#define EXL3_STREAM 0
#endif

#define EXL3_CHECK(cond, msg) do { if (!(cond)) { fprintf(stderr, "exl3_moe_cuda: %s\n", msg); exit(2); } } while (0)

// Programmatic dependent launch, as rust/crates/tidelm-kernels/cuda/ds41.cu's: every kernel here starts
// with pdl_enter(); once the Rust GLM engine switches it on (exl3m_set_pdl; TIDELM_PDL=0 keeps it off)
// every launch carries the programmatic-serialization attribute. griddepcontrol.wait precedes any global
// access in every block, so the stream's order holds; without the attribute (the Python engine) both
// instructions do nothing. Bit-identical either way.
__device__ __forceinline__ void pdl_enter() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
static int g_pdl = 0;
template <typename... P, typename... A>
static inline void pdl_launch(void (*kernel)(P...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, A&&... args) {
    cudaLaunchConfig_t c = {};
    c.gridDim = grid; c.blockDim = block; c.dynamicSmemBytes = smem; c.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    c.attrs = at; c.numAttrs = g_pdl ? 1 : 0;
    cudaLaunchKernelEx(&c, kernel, std::forward<A>(args)...);
}
extern "C" int exl3m_set_pdl(int on) { g_pdl = on; return 0; }
// decode's staged trellis copies (warp_tiles_cp) with an L2 evict-first policy (1) or none (0): the
// weights are read once a pass, and what the prefetch branch put in L2 is not (exl3m_set_evict_first)
__constant__ int c_evict_first = 0;
extern "C" int exl3m_set_evict_first(int on) { return (int)cudaMemcpyToSymbol(c_evict_first, &on, sizeof(int)); }

namespace exl3 {

// ---------------------------------------------------------------- tile decode (TensorFold decode.cuh)

// K2 half-bits a value: a tile is 4 * K2 words; a lane's eight windows fall in NG runs of GV within two words.
template <int K2>
struct Fmt {
    static constexpr int TW = 4 * K2;
    static constexpr int LW = (TW + 31) / 32;
    static constexpr int GV = (K2 >= 13) ? 2 : ((K2 == 7 || (K2 >= 9 && K2 <= 12) || K2 == 16) ? 4 : 8);
    static constexpr int NG = 8 / GV;
    __host__ __device__ static constexpr int end(int p) { return (p >> 1) * K2 + ((p & 1) ? K2 : (K2 >> 1)); }
    __host__ __device__ static constexpr int off(int j) { return end(GV - 1) - end(j); }
};

template <int K2>
struct LaneMap {
    int hi[Fmt<K2>::NG], lo[Fmt<K2>::NG], sh[Fmt<K2>::NG];
    __device__ __forceinline__ explicit LaneMap(int lane) {
        constexpr int TW = Fmt<K2>::TW, GV = Fmt<K2>::GV;
#pragma unroll
        for (int g = 0; g < Fmt<K2>::NG; ++g) {
            const int last_end = Fmt<K2>::end(8 * lane + g * GV + GV - 1) + 128 * K2;
            const int hr = (last_end - 1) >> 5;
            hi[g] = hr % TW;
            lo[g] = (hr + TW - 1) % TW;
            sh[g] = (hr + 1) * 32 - last_end;
        }
    }
};

template <int LW>
__device__ __forceinline__ uint32_t fetch(const uint32_t (&w)[LW], int idx) {
    if constexpr (LW == 1) {
        return __shfl_sync(0xffffffffu, w[0], idx);
    } else {
        const uint32_t a = __shfl_sync(0xffffffffu, w[0], idx & 31);
        const uint32_t b = __shfl_sync(0xffffffffu, w[1], idx & 31);
        return idx < 32 ? a : b;
    }
}

// A half2 rounded to FP8 E4M3, nearest even (exlr8: the encoder searched over the rounded values, so
// the rounding is the format). E4M3 keeps 3 mantissa bits from 2^-6 up and steps by 2^-9 below it:
// its spacing at a value of fp16 exponent field E is the fp16 spacing of the binade 2^7 above
// (E >= 9), or of [2, 4) (below). Adding the middle of that binade, c = 1.5 x 2^(E + 7), and
// subtracting it again rounds v to the spacing in one fp16 add: |v| is under 1 / 64 of c, so v + c
// stays in c's binade whatever v's sign, and c is an even multiple of the spacing, so the add's own
// ties-to-even are E4M3's. c per half: the exponent field plus 7 and a mantissa of one half (no
// carry: a codebook value is at most 4, two addends under 2 - which is also why nothing saturates),
// floored at 3.0 by one half2 max. Five instructions a pair; a zero comes out +0.
// (Measured on the way: taking each half's exponent apart with shifts and integer max, 14
// instructions, read 2-bit gate+up 20-25% slower than plain mcg at split 1; the low end of the binade
// as c needs v's sign on it, 7 instructions. The decode kernels are bound by this arithmetic wherever
// their bytes come from L2 or their warps are few.)
__device__ __forceinline__ uint32_t e4m3_round2(uint32_t v) {
    const uint32_t c0 = (v & 0x7C007C00u) + 0x1E001E00u;
    const half2 c = __hmax2(*reinterpret_cast<const half2*>(&c0), __half2half2(__ushort_as_half(0x4200)));
    const half2 r = __hsub2(__hadd2(*reinterpret_cast<const half2*>(&v), c), c);
    return *reinterpret_cast<const uint32_t*>(&r);
}

// Two codebook values (0 3inst, 1 mcg, 2 mul1, 3 mcg rounded to E4M3: exlr8 0.5, 5 mul1 rounded to E4M3:
// exlr8 0.6 on) as half2, bit-identical to ExLlamaV3's decode (3 and 5: to kindlingai/exlr8's,
// tools/exlr8_ref.py). 4 and 6: 3 and 5 with the two-instruction rounding below.
// mul1's values are (byte sum - 510) x fp16 0x1EEE, |v| < 3.46: under 4, as e4m3_round2 needs.
template <int CB>
__device__ __forceinline__ uint32_t cb_pair(uint32_t s0, uint32_t s1) {
    if constexpr (CB == 2 || CB == 5 || CB == 6) {
        const uint32_t x0 = s0 * 0x83DCD12Du, x1 = s1 * 0x83DCD12Du;
        const uint32_t sum0 = __dp4a(x0, 0x01010101u, 0x6400u);
        const uint32_t sum1 = __dp4a(x1, 0x01010101u, 0x6400u);
        const uint32_t hv = __byte_perm(sum0, sum1, 0x5410);
        half2 h = *reinterpret_cast<const half2*>(&hv);
        half2 r = __hfma2(h, __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
        if constexpr (CB == 5) return e4m3_round2(*reinterpret_cast<uint32_t*>(&r));
        if constexpr (CB == 6) return (*reinterpret_cast<uint32_t*>(&r) + 0x00400040u) & 0xFF80FF80u;
        return *reinterpret_cast<uint32_t*>(&r);
    } else {
        uint32_t x0, x1;
        if constexpr (CB == 1 || CB == 3 || CB == 4) {
            x0 = s0 * 0xCBAC1FEDu;
            x1 = s1 * 0xCBAC1FEDu;
        } else {
            x0 = s0 * 89226354u + 64248484u;
            x1 = s1 * 89226354u + 64248484u;
        }
        x0 = (x0 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        x1 = (x1 & 0x8FFF8FFFu) ^ 0x3B603B60u;
        uint32_t lo = __byte_perm(x0, x1, 0x5410);
        uint32_t hi = __byte_perm(x0, x1, 0x7632);
        half2 r = __hadd2(*reinterpret_cast<half2*>(&lo), *reinterpret_cast<half2*>(&hi));
        if constexpr (CB == 3) return e4m3_round2(*reinterpret_cast<uint32_t*>(&r));
        // 4: exlr8's rounding in two instructions - half an E4M3 step added to the fp16 bits, the seven low
        // mantissa bits cleared. Not the format's: ties go away from zero and a value under 2^-6 keeps
        // three mantissa bits instead of the 2^-9 grid, so 1,078 of the 65,536 states decode to a
        // neighbouring value (rms 0.8% of the codebook's; no rounding at all: 2.7%).
        if constexpr (CB == 4) return (*reinterpret_cast<uint32_t*>(&r) + 0x00400040u) & 0xFF80FF80u;
        return *reinterpret_cast<uint32_t*>(&r);
    }
}

template <int CB, int K2>
__device__ __forceinline__ void decode_tile(const uint32_t (&w)[Fmt<K2>::LW], const LaneMap<K2>& m, int lane,
                                            uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t st[8];
    if constexpr (K2 == 8) {
        const uint32_t p = __shfl_sync(0xffffffffu, w[0], (lane + 31) & 31);
        const uint32_t s = __funnelshift_r(w[0], p, 20);
        st[0] = (s >> 8) & 0xffffu;
        st[1] = (s >> 4) & 0xffffu;
        st[2] = s & 0xffffu;
        st[3] = w[0] >> 16;
        st[4] = (w[0] >> 12) & 0xffffu;
        st[5] = (w[0] >> 8) & 0xffffu;
        st[6] = (w[0] >> 4) & 0xffffu;
        st[7] = w[0] & 0xffffu;
    } else {
        constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const uint32_t whi = fetch<Fmt<K2>::LW>(w, m.hi[g]);
            const uint32_t wlo = fetch<Fmt<K2>::LW>(w, m.lo[g]);
            const uint32_t lo32 = __funnelshift_r(whi, wlo, m.sh[g]);
            const uint32_t hi32 = wlo >> m.sh[g];
#pragma unroll
            for (int j = 0; j < GV; ++j) {
                const int off = Fmt<K2>::off(j);
                st[g * GV + j] = (off <= 16 ? (lo32 >> off) : __funnelshift_r(lo32, hi32, off)) & 0xffffu;
            }
        }
    }
    b0[0] = cb_pair<CB>(st[0], st[1]);
    b0[1] = cb_pair<CB>(st[2], st[3]);
    b1[0] = cb_pair<CB>(st[4], st[5]);
    b1[1] = cb_pair<CB>(st[6], st[7]);
}

// Same as decode_tile, reading each lane's words directly from smem (no warp __shfl_sync).
template <int CB, int K2>
__device__ __forceinline__ void decode_tile_smem(const uint32_t* sw, const LaneMap<K2>& m, int lane,
                                                 uint32_t (&b0)[2], uint32_t (&b1)[2]) {
    uint32_t st[8];
    if constexpr (K2 == 8) {
        const uint32_t w0 = sw[lane];
        const uint32_t p = sw[(lane + 31) & 31];
        const uint32_t s = __funnelshift_r(w0, p, 20);
        st[0] = (s >> 8) & 0xffffu;
        st[1] = (s >> 4) & 0xffffu;
        st[2] = s & 0xffffu;
        st[3] = w0 >> 16;
        st[4] = (w0 >> 12) & 0xffffu;
        st[5] = (w0 >> 8) & 0xffffu;
        st[6] = (w0 >> 4) & 0xffffu;
        st[7] = w0 & 0xffffu;
    } else {
        constexpr int GV = Fmt<K2>::GV, NG = Fmt<K2>::NG;
#pragma unroll
        for (int g = 0; g < NG; ++g) {
            const uint32_t whi = sw[m.hi[g]];
            const uint32_t wlo = sw[m.lo[g]];
            const uint32_t lo32 = __funnelshift_r(whi, wlo, m.sh[g]);
            const uint32_t hi32 = wlo >> m.sh[g];
#pragma unroll
            for (int j = 0; j < GV; ++j) {
                const int off = Fmt<K2>::off(j);
                st[g * GV + j] = (off <= 16 ? (lo32 >> off) : __funnelshift_r(lo32, hi32, off)) & 0xffffu;
            }
        }
    }
    b0[0] = cb_pair<CB>(st[0], st[1]);
    b0[1] = cb_pair<CB>(st[2], st[3]);
    b1[0] = cb_pair<CB>(st[4], st[5]);
    b1[1] = cb_pair<CB>(st[6], st[7]);
}

// EXL3_STREAM: trellis words through __ldcs (evict-first: read once a pass) instead of __ldg
__device__ __forceinline__ uint32_t load_word(const uint32_t* p) {
#if EXL3_STREAM
    return __ldcs(p);
#else
    return __ldg(p);
#endif
}

template <int K2>
__device__ __forceinline__ void load_words(uint32_t (&dst)[Fmt<K2>::LW], const uint32_t* p, int lane) {
    constexpr int TW = Fmt<K2>::TW;
#pragma unroll
    for (int l = 0; l < Fmt<K2>::LW; ++l) {
        if constexpr ((TW % 32) == 0)
            dst[l] = load_word(p + l * 32);
        else
            dst[l] = (l * 32 + lane < TW) ? load_word(p + l * 32) : 0u;
    }
}

__device__ __forceinline__ void mma16816(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t load_pair(const half* x, bool ok) {
    if (!ok) return 0u;
    uint32_t v;
    asm volatile("ld.global.nc.L1::evict_last.b32 %0, [%1];\n" : "=r"(v) : "l"(x));
    return v;
}

__device__ __forceinline__ uint4 ld_gmem_u4_ef(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::evict_first.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// cp.async (sm_80+): one 4-byte word global -> shared, bypassing the register file. Used by the
// cp.async prefill variant (smem_tiles_ca) to stage raw trellis words S steps ahead where the
// register pipeline (pf[PF]) covers only PF; 4-byte size so no alignment is assumed beyond the
// word's own. wait_group<N> blocks until at most N commit groups are still in flight.
__device__ __forceinline__ void cp_async4(uint32_t* smem_dst, const uint32_t* gmem_src) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem_dst);
    // An evict-first L2 policy here (createpolicy + .L2::cache_hint; a 4-byte cp.async has no .cg)
    // raised an illegal instruction on GB10, and is moot: this prefill GEMM is compute-bound, at
    // 51-57 GB/s of trellis bytes (glm_bench_moe --prefill, 2026-10-27).
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(s), "l"(gmem_src));
}

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n"); }

template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }

// One warp's k tiles [kt0, kt0 + nkt) of an expert matrix into acc, PF tiles in flight.
template <int CB, int K2, int NT, int PF>
__device__ __forceinline__ void warp_tiles(const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt, int nt0,
                                           const half* x0, const half* x1, bool ok0, bool ok1, int lane,
                                           float (&acc)[NT][2][4]) {
    constexpr int TW = Fmt<K2>::TW, LW = Fmt<K2>::LW;
    const LaneMap<K2> map(lane);
    const size_t kstride = (size_t)NTILES * TW;
    const uint32_t* tp = T + ((size_t)kt0 * NTILES + nt0) * TW + lane;

    uint32_t pf[PF][NT][LW];
#pragma unroll
    for (int d = 0; d < PF; ++d)
        if (d < nkt)
#pragma unroll
            for (int i = 0; i < NT; ++i) load_words<K2>(pf[d][i], tp + d * kstride + i * TW, lane);

    for (int ib = 0; ib < nkt; ib += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            const int it = ib + d;
            if (it < nkt) {
                uint32_t w[NT][LW];
#pragma unroll
                for (int i = 0; i < NT; ++i)
#pragma unroll
                    for (int l = 0; l < LW; ++l) w[i][l] = pf[d][i][l];
                if (it + PF < nkt)
#pragma unroll
                    for (int i = 0; i < NT; ++i)
                        load_words<K2>(pf[d][i], tp + (size_t)(it + PF) * kstride + i * TW, lane);
                const int k = (kt0 + it) * 16;
                uint32_t a[4] = {load_pair(x0 + k, ok0), load_pair(x1 + k, ok1), load_pair(x0 + k + 8, ok0),
                                 load_pair(x1 + k + 8, ok1)};
#pragma unroll
                for (int i = 0; i < NT; ++i) {
                    uint32_t b0[2], b1[2];
                    decode_tile<CB, K2>(w[i], map, lane, b0, b1);
                    mma16816(acc[i][0], a, b0);
                    mma16816(acc[i][1], a, b1);
                }
            }
        }
    }
}

// cp.async of 16 bytes global -> shared, L1 bypassed (.cg): decode's trellis words read once a pass;
// with `ef`, under the L2 policy `pol` (l2_evict_first)
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, bool ef = false, uint64_t pol = 0) {
    const unsigned s = (unsigned)__cvta_generic_to_shared(smem_dst);
    if (ef)
        asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n" ::"r"(s), "l"(gmem_src), "l"(pol));
    else
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem_src));
}

__device__ __forceinline__ uint64_t l2_evict_first() {
    uint64_t p;
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(p));
    return p;
}

// warp_tiles with the trellis words staged through shared memory: a k step's NT tiles are one
// contiguous run of NT * TW words, copied as 16-byte cp.async S - 1 steps ahead into this warp's ring
// of S stages (`ring`, S * NT * TW words), then each lane reads its words of a tile from there. The
// register path loads 4 bytes a lane: a warp instruction moves 128 bytes, and o_proj's pattern of 1.3 KB
// runs 61 KB apart then reads at ~200 GB/s with one step in flight and ~180 with more (more requests,
// not more bytes, in flight), against ~230 for the same runs as 16-byte loads.
// The words, the decode and the mma chain are warp_tiles' exactly: the outputs are bit-identical.
template <int CB, int K2, int NT, int S, bool SKIP_HI = false, bool ALLOW_L2_HINT = true>
__device__ __forceinline__ void warp_tiles_cp(const uint32_t* __restrict__ T, int NTILES, int kt0, int nkt, int nt0,
                                              const half* x0, const half* x1, bool ok0, bool ok1, int lane,
                                              float (&acc)[NT][2][4], uint32_t* ring) {
    constexpr int TW = Fmt<K2>::TW, STEP = NT * TW, CH = STEP / 4;
    static_assert(STEP % 4 == 0, "a step's run is whole 16-byte chunks");
    const LaneMap<K2> map(lane);
    const size_t kstride = (size_t)NTILES * TW;
    const uint32_t* tp = T + ((size_t)kt0 * NTILES + nt0) * TW;
    if constexpr ((K2 == 2 || K2 == 4) && NT == 8) {
        // Wave 3 fast path for K2=2 (CH=16) and K2=4 (CH=32): 128-bit uint4 L1::evict_first loads
        // register-double-buffered (at most 1 uint4 per lane) + hoisted lane_start (hi0/lo0/sh0).
        const int hi0 = map.hi[0], lo0 = map.lo[0], sh0 = map.sh[0];
        uint4 cur = (nkt > 0 && lane < CH) ? ld_gmem_u4_ef(reinterpret_cast<const uint4*>(tp) + lane)
                                           : make_uint4(0u, 0u, 0u, 0u);
        for (int it = 0; it < nkt; ++it) {
            uint4 nxt = (it + 1 < nkt && lane < CH)
                            ? ld_gmem_u4_ef(reinterpret_cast<const uint4*>(tp + (size_t)(it + 1) * kstride) + lane)
                            : make_uint4(0u, 0u, 0u, 0u);
            if (lane < CH) reinterpret_cast<uint4*>(ring)[lane] = cur;
            __syncwarp();
            const int k = (kt0 + it) * 16;
            uint32_t a[4] = {load_pair(x0 + k, ok0), SKIP_HI ? 0u : load_pair(x1 + k, ok1),
                             load_pair(x0 + k + 8, ok0), SKIP_HI ? 0u : load_pair(x1 + k + 8, ok1)};
#pragma unroll
            for (int i = 0; i < NT; ++i) {
                const uint32_t* sw = ring + i * TW;
                const uint32_t whi = sw[hi0], wlo = sw[lo0];
                const uint32_t lo32 = __funnelshift_r(whi, wlo, sh0);
                const uint32_t hi32 = wlo >> sh0;
                uint32_t st[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int off = Fmt<K2>::off(j);
                    st[j] = (off <= 16 ? (lo32 >> off) : __funnelshift_r(lo32, hi32, off)) & 0xffffu;
                }
                uint32_t b0[2] = {cb_pair<CB>(st[0], st[1]), cb_pair<CB>(st[2], st[3])};
                uint32_t b1[2] = {cb_pair<CB>(st[4], st[5]), cb_pair<CB>(st[6], st[7])};
                mma16816(acc[i][0], a, b0);
                mma16816(acc[i][1], a, b1);
            }
            cur = nxt;
            __syncwarp();
        }
        return;
    }
    const bool ef = ALLOW_L2_HINT && (c_evict_first != 0);
    const uint64_t pol = ef ? l2_evict_first() : 0;
    auto issue = [&](int it) {
        const uint4* src = reinterpret_cast<const uint4*>(tp + (size_t)it * kstride);
        uint4* dst = reinterpret_cast<uint4*>(ring + (it % S) * STEP);
#pragma unroll
        for (int c = lane; c < CH; c += 32) cp_async16(dst + c, src + c, ef, pol);
    };
#pragma unroll
    for (int d = 0; d < S - 1; ++d) {
        if (d < nkt) issue(d);
        cp_commit();
    }
    for (int it = 0; it < nkt; ++it) {
        cp_wait<S - 2>();
        __syncwarp();
        if (it + S - 1 < nkt) issue(it + S - 1);
        cp_commit();
        const uint32_t* sw = ring + (it % S) * STEP;
        const int k = (kt0 + it) * 16;
        uint32_t a[4] = {load_pair(x0 + k, ok0), SKIP_HI ? 0u : load_pair(x1 + k, ok1),
                         load_pair(x0 + k + 8, ok0), SKIP_HI ? 0u : load_pair(x1 + k + 8, ok1)};
#pragma unroll
        for (int i = 0; i < NT; ++i) {
            uint32_t b0[2], b1[2];
            decode_tile_smem<CB, K2>(sw + i * TW, map, lane, b0, b1);
            mma16816(acc[i][0], a, b0);
            mma16816(acc[i][1], a, b1);
        }
    }
    cp_wait<0>();
}

__host__ __device__ constexpr bool k2_supported(int k2) { return k2 >= 2 && k2 <= 16; }

// Program (expert u, n block, split and member tile): up to RMAX members times W_q over the split's K range.
// Here `uids[u]` is an ARENA SLOT id; `tp*[slot]` is that slot's trellis pointer. PF > 0: PF steps of
// trellis words in registers (warp_tiles); PF = -S: S stages of them in shared memory (warp_tiles_cp),
// the dynamic shared memory grouped_smem<NT, W, -PF, HI, RMAX>() bytes.
template <int NT, int W, int S, int HI, int RMAX = 16>
__host__ __device__ constexpr int grouped_smem() {
    return (W * S * NT * 4 * HI * 4 > W * RMAX * NT * 16 * 4) ? W * S * NT * 4 * HI * 4 : W * RMAX * NT * 16 * 4;
}

constexpr float HAD_SCALE = 0.08838834764831845f;   // 1 / sqrt(128)
__device__ __forceinline__ void fwht128(float (&v)[4], int lane);
__device__ __forceinline__ float swiglu_act(float g, float u, float svg, float svu, float limit);

template <int CB, int NT, int W, int PF, int LO, int HI, int RMAX = 16>
__global__ void __launch_bounds__(W * 32) grouped_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    float* __restrict__ Z, int K, int N, int P, int SK, int maxm, int slots,
    const half* __restrict__ svh, void* __restrict__ out, int out_bf16, int out_stride = 0) {
    pdl_enter();
    const int u = blockIdx.x;
    if (u >= ucount[0]) return;
    const int MT = (maxm + 15) / 16;
    const int mtile = blockIdx.z % MT;
    const int split = (blockIdx.z / MT) % SK;
    const int mat = blockIdx.z / MT / SK;
    const half* X = mat ? X1 : X0;
    const int e = uids[u];
    if (e < 0) return;                    // prefill routing pads unused blocks with -1
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
    const int k2 = mat ? K2_1[e] : K2_0[e];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4;

    __shared__ int rows_sh[16];
    if (threadIdx.x < 16) {
        const int m = mtile * 16 + threadIdx.x;
        const int code = (threadIdx.x < RMAX && m < maxm) ? members[u * maxm + m] : -1;
        rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;
    const int r0 = rows_sh[g], r1 = (RMAX > 8) ? rows_sh[g + 8] : -1;
    const half* x0 = X + (size_t)(r0 < 0 ? 0 : r0) * K + 2 * t;
    const half* x1 = X + (size_t)(r1 < 0 ? 0 : r1) * K + 2 * t;

    const int per_split = KT / SK, per_warp = per_split / W;
    const int kt0 = split * per_split + warp * per_warp;
    const int nt0 = blockIdx.y * NT;
    extern __shared__ __align__(16) uint32_t dyn_sh[];
    constexpr int ring_words = PF < 0 ? -PF * NT * 4 * HI : 0;

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

    switch (k2) {
#define EXL3_CASE(K2_)                                                                                          \
    case K2_:                                                                                                   \
        if constexpr (K2_ >= LO && K2_ <= HI) {                                                                 \
            if constexpr (PF < 0)                                                                               \
                warp_tiles_cp<CB, K2_, NT, -PF, (RMAX <= 8)>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0 >= 0,    \
                                                             r1 >= 0, lane, acc, dyn_sh + warp * ring_words);   \
            else                                                                                                \
                warp_tiles<CB, K2_, NT, PF>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0 >= 0, r1 >= 0, lane, acc); \
        } else                                                                                                  \
            __trap();                                                                                           \
        break;
        EXL3_CASE(2) EXL3_CASE(3) EXL3_CASE(4) EXL3_CASE(5) EXL3_CASE(6) EXL3_CASE(7) EXL3_CASE(8)
        EXL3_CASE(9) EXL3_CASE(10) EXL3_CASE(11) EXL3_CASE(12) EXL3_CASE(13) EXL3_CASE(14) EXL3_CASE(15)
        EXL3_CASE(16)
#undef EXL3_CASE
        default:
            __trap();
    }

    float (*red)[RMAX][NT * 16];
    if constexpr (PF < 0) {
        __syncthreads();   // every warp is done with its ring, which red overlays
        red = reinterpret_cast<float (*)[RMAX][NT * 16]>(dyn_sh);
    } else {
        __shared__ float red_st[W][RMAX][NT * 16];
        red = red_st;
    }
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            if (g < RMAX) {
                red[warp][g][col] = acc[i][h][0];
                red[warp][g][col + 1] = acc[i][h][1];
            }
            if constexpr (RMAX > 8) {
                red[warp][g + 8][col] = acc[i][h][2];
                red[warp][g + 8][col + 1] = acc[i][h][3];
            }
        }
    __syncthreads();
    if constexpr (NT == 8) {
        if (svh != nullptr) {
            const int n0 = nt0 * 16 + 4 * lane;
            // Fused dense_out epilogue (SK == 1, mats == 1, NT * 16 == 128) with optional out_stride:
            // each warp finishes one or more rows' 128-wide block directly from red[][][], skipping
            // the Z roundtrip and dense_out_kernel launch (bit-exact with dense_out_kernel).
            const size_t stride = out_stride > 0 ? (size_t)out_stride : (size_t)N;
            for (int row = warp; row < RMAX; row += W) {
                const int r = rows_sh[row];
                if (r < 0) continue;
                float v[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = 4 * lane + j;
                    float s = red[0][row][col];
#pragma unroll
                    for (int w = 1; w < W; ++w) s += red[w][row][col];
                    v[j] = s;
                }
                fwht128(v, lane);
                const half* sv = svh + (size_t)(r % slots) * N + n0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float y = v[j] * HAD_SCALE * __half2float(sv[j]);
                    if (out_bf16)
                        reinterpret_cast<__nv_bfloat16*>(out)[(size_t)r * stride + n0 + j] = __float2bfloat16_rn(y);
                    else
                        reinterpret_cast<float*>(out)[(size_t)r * stride + n0 + j] = y;
                }
            }
            return;
        }
    }
    for (int idx = threadIdx.x; idx < RMAX * NT * 16; idx += W * 32) {
        const int row = idx / (NT * 16), col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = red[0][row][col];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][row][col];
        Z[(((size_t)mat * SK + split) * P + r) * N + nt0 * 16 + col] = s;
    }
}

template <int CB>
void grouped_launch(const void* x0, const void* x1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                    const int* k2_1, const int* uids, const int* ucount, const int* members, float* z, int K, int N,
                    int P, int SK, int maxm, int slots, int nexp_max, int mats, int nt, int warps, int pf, int lo,
                    int hi, int row_cap, const void* svh, void* out, int out_bf16, cudaStream_t stream,
                    int out_stride = 0) {
    const int MT = (maxm + 15) / 16;
    const int rmax = (MT == 1 && row_cap > 0 && row_cap <= 4) ? 4 : ((MT == 1 && row_cap > 0 && row_cap <= 8) ? 8 : 16);
    dim3 grid((unsigned)nexp_max, (unsigned)(N / (16 * nt)), (unsigned)(mats * SK * MT));
#define EXL3_LAUNCH_R(NT_, W_, PF_, LO_, HI_, RM_)                                                              \
    do {                                                                                                        \
        constexpr int smem_ = (PF_) < 0 ? grouped_smem<NT_, W_, -(PF_), HI_, RM_>() : 0;                        \
        pdl_launch(grouped_kernel<CB, NT_, W_, PF_, LO_, HI_, RM_>, grid, W_ * 32, smem_, stream,               \
            (const half*)x0, (const half*)x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, SK,      \
            maxm, slots, (const half*)svh, out, out_bf16, out_stride);                                          \
    } while (0)
#define EXL3_LAUNCH(NT_, W_, PF_, LO_, HI_)                                                                     \
    do {                                                                                                        \
        if constexpr ((PF_) < 0) {                                                                              \
            if (rmax == 4) EXL3_LAUNCH_R(NT_, W_, PF_, LO_, HI_, 4);                                            \
            else if (rmax == 8) EXL3_LAUNCH_R(NT_, W_, PF_, LO_, HI_, 8);                                       \
            else EXL3_LAUNCH_R(NT_, W_, PF_, LO_, HI_, 16);                                                     \
        } else {                                                                                                \
            EXL3_LAUNCH_R(NT_, W_, PF_, LO_, HI_, 16);                                                          \
        }                                                                                                       \
    } while (0)
#define EXL3_RANGES(NT_, W_, PF_)                                                                               \
    if (lo == 8 && hi == 8) EXL3_LAUNCH(NT_, W_, PF_, 8, 8);                                                    \
    else if (lo >= 2 && hi <= 8) EXL3_LAUNCH(NT_, W_, PF_, 2, 8);                                               \
    else if (lo >= 2 && hi <= 10) EXL3_LAUNCH(NT_, W_, PF_, 2, 10);                                             \
    else EXL3_LAUNCH(NT_, W_, PF_, 2, 16);
    if (nt == 8 && warps == 4 && pf == 1) { EXL3_RANGES(8, 4, 1) }
    else if (nt == 8 && warps == 4 && pf == 2) { EXL3_RANGES(8, 4, 2) }
    else if (nt == 4 && warps == 4 && pf == 2) { EXL3_RANGES(4, 4, 2) }
    else if (nt == 8 && warps == 4 && pf == -2) { EXL3_RANGES(8, 4, -2) }
    else if (nt == 4 && warps == 4 && pf == -2) { EXL3_RANGES(4, 4, -2) }
    else if (nt == 8 && warps == 4 && pf == -3) { EXL3_RANGES(8, 4, -3) }
    else { EXL3_CHECK(false, "unsupported tile setting"); }
#undef EXL3_RANGES
#undef EXL3_LAUNCH
#undef EXL3_LAUNCH_R
}

// Fused decode gate+up+SwiGLU+rot_in (FUSE_W13, SK == 1, NT == 8 = 128 cols):
// Runs w1 then w3 inside one CTA per (expert u, 128-col block), keeping register pressure identical
// to grouped_kernel, then performs fwht128 + SwiGLU + suh_d + fwht128 directly into xd (fp16),
// eliminating zup DRAM traffic and 40 exl3m_gateup launches per decode step.
template <int CB, int W, int PF, int LO, int HI, int RMAX = 16>
__global__ void __launch_bounds__(W * 32) grouped_gateup_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    int K, int N, int maxm, int slots, const half* __restrict__ svh_g, const half* __restrict__ svh_u,
    const half* __restrict__ suh_d, int suh_d_stride, float limit, half* __restrict__ xd) {
    pdl_enter();
    const int u = blockIdx.x;
    if (u >= ucount[0]) return;
    const int e = uids[u];
    if (e < 0) return;
    const int mtile = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4;
    const int nt0 = blockIdx.y * 8;

    __shared__ int rows_sh[16];
    if (threadIdx.x < 16) {
        const int m = mtile * 16 + threadIdx.x;
        const int code = (threadIdx.x < RMAX && m < maxm) ? members[u * maxm + m] : -1;
        rows_sh[threadIdx.x] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    if (rows_sh[0] < 0) return;
    const int r0 = rows_sh[g], r1 = (RMAX > 8) ? rows_sh[g + 8] : -1;
    const int per_warp = KT / W;
    const int kt0 = warp * per_warp;

    extern __shared__ __align__(16) uint32_t dyn_sh[];
    __shared__ float sum_g[RMAX][128];
    constexpr int ring_words = PF < 0 ? -PF * 8 * 4 * HI : 0;

    float acc[8][2][4];
    auto run_mat = [&](const half* X, const uint32_t* T, int k2) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;
        const half* x0 = X + (size_t)(r0 < 0 ? 0 : r0) * K + 2 * t;
        const half* x1 = X + (size_t)(r1 < 0 ? 0 : r1) * K + 2 * t;
        switch (k2) {
#define EXL3_GU_CASE(K2_)                                                                                           \
    case K2_:                                                                                                       \
        if constexpr (K2_ >= LO && K2_ <= HI) {                                                                     \
            if constexpr (PF < 0)                                                                                   \
                warp_tiles_cp<CB, K2_, 8, -PF, (RMAX <= 8), false>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0 >= 0,  \
                                                            r1 >= 0, lane, acc, dyn_sh + warp * ring_words);        \
            else                                                                                                    \
                warp_tiles<CB, K2_, 8, PF>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0 >= 0, r1 >= 0, lane, acc);     \
        } else                                                                                                      \
            __trap();                                                                                               \
        break;
            EXL3_GU_CASE(2) EXL3_GU_CASE(3) EXL3_GU_CASE(4) EXL3_GU_CASE(5)
            EXL3_GU_CASE(6) EXL3_GU_CASE(7) EXL3_GU_CASE(8)
#undef EXL3_GU_CASE
            default:
                __trap();
        }
    };

    // Pass 1: gate (w1)
    run_mat(X0, reinterpret_cast<const uint32_t*>(TP0[e]), K2_0[e]);
    float (*red)[RMAX][128];
    if constexpr (PF < 0) {
        __syncthreads();
        red = reinterpret_cast<float (*)[RMAX][128]>(dyn_sh);
    } else {
        __shared__ float red_st[W][RMAX][128];
        red = red_st;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            if (g < RMAX) {
                red[warp][g][col] = acc[i][h][0];
                red[warp][g][col + 1] = acc[i][h][1];
            }
            if constexpr (RMAX > 8) {
                red[warp][g + 8][col] = acc[i][h][2];
                red[warp][g + 8][col + 1] = acc[i][h][3];
            }
        }
    __syncthreads();
    for (int idx = threadIdx.x; idx < RMAX * 128; idx += W * 32) {
        const int row = idx >> 7, col = idx & 127;
        float s = red[0][row][col];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][row][col];
        sum_g[row][col] = s;
    }
    __syncthreads();

    // Pass 2: up (w3)
    run_mat(X1, reinterpret_cast<const uint32_t*>(TP1[e]), K2_1[e]);
    if constexpr (PF < 0) __syncthreads();
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            if (g < RMAX) {
                red[warp][g][col] = acc[i][h][0];
                red[warp][g][col + 1] = acc[i][h][1];
            }
            if constexpr (RMAX > 8) {
                red[warp][g + 8][col] = acc[i][h][2];
                red[warp][g + 8][col + 1] = acc[i][h][3];
            }
        }
    __syncthreads();

    // Fused epilogue: fwht128(g), fwht128(u), SwiGLU * suh_d, fwht128 -> xd (fp16)
    const int n0 = nt0 * 16 + 4 * lane;
    for (int row = warp; row < RMAX; row += W) {
        const int p = rows_sh[row];
        if (p < 0) continue;
        float gv[4], uv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = 4 * lane + j;
            gv[j] = sum_g[row][col];
            float s = red[0][row][col];
#pragma unroll
            for (int w = 1; w < W; ++w) s += red[w][row][col];
            uv[j] = s;
        }
        fwht128(gv, lane);
        fwht128(uv, lane);
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float act = swiglu_act(gv[j], uv[j], __half2float(svh_g[(size_t)e * N + n0 + j]),
                                         __half2float(svh_u[(size_t)e * N + n0 + j]), limit);
            v[j] = __fmul_rn(act, __half2float(suh_d[(size_t)e * suh_d_stride + n0 + j]));
        }
        fwht128(v, lane);
        half* o = xd + (size_t)p * N + n0;
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(__fmul_rn(v[j], HAD_SCALE));
    }
}

template <int CB>
void grouped_gateup_launch(const void* x0, const void* x1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                           const int* k2_1, const int* uids, const int* ucount, const int* members, int K, int N,
                           int maxm, int slots, int nexp_max, int pf, int hi, int row_cap, const void* svh_g,
                           const void* svh_u, const void* suh_d, int suh_d_stride, float limit, void* xd,
                           cudaStream_t stream) {
    const int MT = (maxm + 15) / 16;
    const int rmax = (MT == 1 && row_cap > 0 && row_cap <= 4) ? 4 : ((MT == 1 && row_cap > 0 && row_cap <= 8) ? 8 : 16);
    dim3 grid((unsigned)nexp_max, (unsigned)(N / 128), (unsigned)MT);
    EXL3_CHECK(N % 128 == 0 && (K / 16) % 4 == 0, "grouped_gateup: N % 128 == 0 and (K/16) % 4 == 0");
#define EXL3_GGU_R(PF_, HI_, R_)                                                                                    \
    do {                                                                                                            \
        constexpr int smem_ = (PF_) < 0 ? grouped_smem<8, 4, -(PF_), HI_, R_>() : 0;                                \
        auto k_ = grouped_gateup_kernel<CB, 4, PF_, 2, HI_, R_>;                                                    \
        if constexpr (smem_ > 48 * 1024)                                                                            \
            cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_);                           \
        pdl_launch(k_, grid, 128, smem_, stream, (const half*)x0, (const half*)x1, tp0, tp1, k2_0, k2_1, uids,      \
                   ucount, members, K, N, maxm, slots, (const half*)svh_g, (const half*)svh_u, (const half*)suh_d,  \
                   suh_d_stride, limit, (half*)xd);                                                                 \
    } while (0)
#define EXL3_GGU(PF_, HI_)                                                                                          \
    do {                                                                                                            \
        if constexpr ((PF_) < 0) {                                                                                  \
            if (rmax == 4) EXL3_GGU_R(PF_, HI_, 4);                                                                 \
            else if (rmax == 8) EXL3_GGU_R(PF_, HI_, 8);                                                            \
            else EXL3_GGU_R(PF_, HI_, 16);                                                                          \
        } else {                                                                                                    \
            EXL3_GGU_R(PF_, HI_, 16);                                                                               \
        }                                                                                                           \
    } while (0)
    if (pf == -2 && hi <= 8) { EXL3_GGU(-2, 8); }
    else if (pf == -3 && hi <= 8) { EXL3_GGU(-3, 8); }
    else if (pf == 2 && hi <= 8) { EXL3_GGU(2, 8); }
    else { EXL3_CHECK(false, "grouped_gateup: unsupported pf or hi > 8"); }
#undef EXL3_GGU
#undef EXL3_GGU_R
}

// ---------------------------------------------------------------- prefill: one decode per tile, MT m-tiles

// One warp's NT n-tiles over the WHOLE K range, for the MT 16-row m-tiles of its block: every trellis
// tile is decoded into mma fragments once and multiplied into all live m-tiles. grouped_kernel (the
// decode kernel) instead gives each 16-row m-tile its own program, which decodes -- and reads from
// DRAM -- the expert's weights again for every 16 rows of a prefill block.
template <int CB, int K2, int NT, int PF, int MT>
__device__ __forceinline__ void prefill_tiles(const uint32_t* __restrict__ T, int NTILES, int KT, int nt0,
                                              const half* __restrict__ X, int K, const int* rows_sh, int nmt,
                                              int lane, float (&acc)[MT][NT][2][4]) {
    constexpr int TW = Fmt<K2>::TW, LW = Fmt<K2>::LW;
    const LaneMap<K2> map(lane);
    const size_t kstride = (size_t)NTILES * TW;
    const uint32_t* tp = T + (size_t)nt0 * TW + lane;
    const int g = lane >> 2, t = lane & 3;
    const half* xr0[MT];
    const half* xr1[MT];
    bool ok0[MT], ok1[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int r0 = rows_sh[m * 16 + g], r1 = rows_sh[m * 16 + g + 8];
        ok0[m] = r0 >= 0;
        ok1[m] = r1 >= 0;
        xr0[m] = X + (size_t)(ok0[m] ? r0 : 0) * K + 2 * t;
        xr1[m] = X + (size_t)(ok1[m] ? r1 : 0) * K + 2 * t;
    }
    uint32_t pf[PF][NT][LW];
#pragma unroll
    for (int d = 0; d < PF; ++d)
        if (d < KT)
#pragma unroll
            for (int i = 0; i < NT; ++i) load_words<K2>(pf[d][i], tp + d * kstride + i * TW, lane);

    for (int ib = 0; ib < KT; ib += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            const int it = ib + d;
            if (it < KT) {
                uint32_t b[NT][2][2];
#pragma unroll
                for (int i = 0; i < NT; ++i) decode_tile<CB, K2>(pf[d][i], map, lane, b[i][0], b[i][1]);
                if (it + PF < KT)
#pragma unroll
                    for (int i = 0; i < NT; ++i)
                        load_words<K2>(pf[d][i], tp + (size_t)(it + PF) * kstride + i * TW, lane);
                const int k = it * 16;
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < nmt) {
                        uint32_t a[4] = {load_pair(xr0[m] + k, ok0[m]), load_pair(xr1[m] + k, ok1[m]),
                                         load_pair(xr0[m] + k + 8, ok0[m]), load_pair(xr1[m] + k + 8, ok1[m])};
#pragma unroll
                        for (int i = 0; i < NT; ++i) {
                            mma16816(acc[m][i][0], a, b[i][0]);
                            mma16816(acc[m][i][1], a, b[i][1]);
                        }
                    }
                }
            }
        }
    }
}

// Program (n block, routing block u, matrix): MT*16 member rows of one arena slot times the warps' NT
// n-tiles each. Members are build_routing's block (row*32 + k codes, -1 padding at the end), so the
// live rows of a block are a prefix and m-tiles past it are skipped. No split-K: Z is [mats, P, N].
template <int CB, int NT, int W, int PF, int MT, int LO, int HI>
__global__ void __launch_bounds__(W * 32) prefill_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    float* __restrict__ Z, int K, int N, int P, int slots) {
    pdl_enter();
    const int u = blockIdx.y;
    if (u >= ucount[0]) return;
    const int e = uids[u];
    if (e < 0) return;
    const int mat = blockIdx.z;
    __shared__ int rows_sh[MT * 16];
    for (int i = threadIdx.x; i < MT * 16; i += W * 32) {
        const int code = members[(size_t)u * MT * 16 + i];
        rows_sh[i] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    int nmt = 0;
#pragma unroll
    for (int m = 0; m < MT; ++m)
        if (rows_sh[m * 16] >= 0) nmt = m + 1;
    if (nmt == 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = N >> 4, KT = K >> 4;
    const int nt0 = (blockIdx.x * W + warp) * NT;
    if (nt0 >= NTILES) return;
    const half* X = mat ? X1 : X0;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
    const int k2 = mat ? K2_1[e] : K2_0[e];

    float acc[MT][NT][2][4];
#pragma unroll
    for (int m = 0; m < MT; ++m)
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][i][h][c] = 0.f;

    switch (k2) {
#define EXL3_PCASE(K2_)                                                                                         \
    case K2_:                                                                                                   \
        if constexpr (K2_ >= LO && K2_ <= HI)                                                                   \
            prefill_tiles<CB, K2_, NT, PF, MT>(T, NTILES, KT, nt0, X, K, rows_sh, nmt, lane, acc);              \
        else                                                                                                    \
            __trap();                                                                                           \
        break;
        EXL3_PCASE(2) EXL3_PCASE(3) EXL3_PCASE(4) EXL3_PCASE(5) EXL3_PCASE(6) EXL3_PCASE(7) EXL3_PCASE(8)
        EXL3_PCASE(9) EXL3_PCASE(10)
#undef EXL3_PCASE
        default:
            __trap();
    }

    float* Zm = Z + (size_t)mat * P * N;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m >= nmt) break;
        const int r0 = rows_sh[m * 16 + g], r1 = rows_sh[m * 16 + g + 8];
#pragma unroll
        for (int i = 0; i < NT; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = (nt0 + i) * 16 + h * 8 + 2 * t;
                if (r0 >= 0)
                    *reinterpret_cast<float2*>(Zm + (size_t)r0 * N + col) = make_float2(acc[m][i][h][0], acc[m][i][h][1]);
                if (r1 >= 0)
                    *reinterpret_cast<float2*>(Zm + (size_t)r1 * N + col) = make_float2(acc[m][i][h][2], acc[m][i][h][3]);
            }
    }
}

template <int CB>
void prefill_launch(const void* x0, const void* x1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                    const int* k2_1, const int* uids, const int* ucount, const int* members, float* z, int K, int N,
                    int P, int slots, int nblocks, int mats, int bm, int nt, int warps, int pf, int lo, int hi,
                    cudaStream_t stream) {
    EXL3_CHECK(lo >= 2 && hi <= 8, "prefill kernel is built for 1- to 4-bit trellis (K2 2..8)");
    const int ntiles = N / 16;
#define EXL3_PLAUNCH(NT_, W_, PF_, MT_)                                                                         \
    {                                                                                                           \
        dim3 grid((unsigned)((ntiles + NT_ * W_ - 1) / (NT_ * W_)), (unsigned)nblocks, (unsigned)mats);         \
        pdl_launch(prefill_kernel<CB, NT_, W_, PF_, MT_, 2, 8>, grid, W_ * 32, 0, stream,                               \
            (const half*)x0, (const half*)x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, slots);  \
    }
    if (bm == 64 && nt == 4 && warps == 4 && pf == 2) EXL3_PLAUNCH(4, 4, 2, 4)
    else if (bm == 64 && nt == 2 && warps == 4 && pf == 2) EXL3_PLAUNCH(2, 4, 2, 4)
    else if (bm == 64 && nt == 4 && warps == 2 && pf == 2) EXL3_PLAUNCH(4, 2, 2, 4)
    else if (bm == 64 && nt == 2 && warps == 8 && pf == 2) EXL3_PLAUNCH(2, 8, 2, 4)
    else if (bm == 32 && nt == 4 && warps == 4 && pf == 2) EXL3_PLAUNCH(4, 4, 2, 2)
    else if (bm == 32 && nt == 8 && warps == 4 && pf == 2) EXL3_PLAUNCH(8, 4, 2, 2)
    else if (bm == 64 && nt == 4 && warps == 4 && pf == 3) EXL3_PLAUNCH(4, 4, 3, 4)
    else if (bm == 32 && nt == 2 && warps == 4 && pf == 2) EXL3_PLAUNCH(2, 4, 2, 2)
    else if (bm == 32 && nt == 4 && warps == 2 && pf == 2) EXL3_PLAUNCH(4, 2, 2, 2)
    else if (bm == 32 && nt == 2 && warps == 8 && pf == 2) EXL3_PLAUNCH(2, 8, 2, 2)
    else if (bm == 32 && nt == 4 && warps == 8 && pf == 2) EXL3_PLAUNCH(4, 8, 2, 2)
    else if (bm == 32 && nt == 4 && warps == 4 && pf == 3) EXL3_PLAUNCH(4, 4, 3, 2)
    else if (bm == 32 && nt == 4 && warps == 4 && pf == 4) EXL3_PLAUNCH(4, 4, 4, 2)
    else if (bm == 48 && nt == 4 && warps == 4 && pf == 2) EXL3_PLAUNCH(4, 4, 2, 3)
    else if (bm == 16 && nt == 8 && warps == 4 && pf == 2) EXL3_PLAUNCH(8, 4, 2, 1)
    else if (bm == 16 && nt == 4 && warps == 4 && pf == 2) EXL3_PLAUNCH(4, 4, 2, 1)
    else EXL3_CHECK(false, "unsupported prefill tile setting");
#undef EXL3_PLAUNCH
}

// ---------------------------------------------------------------- prefill: tiles decoded once a block, shared through smem

// prefill_kernel decodes an expert's trellis once for the MT m-tiles of a warp -- and MT is 2: the
// 32-row routing block of the 2026-10-08 sweep, where 4 m-tiles' accumulators cut occupancy. An
// expert with ~100 rows in a 2,048-row chunk is therefore decoded three or four times, and the
// decode (integer ALU: the codebook hash, the bit windows), not the mma and not the DRAM bytes, is
// where a GLM prefill MoE layer's ~29 ms went (2026-10-20). Here a block owns
// BM = W * MTW * 16 rows of one routing block and NTB n-tiles. Each k-step the warps decode the
// step's KS x NTB tiles between them -- TPW tiles a warp -- into shared memory, and every warp
// multiplies all of them into its own MTW m-tiles: the trellis is decoded once for BM rows. A is
// read from global memory (L2) per warp as before. Two stages, one __syncthreads a step. The
// same k order and the same mma chain per accumulator as prefill_kernel, so the outputs are
// bit-identical to it (tools/bench_exl3_prefill.py checks).
// PROBE (bench-only, exl3m_prefill_smem_probe): 1 = trellis loads + decode + smem stores, with the
// mma loop replaced by a cheap smem checksum (no A loads, no tensor cores); 2 = A loads + mma on a
// constant tile (no trellis loads, no decode). The two probes bracket where a layer's time goes --
// if probe1 + probe2 ~= the full kernel, the load/decode side and the mma side are serialized.
// PROBE = 0 is the shipped kernel, byte for byte.
template <int CB, int K2, int W, int MTW, int NTB, int PF, int PROBE = 0>
__device__ __forceinline__ void smem_tiles(const uint32_t* __restrict__ T, int NTILES, int KT, int ntb0,
                                           const half* __restrict__ X, int K, const int* rows_sh, int nmt,
                                           int warp, int lane, uint32_t* Bs, float (&acc)[MTW][NTB][2][4]) {
    constexpr int TW = Fmt<K2>::TW, LW = Fmt<K2>::LW;
    constexpr int KS = (W >= NTB) ? W / NTB : 1;          // k-tiles a step
    constexpr int TPW = (NTB > W) ? NTB / W : 1;          // tiles a warp decodes a step
    constexpr int TILES = KS * NTB;                       // tiles a step
    constexpr int STAGE = TILES * 32 * 4;                 // uint32 words a stage
    static_assert(W * TPW == TILES, "the warps must cover a step's tiles exactly");
    const LaneMap<K2> map(lane);
    const size_t kstride = (size_t)NTILES * TW;
    const int g = lane >> 2, t = lane & 3;
    const int NS = KT / KS;                               // steps (the launcher checks KT % KS == 0)
    // This warp's tiles of a step: ti = warp * TPW + j is k-tile ti / NTB of the step, n-tile ti % NTB.
    const uint32_t* tp[TPW];
#pragma unroll
    for (int j = 0; j < TPW; ++j) {
        const int ti = warp * TPW + j;
        tp[j] = T + ((size_t)(ti / NTB) * NTILES + ntb0 + (ti % NTB)) * TW + lane;
    }
    const int m0 = warp * MTW;
    const half* xr0[MTW];
    const half* xr1[MTW];
    bool ok0[MTW], ok1[MTW];
#pragma unroll
    for (int m = 0; m < MTW; ++m) {
        const int r0 = rows_sh[(m0 + m) * 16 + g], r1 = rows_sh[(m0 + m) * 16 + g + 8];
        ok0[m] = r0 >= 0;
        ok1[m] = r1 >= 0;
        xr0[m] = X + (size_t)(ok0[m] ? r0 : 0) * K + 2 * t;
        xr1[m] = X + (size_t)(ok1[m] ? r1 : 0) * K + 2 * t;
    }
    const int nmw = min(max(nmt - m0, 0), MTW);           // this warp's live m-tiles

    uint32_t chk = 0;                                     // PROBE 1: keeps the smem stores observable
    auto consume = [&](int stage, int s) {
        const uint32_t* st = Bs + stage * STAGE;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            const int k = (s * KS + kk) * 16;
#pragma unroll
            for (int m = 0; m < MTW; ++m) {
                if (m < nmw) {
                    if constexpr (PROBE == 1) {
#pragma unroll
                        for (int n = 0; n < NTB; ++n) {
                            const uint4 v = *reinterpret_cast<const uint4*>(st + ((kk * NTB + n) * 32 + lane) * 4);
                            chk ^= v.x ^ v.w;
                        }
                    } else {
                    uint32_t a[4] = {load_pair(xr0[m] + k, ok0[m]), load_pair(xr1[m] + k, ok1[m]),
                                     load_pair(xr0[m] + k + 8, ok0[m]), load_pair(xr1[m] + k + 8, ok1[m])};
#pragma unroll
                    for (int n = 0; n < NTB; ++n) {
                        const uint4 v = *reinterpret_cast<const uint4*>(st + ((kk * NTB + n) * 32 + lane) * 4);
                        const uint32_t b0[2] = {v.x, v.y}, b1[2] = {v.z, v.w};
                        mma16816(acc[m][n][0], a, b0);
                        mma16816(acc[m][n][1], a, b1);
                    }
                    }
                }
            }
        }
    };
    auto store = [&](int stage, const uint32_t (&b)[TPW][4]) {
        uint32_t* st = Bs + stage * STAGE;
#pragma unroll
        for (int j = 0; j < TPW; ++j)
            *reinterpret_cast<uint4*>(st + ((warp * TPW + j) * 32 + lane) * 4) = make_uint4(b[j][0], b[j][1], b[j][2], b[j][3]);
    };

    // Trellis words PF steps ahead: step q's words sit in slot q % PF.
    uint32_t pf[PF][TPW][LW];
#pragma unroll
    for (int d = 0; d < PF; ++d)
        if (d < NS && PROBE != 2)
#pragma unroll
            for (int j = 0; j < TPW; ++j) load_words<K2>(pf[d][j], tp[j] + (size_t)d * KS * kstride, lane);
    {
        uint32_t b[TPW][4];
#pragma unroll
        for (int j = 0; j < TPW; ++j) {
            if constexpr (PROBE == 2) {
                b[j][0] = b[j][1] = b[j][2] = b[j][3] = 0x3c003c00u;   // half2 (1, 1)
            } else {
                uint32_t b0[2], b1[2];
                decode_tile<CB, K2>(pf[0][j], map, lane, b0, b1);
                b[j][0] = b0[0]; b[j][1] = b0[1]; b[j][2] = b1[0]; b[j][3] = b1[1];
            }
        }
        if (PF < NS && PROBE != 2)
#pragma unroll
            for (int j = 0; j < TPW; ++j) load_words<K2>(pf[0][j], tp[j] + (size_t)PF * KS * kstride, lane);
        store(0, b);
    }
    __syncthreads();
    // Step q is decoded while step q - 1 is multiplied; q runs 1 .. NS - 1 in groups of PF so the
    // slot (q % PF == (d + 1) % PF) is a compile-time index.
    for (int qb = 1; qb < NS; qb += PF) {
#pragma unroll
        for (int d = 0; d < PF; ++d) {
            const int q = qb + d;
            if (q < NS) {
                uint32_t b[TPW][4];
#pragma unroll
                for (int j = 0; j < TPW; ++j) {
                    if constexpr (PROBE == 2) {
                        b[j][0] = b[j][1] = b[j][2] = b[j][3] = 0x3c003c00u;
                    } else {
                        uint32_t b0[2], b1[2];
                        decode_tile<CB, K2>(pf[(d + 1) % PF][j], map, lane, b0, b1);
                        b[j][0] = b0[0]; b[j][1] = b0[1]; b[j][2] = b1[0]; b[j][3] = b1[1];
                    }
                }
                if (q + PF < NS && PROBE != 2)
#pragma unroll
                    for (int j = 0; j < TPW; ++j)
                        load_words<K2>(pf[(d + 1) % PF][j], tp[j] + (size_t)(q + PF) * KS * kstride, lane);
                consume((q - 1) & 1, q - 1);
                store(q & 1, b);
                __syncthreads();
            }
        }
    }
    consume((NS - 1) & 1, NS - 1);
    if constexpr (PROBE == 1) acc[0][0][0][0] += (float)(chk & 1u);
}

// smem_tiles with the raw trellis words staged global -> shared by cp.async, S steps deep, instead
// of the PF-deep register pipeline. The register path gives a warp PF steps of load lookahead and
// stalls at first use in decode; cp.async issues the copy without a consuming register, so the
// lookahead deepens to S at no register cost and the wait moves to an explicit cp_wait a step
// ahead of use. Decode order, store order and the mma chain are smem_tiles' exactly, so the output
// is bit-identical to it (tools/bench_exl3_prefill.py checks `vs first`). Each warp copies, decodes
// and consumes only its own TPW tiles' slots of Ws, so no barrier guards Ws beyond the per-thread
// cp_wait; one commit group per step keeps the wait count exact (empty groups near the end included).
template <int CB, int K2, int W, int MTW, int NTB, int S>
__device__ __forceinline__ void smem_tiles_ca(const uint32_t* __restrict__ T, int NTILES, int KT, int ntb0,
                                              const half* __restrict__ X, int K, const int* rows_sh, int nmt,
                                              int warp, int lane, uint32_t* Bs, uint32_t* Ws,
                                              float (&acc)[MTW][NTB][2][4]) {
    constexpr int TW = Fmt<K2>::TW, LW = Fmt<K2>::LW;
    static_assert(LW == 1, "smem_tiles_ca assumes one trellis word a lane (K2 <= 8)");
    static_assert(S >= 2, "smem_tiles_ca needs at least 2 stages");
    constexpr int KS = (W >= NTB) ? W / NTB : 1;          // k-tiles a step
    constexpr int TPW = (NTB > W) ? NTB / W : 1;          // tiles a warp handles a step
    constexpr int TILES = KS * NTB;                       // tiles a step
    constexpr int STAGE = TILES * 32 * 4;                 // decoded uint32 words a stage (Bs)
    constexpr int WSTG = TILES * 32;                      // raw uint32 words a stage (Ws)
    static_assert(W * TPW == TILES, "the warps must cover a step's tiles exactly");
    const LaneMap<K2> map(lane);
    const size_t kstride = (size_t)NTILES * TW;
    const int g = lane >> 2, t = lane & 3;
    const int NS = KT / KS;
    const uint32_t* tp[TPW];
    uint32_t* ws[TPW];                                    // this warp's lane slot per tile, stage 0
#pragma unroll
    for (int j = 0; j < TPW; ++j) {
        const int ti = warp * TPW + j;
        tp[j] = T + ((size_t)(ti / NTB) * NTILES + ntb0 + (ti % NTB)) * TW + lane;
        ws[j] = Ws + ti * 32 + lane;
    }
    const int m0 = warp * MTW;
    const half* xr0[MTW];
    const half* xr1[MTW];
    bool ok0[MTW], ok1[MTW];
#pragma unroll
    for (int m = 0; m < MTW; ++m) {
        const int r0 = rows_sh[(m0 + m) * 16 + g], r1 = rows_sh[(m0 + m) * 16 + g + 8];
        ok0[m] = r0 >= 0;
        ok1[m] = r1 >= 0;
        xr0[m] = X + (size_t)(ok0[m] ? r0 : 0) * K + 2 * t;
        xr1[m] = X + (size_t)(ok1[m] ? r1 : 0) * K + 2 * t;
    }
    const int nmw = min(max(nmt - m0, 0), MTW);

    // The A loads stay at the head of each consume: prefetching step s + 1's A words one step
    // ahead in registers measured NO change at 4,096 rows (ca:4x1x8x4 41.2-42.7 ms both ways,
    // 2026-10-23) -- L2 and the step's own mma slack already hide them. Kept simple on purpose.
    auto consume = [&](int stage, int s) {
        const uint32_t* st = Bs + stage * STAGE;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk) {
            const int k = (s * KS + kk) * 16;
#pragma unroll
            for (int m = 0; m < MTW; ++m) {
                if (m < nmw) {
                    uint32_t a[4] = {load_pair(xr0[m] + k, ok0[m]), load_pair(xr1[m] + k, ok1[m]),
                                     load_pair(xr0[m] + k + 8, ok0[m]), load_pair(xr1[m] + k + 8, ok1[m])};
#pragma unroll
                    for (int n = 0; n < NTB; ++n) {
                        const uint4 v = *reinterpret_cast<const uint4*>(st + ((kk * NTB + n) * 32 + lane) * 4);
                        const uint32_t b0[2] = {v.x, v.y}, b1[2] = {v.z, v.w};
                        mma16816(acc[m][n][0], a, b0);
                        mma16816(acc[m][n][1], a, b1);
                    }
                }
            }
        }
    };
    auto store = [&](int stage, const uint32_t (&b)[TPW][4]) {
        uint32_t* st = Bs + stage * STAGE;
#pragma unroll
        for (int j = 0; j < TPW; ++j)
            *reinterpret_cast<uint4*>(st + ((warp * TPW + j) * 32 + lane) * 4) = make_uint4(b[j][0], b[j][1], b[j][2], b[j][3]);
    };
    // One commit group per step, issued S - 1 steps ahead; lanes past the tile's TW words copy
    // nothing (decode masks them to 0 at read, as load_words does).
    auto issue = [&](int q) {
        if (q < NS && lane < TW)
#pragma unroll
            for (int j = 0; j < TPW; ++j) cp_async4(ws[j] + (q % S) * WSTG, tp[j] + (size_t)q * KS * kstride);
        cp_commit();
    };
    auto decode = [&](int q, uint32_t (&b)[TPW][4]) {
#pragma unroll
        for (int j = 0; j < TPW; ++j) {
            uint32_t w[1];
            w[0] = (lane < TW) ? ws[j][(q % S) * WSTG] : 0u;
            uint32_t b0[2], b1[2];
            decode_tile<CB, K2>(w, map, lane, b0, b1);
            b[j][0] = b0[0]; b[j][1] = b0[1]; b[j][2] = b1[0]; b[j][3] = b1[1];
        }
    };

    for (int d = 0; d < S - 1; ++d) issue(d);
    {
        cp_wait<S - 2>();
        uint32_t b[TPW][4];
        decode(0, b);
        issue(S - 1);
        store(0, b);
    }
    __syncthreads();
    for (int q = 1; q < NS; ++q) {
        cp_wait<S - 2>();
        uint32_t b[TPW][4];
        decode(q, b);
        issue(q + S - 1);
        consume((q - 1) & 1, q - 1);
        store(q & 1, b);
        __syncthreads();
    }
    consume((NS - 1) & 1, NS - 1);
}

// The cp.async variant's raw-word staging buffer, allocated only when its branch is live so the
// shipped MODE 0 kernel's shared-memory footprint is untouched.
template <int MODE, int WORDS>
__device__ __forceinline__ uint32_t* ws_buf() {
    if constexpr (MODE <= -2) {
        __shared__ __align__(16) uint32_t Ws[WORDS];
        return Ws;
    } else {
        return nullptr;
    }
}

// Program (n block of NTB tiles, routing block u, matrix): BM = W * MTW * 16 member rows of one arena
// slot times NTB * 16 columns. Members as prefill_kernel's (build_routing's block, -1 padded).
// MODE 0: smem_tiles, the shipped kernel. MODE 1/2: its probes (exl3m_prefill_smem_probe).
// MODE -S (S >= 2): smem_tiles_ca with S cp.async stages (exl3m_prefill_smem_ca).
template <int CB, int W, int MTW, int NTB, int PF, int LO, int HI, int MODE = 0>
__global__ void __launch_bounds__(W * 32) prefill_smem_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    float* __restrict__ Z, int K, int N, int P, int slots) {
    pdl_enter();
    constexpr int BM = W * MTW * 16;
    constexpr int KS = (W >= NTB) ? W / NTB : 1;
    constexpr int STAGE = KS * NTB * 32 * 4;
    __shared__ __align__(16) uint32_t Bs[2 * STAGE];
    uint32_t* Ws = ws_buf<MODE, (MODE <= -2 ? -MODE : 1) * KS * NTB * 32>();   // raw words, MODE -S only
    __shared__ int rows_sh[BM];
    const int u = blockIdx.y;
    if (u >= ucount[0]) return;
    const int e = uids[u];
    if (e < 0) return;
    const int mat = blockIdx.z;
    for (int i = threadIdx.x; i < BM; i += W * 32) {
        const int code = members[(size_t)u * BM + i];
        rows_sh[i] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    int nmt = 0;
#pragma unroll
    for (int m = 0; m < W * MTW; ++m)
        if (rows_sh[m * 16] >= 0) nmt = m + 1;
    if (nmt == 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = N >> 4, KT = K >> 4;
    const int ntb0 = blockIdx.x * NTB;
    if (ntb0 >= NTILES) return;
    const half* X = mat ? X1 : X0;
    const uint32_t* T = reinterpret_cast<const uint32_t*>(mat ? TP1[e] : TP0[e]);
    const int k2 = mat ? K2_1[e] : K2_0[e];

    float acc[MTW][NTB][2][4];
#pragma unroll
    for (int m = 0; m < MTW; ++m)
#pragma unroll
        for (int i = 0; i < NTB; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[m][i][h][c] = 0.f;

    switch (k2) {
#define EXL3_SCASE(K2_)                                                                                         \
    case K2_:                                                                                                   \
        if constexpr (K2_ >= LO && K2_ <= HI && MODE <= -2)                                                     \
            smem_tiles_ca<CB, K2_, W, MTW, NTB, (MODE <= -2 ? -MODE : 2)>(T, NTILES, KT, ntb0, X, K, rows_sh,   \
                                                                          nmt, warp, lane, Bs, Ws, acc);        \
        else if constexpr (K2_ >= LO && K2_ <= HI)                                                              \
            smem_tiles<CB, K2_, W, MTW, NTB, PF, (MODE >= 0 ? MODE : 0)>(T, NTILES, KT, ntb0, X, K, rows_sh,    \
                                                                         nmt, warp, lane, Bs, acc);             \
        else                                                                                                    \
            __trap();                                                                                           \
        break;
        EXL3_SCASE(2) EXL3_SCASE(3) EXL3_SCASE(4) EXL3_SCASE(5) EXL3_SCASE(6) EXL3_SCASE(7) EXL3_SCASE(8)
        EXL3_SCASE(9) EXL3_SCASE(10)
#undef EXL3_SCASE
        default:
            __trap();
    }

    float* Zm = Z + (size_t)mat * P * N;
#pragma unroll
    for (int m = 0; m < MTW; ++m) {
        const int mt = warp * MTW + m;
        if (mt >= nmt) break;
        const int r0 = rows_sh[mt * 16 + g], r1 = rows_sh[mt * 16 + g + 8];
#pragma unroll
        for (int i = 0; i < NTB; ++i)
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = (ntb0 + i) * 16 + h * 8 + 2 * t;
                if (r0 >= 0)
                    *reinterpret_cast<float2*>(Zm + (size_t)r0 * N + col) = make_float2(acc[m][i][h][0], acc[m][i][h][1]);
                if (r1 >= 0)
                    *reinterpret_cast<float2*>(Zm + (size_t)r1 * N + col) = make_float2(acc[m][i][h][2], acc[m][i][h][3]);
            }
    }
}

template <int CB>
void prefill_smem_launch(const void* x0, const void* x1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                         const int* k2_1, const int* uids, const int* ucount, const int* members, float* z, int K,
                         int N, int P, int slots, int nblocks, int mats, int warps, int mtw, int ntb, int pf, int lo,
                         int hi, cudaStream_t stream) {
    EXL3_CHECK(lo >= 2 && hi <= 8, "prefill kernel is built for 1- to 4-bit trellis (K2 2..8)");
    const int ntiles = N / 16;
    EXL3_CHECK(ntiles % ntb == 0, "N must be a multiple of 16 * NTB");
#define EXL3_SLAUNCH(W_, MTW_, NTB_, PF_)                                                                       \
    {                                                                                                           \
        constexpr int KS_ = (W_ >= NTB_) ? W_ / NTB_ : 1;                                                       \
        EXL3_CHECK((K / 16) % KS_ == 0, "K must be a multiple of 16 * KS");                                     \
        dim3 grid((unsigned)(ntiles / NTB_), (unsigned)nblocks, (unsigned)mats);                                \
        pdl_launch(prefill_smem_kernel<CB, W_, MTW_, NTB_, PF_, 2, 8>, grid, W_ * 32, 0, stream,                        \
            (const half*)x0, (const half*)x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, slots);  \
    }
    if (warps == 8 && mtw == 1 && ntb == 8 && pf == 2) EXL3_SLAUNCH(8, 1, 8, 2)
    else if (warps == 8 && mtw == 1 && ntb == 8 && pf == 3) EXL3_SLAUNCH(8, 1, 8, 3)
    else if (warps == 8 && mtw == 2 && ntb == 8 && pf == 2) EXL3_SLAUNCH(8, 2, 8, 2)
    else if (warps == 4 && mtw == 2 && ntb == 8 && pf == 2) EXL3_SLAUNCH(4, 2, 8, 2)
    else if (warps == 4 && mtw == 1 && ntb == 8 && pf == 2) EXL3_SLAUNCH(4, 1, 8, 2)
    else if (warps == 8 && mtw == 1 && ntb == 4 && pf == 2) EXL3_SLAUNCH(8, 1, 4, 2)
    else if (warps == 8 && mtw == 2 && ntb == 4 && pf == 2) EXL3_SLAUNCH(8, 2, 4, 2)
    else if (warps == 16 && mtw == 1 && ntb == 8 && pf == 2) EXL3_SLAUNCH(16, 1, 8, 2)
    else if (warps == 16 && mtw == 1 && ntb == 4 && pf == 2) EXL3_SLAUNCH(16, 1, 4, 2)
    else if (warps == 4 && mtw == 1 && ntb == 16 && pf == 2) EXL3_SLAUNCH(4, 1, 16, 2)
    else if (warps == 8 && mtw == 1 && ntb == 16 && pf == 2) EXL3_SLAUNCH(8, 1, 16, 2)
    else EXL3_CHECK(false, "unsupported smem prefill tile setting");
#undef EXL3_SLAUNCH
}

// smem prefill with MODE != 0: the probes (mode 1/2) and the cp.async stage depths (mode -S).
// Instantiated for the serving-shaped tiles only, to bound compile time.
template <int CB>
void prefill_smem_mode_launch(const void* x0, const void* x1, const int64_t* tp0, const int64_t* tp1,
                              const int* k2_0, const int* k2_1, const int* uids, const int* ucount,
                              const int* members, float* z, int K, int N, int P, int slots, int nblocks, int mats,
                              int warps, int mtw, int ntb, int mode, cudaStream_t stream) {
    const int ntiles = N / 16;
    EXL3_CHECK(ntiles % ntb == 0, "N must be a multiple of 16 * NTB");
#define EXL3_MLAUNCH(W_, MTW_, NTB_, MODE_)                                                                     \
    {                                                                                                           \
        constexpr int KS_ = (W_ >= NTB_) ? W_ / NTB_ : 1;                                                       \
        EXL3_CHECK((K / 16) % KS_ == 0, "K must be a multiple of 16 * KS");                                     \
        dim3 grid((unsigned)(ntiles / NTB_), (unsigned)nblocks, (unsigned)mats);                                \
        pdl_launch(prefill_smem_kernel<CB, W_, MTW_, NTB_, 2, 2, 8, MODE_>, grid, W_ * 32, 0, stream,                   \
            (const half*)x0, (const half*)x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, slots);  \
    }
#define EXL3_MODES(W_, MTW_, NTB_)                                                                              \
    if (mode == 1) EXL3_MLAUNCH(W_, MTW_, NTB_, 1)                                                              \
    else if (mode == 2) EXL3_MLAUNCH(W_, MTW_, NTB_, 2)                                                         \
    else if (mode == -3) EXL3_MLAUNCH(W_, MTW_, NTB_, -3)                                                       \
    else if (mode == -4) EXL3_MLAUNCH(W_, MTW_, NTB_, -4)                                                       \
    else if (mode == -6) EXL3_MLAUNCH(W_, MTW_, NTB_, -6)                                                       \
    else if (mode == -8) EXL3_MLAUNCH(W_, MTW_, NTB_, -8)                                                       \
    else if (mode == -12) EXL3_MLAUNCH(W_, MTW_, NTB_, -12)                                                     \
    else EXL3_CHECK(false, "smem prefill mode must be 1, 2 (probes) or -3/-4/-6/-8/-12 (cp.async stages)");
    if (warps == 4 && mtw == 1 && ntb == 8) { EXL3_MODES(4, 1, 8) }
    else if (warps == 8 && mtw == 1 && ntb == 8) { EXL3_MODES(8, 1, 8) }
    else EXL3_CHECK(false, "smem prefill modes are built for the 4x1x8 and 8x1x8 tiles");
#undef EXL3_MODES
#undef EXL3_MLAUNCH
}

// smem prefill for an arena of mixed widths (a version-2 pack): codebook CB, trellis widths of 2 to
// HI / 2 bits per slot (k2_0 / k2_1), the serving tile 4x1x8 with 4 cp.async stages. A separate
// instantiation, so prefill_smem_mode_launch's mul1 2-3-bit kernel keeps its registers and bits.
template <int CB, int HI>
void prefill_smem_cb_launch(const void* x0, const void* x1, const int64_t* tp0, const int64_t* tp1,
                            const int* k2_0, const int* k2_1, const int* uids, const int* ucount, const int* members,
                            float* z, int K, int N, int P, int slots, int nblocks, int mats, cudaStream_t stream) {
    constexpr int W = 4, MTW = 1, NTB = 8, KS = W / NTB > 0 ? W / NTB : 1;
    EXL3_CHECK((N / 16) % NTB == 0, "N must be a multiple of 16 * NTB");
    EXL3_CHECK((K / 16) % KS == 0, "K must be a multiple of 16 * KS");
    dim3 grid((unsigned)((N / 16) / NTB), (unsigned)nblocks, (unsigned)mats);
    pdl_launch(prefill_smem_kernel<CB, W, MTW, NTB, 2, 2, HI, -4>, grid, W * 32, 0, stream, 
        (const half*)x0, (const half*)x1, tp0, tp1, k2_0, k2_1, uids, ucount, members, z, K, N, P, slots);
}

// ---------------------------------------------------------------- prefill: the fat tile (MiaAI's E3 / TensorFold's fat kernel)
//
// Program (128-column block, routing block u): FAT_MB * 16 = 64 member rows x NS streams of 128
// columns. The trellis words and the member rows are staged global -> shared by 16-byte cp.async,
// FAT_STAGES deep, K advancing 32 a stage. Each warp owns one 16-column block of each stream: it
// decodes that tile once a k16 step into mma B fragments (lane l holding word l, as the register
// path) and multiplies them into every m-block, whose A fragments come by ldmatrix from the
// swizzled row stage. A decoded tile thus serves 64 rows from registers, where smem_tiles stores
// every decoded tile to shared memory and each warp reads all NTB of them back for its 16 rows, with
// its A operands as 4-byte global loads. The operands and the k order of each (16-row block, n8)
// accumulation are smem_tiles': the outputs are bit-identical (CHECK=1 glm_bench_moe --prefill).
// Measured there (2,048 rows x top-8 over 128 3-bit experts, one GB10, 2026-10-30): gate+up 11.5 ->
// 6.5 ms, down 5.6 -> 3.1 (smem 4x1x8 at cp.async depth 4 -> fat); the pair's 8K prefill 18.29 ->
// 15.82 s with the epilogue fused (EPI below). 2 CTAs an SM (launch bounds), ~44-48 KB of shared
// memory each at K2 6 / 8.
// Streams: NS = 2 as two matrices over the same columns, each with its own rotated input (gate /
// up: TP0 / X0 and TP1 / X1, NB_STRIDE 0, AX 2), or as adjacent 128-column halves of one matrix
// (down: NB_STRIDE 8, AX 1).
constexpr int FAT_THREADS = 256, FAT_WARPS = 8, FAT_MB = 4, FAT_TILE_K = 32, FAT_STAGES = 4;
// (HAD_SCALE and fwht128 declared above grouped_kernel)
__device__ __forceinline__ float swiglu_act(float g, float u, float svg, float svu, float limit);

template <int K2, int NS, int AX>
__host__ __device__ constexpr int fat_smem_bytes() {
    return FAT_STAGES * (AX * FAT_MB * 16 * FAT_TILE_K * 2 + NS * 2 * FAT_WARPS * Fmt<K2>::TW * 4);
}

__device__ __forceinline__ void ldsm_x4_a(uint32_t (&r)[4], const void* p) {
    const unsigned a = (unsigned)__cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

// --- prefill-pg FP8 gate/up (opt-in, TIDELM_FP8_GU=1): as TensorFold's tf_exl3_prompt_gu8. The EXL3
// tiles decode to fp16 as always and are converted to e4m3 pairs; X0 / X1 are e4m3 rows (rot_in8: per
// row scale absmax / 448, each 32-chunk of K in the m16n8k32 A fragment's logical order), m16n8k32 MMA
// with fp32 accumulation, the row scales applied before the epilogue. Changes numerics: not bit-exact.
constexpr int FAT8_RS = 48;                                    // bytes a staged e4m3 A row (32 + 16: no ldmatrix conflicts)
__device__ __forceinline__ uint32_t pk_e4m3(uint32_t lo, uint32_t hi) {
    uint16_t a, b;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(a) : "r"(lo));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b) : "r"(hi));
    return (uint32_t)a | ((uint32_t)b << 16);
}
__device__ __forceinline__ void mma_e4m3(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// XOR swizzle of the 16-byte chunk inside a 32-half (64 B) A row: an ldmatrix phase's 8 rows hit 8
// distinct bank groups
__device__ __forceinline__ int fat_swz(int row, int chunk) { return chunk ^ ((row >> 1) & 3); }

template <typename T> __device__ __forceinline__ void ld4f(const T* p, float (&v)[4]);
__device__ __forceinline__ void st4h(half* p, const float (&v)[4]);
__device__ __forceinline__ void rot128_xs(float (&v)[4], const float (&x)[4], const float (&s)[4], int lane);

// ROT (rotkda lead 5, TIDELM_FAT_ROT=1, gate / up only): the A rows are not staged from rot_in's X0 / X1
// but rotated here, a 128-block of K (the 4 A stages) at a time, from the layer input XR (bf16 [rows]
// [x_stride]) and the expert's input sides S0 / S1: rot_in4w's arithmetic per element (x * suh,
// fwht128, * HAD_SCALE, fp16), so the same fp16 A operands; the rot_in pass and its P x K x 2 fp16
// writes go away.
// NMB (1..FAT_MB): the live 16-row m-blocks, a compile-time count (MiaAI-Lab 0053 / 0066's NB_ tails): the
// tail blocks' A rows are not staged and their ldmatrix / mma slots are not emitted, nor branched over.
template <int CB, int K2, int NS, int AX, int NB_STRIDE, int NMB, bool F8 = false, bool ROT = false>
__device__ __forceinline__ void fat_tiles(const uint32_t* __restrict__ T0, const uint32_t* __restrict__ T1,
                                          int NTILES, int KT, int nb0, const half* __restrict__ X0,
                                          const half* __restrict__ X1, int K, const int* rows_sh, int warp,
                                          int lane, unsigned char* smem, float (&acc)[NS][NMB][2][4],
                                          const __nv_bfloat16* __restrict__ XR = nullptr, int x_stride = 0,
                                          const half* __restrict__ S0 = nullptr, const half* __restrict__ S1 = nullptr,
                                          int slots = 1) {
    constexpr int TW = Fmt<K2>::TW, LW = Fmt<K2>::LW;
    constexpr int A_ROWS = FAT_MB * 16;                         // the stage layout's rows (all of them, live or not)
    static_assert(NMB >= 1 && NMB <= FAT_MB, "1..FAT_MB live m-blocks");
    if constexpr (F8) {
        // e4m3 A rows: a stage is one k32 step, AX x A_ROWS rows of 32 bytes at stride FAT8_RS
        constexpr int A_STAGE8 = AX * A_ROWS * FAT8_RS;         // bytes a stage
        constexpr int A_CHUNKS8 = AX * A_ROWS * 2;
        static_assert(A_CHUNKS8 % FAT_THREADS == 0, "A chunks over the threads");
        constexpr int B_TC = TW / 4;
        constexpr int B_STAGE = NS * 2 * FAT_WARPS * TW;
        constexpr int B_CHUNKS = NS * 2 * FAT_WARPS * B_TC;
        unsigned char* sh_a = smem;
        uint32_t* sh_b = reinterpret_cast<uint32_t*>(smem + FAT_STAGES * A_STAGE8);
        const uint8_t* Y0 = reinterpret_cast<const uint8_t*>(X0);
        const uint8_t* Y1 = reinterpret_cast<const uint8_t*>(X1);
        const LaneMap<K2> map(lane);
        const int tid = warp * 32 + lane;
        const int ktiles = KT / 2;
        auto load_stage = [&](int stage, int kt) {
            unsigned char* sa = sh_a + stage * A_STAGE8;
            constexpr int LIVE8 = AX * NMB * 16 * 2;            // the live m-blocks' chunks
#pragma unroll
            for (int i = 0; i < (LIVE8 + FAT_THREADS - 1) / FAT_THREADS; ++i) {
                const int c = i * FAT_THREADS + tid;
                if ((LIVE8 % FAT_THREADS) != 0 && c >= LIVE8) break;
                const int x = c / (NMB * 16 * 2), rc = c % (NMB * 16 * 2);
                const int row = rc >> 1, chunk = rc & 1;
                const int r = rows_sh[row];
                const uint8_t* src = (x ? Y1 : Y0) + (size_t)(r < 0 ? 0 : r) * K + kt * 32 + chunk * 16;
                cp_async16(sa + (x * A_ROWS + row) * FAT8_RS + chunk * 16, src);
            }
            uint32_t* sb = sh_b + stage * B_STAGE;
            for (int c = tid; c < B_CHUNKS; c += FAT_THREADS) {
                const int s = c / (2 * FAT_WARPS * B_TC), r = c % (2 * FAT_WARPS * B_TC);
                const int j = r / (FAT_WARPS * B_TC), w = (r / B_TC) % FAT_WARPS, q = r % B_TC;
                const uint32_t* T = (NB_STRIDE == 0 && s) ? T1 : T0;
                const uint32_t* src = T + ((size_t)(kt * 2 + j) * NTILES + nb0 + s * NB_STRIDE + w) * TW + q * 4;
                cp_async16(sb + ((s * 2 + j) * FAT_WARPS + w) * TW + q * 4, src);
            }
        };
#pragma unroll
        for (int s = 0; s < FAT_STAGES - 1; ++s) {
            if (s < ktiles) load_stage(s, s);
            cp_commit();
        }
        const int a_row = (lane & 7) + 8 * ((lane >> 3) & 1), a_hi = lane >> 4;
        for (int kt = 0; kt < ktiles; ++kt) {
            cp_wait<FAT_STAGES - 2>();
            __syncthreads();
            const int nk = kt + FAT_STAGES - 1;
            if (nk < ktiles) load_stage(nk % FAT_STAGES, nk);
            cp_commit();
            const int stage = kt % FAT_STAGES;
            const unsigned char* sa = sh_a + stage * A_STAGE8;
            const uint32_t* sb = sh_b + stage * B_STAGE;
            uint32_t fb[2][NS][2][2];
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int s = 0; s < NS; ++s) {
                    const uint32_t* wt = sb + ((s * 2 + j) * FAT_WARPS + warp) * TW;
                    uint32_t w[LW];
#pragma unroll
                    for (int l = 0; l < LW; ++l) {
                        if constexpr ((TW % 32) == 0)
                            w[l] = wt[l * 32 + lane];
                        else
                            w[l] = (l * 32 + lane < TW) ? wt[l * 32 + lane] : 0u;
                    }
                    decode_tile<CB, K2>(w, map, lane, fb[j][s][0], fb[j][s][1]);
                }
            uint32_t b8[NS][2][2];
#pragma unroll
            for (int s = 0; s < NS; ++s)
#pragma unroll
                for (int nb = 0; nb < 2; ++nb) {
                    b8[s][nb][0] = pk_e4m3(fb[0][s][nb][0], fb[0][s][nb][1]);
                    b8[s][nb][1] = pk_e4m3(fb[1][s][nb][0], fb[1][s][nb][1]);
                }
#pragma unroll
            for (int mb = 0; mb < NMB; ++mb) {
                const int row = mb * 16 + a_row;
                uint32_t a[AX][4];
#pragma unroll
                for (int x = 0; x < AX; ++x) ldsm_x4_a(a[x], sa + (x * A_ROWS + row) * FAT8_RS + a_hi * 16);
#pragma unroll
                for (int s = 0; s < NS; ++s) {
                    mma_e4m3(acc[s][mb][0], a[AX == 1 ? 0 : s], b8[s][0]);
                    mma_e4m3(acc[s][mb][1], a[AX == 1 ? 0 : s], b8[s][1]);
                }
            }
        }
        cp_wait<0>();
        return;
    }
    constexpr int A_STAGE = AX * A_ROWS * FAT_TILE_K;          // halves a stage
    constexpr int A_CHUNKS = AX * A_ROWS * 4;                   // 16-byte chunks a stage
    static_assert(A_CHUNKS % FAT_THREADS == 0, "A chunks over the threads");
    constexpr int B_TC = TW / 4;                                // 16-byte chunks a tile
    constexpr int B_STAGE = NS * 2 * FAT_WARPS * TW;            // words a stage
    constexpr int B_CHUNKS = NS * 2 * FAT_WARPS * B_TC;
    static_assert(TW % 4 == 0, "a tile is whole 16-byte chunks");
    half* sh_a = reinterpret_cast<half*>(smem);
    uint32_t* sh_b = reinterpret_cast<uint32_t*>(smem + FAT_STAGES * A_STAGE * 2);
    const LaneMap<K2> map(lane);
    const int tid = warp * 32 + lane;
    const int ktiles = KT / 2;                                  // 32-wide k stages
    static_assert(!ROT || (AX == 2 && NS == 2 && NB_STRIDE == 0 && FAT_STAGES * FAT_TILE_K == 128), "ROT: gate / up, a 128-block = the ring");
    auto load_stage = [&](int stage, int kt) {
        half* sa = sh_a + stage * A_STAGE;
        constexpr int A_LIVE = AX * NMB * 16 * 4;               // the live m-blocks' chunks: dead blocks are not staged
#pragma unroll
        for (int i = 0; i < (ROT ? 0 : (A_LIVE + FAT_THREADS - 1) / FAT_THREADS); ++i) {
            const int c = i * FAT_THREADS + tid;
            if ((A_LIVE % FAT_THREADS) != 0 && c >= A_LIVE) break;
            const int x = c / (NMB * 16 * 4), rc = c % (NMB * 16 * 4);
            const int row = rc >> 2, chunk = rc & 3;
            const int r = rows_sh[row];                         // a dead row stages row 0: not stored
            const half* src = (x ? X1 : X0) + (size_t)(r < 0 ? 0 : r) * K + kt * FAT_TILE_K + chunk * 8;
            cp_async16(sa + (x * A_ROWS + row) * FAT_TILE_K + fat_swz(row, chunk) * 8, src);
        }
        uint32_t* sb = sh_b + stage * B_STAGE;
        for (int c = tid; c < B_CHUNKS; c += FAT_THREADS) {
            const int s = c / (2 * FAT_WARPS * B_TC), r = c % (2 * FAT_WARPS * B_TC);
            const int j = r / (FAT_WARPS * B_TC), w = (r / B_TC) % FAT_WARPS, q = r % B_TC;
            const uint32_t* T = (NB_STRIDE == 0 && s) ? T1 : T0;
            const uint32_t* src = T + ((size_t)(kt * 2 + j) * NTILES + nb0 + s * NB_STRIDE + w) * TW + q * 4;
            cp_async16(sb + ((s * 2 + j) * FAT_WARPS + w) * TW + q * 4, src);
        }
    };
#pragma unroll
    for (int s = 0; s < FAT_STAGES - 1; ++s) {
        if (s < ktiles) load_stage(s, s);
        cp_commit();
    }
    const int a_row = (lane & 7) + 8 * ((lane >> 3) & 1), a_hi = lane >> 4;
    for (int kt = 0; kt < ktiles; ++kt) {
        cp_wait<FAT_STAGES - 2>();
        __syncthreads();                                        // the stage reloaded below was consumed last step
        const int nk = kt + FAT_STAGES - 1;
        if (nk < ktiles) load_stage(nk % FAT_STAGES, nk);
        cp_commit();
        if constexpr (ROT) {
            if ((kt & 3) == 0) {
                // the 128-block kb of every live row, both matrices, into the 4 A stages (all warps are
                // past the last block's stages: the barrier above)
                const int kb = kt * FAT_TILE_K;
                float s0v[4], s1v[4];
                ld4f<half>(S0 + kb + 4 * lane, s0v);
                ld4f<half>(S1 + kb + 4 * lane, s1v);
                const int stg = lane >> 3, c = 4 * (lane & 7), ch = c >> 3, off = c & 7;
#pragma unroll 2
                for (int row = warp; row < NMB * 16; row += FAT_WARPS) {
                    const int r = rows_sh[row];
                    half* d0 = sh_a + stg * A_STAGE + row * FAT_TILE_K + fat_swz(row, ch) * 8 + off;
                    half* d1 = d0 + A_ROWS * FAT_TILE_K;
                    if (r < 0) {
                        *reinterpret_cast<uint2*>(d0) = make_uint2(0u, 0u);
                        *reinterpret_cast<uint2*>(d1) = make_uint2(0u, 0u);
                        continue;
                    }
                    float xv[4], v[4], a[4];
                    ld4f<__nv_bfloat16>(XR + (size_t)(r / slots) * x_stride + kb + 4 * lane, xv);
                    rot128_xs(v, xv, s0v, lane);
                    rot128_xs(a, xv, s1v, lane);
                    st4h(d0, v);
                    st4h(d1, a);
                }
                __syncthreads();
            }
        }
        const int stage = kt % FAT_STAGES;
        const half* sa = sh_a + stage * A_STAGE;
        const uint32_t* sb = sh_b + stage * B_STAGE;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t fb[NS][2][2];
#pragma unroll
            for (int s = 0; s < NS; ++s) {
                const uint32_t* wt = sb + ((s * 2 + j) * FAT_WARPS + warp) * TW;
                uint32_t w[LW];
#pragma unroll
                for (int l = 0; l < LW; ++l) {
                    if constexpr ((TW % 32) == 0)
                        w[l] = wt[l * 32 + lane];
                    else
                        w[l] = (l * 32 + lane < TW) ? wt[l * 32 + lane] : 0u;
                }
                decode_tile<CB, K2>(w, map, lane, fb[s][0], fb[s][1]);
            }
            const int chunk = j * 2 + a_hi;
#pragma unroll
            for (int mb = 0; mb < NMB; ++mb) {
                const int row = mb * 16 + a_row;
                uint32_t a[AX][4];
#pragma unroll
                for (int x = 0; x < AX; ++x) ldsm_x4_a(a[x], sa + (x * A_ROWS + row) * FAT_TILE_K + fat_swz(row, chunk) * 8);
#pragma unroll
                for (int s = 0; s < NS; ++s) {
                    mma16816(acc[s][mb][0], a[AX == 1 ? 0 : s], fb[s][0]);
                    mma16816(acc[s][mb][1], a[AX == 1 ? 0 : s], fb[s][1]);
                }
            }
        }
    }
    cp_wait<0>();
}

// Program (128-column block, routing block u): 64 member rows (build_routing's block, -1 padded, as
// prefill_smem_kernel's) x NS streams; Z [mats][P][N] fp32 as prefill_smem_kernel writes it.
// EPI (gate / up only): gateup_epilogue_kernel's arithmetic on the block's 128 columns in place of the
// fp32 Z store - rotate, * svh, SwiGLU (act_mode 1), * suh_d (the caller's rank slice, stride
// suh_d_stride), rotate, fp16 into xd [P][N] - bit for bit the two-kernel path's (the block's 128
// columns are one Hadamard block, lane l holding columns 4l..4l+3 as there).
template <int CB, int NS, int AX, int NB_STRIDE, int LO, int HI, bool EPI = false, bool F8 = false, bool ROT = false>
__global__ void __launch_bounds__(FAT_THREADS, 2) prefill_fat_kernel(
    const half* __restrict__ X0, const half* __restrict__ X1, const int64_t* __restrict__ TP0,
    const int64_t* __restrict__ TP1, const int* __restrict__ K2_0, const int* __restrict__ K2_1,
    const int* __restrict__ uids, const int* __restrict__ ucount, const int* __restrict__ members,
    float* __restrict__ Z, int K, int N, int P, int slots, const half* __restrict__ svh_g,
    const half* __restrict__ svh_u, const half* __restrict__ suh_d, int suh_d_stride, float limit,
    half* __restrict__ xd, const float* __restrict__ xs0 = nullptr, const float* __restrict__ xs1 = nullptr,
    const __nv_bfloat16* __restrict__ XR = nullptr, int x_stride = 0, const half* __restrict__ SUH0 = nullptr,
    const half* __restrict__ SUH1 = nullptr) {
    pdl_enter();
    constexpr int BM = FAT_MB * 16;
    extern __shared__ __align__(16) unsigned char fat_smem[];
    __shared__ int rows_sh[BM];
    const int u = blockIdx.y;
    if (u >= ucount[0]) return;
    const int e = uids[u];
    if (e < 0) return;
    for (int i = threadIdx.x; i < BM; i += FAT_THREADS) {
        const int code = members[(size_t)u * BM + i];
        rows_sh[i] = code >= 0 ? (code >> 5) * slots + (code & 31) : -1;
    }
    __syncthreads();
    int nmb = 0;
#pragma unroll
    for (int m = 0; m < FAT_MB; ++m)
        if (rows_sh[m * 16] >= 0) nmb = m + 1;
    if (nmb == 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int NTILES = N >> 4, KT = K >> 4;
    const int nb0 = blockIdx.x * (NB_STRIDE ? NS * FAT_WARPS : FAT_WARPS);
    if (nb0 >= NTILES) return;
    const uint32_t* T0 = reinterpret_cast<const uint32_t*>(TP0[e]);
    const uint32_t* T1 = reinterpret_cast<const uint32_t*>(NB_STRIDE ? TP0[e] : TP1[e]);
    const int k2 = K2_0[e];
    if (NB_STRIDE == 0 && K2_1[e] != k2) __trap();              // gate and up of one expert share a width

    // One straight-line program per (width K2_, live m-blocks NMB): the block-uniform switches below pick it,
    // so neither the k loop nor the epilogue branches on the live block count, and a tail block's
    // accumulators are not allocated. The operands and each accumulation's k order are unchanged: same bits.
    static_assert(FAT_MB == 4, "the live m-block switch below is FAT_MB's");
    auto program = [&](auto k2c, auto nmbc) {
        constexpr int K2_ = decltype(k2c)::value, NMB = decltype(nmbc)::value;
        float acc[NS][NMB][2][4];
#pragma unroll
        for (int s = 0; s < NS; ++s)
#pragma unroll
            for (int m = 0; m < NMB; ++m)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[s][m][h][c] = 0.f;
        fat_tiles<CB, K2_, NS, AX, NB_STRIDE, NMB, F8, ROT>(T0, T1, NTILES, KT, nb0, X0, X1, K, rows_sh, warp, lane, fat_smem,
                                                            acc, XR, x_stride, ROT ? SUH0 + (size_t)e * K : nullptr,
                                                            ROT ? SUH1 + (size_t)e * K : nullptr, slots);

        if constexpr (F8) {
            // the e4m3 rows' scales (gate rows' in xs0, up rows' in xs1)
#pragma unroll
            for (int m = 0; m < NMB; ++m) {
                const int r0 = rows_sh[m * 16 + g], r1 = rows_sh[m * 16 + g + 8];
#pragma unroll
                for (int s = 0; s < NS; ++s) {
                    const float* xs = s ? xs1 : xs0;
                    const float c0 = r0 >= 0 ? xs[r0] : 0.f, c1 = r1 >= 0 ? xs[r1] : 0.f;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        acc[s][m][h][0] *= c0;
                        acc[s][m][h][1] *= c0;
                        acc[s][m][h][2] *= c1;
                        acc[s][m][h][3] *= c1;
                    }
                }
            }
        }
        if constexpr (EPI) {
            static_assert(!EPI || (NS == 2 && NB_STRIDE == 0), "the fused epilogue is gate / up's");
            __syncthreads();                                        // the pipeline's smem is reused
            float* sh_c = reinterpret_cast<float*>(fat_smem);       // [16][2 * 128]
            const int n0 = nb0 * 16;                                // the block's first column
#pragma unroll
            for (int m = 0; m < NMB; ++m) {
#pragma unroll
                for (int s = 0; s < NS; ++s)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int col = s * 128 + warp * 16 + h * 8 + 2 * t;
                        *reinterpret_cast<float2*>(sh_c + g * 256 + col) = make_float2(acc[s][m][h][0], acc[s][m][h][1]);
                        *reinterpret_cast<float2*>(sh_c + (g + 8) * 256 + col) = make_float2(acc[s][m][h][2], acc[s][m][h][3]);
                    }
                __syncthreads();
#pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int r = warp + rr * FAT_WARPS;            // row of the m-block
                    const int p = rows_sh[m * 16 + r];
                    if (p >= 0) {
                        const int n = n0 + 4 * lane;
                        const float4 gq = *reinterpret_cast<const float4*>(sh_c + r * 256 + 4 * lane);
                        const float4 uq = *reinterpret_cast<const float4*>(sh_c + r * 256 + 128 + 4 * lane);
                        float gv[4] = {gq.x, gq.y, gq.z, gq.w}, uv[4] = {uq.x, uq.y, uq.z, uq.w};
                        fwht128(gv, lane);
                        fwht128(uv, lane);
                        float v[4];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float act = swiglu_act(gv[j], uv[j], __half2float(svh_g[(size_t)e * N + n + j]),
                                                         __half2float(svh_u[(size_t)e * N + n + j]), limit);
                            v[j] = __fmul_rn(act, __half2float(suh_d[(size_t)e * suh_d_stride + n + j]));
                        }
                        fwht128(v, lane);
                        half* o = xd + (size_t)p * N + n;
#pragma unroll
                        for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(__fmul_rn(v[j], HAD_SCALE));
                    }
                }
                __syncthreads();
            }
            return;
        }
        if constexpr (!EPI && NB_STRIDE == FAT_WARPS) {
            if (svh_g != nullptr) {
                __syncthreads();
                float* sh_c = reinterpret_cast<float*>(fat_smem);   // [16][256]
#pragma unroll
                for (int m = 0; m < NMB; ++m) {
#pragma unroll
                    for (int s = 0; s < NS; ++s)
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int col = s * 128 + warp * 16 + h * 8 + 2 * t;
                            *reinterpret_cast<float2*>(sh_c + g * 256 + col) = make_float2(acc[s][m][h][0], acc[s][m][h][1]);
                            *reinterpret_cast<float2*>(sh_c + (g + 8) * 256 + col) = make_float2(acc[s][m][h][2], acc[s][m][h][3]);
                        }
                    __syncthreads();
#pragma unroll
                    for (int rr = 0; rr < 2; ++rr) {
                        const int r = warp + rr * FAT_WARPS;
                        const int p = rows_sh[m * 16 + r];
                        if (p >= 0) {
#pragma unroll
                            for (int s = 0; s < NS; ++s) {
                                const int n = (nb0 + s * FAT_WARPS) * 16 + 4 * lane;
                                const float4 q = *reinterpret_cast<const float4*>(sh_c + r * 256 + s * 128 + 4 * lane);
                                float v[4] = {q.x, q.y, q.z, q.w};
                                fwht128(v, lane);
                                uint2 u;
                                __nv_bfloat16* eb = reinterpret_cast<__nv_bfloat16*>(&u);
#pragma unroll
                                for (int j = 0; j < 4; ++j)
                                    eb[j] = __float2bfloat16_rn(v[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j]));
                                *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(xd) + (size_t)p * N + n) = u;
                            }
                        }
                    }
                    __syncthreads();
                }
                return;
            }
        }
#pragma unroll
        for (int s = 0; s < NS; ++s) {
            float* Zs = Z + (NB_STRIDE ? 0 : (size_t)s * P * N);
#pragma unroll
            for (int m = 0; m < NMB; ++m) {
                const int r0 = rows_sh[m * 16 + g], r1 = rows_sh[m * 16 + g + 8];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = (nb0 + s * NB_STRIDE + warp) * 16 + h * 8 + 2 * t;
                    if (r0 >= 0)
                        *reinterpret_cast<float2*>(Zs + (size_t)r0 * N + col) = make_float2(acc[s][m][h][0], acc[s][m][h][1]);
                    if (r1 >= 0)
                        *reinterpret_cast<float2*>(Zs + (size_t)r1 * N + col) = make_float2(acc[s][m][h][2], acc[s][m][h][3]);
                }
            }
        }
    };
    auto by_rows = [&](auto k2c) {
        switch (nmb) {
            case 1: program(k2c, std::integral_constant<int, 1>{}); break;
            case 2: program(k2c, std::integral_constant<int, 2>{}); break;
            case 3: program(k2c, std::integral_constant<int, 3>{}); break;
            default: program(k2c, std::integral_constant<int, 4>{}); break;
        }
    };
    switch (k2) {
#define EXL3_FCASE(K2_)                                                                                         \
    case K2_:                                                                                                   \
        if constexpr (K2_ >= LO && K2_ <= HI)                                                                   \
            by_rows(std::integral_constant<int, K2_>{});                                                        \
        else                                                                                                    \
            __trap();                                                                                           \
        break;
        EXL3_FCASE(2) EXL3_FCASE(3) EXL3_FCASE(4) EXL3_FCASE(5) EXL3_FCASE(6) EXL3_FCASE(7) EXL3_FCASE(8)
#undef EXL3_FCASE
        default:
            __trap();
    }
}

// mats 2: gate / up (NS 2 matrices over N columns, each its own X); mats 1: one matrix in 256-column
// blocks. Widths K2 4..hi (hi 6 or 8).
template <int CB, int HI>
void prefill_fat_launch(const void* x0, const void* x1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                        const int* k2_1, const int* uids, const int* ucount, const int* members, float* z, int K,
                        int N, int P, int slots, int nblocks, int mats, cudaStream_t stream) {
    EXL3_CHECK(K % FAT_TILE_K == 0, "fat prefill: K must be a multiple of 32");
    static bool set2 = false, set1 = false;
    if (mats == 2) {
        EXL3_CHECK(N % 128 == 0, "fat prefill: N must be a multiple of 128");
        constexpr int smem = fat_smem_bytes<HI, 2, 2>();
        auto kernel = prefill_fat_kernel<CB, 2, 2, 0, 2, HI>;
        if (!set2) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set2 = true; }
        dim3 grid((unsigned)(N / 128), (unsigned)nblocks, 1);
        pdl_launch(kernel, grid, FAT_THREADS, smem, stream, (const half*)x0, (const half*)x1, tp0, tp1, k2_0, k2_1, uids,
                   ucount, members, z, K, N, P, slots, (const half*)nullptr, (const half*)nullptr, (const half*)nullptr, 0,
                   0.f, (half*)nullptr, (const float*)nullptr, (const float*)nullptr, (const __nv_bfloat16*)nullptr, 0, (const half*)nullptr, (const half*)nullptr);
    } else {
        EXL3_CHECK(N % 256 == 0, "fat prefill: N must be a multiple of 256 for one matrix");
        constexpr int smem = fat_smem_bytes<HI, 2, 1>();
        auto kernel = prefill_fat_kernel<CB, 2, 1, FAT_WARPS, 2, HI>;
        if (!set1) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set1 = true; }
        dim3 grid((unsigned)(N / 256), (unsigned)nblocks, 1);
        pdl_launch(kernel, grid, FAT_THREADS, smem, stream, (const half*)x0, (const half*)x0, tp0, tp0, k2_0, k2_0, uids,
                   ucount, members, z, K, N, P, slots, (const half*)nullptr, (const half*)nullptr, (const half*)nullptr, 0,
                   0.f, (half*)nullptr, (const float*)nullptr, (const float*)nullptr, (const __nv_bfloat16*)nullptr, 0, (const half*)nullptr, (const half*)nullptr);
    }
}

// down (w2) with fused fwht128 * svh_d epilogue writing bf16 into zd_bf [P][N] (reuses mats=1 kernel, 0 extra instantiations).
template <int CB, int HI>
void prefill_fat_down_launch(const void* x0, const int64_t* tp0, const int* k2_0, const int* uids, const int* ucount,
                             const int* members, int K, int N, int P, int slots, int nblocks, const void* svh_d,
                             void* zd_bf, cudaStream_t stream) {
    EXL3_CHECK(K % FAT_TILE_K == 0 && N % 256 == 0, "fat prefill down: K a multiple of 32, N of 256");
    static bool set = false;
    constexpr int smem = fat_smem_bytes<HI, 2, 1>();
    static_assert(smem >= 16 * 256 * 4, "the down epilogue staging fits the pipeline smem");
    auto kernel = prefill_fat_kernel<CB, 2, 1, FAT_WARPS, 2, HI>;
    if (!set) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set = true; }
    dim3 grid((unsigned)(N / 256), (unsigned)nblocks, 1);
    pdl_launch(kernel, grid, FAT_THREADS, smem, stream, (const half*)x0, (const half*)x0, tp0, tp0, k2_0, k2_0, uids,
               ucount, members, (float*)nullptr, K, N, P, slots, (const half*)svh_d, (const half*)nullptr,
               (const half*)nullptr, 0, 0.f, (half*)zd_bf, (const float*)nullptr, (const float*)nullptr,
               (const __nv_bfloat16*)nullptr, 0, (const half*)nullptr, (const half*)nullptr);
}

// gate / up with the fused epilogue: xd [P][N] fp16 as exl3m_gateup writes it from the fat tile's Z.
template <int CB, int HI>
void prefill_fat_gateup_launch(const void* x0, const void* x1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                               const int* k2_1, const int* uids, const int* ucount, const int* members, int K, int N,
                               int P, int slots, int nblocks, const void* svh_g, const void* svh_u, const void* suh_d,
                               int suh_d_stride, float limit, void* xd, cudaStream_t stream) {
    EXL3_CHECK(K % FAT_TILE_K == 0 && N % 128 == 0, "fat prefill: K a multiple of 32, N of 128");
    static bool set = false;
    constexpr int smem = fat_smem_bytes<HI, 2, 2>();
    static_assert(smem >= 16 * 256 * 4, "the epilogue's staging fits the pipeline's smem");
    auto kernel = prefill_fat_kernel<CB, 2, 2, 0, 2, HI, true>;
    if (!set) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set = true; }
    dim3 grid((unsigned)(N / 128), (unsigned)nblocks, 1);
    pdl_launch(kernel, grid, FAT_THREADS, smem, stream, (const half*)x0, (const half*)x1, tp0, tp1, k2_0, k2_1, uids,
               ucount, members, (float*)nullptr, K, N, P, slots, (const half*)svh_g, (const half*)svh_u, (const half*)suh_d,
               suh_d_stride, limit, (half*)xd, (const float*)nullptr, (const float*)nullptr, (const __nv_bfloat16*)nullptr, 0, (const half*)nullptr, (const half*)nullptr);
}

// gate / up with the fused epilogue and the input rotation folded in (TIDELM_FAT_ROT, rotkda lead 5): x the
// layer input (bf16 [rows][x_stride]), suh0 / suh1 the gate / up input sides [E][K]; no rot_in before it.
template <int CB, int HI>
void prefill_fat_gateup_rot_launch(const void* x, int x_stride, const void* suh0, const void* suh1, const int64_t* tp0,
                                   const int64_t* tp1, const int* k2_0, const int* k2_1, const int* uids, const int* ucount,
                                   const int* members, int K, int N, int P, int slots, int nblocks, const void* svh_g,
                                   const void* svh_u, const void* suh_d, int suh_d_stride, float limit, void* xd,
                                   cudaStream_t stream) {
    EXL3_CHECK(K % 128 == 0 && N % 128 == 0, "fat prefill (rot): K a multiple of 128, N of 128");
    static bool set = false;
    constexpr int smem = fat_smem_bytes<HI, 2, 2>();
    auto kernel = prefill_fat_kernel<CB, 2, 2, 0, 2, HI, true, false, true>;
    if (!set) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set = true; }
    dim3 grid((unsigned)(N / 128), (unsigned)nblocks, 1);
    pdl_launch(kernel, grid, FAT_THREADS, smem, stream, (const half*)nullptr, (const half*)nullptr, tp0, tp1, k2_0, k2_1,
               uids, ucount, members, (float*)nullptr, K, N, P, slots, (const half*)svh_g, (const half*)svh_u,
               (const half*)suh_d, suh_d_stride, limit, (half*)xd, (const float*)nullptr, (const float*)nullptr,
               (const __nv_bfloat16*)x, x_stride, (const half*)suh0, (const half*)suh1);
}

// gate / up in e4m3 with the fused epilogue (TIDELM_FP8_GU): X0 / X1 e4m3 rows from rot_in8, xs0 / xs1
// their scales.
template <int CB, int HI>
void prefill_fat_gateup8_launch(const void* x0, const void* x1, const float* xs0, const float* xs1, const int64_t* tp0,
                                const int64_t* tp1, const int* k2_0, const int* k2_1, const int* uids, const int* ucount,
                                const int* members, int K, int N, int P, int slots, int nblocks, const void* svh_g,
                                const void* svh_u, const void* suh_d, int suh_d_stride, float limit, void* xd,
                                cudaStream_t stream) {
    EXL3_CHECK(K % FAT_TILE_K == 0 && N % 128 == 0, "fat prefill: K a multiple of 32, N of 128");
    static bool set = false;
    constexpr int smem = fat_smem_bytes<HI, 2, 2>();
    static_assert(FAT_STAGES * (2 * FAT_MB * 16 * FAT8_RS) <= FAT_STAGES * (2 * FAT_MB * 16 * FAT_TILE_K * 2), "e4m3 A fits");
    auto kernel = prefill_fat_kernel<CB, 2, 2, 0, 2, HI, true, true>;
    if (!set) { cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); set = true; }
    dim3 grid((unsigned)(N / 128), (unsigned)nblocks, 1);
    pdl_launch(kernel, grid, FAT_THREADS, smem, stream, (const half*)x0, (const half*)x1, tp0, tp1, k2_0, k2_1, uids,
               ucount, members, (float*)nullptr, K, N, P, slots, (const half*)svh_g, (const half*)svh_u, (const half*)suh_d,
               suh_d_stride, limit, (half*)xd, xs0, xs1, (const __nv_bfloat16*)nullptr, 0, (const half*)nullptr, (const half*)nullptr);
}

// Direct-dequant dense EXL3 prefill (64 rows x 128 cols per CTA, 4-stage cp.async, fused fwht128 * svh epilogue).
// Eliminates FP16 DRAM weight unpack (s.wq, -80 MiB), FP32 Z round-trip (s.z, -248 MiB), and dense_out launch.
template <int CB, int K2>
__global__ void __launch_bounds__(FAT_THREADS, 2) dense_prefill_fat_kernel(
    const half* __restrict__ X, const uint32_t* __restrict__ T, const half* __restrict__ svh,
    void* __restrict__ out, int rows, int K, int N, int out_ld, int out_bf16) {
    pdl_enter();
    constexpr int TW = Fmt<K2>::TW, LW = Fmt<K2>::LW;
    constexpr int A_ROWS = FAT_MB * 16;
    constexpr int A_STAGE = A_ROWS * FAT_TILE_K;
    constexpr int B_TC = TW / 4;
    constexpr int B_STAGE = 2 * FAT_WARPS * TW;
    constexpr int B_CHUNKS = 2 * FAT_WARPS * B_TC;
    static_assert(TW % 4 == 0, "dense fat: tile is whole 16-byte chunks");

    const int row0 = blockIdx.y * A_ROWS;
    const int nb0 = blockIdx.x * FAT_WARPS;
    const int n0 = nb0 * 16;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, tid = threadIdx.x;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4, ktiles = KT >> 1;

    extern __shared__ __align__(16) unsigned char smem[];
    half* sh_a = reinterpret_cast<half*>(smem);
    uint32_t* sh_b = reinterpret_cast<uint32_t*>(smem + FAT_STAGES * A_STAGE * 2);

    const LaneMap<K2> map(lane);
    const bool ef = c_evict_first != 0;
    const uint64_t pol = ef ? l2_evict_first() : 0;

    float acc[FAT_MB][2][4];
#pragma unroll
    for (int m = 0; m < FAT_MB; ++m)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[m][h][c] = 0.f;

    auto load_stage = [&](int stage, int kt) {
        half* sa = sh_a + stage * A_STAGE;
        const int row = tid >> 2, chunk = tid & 3;
        const int gr = row0 + row;
        const half* src_a = X + (size_t)(gr < rows ? gr : 0) * K + kt * FAT_TILE_K + chunk * 8;
        cp_async16(sa + row * FAT_TILE_K + fat_swz(row, chunk) * 8, src_a);

        uint32_t* sb = sh_b + stage * B_STAGE;
        for (int c = tid; c < B_CHUNKS; c += FAT_THREADS) {
            const int j = c / (FAT_WARPS * B_TC);
            const int w = (c / B_TC) % FAT_WARPS;
            const int q = c % B_TC;
            const uint32_t* src_b = T + ((size_t)(kt * 2 + j) * NTILES + nb0 + w) * TW + q * 4;
            cp_async16(sb + (j * FAT_WARPS + w) * TW + q * 4, src_b, ef, pol);
        }
    };

#pragma unroll
    for (int s = 0; s < FAT_STAGES - 1; ++s) {
        if (s < ktiles) load_stage(s, s);
        cp_commit();
    }

    const int a_row = (lane & 7) + 8 * ((lane >> 3) & 1), a_hi = lane >> 4;
    for (int kt = 0; kt < ktiles; ++kt) {
        cp_wait<FAT_STAGES - 2>();
        __syncthreads();
        const int nk = kt + FAT_STAGES - 1;
        if (nk < ktiles) load_stage(nk % FAT_STAGES, nk);
        cp_commit();
        const int stage = kt % FAT_STAGES;
        const half* sa = sh_a + stage * A_STAGE;
        const uint32_t* sb = sh_b + stage * B_STAGE;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const uint32_t* wt = sb + (j * FAT_WARPS + warp) * TW;
            uint32_t w[LW];
#pragma unroll
            for (int l = 0; l < LW; ++l) {
                if constexpr ((TW % 32) == 0)
                    w[l] = wt[l * 32 + lane];
                else
                    w[l] = (l * 32 + lane < TW) ? wt[l * 32 + lane] : 0u;
            }
            uint32_t b0[2], b1[2];
            decode_tile<CB, K2>(w, map, lane, b0, b1);
#pragma unroll
            for (int mb = 0; mb < FAT_MB; ++mb) {
                const int r = mb * 16 + a_row;
                uint32_t a[4];
                ldsm_x4_a(a, sa + r * FAT_TILE_K + fat_swz(r, j * 2 + a_hi) * 8);
                mma16816(acc[mb][0], a, b0);
                mma16816(acc[mb][1], a, b1);
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    // Fused epilogue: fwht128 * HAD_SCALE * svh -> out (bf16 or fp32)
    float* sh_c = reinterpret_cast<float*>(smem);   // [16][128] = 8192 B (<= 16384 B A_STAGE)
#pragma unroll
    for (int mb = 0; mb < FAT_MB; ++mb) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = warp * 16 + h * 8 + 2 * t;
            *reinterpret_cast<float2*>(sh_c + g * 128 + col) = make_float2(acc[mb][h][0], acc[mb][h][1]);
            *reinterpret_cast<float2*>(sh_c + (g + 8) * 128 + col) = make_float2(acc[mb][h][2], acc[mb][h][3]);
        }
        __syncthreads();
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = warp + rr * FAT_WARPS;
            const int gr = row0 + mb * 16 + r;
            if (gr < rows) {
                const int n = n0 + 4 * lane;
                const float4 q = *reinterpret_cast<const float4*>(sh_c + r * 128 + 4 * lane);
                float v[4] = {q.x, q.y, q.z, q.w};
                fwht128(v, lane);
                if (out_bf16) {
                    __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(out) + (size_t)gr * out_ld + n;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        dst[j] = __float2bfloat16_rn(v[j] * HAD_SCALE * __half2float(svh[n + j]));
                } else {
                    float* dst = reinterpret_cast<float*>(out) + (size_t)gr * out_ld + n;
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        dst[j] = v[j] * HAD_SCALE * __half2float(svh[n + j]);
                }
            }
        }
        __syncthreads();
    }
}

template <int CB>
void dense_prefill_fat_launch(const void* x, const void* tr, const void* svh, void* out,
                              int rows, int K, int N, int out_ld, int k2, int out_bf16, cudaStream_t stream) {
    EXL3_CHECK(K % FAT_TILE_K == 0 && N % 128 == 0 && rows > 0, "dense_prefill_fat: K%32==0, N%128==0, rows>0");
    dim3 grid((unsigned)(N / 128), (unsigned)((rows + 63) / 64), 1);
#define EXL3_DPF(K2_)                                                                                               \
    case K2_: {                                                                                                     \
        constexpr int smem_ = fat_smem_bytes<K2_, 1, 1>();                                                          \
        auto k_ = dense_prefill_fat_kernel<CB, K2_>;                                                                \
        if constexpr (smem_ > 48 * 1024)                                                                            \
            cudaFuncSetAttribute(k_, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_);                           \
        pdl_launch(k_, grid, FAT_THREADS, smem_, stream, (const half*)x, (const uint32_t*)tr, (const half*)svh,     \
                   out, rows, K, N, out_ld, out_bf16);                                                              \
        break;                                                                                                      \
    }
    switch (k2) {
        EXL3_DPF(2) EXL3_DPF(3) EXL3_DPF(4) EXL3_DPF(5) EXL3_DPF(6) EXL3_DPF(7)
        EXL3_DPF(8) EXL3_DPF(9) EXL3_DPF(10) EXL3_DPF(11) EXL3_DPF(12) EXL3_DPF(14) EXL3_DPF(16)
        default:
            EXL3_CHECK(false, "dense_prefill_fat: unsupported K2");
    }
#undef EXL3_DPF
}

// ---------------------------------------------------------------- rotations / epilogues (TensorFold experts.cu)

// gateup_epilogue_kernel's SwiGLU (act_mode 1) on one rotated gate / up value: every op rounded
// where written, so the two kernels that inline it agree bit for bit
__device__ __forceinline__ float swiglu_act(float g, float u, float svg, float svu, float limit) {
    const float gg = fminf(__fmul_rn(__fmul_rn(g, HAD_SCALE), svg), limit);
    const float uu = fminf(fmaxf(__fmul_rn(__fmul_rn(u, HAD_SCALE), svu), -limit), limit);
    return __fmul_rn(__fdiv_rn(gg, __fadd_rn(1.f, expf(-gg))), uu);
}

__device__ __forceinline__ void fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d;
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}

// fwht128 of x * s as rot_in4w's compiled code computes it (sm_121 SASS, nvcc 13: the first butterfly
// contracts each x0 * s0 / x2 * s2 product into its add / sub, x1 * s1 / x3 * s3 rounded), written out
// with _rn intrinsics so the fat tile's ROT path gets the same bits whatever the compiler does there
__device__ __forceinline__ void rot128_xs(float (&v)[4], const float (&x)[4], const float (&s)[4], int lane) {
    const float p1 = __fmul_rn(x[1], s[1]), p3 = __fmul_rn(x[3], s[3]);
    const float a = __fmaf_rn(x[0], s[0], p1), b = __fmaf_rn(x[0], s[0], -p1);
    const float c = __fmaf_rn(x[2], s[2], p3), d = __fmaf_rn(x[2], s[2], -p3);
    v[0] = __fadd_rn(a, c); v[1] = __fadd_rn(b, d); v[2] = __fsub_rn(a, c); v[3] = __fsub_rn(b, d);
#pragma unroll
    for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __shfl_xor_sync(0xffffffffu, v[j], m);
            v[j] = (lane & m) ? o - v[j] : v[j] + o;
        }
    }
}

template <typename T> __device__ __forceinline__ float to_f(T v);
template <> __device__ __forceinline__ float to_f<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }
template <> __device__ __forceinline__ float to_f<half>(half v) { return __half2float(v); }
__device__ __forceinline__ float bf16r(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }

// Program (member row, 128-block of K, matrix): Xh = fp16((x * suh) @ H) for gate and up.
template <typename TIN>
__global__ void rot_in_kernel(const TIN* __restrict__ x, int x_stride, const int* __restrict__ pick,
                              const half* __restrict__ suh0, const half* __restrict__ suh1, half* __restrict__ out0,
                              half* __restrict__ out1, int K, int slots, int E) {
    pdl_enter();
    const int p = blockIdx.x, blk = blockIdx.y, mat = blockIdx.z;
    const int row = p / slots;
    const int e = pick[p];
    if (e < 0) return;
    const int lane = threadIdx.x;
    const half* suh = (mat ? suh1 : suh0) + (size_t)e * K + blk * 128 + 4 * lane;
    const TIN* xr = x + (size_t)row * x_stride + blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = to_f<TIN>(xr[j]) * __half2float(suh[j]);
    fwht128(v, lane);
    half* o = (mat ? out1 : out0) + (size_t)p * K + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// rot_in_kernel for an exlr8 pack, one rotation a row instead of one a pick and matrix. exlr8's gate
// and up share their input side: suh = signs.in (the layer's) x one scale a 128-block (the expert's,
// either sign), so within a block every pick's suh is the first pick's times a constant c, and
// (x * suh) @ H = c ((x * sign(suh of the first pick)) @ H). Program (row, 128-block of K): the block
// rotated once, then scaled into each pick's gate and up rows. Against rot_in_kernel a pick reads one
// suh value a block instead of 128 (12 KB of each matrix's scales a pick, from DRAM), and the row runs
// one butterfly instead of 2 x slots; the outputs differ from it by the order of two fp32 products.
template <typename TIN>
__global__ void rot_in_shared_kernel(const TIN* __restrict__ x, int x_stride, const int* __restrict__ pick,
                                     const half* __restrict__ suh0, const half* __restrict__ suh1, half* __restrict__ out0,
                                     half* __restrict__ out1, int K, int slots, int E) {
    pdl_enter();
    const int row = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x;
    int e0 = -1;
    for (int k = 0; k < slots && e0 < 0; ++k) e0 = pick[row * slots + k];
    if (e0 < 0) return;
    const half* sg = suh0 + (size_t)e0 * K + blk * 128;
    const TIN* xr = x + (size_t)row * x_stride + blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float xv = to_f<TIN>(xr[j]);
        v[j] = (__half_as_ushort(sg[4 * lane + j]) & 0x8000u) ? -xv : xv;
    }
    fwht128(v, lane);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(v[j], HAD_SCALE);
    const float s0 = (__half_as_ushort(sg[0]) & 0x8000u) ? -1.f : 1.f;
    for (int k = 0; k < slots; ++k) {
        const int p = row * slots + k;
        const int e = pick[p];
        if (e < 0) continue;
        const float cg = __half2float(suh0[(size_t)e * K + blk * 128]) * s0;
        const float cu = __half2float(suh1[(size_t)e * K + blk * 128]) * s0;
        half* og = out0 + (size_t)p * K + blk * 128 + 4 * lane;
        half* ou = out1 + (size_t)p * K + blk * 128 + 4 * lane;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            og[j] = __float2half_rn(__fmul_rn(v[j], cg));
            ou[j] = __float2half_rn(__fmul_rn(v[j], cu));
        }
    }
}

// Program (member row, 128-block of the width): splits summed in order, rotated, * svh, SwiGLU (act_mode 1 =
// fp32, 0 = TensorFold's bf16 rounding points, 2 = Inkling 2's softcaps), then Xd = fp16((act * suh_d) @ H).
__global__ void gateup_epilogue_kernel(const float* __restrict__ Z, const int* __restrict__ pick,
                                       const half* __restrict__ svh_g, const half* __restrict__ svh_u,
                                       const half* __restrict__ suh_d, half* __restrict__ xd, int P, int N, int SK,
                                       int E, int suh_d_stride, float limit, int act_mode) {
    pdl_enter();
    const int p = blockIdx.x, blk = blockIdx.y;
    const int e = pick[p];
    if (e < 0) return;
    const int lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float gv[4], uv[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float sg = 0.f, su = 0.f;
        for (int s = 0; s < SK; ++s) {
            sg += Z[((size_t)(0 * SK + s) * P + p) * N + n + j];
            su += Z[((size_t)(1 * SK + s) * P + p) * N + n + j];
        }
        gv[j] = sg;
        uv[j] = su;
    }
    fwht128(gv, lane);
    fwht128(uv, lane);
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float act;
        if (act_mode == 0) {
            float gg = fminf(bf16r(gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j])), limit);
            float uu = fminf(fmaxf(bf16r(uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j])), -limit),
                             limit);
            act = bf16r(bf16r(gg / (1.f + expf(-gg))) * uu);
        } else if (act_mode == 2) {
            // Inkling 2's softcapped SwiGLU (Inkling2SoftcappedSwiGLU): the sigmoid sees the raw gate,
            // the caps (mlp_gate_softcap 4, mlp_up_softcap 25: the config guard checks them) bound the
            // linear gate factor and up. `limit` is not read.
            const float g = gv[j] * HAD_SCALE * __half2float(svh_g[(size_t)e * N + n + j]);
            const float u = uv[j] * HAD_SCALE * __half2float(svh_u[(size_t)e * N + n + j]);
            act = (4.f * tanhf(g * 0.25f)) * (1.f / (1.f + expf(-g))) * (25.f * tanhf(u * 0.04f));
        } else {
            // explicit roundings (no fma contraction across expf's inlined tail), so the fused
            // epilogue of prefill_fat_kernel computes the same bits
            act = swiglu_act(gv[j], uv[j], __half2float(svh_g[(size_t)e * N + n + j]),
                             __half2float(svh_u[(size_t)e * N + n + j]), limit);
        }
        v[j] = __fmul_rn(act, __half2float(suh_d[(size_t)e * suh_d_stride + n + j]));   // rank slice: caller
                                                                                        // offsets suh_d, full K
    }
    fwht128(v, lane);
    half* o = xd + (size_t)p * N + n;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(__fmul_rn(v[j], HAD_SCALE));
}

// Dense matrices (engine/exl3_dense.py): one program per (row, 128-block of K). Row r belongs to
// group r % G (wo_a's head groups, stacked row-major as [T, G, K]); G = 1 for an ordinary matrix.
template <typename TIN>
__global__ void dense_rot_kernel(const TIN* __restrict__ x, int x_stride, const half* __restrict__ suh,
                                 half* __restrict__ out, int K, int G) {
    pdl_enter();
    const int r = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x;
    const half* s = suh + (size_t)(r % G) * K + blk * 128 + 4 * lane;
    // Negative x_stride: replicate each input row across G groups without an upfront dup_rows copy.
    const int xr_idx = x_stride < 0 ? (r / G) : r;
    const int stride = x_stride < 0 ? -x_stride : x_stride;
    const TIN* xr = x + (size_t)xr_idx * stride + blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = to_f<TIN>(xr[j]) * __half2float(s[j]);
    fwht128(v, lane);
    half* o = out + (size_t)r * K + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

// Splits summed in order, rotated, * svh of the row's group; bf16 (out_bf16) or fp32 out, at an
// out row stride (elements; 0: tight, rows * N).
__global__ void dense_out_kernel(const float* __restrict__ Z, const half* __restrict__ svh, void* __restrict__ out,
                                 int rows, int N, int SK, int G, int out_bf16, int out_stride) {
    const size_t ldy = out_stride ? (size_t)out_stride : (size_t)N;
    pdl_enter();
    const int r = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float s = 0.f;
        for (int q = 0; q < SK; ++q) s += Z[((size_t)q * rows + r) * N + n + j];
        v[j] = s;
    }
    fwht128(v, lane);
    const half* sv = svh + (size_t)(r % G) * N + n;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float y = v[j] * HAD_SCALE * __half2float(sv[j]);
        if (out_bf16)
            reinterpret_cast<__nv_bfloat16*>(out)[r * ldy + n + j] = __float2bfloat16_rn(y);
        else
            reinterpret_cast<float*>(out)[r * ldy + n + j] = y;
    }
}

// Prefill-width forms of rot_in / dense_rot / dense_out (prefill-pg): the same arithmetic, op for op
// (bit for bit), four programs a 128-thread block instead of one a 32-thread block, and each lane's
// four elements moved as one 8-byte (16-byte for fp32) access instead of four 2-byte ones. The
// one-warp blocks capped an SM at 32 resident warps and the scalar accesses at ~145 GB/s on GB10
// (an 8K prefill spent 1.5 s in these three). Launched only when every pointer and stride is
// aligned for the wide accesses (the launchers check; otherwise the kernels above run).
constexpr int ROT_WARPS = 4;
template <typename T> struct Vec4;
template <> struct Vec4<half> { using U = uint2; };
template <> struct Vec4<__nv_bfloat16> { using U = uint2; };
template <typename T>
__device__ __forceinline__ void ld4f(const T* p, float (&v)[4]) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    const T* e = reinterpret_cast<const T*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = to_f<T>(e[j]);
}
__device__ __forceinline__ void st4h(half* p, const float (&v)[4]) {
    uint2 u;
    half* e = reinterpret_cast<half*>(&u);
#pragma unroll
    for (int j = 0; j < 4; ++j) e[j] = __float2half_rn(v[j] * HAD_SCALE);
    *reinterpret_cast<uint2*>(p) = u;
}

template <typename TIN>
__global__ void __launch_bounds__(ROT_WARPS * 32) rot_in4_kernel(const TIN* __restrict__ x, int x_stride,
        const int* __restrict__ pick, const half* __restrict__ suh0, const half* __restrict__ suh1,
        half* __restrict__ out0, half* __restrict__ out1, int K, int slots, int P) {
    pdl_enter();
    const int p = blockIdx.x * ROT_WARPS + (threadIdx.x >> 5), blk = blockIdx.y, mat = blockIdx.z;
    if (p >= P) return;
    const int row = p / slots;
    const int e = pick[p];
    if (e < 0) return;
    const int lane = threadIdx.x & 31;
    float v[4], s[4];
    ld4f<TIN>(x + (size_t)row * x_stride + blk * 128 + 4 * lane, v);
    ld4f<half>((mat ? suh1 : suh0) + (size_t)e * K + blk * 128 + 4 * lane, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * s[j];
    fwht128(v, lane);
    st4h((mat ? out1 : out0) + (size_t)p * K + blk * 128 + 4 * lane, v);
}

// rot_in4 with a warp a pick over all of its 128-blocks and both matrices (prefill-pg): the row's x read once,
// each warp's stores one contiguous row; the same arithmetic per element.
template <typename TIN>
__global__ void __launch_bounds__(256) rot_in4w_kernel(const TIN* __restrict__ x, int x_stride,
        const int* __restrict__ pick, const half* __restrict__ suh0, const half* __restrict__ suh1,
        half* __restrict__ out0, half* __restrict__ out1, int K, int slots, int P) {
    pdl_enter();
    const int p = blockIdx.x * 8 + (threadIdx.x >> 5);
    if (p >= P) return;
    const int e = pick[p];
    if (e < 0) return;
    const int row = p / slots, lane = threadIdx.x & 31;
    const TIN* xr = x + (size_t)row * x_stride + 4 * lane;
    const half* s0 = suh0 + (size_t)e * K + 4 * lane;
    const half* s1 = suh1 + (size_t)e * K + 4 * lane;
    half* o0 = out0 + (size_t)p * K + 4 * lane;
    half* o1 = out1 + (size_t)p * K + 4 * lane;
#pragma unroll 2
    for (int b = 0; b < K; b += 128) {
        float v[4], a[4], b0[4], b1[4];
        ld4f<TIN>(xr + b, v);
        ld4f<half>(s0 + b, b0);
        ld4f<half>(s1 + b, b1);
#pragma unroll
        for (int j = 0; j < 4; ++j) { a[j] = v[j] * b1[j]; v[j] = v[j] * b0[j]; }
        fwht128(v, lane);
        fwht128(a, lane);
        st4h(o0 + b, v);
        st4h(o1 + b, a);
    }
}

// rot_in4's rotated rows (fp16-rounded, as there) as e4m3 for the FP8 gate/up (TIDELM_FP8_GU): a block a
// (pick, matrix), a warp a 128-block (K <= 4096); e4m3 of v / (absmax / 448) in prefill_fat_kernel<F8>'s K
// order (each 32-chunk in the m16n8k32 A fragment's logical order), the scale in xs0 / xs1 [P].
template <typename TIN>
__global__ void __launch_bounds__(1024) rot_in8_kernel(const TIN* __restrict__ x, int x_stride,
        const int* __restrict__ pick, const half* __restrict__ suh0, const half* __restrict__ suh1,
        uint8_t* __restrict__ out0, uint8_t* __restrict__ out1, float* __restrict__ xs0, float* __restrict__ xs1,
        int K, int slots) {
    pdl_enter();
    const int p = blockIdx.x, mat = blockIdx.y;
    const int e = pick[p];
    if (e < 0) return;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = p / slots;
    __shared__ float wmax[32];
    constexpr int MAX_BLKS = 2; // up to 64 * 128 = 8192 (covers DSV4.1 H = 5120)
    float v[MAX_BLKS][4];
    float m = 0.f;
#pragma unroll
    for (int b = 0; b < MAX_BLKS; ++b) {
        const int off = (w + b * 32) * 128;
        if (off < K) {
            float s4[4];
            ld4f<TIN>(x + (size_t)row * x_stride + off + 4 * lane, v[b]);
            ld4f<half>((mat ? suh1 : suh0) + (size_t)e * K + off + 4 * lane, s4);
#pragma unroll
            for (int j = 0; j < 4; ++j) v[b][j] = v[b][j] * s4[j];
            fwht128(v[b], lane);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                v[b][j] = __half2float(__float2half_rn(v[b][j] * HAD_SCALE));
                m = fmaxf(m, fabsf(v[b][j]));
            }
        }
    }
    for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) wmax[w] = m;
    __syncthreads();
    if (w == 0) {
        float q = wmax[lane];
        for (int o = 16; o; o >>= 1) q = fmaxf(q, __shfl_xor_sync(0xffffffffu, q, o));
        if (lane == 0) wmax[0] = q;
    }
    __syncthreads();
    const float mx = wmax[0], sc = mx > 0.f ? mx / 448.f : 1.f, inv = 1.f / sc;
#pragma unroll
    for (int b = 0; b < MAX_BLKS; ++b) {
        const int off = (w + b * 32) * 128;
        if (off < K) {
            // lane holds K positions 4 lane .. 4 lane + 3 of the block: 4 bytes of one 16-half of a 32-chunk
            uint8_t* o = (mat ? out1 : out0) + (size_t)p * K + off;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int P = 4 * lane + j, c = P & ~31, q = P & 15, hi = (P & 16) ? 16 : 0;
                const int L = c + hi + (q < 8 ? 4 * (q >> 1) + (q & 1) : 4 * ((q - 8) >> 1) + 2 + (q & 1));
                o[L] = (uint8_t)__nv_cvt_float_to_fp8(v[b][j] * inv, __NV_SATFINITE, __NV_E4M3);
            }
        }
    }
    if (threadIdx.x == 0) (mat ? xs1 : xs0)[p] = sc;
}

template <typename TIN>
__global__ void __launch_bounds__(ROT_WARPS * 32) dense_rot4_kernel(const TIN* __restrict__ x, int x_stride,
        const half* __restrict__ suh, half* __restrict__ out, int K, int G, int R) {
    pdl_enter();
    const int r = blockIdx.x * ROT_WARPS + (threadIdx.x >> 5), blk = blockIdx.y, lane = threadIdx.x & 31;
    if (r >= R) return;
    float v[4], s[4];
    ld4f<TIN>(x + (size_t)r * x_stride + blk * 128 + 4 * lane, v);
    ld4f<half>(suh + (size_t)(r % G) * K + blk * 128 + 4 * lane, s);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * s[j];
    fwht128(v, lane);
    st4h(out + (size_t)r * K + blk * 128 + 4 * lane, v);
}

__global__ void __launch_bounds__(ROT_WARPS * 32) dense_out4_kernel(const float* __restrict__ Z,
        const half* __restrict__ svh, void* __restrict__ out, int rows, int N, int SK, int G, int out_bf16,
        int out_stride) {
    const size_t ldy = out_stride ? (size_t)out_stride : (size_t)N;
    pdl_enter();
    const int r = blockIdx.x * ROT_WARPS + (threadIdx.x >> 5), blk = blockIdx.y, lane = threadIdx.x & 31;
    if (r >= rows) return;
    const int n = blk * 128 + 4 * lane;
    float v[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < SK; ++q) {
        const float4 z = *reinterpret_cast<const float4*>(Z + ((size_t)q * rows + r) * N + n);
        v[0] += z.x; v[1] += z.y; v[2] += z.z; v[3] += z.w;
    }
    fwht128(v, lane);
    float sv[4];
    ld4f<half>(svh + (size_t)(r % G) * N + n, sv);
    if (out_bf16) {
        uint2 u;
        __nv_bfloat16* e = reinterpret_cast<__nv_bfloat16*>(&u);
#pragma unroll
        for (int j = 0; j < 4; ++j) e[j] = __float2bfloat16_rn(v[j] * HAD_SCALE * sv[j]);
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + r * ldy + n) = u;
    } else {
        float4 y;
        y.x = v[0] * HAD_SCALE * sv[0]; y.y = v[1] * HAD_SCALE * sv[1];
        y.z = v[2] * HAD_SCALE * sv[2]; y.w = v[3] * HAD_SCALE * sv[3];
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + r * ldy + n) = y;
    }
}

// dense_rot4 / dense_out4 with a warp a row over all of its 128-blocks (prefill-pg, EXL3_ROTW=0 off): the
// same arithmetic per element, each warp's accesses 512 contiguous columns of a row.
template <typename TIN>
__global__ void __launch_bounds__(256) dense_rot4w_kernel(const TIN* __restrict__ x, int x_stride,
        const half* __restrict__ suh, half* __restrict__ out, int K, int G, int R) {
    pdl_enter();
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= R) return;
    const TIN* xr = x + (size_t)r * x_stride + 4 * lane;
    const half* sr = suh + (size_t)(r % G) * K + 4 * lane;
    half* o = out + (size_t)r * K + 4 * lane;
    const int b1 = min(K, (int)(blockIdx.y + 1) * 512);
#pragma unroll 2
    for (int b = blockIdx.y * 512; b < b1; b += 128) {
        float v[4], sv[4];
        ld4f<TIN>(xr + b, v);
        ld4f<half>(sr + b, sv);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * sv[j];
        fwht128(v, lane);
        st4h(o + b, v);
    }
}

__global__ void __launch_bounds__(256) dense_out4w_kernel(const float* __restrict__ Z,
        const half* __restrict__ svh, void* __restrict__ out, int rows, int N, int SK, int G, int out_bf16,
        int out_stride) {
    const size_t ldy = out_stride ? (size_t)out_stride : (size_t)N;
    pdl_enter();
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const int b1 = min(N, (int)(blockIdx.y + 1) * 512);
#pragma unroll 2
    for (int b = blockIdx.y * 512; b < b1; b += 128) {
        const int n = b + 4 * lane;
        float v[4] = {0.f, 0.f, 0.f, 0.f};
        for (int q = 0; q < SK; ++q) {
            const float4 z = *reinterpret_cast<const float4*>(Z + ((size_t)q * rows + r) * N + n);
            v[0] += z.x; v[1] += z.y; v[2] += z.z; v[3] += z.w;
        }
        fwht128(v, lane);
        float sv[4];
        ld4f<half>(svh + (size_t)(r % G) * N + n, sv);
        if (out_bf16) {
            uint2 u;
            __nv_bfloat16* e = reinterpret_cast<__nv_bfloat16*>(&u);
#pragma unroll
            for (int j = 0; j < 4; ++j) e[j] = __float2bfloat16_rn(v[j] * HAD_SCALE * sv[j]);
            *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + r * ldy + n) = u;
        } else {
            float4 y;
            y.x = v[0] * HAD_SCALE * sv[0]; y.y = v[1] * HAD_SCALE * sv[1];
            y.z = v[2] * HAD_SCALE * sv[2]; y.w = v[3] * HAD_SCALE * sv[3];
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + r * ldy + n) = y;
        }
    }
}

// down_epilogue then combine in one launch: rotate * svh_d, then sum over the top-k slots in order.
// int8 dense prefill (TIDELM_INT8_DENSE=1, opt-in, not bit-exact): dense_rot4w's rotation with the row
// quantized to int8 at one symmetric scale a row (amax / 127, written to rs[r]); a warp a row over all of
// K, two passes (amax, then the int8 stores: the second re-reads the row, mostly from L2).
template <typename TIN>
__global__ void __launch_bounds__(256) dense_rot8w_kernel(const TIN* __restrict__ x, int x_stride,
        const half* __restrict__ suh, int8_t* __restrict__ out, float* __restrict__ rs, int K, int G, int R) {
    pdl_enter();
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= R) return;
    const TIN* xr = x + (size_t)r * x_stride + 4 * lane;
    const half* sr = suh + (size_t)(r % G) * K + 4 * lane;
    float am = 0.f;
    for (int b = 0; b < K; b += 128) {
        float v[4], sv[4];
        ld4f<TIN>(xr + b, v);
        ld4f<half>(sr + b, sv);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * sv[j];
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) am = fmaxf(am, fabsf(v[j]));
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    am *= HAD_SCALE;
    const float inv = am > 0.f ? 127.f / am : 0.f;
    if (lane == 0) rs[r] = am * (1.f / 127.f);
    int8_t* o = out + (size_t)r * K + 4 * lane;
    for (int b = 0; b < K; b += 128) {
        float v[4], sv[4];
        ld4f<TIN>(xr + b, v);
        ld4f<half>(sr + b, sv);
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = v[j] * sv[j];
        fwht128(v, lane);
        char4 q;
        q.x = (signed char)__float2int_rn(fminf(fmaxf(v[0] * HAD_SCALE * inv, -127.f), 127.f));
        q.y = (signed char)__float2int_rn(fminf(fmaxf(v[1] * HAD_SCALE * inv, -127.f), 127.f));
        q.z = (signed char)__float2int_rn(fminf(fmaxf(v[2] * HAD_SCALE * inv, -127.f), 127.f));
        q.w = (signed char)__float2int_rn(fminf(fmaxf(v[3] * HAD_SCALE * inv, -127.f), 127.f));
        *reinterpret_cast<char4*>(o + b) = q;
    }
}

// dense_out4w over the int8 GEMM's int32 output: z * rs[r] * ws (the row's and the weights' scales), then
// the same rotation and rounding as dense_out4w
__global__ void __launch_bounds__(256) dense_out8w_kernel(const int* __restrict__ Z, const float* __restrict__ rs,
        float ws, const half* __restrict__ svh, void* __restrict__ out, int rows, int N, int G, int out_bf16,
        int out_stride) {
    const size_t ldy = out_stride ? (size_t)out_stride : (size_t)N;
    pdl_enter();
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;
    const float sc = rs[r] * ws;
    const int b1 = min(N, (int)(blockIdx.y + 1) * 512);
#pragma unroll 2
    for (int b = blockIdx.y * 512; b < b1; b += 128) {
        const int n = b + 4 * lane;
        const int4 z = *reinterpret_cast<const int4*>(Z + (size_t)r * N + n);
        float v[4] = {(float)z.x * sc, (float)z.y * sc, (float)z.z * sc, (float)z.w * sc};
        fwht128(v, lane);
        float sv[4];
        ld4f<half>(svh + (size_t)(r % G) * N + n, sv);
        if (out_bf16) {
            uint2 u;
            __nv_bfloat16* e = reinterpret_cast<__nv_bfloat16*>(&u);
#pragma unroll
            for (int j = 0; j < 4; ++j) e[j] = __float2bfloat16_rn(v[j] * HAD_SCALE * sv[j]);
            *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(out) + r * ldy + n) = u;
        } else {
            float4 y;
            y.x = v[0] * HAD_SCALE * sv[0]; y.y = v[1] * HAD_SCALE * sv[1];
            y.z = v[2] * HAD_SCALE * sv[2]; y.w = v[3] * HAD_SCALE * sv[3];
            *reinterpret_cast<float4*>(reinterpret_cast<float*>(out) + r * ldy + n) = y;
        }
    }
}

__global__ void down_combine_kernel(const float* __restrict__ Z, const int* __restrict__ pick,
                                    const half* __restrict__ svh_d,
                                    const float* __restrict__ wts, float* __restrict__ out, int P, int D, int SK,
                                    int E, int slots) {
    pdl_enter();
    __shared__ float4 part[32][32];
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blk * 128 + 4 * lane;
    const int p = r * slots + k;
    const int e = pick[p];
    float o[4];
    if (e >= 0) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.f;
            for (int q = 0; q < SK; ++q) s += Z[((size_t)q * P + p) * D + n + j];
            v[j] = s;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * __half2float(svh_d[(size_t)e * D + n + j]);
    } else {
        // A negative pick is in no group (group_small_kernel), so Z holds nothing of it: its term
        // is exactly 0. DSV41_EXPERT_TOPP's pruned picks take this branch.
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = 0.f;
    }
    part[k][lane] = make_float4(o[0], o[1], o[2], o[3]);
    __syncthreads();
    if (k != 0) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < slots; ++q) {
        const float w = wts[r * slots + q];
        const float4 u = part[q][lane];
        acc[0] = fmaf(w, u.x, acc[0]);
        acc[1] = fmaf(w, u.y, acc[1]);
        acc[2] = fmaf(w, u.z, acc[2]);
        acc[3] = fmaf(w, u.w, acc[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) out[(size_t)r * D + n + j] = acc[j];
}

// down_combine_kernel then glm.cu's moe_out_kernel on its row (prefill-pg): bf16(acc + shared) (or
// bf16(0 + acc) with no shared expert) stored straight from the combine, as moe_out computes it.
__global__ void down_combine_bf_kernel(const float* __restrict__ Z, const int* __restrict__ pick,
                                    const half* __restrict__ svh_d,
                                    const float* __restrict__ wts, const float* __restrict__ sh, __nv_bfloat16* __restrict__ out, int P, int D, int SK,
                                    int E, int slots) {
    pdl_enter();
    __shared__ float4 part[32][32];
    const int r = blockIdx.x, blk = blockIdx.y;
    const int k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blk * 128 + 4 * lane;
    const int p = r * slots + k;
    const int e = pick[p];
    float o[4];
    if (e >= 0) {
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float s = 0.f;
            for (int q = 0; q < SK; ++q) s += Z[((size_t)q * P + p) * D + n + j];
            v[j] = s;
        }
        fwht128(v, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = v[j] * HAD_SCALE * __half2float(svh_d[(size_t)e * D + n + j]);
    } else {
        // A negative pick is in no group (group_small_kernel), so Z holds nothing of it: its term
        // is exactly 0. DSV41_EXPERT_TOPP's pruned picks take this branch.
#pragma unroll
        for (int j = 0; j < 4; ++j) o[j] = 0.f;
    }
    part[k][lane] = make_float4(o[0], o[1], o[2], o[3]);
    __syncthreads();
    if (k != 0) return;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < slots; ++q) {
        const float w = wts[r * slots + q];
        const float4 u = part[q][lane];
        acc[0] = fmaf(w, u.x, acc[0]);
        acc[1] = fmaf(w, u.y, acc[1]);
        acc[2] = fmaf(w, u.z, acc[2]);
        acc[3] = fmaf(w, u.w, acc[3]);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const size_t o = (size_t)r * D + n + j;
        out[o] = __float2bfloat16_rn(sh ? acc[j] + sh[o] : 0.f + acc[j]);
    }
}

// Lightweight top-k weighted combine over pre-rotated bf16 expert outputs from exl3m_prefill_fat_down.
__global__ void down_combine_prerot_kernel(const __nv_bfloat16* __restrict__ Z, const int* __restrict__ pick,
                                           const float* __restrict__ wts, float* __restrict__ out, int D, int slots) {
    pdl_enter();
    const int r = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < slots; ++q) {
        const int p = r * slots + q;
        if (pick[p] < 0) continue;
        const float w = wts[p];
        const uint2 u = *reinterpret_cast<const uint2*>(Z + (size_t)p * D + n);
        const __nv_bfloat16* eb = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = fmaf(w, __bfloat162float(eb[j]), acc[j]);
    }
    *reinterpret_cast<float4*>(out + (size_t)r * D + n) = make_float4(acc[0], acc[1], acc[2], acc[3]);
}

__global__ void down_combine_prerot_bf_kernel(const __nv_bfloat16* __restrict__ Z, const int* __restrict__ pick,
                                              const float* __restrict__ wts, const float* __restrict__ sh,
                                              __nv_bfloat16* __restrict__ out, int D, int slots) {
    pdl_enter();
    const int r = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int q = 0; q < slots; ++q) {
        const int p = r * slots + q;
        if (pick[p] < 0) continue;
        const float w = wts[p];
        const uint2 u = *reinterpret_cast<const uint2*>(Z + (size_t)p * D + n);
        const __nv_bfloat16* eb = reinterpret_cast<const __nv_bfloat16*>(&u);
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = fmaf(w, __bfloat162float(eb[j]), acc[j]);
    }
    uint2 ou;
    __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ou);
    if (sh) {
        const float4 s4 = *reinterpret_cast<const float4*>(sh + (size_t)r * D + n);
        ob[0] = __float2bfloat16_rn(acc[0] + s4.x);
        ob[1] = __float2bfloat16_rn(acc[1] + s4.y);
        ob[2] = __float2bfloat16_rn(acc[2] + s4.z);
        ob[3] = __float2bfloat16_rn(acc[3] + s4.w);
    } else {
#pragma unroll
        for (int j = 0; j < 4; ++j) ob[j] = __float2bfloat16_rn(acc[j]);
    }
    *reinterpret_cast<uint2*>(out + (size_t)r * D + n) = ou;
}

// down_combine_kernel for an exlr8 pack, one rotation a row instead of one a pick. exlr8's down has
// svh = signs.out (the layer's) x one scale a 128-block (the expert's, either sign), so
// sum_k w_k ((z_k @ H) * svh_k) = ((sum_k w_k c_k z_k) @ H) * sign(svh of the first pick), c_k the pick's
// block constant against the first pick's sign. Program (row, 128-block of the width): one warp.
__global__ void down_combine_shared_kernel(const float* __restrict__ Z, const int* __restrict__ pick,
                                           const half* __restrict__ svh_d, const float* __restrict__ wts,
                                           float* __restrict__ out, int P, int D, int SK, int E, int slots) {
    pdl_enter();
    const int r = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    int e0 = -1;
    for (int k = 0; k < slots && e0 < 0; ++k) e0 = pick[r * slots + k];
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (e0 >= 0) {
        const half* sv = svh_d + (size_t)e0 * D + blk * 128;
        const float s0 = (__half_as_ushort(sv[0]) & 0x8000u) ? -1.f : 1.f;
        for (int k = 0; k < slots; ++k) {
            const int p = r * slots + k;
            const int e = pick[p];
            if (e < 0) continue;
            const float c = wts[p] * (__half2float(svh_d[(size_t)e * D + blk * 128]) * s0);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float sum = 0.f;
                for (int q = 0; q < SK; ++q) sum += Z[((size_t)q * P + p) * D + n + j];
                acc[j] = fmaf(c, sum, acc[j]);
            }
        }
        fwht128(acc, lane);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float y = acc[j] * HAD_SCALE;
            acc[j] = (__half_as_ushort(sv[4 * lane + j]) & 0x8000u) ? -y : y;
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) out[(size_t)r * D + n + j] = acc[j];
}

// Grouping in one block: distinct arena slots (< E) in id order, members = row * 32 + k, -1 after the last.
// Only used for small E; the decode path uses group_small_kernel below.
constexpr int GROUP_THREADS = 1024;
constexpr int GROUP_PER_THREAD = 4;

__global__ void __launch_bounds__(GROUP_THREADS) group_kernel(const int* __restrict__ pick, int* __restrict__ uids,
                                                              int* __restrict__ ucount, int* __restrict__ members,
                                                              int R, int slots, int E, int maxm) {
    pdl_enter();
    extern __shared__ int sh_pick[];
    __shared__ int warp_tot[GROUP_THREADS / 32];
    const int n = R * slots;
    for (int i = threadIdx.x; i < n; i += GROUP_THREADS) sh_pick[i] = pick[i];
    __syncthreads();
    int cnt[GROUP_PER_THREAD];
    int used = 0;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        int c = 0;
        if (e < E)
            for (int i = 0; i < n; ++i) c += sh_pick[i] == e;
        cnt[q] = c;
        used += c > 0;
    }
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int inc = used;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        int v = __shfl_up_sync(0xffffffffu, inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) warp_tot[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        int v = warp_tot[lane];
        int s = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            int x = __shfl_up_sync(0xffffffffu, s, o);
            if (lane >= o) s += x;
        }
        warp_tot[lane] = s - v;
        if (lane == 31) ucount[0] = s;
    }
    __syncthreads();
    int place = warp_tot[warp] + inc - used;
#pragma unroll
    for (int q = 0; q < GROUP_PER_THREAD; ++q) {
        if (cnt[q] == 0) continue;
        const int e = threadIdx.x * GROUP_PER_THREAD + q;
        uids[place] = e;
        int j = 0;
        for (int i = 0; i < n && j < maxm; ++i)
            if (sh_pick[i] == e) members[place * maxm + j++] = (i / slots) * 32 + (i % slots);
        for (; j < maxm; ++j) members[place * maxm + j] = -1;
        ++place;
    }
}

// Decode grouping: distinct arena slots in first-occurrence order, O(P^2) and FIXED SHAPE, so it
// is graph-capturable.  The arena can have >10k slots but a decode call routes at most 64 picks,
// so scanning the picks (not every slot) is both cheap and independent of the arena size.
//
// One thread per pick (two warps): pick i is a group leader if no earlier pick names its slot; its
// group index is the number of leaders before it (two ballots), and it writes its own uid and
// members. A negative pick (DSV41_EXPERT_TOPP's pruned slot) leads no group and joins none, so
// nothing of it is read.  Same output as the serial scan it replaced -- leaders in first-occurrence order,
// members ascending -- which took 38-48 us a layer on the decode critical path (thread 0 alone,
// a dependent global load per comparison); this takes a few.
__global__ void __launch_bounds__(64) group_small_kernel(const int* __restrict__ pick, int* __restrict__ uids,
                                                         int* __restrict__ ucount, int* __restrict__ members,
                                                         int P, int slots, int maxm) {
    pdl_enter();
    __shared__ int sp[64];
    __shared__ unsigned lead0;
    const int i = threadIdx.x, lane = i & 31;
    if (i < P) sp[i] = pick[i];
    __syncthreads();
    bool lead = false;
    int e = 0;
    if (i < P) {
        e = sp[i];
        lead = e >= 0;
        for (int j = 0; j < i && lead; ++j)
            if (sp[j] == e) lead = false;
    }
    const unsigned b = __ballot_sync(0xffffffffu, lead);
    if (i == 0) lead0 = b;
    __syncthreads();
    const int n = __popc(b & ((1u << lane) - 1u)) + (i >= 32 ? __popc(lead0) : 0);
    if (lead) {
        uids[n] = e;
        int m = 0;
        for (int j = i; j < P && m < maxm; ++j)
            if (sp[j] == e) members[n * maxm + m++] = (j / slots) * 32 + (j % slots);
        for (; m < maxm; ++m) members[n * maxm + m] = -1;
    }
    if (i == 63) ucount[0] = __popc(lead0) + __popc(b);
}


// ---------------------------------------------------------------- multi-matrix decode GEMM (GDP in-projections)
// NemoChonk's GDP mixer reads the same normed x through four EXL3 matrices (wq | wk | wv | wo_gate,
// same K, different N/SK/suh/svh). Decode used to issue them as 4 x dense_rot + 4 grouped launches +
// 2 dense_out = 10 dependent launches a block; with tiny grids (36..96 CTAs on 48 SMs) each launch
// left the GPU partly idle in its ramp and tail. These three kernels issue the same work as one
// rot, one GEMM and one split-sum launch. Every output element is produced by the same instructions
// in the same order as the per-matrix path (same NT=8/W=4/PF=-2 tiling, the same per-matrix SK, the
// same RMAX, the same epilogues), so the result is bit-identical; only the CTA -> work mapping and
// the launch count change.
constexpr int MD_MAX = 4;
struct MultiDenseDesc {
    const half* X[MD_MAX];        // rotated input of each matrix [rows, K] (fp16)
    const uint32_t* T[MD_MAX];    // trellis
    const half* svh[MD_MAX];
    const half* suh[MD_MAX];
    void* out[MD_MAX];            // final output (bf16 or fp32), row stride ldy
    float* Z[MD_MAX];             // SK > 1: partials [SK, rows, N]
    int N[MD_MAX], SK[MD_MAX], k2[MD_MAX], ldy[MD_MAX];
    int cta0[MD_MAX + 1];         // GEMM CTA prefix (cta0[nmat] = total)
    int ob0[MD_MAX + 1];          // split-sum block prefix over the SK > 1 matrices
    int nmat;
};

template <typename TIN>
__global__ void multi_rot_kernel(const TIN* __restrict__ x, int x_stride, const __grid_constant__ MultiDenseDesc d, int K) {
    pdl_enter();
    const int r = blockIdx.x, blk = blockIdx.y, lane = threadIdx.x, mi = blockIdx.z;
    const half* s = d.suh[mi] + blk * 128 + 4 * lane;
    const TIN* xr = x + (size_t)r * x_stride + blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = to_f<TIN>(xr[j]) * __half2float(s[j]);
    fwht128(v, lane);
    half* o = const_cast<half*>(d.X[mi]) + (size_t)r * K + blk * 128 + 4 * lane;
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __float2half_rn(v[j] * HAD_SCALE);
}

template <int CB, int LO, int HI, int RMAX>
__global__ void __launch_bounds__(4 * 32) multi_dense_kernel(const __grid_constant__ MultiDenseDesc d, int K, int rows,
                                                            int out_bf16) {
    constexpr int NT = 8, W = 4, S = 2;
    pdl_enter();
    int mi = 0;
#pragma unroll
    for (int i = 1; i < MD_MAX; ++i)
        if (i < d.nmat && (int)blockIdx.x >= d.cta0[i]) mi = i;
    const int N = d.N[mi], SK = d.SK[mi];
    const int NB = N / (16 * NT);
    const int local = (int)blockIdx.x - d.cta0[mi];
    const int split = local / NB, nb = local % NB;
    const half* X = d.X[mi];
    const uint32_t* T = d.T[mi];
    const int k2 = d.k2[mi];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KT = K >> 4, NTILES = N >> 4;

    __shared__ int rows_sh[16];
    if (threadIdx.x < 16) rows_sh[threadIdx.x] = ((int)threadIdx.x < RMAX && (int)threadIdx.x < rows) ? (int)threadIdx.x : -1;
    __syncthreads();
    const int r0 = rows_sh[g], r1 = (RMAX > 8) ? rows_sh[g + 8] : -1;
    const half* x0 = X + (size_t)(r0 < 0 ? 0 : r0) * K + 2 * t;
    const half* x1 = X + (size_t)(r1 < 0 ? 0 : r1) * K + 2 * t;

    const int per_split = KT / SK, per_warp = per_split / W;
    const int kt0 = split * per_split + warp * per_warp;
    const int nt0 = nb * NT;
    extern __shared__ __align__(16) uint32_t dyn_sh[];
    constexpr int ring_words = S * NT * 4 * HI;

    float acc[NT][2][4];
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[i][h][c] = 0.f;

    switch (k2) {
#define EXL3_CASE(K2_)                                                                                          \
    case K2_:                                                                                                   \
        if constexpr (K2_ >= LO && K2_ <= HI) {                                                                 \
            warp_tiles_cp<CB, K2_, NT, S, (RMAX <= 8)>(T, NTILES, kt0, per_warp, nt0, x0, x1, r0 >= 0, r1 >= 0,  \
                                                       lane, acc, dyn_sh + warp * ring_words);                 \
        } else                                                                                                  \
            __trap();                                                                                           \
        break;
        EXL3_CASE(2) EXL3_CASE(3) EXL3_CASE(4) EXL3_CASE(5) EXL3_CASE(6) EXL3_CASE(7) EXL3_CASE(8)
        EXL3_CASE(9) EXL3_CASE(10) EXL3_CASE(11) EXL3_CASE(12) EXL3_CASE(13) EXL3_CASE(14) EXL3_CASE(15)
        EXL3_CASE(16)
#undef EXL3_CASE
        default:
            __trap();
    }

    __syncthreads();   // every warp is done with its ring, which red overlays
    float (*red)[RMAX][NT * 16] = reinterpret_cast<float (*)[RMAX][NT * 16]>(dyn_sh);
#pragma unroll
    for (int i = 0; i < NT; ++i)
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int col = i * 16 + h * 8 + 2 * t;
            if (g < RMAX) {
                red[warp][g][col] = acc[i][h][0];
                red[warp][g][col + 1] = acc[i][h][1];
            }
            if constexpr (RMAX > 8) {
                red[warp][g + 8][col] = acc[i][h][2];
                red[warp][g + 8][col + 1] = acc[i][h][3];
            }
        }
    __syncthreads();
    if (SK == 1) {
        // grouped_kernel's fused dense_out epilogue (SK == 1, slots == 1), at the matrix's row stride
        const half* svh = d.svh[mi];
        void* out = d.out[mi];
        const int n0 = nt0 * 16 + 4 * lane;
        const size_t stride = (size_t)d.ldy[mi];
        for (int row = warp; row < RMAX; row += W) {
            const int r = rows_sh[row];
            if (r < 0) continue;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = 4 * lane + j;
                float s = red[0][row][col];
#pragma unroll
                for (int w = 1; w < W; ++w) s += red[w][row][col];
                v[j] = s;
            }
            fwht128(v, lane);
            const half* sv = svh + n0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float y = v[j] * HAD_SCALE * __half2float(sv[j]);
                if (out_bf16)
                    reinterpret_cast<__nv_bfloat16*>(out)[(size_t)r * stride + n0 + j] = __float2bfloat16_rn(y);
                else
                    reinterpret_cast<float*>(out)[(size_t)r * stride + n0 + j] = y;
            }
        }
        return;
    }
    float* Z = d.Z[mi];
    for (int idx = threadIdx.x; idx < RMAX * NT * 16; idx += W * 32) {
        const int row = idx / (NT * 16), col = idx % (NT * 16);
        const int r = rows_sh[row];
        if (r < 0) continue;
        float s = red[0][row][col];
#pragma unroll
        for (int w = 1; w < W; ++w) s += red[w][row][col];
        Z[((size_t)split * rows + r) * N + nt0 * 16 + col] = s;
    }
}

// dense_out_kernel (G == 1) over every SK > 1 matrix of a MultiDenseDesc: one launch
__global__ void multi_dense_out_kernel(const __grid_constant__ MultiDenseDesc d, int rows, int out_bf16) {
    pdl_enter();
    int mi = -1;
    for (int i = 0; i < d.nmat; ++i)
        if (d.SK[i] > 1 && (int)blockIdx.y >= d.ob0[i] && (int)blockIdx.y < d.ob0[i + 1]) mi = i;
    if (mi < 0) return;
    const int N = d.N[mi], SK = d.SK[mi];
    const float* Z = d.Z[mi];
    const size_t ldy = (size_t)d.ldy[mi];
    const int r = blockIdx.x, blk = (int)blockIdx.y - d.ob0[mi], lane = threadIdx.x;
    const int n = blk * 128 + 4 * lane;
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float s = 0.f;
        for (int q = 0; q < SK; ++q) s += Z[((size_t)q * rows + r) * N + n + j];
        v[j] = s;
    }
    fwht128(v, lane);
    const half* sv = d.svh[mi] + n;
    void* out = d.out[mi];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float y = v[j] * HAD_SCALE * __half2float(sv[j]);
        if (out_bf16)
            reinterpret_cast<__nv_bfloat16*>(out)[r * ldy + n + j] = __float2bfloat16_rn(y);
        else
            reinterpret_cast<float*>(out)[r * ldy + n + j] = y;
    }
}


}  // namespace exl3

// ---------------------------------------------------------------- C ABI (ctypes; no torch/libtorch)

extern "C" {

void exl3m_group(const int* pick, int* uids, int* ucount, int* members, int R, int slots, int E, int maxm,
                 cudaStream_t s) {
    // decode-sized: group the picks, not the arena.  E is unused here (kept for ABI stability).
    (void)E;
    const int P = R * slots;
    EXL3_CHECK(P <= 64, "decode grouping takes at most 64 picks");
    pdl_launch(exl3::group_small_kernel, 1, 64, 0, s, pick, uids, ucount, members, P, slots, maxm);
}

static inline bool al8(const void* p) { return ((uintptr_t)p & 7) == 0; }
static inline bool al16(const void* p) { return ((uintptr_t)p & 15) == 0; }
// prefill-pg's wide forms (rot_in4 / dense_rot4 / dense_out4): on unless EXL3_ROT4=0, and only where
// the accesses are aligned. Read once.
static bool rot4_on() {
    static int on = -1;
    if (on < 0) { const char* v = getenv("EXL3_ROT4"); on = !(v && v[0] == '0'); }
    return on == 1;
}

static bool rotw_on() {
    static int w = -1;
    if (w < 0) { const char* v = getenv("EXL3_ROTW"); w = !(v && v[0] == '0'); }
    return w == 1;
}

void exl3m_rot_in(const void* x, int x_stride, const int* pick, const void* suh0, const void* suh1, void* out0,
                  void* out1, int rows, int K, int slots, int E, int x_bf16, cudaStream_t s) {
    const int P = rows * slots;
    if (rot4_on() && P > 64 && al8(x) && x_stride % 4 == 0 && al8(suh0) && al8(suh1) && al8(out0) && al8(out1) && K % 128 == 0) {
        if (rotw_on()) {
            const unsigned g = (unsigned)((P + 7) / 8);
            if (x_bf16)
                pdl_launch(exl3::rot_in4w_kernel<__nv_bfloat16>, g, 256, 0, s, (const __nv_bfloat16*)x, x_stride, pick,
                           (const half*)suh0, (const half*)suh1, (half*)out0, (half*)out1, K, slots, P);
            else
                pdl_launch(exl3::rot_in4w_kernel<half>, g, 256, 0, s, (const half*)x, x_stride, pick, (const half*)suh0,
                           (const half*)suh1, (half*)out0, (half*)out1, K, slots, P);
            return;
        }
        dim3 grid4((unsigned)((P + exl3::ROT_WARPS - 1) / exl3::ROT_WARPS), (unsigned)(K / 128), 2);
        if (x_bf16)
            pdl_launch(exl3::rot_in4_kernel<__nv_bfloat16>, grid4, exl3::ROT_WARPS * 32, 0, s, (const __nv_bfloat16*)x, x_stride,
                       pick, (const half*)suh0, (const half*)suh1, (half*)out0, (half*)out1, K, slots, P);
        else
            pdl_launch(exl3::rot_in4_kernel<half>, grid4, exl3::ROT_WARPS * 32, 0, s, (const half*)x, x_stride, pick,
                       (const half*)suh0, (const half*)suh1, (half*)out0, (half*)out1, K, slots, P);
        return;
    }
    dim3 grid((unsigned)(rows * slots), (unsigned)(K / 128), 2);
    if (x_bf16)
        pdl_launch(exl3::rot_in_kernel<__nv_bfloat16>, grid, 32, 0, s, (const __nv_bfloat16*)x, x_stride, pick,
                                                               (const half*)suh0, (const half*)suh1, (half*)out0,
                                                               (half*)out1, K, slots, E);
    else
        pdl_launch(exl3::rot_in_kernel<half>, grid, 32, 0, s, (const half*)x, x_stride, pick, (const half*)suh0,
                                                      (const half*)suh1, (half*)out0, (half*)out1, K, slots, E);
}

// The FP8 gate/up's input (TIDELM_FP8_GU, prefill-pg): rot_in8 into out0 / out1 (the fp16 buffers: e4m3 rows
// [P][K], then the P float scales at byte P * K).
void exl3m_rot_in8(const void* x, int x_stride, const int* pick, const void* suh0, const void* suh1, void* out0,
                   void* out1, int rows, int K, int slots, int x_bf16, cudaStream_t s) {
    const int P = rows * slots;
    EXL3_CHECK(K % 128 == 0 && K <= 8192, "rot_in8: K a multiple of 128, at most 8192");
    uint8_t* o0 = static_cast<uint8_t*>(out0);
    uint8_t* o1 = static_cast<uint8_t*>(out1);
    float* xs0 = reinterpret_cast<float*>(o0 + (size_t)P * K);
    float* xs1 = reinterpret_cast<float*>(o1 + (size_t)P * K);
    dim3 grid((unsigned)P, 2);
    if (x_bf16)
        pdl_launch(exl3::rot_in8_kernel<__nv_bfloat16>, grid, 1024, 0, s, (const __nv_bfloat16*)x, x_stride, pick,
                   (const half*)suh0, (const half*)suh1, o0, o1, xs0, xs1, K, slots);
    else
        pdl_launch(exl3::rot_in8_kernel<half>, grid, 1024, 0, s, (const half*)x, x_stride, pick, (const half*)suh0,
                   (const half*)suh1, o0, o1, xs0, xs1, K, slots);
}

void exl3m_grouped_out(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                       const int* k2_1, const int* uids, const int* ucount, const int* members, float* Z, int K, int N,
                       int P, int SK, int maxm, int slots, int nexp_max, int mats, int nt, int warps, int pf, int lo,
                       int hi, int cb, int row_cap, const void* svh, void* out, int out_bf16, cudaStream_t s) {
    if (cb == 6) exl3::grouped_launch<6>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                         maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s);
    else if (cb == 5) exl3::grouped_launch<5>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                         maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s);
    else if (cb == 4) exl3::grouped_launch<4>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                         maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s);
    else if (cb == 3) exl3::grouped_launch<3>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                         maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s);
    else if (cb == 2) exl3::grouped_launch<2>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                         maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s);
    else if (cb == 1) exl3::grouped_launch<1>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                              maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s);
    else exl3::grouped_launch<0>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK, maxm, slots,
                                 nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s);
}

void exl3m_grouped_out_strided(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                               const int* k2_1, const int* uids, const int* ucount, const int* members, float* Z, int K,
                               int N, int P, int SK, int maxm, int slots, int nexp_max, int mats, int nt, int warps,
                               int pf, int lo, int hi, int cb, int row_cap, const void* svh, void* out, int out_bf16,
                               int out_stride, cudaStream_t s) {
    if (cb == 6) exl3::grouped_launch<6>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                         maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s, out_stride);
    else if (cb == 5) exl3::grouped_launch<5>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                              maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s, out_stride);
    else if (cb == 4) exl3::grouped_launch<4>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                              maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s, out_stride);
    else if (cb == 3) exl3::grouped_launch<3>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                              maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s, out_stride);
    else if (cb == 2) exl3::grouped_launch<2>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                              maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s, out_stride);
    else if (cb == 1) exl3::grouped_launch<1>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK,
                                              maxm, slots, nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s, out_stride);
    else exl3::grouped_launch<0>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK, maxm, slots,
                                 nexp_max, mats, nt, warps, pf, lo, hi, row_cap, svh, out, out_bf16, s, out_stride);
}

void exl3m_grouped_cap(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                       const int* k2_1, const int* uids, const int* ucount, const int* members, float* Z, int K, int N,
                       int P, int SK, int maxm, int slots, int nexp_max, int mats, int nt, int warps, int pf, int lo,
                       int hi, int cb, int row_cap, cudaStream_t s) {
    exl3m_grouped_out(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK, maxm, slots, nexp_max,
                      mats, nt, warps, pf, lo, hi, cb, row_cap, nullptr, nullptr, 0, s);
}

void exl3m_grouped(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                   const int* k2_1, const int* uids, const int* ucount, const int* members, float* Z, int K, int N,
                   int P, int SK, int maxm, int slots, int nexp_max, int mats, int nt, int warps, int pf, int lo,
                   int hi, int cb, cudaStream_t s) {
    exl3m_grouped_cap(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, SK, maxm, slots, nexp_max,
                      mats, nt, warps, pf, lo, hi, cb, maxm, s);
}

void exl3m_prefill(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                   const int* k2_1, const int* uids, const int* ucount, const int* members, float* Z, int K, int N,
                   int P, int slots, int nblocks, int mats, int bm, int nt, int warps, int pf, int lo, int hi,
                   cudaStream_t s) {
    exl3::prefill_launch<2>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats,
                            bm, nt, warps, pf, lo, hi, s);
}

void exl3m_prefill_smem(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                        const int* k2_1, const int* uids, const int* ucount, const int* members, float* Z, int K,
                        int N, int P, int slots, int nblocks, int mats, int warps, int mtw, int ntb, int pf, int lo,
                        int hi, cudaStream_t s) {
    exl3::prefill_smem_launch<2>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks,
                                 mats, warps, mtw, ntb, pf, lo, hi, s);
}

// mode 1/2: the probes (bench-only; output is not the GEMM's). mode -S: cp.async with S raw stages,
// bit-identical to exl3m_prefill_smem at the same W/MTW/NTB (the decode order and mma chain are the
// same; only how the raw trellis words reach the SM changes).
void exl3m_prefill_smem_mode(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1,
                             const int* k2_0, const int* k2_1, const int* uids, const int* ucount,
                             const int* members, float* Z, int K, int N, int P, int slots, int nblocks, int mats,
                             int warps, int mtw, int ntb, int mode, cudaStream_t s) {
    exl3::prefill_smem_mode_launch<2>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots,
                                      nblocks, mats, warps, mtw, ntb, mode, s);
}

// exl3m_prefill_smem_mode's 4x1x8 tile at cp.async depth 4 for a mixed-width arena: codebook cb (cb_pair's
// numbering), widths up to hi (K2 = 2 x bits: 6 or 8).
void exl3m_prefill_smem_cb(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                           const int* k2_1, const int* uids, const int* ucount, const int* members, float* Z, int K,
                           int N, int P, int slots, int nblocks, int mats, int cb, int hi, cudaStream_t s) {
    if (cb == 1 && hi <= 8)
        exl3::prefill_smem_cb_launch<1, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots,
                                           nblocks, mats, s);
    else if (cb == 2 && hi <= 8)
        exl3::prefill_smem_cb_launch<2, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots,
                                           nblocks, mats, s);
    else if (cb == 3 && hi <= 8)
        exl3::prefill_smem_cb_launch<3, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots,
                                           nblocks, mats, s);
    else if (cb == 4 && hi <= 8)
        exl3::prefill_smem_cb_launch<4, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots,
                                           nblocks, mats, s);
    else if (cb == 5 && hi <= 8)
        exl3::prefill_smem_cb_launch<5, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots,
                                           nblocks, mats, s);
    else if (cb == 6 && hi <= 8)
        exl3::prefill_smem_cb_launch<6, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots,
                                           nblocks, mats, s);
    else EXL3_CHECK(false, "smem prefill (mixed widths): codebook mul1, mcg or exlr8's, widths up to 4 bits");
}

// The fat tile (prefill_fat_kernel) for a mixed-width arena: codebook cb (2 mul1, 1 mcg), widths up to
// hi (K2 = 2 x bits: 6 or 8); mats 2 gate / up over X0 / X1, mats 1 the down matrix over X0. Z as
// exl3m_prefill_smem's, bit for bit.
void exl3m_prefill_fat(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                       const int* k2_1, const int* uids, const int* ucount, const int* members, float* Z, int K,
                       int N, int P, int slots, int nblocks, int mats, int cb, int hi, cudaStream_t s) {
    if (cb == 1 && hi <= 6)
        exl3::prefill_fat_launch<1, 6>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else if (cb == 1 && hi <= 8)
        exl3::prefill_fat_launch<1, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else if (cb == 2 && hi <= 6)
        exl3::prefill_fat_launch<2, 6>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else if (cb == 2 && hi <= 8)
        exl3::prefill_fat_launch<2, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else if (cb == 3 && hi <= 6)
        exl3::prefill_fat_launch<3, 6>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else if (cb == 3 && hi <= 8)
        exl3::prefill_fat_launch<3, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else if (cb == 4 && hi <= 6)
        exl3::prefill_fat_launch<4, 6>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else if (cb == 4 && hi <= 8)
        exl3::prefill_fat_launch<4, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else if (cb == 5 && hi <= 6)
        exl3::prefill_fat_launch<5, 6>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else if (cb == 5 && hi <= 8)
        exl3::prefill_fat_launch<5, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else if (cb == 6 && hi <= 6)
        exl3::prefill_fat_launch<6, 6>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else if (cb == 6 && hi <= 8)
        exl3::prefill_fat_launch<6, 8>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, Z, K, N, P, slots, nblocks, mats, s);
    else EXL3_CHECK(false, "fat prefill: codebook mul1, mcg or exlr8's, widths up to 4 bits");
}

// exl3m_prefill_fat (mats 2) and exl3m_gateup in one launch: the rotated, activated down input xd
// [P][N] fp16, bit for bit the pair's.
void exl3m_prefill_fat_gateup(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                              const int* k2_1, const int* uids, const int* ucount, const int* members, int K, int N,
                              int P, int slots, int nblocks, int cb, int hi, const void* svh_g, const void* svh_u,
                              const void* suh_d, int suh_d_stride, float limit, void* xd, cudaStream_t s) {
#define EXL3_FG(CB_, HI_) exl3::prefill_fat_gateup_launch<CB_, HI_>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, K, N, P, \
                                                                   slots, nblocks, svh_g, svh_u, suh_d, suh_d_stride, limit, xd, s)
    if (cb == 1 && hi <= 6) EXL3_FG(1, 6);
    else if (cb == 1 && hi <= 8) EXL3_FG(1, 8);
    else if (cb == 2 && hi <= 6) EXL3_FG(2, 6);
    else if (cb == 2 && hi <= 8) EXL3_FG(2, 8);
    else if (cb == 3 && hi <= 6) EXL3_FG(3, 6);
    else if (cb == 3 && hi <= 8) EXL3_FG(3, 8);
    else if (cb == 4 && hi <= 6) EXL3_FG(4, 6);
    else if (cb == 4 && hi <= 8) EXL3_FG(4, 8);
    else if (cb == 5 && hi <= 6) EXL3_FG(5, 6);
    else if (cb == 5 && hi <= 8) EXL3_FG(5, 8);
    else if (cb == 6 && hi <= 6) EXL3_FG(6, 6);
    else if (cb == 6 && hi <= 8) EXL3_FG(6, 8);
    else EXL3_CHECK(false, "fat prefill: codebook mul1, mcg or exlr8's, widths up to 4 bits");
#undef EXL3_FG
}

// exl3m_prefill_fat_gateup with exl3m_rot_in folded in (TIDELM_FAT_ROT, rotkda): x / x_stride / suh0 / suh1
// as exl3m_rot_in takes them (x bf16); xd bit for bit the rot_in + fat pair's. 0 when the shape / alignment
// is not one it takes (the caller then runs the pair).
int exl3m_prefill_fat_gateup_rot(const void* x, int x_stride, const void* suh0, const void* suh1, const int64_t* tp0,
                                 const int64_t* tp1, const int* k2_0, const int* k2_1, const int* uids, const int* ucount,
                                 const int* members, int K, int N, int P, int slots, int nblocks, int cb, int hi,
                                 const void* svh_g, const void* svh_u, const void* suh_d, int suh_d_stride, float limit,
                                 void* xd, cudaStream_t s) {
    if (!(al8(x) && x_stride % 4 == 0 && al8(suh0) && al8(suh1) && K % 128 == 0)) return 0;
#define EXL3_FGR(CB_, HI_) exl3::prefill_fat_gateup_rot_launch<CB_, HI_>(x, x_stride, suh0, suh1, tp0, tp1, k2_0, k2_1, uids, \
                                                                        ucount, members, K, N, P, slots, nblocks, svh_g,   \
                                                                        svh_u, suh_d, suh_d_stride, limit, xd, s)
    if (cb == 1 && hi <= 6) EXL3_FGR(1, 6);
    else if (cb == 1 && hi <= 8) EXL3_FGR(1, 8);
    else if (cb == 2 && hi <= 6) EXL3_FGR(2, 6);
    else if (cb == 2 && hi <= 8) EXL3_FGR(2, 8);
    else if (cb == 3 && hi <= 6) EXL3_FGR(3, 6);
    else if (cb == 3 && hi <= 8) EXL3_FGR(3, 8);
    else if (cb == 4 && hi <= 6) EXL3_FGR(4, 6);
    else if (cb == 4 && hi <= 8) EXL3_FGR(4, 8);
    else if (cb == 5 && hi <= 6) EXL3_FGR(5, 6);
    else if (cb == 5 && hi <= 8) EXL3_FGR(5, 8);
    else if (cb == 6 && hi <= 6) EXL3_FGR(6, 6);
    else if (cb == 6 && hi <= 8) EXL3_FGR(6, 8);
    else return 0;
#undef EXL3_FGR
    return 1;
}

// exl3m_prefill_fat_gateup over rot_in8's e4m3 rows (TIDELM_FP8_GU, prefill-pg): not bit-exact.
void exl3m_prefill_fat_gateup8(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                               const int* k2_1, const int* uids, const int* ucount, const int* members, int K, int N,
                               int P, int slots, int nblocks, int cb, int hi, const void* svh_g, const void* svh_u,
                               const void* suh_d, int suh_d_stride, float limit, void* xd, cudaStream_t s) {
    const float* xs0 = reinterpret_cast<const float*>(static_cast<const uint8_t*>(X0) + (size_t)P * K);
    const float* xs1 = reinterpret_cast<const float*>(static_cast<const uint8_t*>(X1) + (size_t)P * K);
#define EXL3_FG8(CB_, HI_) exl3::prefill_fat_gateup8_launch<CB_, HI_>(X0, X1, xs0, xs1, tp0, tp1, k2_0, k2_1, uids, ucount, \
                                                                     members, K, N, P, slots, nblocks, svh_g, svh_u, suh_d, \
                                                                     suh_d_stride, limit, xd, s)
    if (cb == 1 && hi <= 6) EXL3_FG8(1, 6);
    else if (cb == 1 && hi <= 8) EXL3_FG8(1, 8);
    else if (cb == 2 && hi <= 6) EXL3_FG8(2, 6);
    else if (cb == 2 && hi <= 8) EXL3_FG8(2, 8);
    else if (cb == 3 && hi <= 6) EXL3_FG8(3, 6);
    else if (cb == 3 && hi <= 8) EXL3_FG8(3, 8);
    else if (cb == 4 && hi <= 6) EXL3_FG8(4, 6);
    else if (cb == 4 && hi <= 8) EXL3_FG8(4, 8);
    else if (cb == 5 && hi <= 6) EXL3_FG8(5, 6);
    else if (cb == 5 && hi <= 8) EXL3_FG8(5, 8);
    else if (cb == 6 && hi <= 6) EXL3_FG8(6, 6);
    else if (cb == 6 && hi <= 8) EXL3_FG8(6, 8);
    else EXL3_CHECK(false, "fat prefill: codebook mul1, mcg or exlr8's, widths up to 4 bits");
#undef EXL3_FG8
}

void exl3m_gateup(const float* Z, const int* pick, const void* svh_g, const void* svh_u, const void* suh_d,
                  void* xd, int rows, int P, int N, int SK, int slots, int E, int suh_d_stride, float limit,
                  int act_mode, cudaStream_t s) {
    dim3 grid((unsigned)(rows * slots), (unsigned)(N / 128));
    pdl_launch(exl3::gateup_epilogue_kernel, grid, 32, 0, s, Z, pick, (const half*)svh_g, (const half*)svh_u,
                                                     (const half*)suh_d, (half*)xd, P, N, SK, E, suh_d_stride,
                                                     limit, act_mode);
}

void exl3m_dense_rot(const void* x, int x_stride, const void* suh, void* out, int rows, int K, int G, int x_bf16,
                     cudaStream_t s) {
    if (rot4_on() && rows > 16 && al8(x) && x_stride % 4 == 0 && al8(suh) && al8(out) && K % 128 == 0) {
        if (rotw_on()) {
            const dim3 g((unsigned)((rows + 7) / 8), (unsigned)((K + 511) / 512));
            if (x_bf16)
                pdl_launch(exl3::dense_rot4w_kernel<__nv_bfloat16>, g, 256, 0, s, (const __nv_bfloat16*)x, x_stride,
                           (const half*)suh, (half*)out, K, G, rows);
            else
                pdl_launch(exl3::dense_rot4w_kernel<half>, g, 256, 0, s, (const half*)x, x_stride, (const half*)suh,
                           (half*)out, K, G, rows);
            return;
        }
        dim3 grid4((unsigned)((rows + exl3::ROT_WARPS - 1) / exl3::ROT_WARPS), (unsigned)(K / 128));
        if (x_bf16)
            pdl_launch(exl3::dense_rot4_kernel<__nv_bfloat16>, grid4, exl3::ROT_WARPS * 32, 0, s, (const __nv_bfloat16*)x,
                       x_stride, (const half*)suh, (half*)out, K, G, rows);
        else
            pdl_launch(exl3::dense_rot4_kernel<half>, grid4, exl3::ROT_WARPS * 32, 0, s, (const half*)x, x_stride,
                       (const half*)suh, (half*)out, K, G, rows);
        return;
    }
    dim3 grid((unsigned)rows, (unsigned)(K / 128));
    if (x_bf16)
        pdl_launch(exl3::dense_rot_kernel<__nv_bfloat16>, grid, 32, 0, s, (const __nv_bfloat16*)x, x_stride,
                                                                  (const half*)suh, (half*)out, K, G);
    else
        pdl_launch(exl3::dense_rot_kernel<half>, grid, 32, 0, s, (const half*)x, x_stride, (const half*)suh, (half*)out,
                                                         K, G);
}

// exl3m_rot_in for an exlr8 pack (rot_in_shared_kernel): the same arguments and outputs
void exl3m_rot_in_shared(const void* x, int x_stride, const int* pick, const void* suh0, const void* suh1, void* out0,
                         void* out1, int rows, int K, int slots, int E, int x_bf16, cudaStream_t s) {
    dim3 grid((unsigned)rows, (unsigned)(K / 128));
    if (x_bf16)
        pdl_launch(exl3::rot_in_shared_kernel<__nv_bfloat16>, grid, 32, 0, s, (const __nv_bfloat16*)x, x_stride, pick,
                                                                      (const half*)suh0, (const half*)suh1, (half*)out0,
                                                                      (half*)out1, K, slots, E);
    else
        pdl_launch(exl3::rot_in_shared_kernel<half>, grid, 32, 0, s, (const half*)x, x_stride, pick, (const half*)suh0,
                                                             (const half*)suh1, (half*)out0, (half*)out1, K, slots, E);
}

void exl3m_dense_out(const float* Z, const void* svh, void* out, int rows, int N, int SK, int G, int out_bf16,
                     int out_stride, cudaStream_t s) {
    if (rot4_on() && rows > 16 && al16(Z) && al8(svh) && (out_bf16 ? al8(out) : al16(out)) && out_stride % 4 == 0 &&
        N % 128 == 0) {
        if (rotw_on()) {
            pdl_launch(exl3::dense_out4w_kernel, dim3((unsigned)((rows + 7) / 8), (unsigned)((N + 511) / 512)), 256, 0, s, Z, (const half*)svh, out, rows, N,
                       SK, G, out_bf16, out_stride);
            return;
        }
        dim3 grid4((unsigned)((rows + exl3::ROT_WARPS - 1) / exl3::ROT_WARPS), (unsigned)(N / 128));
        pdl_launch(exl3::dense_out4_kernel, grid4, exl3::ROT_WARPS * 32, 0, s, Z, (const half*)svh, out, rows, N, SK, G,
                   out_bf16, out_stride);
        return;
    }
    dim3 grid((unsigned)rows, (unsigned)(N / 128));
    pdl_launch(exl3::dense_out_kernel, grid, 32, 0, s, Z, (const half*)svh, out, rows, N, SK, G, out_bf16, out_stride);
}

// int8 dense prefill (TIDELM_INT8_DENSE): 0 launched, 1 not applicable (the caller runs the fp16 path)
int exl3m_dense_rot8(const void* x, int x_stride, const void* suh, void* out8, void* rs, int rows, int K, int G,
                     int x_bf16, cudaStream_t s) {
    if (!(rows > 0 && al8(x) && x_stride % 4 == 0 && al8(suh) && al8(out8) && al8(rs) && K % 128 == 0)) return 1;
    const dim3 g((unsigned)((rows + 7) / 8));
    if (x_bf16)
        pdl_launch(exl3::dense_rot8w_kernel<__nv_bfloat16>, g, 256, 0, s, (const __nv_bfloat16*)x, x_stride,
                   (const half*)suh, (int8_t*)out8, (float*)rs, K, G, rows);
    else
        pdl_launch(exl3::dense_rot8w_kernel<half>, g, 256, 0, s, (const half*)x, x_stride, (const half*)suh,
                   (int8_t*)out8, (float*)rs, K, G, rows);
    return 0;
}

int exl3m_dense_out8(const void* Z, const void* rs, float ws, const void* svh, void* out, int rows, int N, int G,
                     int out_bf16, int out_stride, cudaStream_t s) {
    if (!(rows > 0 && al16(Z) && al8(svh) && (out_bf16 ? al8(out) : al16(out)) && out_stride % 4 == 0 && N % 128 == 0))
        return 1;
    pdl_launch(exl3::dense_out8w_kernel, dim3((unsigned)((rows + 7) / 8), (unsigned)((N + 511) / 512)), 256, 0, s,
               (const int*)Z, (const float*)rs, ws, (const half*)svh, out, rows, N, G, out_bf16, out_stride);
    return 0;
}

void exl3m_down_combine(const float* Z, const int* pick, const void* svh_d, const float* wts, float* out,
                        int rows, int P, int D, int SK, int slots, int E, cudaStream_t s) {
    EXL3_CHECK(slots <= 32, "at most 32 slots a row");
    dim3 grid((unsigned)rows, (unsigned)(D / 128));
    pdl_launch(exl3::down_combine_kernel, grid, (unsigned)(32 * slots), 0, s, Z, pick, (const half*)svh_d, wts, out, P, D,
                                                                      SK, E, slots);
}

// exl3m_down_combine then moe_out (bf16 at y; sh the shared expert's fp32 rows or null)
void exl3m_down_combine_bf(const float* Z, const int* pick, const void* svh_d, const float* wts, const float* sh, void* y,
                           int rows, int P, int D, int SK, int slots, int E, cudaStream_t s) {
    EXL3_CHECK(slots <= 32, "at most 32 slots a row");
    dim3 grid((unsigned)rows, (unsigned)(D / 128));
    pdl_launch(exl3::down_combine_bf_kernel, grid, (unsigned)(32 * slots), 0, s, Z, pick, (const half*)svh_d, wts, sh,
               (__nv_bfloat16*)y, P, D, SK, E, slots);
}

// exl3m_down_combine for an exlr8 pack (down_combine_shared_kernel): the same arguments and output
void exl3m_down_combine_shared(const float* Z, const int* pick, const void* svh_d, const float* wts, float* out,
                               int rows, int P, int D, int SK, int slots, int E, cudaStream_t s) {
    dim3 grid((unsigned)rows, (unsigned)(D / 128));
    pdl_launch(exl3::down_combine_shared_kernel, grid, 32, 0, s, Z, pick, (const half*)svh_d, wts, out, P, D, SK, E, slots);
}

void exl3m_prefill_fat_down(const void* X0, const int64_t* tp0, const int* k2_0, const int* uids, const int* ucount,
                            const int* members, int K, int N, int P, int slots, int nblocks, int cb, int hi,
                            const void* svh_d, void* zd_bf, cudaStream_t s) {
    if (cb == 1 && hi <= 6)
        exl3::prefill_fat_down_launch<1, 6>(X0, tp0, k2_0, uids, ucount, members, K, N, P, slots, nblocks, svh_d, zd_bf, s);
    else if (cb == 1 && hi <= 8)
        exl3::prefill_fat_down_launch<1, 8>(X0, tp0, k2_0, uids, ucount, members, K, N, P, slots, nblocks, svh_d, zd_bf, s);
    else if (cb == 2 && hi <= 6)
        exl3::prefill_fat_down_launch<2, 6>(X0, tp0, k2_0, uids, ucount, members, K, N, P, slots, nblocks, svh_d, zd_bf, s);
    else if (cb == 2 && hi <= 8)
        exl3::prefill_fat_down_launch<2, 8>(X0, tp0, k2_0, uids, ucount, members, K, N, P, slots, nblocks, svh_d, zd_bf, s);
    else
        EXL3_CHECK(false, "prefill_fat_down: codebook mul1 or mcg, hi <= 8");
}

void exl3m_down_combine_prerot(const void* Z_bf, const int* pick, const float* wts, float* out,
                               int rows, int D, int slots, cudaStream_t s) {
    dim3 grid((unsigned)rows, (unsigned)(D / 128));
    pdl_launch(exl3::down_combine_prerot_kernel, grid, 32, 0, s, (const __nv_bfloat16*)Z_bf, pick, wts, out, D, slots);
}

void exl3m_down_combine_prerot_bf(const void* Z_bf, const int* pick, const float* wts, const float* sh, void* y,
                                  int rows, int D, int slots, cudaStream_t s) {
    dim3 grid((unsigned)rows, (unsigned)(D / 128));
    pdl_launch(exl3::down_combine_prerot_bf_kernel, grid, 32, 0, s, (const __nv_bfloat16*)Z_bf, pick, wts, sh,
               (__nv_bfloat16*)y, D, slots);
}

void exl3m_grouped_gateup(const void* X0, const void* X1, const int64_t* tp0, const int64_t* tp1, const int* k2_0,
                          const int* k2_1, const int* uids, const int* ucount, const int* members, int K, int N,
                          int maxm, int slots, int nexp_max, int pf, int hi, int cb, int row_cap, const void* svh_g,
                          const void* svh_u, const void* suh_d, int suh_d_stride, float limit, void* xd,
                          cudaStream_t s) {
    if (cb == 1)
        exl3::grouped_gateup_launch<1>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, K, N, maxm, slots,
                                       nexp_max, pf, hi, row_cap, svh_g, svh_u, suh_d, suh_d_stride, limit, xd, s);
    else if (cb == 2)
        exl3::grouped_gateup_launch<2>(X0, X1, tp0, tp1, k2_0, k2_1, uids, ucount, members, K, N, maxm, slots,
                                       nexp_max, pf, hi, row_cap, svh_g, svh_u, suh_d, suh_d_stride, limit, xd, s);
    else
        EXL3_CHECK(false, "grouped_gateup: unsupported codebook");
}

void exl3m_dense_prefill_fat(const void* x, const void* tr, const void* svh, void* out, int rows, int K, int N,
                             int out_ld, int k2, int cb, int out_bf16, cudaStream_t s) {
    if (cb == 1)
        exl3::dense_prefill_fat_launch<1>(x, tr, svh, out, rows, K, N, out_ld, k2, out_bf16, s);
    else if (cb == 2)
        exl3::dense_prefill_fat_launch<2>(x, tr, svh, out, rows, K, N, out_ld, k2, out_bf16, s);
    else
        EXL3_CHECK(false, "dense_prefill_fat: unsupported codebook");
}


// Decode (rows <= 16) of up to four EXL3 matrices that read the same input x (bf16 or fp16, row
// stride x_stride): out_i = dense(x, W_i) for each i, bit-identical to exl3m_dense_rot +
// exl3m_grouped_out_strided (SK_i == 1) or exl3m_grouped_cap + exl3m_dense_out (SK_i > 1) with nt 8,
// warps 4, pf -2, lo 2, hi k2_i, row_cap rows, in three launches. xh_i: [rows, K] fp16 scratch each;
// z: fp32 scratch of sum over SK_i > 1 of SK_i * rows * N_i. Returns 0 launched, 1 not applicable
// (the caller runs the per-matrix path).
int exl3m_multi_dense(const void* x, int x_stride, int x_bf16, int rows, int K, int nmat, const void* const* suh,
                      void* const* xh, const void* const* trellis, const void* const* svh, void* const* out,
                      const int* N, const int* SK, const int* k2, const int* ldy, float* z, int cb, int out_bf16,
                      cudaStream_t s) {
    if (nmat < 1 || nmat > exl3::MD_MAX || rows < 1 || rows > 16 || K % 128 != 0 || cb != 2) return 1;
    exl3::MultiDenseDesc d = {};
    d.nmat = nmat;
    int cta = 0, ob = 0, hi = 2;
    size_t zoff = 0;
    for (int i = 0; i < nmat; ++i) {
        if (N[i] % 128 != 0 || SK[i] < 1 || (K / 16) % (SK[i] * 4) != 0 || k2[i] < 2 || k2[i] > 16) return 1;
        d.X[i] = (const half*)xh[i]; d.T[i] = (const uint32_t*)trellis[i]; d.svh[i] = (const half*)svh[i];
        d.suh[i] = (const half*)suh[i]; d.out[i] = out[i];
        d.N[i] = N[i]; d.SK[i] = SK[i]; d.k2[i] = k2[i]; d.ldy[i] = ldy[i] > 0 ? ldy[i] : N[i];
        d.cta0[i] = cta; cta += (N[i] / 128) * SK[i];
        d.ob0[i] = ob;
        if (SK[i] > 1) { d.Z[i] = z + zoff; zoff += (size_t)SK[i] * rows * N[i]; ob += N[i] / 128; }
        d.ob0[i + 1] = ob;
        if (k2[i] > hi) hi = k2[i];
    }
    d.cta0[nmat] = cta;
    // the rotations
    if (x_bf16)
        pdl_launch(exl3::multi_rot_kernel<__nv_bfloat16>, dim3((unsigned)rows, (unsigned)(K / 128), (unsigned)nmat), 32, 0, s,
                   (const __nv_bfloat16*)x, x_stride, d, K);
    else
        pdl_launch(exl3::multi_rot_kernel<half>, dim3((unsigned)rows, (unsigned)(K / 128), (unsigned)nmat), 32, 0, s,
                   (const half*)x, x_stride, d, K);
    // the GEMMs (grouped_launch's rmax and lo/hi range choice)
    const int rmax = rows <= 4 ? 4 : (rows <= 8 ? 8 : 16);
#define MD_LAUNCH_R(HI_, RM_)                                                                                   \
    pdl_launch(exl3::multi_dense_kernel<2, 2, HI_, RM_>, dim3((unsigned)cta), 128,                              \
               exl3::grouped_smem<8, 4, 2, HI_, RM_>(), s, d, K, rows, out_bf16)
#define MD_LAUNCH(HI_)                                                                                          \
    do { if (rmax == 4) MD_LAUNCH_R(HI_, 4); else if (rmax == 8) MD_LAUNCH_R(HI_, 8); else MD_LAUNCH_R(HI_, 16); } while (0)
    if (hi <= 8) MD_LAUNCH(8);
    else if (hi <= 10) MD_LAUNCH(10);
    else MD_LAUNCH(16);
#undef MD_LAUNCH
#undef MD_LAUNCH_R
    if (ob > 0)
        pdl_launch(exl3::multi_dense_out_kernel, dim3((unsigned)rows, (unsigned)ob), 32, 0, s, d, rows, out_bf16);
    return 0;
}


}  // extern "C"
