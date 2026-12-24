// Standalone check: exl3m_dense_prefill_fat (rows > 16) vs 16-row exl3m_grouped_out_strided chunks,
// for any K2 (K2 = 2 x bits). Build: nvcc -std=c++17 -O3 -gencode arch=compute_121a,code=sm_121a \
//   tools/dpf_k2_test.cu -o dpf_k2_test ; run: ./dpf_k2_test K N rows k2 [cb]
#include "exl3_moe_cuda.cu"
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cmath>
#include <cstring>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %d (%s) at %s:%d\n", (int)e_, cudaGetErrorString(e_), __FILE__, __LINE__); return 2; } } while (0)

static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

int main(int argc, char** argv) {
    if (argc < 5) { printf("usage: K N rows k2 [cb]\n"); return 1; }
    const int K = atoi(argv[1]), N = atoi(argv[2]), R = atoi(argv[3]), k2 = atoi(argv[4]);
    const int cb = argc > 5 ? atoi(argv[5]) : 2;
    // mode "oldbug": reproduce the pre-3f05676 drafter tables (ucount = rows, no -1 sentinels) on the
    // 16-row grouped path: uids[1..rows) are read past the 1-entry table -> garbage arena slot -> k2 switch
    // default -> __trap() -> CUDA 715 (cudaErrorIllegalInstruction).
    const bool oldbug = argc > 6 && strcmp(argv[6], "oldbug") == 0;
    const size_t TW = 4 * (size_t)k2;
    const size_t words = (size_t)(K / 16) * (N / 16) * TW;
    std::mt19937 rng(1234);
    std::vector<uint32_t> ht(words);
    for (auto& w : ht) w = rng();
    std::uniform_real_distribution<float> U(-1.f, 1.f);
    std::vector<half> hx((size_t)R * K), hsv(N);
    for (auto& v : hx) v = __float2half(U(rng));
    for (auto& v : hsv) v = __float2half(0.5f + 0.5f * fabsf(U(rng)));
    uint32_t* t; half* x; half* sv; uint16_t *o_fat, *o_ref; float* z; int64_t* ptab; int* k2t; int* uid; int* cnt; int* mem;
    CK(cudaMalloc(&t, words * 4)); CK(cudaMalloc(&x, hx.size() * 2)); CK(cudaMalloc(&sv, N * 2));
    CK(cudaMalloc(&o_fat, (size_t)R * N * 2)); CK(cudaMalloc(&o_ref, (size_t)R * N * 2));
    CK(cudaMalloc(&z, (size_t)16 * N * 4 * 8)); CK(cudaMalloc(&ptab, 8)); CK(cudaMalloc(&k2t, 4));
    CK(cudaMalloc(&uid, 4)); CK(cudaMalloc(&cnt, 4)); CK(cudaMalloc(&mem, 16 * 17 * 4));
    CK(cudaMemcpy(t, ht.data(), words * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(sv, hsv.data(), N * 2, cudaMemcpyHostToDevice));
    int64_t tp = (int64_t)(uintptr_t)t; int one = 1, zero = 0;
    CK(cudaMemcpy(ptab, &tp, 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(k2t, &k2, 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(uid, &zero, 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(cnt, &one, 4, cudaMemcpyHostToDevice));
    std::vector<int> hm(16 * 17, oldbug ? 0 : -1);
    for (int r = 1; r <= 16; ++r) for (int i = 0; i < r; ++i) hm[r * 16 + i] = i * 32;
    int* cnts_old = nullptr;
    if (oldbug) {
        std::vector<int> hc(17); for (int r = 0; r <= 16; ++r) hc[r] = r;
        CK(cudaMalloc(&cnts_old, 17 * 4)); CK(cudaMemcpy(cnts_old, hc.data(), 17 * 4, cudaMemcpyHostToDevice));
        // garbage after the 1-entry uid table, as in a real allocation neighbourhood
        int* junk; CK(cudaMalloc(&junk, 64 * 4)); CK(cudaMemset(junk, 0x7f, 64 * 4));
        CK(cudaFree(uid)); CK(cudaMalloc(&uid, 64 * 4)); CK(cudaMemset(uid, 0x7f, 64 * 4)); CK(cudaMemcpy(uid, &zero, 4, cudaMemcpyHostToDevice));
    }
    CK(cudaMemcpy(mem, hm.data(), hm.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(o_fat, 0xff, (size_t)R * N * 2)); CK(cudaMemset(o_ref, 0xff, (size_t)R * N * 2));

    exl3m_dense_prefill_fat(x, t, sv, o_fat, R, K, N, N, k2, cb, 1, 0);
    cudaError_t e1 = cudaDeviceSynchronize();
    printf("dense_prefill_fat K=%d N=%d rows=%d k2=%d cb=%d -> %d (%s)\n", K, N, R, k2, cb, (int)e1, cudaGetErrorString(e1));
    if (e1 != cudaSuccess) return 3;
    for (int r0 = 0; r0 < R; r0 += 16) {
        const int rows = (R - r0) < 16 ? (R - r0) : 16;
        exl3m_grouped_out_strided(x + (size_t)r0 * K, x + (size_t)r0 * K, ptab, ptab, k2t, k2t, uid, oldbug ? cnts_old + rows : cnt, mem + rows * 16, z,
                                  K, N, rows, 1, 16, 1, 1, 1, 8, 4, -2, 2, k2, cb, rows, sv, o_ref + (size_t)r0 * N, 1, N, 0);
    }
    { cudaError_t e2 = cudaDeviceSynchronize(); printf("grouped16 chunks%s -> %d (%s)\n", oldbug ? " [oldbug tables]" : "", (int)e2, cudaGetErrorString(e2)); if (e2 != cudaSuccess) return 5; }
    std::vector<uint16_t> a((size_t)R * N), b((size_t)R * N);
    CK(cudaMemcpy(a.data(), o_fat, a.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data(), o_ref, b.size() * 2, cudaMemcpyDeviceToHost));
    double maxd = 0, maxv = 0; size_t nbad = 0, neq = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = bf2f(a[i]), fb = bf2f(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++nbad; continue; }
        maxd = std::max(maxd, (double)fabsf(fa - fb)); maxv = std::max(maxv, (double)fabsf(fb)); neq += a[i] == b[i];
    }
    printf("fat vs grouped16: max|d|=%.6g max|ref|=%.6g nonfinite=%zu bit-equal=%zu/%zu\n", maxd, maxv, nbad, neq, a.size());
    return (nbad == 0 && maxd <= 0.02 * maxv) ? 0 : 4;
}
