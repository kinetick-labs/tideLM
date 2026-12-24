// Parity test: serial (main) vs warp-parallel (new) nc_route_sigmoid_bias_topk, bitwise.
// Build/run on the Spark: nvcc -O3 -arch=sm_121a -o topk_parity tools/nc_route_topk_parity.cu && ./topk_parity
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cfloat>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
__device__ __forceinline__ float nc_sigmoid(float x) { return 1.0f / (1.0f + __expf(-x)); }
template <bool PAR>
__global__ void __launch_bounds__(256) topk_kernel(const float* __restrict__ logits_ptr, const float* __restrict__ bias,
    int32_t* __restrict__ ids_out, float* __restrict__ wts_out, int E, int K, float routed_scale) {
    const int m = (int)blockIdx.x; const int tid = (int)threadIdx.x;
    __shared__ float sh_score[512]; __shared__ float sh_key[512];
    for (int e = tid; e < E; e += 256) { const float l = logits_ptr[(int64_t)m * E + e]; const float sc = nc_sigmoid(l); sh_score[e] = sc; sh_key[e] = sc + bias[e]; }
    __syncthreads();
    if (!PAR) {
    if (tid == 0) {
        float wsum = 0.0f; int32_t chosen[16]; float chosen_sc[16];
        for (int k = 0; k < K; ++k) { int best_e = 0; float best_v = -FLT_MAX;
            for (int e = 0; e < E; ++e) { float v = sh_key[e]; if (v > best_v) { best_v = v; best_e = e; } }
            sh_key[best_e] = -FLT_MAX; chosen[k] = best_e; chosen_sc[k] = sh_score[best_e]; wsum += chosen_sc[k]; }
        const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < K; ++k) { ids_out[(int64_t)m * K + k] = chosen[k]; wts_out[(int64_t)m * K + k] = chosen_sc[k] * inv; }
    }
    } else {
    if (tid < 32) {
        constexpr int KPL = 16;  // keys a lane (E <= 512 = sh_key's size)
        float key[KPL];
#pragma unroll
        for (int j = 0; j < KPL; ++j) {
            const int e = tid + 32 * j;
            key[j] = (e < E) ? sh_key[e] : -FLT_MAX;
        }
        float wsum = 0.0f;
        int32_t chosen[16];
        float chosen_sc[16];
        for (int k = 0; k < K; ++k) {
            float bv = -FLT_MAX;
            int bi = 0x7fffffff;
#pragma unroll
            for (int j = 0; j < KPL; ++j) {
                if (key[j] > bv) { bv = key[j]; bi = tid + 32 * j; }  // ascending e: first max wins
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            const int best_e = (bi == 0x7fffffff) ? 0 : bi;
#pragma unroll
            for (int j = 0; j < KPL; ++j) {
                if (tid + 32 * j == best_e) key[j] = -FLT_MAX;
            }
            if (tid == 0) {
                chosen[k] = best_e;
                chosen_sc[k] = sh_score[best_e];
                wsum += chosen_sc[k];
            }
        }
        if (tid == 0) {
            const float inv = (wsum > 0.0f) ? (routed_scale / wsum) : 0.0f;
            for (int k = 0; k < K; ++k) {
                ids_out[(int64_t)m * K + k] = chosen[k];
                wts_out[(int64_t)m * K + k] = chosen_sc[k] * inv;
            }
        }
    }
    }
}
int main() {
    const int E = 512, K = 10, M = 4096; const float rs = 3.16f;
    std::vector<float> lg((size_t)M * E), bias(E);
    srand(1234);
    int fails = 0;
    for (int trial = 0; trial < 6; ++trial) {
        for (int e = 0; e < E; ++e) bias[e] = (trial % 2) ? 0.0f : ((rand() % 2001) - 1000) * 1e-4f;
        for (size_t i = 0; i < lg.size(); ++i) {
            int r = rand();
            switch (trial) {
                case 0: case 1: lg[i] = ((r % 200001) - 100000) * 1e-4f; break;      // continuous
                case 2: case 3: lg[i] = (float)((r % 7) - 3); break;                  // heavy ties
                case 4: lg[i] = (r % 3 == 0) ? 50.0f : -50.0f; break;                 // saturated sigmoid ties
                default: lg[i] = (r % 5 == 0) ? NAN : ((r % 2001) - 1000) * 1e-2f;   // NaN keys
            }
        }
        float *dl, *db, *w0, *w1; int32_t *i0, *i1;
        cudaMalloc(&dl, lg.size() * 4); cudaMalloc(&db, E * 4); cudaMalloc(&w0, M * K * 4); cudaMalloc(&w1, M * K * 4);
        cudaMalloc(&i0, M * K * 4); cudaMalloc(&i1, M * K * 4);
        cudaMemcpy(dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);
        topk_kernel<false><<<M, 256>>>(dl, db, i0, w0, E, K, rs);
        topk_kernel<true><<<M, 256>>>(dl, db, i1, w1, E, K, rs);
        cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float t0, t1;
        cudaEventRecord(a); for (int it = 0; it < 20; ++it) topk_kernel<false><<<1, 256>>>(dl, db, i0, w0, E, K, rs); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t0, a, b);
        cudaEventRecord(a); for (int it = 0; it < 20; ++it) topk_kernel<true><<<1, 256>>>(dl, db, i1, w1, E, K, rs); cudaEventRecord(b); cudaEventSynchronize(b); cudaEventElapsedTime(&t1, a, b);
        topk_kernel<false><<<M, 256>>>(dl, db, i0, w0, E, K, rs);
        topk_kernel<true><<<M, 256>>>(dl, db, i1, w1, E, K, rs);
        std::vector<int32_t> h0(M * K), h1(M * K); std::vector<float> g0(M * K), g1(M * K);
        cudaMemcpy(h0.data(), i0, M * K * 4, cudaMemcpyDeviceToHost); cudaMemcpy(h1.data(), i1, M * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(g0.data(), w0, M * K * 4, cudaMemcpyDeviceToHost); cudaMemcpy(g1.data(), w1, M * K * 4, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (int i = 0; i < M * K; ++i) if (h0[i] != h1[i] || memcmp(&g0[i], &g1[i], 4)) ++bad;
        printf("trial %d: rows=%d mismatches=%d  serial=%.2f us/row-call  parallel=%.2f us/row-call  err=%s\n", trial, M, bad, t0 * 1000 / 20, t1 * 1000 / 20, cudaGetErrorString(cudaGetLastError()));
        fails += bad;
        cudaFree(dl); cudaFree(db); cudaFree(w0); cudaFree(w1); cudaFree(i0); cudaFree(i1);
    }
    printf(fails ? "TOPK_PARITY_FAIL\n" : "TOPK_PARITY_OK\n");
    return fails != 0;
}
