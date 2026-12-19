// Unit test & microbenchmark comparing naive nc_vision_attn_ref_kernel vs
// FlashAttention-2 BF16 Tensor Core nc_vision_attn_bf16 on NemoChonk Pixtral ViT dimensions.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cfloat>
#include <vector>
#include <random>

extern "C" int nc_vision_attn_bf16(void* stream, const void* q, const void* k, const void* v, void* out, int N, int H, float scale);

__device__ __forceinline__ float ref_b2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ __nv_bfloat16 ref_f2b(float v) { return __float2bfloat16_rn(v); }

__global__ void __launch_bounds__(128) nc_vision_attn_ref_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    int N,
    int H,
    float scale
) {
    const int qi = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    const int warp = d >> 5;
    const int lane = d & 31;
    __shared__ float sh_w[4];

    const int64_t stride = (int64_t)H * 128;
    const float qv = ref_b2f(q[(int64_t)qi * stride + h * 128 + d]) * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc = 0.0f;

    const __nv_bfloat16* k_h = k + h * 128 + d;
    const __nv_bfloat16* v_h = v + h * 128 + d;

    for (int j = 0; j < N; ++j) {
        const float kv = ref_b2f(k_h[(int64_t)j * stride]);
        float prod = qv * kv;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) prod += __shfl_xor_sync(0xffffffffu, prod, o);
        if (lane == 0) sh_w[warp] = prod;
        __syncthreads();
        const float dot = sh_w[0] + sh_w[1] + sh_w[2] + sh_w[3];
        __syncthreads();

        const float new_max = fmaxf(m_max, dot);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        const float p = expf(dot - new_max);
        const float vv = ref_b2f(v_h[(int64_t)j * stride]);
        acc = acc * alpha + p * vv;
        l_sum = l_sum * alpha + p;
        m_max = new_max;
    }
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    out[(int64_t)qi * stride + h * 128 + d] = ref_f2b(acc * inv_l);
}

static void check_cuda(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        fprintf(stderr, "CUDA error at %s: %s\n", msg, cudaGetErrorString(e));
        exit(1);
    }
}

static int run_case(int N, int H, int bench_iters) {
    const int D = 128;
    const size_t elems = (size_t)N * H * D;
    const size_t bytes = elems * sizeof(__nv_bfloat16);
    const float scale = 1.0f / sqrtf((float)D);

    std::mt19937 rng(42 + N);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    std::vector<__nv_bfloat16> h_q(elems), h_k(elems), h_v(elems), h_ref(elems), h_fl(elems);
    for (size_t i = 0; i < elems; ++i) {
        h_q[i] = __float2bfloat16_rn(dist(rng));
        h_k[i] = __float2bfloat16_rn(dist(rng));
        h_v[i] = __float2bfloat16_rn(dist(rng));
    }

    __nv_bfloat16 *d_q, *d_k, *d_v, *d_ref, *d_fl;
    check_cuda(cudaMalloc(&d_q, bytes), "malloc q");
    check_cuda(cudaMalloc(&d_k, bytes), "malloc k");
    check_cuda(cudaMalloc(&d_v, bytes), "malloc v");
    check_cuda(cudaMalloc(&d_ref, bytes), "malloc ref");
    check_cuda(cudaMalloc(&d_fl, bytes), "malloc fl");
    check_cuda(cudaMemcpy(d_q, h_q.data(), bytes, cudaMemcpyHostToDevice), "h2d q");
    check_cuda(cudaMemcpy(d_k, h_k.data(), bytes, cudaMemcpyHostToDevice), "h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), bytes, cudaMemcpyHostToDevice), "h2d v");

    cudaEvent_t e0, e1;
    check_cuda(cudaEventCreate(&e0), "event0");
    check_cuda(cudaEventCreate(&e1), "event1");

    // Warmup + time ref
    nc_vision_attn_ref_kernel<<<dim3((unsigned)N, (unsigned)H), dim3(128)>>>(d_q, d_k, d_v, d_ref, N, H, scale);
    check_cuda(cudaDeviceSynchronize(), "ref warmup");

    check_cuda(cudaEventRecord(e0), "ref start");
    nc_vision_attn_ref_kernel<<<dim3((unsigned)N, (unsigned)H), dim3(128)>>>(d_q, d_k, d_v, d_ref, N, H, scale);
    check_cuda(cudaEventRecord(e1), "ref end");
    check_cuda(cudaEventSynchronize(e1), "ref sync");
    float ref_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ref_ms, e0, e1), "ref elapsed");

    // Warmup + time flash
    int rc = nc_vision_attn_bf16(nullptr, d_q, d_k, d_v, d_fl, N, H, scale);
    if (rc != 0) { fprintf(stderr, "nc_vision_attn_bf16 rc=%d\n", rc); exit(1); }
    check_cuda(cudaDeviceSynchronize(), "fl warmup");

    check_cuda(cudaEventRecord(e0), "fl start");
    for (int i = 0; i < bench_iters; ++i) {
        rc = nc_vision_attn_bf16(nullptr, d_q, d_k, d_v, d_fl, N, H, scale);
        if (rc != 0) { fprintf(stderr, "nc_vision_attn_bf16 rc=%d\n", rc); exit(1); }
    }
    check_cuda(cudaEventRecord(e1), "fl end");
    check_cuda(cudaEventSynchronize(e1), "fl sync");
    float fl_ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&fl_ms, e0, e1), "fl elapsed");
    fl_ms /= (float)bench_iters;

    check_cuda(cudaMemcpy(h_ref.data(), d_ref, bytes, cudaMemcpyDeviceToHost), "d2h ref");
    check_cuda(cudaMemcpy(h_fl.data(), d_fl, bytes, cudaMemcpyDeviceToHost), "d2h fl");

    float max_abs = 0.0f;
    double sum_abs = 0.0;
    size_t exact = 0;
    for (size_t i = 0; i < elems; ++i) {
        float a = __bfloat162float(h_ref[i]);
        float b = __bfloat162float(h_fl[i]);
        float err = fabsf(a - b);
        if (err > max_abs) max_abs = err;
        sum_abs += (double)err;
        if (a == b) ++exact;
    }
    double mean_abs = sum_abs / (double)elems;
    double exact_pct = 100.0 * (double)exact / (double)elems;
    double tflops = (4.0 * (double)N * (double)N * (double)H * (double)D) / (fl_ms * 1e9);

    printf("N=%5d H=%2d | max_abs_err=%.6f mean_abs_err=%.6f exact=%.1f%% | ref=%8.2f ms | flash=%6.3f ms (30L=%6.1f ms) | speedup=%6.1fx | %.1f TFLOP/s\n",
           N, H, max_abs, mean_abs, exact_pct, ref_ms, fl_ms, fl_ms * 30.0f, ref_ms / fl_ms, tflops);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_ref); cudaFree(d_fl);
    return (max_abs < 0.02f) ? 0 : 1;
}

int main() {
    int fail = 0;
    fail |= run_case(63,   16, 10);
    fail |= run_case(129,  16, 10);
    fail |= run_case(4608, 16, 10);
    fail |= run_case(8000, 16, 10);
    fail |= run_case(8428, 16, 10);
    printf("OVERALL: %s\n", fail ? "FAIL" : "PASS");
    return fail;
}
