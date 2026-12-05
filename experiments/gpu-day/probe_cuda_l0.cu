// 4090 の日の L0 CUDA マイクロベンチ:
//   - pinned 4KB vs 2MB (MADV_HUGEPAGE) H2D 帯域
//   - 双方向 (H2D + D2H 同時) 帯域
//   - cuMemCreate / cuMemAddressReserve / cuMemMap (2MB / 1GB) 時間
// ビルド: nvcc -O2 experiments/gpu-day/probe_cuda_l0.cu -o ~/murasaki-gpu/probe_cuda_l0 -lcuda
#include <cuda.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1.0e6;
}

static double bench_h2d(void *h_ptr, void *d_ptr, size_t bytes, int iters) {
    cudaEvent_t st, ed;
    cudaEventCreate(&st);
    cudaEventCreate(&ed);
    cudaMemcpy(d_ptr, h_ptr, bytes, cudaMemcpyHostToDevice);
    cudaDeviceSynchronize();
    cudaEventRecord(st, 0);
    for (int i = 0; i < iters; i++) {
        cudaMemcpy(d_ptr, h_ptr, bytes, cudaMemcpyHostToDevice);
    }
    cudaEventRecord(ed, 0);
    cudaEventSynchronize(ed);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, st, ed);
    cudaEventDestroy(st);
    cudaEventDestroy(ed);
    return ((double)bytes * iters / 1.0e9) / (ms / 1000.0);
}

static double bench_bidir(size_t bytes, int iters) {
    void *h_up = NULL, *h_dn = NULL, *d_up = NULL, *d_dn = NULL;
    cudaMallocHost(&h_up, bytes);
    cudaMallocHost(&h_dn, bytes);
    cudaMalloc(&d_up, bytes);
    cudaMalloc(&d_dn, bytes);
    cudaStream_t s1, s2;
    cudaStreamCreate(&s1);
    cudaStreamCreate(&s2);
    double t0 = now_ms();
    for (int i = 0; i < iters; i++) {
        cudaMemcpyAsync(d_up, h_up, bytes, cudaMemcpyHostToDevice, s1);
        cudaMemcpyAsync(h_dn, d_dn, bytes, cudaMemcpyDeviceToHost, s2);
    }
    cudaDeviceSynchronize();
    double sec = (now_ms() - t0) / 1000.0;
    cudaStreamDestroy(s1);
    cudaStreamDestroy(s2);
    cudaFree(d_up);
    cudaFree(d_dn);
    cudaFreeHost(h_up);
    cudaFreeHost(h_dn);
    return ((double)bytes * 2.0 * iters / 1.0e9) / sec;
}

static double bench_cumemmap(size_t bytes) {
    CUdevice dev;
    CUcontext ctx;
    cuInit(0);
    cuDeviceGet(&dev, 0);
    cuCtxGetCurrent(&ctx);
    CUmemAllocationProp prop = {};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = dev;
    size_t gran = 0;
    cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    size_t aligned = ((bytes + gran - 1) / gran) * gran;
    double t0 = now_ms();
    CUmemGenericAllocationHandle handle;
    CUdeviceptr ptr = 0;
    if (cuMemCreate(&handle, aligned, &prop, 0) != CUDA_SUCCESS) return -1.0;
    if (cuMemAddressReserve(&ptr, aligned, 0, 0, 0) != CUDA_SUCCESS) {
        cuMemRelease(handle);
        return -1.0;
    }
    cuMemMap(ptr, aligned, 0, handle, 0);
    CUmemAccessDesc access = {};
    access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.id = dev;
    access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    cuMemSetAccess(ptr, aligned, &access, 1);
    double elapsed = now_ms() - t0;
    cuMemUnmap(ptr, aligned);
    cuMemAddressFree(ptr, aligned);
    cuMemRelease(handle);
    return elapsed;
}

int main(void) {
    const size_t N = 256ULL * 1024 * 1024;
    void *d_ptr = NULL;
    cudaMalloc(&d_ptr, N);

    void *h_4k = NULL;
    cudaMallocHost(&h_4k, N);
    double gbps_4k = bench_h2d(h_4k, d_ptr, N, 5);
    cudaFreeHost(h_4k);

    void *h_2m = mmap(NULL, N, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    madvise(h_2m, N, MADV_HUGEPAGE);
    cudaHostRegister(h_2m, N, cudaHostRegisterDefault);
    double gbps_2m = bench_h2d(h_2m, d_ptr, N, 5);
    cudaHostUnregister(h_2m);
    munmap(h_2m, N);

    cudaFree(d_ptr);
    double bidir = bench_bidir(N, 5);
    double map_2m = bench_cumemmap(2ULL * 1024 * 1024);
    double map_1g = bench_cumemmap(1024ULL * 1024 * 1024);

    printf("{\"pinned_4kb_h2d_gbps\": %.3f, \"pinned_2mb_h2d_gbps\": %.3f, "
           "\"bidirectional_gbps\": %.3f, \"cumemmap_2mb_ms\": %.3f, \"cumemmap_1gb_ms\": %.3f}\n",
           gbps_4k, gbps_2m, bidir, map_2m, map_1g);
    return 0;
}
