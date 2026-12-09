// cuda_compat.h
// -----------------------------------------------------------------------------
// Lets the exact same .cu source build two ways:
//
//   nvcc  -> real CUDA build. Kernels run on the GPU.
//   g++   -> "CPU emulation" build (g++ -x c++). Every kernel launch becomes a
//            nested loop over blockIdx / threadIdx, so the device code can be
//            unit-tested and demoed on a machine without the CUDA toolkit.
//
// Kernels in this project only use: blockIdx/threadIdx/blockDim/gridDim,
// atomicAdd on global memory, and plain device functions. No __shared__ or
// __syncthreads, which is what makes the serial emulation exact.
// -----------------------------------------------------------------------------
#pragma once

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>

#ifdef __CUDACC__
// ============================ real CUDA build ================================
#include <cuda_runtime.h>

#define HD __host__ __device__
#define LAUNCH(kernel, grid, block, ...) kernel<<<(grid), (block)>>>(__VA_ARGS__)
#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err_ = (call);                                             \
        if (err_ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error '%s' at %s:%d\n",                      \
                    cudaGetErrorString(err_), __FILE__, __LINE__);             \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

static inline const char* backendName() { return "CUDA"; }

#else
// ============================ CPU emulation ==================================
#define __global__
#define __device__
#define __host__
#define __constant__
#define HD

struct EmuDim3 { unsigned x = 1, y = 1, z = 1; };
inline EmuDim3 blockIdx, threadIdx, blockDim, gridDim;   // C++17 inline vars

typedef int cudaError_t;
enum { cudaSuccess = 0 };
enum cudaMemcpyKind { cudaMemcpyHostToDevice, cudaMemcpyDeviceToHost };
enum cudaLimit { cudaLimitStackSize };

struct cudaDeviceProp { char name[256]; int multiProcessorCount; };

inline cudaError_t cudaMalloc(void** p, size_t n) { *p = calloc(1, n); return *p ? 0 : 1; }
inline cudaError_t cudaFree(void* p) { free(p); return 0; }
inline cudaError_t cudaMemcpy(void* d, const void* s, size_t n, cudaMemcpyKind) { memcpy(d, s, n); return 0; }
inline cudaError_t cudaMemset(void* p, int v, size_t n) { memset(p, v, n); return 0; }
inline cudaError_t cudaDeviceSynchronize() { return 0; }
inline cudaError_t cudaGetLastError() { return 0; }
inline cudaError_t cudaSetDevice(int) { return 0; }
inline cudaError_t cudaDeviceSetLimit(cudaLimit, size_t) { return 0; }
inline cudaError_t cudaGetDeviceCount(int* n) { *n = 1; return 0; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* p, int) {
    snprintf(p->name, sizeof(p->name), "CPU emulation (no CUDA toolkit)");
    p->multiProcessorCount = 1;
    return 0;
}
inline const char* cudaGetErrorString(cudaError_t) { return "emulated"; }

template <typename T> inline T atomicAdd(T* addr, T v) { T old = *addr; *addr += v; return old; }

#define LAUNCH(kernel, grid, block, ...)                                       \
    do {                                                                       \
        gridDim.x = (grid); blockDim.x = (block);                              \
        for (blockIdx.x = 0; blockIdx.x < gridDim.x; ++blockIdx.x)             \
            for (threadIdx.x = 0; threadIdx.x < blockDim.x; ++threadIdx.x)     \
                kernel(__VA_ARGS__);                                           \
    } while (0)
#define CUDA_CHECK(call) (void)(call)

static inline const char* backendName() { return "CPU-emulation"; }
#endif

// popcount that works on device, gcc/clang host and MSVC host.
#if !defined(__CUDACC__) && defined(_MSC_VER)
#include <intrin.h>
#endif
HD inline int popcount64(uint64_t x) {
#if defined(__CUDA_ARCH__)
    return __popcll(x);
#elif defined(_MSC_VER)
    return (int)__popcnt64(x);
#else
    return __builtin_popcountll(x);
#endif
}
