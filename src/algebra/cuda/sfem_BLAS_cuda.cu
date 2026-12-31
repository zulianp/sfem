
#include "sfem_BLAS_cuda.hpp"
#include "sfem_BLAS_cuda.hpp"

#include "sfem_base.hpp"
#include "sfem_cuda_base.hpp"
#include "sfem_block_sums.cuh"
#include "sfem_reduction_scratch_cuda.hpp"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>

#include <cuda.h>
#include <cuda_runtime.h>

#define CHECK_CUDA(func)                                                  \
    do {                                                                  \
        cudaError_t status = (func);                                      \
        if (status != cudaSuccess) {                                      \
            printf("CUDA API failed at line %s:%d with error: %s (%d)\n", \
                   __FILE__,                                              \
                   __LINE__,                                              \
                   cudaGetErrorString(status),                            \
                   status);                                               \
            sfem_abort();                                                 \
        }                                                                 \
    } while (0)

#ifdef SFEM_ENABLE_CUBLAS
#include "cublas_v2.h"

static const char *myCublasGetErrorString(cublasStatus_t error) {
    switch (error) {
        case CUBLAS_STATUS_SUCCESS:
            return "CUBLAS_STATUS_SUCCESS";

        case CUBLAS_STATUS_NOT_INITIALIZED:
            return "CUBLAS_STATUS_NOT_INITIALIZED";

        case CUBLAS_STATUS_ALLOC_FAILED:
            return "CUBLAS_STATUS_ALLOC_FAILED";

        case CUBLAS_STATUS_INVALID_VALUE:
            return "CUBLAS_STATUS_INVALID_VALUE";

        case CUBLAS_STATUS_ARCH_MISMATCH:
            return "CUBLAS_STATUS_ARCH_MISMATCH";

        case CUBLAS_STATUS_MAPPING_ERROR:
            return "CUBLAS_STATUS_MAPPING_ERROR";

        case CUBLAS_STATUS_EXECUTION_FAILED:
            return "CUBLAS_STATUS_EXECUTION_FAILED";

        case CUBLAS_STATUS_INTERNAL_ERROR:
            return "CUBLAS_STATUS_INTERNAL_ERROR";
    }

    return "<unknown>";
}

#define CHECK_CUBLAS(func)                                                  \
    do {                                                                    \
        cublasStatus_t status = (func);                                     \
        if (status != CUBLAS_STATUS_SUCCESS) {                              \
            printf("CUBLAS API failed at line %s:%d with error: %s (%d)\n", \
                   __FILE__,                                                \
                   __LINE__,                                                \
                   myCublasGetErrorString(status),                          \
                   status);                                                 \
            sfem_abort();                                                   \
        }                                                                   \
    } while (0)

static bool           sfem_blas_initialized = false;
static cublasHandle_t cublas_handle;
void __attribute__((destructor)) sfem_blas_destroy() {
    if (sfem_blas_initialized) {
        // printf("Destroy CuBLAS\n");
        cublasDestroy(cublas_handle);
    }
}

static void sfem_blas_init(cudaStream_t stream) {
    if (!sfem_blas_initialized) {
        CHECK_CUBLAS(cublasCreate(&cublas_handle));
        sfem_blas_initialized = true;
    }
    CHECK_CUBLAS(cublasSetStream(cublas_handle, stream));
}

template <typename T>
class BLASImpl {};

template <>
class BLASImpl<double> {
public:
    static double dot(const ptrdiff_t n, const double *const l, const double *const r, cudaStream_t stream) {
        sfem_blas_init(stream);
        double ret = 0;
        CHECK_CUBLAS(cublasDdot(cublas_handle, n, l, 1, r, 1, &ret));
        return ret;
    }

    // Into device memory: in device pointer mode, which does not wait for the result and a graph can capture.
    static void dot(const ptrdiff_t n, const double *const l, const double *const r, double *const result, cudaStream_t stream) {
        sfem_blas_init(stream);
        CHECK_CUBLAS(cublasSetPointerMode(cublas_handle, CUBLAS_POINTER_MODE_DEVICE));
        CHECK_CUBLAS(cublasDdot(cublas_handle, n, l, 1, r, 1, result));
        CHECK_CUBLAS(cublasSetPointerMode(cublas_handle, CUBLAS_POINTER_MODE_HOST));
    }

    static void axpy(const ptrdiff_t n, const double alpha, const double *const x, double *const y, cudaStream_t stream) {
        sfem_blas_init(stream);
        CHECK_CUBLAS(cublasDaxpy(cublas_handle, n, &alpha, x, 1, y, 1));
    }

    static void axpby(const ptrdiff_t n, const double alpha, const double *const x, const double beta, double *const y, cudaStream_t stream) {
        sfem_blas_init(stream);
        if (beta != 1) {
            CHECK_CUBLAS(cublasDscal(cublas_handle, n, &beta, y, 1));
        }

        CHECK_CUBLAS(cublasDaxpy(cublas_handle, n, &alpha, x, 1, y, 1));
    }

    static void zaxpby(const ptrdiff_t     n,
                       const double        alpha,
                       const double *const x,
                       const double        beta,
                       const double *const y,
                       double *const       z,
                       cudaStream_t        stream) {
        sfem_blas_init(stream);

        if (x == z) {
            CHECK_CUBLAS(cublasDscal(cublas_handle, n, &alpha, z, 1));
            CHECK_CUBLAS(cublasDaxpy(cublas_handle, n, &beta, y, 1, z, 1));

        } else if (y == z) {
            CHECK_CUBLAS(cublasDscal(cublas_handle, n, &beta, z, 1));
            CHECK_CUBLAS(cublasDaxpy(cublas_handle, n, &alpha, x, 1, z, 1));
        } else {
            CHECK_CUDA(cudaMemsetAsync(z, 0, n * sizeof(double), stream));
            CHECK_CUBLAS(cublasDaxpy(cublas_handle, n, &alpha, x, 1, z, 1));
            CHECK_CUBLAS(cublasDaxpy(cublas_handle, n, &beta, y, 1, z, 1));
        }
    }

    static void scal(const ptrdiff_t n, const double alpha, double *const x, cudaStream_t stream) {
        sfem_blas_init(stream);
        CHECK_CUBLAS(cublasDscal(cublas_handle, n, &alpha, x, 1));
    }

    static void nrm2(const ptrdiff_t n, const double *const x, double *const result, cudaStream_t stream) {
        sfem_blas_init(stream);
        CHECK_CUBLAS(cublasDnrm2(cublas_handle, n, x, 1, result));
    }
};

template <>
class BLASImpl<float> {
public:
    static float dot(const ptrdiff_t n, const float *const l, const float *const r, cudaStream_t stream) {
        sfem_blas_init(stream);
        float ret = 0;
        CHECK_CUBLAS(cublasSdot(cublas_handle, n, l, 1, r, 1, &ret));
        return ret;
    }

    // Into device memory: in device pointer mode, which does not wait for the result and a graph can capture.
    static void dot(const ptrdiff_t n, const float *const l, const float *const r, float *const result, cudaStream_t stream) {
        sfem_blas_init(stream);
        CHECK_CUBLAS(cublasSetPointerMode(cublas_handle, CUBLAS_POINTER_MODE_DEVICE));
        CHECK_CUBLAS(cublasSdot(cublas_handle, n, l, 1, r, 1, result));
        CHECK_CUBLAS(cublasSetPointerMode(cublas_handle, CUBLAS_POINTER_MODE_HOST));
    }

    static void axpy(const ptrdiff_t n, const float alpha, const float *const x, float *const y, cudaStream_t stream) {
        sfem_blas_init(stream);
        CHECK_CUBLAS(cublasSaxpy(cublas_handle, n, &alpha, x, 1, y, 1));
    }

    static void axpby(const ptrdiff_t n, const float alpha, const float *const x, const float beta, float *const y, cudaStream_t stream) {
        sfem_blas_init(stream);
        if (beta != 1) {
            CHECK_CUBLAS(cublasSscal(cublas_handle, n, &beta, y, 1));
        }

        CHECK_CUBLAS(cublasSaxpy(cublas_handle, n, &alpha, x, 1, y, 1));
    }

    static void zaxpby(const ptrdiff_t    n,
                       const float        alpha,
                       const float *const x,
                       const float        beta,
                       const float *const y,
                       float *const       z,
                       cudaStream_t        stream) {
        sfem_blas_init(stream);

        if (x == z) {
            CHECK_CUBLAS(cublasSscal(cublas_handle, n, &alpha, z, 1));
            CHECK_CUBLAS(cublasSaxpy(cublas_handle, n, &beta, y, 1, z, 1));

        } else if (y == z) {
            CHECK_CUBLAS(cublasSscal(cublas_handle, n, &beta, z, 1));
            CHECK_CUBLAS(cublasSaxpy(cublas_handle, n, &alpha, x, 1, z, 1));
        } else {
            CHECK_CUDA(cudaMemsetAsync(z, 0, n * sizeof(float), stream));
            CHECK_CUBLAS(cublasSaxpy(cublas_handle, n, &alpha, x, 1, z, 1));
            CHECK_CUBLAS(cublasSaxpy(cublas_handle, n, &beta, y, 1, z, 1));
        }
    }

    static void scal(const ptrdiff_t n, const float alpha, float *const x, cudaStream_t stream) {
        sfem_blas_init(stream);
        CHECK_CUBLAS(cublasSscal(cublas_handle, n, &alpha, x, 1));
    }

    static void nrm2(const ptrdiff_t n, const float *const x, float *const result, cudaStream_t stream) {
        sfem_blas_init(stream);
        CHECK_CUBLAS(cublasSnrm2(cublas_handle, n, x, 1, result));
    }
};

template <typename T>
using CUDA_BLAS_Impl = BLASImpl<T>;

#else

template <typename T>
__global__ void tscal(const ptrdiff_t n, const T alpha, T *const SFEM_RESTRICT x) {
    for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        x[i] *= alpha;
    }
}

template <typename T>
__global__ void taxpby(const ptrdiff_t n, const T alpha, const T *const SFEM_RESTRICT x, const T beta, T *const SFEM_RESTRICT y) {
    for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        y[i] = alpha * x[i] + beta * y[i];
    }
}

template <typename T>
__global__ void tzaxpby(const ptrdiff_t n, const T alpha, const T *const SFEM_RESTRICT x, const T beta, const T *const SFEM_RESTRICT y, T *const SFEM_RESTRICT z) {
    for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        z[i] = alpha * x[i] + beta * y[i];
    }
}

inline __device__ unsigned int lane_id() { return threadIdx.x % SFEM_WARP_SIZE; }

template <typename T>
__device__ T warp_reduce_32(const T in) {
    static_assert(SFEM_WARP_SIZE == 32, "Only implemented for CUDA!");
    T out = in;
    out += __shfl_xor_sync(SFEM_WARP_FULL_MASK, out, 16, SFEM_WARP_SIZE);  // 0-16, 1-17, ..., 15-31
    out += __shfl_xor_sync(SFEM_WARP_FULL_MASK, out, 8, SFEM_WARP_SIZE);   // 0-8, ..., 1-7, ..., 23-31
    out += __shfl_xor_sync(SFEM_WARP_FULL_MASK, out, 4, SFEM_WARP_SIZE);
    out += __shfl_xor_sync(SFEM_WARP_FULL_MASK, out, 2, SFEM_WARP_SIZE);
    out += __shfl_xor_sync(SFEM_WARP_FULL_MASK, out, 1, SFEM_WARP_SIZE);
    return out;
}

template <typename T>
__global__ void tdot(const ptrdiff_t n, const T *const SFEM_RESTRICT l, const T *const SFEM_RESTRICT r, T *SFEM_RESTRICT result) {
    __shared__ T block_accumulator[SFEM_WARP_SIZE];

    T acc = 0;
    for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        acc += l[i] * r[i];
    }

    acc = warp_reduce_32(acc);

    const unsigned int warp_id = threadIdx.x / SFEM_WARP_SIZE;
    const unsigned int lid     = lane_id();

    if (!lid) {
        block_accumulator[warp_id] = acc;
    }

    __syncthreads();

    if (!warp_id) {
        // One entry per warp was written, and `block_accumulator` holds
        // `SFEM_WARP_SIZE` of them.  With the 128-thread blocks every caller
        // here launches there are four warps, so lanes 4..31 read shared
        // memory nothing in this kernel ever wrote.  Shared memory is not
        // zeroed between launches: early in a process it usually happens to be
        // zero and the sum is right, and once other kernels have left residue
        // in it the same dot product returns a different wrong answer every
        // call -- or `nan`.  Neither `memcheck` nor `initcheck` reports it,
        // because uninitialised *shared* memory is not what either tracks.
        const unsigned int n_warps = (blockDim.x + SFEM_WARP_SIZE - 1) / SFEM_WARP_SIZE;
        acc                        = (lid < n_warps) ? block_accumulator[lid] : T(0);
        acc = warp_reduce_32(acc);

        if (!threadIdx.x) {
            atomicAdd(result, acc);
        }
    }
}

template <typename T>
class CUDA_BLAS_Impl {
public:
    /// l . r into the device word *result, ordered on the stream, not waited for.
    static void dot(const ptrdiff_t n, const T *const l, const T *const r, T *const result, cudaStream_t stream) {
        int       kernel_block_size = 128;
        ptrdiff_t n_blocks          = sfem::reduction_blocks(n, kernel_block_size);

        CHECK_CUDA(cudaMemsetAsync(result, 0, sizeof(T), stream));
        tdot<<<n_blocks, kernel_block_size, 0, stream>>>(n, l, r, result);
        SFEM_CHECK_LAUNCH(stream);
    }

    /// l . r on the host: the device result through the thread's reduction scratch.
    static T dot(const ptrdiff_t n, const T *const l, const T *const r, cudaStream_t stream) {
        const auto slot = sfem::reduction_scratch<T>(1);
        dot(n, l, r, slot.device, stream);
        CHECK_CUDA(cudaMemcpyAsync(slot.host, slot.device, sizeof(T), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        return *slot.host;
    }

    static void axpy(const ptrdiff_t n, const T alpha, const T *const x, T *const y, cudaStream_t stream) {
        int       kernel_block_size = 128;
        ptrdiff_t n_blocks          = std::max(ptrdiff_t(1), (n + kernel_block_size - 1) / kernel_block_size);

        assert(n == 0 || x != y);

        taxpby<<<n_blocks, kernel_block_size, 0, stream>>>(n, alpha, x, (T)1, y);
        SFEM_CHECK_LAUNCH(stream);
    }

    static void axpby(const ptrdiff_t n, const T alpha, const T *const x, const T beta, T *const y, cudaStream_t stream) {
        int       kernel_block_size = 128;
        ptrdiff_t n_blocks          = std::max(ptrdiff_t(1), (n + kernel_block_size - 1) / kernel_block_size);

        assert(n == 0 || x != y);

        taxpby<<<n_blocks, kernel_block_size, 0, stream>>>(n, alpha, x, beta, y);
        SFEM_CHECK_LAUNCH(stream);
    }

    static void zaxpby(const ptrdiff_t n, const T alpha, const T *const x, const T beta, const T *const y, T *const z, cudaStream_t stream) {
        int       kernel_block_size = 128;
        ptrdiff_t n_blocks          = std::max(ptrdiff_t(1), (n + kernel_block_size - 1) / kernel_block_size);

        assert(x != z);
        assert(z != y);

        tzaxpby<<<n_blocks, kernel_block_size, 0, stream>>>(n, alpha, x, beta, y, z);
        SFEM_CHECK_LAUNCH(stream);
    }

    static void scal(const ptrdiff_t n, const T alpha, T *const x, cudaStream_t stream) {
        int       kernel_block_size = 128;
        ptrdiff_t n_blocks          = std::max(ptrdiff_t(1), (n + kernel_block_size - 1) / kernel_block_size);

        tscal<<<n_blocks, kernel_block_size, 0, stream>>>(n, alpha, x);
        SFEM_CHECK_LAUNCH(stream);
    }

    static void nrm2(const ptrdiff_t n, const T *const x, T *const result, cudaStream_t stream) {
        T sq_nrm = dot(n, x, x, stream);
        *result  = sqrt(sq_nrm);
    }
};

#endif

template <typename T>
__global__ void tvalues_kernel(const ptrdiff_t n, const T value, T *const SFEM_RESTRICT x) {
    for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        x[i] = value;
    }
}

template <typename T>
static void tvalues(const ptrdiff_t n, const T value, T *const x, cudaStream_t stream) {
    int       kernel_block_size = 128;
    ptrdiff_t n_blocks          = std::max(ptrdiff_t(1), (n + kernel_block_size - 1) / kernel_block_size);

    tvalues_kernel<<<n_blocks, kernel_block_size, 0, stream>>>(n, value, x);
    SFEM_CHECK_LAUNCH(stream);
}

template <typename T>
__global__ void txypaz_kernel(const ptrdiff_t n, const T *const SFEM_RESTRICT x, const T *const SFEM_RESTRICT y, const T alpha, T *const SFEM_RESTRICT z) {
    for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        z[i] = x[i] * y[i] + alpha * z[i];
    }
}

template <typename T>
static void txypaz(const ptrdiff_t n, const T *const x, const T *const y, const T alpha, T *const z, cudaStream_t stream) {
    int       kernel_block_size = 128;
    ptrdiff_t n_blocks          = std::max(ptrdiff_t(1), (n + kernel_block_size - 1) / kernel_block_size);

    assert(x != z);
    assert(z != y); 

    txypaz_kernel<<<n_blocks, kernel_block_size, 0, stream>>>(n, x, y, alpha, z);
    SFEM_CHECK_LAUNCH(stream);
}

template <typename T>
__global__ void reciprocal_kernel(const ptrdiff_t n, const T alpha, T *const SFEM_RESTRICT x) {
    for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        if (x[i]) x[i] = alpha / x[i];
    }
}

template <typename T>
static void reciprocal(const ptrdiff_t n, const T alpha, T *const x, cudaStream_t stream) {
    int       kernel_block_size = 128;
    ptrdiff_t n_blocks          = std::max(ptrdiff_t(1), (n + kernel_block_size - 1) / kernel_block_size);

    reciprocal_kernel<<<n_blocks, kernel_block_size, 0, stream>>>(n, alpha, x);
    SFEM_CHECK_LAUNCH(stream);
}

extern real_t *d_allocate(const std::size_t n) {
    real_t *ptr = nullptr;
    cudaMalloc((void **)&ptr, n * sizeof(real_t));
    cudaMemset(ptr, 0, n * sizeof(real_t));
    assert(ptr);
    return ptr;
}

extern void device_to_host(const std::size_t n, const real_t *const d, real_t *h) {
    CHECK_CUDA(cudaMemcpy(h, d, n * sizeof(real_t), cudaMemcpyDeviceToHost));
}

extern void host_to_device(const std::size_t n, const real_t *const h, real_t *d) {
    CHECK_CUDA(cudaMemcpy(d, h, n * sizeof(real_t), cudaMemcpyHostToDevice));
}

extern void d_destroy(void *a) { cudaFree(a); }

extern size_t d_memory_pool_peak(void) {
    int device = 0;
    cudaGetDevice(&device);
    cudaMemPool_t pool;
    if (cudaDeviceGetDefaultMemPool(&pool, device) != cudaSuccess) return 0;
    cuuint64_t high = 0;
    if (cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemHigh, &high) != cudaSuccess) return 0;
    return (size_t)high;
}

extern size_t d_memory_in_use(void) {
    size_t free = 0, total = 0;
    CHECK_CUDA(cudaMemGetInfo(&free, &total));
    return total - free;
}

extern void d_copy(const ptrdiff_t n, const real_t *const src, real_t *const dest) {
    cudaMemcpy(dest, src, n * sizeof(real_t), cudaMemcpyDeviceToDevice);
}

extern real_t d_dot(const ptrdiff_t n, const real_t *const l, const real_t *const r) { return CUDA_BLAS_Impl<real_t>::dot(n, l, r, 0); }

extern void d_axpby(const ptrdiff_t n, const real_t alpha, const real_t *const x, const real_t beta, real_t *const y) {
    CUDA_BLAS_Impl<real_t>::axpby(n, alpha, x, beta, y, 0);
}

extern void d_axpy(const ptrdiff_t n, const real_t alpha, const real_t *const x, real_t *const y) {
    CUDA_BLAS_Impl<real_t>::axpy(n, alpha, x, y, 0);
}

extern void d_zaxpby(const ptrdiff_t     n,
                     const real_t        alpha,
                     const real_t *const x,
                     const real_t        beta,
                     const real_t *const y,
                     real_t *const       z) {
    CUDA_BLAS_Impl<real_t>::zaxpby(n, alpha, x, beta, y, z, 0);
}

extern void d_scal(const ptrdiff_t n, const real_t alpha, real_t *const x) { CUDA_BLAS_Impl<real_t>::scal(n, alpha, x, 0); }

extern real_t d_nrm2(const ptrdiff_t n, const real_t *const x) {
    real_t ret = 0;
    CUDA_BLAS_Impl<real_t>::nrm2(n, x, &ret, 0);
    return ret;
}

extern void d_memset(void *ptr, int value, const std::size_t n) { SFEM_CUDA_CHECK(cudaMemset(ptr, value, n)); }

extern void *d_buffer_alloc(const size_t n) {
    void *ptr = nullptr;
    SFEM_CUDA_CHECK(cudaMalloc((void **)&ptr, n));
    SFEM_CUDA_CHECK(cudaMemset(ptr, 0, n));

    SFEM_DEBUG_SYNCHRONIZE(nullptr);
    return ptr;
}

extern void d_memcpy(const ptrdiff_t n, const void *const src, void *const dest) {
    assert(sfem::is_ptr_device(src));
    assert(sfem::is_ptr_device(dest));

    SFEM_CUDA_CHECK(cudaMemcpy(dest, src, n, cudaMemcpyDeviceToDevice));
}

extern void d_buffer_destroy(void *a) {
    cudaFree(a);
    SFEM_DEBUG_SYNCHRONIZE(nullptr);
}

extern void copy_device_to_host(const std::size_t n, const void *const d, void *h) {
    SFEM_CUDA_CHECK(cudaMemcpy(h, d, n, cudaMemcpyDeviceToHost));
}

extern void copy_host_to_device(const std::size_t n, const void *const h, void *d) {
    SFEM_CUDA_CHECK(cudaMemcpy(d, h, n, cudaMemcpyHostToDevice));
}

template <typename T>
__global__ void tdiv(const ptrdiff_t n, const T *const l, const T *const r, T *const result) {
    for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) {
        assert(r[i] != 0);
        result[i] = l[i] / r[i];
    }
}

extern void d_ediv(const ptrdiff_t n, const real_t *const l, const real_t *const r, real_t *const result, void *const stream) {
    int       kernel_block_size = 128;
    ptrdiff_t n_blocks          = std::max(ptrdiff_t(1), (n + kernel_block_size - 1) / kernel_block_size);

    tdiv<<<n_blocks, kernel_block_size, 0, (cudaStream_t)stream>>>(n, l, r, result);

    SFEM_CHECK_LAUNCH(stream);
}

namespace sfem {
    void keep_the_device_pool() {
        static const bool kept = [] {
            int           device = 0;
            cudaMemPool_t pool;
            uint64_t      keep = UINT64_MAX;
            return cudaGetDevice(&device) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, device) == cudaSuccess &&
                   cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &keep) == cudaSuccess;
        }();
        (void)kept;
#ifdef SFEM_ENABLE_CUBLAS
        sfem_blas_init(cudaStreamPerThread);  // now: cuBLAS creates no handle while a graph captures
#endif
    }

    template <typename T>
    T *GPUBLAS<T>::allocate(const std::size_t n) {
        if (allocate_) {
            T *const ret = static_cast<T *>(allocate_(std::max(std::size_t(1), n) * sizeof(T)));
            zeros(n, ret);
            return ret;
        }
        T *ptr = nullptr;
        cudaMalloc((void **)&ptr, std::max(std::size_t(1), n) * sizeof(T));  // of 0 bytes it returns null

        if (!ptr) {
            size_t free, total;
            cudaMemGetInfo(&free, &total);
            SFEM_ERROR(
                    "cudaMalloc failed to allocate %g [GB]\n"
                    "%g [GB] free, %g [GB] total\n",
                    n * sizeof(T) * 1e-9,
                    free * 1e-9,
                    total * 1e-9);
        }

        cudaMemset(ptr, 0, n * sizeof(T));
        return ptr;
    }

    template <typename T>
    void GPUBLAS<T>::destroy(void *a) {
        if (free_) {
            free_(a);
            return;
        }
        d_destroy(a);
    }

    // The context's stream as CUDA's type.
    template <typename T>
    static cudaStream_t stream_of(const GPUBLAS<T> &blas) {
        return static_cast<cudaStream_t>(blas.context().stream());
    }

    template <typename T>
    void GPUBLAS<T>::zeros(const std::size_t size, T *const x) {
#if defined(SFEM_ENABLE_HIP)
        // HIP's memset is two fill kernels: below a few million entries one kernel of ours is faster
        // (MI300A, in a graph: 307 k doubles 2.4 us against 4.0, 2.3 M 6.6 against 8.5; even at 1 M
        // and 5 M; the memset from 50 M on, 136 M 268 against 295 us).
        if (size <= std::size_t(4000000)) {
            const int       block_size = 256;
            const ptrdiff_t n_blocks   = std::max(ptrdiff_t(1), (ptrdiff_t(size) + block_size - 1) / block_size);
            tvalues_kernel<<<n_blocks, block_size, 0, stream_of(*this)>>>(ptrdiff_t(size), T(0), x);
            return;
        }
#endif
        CHECK_CUDA(cudaMemsetAsync(x, 0, size * sizeof(T), stream_of(*this)));
    }

    template <typename T>
    void GPUBLAS<T>::values(const std::size_t size, const T value, T *const x) {
        tvalues<T>(size, value, x, stream_of(*this));
    }

    template <typename T>
    void GPUBLAS<T>::copy(const ptrdiff_t n, const T *const src, T *const dest) {
        CHECK_CUDA(cudaMemcpyAsync(dest, src, n * sizeof(T), cudaMemcpyDeviceToDevice, stream_of(*this)));
    }

    template <typename T>
    T GPUBLAS<T>::dot(const ptrdiff_t n, const T *const l, const T *const r) {
        return CUDA_BLAS_Impl<T>::dot(n, l, r, stream_of(*this));
    }

    template <typename T>
    void GPUBLAS<T>::dot(const ptrdiff_t n, const T *const l, const T *const r, T *const result) {
        CUDA_BLAS_Impl<T>::dot(n, l, r, result, stream_of(*this));
    }

    namespace {
        constexpr int MOST_DOTS = 5;

        template <typename T>
        struct DotVectors {
            const T *l[MOST_DOTS], *r[MOST_DOTS];
        };

        template <typename T, int COUNT>
        __global__ void dots_kernel(const ptrdiff_t n, const DotVectors<T> v, T *const result) {
            T acc[COUNT];
            for (int k = 0; k < COUNT; ++k) acc[k] = 0;
            for (ptrdiff_t i = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (ptrdiff_t)blockDim.x * gridDim.x) {
#pragma unroll
                for (int k = 0; k < COUNT; ++k) acc[k] += v.l[k][i] * v.r[k][i];
            }
            add_block_sums(acc, result);
        }
    }  // namespace

    template <typename T>
    void GPUBLAS<T>::dots(const int count, const ptrdiff_t n, const T *const *const l, const T *const *const r, T *const out) {
        if (count < 1 || count > MOST_DOTS) SFEM_ERROR("GPUBLAS::dots: %d products\n", count);
        const auto    stream = stream_of(*this);
        const auto    slot   = reduction_scratch<T>(count);
        DotVectors<T> v;
        for (int k = 0; k < count; ++k) {
            v.l[k] = l[k];
            v.r[k] = r[k];
        }
        const int       threads = 128;
        const ptrdiff_t blocks  = reduction_blocks(n, threads);
        CHECK_CUDA(cudaMemsetAsync(slot.device, 0, count * sizeof(T), stream));
        switch (count) {
            case 1:
                dots_kernel<T, 1><<<blocks, threads, 0, stream>>>(n, v, slot.device);
                break;
            case 2:
                dots_kernel<T, 2><<<blocks, threads, 0, stream>>>(n, v, slot.device);
                break;
            case 3:
                dots_kernel<T, 3><<<blocks, threads, 0, stream>>>(n, v, slot.device);
                break;
            case 4:
                dots_kernel<T, 4><<<blocks, threads, 0, stream>>>(n, v, slot.device);
                break;
            default:
                dots_kernel<T, 5><<<blocks, threads, 0, stream>>>(n, v, slot.device);
                break;
        }
        SFEM_CHECK_LAUNCH(stream);
        CHECK_CUDA(cudaMemcpyAsync(slot.host, slot.device, count * sizeof(T), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        for (int k = 0; k < count; ++k) out[k] = slot.host[k];
    }

    template <typename T>
    void GPUBLAS<T>::axpy(const ptrdiff_t n, const T alpha, const T *const x, T *const y) {
        CUDA_BLAS_Impl<T>::axpy(n, alpha, x, y, stream_of(*this));
    }

    template <typename T>
    void GPUBLAS<T>::axpby(const ptrdiff_t n, const T alpha, const T *const x, const T beta, T *const y) {
        CUDA_BLAS_Impl<T>::axpby(n, alpha, x, beta, y, stream_of(*this));
    }

    template <typename T>
    void GPUBLAS<T>::scal(const std::ptrdiff_t n, const T alpha, T *const x) {
        CUDA_BLAS_Impl<T>::scal(n, alpha, x, stream_of(*this));
    }

    template <typename T>
    void GPUBLAS<T>::reciprocal(const std::ptrdiff_t n, const T alpha, T *const x) {
        ::reciprocal<T>(n, alpha, x, stream_of(*this));
    }

    template <typename T>
    T GPUBLAS<T>::norm2(const ptrdiff_t n, const T *const x) {
        T ret = 0;
        CUDA_BLAS_Impl<T>::nrm2(n, x, &ret, stream_of(*this));
        return ret;
    }

    template <typename T>
    void GPUBLAS<T>::zaxpby(const ptrdiff_t n, const T alpha, const T *const x, const T beta, const T *const y, T *const z) {
        CUDA_BLAS_Impl<T>::zaxpby(n, alpha, x, beta, y, z, stream_of(*this));
    }

    template <typename T>
    void GPUBLAS<T>::xypaz(const ptrdiff_t n, const T *const x, const T *const y, const T alpha, T *const z) {
        txypaz<T>(n, x, y, alpha, z, stream_of(*this));
    }

    template class GPUBLAS<double>;
    template class GPUBLAS<float>;

    void device_synchronize() { CHECK_CUDA(cudaDeviceSynchronize()); }

    bool is_ptr_device(const void *ptr) {
        cudaPointerAttributes attributes;
        cudaError_t           err = cudaPointerGetAttributes(&attributes, ptr);

#if defined(__HIP_PLATFORM_SPIRV__)
        // chipStar (HIP on SPIR-V) does not know memory it did not allocate, a plain host pointer: not device memory.
        if (err == hipErrorInvalidValue) {
            (void)hipGetLastError();
            return false;
        }
#endif
        if (err != cudaSuccess) {
            SFEM_ERROR("cudaPointerGetAttributes failed: %s\n", cudaGetErrorString(err));
        }

#if CUDART_VERSION >= 10000
        // CUDA 10.0 and newer
        return attributes.type == cudaMemoryTypeDevice;
#else
        return attributes.memoryType == cudaMemoryTypeDevice;
#endif
    }

    template <typename T>
    __global__ void sbv_mult3_kernel(const ptrdiff_t    n_blocks,
                                     const idx_t *const idx,
                                     const T *const     dd,
                                     const T *const     s,
                                     const T *const     x,
                                     T *const           y) {
        const int block_size = 3;

        for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks; i += blockDim.x * gridDim.x) {
            auto di = &dd[i * 6];
            auto si = s[i];

            const ptrdiff_t b  = idx[i];
            auto        xi = &x[b * block_size];
            auto        yi = &y[b * block_size];

            T buff[3] = {0, 0, 0};

            int d_idx = 0;
            for (int d1 = 0; d1 < block_size; d1++) {
                const auto m = si * di[d_idx++];
                buff[d1] += m * xi[d1];
                for (int d2 = d1 + 1; d2 < block_size; d2++) {
                    const auto m = si * di[d_idx++];
                    buff[d1] += m * xi[d2];
                    buff[d2] += m * xi[d1];
                }
            }

            yi[0] += buff[0];
            yi[1] += buff[1];
            yi[2] += buff[2];
        }
    }

    template <typename T>
    int sbv_mult3(const ptrdiff_t    n_blocks,
                  const idx_t *const idx,
                  const T *const     dd,
                  const T *const     s,
                  const T *const     x,
                  T *const           y,
                  void *const        stream) {
        SFEM_DEBUG_SYNCHRONIZE(stream);

        int       kernel_block_size = 128;
        ptrdiff_t kernel_n_blocks   = std::max(ptrdiff_t(1), (n_blocks + kernel_block_size - 1) / kernel_block_size);
        sbv_mult3_kernel<T><<<kernel_n_blocks, kernel_block_size, 0, (cudaStream_t)stream>>>(n_blocks, idx, dd, s, x, y);

        return sfem::launch_status(stream, __func__);
    }

    template int sbv_mult3<float>(const ptrdiff_t,
                                  const idx_t *const,
                                  const float *const,
                                  const float *const,
                                  const float *const,
                                  float *const,
                                  void *const);

    template int sbv_mult3<double>(const ptrdiff_t,
                                   const idx_t *const,
                                   const double *const,
                                   const double *const,
                                   const double *const,
                                   double *const,
                                   void *const);

    template <typename T>
    __global__ void add_diagonal_of_sbv_kernel(const ptrdiff_t n_blocks, const int block_size, const T *const dd, T *const y) {
        const int n_entries = block_size * (block_size + 1) / 2;
        for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n_blocks; i += blockDim.x * gridDim.x) {
            const T *const di = &dd[i * n_entries];
            T *const       yi = &y[i * block_size];
            for (int d = 0, entry = 0; d < block_size; entry += block_size - d, ++d) yi[d] += di[entry];
        }
    }

    template <typename T>
    int add_diagonal_of_sbv(const ptrdiff_t n_blocks, const int block_size, const T *const dd, T *const y, void *const stream) {
        SFEM_DEBUG_SYNCHRONIZE(stream);

        const int       kernel_block_size = 128;
        const ptrdiff_t kernel_n_blocks   = std::max(ptrdiff_t(1), (n_blocks + kernel_block_size - 1) / kernel_block_size);
        add_diagonal_of_sbv_kernel<T><<<kernel_n_blocks, kernel_block_size, 0, (cudaStream_t)stream>>>(n_blocks, block_size, dd, y);

        return sfem::launch_status(stream, __func__);
    }

    template int add_diagonal_of_sbv<float>(const ptrdiff_t, const int, const float *const, float *const, void *const);
    template int add_diagonal_of_sbv<double>(const ptrdiff_t, const int, const double *const, double *const, void *const);

}  // namespace sfem
