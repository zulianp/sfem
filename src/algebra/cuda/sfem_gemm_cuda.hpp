#ifndef SFEM_GEMM_CUDA_HPP
#define SFEM_GEMM_CUDA_HPP

#include <cstddef>

// CUDA builds link cuBLAS, HIP builds hipBLAS only with SFEM_ENABLE_CUBLAS.
#if !defined(SFEM_ENABLE_HIP) || defined(SFEM_ENABLE_CUBLAS)
#define SFEM_DEVICE_GEMM
#endif

namespace sfem {

#ifdef SFEM_DEVICE_GEMM
    /// Starts to load the library, on a thread of its own: it takes 30 to 40 ms, for which the first d_gemm waits.
    void d_prepare_gemm();

    /// C = alpha A B + beta C on the device by the vendor's library, which has the matrix units for it (tensor cores): A is
    /// rows x inner, B inner x columns, all row by row with rows of length lda, ldb and ldc. In the order of the stream.
    void d_gemm(const ptrdiff_t     rows,
                const ptrdiff_t     columns,
                const ptrdiff_t     inner,
                const double        alpha,
                const double *const A,
                const ptrdiff_t     lda,
                const double *const B,
                const ptrdiff_t     ldb,
                const double        beta,
                double *const       C,
                const ptrdiff_t     ldc,
                void *const         stream);
#endif

}  // namespace sfem

#endif  // SFEM_GEMM_CUDA_HPP
