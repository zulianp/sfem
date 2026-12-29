#include "sfem_gemm_cuda.hpp"

#ifdef SFEM_DEVICE_GEMM

#include "cublas_v2.h"

#include "sfem_base.hpp"
#include "sfem_cuda_base.hpp"

namespace sfem {

    namespace {
        void check(const cublasStatus_t status) {
            if (status != CUBLAS_STATUS_SUCCESS) SFEM_ERROR("d_gemm: the library returned %d\n", int(status));
        }

        // One for the process, destroyed before the runtime it was created in.
        struct Library {
            cublasHandle_t handle;
            Library() { check(cublasCreate(&handle)); }
            ~Library() { cublasDestroy(handle); }
        };
    }  // namespace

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
                void *const         stream) {
        static Library library;
        check(cublasSetStream(library.handle, (cudaStream_t)stream));
        // Column by column it is C^T = B^T A^T.
        check(cublasDgemm(library.handle,
                          CUBLAS_OP_N,
                          CUBLAS_OP_N,
                          int(columns),
                          int(rows),
                          int(inner),
                          &alpha,
                          B,
                          int(ldb),
                          A,
                          int(lda),
                          &beta,
                          C,
                          int(ldc)));
        SFEM_CHECK_LAUNCH(stream);
    }

}  // namespace sfem

#endif
