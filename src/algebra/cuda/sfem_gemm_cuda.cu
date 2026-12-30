#include "sfem_gemm_cuda.hpp"

#ifdef SFEM_DEVICE_GEMM

#ifdef __linux__
#include <sched.h>
#endif

#include <future>

#include "cublas_v2.h"

#include "sfem_base.hpp"
#include "sfem_cuda_base.hpp"

namespace sfem {

    namespace {
        void check(const cublasStatus_t status) {
            if (status != CUBLAS_STATUS_SUCCESS) SFEM_ERROR("d_gemm: the library returned %d\n", int(status));
        }

        // A thread starts on the core its parent is bound to (OMP_PROC_BIND), and would take turns with it there.
        void leave_core() {
#ifdef __linux__
            cpu_set_t all;
            CPU_ZERO(&all);
            for (int k = 0; k < CPU_SETSIZE; ++k) CPU_SET(k, &all);
            sched_setaffinity(0, sizeof(all), &all);  // of them the ones the process may use
#endif
        }

        // A handle, after a first product: half of the time goes into each.
        cublasHandle_t load(const int device) {
            leave_core();
            SFEM_CUDA_CHECK(cudaSetDevice(device));
            cublasHandle_t handle;
            check(cublasCreate(&handle));
            constexpr int n      = 64;
            cudaStream_t  stream = nullptr;
            double       *work   = nullptr;
            SFEM_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
            SFEM_CUDA_CHECK(cudaMalloc((void **)&work, 2 * n * n * sizeof(double)));
            SFEM_CUDA_CHECK(cudaMemsetAsync(work, 0, 2 * n * n * sizeof(double), stream));
            check(cublasSetStream(handle, stream));
            const double one = 1, zero = 0;
            check(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &one, work, n, work, n, &zero, work + n * n, n));
            SFEM_CUDA_CHECK(cudaStreamSynchronize(stream));
            SFEM_CUDA_CHECK(cudaFree(work));
            SFEM_CUDA_CHECK(cudaStreamDestroy(stream));
            return handle;
        }

        // One for the process, destroyed before the runtime it was created in.
        class Library {
        public:
            Library() {
                int device = 0;
                SFEM_CUDA_CHECK(cudaGetDevice(&device));
                handle_ = std::async(std::launch::async, load, device).share();
            }
            ~Library() { cublasDestroy(handle_.get()); }

            cublasHandle_t handle() const { return handle_.get(); }

        private:
            std::shared_future<cublasHandle_t> handle_;
        };

        const Library &library() {
            static const Library ret;
            return ret;
        }
    }  // namespace

    void d_prepare_gemm() { library(); }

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
        const auto handle = library().handle();
        check(cublasSetStream(handle, (cudaStream_t)stream));
        // Column by column it is C^T = B^T A^T.
        check(cublasDgemm(handle,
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
