#include "sfem_Chebyshev3_cuda.hpp"

#include <algorithm>

#include "sfem_base.hpp"
#include "sfem_cuda_base.hpp"

namespace sfem {

    namespace {
        constexpr int THREADS = 256;

        // One thread per node.
        template <typename T, typename B>
        __global__ void SFEM_HIP_LAUNCH_BOUNDS(THREADS) block_step_kernel(const ptrdiff_t              n_blocks,
                                                                          const B *const SFEM_RESTRICT blocks,
                                                                          const T                      alpha,
                                                                          const T                      beta,
                                                                          const T *const SFEM_RESTRICT rhs,
                                                                          const T *const SFEM_RESTRICT Ax,
                                                                          T *const SFEM_RESTRICT       p,
                                                                          T *const SFEM_RESTRICT       x) {
            const ptrdiff_t i = ptrdiff_t(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n_blocks) return;
            T r[3];
            for (int d = 0; d < 3; ++d) r[d] = (Ax ? Ax[i * 3 + d] : T(0)) - rhs[i * 3 + d];
            const B *const M = &blocks[i * 9];
            for (int d = 0; d < 3; ++d) {
                T next = 0;
                for (int e = 0; e < 3; ++e) next += T(M[d * 3 + e]) * r[e];
                if (beta != 0) next += beta * p[i * 3 + d];
                p[i * 3 + d] = next;
                x[i * 3 + d] -= alpha * next;
            }
        }

        template <typename T, typename B>
        void launch(const ptrdiff_t    n_blocks,
                    const B *const     blocks,
                    const T            alpha,
                    const T            beta,
                    const T *const     rhs,
                    const T *const     Ax,
                    T *const           p,
                    T *const           x,
                    const cudaStream_t stream) {
            block_step_kernel<T, B>
                    <<<(n_blocks + THREADS - 1) / THREADS, THREADS, 0, stream>>>(n_blocks, blocks, alpha, beta, rhs, Ax, p, x);
            SFEM_CHECK_LAUNCH(stream);
        }
    }  // namespace

    template <typename T>
    void d_chebyshev_block_step(const ptrdiff_t   n_blocks,
                                const void *const blocks,
                                const int         scalar_bytes,
                                const T           alpha,
                                const T           beta,
                                const T *const    rhs,
                                const T *const    Ax,
                                T *const          p,
                                T *const          x,
                                void *const       stream) {
        if (n_blocks <= 0) return;
        const auto s = static_cast<cudaStream_t>(stream);
        if (scalar_bytes == int(sizeof(float))) {
            launch(n_blocks, static_cast<const float *>(blocks), alpha, beta, rhs, Ax, p, x, s);
        } else {
            launch(n_blocks, static_cast<const double *>(blocks), alpha, beta, rhs, Ax, p, x, s);
        }
    }

    template void d_chebyshev_block_step<real_t>(const ptrdiff_t,
                                                 const void *const,
                                                 const int,
                                                 const real_t,
                                                 const real_t,
                                                 const real_t *const,
                                                 const real_t *const,
                                                 real_t *const,
                                                 real_t *const,
                                                 void *const);

}  // namespace sfem
