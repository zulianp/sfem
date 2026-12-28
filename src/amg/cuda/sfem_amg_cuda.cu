#include "sfem_amg_cuda.hpp"

#include "sfem_cuda_base.hpp"

namespace sfem {

    namespace {

        // One thread per scalar row.
        template <int N>
        __global__ void block_diagonal_kernel(const ptrdiff_t                  rows,
                                              const float *const SFEM_RESTRICT  D,
                                              const real_t *const SFEM_RESTRICT x,
                                              real_t *const SFEM_RESTRICT       y) {
            const ptrdiff_t i = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= rows) return;
            const ptrdiff_t first = i - i % N;
            real_t          sum   = 0;
#pragma unroll
            for (int c = 0; c < N; ++c) sum += (real_t)D[i * N + c] * x[first + c];
            y[i] += sum;
        }

    }  // namespace

    int d_block_diagonal_apply(const ptrdiff_t                  n_blocks,
                               const int                        block_size,
                               const float *const SFEM_RESTRICT  D,
                               const real_t *const SFEM_RESTRICT x,
                               real_t *const SFEM_RESTRICT       y,
                               void *const                      stream) {
        const ptrdiff_t rows = n_blocks * block_size;
        if (rows <= 0) return SFEM_SUCCESS;
        const int       threads = 128;
        const ptrdiff_t blocks  = (rows + threads - 1) / threads;
        const auto      s       = (cudaStream_t)stream;
        switch (block_size) {
            case 1: block_diagonal_kernel<1><<<blocks, threads, 0, s>>>(rows, D, x, y); break;
            case 2: block_diagonal_kernel<2><<<blocks, threads, 0, s>>>(rows, D, x, y); break;
            case 3: block_diagonal_kernel<3><<<blocks, threads, 0, s>>>(rows, D, x, y); break;
            case 6: block_diagonal_kernel<6><<<blocks, threads, 0, s>>>(rows, D, x, y); break;
            default: return SFEM_FAILURE;
        }
        SFEM_CHECK_LAUNCH(stream);
        return SFEM_SUCCESS;
    }

}  // namespace sfem
