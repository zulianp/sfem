#ifndef SFEM_AMG_CUDA_HPP
#define SFEM_AMG_CUDA_HPP

#include <cstddef>

#include "sfem_base.hpp"

namespace sfem {

    /// y += D x, D `n_blocks` full blocks of block_size (1, 2, 3 or 6), row by row; on `stream` (a
    /// cudaStream_t). SFEM_FAILURE for another block size.
    int d_block_diagonal_apply(const ptrdiff_t                  n_blocks,
                               const int                        block_size,
                               const float *const SFEM_RESTRICT  D,
                               const real_t *const SFEM_RESTRICT x,
                               real_t *const SFEM_RESTRICT       y,
                               void *const                      stream);

}  // namespace sfem

#endif  // SFEM_AMG_CUDA_HPP
