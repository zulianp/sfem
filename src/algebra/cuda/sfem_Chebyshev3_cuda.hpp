#ifndef SFEM_CHEBYSHEV3_CUDA_HPP
#define SFEM_CHEBYSHEV3_CUDA_HPP

#include <cstddef>

namespace sfem {

    /// Chebyshev3::block_step on the device, in the order of the stream.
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
                                void *const       stream);

}  // namespace sfem

#endif  // SFEM_CHEBYSHEV3_CUDA_HPP
