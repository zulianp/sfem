#ifndef SFEM_DENSE_INVERSE_CUDA_HPP
#define SFEM_DENSE_INVERSE_CUDA_HPP

#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    /// dense_inverse on the device, for A there; `free` is in host memory.
    SharedBuffer<float> d_dense_inverse(const AMGMatrix &A, const FreeModes &free);

    /// y = M x, M dense, n x n, row by row on the device.
    std::shared_ptr<Operator<real_t>> d_dense_op(const ptrdiff_t n, const SharedBuffer<float> &M);

}  // namespace sfem

#endif  // SFEM_DENSE_INVERSE_CUDA_HPP
