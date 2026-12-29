#ifndef SFEM_ELEMENT_LEVEL_CUDA_HPP
#define SFEM_ELEMENT_LEVEL_CUDA_HPP

#include "sfem_element_level.hpp"

namespace sfem {

    /// n zeros from a pool that goes with them.
    template <typename T>
    SharedBuffer<T> d_work_zeros(const ptrdiff_t n);

    std::shared_ptr<AMGMatrix> d_corner_matrix(const CornerTransfer &transfer, const ElementLevelView &view);
    SharedBuffer<float>        d_inverse_blocks(const ptrdiff_t n, const ElementLevelView &view);

}  // namespace sfem

#endif  // SFEM_ELEMENT_LEVEL_CUDA_HPP
