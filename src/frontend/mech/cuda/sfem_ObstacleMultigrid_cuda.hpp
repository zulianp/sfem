#ifndef SFEM_OBSTACLE_MULTIGRID_CUDA_HPP
#define SFEM_OBSTACLE_MULTIGRID_CUDA_HPP

#include <cstddef>

#include "sfem_base.hpp"

namespace sfem {

    /// The sums over n points of their coordinates x[3 i + d] and of the squares of these, for x on the device.
    void d_moments(const ptrdiff_t n, const real_t *const x, double (&sums)[4]);

}  // namespace sfem

#endif  // SFEM_OBSTACLE_MULTIGRID_CUDA_HPP
