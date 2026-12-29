#ifndef SFEM_GROUP_GALERKIN_CUDA_HPP
#define SFEM_GROUP_GALERKIN_CUDA_HPP

#include "sfem_affine_aggregation.hpp"
#include "sfem_device_work.cuh"

namespace sfem {

    /// P^T A P of the first level for elasticity in 3D, a thread block per group and one pass over the upper half of A, which
    /// is symmetric. On tensor cores where the device has them for double precision (NVIDIA from the A100 on). False, and
    /// nothing done, where it has no kernel (other components, HIP) or a group does not fit in the shared memory.
    bool d_group_galerkin(const AffineSpaces &spaces, const AMGMatrix &A, DeviceWork &work, float *const values);

}  // namespace sfem

#endif  // SFEM_GROUP_GALERKIN_CUDA_HPP
