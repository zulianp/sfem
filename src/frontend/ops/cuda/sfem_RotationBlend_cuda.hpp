#pragma once

#include "sfem_rotation_blend_kernels.hpp"

namespace sfem {

    /// rotation_blend_node over every node on stream (v.pts, x_n and x device memory)
    void cu_rotation_blend(const RotationBlendView& v, const real_t* const x_n, real_t* const x, void* const stream);

}  // namespace sfem
