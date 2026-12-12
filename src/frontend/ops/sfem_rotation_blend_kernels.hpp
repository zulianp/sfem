#ifndef SFEM_ROTATION_BLEND_KERNELS_HPP
#define SFEM_ROTATION_BLEND_KERNELS_HPP

// The Playground's constraint_blend predictor, per node: the last state turned about the rotations' common
// axis by an angle blended linearly along the axis between the two rotated faces (constant beyond them).
// SFEM_HOST_DEVICE: the host loop and the device kernel call the same code.

#include <cmath>

#include "sfem_base.hpp"
#include "smesh_types.hpp"

namespace sfem {

    /// pts: the mesh's SoA points' data() as it is (row pointers in the memory the loop runs in)
    struct RotationBlendView {
        const smesh::geom_t* const* pts{nullptr};
        ptrdiff_t                   n_nodes{0};
        int                         axis{0}, a0{1}, a1{2};
        real_t                      at0{0}, at1{1};  ///< the faces' positions along the axis
        real_t                      c0{0}, c1{0};    ///< the center in the plane (a0, a1)
        real_t                      da{0}, db{0};    ///< the faces' angle increments
    };

    SFEM_HOST_DEVICE SFEM_INLINE void rotation_blend_node(const RotationBlendView& v, const ptrdiff_t i, const real_t* const x_n,
                                                          real_t* const x) {
        const real_t s0    = (v.pts[v.axis][i] - v.at0) / (v.at1 - v.at0);
        const real_t w     = s0 < 0 ? real_t(0) : (s0 > 1 ? real_t(1) : s0);
        const real_t angle = (1 - w) * v.da + w * v.db;
        const real_t c = cos(angle), s = sin(angle);
        const real_t p0 = v.pts[v.a0][i], p1 = v.pts[v.a1][i];
        const real_t q0 = p0 + x_n[3 * i + v.a0] - v.c0;
        const real_t q1 = p1 + x_n[3 * i + v.a1] - v.c1;
        x[3 * i + v.a0]   = c * q0 - s * q1 + v.c0 - p0;
        x[3 * i + v.a1]   = s * q0 + c * q1 + v.c1 - p1;
        x[3 * i + v.axis] = x_n[3 * i + v.axis];
    }

}  // namespace sfem

#endif  // SFEM_ROTATION_BLEND_KERNELS_HPP
