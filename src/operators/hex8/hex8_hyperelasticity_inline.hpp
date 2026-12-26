#ifndef SFEM_HEX8_HYPERELASTICITY_INLINE_HPP
#define SFEM_HEX8_HYPERELASTICITY_INLINE_HPP

#include <assert.h>

#include "hex8_inline_cpu.hpp"
#include "hex8_partial_assembly_neohookean_inline.hpp"
#include "line_quadrature.hpp"
#include "sfem_base.hpp"

/// kernel(jacobian_adjugate, jacobian_determinant, qx, qy, qz, qw) at each of the 2 x 2 x 2 Gauss points
template <typename Kernel>
static SFEM_INLINE void hex8_at_gauss_points(const scalar_t *const SFEM_RESTRICT lx,
                                             const scalar_t *const SFEM_RESTRICT ly,
                                             const scalar_t *const SFEM_RESTRICT lz,
                                             const Kernel                       &kernel) {
    static const int       n_qp = line_q2_n;
    static const scalar_t *qx   = line_q2_x;
    static const scalar_t *qw   = line_q2_w;

    scalar_t jacobian_adjugate[9];
    scalar_t jacobian_determinant = 0;
    for (int kz = 0; kz < n_qp; kz++) {
        for (int ky = 0; ky < n_qp; ky++) {
            for (int kx = 0; kx < n_qp; kx++) {
                hex8_adjugate_and_det(lx, ly, lz, qx[kx], qx[ky], qx[kz], jacobian_adjugate, &jacobian_determinant);
                assert(jacobian_determinant == jacobian_determinant);
                assert(jacobian_determinant != 0);

                kernel(jacobian_adjugate, jacobian_determinant, qx[kx], qx[ky], qx[kz], qw[kx] * qw[ky] * qw[kz]);
            }
        }
    }
}

// A function object: the element loops call it directly and gcc can inline it (through a function
// pointer every element paid an indirect call).
struct Hex8SdotHdotG {
    scalar_t Wimpn_compressed[10];

    SFEM_INLINE Hex8SdotHdotG() { hex8_Wimpn_compressed(Wimpn_compressed); }

    SFEM_INLINE void operator()(const scalar_t *const S_ikmn,
                                const scalar_t *const hx,
                                const scalar_t *const hy,
                                const scalar_t *const hz,
                                scalar_t *const       outx,
                                scalar_t *const       outy,
                                scalar_t *const       outz) const {
        hex8_SdotHdotG(S_ikmn, Wimpn_compressed, hx, hy, hz, outx, outy, outz);
    }
};

/// The inverse of an element's active strain, and its determinant
struct Hex8ActiveStrain {
    scalar_t inv[9];
    scalar_t J;

    // Local inverse of 3x3 matrix and determinant (copied from smith implementation)
    SFEM_INLINE Hex8ActiveStrain(const real_t **const Fa, const ptrdiff_t k) {
        const real_t mat_0 = Fa[0][k], mat_1 = Fa[1][k], mat_2 = Fa[2][k];
        const real_t mat_3 = Fa[3][k], mat_4 = Fa[4][k], mat_5 = Fa[5][k];
        const real_t mat_6 = Fa[6][k], mat_7 = Fa[7][k], mat_8 = Fa[8][k];

        const real_t x0 = mat_4 * mat_8;
        const real_t x1 = mat_5 * mat_7;
        const real_t x2 = mat_1 * mat_5;
        const real_t x3 = mat_1 * mat_8;
        const real_t x4 = mat_2 * mat_4;
        J               = (mat_0 * x0 - mat_0 * x1 + mat_2 * mat_3 * mat_7 - mat_3 * x3 + mat_6 * x2 - mat_6 * x4);
        const real_t x5 = 1.0 / J;
        inv[0]          = x5 * (x0 - x1);
        inv[1]          = x5 * (mat_2 * mat_7 - x3);
        inv[2]          = x5 * (x2 - x4);
        inv[3]          = x5 * (-mat_3 * mat_8 + mat_5 * mat_6);
        inv[4]          = x5 * (mat_0 * mat_8 - mat_2 * mat_6);
        inv[5]          = x5 * (-mat_0 * mat_5 + mat_2 * mat_3);
        inv[6]          = x5 * (mat_3 * mat_7 - mat_4 * mat_6);
        inv[7]          = x5 * (-mat_0 * mat_7 + mat_1 * mat_6);
        inv[8]          = x5 * (mat_0 * mat_4 - mat_1 * mat_3);
    }
};

#endif  // SFEM_HEX8_HYPERELASTICITY_INLINE_HPP
