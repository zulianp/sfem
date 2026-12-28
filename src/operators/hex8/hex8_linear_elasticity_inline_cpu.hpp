#ifndef HEX8_LINEAR_ELASTICITY_INLINE_CPU_H
#define HEX8_LINEAR_ELASTICITY_INLINE_CPU_H

#include "hex8_inline_cpu.hpp"

static SFEM_INLINE void hex8_displacement_gradient(const scalar_t *const SFEM_RESTRICT adjugate,
                                                   const scalar_t                      jacobian_determinant,
                                                   const scalar_t                      qx,
                                                   const scalar_t                      qy,
                                                   const scalar_t                      qz,
                                                   const scalar_t *const SFEM_RESTRICT ux,
                                                   const scalar_t *const SFEM_RESTRICT uy,
                                                   const scalar_t *const SFEM_RESTRICT uz,
                                                   scalar_t *const SFEM_RESTRICT       disp_grad) {
    const scalar_t x0  = 1.0 / jacobian_determinant;
    const scalar_t x1  = qx * qz;
    const scalar_t x2  = qz - 1;
    const scalar_t x3  = qx * x2;
    const scalar_t x4  = qx - 1;
    const scalar_t x5  = qz * x4;
    const scalar_t x6  = x2 * x4;
    const scalar_t x7  = ux[0] * x6 - ux[1] * x3 + ux[2] * x3 - ux[3] * x6 - ux[4] * x5 + ux[5] * x1 - ux[6] * x1 + ux[7] * x5;
    const scalar_t x8  = qx * qy;
    const scalar_t x9  = qy - 1;
    const scalar_t x10 = qx * x9;
    const scalar_t x11 = qy * x4;
    const scalar_t x12 = x4 * x9;
    const scalar_t x13 =
            ux[0] * x12 - ux[1] * x10 + ux[2] * x8 - ux[3] * x11 - ux[4] * x12 + ux[5] * x10 - ux[6] * x8 + ux[7] * x11;
    const scalar_t x14 = qy * qz;
    const scalar_t x15 = qy * x2;
    const scalar_t x16 = qz * x9;
    const scalar_t x17 = x2 * x9;
    const scalar_t x18 =
            -ux[0] * x17 + ux[1] * x17 - ux[2] * x15 + ux[3] * x15 + ux[4] * x16 - ux[5] * x16 + ux[6] * x14 - ux[7] * x14;
    const scalar_t x19 = uy[0] * x6 - uy[1] * x3 + uy[2] * x3 - uy[3] * x6 - uy[4] * x5 + uy[5] * x1 - uy[6] * x1 + uy[7] * x5;
    const scalar_t x20 =
            uy[0] * x12 - uy[1] * x10 + uy[2] * x8 - uy[3] * x11 - uy[4] * x12 + uy[5] * x10 - uy[6] * x8 + uy[7] * x11;
    const scalar_t x21 =
            -uy[0] * x17 + uy[1] * x17 - uy[2] * x15 + uy[3] * x15 + uy[4] * x16 - uy[5] * x16 + uy[6] * x14 - uy[7] * x14;
    const scalar_t x22 = uz[0] * x6 - uz[1] * x3 + uz[2] * x3 - uz[3] * x6 - uz[4] * x5 + uz[5] * x1 - uz[6] * x1 + uz[7] * x5;
    const scalar_t x23 =
            uz[0] * x12 - uz[1] * x10 + uz[2] * x8 - uz[3] * x11 - uz[4] * x12 + uz[5] * x10 - uz[6] * x8 + uz[7] * x11;
    const scalar_t x24 =
            -uz[0] * x17 + uz[1] * x17 - uz[2] * x15 + uz[3] * x15 + uz[4] * x16 - uz[5] * x16 + uz[6] * x14 - uz[7] * x14;
    disp_grad[0] = x0 * (adjugate[0] * x18 - adjugate[3] * x7 - adjugate[6] * x13);
    disp_grad[1] = x0 * (adjugate[1] * x18 - adjugate[4] * x7 - adjugate[7] * x13);
    disp_grad[2] = x0 * (adjugate[2] * x18 - adjugate[5] * x7 - adjugate[8] * x13);
    disp_grad[3] = x0 * (adjugate[0] * x21 - adjugate[3] * x19 - adjugate[6] * x20);
    disp_grad[4] = x0 * (adjugate[1] * x21 - adjugate[4] * x19 - adjugate[7] * x20);
    disp_grad[5] = x0 * (adjugate[2] * x21 - adjugate[5] * x19 - adjugate[8] * x20);
    disp_grad[6] = x0 * (adjugate[0] * x24 - adjugate[3] * x22 - adjugate[6] * x23);
    disp_grad[7] = x0 * (adjugate[1] * x24 - adjugate[4] * x22 - adjugate[7] * x23);
    disp_grad[8] = x0 * (adjugate[2] * x24 - adjugate[5] * x22 - adjugate[8] * x23);
}

static SFEM_INLINE void hex8_cauchy_stress(const scalar_t                      mu,
                                           const scalar_t                      lambda,
                                           const scalar_t *const SFEM_RESTRICT disp_grad,
                                           scalar_t *const SFEM_RESTRICT       cauchy_stress) {
    const scalar_t x0 = 2 * disp_grad[0];
    const scalar_t x1 = 2 * disp_grad[4];
    const scalar_t x2 = 2 * disp_grad[8];
    const scalar_t x3 = (1.0 / 2.0) * lambda * (x0 + x1 + x2);
    cauchy_stress[0]  = mu * x0 + x3;
    cauchy_stress[1]  = mu * (disp_grad[1] + disp_grad[3]);
    cauchy_stress[2]  = mu * (disp_grad[2] + disp_grad[6]);
    cauchy_stress[3]  = mu * x1 + x3;
    cauchy_stress[4]  = mu * (disp_grad[5] + disp_grad[7]);
    cauchy_stress[5]  = mu * x2 + x3;
}

#endif  // HEX8_LINEAR_ELASTICITY_INLINE_CPU_H
