#ifndef HEX8_NEOHOOKEAN_OGDEN_ACTIVE_STRAIN_LOCAL_H
#define HEX8_NEOHOOKEAN_OGDEN_ACTIVE_STRAIN_LOCAL_H

#include "hex8_hessian_from_S_lin_inline.hpp"
#include "hex8_neohookean_ogden_local.hpp"

static SFEM_INLINE void hex8_neohookean_ogden_active_strain_objective_at_qp(const scalar_t *const SFEM_RESTRICT adjugate,
                                                                            const scalar_t jacobian_determinant,
                                                                            const scalar_t qx,
                                                                            const scalar_t qy,
                                                                            const scalar_t qz,
                                                                            const scalar_t qw,
                                                                            const scalar_t mu,
                                                                            const scalar_t lmbda,
                                                                            const scalar_t *const SFEM_RESTRICT Fa_inv,
                                                                            const scalar_t                      Ja,
                                                                            const scalar_t *const SFEM_RESTRICT dispx,
                                                                            const scalar_t *const SFEM_RESTRICT dispy,
                                                                            const scalar_t *const SFEM_RESTRICT dispz,
                                                                            scalar_t *const SFEM_RESTRICT       v) {
    scalar_t F[9];
    hex8_F(adjugate, jacobian_determinant, qx, qy, qz, dispx, dispy, dispz, F);

    // mundane ops: 200 divs: 0 sqrts: 0
    // total ops: 200
    const scalar_t x0  = F[0] * Fa_inv[0];
    const scalar_t x1  = F[1] * Fa_inv[3];
    const scalar_t x2  = F[2] * Fa_inv[6];
    const scalar_t x3  = F[0] * Fa_inv[1];
    const scalar_t x4  = F[1] * Fa_inv[4];
    const scalar_t x5  = F[2] * Fa_inv[7];
    const scalar_t x6  = F[0] * Fa_inv[2];
    const scalar_t x7  = F[1] * Fa_inv[5];
    const scalar_t x8  = F[2] * Fa_inv[8];
    const scalar_t x9  = F[3] * Fa_inv[0];
    const scalar_t x10 = F[4] * Fa_inv[3];
    const scalar_t x11 = F[5] * Fa_inv[6];
    const scalar_t x12 = F[3] * Fa_inv[1];
    const scalar_t x13 = F[4] * Fa_inv[4];
    const scalar_t x14 = F[5] * Fa_inv[7];
    const scalar_t x15 = F[3] * Fa_inv[2];
    const scalar_t x16 = F[4] * Fa_inv[5];
    const scalar_t x17 = F[5] * Fa_inv[8];
    const scalar_t x18 = F[6] * Fa_inv[0];
    const scalar_t x19 = F[7] * Fa_inv[3];
    const scalar_t x20 = F[8] * Fa_inv[6];
    const scalar_t x21 = F[6] * Fa_inv[1];
    const scalar_t x22 = F[7] * Fa_inv[4];
    const scalar_t x23 = F[8] * Fa_inv[7];
    const scalar_t x24 = F[6] * Fa_inv[2];
    const scalar_t x25 = F[7] * Fa_inv[5];
    const scalar_t x26 = F[8] * Fa_inv[8];
    const scalar_t x27 = log(x0 * x13 * x26 + x0 * x14 * x25 - x0 * x16 * x23 - x0 * x17 * x22 + x1 * x12 * x26 + x1 * x14 * x24 -
                             x1 * x15 * x23 - x1 * x17 * x21 + x10 * x21 * x8 + x10 * x23 * x6 - x10 * x24 * x5 - x10 * x26 * x3 +
                             x11 * x21 * x7 + x11 * x22 * x6 - x11 * x24 * x4 - x11 * x25 * x3 - x12 * x19 * x8 + x12 * x2 * x25 -
                             x12 * x20 * x7 - x13 * x18 * x8 + x13 * x2 * x24 - x13 * x20 * x6 - x14 * x18 * x7 - x14 * x19 * x6 +
                             x15 * x19 * x5 - x15 * x2 * x22 + x15 * x20 * x4 + x16 * x18 * x5 - x16 * x2 * x21 + x16 * x20 * x3 +
                             x17 * x18 * x4 + x17 * x19 * x3 + x22 * x8 * x9 + x23 * x7 * x9 - x25 * x5 * x9 - x26 * x4 * x9);
    v[0] += Ja * jacobian_determinant * qw *
            ((1.0 / 2.0) * lmbda * POW2(x27) - mu * x27 +
             (1.0 / 2.0) * mu *
                     (POW2(x0 + x1 + x2) + POW2(x10 + x11 + x9) + POW2(x12 + x13 + x14) + POW2(x15 + x16 + x17) +
                      POW2(x18 + x19 + x20) + POW2(x21 + x22 + x23) + POW2(x24 + x25 + x26) + POW2(x3 + x4 + x5) +
                      POW2(x6 + x7 + x8) - 3));
}

static SFEM_INLINE void hex8_neohookean_ogden_active_strain_objective_integral(const scalar_t *const SFEM_RESTRICT lx,
                                                                               const scalar_t *const SFEM_RESTRICT ly,
                                                                               const scalar_t *const SFEM_RESTRICT lz,
                                                                               const int                           nqp,
                                                                               const scalar_t *const SFEM_RESTRICT qx,
                                                                               const scalar_t *const SFEM_RESTRICT qw,
                                                                               const scalar_t                      mu,
                                                                               const scalar_t                      lmbda,
                                                                               const scalar_t *const SFEM_RESTRICT Fa_inv,
                                                                               const scalar_t                      Ja,
                                                                               const scalar_t *const SFEM_RESTRICT dispx,
                                                                               const scalar_t *const SFEM_RESTRICT dispy,
                                                                               const scalar_t *const SFEM_RESTRICT dispz,
                                                                               scalar_t *const SFEM_RESTRICT       v) {
    scalar_t jacobian_adjugate[9];
    scalar_t jacobian_determinant;

    for (int kz = 0; kz < nqp; kz++) {
        for (int ky = 0; ky < nqp; ky++) {
            for (int kx = 0; kx < nqp; kx++) {
                hex8_adjugate_and_det(lx, ly, lz, qx[kx], qx[ky], qx[kz], jacobian_adjugate, &jacobian_determinant);
                hex8_neohookean_ogden_active_strain_objective_at_qp(jacobian_adjugate,
                                                                    jacobian_determinant,
                                                                    qx[kx],
                                                                    qx[ky],
                                                                    qx[kz],
                                                                    qw[kx] * qw[ky] * qw[kz],
                                                                    mu,
                                                                    lmbda,
                                                                    Fa_inv,
                                                                    Ja,
                                                                    dispx,
                                                                    dispy,
                                                                    dispz,
                                                                    v);
            }
        }
    }
}

static SFEM_INLINE void hex8_neohookean_ogden_active_strain_objective_steps_integral(const scalar_t *const SFEM_RESTRICT lx,
                                                                                     const scalar_t *const SFEM_RESTRICT ly,
                                                                                     const scalar_t *const SFEM_RESTRICT lz,
                                                                                     const int                           nqp,
                                                                                     const scalar_t *const SFEM_RESTRICT qx,
                                                                                     const scalar_t *const SFEM_RESTRICT qw,
                                                                                     const scalar_t                      mu,
                                                                                     const scalar_t                      lmbda,
                                                                                     const scalar_t *const SFEM_RESTRICT Fa_inv,
                                                                                     const scalar_t                      Ja,
                                                                                     const scalar_t *const SFEM_RESTRICT dispx,
                                                                                     const scalar_t *const SFEM_RESTRICT dispy,
                                                                                     const scalar_t *const SFEM_RESTRICT dispz,
                                                                                     const scalar_t *const SFEM_RESTRICT incx,
                                                                                     const scalar_t *const SFEM_RESTRICT incy,
                                                                                     const scalar_t *const SFEM_RESTRICT incz,
                                                                                     const int                           nsteps,
                                                                                     const scalar_t *const SFEM_RESTRICT steps,
                                                                                     scalar_t *const SFEM_RESTRICT       v) {
    scalar_t ux[8];
    scalar_t uy[8];
    scalar_t uz[8];

    for (int i = 0; i < nsteps; i++) {
        for (int j = 0; j < 8; j++) {
            ux[j] = dispx[j] + incx[j] * steps[i];
            uy[j] = dispy[j] + incy[j] * steps[i];
            uz[j] = dispz[j] + incz[j] * steps[i];
        }

        hex8_neohookean_ogden_active_strain_objective_integral(lx, ly, lz, nqp, qx, qw, mu, lmbda, Fa_inv, Ja, ux, uy, uz, &v[i]);
    }
}

static SFEM_INLINE void hex8_neohookean_ogden_active_strain_grad(const scalar_t *const SFEM_RESTRICT adjugate,
                                                                 const scalar_t                      jacobian_determinant,
                                                                 const scalar_t                      qx,
                                                                 const scalar_t                      qy,
                                                                 const scalar_t                      qz,
                                                                 const scalar_t                      qw,
                                                                 const scalar_t                      mu,
                                                                 const scalar_t                      lmbda,
                                                                 const scalar_t *const SFEM_RESTRICT Fa_inv,
                                                                 const scalar_t                      Ja,
                                                                 const scalar_t *const SFEM_RESTRICT dispx,
                                                                 const scalar_t *const SFEM_RESTRICT dispy,
                                                                 const scalar_t *const SFEM_RESTRICT dispz,
                                                                 scalar_t *const SFEM_RESTRICT       gx,
                                                                 scalar_t *const SFEM_RESTRICT       gy,
                                                                 scalar_t *const SFEM_RESTRICT       gz) {
    scalar_t F[9];
    {
        // mundane ops: 267 divs: 1 sqrts: 0
        // total ops: 275
        const scalar_t x0 = 1.0 / jacobian_determinant;
        const scalar_t x1 = qy * qz;
        const scalar_t x2 = 1 - qz;
        const scalar_t x3 = qy * x2;
        const scalar_t x4 = 1 - qy;
        const scalar_t x5 = qz * x4;
        const scalar_t x6 = x2 * x4;
        const scalar_t x7 = dispx[0] * x6 - dispx[1] * x6 - dispx[2] * x3 + dispx[3] * x3 + dispx[4] * x5 - dispx[5] * x5 -
                            dispx[6] * x1 + dispx[7] * x1;
        const scalar_t x8  = qx * qz;
        const scalar_t x9  = qx * x2;
        const scalar_t x10 = 1 - qx;
        const scalar_t x11 = qz * x10;
        const scalar_t x12 = x10 * x2;
        const scalar_t x13 = dispx[0] * x12 + dispx[1] * x9 - dispx[2] * x9 - dispx[3] * x12 + dispx[4] * x11 + dispx[5] * x8 -
                             dispx[6] * x8 - dispx[7] * x11;
        const scalar_t x14 = qx * qy;
        const scalar_t x15 = qx * x4;
        const scalar_t x16 = qy * x10;
        const scalar_t x17 = x10 * x4;
        const scalar_t x18 = dispx[0] * x17 + dispx[1] * x15 + dispx[2] * x14 + dispx[3] * x16 - dispx[4] * x17 - dispx[5] * x15 -
                             dispx[6] * x14 - dispx[7] * x16;
        const scalar_t x19 = dispy[0] * x6 - dispy[1] * x6 - dispy[2] * x3 + dispy[3] * x3 + dispy[4] * x5 - dispy[5] * x5 -
                             dispy[6] * x1 + dispy[7] * x1;
        const scalar_t x20 = dispy[0] * x12 + dispy[1] * x9 - dispy[2] * x9 - dispy[3] * x12 + dispy[4] * x11 + dispy[5] * x8 -
                             dispy[6] * x8 - dispy[7] * x11;
        const scalar_t x21 = dispy[0] * x17 + dispy[1] * x15 + dispy[2] * x14 + dispy[3] * x16 - dispy[4] * x17 - dispy[5] * x15 -
                             dispy[6] * x14 - dispy[7] * x16;
        const scalar_t x22 = dispz[0] * x6 - dispz[1] * x6 - dispz[2] * x3 + dispz[3] * x3 + dispz[4] * x5 - dispz[5] * x5 -
                             dispz[6] * x1 + dispz[7] * x1;
        const scalar_t x23 = dispz[0] * x12 + dispz[1] * x9 - dispz[2] * x9 - dispz[3] * x12 + dispz[4] * x11 + dispz[5] * x8 -
                             dispz[6] * x8 - dispz[7] * x11;
        const scalar_t x24 = dispz[0] * x17 + dispz[1] * x15 + dispz[2] * x14 + dispz[3] * x16 - dispz[4] * x17 - dispz[5] * x15 -
                             dispz[6] * x14 - dispz[7] * x16;
        F[0] = -adjugate[0] * x0 * x7 - adjugate[3] * x0 * x13 - adjugate[6] * x0 * x18 + 1;
        F[1] = -x0 * (adjugate[1] * x7 + adjugate[4] * x13 + adjugate[7] * x18);
        F[2] = -x0 * (adjugate[2] * x7 + adjugate[5] * x13 + adjugate[8] * x18);
        F[3] = -x0 * (adjugate[0] * x19 + adjugate[3] * x20 + adjugate[6] * x21);
        F[4] = -adjugate[1] * x0 * x19 - adjugate[4] * x0 * x20 - adjugate[7] * x0 * x21 + 1;
        F[5] = -x0 * (adjugate[2] * x19 + adjugate[5] * x20 + adjugate[8] * x21);
        F[6] = -x0 * (adjugate[0] * x22 + adjugate[3] * x23 + adjugate[6] * x24);
        F[7] = -x0 * (adjugate[1] * x22 + adjugate[4] * x23 + adjugate[7] * x24);
        F[8] = -adjugate[2] * x0 * x22 - adjugate[5] * x0 * x23 - adjugate[8] * x0 * x24 + 1;
    }

    // mundane ops: 756 divs: 1 sqrts: 0
    // total ops: 764
    const scalar_t x0  = qx - 1;
    const scalar_t x1  = qy - 1;
    const scalar_t x2  = F[0] * Fa_inv[0];
    const scalar_t x3  = F[1] * Fa_inv[3];
    const scalar_t x4  = F[2] * Fa_inv[6];
    const scalar_t x5  = x2 + x3 + x4;
    const scalar_t x6  = F[0] * Fa_inv[1];
    const scalar_t x7  = F[1] * Fa_inv[4];
    const scalar_t x8  = F[2] * Fa_inv[7];
    const scalar_t x9  = x6 + x7 + x8;
    const scalar_t x10 = F[0] * Fa_inv[2];
    const scalar_t x11 = F[1] * Fa_inv[5];
    const scalar_t x12 = F[2] * Fa_inv[8];
    const scalar_t x13 = x10 + x11 + x12;
    const scalar_t x14 = F[4] * Fa_inv[4];
    const scalar_t x15 = F[8] * Fa_inv[8];
    const scalar_t x16 = Fa_inv[0] * x15;
    const scalar_t x17 = F[4] * Fa_inv[5];
    const scalar_t x18 = F[8] * Fa_inv[6];
    const scalar_t x19 = Fa_inv[1] * x18;
    const scalar_t x20 = F[4] * Fa_inv[3];
    const scalar_t x21 = F[8] * Fa_inv[7];
    const scalar_t x22 = Fa_inv[2] * x21;
    const scalar_t x23 = F[5] * Fa_inv[7];
    const scalar_t x24 = F[7] * Fa_inv[5];
    const scalar_t x25 = Fa_inv[0] * x24;
    const scalar_t x26 = F[5] * Fa_inv[8];
    const scalar_t x27 = F[7] * Fa_inv[3];
    const scalar_t x28 = Fa_inv[1] * x27;
    const scalar_t x29 = F[5] * Fa_inv[6];
    const scalar_t x30 = F[7] * Fa_inv[4];
    const scalar_t x31 = Fa_inv[2] * x30;
    const scalar_t x32 = Fa_inv[0] * x21;
    const scalar_t x33 = Fa_inv[1] * x15;
    const scalar_t x34 = Fa_inv[2] * x18;
    const scalar_t x35 = Fa_inv[0] * x30;
    const scalar_t x36 = Fa_inv[1] * x24;
    const scalar_t x37 = Fa_inv[2] * x27;
    const scalar_t x38 = x14 * x16 - x14 * x34 + x17 * x19 - x17 * x32 + x20 * x22 - x20 * x33 + x23 * x25 - x23 * x37 +
                         x26 * x28 - x26 * x35 + x29 * x31 - x29 * x36;
    const scalar_t x39 = x14 * x2;
    const scalar_t x40 = x17 * x6;
    const scalar_t x41 = x10 * x20;
    const scalar_t x42 = x2 * x23;
    const scalar_t x43 = x26 * x6;
    const scalar_t x44 = x10 * x29;
    const scalar_t x45 = F[3] * Fa_inv[0];
    const scalar_t x46 = x11 * x45;
    const scalar_t x47 = F[3] * Fa_inv[1];
    const scalar_t x48 = x3 * x47;
    const scalar_t x49 = F[3] * Fa_inv[2];
    const scalar_t x50 = x49 * x7;
    const scalar_t x51 = F[6] * Fa_inv[0];
    const scalar_t x52 = x26 * x7;
    const scalar_t x53 = F[6] * Fa_inv[1];
    const scalar_t x54 = x11 * x29;
    const scalar_t x55 = F[6] * Fa_inv[2];
    const scalar_t x56 = x23 * x3;
    const scalar_t x57 = x12 * x45;
    const scalar_t x58 = x4 * x47;
    const scalar_t x59 = x49 * x8;
    const scalar_t x60 = x17 * x8;
    const scalar_t x61 = x12 * x20;
    const scalar_t x62 = x14 * x4;
    const scalar_t x63 = x17 * x2;
    const scalar_t x64 = x20 * x6;
    const scalar_t x65 = x10 * x14;
    const scalar_t x66 = x2 * x26;
    const scalar_t x67 = x29 * x6;
    const scalar_t x68 = x10 * x23;
    const scalar_t x69 = x45 * x7;
    const scalar_t x70 = x11 * x47;
    const scalar_t x71 = x3 * x49;
    const scalar_t x72 = x11 * x23;
    const scalar_t x73 = x26 * x3;
    const scalar_t x74 = x29 * x7;
    const scalar_t x75 = x45 * x8;
    const scalar_t x76 = x12 * x47;
    const scalar_t x77 = x4 * x49;
    const scalar_t x78 = x12 * x14;
    const scalar_t x79 = x17 * x4;
    const scalar_t x80 = x20 * x8;
    const scalar_t x81 = x15 * x39 + x15 * x48 - x15 * x64 - x15 * x69 + x18 * x40 + x18 * x50 - x18 * x65 - x18 * x70 +
                         x21 * x41 + x21 * x46 - x21 * x63 - x21 * x71 + x24 * x42 + x24 * x58 - x24 * x67 - x24 * x75 +
                         x27 * x43 + x27 * x59 - x27 * x68 - x27 * x76 + x30 * x44 + x30 * x57 - x30 * x66 - x30 * x77 +
                         x51 * x52 + x51 * x60 - x51 * x72 - x51 * x78 + x53 * x54 + x53 * x61 - x53 * x73 - x53 * x79 +
                         x55 * x56 + x55 * x62 - x55 * x74 - x55 * x80;
    const scalar_t x82 = 1.0 / x81;
    const scalar_t x83 = mu * x82;
    const scalar_t x84 = lmbda * x82 * log(x81);
    const scalar_t x85 = mu * (Fa_inv[0] * x5 + Fa_inv[1] * x9 + Fa_inv[2] * x13) - x38 * x83 + x38 * x84;
    const scalar_t x86 = Fa_inv[4] * x15;
    const scalar_t x87 = Fa_inv[5] * x18;
    const scalar_t x88 = Fa_inv[3] * x21;
    const scalar_t x89 = Fa_inv[5] * x51;
    const scalar_t x90 = Fa_inv[3] * x53;
    const scalar_t x91 = Fa_inv[4] * x55;
    const scalar_t x92 = Fa_inv[5] * x21;
    const scalar_t x93 = Fa_inv[3] * x15;
    const scalar_t x94 = Fa_inv[4] * x18;
    const scalar_t x95 = Fa_inv[4] * x51;
    const scalar_t x96 = Fa_inv[5] * x53;
    const scalar_t x97 = Fa_inv[3] * x55;
    const scalar_t x98 = x23 * x89 - x23 * x97 + x26 * x90 - x26 * x95 + x29 * x91 - x29 * x96 + x45 * x86 - x45 * x92 +
                         x47 * x87 - x47 * x93 + x49 * x88 - x49 * x94;
    const scalar_t x99  = mu * (Fa_inv[3] * x5 + Fa_inv[4] * x9 + Fa_inv[5] * x13) + x83 * x98 - x84 * x98;
    const scalar_t x100 = Fa_inv[8] * x30;
    const scalar_t x101 = Fa_inv[6] * x24;
    const scalar_t x102 = Fa_inv[7] * x27;
    const scalar_t x103 = Fa_inv[7] * x51;
    const scalar_t x104 = Fa_inv[8] * x53;
    const scalar_t x105 = Fa_inv[6] * x55;
    const scalar_t x106 = Fa_inv[7] * x24;
    const scalar_t x107 = Fa_inv[8] * x27;
    const scalar_t x108 = Fa_inv[6] * x30;
    const scalar_t x109 = Fa_inv[8] * x51;
    const scalar_t x110 = Fa_inv[6] * x53;
    const scalar_t x111 = Fa_inv[7] * x55;
    const scalar_t x112 = x100 * x45 + x101 * x47 + x102 * x49 + x103 * x17 + x104 * x20 + x105 * x14 - x106 * x45 - x107 * x47 -
                          x108 * x49 - x109 * x14 - x110 * x17 - x111 * x20;
    const scalar_t x113 = mu * (Fa_inv[6] * x5 + Fa_inv[7] * x9 + Fa_inv[8] * x13) - x112 * x83 + x112 * x84;
    const scalar_t x114 = adjugate[6] * x85 + adjugate[7] * x99 + adjugate[8] * x113;
    const scalar_t x115 = x1 * x114;
    const scalar_t x116 = x0 * x115;
    const scalar_t x117 = qz - 1;
    const scalar_t x118 = adjugate[3] * x85 + adjugate[4] * x99 + adjugate[5] * x113;
    const scalar_t x119 = x117 * x118;
    const scalar_t x120 = x0 * x119;
    const scalar_t x121 = adjugate[0] * x85 + adjugate[1] * x99 + adjugate[2] * x113;
    const scalar_t x122 = x117 * x121;
    const scalar_t x123 = x1 * x122;
    const scalar_t x124 = Ja * qw;
    const scalar_t x125 = qx * x115;
    const scalar_t x126 = qx * x119;
    const scalar_t x127 = qy * x114;
    const scalar_t x128 = qx * x127;
    const scalar_t x129 = qy * x122;
    const scalar_t x130 = x0 * x127;
    const scalar_t x131 = qz * x118;
    const scalar_t x132 = x0 * x131;
    const scalar_t x133 = qz * x121;
    const scalar_t x134 = x1 * x133;
    const scalar_t x135 = qx * x131;
    const scalar_t x136 = qy * x133;
    const scalar_t x137 = x20 + x29 + x45;
    const scalar_t x138 = x14 + x23 + x47;
    const scalar_t x139 = x17 + x26 + x49;
    const scalar_t x140 = x11 * x19 - x11 * x32 + x12 * x28 - x12 * x35 + x16 * x7 + x22 * x3 + x25 * x8 - x3 * x33 + x31 * x4 -
                          x34 * x7 - x36 * x4 - x37 * x8;
    const scalar_t x141 = mu * (Fa_inv[0] * x137 + Fa_inv[1] * x138 + Fa_inv[2] * x139) + x140 * x83 - x140 * x84;
    const scalar_t x142 = x10 * x88 - x10 * x94 + x12 * x90 - x12 * x95 + x2 * x86 - x2 * x92 + x4 * x91 - x4 * x96 + x6 * x87 -
                          x6 * x93 + x8 * x89 - x8 * x97;
    const scalar_t x143 = mu * (Fa_inv[3] * x137 + Fa_inv[4] * x138 + Fa_inv[5] * x139) - x142 * x83 + x142 * x84;
    const scalar_t x144 = x10 * x102 - x10 * x108 + x100 * x2 + x101 * x6 + x103 * x11 + x104 * x3 + x105 * x7 - x106 * x2 -
                          x107 * x6 - x109 * x7 - x11 * x110 - x111 * x3;
    const scalar_t x145 = mu * (Fa_inv[6] * x137 + Fa_inv[7] * x138 + Fa_inv[8] * x139) + x144 * x83 - x144 * x84;
    const scalar_t x146 = adjugate[6] * x141 + adjugate[7] * x143 + adjugate[8] * x145;
    const scalar_t x147 = x1 * x146;
    const scalar_t x148 = x0 * x147;
    const scalar_t x149 = adjugate[3] * x141 + adjugate[4] * x143 + adjugate[5] * x145;
    const scalar_t x150 = x117 * x149;
    const scalar_t x151 = x0 * x150;
    const scalar_t x152 = adjugate[0] * x141 + adjugate[1] * x143 + adjugate[2] * x145;
    const scalar_t x153 = x117 * x152;
    const scalar_t x154 = x1 * x153;
    const scalar_t x155 = qx * x147;
    const scalar_t x156 = qx * x150;
    const scalar_t x157 = qy * x146;
    const scalar_t x158 = qx * x157;
    const scalar_t x159 = qy * x153;
    const scalar_t x160 = x0 * x157;
    const scalar_t x161 = qz * x149;
    const scalar_t x162 = x0 * x161;
    const scalar_t x163 = qz * x152;
    const scalar_t x164 = x1 * x163;
    const scalar_t x165 = qx * x161;
    const scalar_t x166 = qy * x163;
    const scalar_t x167 = x18 + x27 + x51;
    const scalar_t x168 = x21 + x30 + x53;
    const scalar_t x169 = x15 + x24 + x55;
    const scalar_t x170 = Fa_inv[0] * x52 + Fa_inv[0] * x60 - Fa_inv[0] * x72 - Fa_inv[0] * x78 + Fa_inv[1] * x54 +
                          Fa_inv[1] * x61 - Fa_inv[1] * x73 - Fa_inv[1] * x79 + Fa_inv[2] * x56 + Fa_inv[2] * x62 -
                          Fa_inv[2] * x74 - Fa_inv[2] * x80;
    const scalar_t x171 = mu * (Fa_inv[0] * x167 + Fa_inv[1] * x168 + Fa_inv[2] * x169) - x170 * x83 + x170 * x84;
    const scalar_t x172 = -Fa_inv[3] * x43 - Fa_inv[3] * x59 + Fa_inv[3] * x68 + Fa_inv[3] * x76 - Fa_inv[4] * x44 -
                          Fa_inv[4] * x57 + Fa_inv[4] * x66 + Fa_inv[4] * x77 - Fa_inv[5] * x42 - Fa_inv[5] * x58 +
                          Fa_inv[5] * x67 + Fa_inv[5] * x75;
    const scalar_t x173 = mu * (Fa_inv[3] * x167 + Fa_inv[4] * x168 + Fa_inv[5] * x169) + x172 * x83 - x172 * x84;
    const scalar_t x174 = Fa_inv[6] * x40 + Fa_inv[6] * x50 - Fa_inv[6] * x65 - Fa_inv[6] * x70 + Fa_inv[7] * x41 +
                          Fa_inv[7] * x46 - Fa_inv[7] * x63 - Fa_inv[7] * x71 + Fa_inv[8] * x39 + Fa_inv[8] * x48 -
                          Fa_inv[8] * x64 - Fa_inv[8] * x69;
    const scalar_t x175 = mu * (Fa_inv[6] * x167 + Fa_inv[7] * x168 + Fa_inv[8] * x169) - x174 * x83 + x174 * x84;
    const scalar_t x176 = adjugate[6] * x171 + adjugate[7] * x173 + adjugate[8] * x175;
    const scalar_t x177 = x1 * x176;
    const scalar_t x178 = x0 * x177;
    const scalar_t x179 = adjugate[3] * x171 + adjugate[4] * x173 + adjugate[5] * x175;
    const scalar_t x180 = x117 * x179;
    const scalar_t x181 = x0 * x180;
    const scalar_t x182 = adjugate[0] * x171 + adjugate[1] * x173 + adjugate[2] * x175;
    const scalar_t x183 = x117 * x182;
    const scalar_t x184 = x1 * x183;
    const scalar_t x185 = qx * x177;
    const scalar_t x186 = qx * x180;
    const scalar_t x187 = qy * x176;
    const scalar_t x188 = qx * x187;
    const scalar_t x189 = qy * x183;
    const scalar_t x190 = x0 * x187;
    const scalar_t x191 = qz * x179;
    const scalar_t x192 = x0 * x191;
    const scalar_t x193 = qz * x182;
    const scalar_t x194 = x1 * x193;
    const scalar_t x195 = qx * x191;
    const scalar_t x196 = qy * x193;
    gx[0] += -x124 * (x116 + x120 + x123);
    gx[1] += x124 * (x123 + x125 + x126);
    gx[2] += -x124 * (x126 + x128 + x129);
    gx[3] += x124 * (x120 + x129 + x130);
    gx[4] += x124 * (x116 + x132 + x134);
    gx[5] += -x124 * (x125 + x134 + x135);
    gx[6] += x124 * (x128 + x135 + x136);
    gx[7] += -x124 * (x130 + x132 + x136);
    gy[0] += -x124 * (x148 + x151 + x154);
    gy[1] += x124 * (x154 + x155 + x156);
    gy[2] += -x124 * (x156 + x158 + x159);
    gy[3] += x124 * (x151 + x159 + x160);
    gy[4] += x124 * (x148 + x162 + x164);
    gy[5] += -x124 * (x155 + x164 + x165);
    gy[6] += x124 * (x158 + x165 + x166);
    gy[7] += -x124 * (x160 + x162 + x166);
    gz[0] += -x124 * (x178 + x181 + x184);
    gz[1] += x124 * (x184 + x185 + x186);
    gz[2] += -x124 * (x186 + x188 + x189);
    gz[3] += x124 * (x181 + x189 + x190);
    gz[4] += x124 * (x178 + x192 + x194);
    gz[5] += -x124 * (x185 + x194 + x195);
    gz[6] += x124 * (x188 + x195 + x196);
    gz[7] += -x124 * (x190 + x192 + x196);
}
static SFEM_INLINE void hex8_neohookean_ogden_active_strain_hessian(const scalar_t *const SFEM_RESTRICT adjugate,
                                                                    const scalar_t                      jacobian_determinant,
                                                                    const scalar_t                      qx,
                                                                    const scalar_t                      qy,
                                                                    const scalar_t                      qz,
                                                                    const scalar_t                      qw,
                                                                    const scalar_t                      mu,
                                                                    const scalar_t                      lmbda,
                                                                    const scalar_t *const SFEM_RESTRICT Fa_inv,
                                                                    const scalar_t                      Ja,
                                                                    const scalar_t *const SFEM_RESTRICT dispx,
                                                                    const scalar_t *const SFEM_RESTRICT dispy,
                                                                    const scalar_t *const SFEM_RESTRICT dispz,
                                                                    scalar_t *const SFEM_RESTRICT       H) {
    scalar_t F[9];
    {
        // mundane ops: 267 divs: 1 sqrts: 0
        // total ops: 275
        const scalar_t x0 = 1.0 / jacobian_determinant;
        const scalar_t x1 = qy * qz;
        const scalar_t x2 = 1 - qz;
        const scalar_t x3 = qy * x2;
        const scalar_t x4 = 1 - qy;
        const scalar_t x5 = qz * x4;
        const scalar_t x6 = x2 * x4;
        const scalar_t x7 = dispx[0] * x6 - dispx[1] * x6 - dispx[2] * x3 + dispx[3] * x3 + dispx[4] * x5 - dispx[5] * x5 -
                            dispx[6] * x1 + dispx[7] * x1;
        const scalar_t x8  = qx * qz;
        const scalar_t x9  = qx * x2;
        const scalar_t x10 = 1 - qx;
        const scalar_t x11 = qz * x10;
        const scalar_t x12 = x10 * x2;
        const scalar_t x13 = dispx[0] * x12 + dispx[1] * x9 - dispx[2] * x9 - dispx[3] * x12 + dispx[4] * x11 + dispx[5] * x8 -
                             dispx[6] * x8 - dispx[7] * x11;
        const scalar_t x14 = qx * qy;
        const scalar_t x15 = qx * x4;
        const scalar_t x16 = qy * x10;
        const scalar_t x17 = x10 * x4;
        const scalar_t x18 = dispx[0] * x17 + dispx[1] * x15 + dispx[2] * x14 + dispx[3] * x16 - dispx[4] * x17 - dispx[5] * x15 -
                             dispx[6] * x14 - dispx[7] * x16;
        const scalar_t x19 = dispy[0] * x6 - dispy[1] * x6 - dispy[2] * x3 + dispy[3] * x3 + dispy[4] * x5 - dispy[5] * x5 -
                             dispy[6] * x1 + dispy[7] * x1;
        const scalar_t x20 = dispy[0] * x12 + dispy[1] * x9 - dispy[2] * x9 - dispy[3] * x12 + dispy[4] * x11 + dispy[5] * x8 -
                             dispy[6] * x8 - dispy[7] * x11;
        const scalar_t x21 = dispy[0] * x17 + dispy[1] * x15 + dispy[2] * x14 + dispy[3] * x16 - dispy[4] * x17 - dispy[5] * x15 -
                             dispy[6] * x14 - dispy[7] * x16;
        const scalar_t x22 = dispz[0] * x6 - dispz[1] * x6 - dispz[2] * x3 + dispz[3] * x3 + dispz[4] * x5 - dispz[5] * x5 -
                             dispz[6] * x1 + dispz[7] * x1;
        const scalar_t x23 = dispz[0] * x12 + dispz[1] * x9 - dispz[2] * x9 - dispz[3] * x12 + dispz[4] * x11 + dispz[5] * x8 -
                             dispz[6] * x8 - dispz[7] * x11;
        const scalar_t x24 = dispz[0] * x17 + dispz[1] * x15 + dispz[2] * x14 + dispz[3] * x16 - dispz[4] * x17 - dispz[5] * x15 -
                             dispz[6] * x14 - dispz[7] * x16;
        F[0] = -adjugate[0] * x0 * x7 - adjugate[3] * x0 * x13 - adjugate[6] * x0 * x18 + 1;
        F[1] = -x0 * (adjugate[1] * x7 + adjugate[4] * x13 + adjugate[7] * x18);
        F[2] = -x0 * (adjugate[2] * x7 + adjugate[5] * x13 + adjugate[8] * x18);
        F[3] = -x0 * (adjugate[0] * x19 + adjugate[3] * x20 + adjugate[6] * x21);
        F[4] = -adjugate[1] * x0 * x19 - adjugate[4] * x0 * x20 - adjugate[7] * x0 * x21 + 1;
        F[5] = -x0 * (adjugate[2] * x19 + adjugate[5] * x20 + adjugate[8] * x21);
        F[6] = -x0 * (adjugate[0] * x22 + adjugate[3] * x23 + adjugate[6] * x24);
        F[7] = -x0 * (adjugate[1] * x22 + adjugate[4] * x23 + adjugate[7] * x24);
        F[8] = -adjugate[2] * x0 * x22 - adjugate[5] * x0 * x23 - adjugate[8] * x0 * x24 + 1;
    }

    scalar_t S_lin[81];
    {
        // mundane ops: 865 divs: 1 sqrts: 0
        // total ops: 873
        const scalar_t x0  = mu * (POW2(Fa_inv[0]) + POW2(Fa_inv[1]) + POW2(Fa_inv[2]));
        const scalar_t x1  = Fa_inv[0] * Fa_inv[4] * Fa_inv[8];
        const scalar_t x2  = F[4] * F[8];
        const scalar_t x3  = x1 * x2;
        const scalar_t x4  = Fa_inv[1] * Fa_inv[5] * Fa_inv[6];
        const scalar_t x5  = x2 * x4;
        const scalar_t x6  = Fa_inv[2] * Fa_inv[3] * Fa_inv[7];
        const scalar_t x7  = x2 * x6;
        const scalar_t x8  = Fa_inv[0] * Fa_inv[5] * Fa_inv[7];
        const scalar_t x9  = F[5] * F[7];
        const scalar_t x10 = x8 * x9;
        const scalar_t x11 = Fa_inv[1] * Fa_inv[3] * Fa_inv[8];
        const scalar_t x12 = x11 * x9;
        const scalar_t x13 = Fa_inv[2] * Fa_inv[4] * Fa_inv[6];
        const scalar_t x14 = x13 * x9;
        const scalar_t x15 = x2 * x8;
        const scalar_t x16 = x11 * x2;
        const scalar_t x17 = x13 * x2;
        const scalar_t x18 = x1 * x9;
        const scalar_t x19 = x4 * x9;
        const scalar_t x20 = x6 * x9;
        const scalar_t x21 = x10 + x12 + x14 - x15 - x16 - x17 - x18 - x19 - x20 + x3 + x5 + x7;
        const scalar_t x22 = F[3] * F[8];
        const scalar_t x23 = x22 * x8;
        const scalar_t x24 = x11 * x22;
        const scalar_t x25 = x13 * x22;
        const scalar_t x26 = F[5] * F[6];
        const scalar_t x27 = x1 * x26;
        const scalar_t x28 = x26 * x4;
        const scalar_t x29 = x26 * x6;
        const scalar_t x30 = F[3] * F[7];
        const scalar_t x31 = x1 * x30;
        const scalar_t x32 = x30 * x4;
        const scalar_t x33 = x30 * x6;
        const scalar_t x34 = F[4] * F[6];
        const scalar_t x35 = x34 * x8;
        const scalar_t x36 = x11 * x34;
        const scalar_t x37 = x13 * x34;
        const scalar_t x38 = x1 * x22;
        const scalar_t x39 = x22 * x4;
        const scalar_t x40 = x22 * x6;
        const scalar_t x41 = x26 * x8;
        const scalar_t x42 = x11 * x26;
        const scalar_t x43 = x13 * x26;
        const scalar_t x44 = x30 * x8;
        const scalar_t x45 = x11 * x30;
        const scalar_t x46 = x13 * x30;
        const scalar_t x47 = x1 * x34;
        const scalar_t x48 = x34 * x4;
        const scalar_t x49 = x34 * x6;
        const scalar_t x50 = F[0] * x10 + F[0] * x12 + F[0] * x14 - F[0] * x15 - F[0] * x16 - F[0] * x17 - F[0] * x18 -
                             F[0] * x19 - F[0] * x20 + F[0] * x3 + F[0] * x5 + F[0] * x7 + F[1] * x23 + F[1] * x24 + F[1] * x25 +
                             F[1] * x27 + F[1] * x28 + F[1] * x29 - F[1] * x38 - F[1] * x39 - F[1] * x40 - F[1] * x41 -
                             F[1] * x42 - F[1] * x43 + F[2] * x31 + F[2] * x32 + F[2] * x33 + F[2] * x35 + F[2] * x36 +
                             F[2] * x37 - F[2] * x44 - F[2] * x45 - F[2] * x46 - F[2] * x47 - F[2] * x48 - F[2] * x49;
        const scalar_t x51 = (1 / POW2(x50));
        const scalar_t x52 = POW2(x21) * x51;
        const scalar_t x53 = lmbda * log(x50);
        const scalar_t x54 = mu * (Fa_inv[0] * Fa_inv[3] + Fa_inv[1] * Fa_inv[4] + Fa_inv[2] * Fa_inv[5]);
        const scalar_t x55 = x21 * x51;
        const scalar_t x56 = -x23 - x24 - x25 - x27 - x28 - x29 + x38 + x39 + x40 + x41 + x42 + x43;
        const scalar_t x57 = lmbda * x56;
        const scalar_t x58 = mu * x55;
        const scalar_t x59 = x53 * x55;
        const scalar_t x60 = Ja * (x54 - x55 * x57 - x56 * x58 + x56 * x59);
        const scalar_t x61 = mu * (Fa_inv[0] * Fa_inv[6] + Fa_inv[1] * Fa_inv[7] + Fa_inv[2] * Fa_inv[8]);
        const scalar_t x62 = x31 + x32 + x33 + x35 + x36 + x37 - x44 - x45 - x46 - x47 - x48 - x49;
        const scalar_t x63 = lmbda * x62;
        const scalar_t x64 = Ja * (x55 * x63 + x58 * x62 - x59 * x62 + x61);
        const scalar_t x65 = F[1] * F[8];
        const scalar_t x66 = F[2] * F[7];
        const scalar_t x67 = x1 * x65 - x1 * x66 - x11 * x65 + x11 * x66 - x13 * x65 + x13 * x66 + x4 * x65 - x4 * x66 +
                             x6 * x65 - x6 * x66 - x65 * x8 + x66 * x8;
        const scalar_t x68 = Ja * (lmbda + mu - x53);
        const scalar_t x69 = x55 * x68;
        const scalar_t x70 = -x67 * x69;
        const scalar_t x71 = x1 - x11 - x13 + x4 + x6 - x8;
        const scalar_t x72 = mu * x71;
        const scalar_t x73 = F[8] * x72;
        const scalar_t x74 = x53 * x71;
        const scalar_t x75 = F[8] * x74;
        const scalar_t x76 = 1.0 / x50;
        const scalar_t x77 = x21 * x76;
        const scalar_t x78 = F[0] * F[8];
        const scalar_t x79 = F[2] * F[6];
        const scalar_t x80 = x1 * x78 - x1 * x79 - x11 * x78 + x11 * x79 - x13 * x78 + x13 * x79 + x4 * x78 - x4 * x79 +
                             x6 * x78 - x6 * x79 - x78 * x8 + x79 * x8;
        const scalar_t x81 = lmbda * x80;
        const scalar_t x82 = mu * x77;
        const scalar_t x83 = x53 * x77;
        const scalar_t x84 = Ja * x76;
        const scalar_t x85 = x84 * (-x73 + x75 + x77 * x81 + x80 * x82 - x80 * x83);
        const scalar_t x86 = F[7] * x72;
        const scalar_t x87 = F[7] * x74;
        const scalar_t x88 = F[0] * F[7];
        const scalar_t x89 = F[1] * F[6];
        const scalar_t x90 = x1 * x88 - x1 * x89 - x11 * x88 + x11 * x89 - x13 * x88 + x13 * x89 + x4 * x88 - x4 * x89 +
                             x6 * x88 - x6 * x89 - x8 * x88 + x8 * x89;
        const scalar_t x91 = lmbda * x77;
        const scalar_t x92 = -x84 * (x82 * x90 - x83 * x90 - x86 + x87 + x90 * x91);
        const scalar_t x93 = F[1] * F[5];
        const scalar_t x94 = F[2] * F[4];
        const scalar_t x95 = x1 * x93 - x1 * x94 - x11 * x93 + x11 * x94 - x13 * x93 + x13 * x94 + x4 * x93 - x4 * x94 +
                             x6 * x93 - x6 * x94 - x8 * x93 + x8 * x94;
        const scalar_t x96  = x69 * x95;
        const scalar_t x97  = F[5] * x72;
        const scalar_t x98  = F[5] * x74;
        const scalar_t x99  = F[0] * F[5];
        const scalar_t x100 = F[2] * F[3];
        const scalar_t x101 = -x1 * x100 + x1 * x99 + x100 * x11 + x100 * x13 - x100 * x4 - x100 * x6 + x100 * x8 - x11 * x99 -
                              x13 * x99 + x4 * x99 + x6 * x99 - x8 * x99;
        const scalar_t x102 = -x84 * (x101 * x82 - x101 * x83 + x101 * x91 - x97 + x98);
        const scalar_t x103 = F[4] * x72;
        const scalar_t x104 = F[4] * x74;
        const scalar_t x105 = F[0] * F[4];
        const scalar_t x106 = F[1] * F[3];
        const scalar_t x107 = x1 * x105 - x1 * x106 - x105 * x11 - x105 * x13 + x105 * x4 + x105 * x6 - x105 * x8 + x106 * x11 +
                              x106 * x13 - x106 * x4 - x106 * x6 + x106 * x8;
        const scalar_t x108 = x84 * (-x103 + x104 + x107 * x82 - x107 * x83 + x107 * x91);
        const scalar_t x109 = mu * (POW2(Fa_inv[3]) + POW2(Fa_inv[4]) + POW2(Fa_inv[5]));
        const scalar_t x110 = x51 * POW2(x56);
        const scalar_t x111 = mu * (Fa_inv[3] * Fa_inv[6] + Fa_inv[4] * Fa_inv[7] + Fa_inv[5] * Fa_inv[8]);
        const scalar_t x112 = x51 * x62;
        const scalar_t x113 = mu * x56;
        const scalar_t x114 = x53 * x56;
        const scalar_t x115 = Ja * (x111 - x112 * x113 + x112 * x114 - x112 * x57);
        const scalar_t x116 = x67 * x76;
        const scalar_t x117 = x84 * (x113 * x116 - x114 * x116 + x116 * x57 + x73 - x75);
        const scalar_t x118 = x56 * x68;
        const scalar_t x119 = -x118 * x51 * x80;
        const scalar_t x120 = F[6] * x72;
        const scalar_t x121 = F[6] * x74;
        const scalar_t x122 = x76 * x90;
        const scalar_t x123 = x84 * (x113 * x122 - x114 * x122 - x120 + x121 + x122 * x57);
        const scalar_t x124 = x76 * x95;
        const scalar_t x125 = -x84 * (x113 * x124 - x114 * x124 + x124 * x57 + x97 - x98);
        const scalar_t x126 = x101 * x51;
        const scalar_t x127 = x118 * x126;
        const scalar_t x128 = F[3] * x72;
        const scalar_t x129 = F[3] * x74;
        const scalar_t x130 = x107 * x76;
        const scalar_t x131 = -x84 * (x113 * x130 - x114 * x130 - x128 + x129 + x130 * x57);
        const scalar_t x132 = mu * (POW2(Fa_inv[6]) + POW2(Fa_inv[7]) + POW2(Fa_inv[8]));
        const scalar_t x133 = x51 * POW2(x62);
        const scalar_t x134 = mu * x62;
        const scalar_t x135 = x53 * x62;
        const scalar_t x136 = -x84 * (x116 * x134 - x116 * x135 + x116 * x63 + x86 - x87);
        const scalar_t x137 = x76 * x80;
        const scalar_t x138 = x84 * (x120 - x121 + x134 * x137 - x135 * x137 + x137 * x63);
        const scalar_t x139 = x112 * x68;
        const scalar_t x140 = -x139 * x90;
        const scalar_t x141 = x84 * (x103 - x104 + x124 * x134 - x124 * x135 + x124 * x63);
        const scalar_t x142 = x101 * x76;
        const scalar_t x143 = -x84 * (x128 - x129 + x134 * x142 - x135 * x142 + x142 * x63);
        const scalar_t x144 = x107 * x139;
        const scalar_t x145 = x51 * POW2(x67);
        const scalar_t x146 = x51 * x67;
        const scalar_t x147 = mu * x146;
        const scalar_t x148 = x53 * x80;
        const scalar_t x149 = Ja * (x146 * x148 - x146 * x81 - x147 * x80 + x54);
        const scalar_t x150 = x146 * x90;
        const scalar_t x151 = Ja * (lmbda * x150 + x147 * x90 - x150 * x53 + x61);
        const scalar_t x152 = -x146 * x68 * x95;
        const scalar_t x153 = F[2] * x72;
        const scalar_t x154 = F[2] * x74;
        const scalar_t x155 = x101 * x116;
        const scalar_t x156 = x84 * (lmbda * x155 + mu * x155 - x153 + x154 - x155 * x53);
        const scalar_t x157 = F[1] * x72;
        const scalar_t x158 = F[1] * x74;
        const scalar_t x159 = x107 * x116;
        const scalar_t x160 = -x84 * (lmbda * x159 + mu * x159 - x157 + x158 - x159 * x53);
        const scalar_t x161 = x51 * POW2(x80);
        const scalar_t x162 = x51 * x90;
        const scalar_t x163 = mu * x80;
        const scalar_t x164 = Ja * (x111 + x148 * x162 - x162 * x163 - x162 * x81);
        const scalar_t x165 = x84 * (-x124 * x148 + x124 * x163 + x124 * x81 + x153 - x154);
        const scalar_t x166 = -x126 * x68 * x80;
        const scalar_t x167 = F[0] * x72;
        const scalar_t x168 = F[0] * x74;
        const scalar_t x169 = x84 * (-x130 * x148 + x130 * x163 + x130 * x81 - x167 + x168);
        const scalar_t x170 = x51 * POW2(x90);
        const scalar_t x171 = x122 * x95;
        const scalar_t x172 = -x84 * (lmbda * x171 + mu * x171 + x157 - x158 - x171 * x53);
        const scalar_t x173 = x101 * x122;
        const scalar_t x174 = x84 * (lmbda * x173 + mu * x173 + x167 - x168 - x173 * x53);
        const scalar_t x175 = -x107 * x162 * x68;
        const scalar_t x176 = x51 * POW2(x95);
        const scalar_t x177 = x51 * x95;
        const scalar_t x178 = x101 * x177;
        const scalar_t x179 = Ja * (-lmbda * x178 - mu * x178 + x178 * x53 + x54);
        const scalar_t x180 = x107 * x177;
        const scalar_t x181 = Ja * (lmbda * x180 + mu * x180 - x180 * x53 + x61);
        const scalar_t x182 = POW2(x101) * x51;
        const scalar_t x183 = x107 * x126;
        const scalar_t x184 = Ja * (-lmbda * x183 - mu * x183 + x111 + x183 * x53);
        const scalar_t x185 = POW2(x107) * x51;
        S_lin[0]            = Ja * (lmbda * x52 + mu * x52 + x0 - x52 * x53);
        S_lin[1]            = x60;
        S_lin[2]            = x64;
        S_lin[3]            = x70;
        S_lin[4]            = x85;
        S_lin[5]            = x92;
        S_lin[6]            = x96;
        S_lin[7]            = x102;
        S_lin[8]            = x108;
        S_lin[9]            = x60;
        S_lin[10]           = Ja * (lmbda * x110 + mu * x110 + x109 - x110 * x53);
        S_lin[11]           = x115;
        S_lin[12]           = x117;
        S_lin[13]           = x119;
        S_lin[14]           = x123;
        S_lin[15]           = x125;
        S_lin[16]           = x127;
        S_lin[17]           = x131;
        S_lin[18]           = x64;
        S_lin[19]           = x115;
        S_lin[20]           = Ja * (lmbda * x133 + mu * x133 + x132 - x133 * x53);
        S_lin[21]           = x136;
        S_lin[22]           = x138;
        S_lin[23]           = x140;
        S_lin[24]           = x141;
        S_lin[25]           = x143;
        S_lin[26]           = x144;
        S_lin[27]           = x70;
        S_lin[28]           = x117;
        S_lin[29]           = x136;
        S_lin[30]           = Ja * (lmbda * x145 + mu * x145 + x0 - x145 * x53);
        S_lin[31]           = x149;
        S_lin[32]           = x151;
        S_lin[33]           = x152;
        S_lin[34]           = x156;
        S_lin[35]           = x160;
        S_lin[36]           = x85;
        S_lin[37]           = x119;
        S_lin[38]           = x138;
        S_lin[39]           = x149;
        S_lin[40]           = Ja * (lmbda * x161 + mu * x161 + x109 - x161 * x53);
        S_lin[41]           = x164;
        S_lin[42]           = x165;
        S_lin[43]           = x166;
        S_lin[44]           = x169;
        S_lin[45]           = x92;
        S_lin[46]           = x123;
        S_lin[47]           = x140;
        S_lin[48]           = x151;
        S_lin[49]           = x164;
        S_lin[50]           = Ja * (lmbda * x170 + mu * x170 + x132 - x170 * x53);
        S_lin[51]           = x172;
        S_lin[52]           = x174;
        S_lin[53]           = x175;
        S_lin[54]           = x96;
        S_lin[55]           = x125;
        S_lin[56]           = x141;
        S_lin[57]           = x152;
        S_lin[58]           = x165;
        S_lin[59]           = x172;
        S_lin[60]           = Ja * (lmbda * x176 + mu * x176 + x0 - x176 * x53);
        S_lin[61]           = x179;
        S_lin[62]           = x181;
        S_lin[63]           = x102;
        S_lin[64]           = x127;
        S_lin[65]           = x143;
        S_lin[66]           = x156;
        S_lin[67]           = x166;
        S_lin[68]           = x174;
        S_lin[69]           = x179;
        S_lin[70]           = Ja * (lmbda * x182 + mu * x182 + x109 - x182 * x53);
        S_lin[71]           = x184;
        S_lin[72]           = x108;
        S_lin[73]           = x131;
        S_lin[74]           = x144;
        S_lin[75]           = x160;
        S_lin[76]           = x169;
        S_lin[77]           = x175;
        S_lin[78]           = x181;
        S_lin[79]           = x184;
        S_lin[80]           = Ja * (lmbda * x185 + mu * x185 + x132 - x185 * x53);
    }

    hex8_hessian_from_S_lin(adjugate, jacobian_determinant, S_lin, qx, qy, qz, qw, H);
}

static SFEM_INLINE void hex8_neohookean_ogden_active_strain_hessian_diag(const scalar_t *const SFEM_RESTRICT adjugate,
                                                                         const scalar_t                      jacobian_determinant,
                                                                         const scalar_t                      qx,
                                                                         const scalar_t                      qy,
                                                                         const scalar_t                      qz,
                                                                         const scalar_t                      qw,
                                                                         const scalar_t                      mu,
                                                                         const scalar_t                      lmbda,
                                                                         const scalar_t *const SFEM_RESTRICT Fa_inv,
                                                                         const scalar_t                      Ja,
                                                                         const scalar_t *const SFEM_RESTRICT dispx,
                                                                         const scalar_t *const SFEM_RESTRICT dispy,
                                                                         const scalar_t *const SFEM_RESTRICT dispz,
                                                                         scalar_t *const SFEM_RESTRICT       H_diagx,
                                                                         scalar_t *const SFEM_RESTRICT       H_diagy,
                                                                         scalar_t *const SFEM_RESTRICT       H_diagz) {
    scalar_t F[9];
    {
        // mundane ops: 267 divs: 1 sqrts: 0
        // total ops: 275
        const scalar_t x0 = 1.0 / jacobian_determinant;
        const scalar_t x1 = qy * qz;
        const scalar_t x2 = 1 - qz;
        const scalar_t x3 = qy * x2;
        const scalar_t x4 = 1 - qy;
        const scalar_t x5 = qz * x4;
        const scalar_t x6 = x2 * x4;
        const scalar_t x7 = dispx[0] * x6 - dispx[1] * x6 - dispx[2] * x3 + dispx[3] * x3 + dispx[4] * x5 - dispx[5] * x5 -
                            dispx[6] * x1 + dispx[7] * x1;
        const scalar_t x8  = qx * qz;
        const scalar_t x9  = qx * x2;
        const scalar_t x10 = 1 - qx;
        const scalar_t x11 = qz * x10;
        const scalar_t x12 = x10 * x2;
        const scalar_t x13 = dispx[0] * x12 + dispx[1] * x9 - dispx[2] * x9 - dispx[3] * x12 + dispx[4] * x11 + dispx[5] * x8 -
                             dispx[6] * x8 - dispx[7] * x11;
        const scalar_t x14 = qx * qy;
        const scalar_t x15 = qx * x4;
        const scalar_t x16 = qy * x10;
        const scalar_t x17 = x10 * x4;
        const scalar_t x18 = dispx[0] * x17 + dispx[1] * x15 + dispx[2] * x14 + dispx[3] * x16 - dispx[4] * x17 - dispx[5] * x15 -
                             dispx[6] * x14 - dispx[7] * x16;
        const scalar_t x19 = dispy[0] * x6 - dispy[1] * x6 - dispy[2] * x3 + dispy[3] * x3 + dispy[4] * x5 - dispy[5] * x5 -
                             dispy[6] * x1 + dispy[7] * x1;
        const scalar_t x20 = dispy[0] * x12 + dispy[1] * x9 - dispy[2] * x9 - dispy[3] * x12 + dispy[4] * x11 + dispy[5] * x8 -
                             dispy[6] * x8 - dispy[7] * x11;
        const scalar_t x21 = dispy[0] * x17 + dispy[1] * x15 + dispy[2] * x14 + dispy[3] * x16 - dispy[4] * x17 - dispy[5] * x15 -
                             dispy[6] * x14 - dispy[7] * x16;
        const scalar_t x22 = dispz[0] * x6 - dispz[1] * x6 - dispz[2] * x3 + dispz[3] * x3 + dispz[4] * x5 - dispz[5] * x5 -
                             dispz[6] * x1 + dispz[7] * x1;
        const scalar_t x23 = dispz[0] * x12 + dispz[1] * x9 - dispz[2] * x9 - dispz[3] * x12 + dispz[4] * x11 + dispz[5] * x8 -
                             dispz[6] * x8 - dispz[7] * x11;
        const scalar_t x24 = dispz[0] * x17 + dispz[1] * x15 + dispz[2] * x14 + dispz[3] * x16 - dispz[4] * x17 - dispz[5] * x15 -
                             dispz[6] * x14 - dispz[7] * x16;
        F[0] = -adjugate[0] * x0 * x7 - adjugate[3] * x0 * x13 - adjugate[6] * x0 * x18 + 1;
        F[1] = -x0 * (adjugate[1] * x7 + adjugate[4] * x13 + adjugate[7] * x18);
        F[2] = -x0 * (adjugate[2] * x7 + adjugate[5] * x13 + adjugate[8] * x18);
        F[3] = -x0 * (adjugate[0] * x19 + adjugate[3] * x20 + adjugate[6] * x21);
        F[4] = -adjugate[1] * x0 * x19 - adjugate[4] * x0 * x20 - adjugate[7] * x0 * x21 + 1;
        F[5] = -x0 * (adjugate[2] * x19 + adjugate[5] * x20 + adjugate[8] * x21);
        F[6] = -x0 * (adjugate[0] * x22 + adjugate[3] * x23 + adjugate[6] * x24);
        F[7] = -x0 * (adjugate[1] * x22 + adjugate[4] * x23 + adjugate[7] * x24);
        F[8] = -adjugate[2] * x0 * x22 - adjugate[5] * x0 * x23 - adjugate[8] * x0 * x24 + 1;
    }

    // mundane ops: 1362 divs: 1 sqrts: 0
    // total ops: 1370
    const scalar_t x0  = qx - 1;
    const scalar_t x1  = POW2(x0);
    const scalar_t x2  = qy - 1;
    const scalar_t x3  = POW2(x2);
    const scalar_t x4  = mu * (POW2(Fa_inv[0]) + POW2(Fa_inv[1]) + POW2(Fa_inv[2]));
    const scalar_t x5  = F[4] * F[8];
    const scalar_t x6  = Fa_inv[0] * x5;
    const scalar_t x7  = Fa_inv[4] * Fa_inv[8];
    const scalar_t x8  = x6 * x7;
    const scalar_t x9  = Fa_inv[1] * x5;
    const scalar_t x10 = Fa_inv[5] * Fa_inv[6];
    const scalar_t x11 = x10 * x9;
    const scalar_t x12 = Fa_inv[2] * x5;
    const scalar_t x13 = Fa_inv[3] * Fa_inv[7];
    const scalar_t x14 = x12 * x13;
    const scalar_t x15 = Fa_inv[5] * Fa_inv[7];
    const scalar_t x16 = F[5] * F[7];
    const scalar_t x17 = Fa_inv[0] * x16;
    const scalar_t x18 = x15 * x17;
    const scalar_t x19 = Fa_inv[3] * Fa_inv[8];
    const scalar_t x20 = Fa_inv[1] * x16;
    const scalar_t x21 = x19 * x20;
    const scalar_t x22 = Fa_inv[4] * Fa_inv[6];
    const scalar_t x23 = Fa_inv[2] * x16;
    const scalar_t x24 = x22 * x23;
    const scalar_t x25 = x15 * x6;
    const scalar_t x26 = x19 * x9;
    const scalar_t x27 = x12 * x22;
    const scalar_t x28 = x17 * x7;
    const scalar_t x29 = x10 * x20;
    const scalar_t x30 = x13 * x23;
    const scalar_t x31 = x11 + x14 + x18 + x21 + x24 - x25 - x26 - x27 - x28 - x29 - x30 + x8;
    const scalar_t x32 = F[3] * F[8];
    const scalar_t x33 = Fa_inv[0] * x15;
    const scalar_t x34 = x32 * x33;
    const scalar_t x35 = Fa_inv[1] * x32;
    const scalar_t x36 = x19 * x35;
    const scalar_t x37 = Fa_inv[2] * x32;
    const scalar_t x38 = x22 * x37;
    const scalar_t x39 = Fa_inv[0] * x7;
    const scalar_t x40 = F[5] * F[6];
    const scalar_t x41 = x39 * x40;
    const scalar_t x42 = Fa_inv[1] * x40;
    const scalar_t x43 = x10 * x42;
    const scalar_t x44 = Fa_inv[2] * x40;
    const scalar_t x45 = x13 * x44;
    const scalar_t x46 = F[3] * F[7];
    const scalar_t x47 = x39 * x46;
    const scalar_t x48 = Fa_inv[1] * x46;
    const scalar_t x49 = x10 * x48;
    const scalar_t x50 = Fa_inv[2] * x46;
    const scalar_t x51 = x13 * x50;
    const scalar_t x52 = F[4] * F[6];
    const scalar_t x53 = x33 * x52;
    const scalar_t x54 = Fa_inv[1] * x52;
    const scalar_t x55 = x19 * x54;
    const scalar_t x56 = Fa_inv[2] * x52;
    const scalar_t x57 = x22 * x56;
    const scalar_t x58 = x32 * x39;
    const scalar_t x59 = x10 * x35;
    const scalar_t x60 = x13 * x37;
    const scalar_t x61 = x33 * x40;
    const scalar_t x62 = x19 * x42;
    const scalar_t x63 = x22 * x44;
    const scalar_t x64 = x33 * x46;
    const scalar_t x65 = x19 * x48;
    const scalar_t x66 = x22 * x50;
    const scalar_t x67 = x39 * x52;
    const scalar_t x68 = x10 * x54;
    const scalar_t x69 = x13 * x56;
    const scalar_t x70 = F[0] * x11 + F[0] * x14 + F[0] * x18 + F[0] * x21 + F[0] * x24 - F[0] * x25 - F[0] * x26 - F[0] * x27 -
                         F[0] * x28 - F[0] * x29 - F[0] * x30 + F[0] * x8 + F[1] * x34 + F[1] * x36 + F[1] * x38 + F[1] * x41 +
                         F[1] * x43 + F[1] * x45 - F[1] * x58 - F[1] * x59 - F[1] * x60 - F[1] * x61 - F[1] * x62 - F[1] * x63 +
                         F[2] * x47 + F[2] * x49 + F[2] * x51 + F[2] * x53 + F[2] * x55 + F[2] * x57 - F[2] * x64 - F[2] * x65 -
                         F[2] * x66 - F[2] * x67 - F[2] * x68 - F[2] * x69;
    const scalar_t x71  = (1 / POW2(x70));
    const scalar_t x72  = POW2(x31) * x71;
    const scalar_t x73  = lmbda * x72;
    const scalar_t x74  = log(x70);
    const scalar_t x75  = mu * x72 + x4 - x73 * x74 + x73;
    const scalar_t x76  = mu * (Fa_inv[0] * Fa_inv[6] + Fa_inv[1] * Fa_inv[7] + Fa_inv[2] * Fa_inv[8]);
    const scalar_t x77  = x47 + x49 + x51 + x53 + x55 + x57 - x64 - x65 - x66 - x67 - x68 - x69;
    const scalar_t x78  = x31 * x71;
    const scalar_t x79  = x77 * x78;
    const scalar_t x80  = lmbda * x79;
    const scalar_t x81  = mu * x79 - x74 * x80 + x76 + x80;
    const scalar_t x82  = mu * (Fa_inv[0] * Fa_inv[3] + Fa_inv[1] * Fa_inv[4] + Fa_inv[2] * Fa_inv[5]);
    const scalar_t x83  = -x34 - x36 - x38 - x41 - x43 - x45 + x58 + x59 + x60 + x61 + x62 + x63;
    const scalar_t x84  = x78 * x83;
    const scalar_t x85  = lmbda * x84;
    const scalar_t x86  = -mu * x84 + x74 * x85 + x82 - x85;
    const scalar_t x87  = adjugate[6] * x75 + adjugate[7] * x86 + adjugate[8] * x81;
    const scalar_t x88  = mu * (POW2(Fa_inv[6]) + POW2(Fa_inv[7]) + POW2(Fa_inv[8]));
    const scalar_t x89  = x71 * POW2(x77);
    const scalar_t x90  = lmbda * x89;
    const scalar_t x91  = mu * x89 - x74 * x90 + x88 + x90;
    const scalar_t x92  = mu * (Fa_inv[3] * Fa_inv[6] + Fa_inv[4] * Fa_inv[7] + Fa_inv[5] * Fa_inv[8]);
    const scalar_t x93  = lmbda * x71;
    const scalar_t x94  = x77 * x83;
    const scalar_t x95  = x93 * x94;
    const scalar_t x96  = mu * x71;
    const scalar_t x97  = x74 * x95 + x92 - x94 * x96 - x95;
    const scalar_t x98  = adjugate[6] * x81 + adjugate[7] * x97 + adjugate[8] * x91;
    const scalar_t x99  = mu * (POW2(Fa_inv[3]) + POW2(Fa_inv[4]) + POW2(Fa_inv[5]));
    const scalar_t x100 = x71 * POW2(x83);
    const scalar_t x101 = lmbda * x100;
    const scalar_t x102 = mu * x100 - x101 * x74 + x101 + x99;
    const scalar_t x103 = adjugate[6] * x86 + adjugate[7] * x102 + adjugate[8] * x97;
    const scalar_t x104 = adjugate[6] * x87 + adjugate[7] * x103 + adjugate[8] * x98;
    const scalar_t x105 = x104 * x3;
    const scalar_t x106 = x1 * x105;
    const scalar_t x107 = qz - 1;
    const scalar_t x108 = POW2(x107);
    const scalar_t x109 = adjugate[3] * x75 + adjugate[4] * x86 + adjugate[5] * x81;
    const scalar_t x110 = adjugate[3] * x81 + adjugate[4] * x97 + adjugate[5] * x91;
    const scalar_t x111 = adjugate[3] * x86 + adjugate[4] * x102 + adjugate[5] * x97;
    const scalar_t x112 = adjugate[3] * x109 + adjugate[4] * x111 + adjugate[5] * x110;
    const scalar_t x113 = x108 * x112;
    const scalar_t x114 = x1 * x113;
    const scalar_t x115 = adjugate[0] * x75 + adjugate[1] * x86 + adjugate[2] * x81;
    const scalar_t x116 = adjugate[0] * x81 + adjugate[1] * x97 + adjugate[2] * x91;
    const scalar_t x117 = adjugate[0] * x86 + adjugate[1] * x102 + adjugate[2] * x97;
    const scalar_t x118 = adjugate[0] * x115 + adjugate[1] * x117 + adjugate[2] * x116;
    const scalar_t x119 = x108 * x118;
    const scalar_t x120 = x119 * x3;
    const scalar_t x121 = x108 * x2;
    const scalar_t x122 = adjugate[0] * x109 + adjugate[1] * x111 + adjugate[2] * x110;
    const scalar_t x123 = x0 * x122;
    const scalar_t x124 = adjugate[3] * x115 + adjugate[4] * x117 + adjugate[5] * x116;
    const scalar_t x125 = x121 * x124;
    const scalar_t x126 = x107 * x3;
    const scalar_t x127 = adjugate[0] * x87 + adjugate[1] * x103 + adjugate[2] * x98;
    const scalar_t x128 = x0 * x127;
    const scalar_t x129 = adjugate[6] * x115 + adjugate[7] * x117 + adjugate[8] * x116;
    const scalar_t x130 = x126 * x129;
    const scalar_t x131 = x107 * x2;
    const scalar_t x132 = adjugate[3] * x87 + adjugate[4] * x103 + adjugate[5] * x98;
    const scalar_t x133 = x1 * x132;
    const scalar_t x134 = adjugate[6] * x109 + adjugate[7] * x111 + adjugate[8] * x110;
    const scalar_t x135 = x131 * x134;
    const scalar_t x136 = Ja * qw / jacobian_determinant;
    const scalar_t x137 = POW2(qx);
    const scalar_t x138 = x105 * x137;
    const scalar_t x139 = x113 * x137;
    const scalar_t x140 = qx * x122;
    const scalar_t x141 = qx * x127;
    const scalar_t x142 = x132 * x137;
    const scalar_t x143 = POW2(qy);
    const scalar_t x144 = x104 * x143;
    const scalar_t x145 = x137 * x144;
    const scalar_t x146 = qy * x108;
    const scalar_t x147 = x124 * x146;
    const scalar_t x148 = x107 * x143;
    const scalar_t x149 = x129 * x148;
    const scalar_t x150 = qy * x107;
    const scalar_t x151 = x134 * x150;
    const scalar_t x152 = x119 * x143;
    const scalar_t x153 = x1 * x144;
    const scalar_t x154 = POW2(qz);
    const scalar_t x155 = x112 * x154;
    const scalar_t x156 = x1 * x155;
    const scalar_t x157 = x118 * x154;
    const scalar_t x158 = x157 * x3;
    const scalar_t x159 = qz * x3;
    const scalar_t x160 = x129 * x159;
    const scalar_t x161 = qz * x2;
    const scalar_t x162 = x134 * x161;
    const scalar_t x163 = x154 * x2;
    const scalar_t x164 = x124 * x163;
    const scalar_t x165 = x137 * x155;
    const scalar_t x166 = qy * x154;
    const scalar_t x167 = x124 * x166;
    const scalar_t x168 = qz * x143;
    const scalar_t x169 = x129 * x168;
    const scalar_t x170 = qy * qz;
    const scalar_t x171 = x134 * x170;
    const scalar_t x172 = x143 * x157;
    const scalar_t x173 = F[1] * F[8];
    const scalar_t x174 = Fa_inv[1] * x173;
    const scalar_t x175 = Fa_inv[2] * x173;
    const scalar_t x176 = F[2] * F[7];
    const scalar_t x177 = Fa_inv[1] * x176;
    const scalar_t x178 = Fa_inv[2] * x176;
    const scalar_t x179 = x10 * x174 - x10 * x177 + x13 * x175 - x13 * x178 - x173 * x33 + x173 * x39 - x174 * x19 - x175 * x22 +
                          x176 * x33 - x176 * x39 + x177 * x19 + x178 * x22;
    const scalar_t x180 = POW2(x179) * x71;
    const scalar_t x181 = lmbda * x180;
    const scalar_t x182 = mu * x180 - x181 * x74 + x181 + x4;
    const scalar_t x183 = F[0] * F[7];
    const scalar_t x184 = Fa_inv[1] * x183;
    const scalar_t x185 = Fa_inv[2] * x183;
    const scalar_t x186 = F[1] * F[6];
    const scalar_t x187 = Fa_inv[1] * x186;
    const scalar_t x188 = Fa_inv[2] * x186;
    const scalar_t x189 = x10 * x184 - x10 * x187 + x13 * x185 - x13 * x188 - x183 * x33 + x183 * x39 - x184 * x19 - x185 * x22 +
                          x186 * x33 - x186 * x39 + x187 * x19 + x188 * x22;
    const scalar_t x190 = x179 * x189;
    const scalar_t x191 = x190 * x93;
    const scalar_t x192 = x190 * x96 - x191 * x74 + x191 + x76;
    const scalar_t x193 = F[0] * F[8];
    const scalar_t x194 = Fa_inv[1] * x193;
    const scalar_t x195 = Fa_inv[2] * x193;
    const scalar_t x196 = F[2] * F[6];
    const scalar_t x197 = Fa_inv[1] * x196;
    const scalar_t x198 = Fa_inv[2] * x196;
    const scalar_t x199 = x10 * x194 - x10 * x197 + x13 * x195 - x13 * x198 - x19 * x194 + x19 * x197 - x193 * x33 + x193 * x39 -
                          x195 * x22 + x196 * x33 - x196 * x39 + x198 * x22;
    const scalar_t x200 = x179 * x199;
    const scalar_t x201 = x200 * x93;
    const scalar_t x202 = -x200 * x96 + x201 * x74 - x201 + x82;
    const scalar_t x203 = adjugate[6] * x182 + adjugate[7] * x202 + adjugate[8] * x192;
    const scalar_t x204 = POW2(x189) * x71;
    const scalar_t x205 = lmbda * x204;
    const scalar_t x206 = mu * x204 - x205 * x74 + x205 + x88;
    const scalar_t x207 = x189 * x199;
    const scalar_t x208 = x207 * x93;
    const scalar_t x209 = -x207 * x96 + x208 * x74 - x208 + x92;
    const scalar_t x210 = adjugate[6] * x192 + adjugate[7] * x209 + adjugate[8] * x206;
    const scalar_t x211 = POW2(x199) * x71;
    const scalar_t x212 = lmbda * x211;
    const scalar_t x213 = mu * x211 - x212 * x74 + x212 + x99;
    const scalar_t x214 = adjugate[6] * x202 + adjugate[7] * x213 + adjugate[8] * x209;
    const scalar_t x215 = adjugate[6] * x203 + adjugate[7] * x214 + adjugate[8] * x210;
    const scalar_t x216 = x215 * x3;
    const scalar_t x217 = x1 * x216;
    const scalar_t x218 = adjugate[3] * x182 + adjugate[4] * x202 + adjugate[5] * x192;
    const scalar_t x219 = adjugate[3] * x192 + adjugate[4] * x209 + adjugate[5] * x206;
    const scalar_t x220 = adjugate[3] * x202 + adjugate[4] * x213 + adjugate[5] * x209;
    const scalar_t x221 = adjugate[3] * x218 + adjugate[4] * x220 + adjugate[5] * x219;
    const scalar_t x222 = x108 * x221;
    const scalar_t x223 = x1 * x222;
    const scalar_t x224 = adjugate[0] * x182 + adjugate[1] * x202 + adjugate[2] * x192;
    const scalar_t x225 = adjugate[0] * x192 + adjugate[1] * x209 + adjugate[2] * x206;
    const scalar_t x226 = adjugate[0] * x202 + adjugate[1] * x213 + adjugate[2] * x209;
    const scalar_t x227 = adjugate[0] * x224 + adjugate[1] * x226 + adjugate[2] * x225;
    const scalar_t x228 = x108 * x227;
    const scalar_t x229 = x228 * x3;
    const scalar_t x230 = adjugate[0] * x218 + adjugate[1] * x220 + adjugate[2] * x219;
    const scalar_t x231 = x0 * x121;
    const scalar_t x232 = adjugate[3] * x224 + adjugate[4] * x226 + adjugate[5] * x225;
    const scalar_t x233 = adjugate[0] * x203 + adjugate[1] * x214 + adjugate[2] * x210;
    const scalar_t x234 = x0 * x126;
    const scalar_t x235 = adjugate[6] * x224 + adjugate[7] * x226 + adjugate[8] * x225;
    const scalar_t x236 = adjugate[3] * x203 + adjugate[4] * x214 + adjugate[5] * x210;
    const scalar_t x237 = x1 * x131;
    const scalar_t x238 = adjugate[6] * x218 + adjugate[7] * x220 + adjugate[8] * x219;
    const scalar_t x239 = x137 * x216;
    const scalar_t x240 = x137 * x222;
    const scalar_t x241 = qx * x121;
    const scalar_t x242 = qx * x126;
    const scalar_t x243 = x131 * x137;
    const scalar_t x244 = x143 * x215;
    const scalar_t x245 = x137 * x244;
    const scalar_t x246 = qx * x146;
    const scalar_t x247 = qx * x148;
    const scalar_t x248 = x137 * x150;
    const scalar_t x249 = x143 * x228;
    const scalar_t x250 = x1 * x244;
    const scalar_t x251 = x0 * x146;
    const scalar_t x252 = x1 * x150;
    const scalar_t x253 = x0 * x148;
    const scalar_t x254 = x154 * x221;
    const scalar_t x255 = x1 * x254;
    const scalar_t x256 = x154 * x227;
    const scalar_t x257 = x256 * x3;
    const scalar_t x258 = x0 * x159;
    const scalar_t x259 = x1 * x161;
    const scalar_t x260 = x0 * x163;
    const scalar_t x261 = x137 * x254;
    const scalar_t x262 = qx * x159;
    const scalar_t x263 = qx * x163;
    const scalar_t x264 = x137 * x161;
    const scalar_t x265 = qx * x166;
    const scalar_t x266 = qx * x168;
    const scalar_t x267 = x137 * x170;
    const scalar_t x268 = x143 * x256;
    const scalar_t x269 = x1 * x170;
    const scalar_t x270 = x0 * x166;
    const scalar_t x271 = x0 * x168;
    const scalar_t x272 = F[1] * F[5];
    const scalar_t x273 = Fa_inv[1] * x272;
    const scalar_t x274 = Fa_inv[2] * x272;
    const scalar_t x275 = F[2] * F[4];
    const scalar_t x276 = Fa_inv[1] * x275;
    const scalar_t x277 = Fa_inv[2] * x275;
    const scalar_t x278 = x10 * x273 - x10 * x276 + x13 * x274 - x13 * x277 - x19 * x273 + x19 * x276 - x22 * x274 + x22 * x277 -
                          x272 * x33 + x272 * x39 + x275 * x33 - x275 * x39;
    const scalar_t x279 = POW2(x278) * x71;
    const scalar_t x280 = lmbda * x279;
    const scalar_t x281 = mu * x279 - x280 * x74 + x280 + x4;
    const scalar_t x282 = F[0] * F[4];
    const scalar_t x283 = Fa_inv[1] * x282;
    const scalar_t x284 = Fa_inv[2] * x282;
    const scalar_t x285 = F[1] * F[3];
    const scalar_t x286 = Fa_inv[1] * x285;
    const scalar_t x287 = Fa_inv[2] * x285;
    const scalar_t x288 = x10 * x283 - x10 * x286 + x13 * x284 - x13 * x287 - x19 * x283 + x19 * x286 - x22 * x284 + x22 * x287 -
                          x282 * x33 + x282 * x39 + x285 * x33 - x285 * x39;
    const scalar_t x289 = x278 * x288;
    const scalar_t x290 = x289 * x93;
    const scalar_t x291 = x289 * x96 - x290 * x74 + x290 + x76;
    const scalar_t x292 = F[0] * F[5];
    const scalar_t x293 = Fa_inv[1] * x292;
    const scalar_t x294 = Fa_inv[2] * x292;
    const scalar_t x295 = F[2] * F[3];
    const scalar_t x296 = Fa_inv[1] * x295;
    const scalar_t x297 = Fa_inv[2] * x295;
    const scalar_t x298 = x10 * x293 - x10 * x296 + x13 * x294 - x13 * x297 - x19 * x293 + x19 * x296 - x22 * x294 + x22 * x297 -
                          x292 * x33 + x292 * x39 + x295 * x33 - x295 * x39;
    const scalar_t x299 = x278 * x298;
    const scalar_t x300 = x299 * x93;
    const scalar_t x301 = -x299 * x96 + x300 * x74 - x300 + x82;
    const scalar_t x302 = adjugate[6] * x281 + adjugate[7] * x301 + adjugate[8] * x291;
    const scalar_t x303 = POW2(x288) * x71;
    const scalar_t x304 = lmbda * x303;
    const scalar_t x305 = mu * x303 - x304 * x74 + x304 + x88;
    const scalar_t x306 = x288 * x298;
    const scalar_t x307 = x306 * x93;
    const scalar_t x308 = -x306 * x96 + x307 * x74 - x307 + x92;
    const scalar_t x309 = adjugate[6] * x291 + adjugate[7] * x308 + adjugate[8] * x305;
    const scalar_t x310 = POW2(x298) * x71;
    const scalar_t x311 = lmbda * x310;
    const scalar_t x312 = mu * x310 - x311 * x74 + x311 + x99;
    const scalar_t x313 = adjugate[6] * x301 + adjugate[7] * x312 + adjugate[8] * x308;
    const scalar_t x314 = adjugate[6] * x302 + adjugate[7] * x313 + adjugate[8] * x309;
    const scalar_t x315 = x3 * x314;
    const scalar_t x316 = x1 * x315;
    const scalar_t x317 = adjugate[3] * x281 + adjugate[4] * x301 + adjugate[5] * x291;
    const scalar_t x318 = adjugate[3] * x291 + adjugate[4] * x308 + adjugate[5] * x305;
    const scalar_t x319 = adjugate[3] * x301 + adjugate[4] * x312 + adjugate[5] * x308;
    const scalar_t x320 = adjugate[3] * x317 + adjugate[4] * x319 + adjugate[5] * x318;
    const scalar_t x321 = x108 * x320;
    const scalar_t x322 = x1 * x321;
    const scalar_t x323 = adjugate[0] * x281 + adjugate[1] * x301 + adjugate[2] * x291;
    const scalar_t x324 = adjugate[0] * x291 + adjugate[1] * x308 + adjugate[2] * x305;
    const scalar_t x325 = adjugate[0] * x301 + adjugate[1] * x312 + adjugate[2] * x308;
    const scalar_t x326 = adjugate[0] * x323 + adjugate[1] * x325 + adjugate[2] * x324;
    const scalar_t x327 = x108 * x326;
    const scalar_t x328 = x3 * x327;
    const scalar_t x329 = adjugate[0] * x317 + adjugate[1] * x319 + adjugate[2] * x318;
    const scalar_t x330 = adjugate[3] * x323 + adjugate[4] * x325 + adjugate[5] * x324;
    const scalar_t x331 = adjugate[0] * x302 + adjugate[1] * x313 + adjugate[2] * x309;
    const scalar_t x332 = adjugate[6] * x323 + adjugate[7] * x325 + adjugate[8] * x324;
    const scalar_t x333 = adjugate[3] * x302 + adjugate[4] * x313 + adjugate[5] * x309;
    const scalar_t x334 = adjugate[6] * x317 + adjugate[7] * x319 + adjugate[8] * x318;
    const scalar_t x335 = x137 * x315;
    const scalar_t x336 = x137 * x321;
    const scalar_t x337 = x143 * x314;
    const scalar_t x338 = x137 * x337;
    const scalar_t x339 = x143 * x327;
    const scalar_t x340 = x1 * x337;
    const scalar_t x341 = x154 * x320;
    const scalar_t x342 = x1 * x341;
    const scalar_t x343 = x154 * x326;
    const scalar_t x344 = x3 * x343;
    const scalar_t x345 = x137 * x341;
    const scalar_t x346 = x143 * x343;
    H_diagx[0] += x136 * (x0 * x125 + x0 * x130 + x1 * x135 + x106 + x114 + x120 + x121 * x123 + x126 * x128 + x131 * x133);
    H_diagx[1] += x136 * (qx * x125 + qx * x130 + x120 + x121 * x140 + x126 * x141 + x131 * x142 + x135 * x137 + x138 + x139);
    H_diagx[2] += x136 * (qx * x147 + qx * x149 + x137 * x151 + x139 + x140 * x146 + x141 * x148 + x142 * x150 + x145 + x152);
    H_diagx[3] += x136 * (x0 * x147 + x0 * x149 + x1 * x151 + x114 + x123 * x146 + x128 * x148 + x133 * x150 + x152 + x153);
    H_diagx[4] += x136 * (x0 * x160 + x0 * x164 + x1 * x162 + x106 + x123 * x163 + x128 * x159 + x133 * x161 + x156 + x158);
    H_diagx[5] += x136 * (qx * x160 + qx * x164 + x137 * x162 + x138 + x140 * x163 + x141 * x159 + x142 * x161 + x158 + x165);
    H_diagx[6] += x136 * (qx * x167 + qx * x169 + x137 * x171 + x140 * x166 + x141 * x168 + x142 * x170 + x145 + x165 + x172);
    H_diagx[7] += x136 * (x0 * x167 + x0 * x169 + x1 * x171 + x123 * x166 + x128 * x168 + x133 * x170 + x153 + x156 + x172);
    H_diagy[0] += x136 * (x217 + x223 + x229 + x230 * x231 + x231 * x232 + x233 * x234 + x234 * x235 + x236 * x237 + x237 * x238);
    H_diagy[1] += x136 * (x229 + x230 * x241 + x232 * x241 + x233 * x242 + x235 * x242 + x236 * x243 + x238 * x243 + x239 + x240);
    H_diagy[2] += x136 * (x230 * x246 + x232 * x246 + x233 * x247 + x235 * x247 + x236 * x248 + x238 * x248 + x240 + x245 + x249);
    H_diagy[3] += x136 * (x223 + x230 * x251 + x232 * x251 + x233 * x253 + x235 * x253 + x236 * x252 + x238 * x252 + x249 + x250);
    H_diagy[4] += x136 * (x217 + x230 * x260 + x232 * x260 + x233 * x258 + x235 * x258 + x236 * x259 + x238 * x259 + x255 + x257);
    H_diagy[5] += x136 * (x230 * x263 + x232 * x263 + x233 * x262 + x235 * x262 + x236 * x264 + x238 * x264 + x239 + x257 + x261);
    H_diagy[6] += x136 * (x230 * x265 + x232 * x265 + x233 * x266 + x235 * x266 + x236 * x267 + x238 * x267 + x245 + x261 + x268);
    H_diagy[7] += x136 * (x230 * x270 + x232 * x270 + x233 * x271 + x235 * x271 + x236 * x269 + x238 * x269 + x250 + x255 + x268);
    H_diagz[0] += x136 * (x231 * x329 + x231 * x330 + x234 * x331 + x234 * x332 + x237 * x333 + x237 * x334 + x316 + x322 + x328);
    H_diagz[1] += x136 * (x241 * x329 + x241 * x330 + x242 * x331 + x242 * x332 + x243 * x333 + x243 * x334 + x328 + x335 + x336);
    H_diagz[2] += x136 * (x246 * x329 + x246 * x330 + x247 * x331 + x247 * x332 + x248 * x333 + x248 * x334 + x336 + x338 + x339);
    H_diagz[3] += x136 * (x251 * x329 + x251 * x330 + x252 * x333 + x252 * x334 + x253 * x331 + x253 * x332 + x322 + x339 + x340);
    H_diagz[4] += x136 * (x258 * x331 + x258 * x332 + x259 * x333 + x259 * x334 + x260 * x329 + x260 * x330 + x316 + x342 + x344);
    H_diagz[5] += x136 * (x262 * x331 + x262 * x332 + x263 * x329 + x263 * x330 + x264 * x333 + x264 * x334 + x335 + x344 + x345);
    H_diagz[6] += x136 * (x265 * x329 + x265 * x330 + x266 * x331 + x266 * x332 + x267 * x333 + x267 * x334 + x338 + x345 + x346);
    H_diagz[7] += x136 * (x269 * x333 + x269 * x334 + x270 * x329 + x270 * x330 + x271 * x331 + x271 * x332 + x340 + x342 + x346);
}

#endif
