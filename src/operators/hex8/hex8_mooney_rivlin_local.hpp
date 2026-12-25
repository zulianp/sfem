#ifndef SFEM_HEX8_MOONEY_RIVLIN_LOCAL_H
#define SFEM_HEX8_MOONEY_RIVLIN_LOCAL_H

#include "hex8_hessian_from_S_lin_inline.hpp"
#include "hex8_neohookean_inline.hpp"

static SFEM_INLINE void hex8_mooney_rivlin_active_strain_objective_at_qp(const scalar_t *const SFEM_RESTRICT adjugate,
                                                                            const scalar_t jacobian_determinant,
                                                                            const scalar_t qx,
                                                                            const scalar_t qy,
                                                                            const scalar_t qz,
                                                                            const scalar_t qw,
                                                                            const scalar_t lmda,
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

    // mundane ops: 214 divs: 1 sqrts: 0
    // total ops: 222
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
    const scalar_t x27 = POW2(x0 + x1 + x2) + POW2(x10 + x11 + x9) + POW2(x12 + x13 + x14) + POW2(x15 + x16 + x17) +
                         POW2(x18 + x19 + x20) + POW2(x21 + x22 + x23) + POW2(x24 + x25 + x26) + POW2(x3 + x4 + x5) +
                         POW2(x6 + x7 + x8);
    const scalar_t x28 = 4 * x0;
    const scalar_t x29 = 4 * x3;
    const scalar_t x30 = 4 * x6;
    const scalar_t x31 = 4 * x4;
    const scalar_t x32 = 4 * x7;
    const scalar_t x33 = 4 * x1;
    const scalar_t x34 = 4 * x8;
    const scalar_t x35 = 4 * x5;
    const scalar_t x36 = 4 * x2;
    v[0] += (1.0 / 2.0) * Ja * jacobian_determinant * qw *
            ((1.0 / 16.0) * lmbda *
                     POW2(-x10 * x21 * x34 - x10 * x23 * x30 + x10 * x24 * x35 + x10 * x26 * x29 - x11 * x21 * x32 -
                          x11 * x22 * x30 + x11 * x24 * x31 + x11 * x25 * x29 + x12 * x19 * x34 + x12 * x20 * x32 -
                          x12 * x25 * x36 - x12 * x26 * x33 + x13 * x18 * x34 + x13 * x20 * x30 - x13 * x24 * x36 -
                          x13 * x26 * x28 + x14 * x18 * x32 + x14 * x19 * x30 - x14 * x24 * x33 - x14 * x25 * x28 -
                          x15 * x19 * x35 - x15 * x20 * x31 + x15 * x22 * x36 + x15 * x23 * x33 - x16 * x18 * x35 -
                          x16 * x20 * x29 + x16 * x21 * x36 + x16 * x23 * x28 - x17 * x18 * x31 - x17 * x19 * x29 +
                          x17 * x21 * x33 + x17 * x22 * x28 - x22 * x34 * x9 - x23 * x32 * x9 + x25 * x35 * x9 + x26 * x31 * x9 +
                          4 + 3 * mu / lmda) +
             mu * (x27 - 3) - mu * log(x27 + 1));
}

static SFEM_INLINE void hex8_mooney_rivlin_active_strain_grad(const scalar_t *const SFEM_RESTRICT adjugate,
                                                                 const scalar_t                      jacobian_determinant,
                                                                 const scalar_t                      qx,
                                                                 const scalar_t                      qy,
                                                                 const scalar_t                      qz,
                                                                 const scalar_t                      qw,
                                                                 const scalar_t                      lmda,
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

    // mundane ops: 857 divs: 2 sqrts: 0
    // total ops: 873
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
    const scalar_t x14 = 4 * mu;
    const scalar_t x15 = x14 * (Fa_inv[3] * x5 + Fa_inv[4] * x9 + Fa_inv[5] * x13);
    const scalar_t x16 = F[3] * Fa_inv[0];
    const scalar_t x17 = F[4] * Fa_inv[3];
    const scalar_t x18 = F[5] * Fa_inv[6];
    const scalar_t x19 = x16 + x17 + x18;
    const scalar_t x20 = F[3] * Fa_inv[1];
    const scalar_t x21 = F[4] * Fa_inv[4];
    const scalar_t x22 = F[5] * Fa_inv[7];
    const scalar_t x23 = x20 + x21 + x22;
    const scalar_t x24 = F[3] * Fa_inv[2];
    const scalar_t x25 = F[4] * Fa_inv[5];
    const scalar_t x26 = F[5] * Fa_inv[8];
    const scalar_t x27 = x24 + x25 + x26;
    const scalar_t x28 = F[6] * Fa_inv[0];
    const scalar_t x29 = F[7] * Fa_inv[3];
    const scalar_t x30 = F[8] * Fa_inv[6];
    const scalar_t x31 = x28 + x29 + x30;
    const scalar_t x32 = F[6] * Fa_inv[1];
    const scalar_t x33 = F[7] * Fa_inv[4];
    const scalar_t x34 = F[8] * Fa_inv[7];
    const scalar_t x35 = x32 + x33 + x34;
    const scalar_t x36 = F[6] * Fa_inv[2];
    const scalar_t x37 = F[7] * Fa_inv[5];
    const scalar_t x38 = F[8] * Fa_inv[8];
    const scalar_t x39 = x36 + x37 + x38;
    const scalar_t x40 =
            1.0 / (POW2(x13) + POW2(x19) + POW2(x23) + POW2(x27) + POW2(x31) + POW2(x35) + POW2(x39) + POW2(x5) + POW2(x9) + 1);
    const scalar_t x41 = Fa_inv[4] * x38;
    const scalar_t x42 = Fa_inv[5] * x30;
    const scalar_t x43 = Fa_inv[3] * x34;
    const scalar_t x44 = Fa_inv[5] * x28;
    const scalar_t x45 = Fa_inv[3] * x32;
    const scalar_t x46 = Fa_inv[4] * x36;
    const scalar_t x47 = Fa_inv[5] * x34;
    const scalar_t x48 = Fa_inv[3] * x38;
    const scalar_t x49 = Fa_inv[4] * x30;
    const scalar_t x50 = Fa_inv[4] * x28;
    const scalar_t x51 = Fa_inv[5] * x32;
    const scalar_t x52 = Fa_inv[3] * x36;
    const scalar_t x53 = x2 * x21;
    const scalar_t x54 = 4 * x38;
    const scalar_t x55 = x2 * x25;
    const scalar_t x56 = 4 * x34;
    const scalar_t x57 = x17 * x6;
    const scalar_t x58 = x25 * x6;
    const scalar_t x59 = 4 * x30;
    const scalar_t x60 = x10 * x17;
    const scalar_t x61 = x10 * x21;
    const scalar_t x62 = x2 * x26;
    const scalar_t x63 = 4 * x33;
    const scalar_t x64 = x2 * x22;
    const scalar_t x65 = 4 * x37;
    const scalar_t x66 = x26 * x6;
    const scalar_t x67 = 4 * x29;
    const scalar_t x68 = x18 * x6;
    const scalar_t x69 = x10 * x22;
    const scalar_t x70 = x10 * x18;
    const scalar_t x71 = x16 * x7;
    const scalar_t x72 = x11 * x16;
    const scalar_t x73 = x20 * x3;
    const scalar_t x74 = x11 * x20;
    const scalar_t x75 = x24 * x3;
    const scalar_t x76 = x24 * x7;
    const scalar_t x77 = x26 * x7;
    const scalar_t x78 = 4 * x28;
    const scalar_t x79 = x11 * x22;
    const scalar_t x80 = x26 * x3;
    const scalar_t x81 = 4 * x32;
    const scalar_t x82 = x11 * x18;
    const scalar_t x83 = x22 * x3;
    const scalar_t x84 = 4 * x36;
    const scalar_t x85 = x18 * x7;
    const scalar_t x86 = x12 * x16;
    const scalar_t x87 = x16 * x8;
    const scalar_t x88 = x12 * x20;
    const scalar_t x89 = x20 * x4;
    const scalar_t x90 = x24 * x8;
    const scalar_t x91 = x24 * x4;
    const scalar_t x92 = x12 * x21;
    const scalar_t x93 = x25 * x8;
    const scalar_t x94 = x12 * x17;
    const scalar_t x95 = x25 * x4;
    const scalar_t x96 = x17 * x8;
    const scalar_t x97 = x21 * x4;
    const scalar_t x98 = lmbda * (-x53 * x54 + x54 * x57 + x54 * x71 - x54 * x73 + x55 * x56 - x56 * x60 - x56 * x72 + x56 * x75 -
                                  x58 * x59 + x59 * x61 + x59 * x74 - x59 * x76 + x62 * x63 - x63 * x70 - x63 * x86 + x63 * x91 -
                                  x64 * x65 + x65 * x68 + x65 * x87 - x65 * x89 - x66 * x67 + x67 * x69 + x67 * x88 - x67 * x90 -
                                  x77 * x78 + x78 * x79 + x78 * x92 - x78 * x93 + x80 * x81 - x81 * x82 - x81 * x94 + x81 * x95 -
                                  x83 * x84 + x84 * x85 + x84 * x96 - x84 * x97 + 4 + 3 * mu / lmda);
    const scalar_t x99 = -x15 * x40 + x15 +
                         x98 * (x16 * x41 - x16 * x47 + x18 * x46 - x18 * x51 + x20 * x42 - x20 * x48 + x22 * x44 - x22 * x52 +
                                x24 * x43 - x24 * x49 + x26 * x45 - x26 * x50);
    const scalar_t x100 = Fa_inv[0] * x5 + Fa_inv[1] * x9 + Fa_inv[2] * x13;
    const scalar_t x101 = Fa_inv[0] * x38;
    const scalar_t x102 = Fa_inv[1] * x30;
    const scalar_t x103 = Fa_inv[2] * x34;
    const scalar_t x104 = Fa_inv[0] * x37;
    const scalar_t x105 = Fa_inv[1] * x29;
    const scalar_t x106 = Fa_inv[2] * x33;
    const scalar_t x107 = Fa_inv[0] * x34;
    const scalar_t x108 = Fa_inv[1] * x38;
    const scalar_t x109 = Fa_inv[2] * x30;
    const scalar_t x110 = Fa_inv[0] * x33;
    const scalar_t x111 = Fa_inv[1] * x37;
    const scalar_t x112 = Fa_inv[2] * x29;
    const scalar_t x113 = -4 * mu * x100 + x100 * x14 * x40 +
                          x98 * (x101 * x21 + x102 * x25 + x103 * x17 + x104 * x22 + x105 * x26 + x106 * x18 - x107 * x25 -
                                 x108 * x17 - x109 * x21 - x110 * x26 - x111 * x18 - x112 * x22);
    const scalar_t x114 = -x113;
    const scalar_t x115 = Fa_inv[6] * x5 + Fa_inv[7] * x9 + Fa_inv[8] * x13;
    const scalar_t x116 = Fa_inv[8] * x33;
    const scalar_t x117 = Fa_inv[6] * x37;
    const scalar_t x118 = Fa_inv[7] * x29;
    const scalar_t x119 = Fa_inv[7] * x28;
    const scalar_t x120 = Fa_inv[8] * x32;
    const scalar_t x121 = Fa_inv[6] * x36;
    const scalar_t x122 = Fa_inv[7] * x37;
    const scalar_t x123 = Fa_inv[8] * x29;
    const scalar_t x124 = Fa_inv[6] * x33;
    const scalar_t x125 = Fa_inv[8] * x28;
    const scalar_t x126 = Fa_inv[6] * x32;
    const scalar_t x127 = Fa_inv[7] * x36;
    const scalar_t x128 = -4 * mu * x115 + x115 * x14 * x40 +
                          x98 * (x116 * x16 + x117 * x20 + x118 * x24 + x119 * x25 + x120 * x17 + x121 * x21 - x122 * x16 -
                                 x123 * x20 - x124 * x24 - x125 * x21 - x126 * x25 - x127 * x17);
    const scalar_t x129 = -x128;
    const scalar_t x130 = adjugate[6] * x114 + adjugate[7] * x99 + adjugate[8] * x129;
    const scalar_t x131 = x1 * x130;
    const scalar_t x132 = x0 * x131;
    const scalar_t x133 = qz - 1;
    const scalar_t x134 = adjugate[3] * x114 + adjugate[4] * x99 + adjugate[5] * x129;
    const scalar_t x135 = x133 * x134;
    const scalar_t x136 = x0 * x135;
    const scalar_t x137 = adjugate[0] * x114 + adjugate[1] * x99 + adjugate[2] * x129;
    const scalar_t x138 = x133 * x137;
    const scalar_t x139 = x1 * x138;
    const scalar_t x140 = (1.0 / 4.0) * Ja * qw;
    const scalar_t x141 = qx * x131;
    const scalar_t x142 = qx * x135;
    const scalar_t x143 = qy * x130;
    const scalar_t x144 = qy * x138;
    const scalar_t x145 = x0 * x143;
    const scalar_t x146 = qz * x134;
    const scalar_t x147 = x0 * x146;
    const scalar_t x148 = qz * x137;
    const scalar_t x149 = x1 * x148;
    const scalar_t x150 = qx * qy;
    const scalar_t x151 = qx * qz;
    const scalar_t x152 = qy * qz;
    const scalar_t x153 = Fa_inv[3] * x19 + Fa_inv[4] * x23 + Fa_inv[5] * x27;
    const scalar_t x154 = -4 * mu * x153 + x14 * x153 * x40 +
                          x98 * (x10 * x43 - x10 * x49 + x12 * x45 - x12 * x50 + x2 * x41 - x2 * x47 + x4 * x46 - x4 * x51 +
                                 x42 * x6 + x44 * x8 - x48 * x6 - x52 * x8);
    const scalar_t x155 = -x154;
    const scalar_t x156 = x14 * (Fa_inv[0] * x19 + Fa_inv[1] * x23 + Fa_inv[2] * x27);
    const scalar_t x157 = -x156 * x40 + x156 +
                          x98 * (x101 * x7 + x102 * x11 + x103 * x3 + x104 * x8 + x105 * x12 + x106 * x4 - x107 * x11 -
                                 x108 * x3 - x109 * x7 - x110 * x12 - x111 * x4 - x112 * x8);
    const scalar_t x158 = x14 * (Fa_inv[6] * x19 + Fa_inv[7] * x23 + Fa_inv[8] * x27);
    const scalar_t x159 = -x158 * x40 + x158 +
                          x98 * (x10 * x118 - x10 * x124 + x11 * x119 - x11 * x126 + x116 * x2 + x117 * x6 + x120 * x3 +
                                 x121 * x7 - x122 * x2 - x123 * x6 - x125 * x7 - x127 * x3);
    const scalar_t x160 = adjugate[6] * x157 + adjugate[8] * x159;
    const scalar_t x161 = adjugate[7] * x155 + x160;
    const scalar_t x162 = x1 * x161;
    const scalar_t x163 = x0 * x162;
    const scalar_t x164 = adjugate[3] * x157 + adjugate[5] * x159;
    const scalar_t x165 = adjugate[4] * x155 + x164;
    const scalar_t x166 = x133 * x165;
    const scalar_t x167 = x0 * x166;
    const scalar_t x168 = adjugate[0] * x157 + adjugate[2] * x159;
    const scalar_t x169 = adjugate[1] * x155 + x168;
    const scalar_t x170 = x133 * x169;
    const scalar_t x171 = x1 * x170;
    const scalar_t x172 = qx * x162;
    const scalar_t x173 = qx * x166;
    const scalar_t x174 = qy * x170;
    const scalar_t x175 = qy * x0;
    const scalar_t x176 = x161 * x175;
    const scalar_t x177 = qz * x0;
    const scalar_t x178 = x165 * x177;
    const scalar_t x179 = qz * x1;
    const scalar_t x180 = x169 * x179;
    const scalar_t x181 = x14 * (Fa_inv[3] * x31 + Fa_inv[4] * x35 + Fa_inv[5] * x39);
    const scalar_t x182 =
            -x181 * x40 + x181 +
            x98 * (-Fa_inv[3] * x66 + Fa_inv[3] * x69 + Fa_inv[3] * x88 - Fa_inv[3] * x90 + Fa_inv[4] * x62 - Fa_inv[4] * x70 -
                   Fa_inv[4] * x86 + Fa_inv[4] * x91 - Fa_inv[5] * x64 + Fa_inv[5] * x68 + Fa_inv[5] * x87 - Fa_inv[5] * x89);
    const scalar_t x183 = Fa_inv[0] * x31 + Fa_inv[1] * x35 + Fa_inv[2] * x39;
    const scalar_t x184 =
            -4 * mu * x183 + x14 * x183 * x40 +
            x98 * (Fa_inv[0] * x77 - Fa_inv[0] * x79 - Fa_inv[0] * x92 + Fa_inv[0] * x93 - Fa_inv[1] * x80 + Fa_inv[1] * x82 +
                   Fa_inv[1] * x94 - Fa_inv[1] * x95 + Fa_inv[2] * x83 - Fa_inv[2] * x85 - Fa_inv[2] * x96 + Fa_inv[2] * x97);
    const scalar_t x185 = -x184;
    const scalar_t x186 = Fa_inv[6] * x31 + Fa_inv[7] * x35 + Fa_inv[8] * x39;
    const scalar_t x187 =
            -4 * mu * x186 + x14 * x186 * x40 +
            x98 * (Fa_inv[6] * x58 - Fa_inv[6] * x61 - Fa_inv[6] * x74 + Fa_inv[6] * x76 - Fa_inv[7] * x55 + Fa_inv[7] * x60 +
                   Fa_inv[7] * x72 - Fa_inv[7] * x75 + Fa_inv[8] * x53 - Fa_inv[8] * x57 - Fa_inv[8] * x71 + Fa_inv[8] * x73);
    const scalar_t x188 = -x187;
    const scalar_t x189 = adjugate[6] * x185 + adjugate[7] * x182 + adjugate[8] * x188;
    const scalar_t x190 = x1 * x189;
    const scalar_t x191 = x0 * x190;
    const scalar_t x192 = adjugate[3] * x185 + adjugate[4] * x182 + adjugate[5] * x188;
    const scalar_t x193 = x133 * x192;
    const scalar_t x194 = x0 * x193;
    const scalar_t x195 = adjugate[0] * x185 + adjugate[1] * x182 + adjugate[2] * x188;
    const scalar_t x196 = x133 * x195;
    const scalar_t x197 = x1 * x196;
    const scalar_t x198 = qx * x190;
    const scalar_t x199 = qx * x193;
    const scalar_t x200 = qy * x196;
    const scalar_t x201 = x175 * x189;
    const scalar_t x202 = x177 * x192;
    const scalar_t x203 = x179 * x195;
    gx[0] += -x140 * (x132 + x136 + x139);
    gx[1] += x140 * (x139 + x141 + x142);
    gx[2] += -x140 * (qx * x143 + x142 + x144);
    gx[3] += x140 * (x136 + x144 + x145);
    gx[4] += x140 * (x132 + x147 + x149);
    gx[5] += -x140 * (qx * x146 + x141 + x149);
    gx[6] += x140 * (x150 * (-adjugate[6] * x113 + adjugate[7] * x99 - adjugate[8] * x128) +
                     x151 * (-adjugate[3] * x113 + adjugate[4] * x99 - adjugate[5] * x128) +
                     x152 * (-adjugate[0] * x113 + adjugate[1] * x99 - adjugate[2] * x128));
    gx[7] += -x140 * (qy * x148 + x145 + x147);
    gy[0] += -x140 * (x163 + x167 + x171);
    gy[1] += x140 * (x171 + x172 + x173);
    gy[2] += -x140 * (x150 * x161 + x173 + x174);
    gy[3] += x140 * (x167 + x174 + x176);
    gy[4] += x140 * (x163 + x178 + x180);
    gy[5] += -x140 * (x151 * x165 + x172 + x180);
    gy[6] += x140 *
             (x150 * (-adjugate[7] * x154 + x160) + x151 * (-adjugate[4] * x154 + x164) + x152 * (-adjugate[1] * x154 + x168));
    gy[7] += -x140 * (x152 * x169 + x176 + x178);
    gz[0] += -x140 * (x191 + x194 + x197);
    gz[1] += x140 * (x197 + x198 + x199);
    gz[2] += -x140 * (x150 * x189 + x199 + x200);
    gz[3] += x140 * (x194 + x200 + x201);
    gz[4] += x140 * (x191 + x202 + x203);
    gz[5] += -x140 * (x151 * x192 + x198 + x203);
    gz[6] += x140 * (x150 * (-adjugate[6] * x184 + adjugate[7] * x182 - adjugate[8] * x187) +
                     x151 * (-adjugate[3] * x184 + adjugate[4] * x182 - adjugate[5] * x187) +
                     x152 * (-adjugate[0] * x184 + adjugate[1] * x182 - adjugate[2] * x187));
    gz[7] += -x140 * (x152 * x195 + x201 + x202);
}
static SFEM_INLINE void hex8_mooney_rivlin_active_strain_hessian(const scalar_t *const SFEM_RESTRICT adjugate,
                                                                    const scalar_t                      jacobian_determinant,
                                                                    const scalar_t                      qx,
                                                                    const scalar_t                      qy,
                                                                    const scalar_t                      qz,
                                                                    const scalar_t                      qw,
                                                                    const scalar_t                      lmda,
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
        // mundane ops: 923 divs: 2 sqrts: 0
        // total ops: 939
        const scalar_t x0  = F[4] * Fa_inv[4];
        const scalar_t x1  = F[8] * Fa_inv[8];
        const scalar_t x2  = Fa_inv[0] * x1;
        const scalar_t x3  = F[4] * Fa_inv[5];
        const scalar_t x4  = F[8] * Fa_inv[6];
        const scalar_t x5  = Fa_inv[1] * x4;
        const scalar_t x6  = F[4] * Fa_inv[3];
        const scalar_t x7  = F[8] * Fa_inv[7];
        const scalar_t x8  = Fa_inv[2] * x7;
        const scalar_t x9  = F[5] * Fa_inv[7];
        const scalar_t x10 = F[7] * Fa_inv[5];
        const scalar_t x11 = Fa_inv[0] * x10;
        const scalar_t x12 = F[5] * Fa_inv[8];
        const scalar_t x13 = F[7] * Fa_inv[3];
        const scalar_t x14 = Fa_inv[1] * x13;
        const scalar_t x15 = F[5] * Fa_inv[6];
        const scalar_t x16 = F[7] * Fa_inv[4];
        const scalar_t x17 = Fa_inv[2] * x16;
        const scalar_t x18 = Fa_inv[0] * x7;
        const scalar_t x19 = Fa_inv[1] * x1;
        const scalar_t x20 = Fa_inv[2] * x4;
        const scalar_t x21 = Fa_inv[0] * x16;
        const scalar_t x22 = Fa_inv[1] * x10;
        const scalar_t x23 = Fa_inv[2] * x13;
        const scalar_t x24 = x0 * x2 - x0 * x20 + x11 * x9 + x12 * x14 - x12 * x21 + x15 * x17 - x15 * x22 - x18 * x3 - x19 * x6 -
                             x23 * x9 + x3 * x5 + x6 * x8;
        const scalar_t x25 = F[0] * Fa_inv[0];
        const scalar_t x26 = F[1] * Fa_inv[3];
        const scalar_t x27 = F[2] * Fa_inv[6];
        const scalar_t x28 = x25 + x26 + x27;
        const scalar_t x29 = F[0] * Fa_inv[1];
        const scalar_t x30 = F[1] * Fa_inv[4];
        const scalar_t x31 = F[2] * Fa_inv[7];
        const scalar_t x32 = x29 + x30 + x31;
        const scalar_t x33 = F[0] * Fa_inv[2];
        const scalar_t x34 = F[1] * Fa_inv[5];
        const scalar_t x35 = F[2] * Fa_inv[8];
        const scalar_t x36 = x33 + x34 + x35;
        const scalar_t x37 = Fa_inv[0] * x28 + Fa_inv[1] * x32 + Fa_inv[2] * x36;
        const scalar_t x38 = F[3] * Fa_inv[0];
        const scalar_t x39 = x15 + x38 + x6;
        const scalar_t x40 = F[3] * Fa_inv[1];
        const scalar_t x41 = x0 + x40 + x9;
        const scalar_t x42 = F[3] * Fa_inv[2];
        const scalar_t x43 = x12 + x3 + x42;
        const scalar_t x44 = F[6] * Fa_inv[0];
        const scalar_t x45 = x13 + x4 + x44;
        const scalar_t x46 = F[6] * Fa_inv[1];
        const scalar_t x47 = x16 + x46 + x7;
        const scalar_t x48 = F[6] * Fa_inv[2];
        const scalar_t x49 = x1 + x10 + x48;
        const scalar_t x50 =
                POW2(x28) + POW2(x32) + POW2(x36) + POW2(x39) + POW2(x41) + POW2(x43) + POW2(x45) + POW2(x47) + POW2(x49) + 1;
        const scalar_t x51 = 2 * mu / POW2(x50);
        const scalar_t x52 = mu * (POW2(Fa_inv[0]) + POW2(Fa_inv[1]) + POW2(Fa_inv[2]));
        const scalar_t x53 = 1.0 / x50;
        const scalar_t x54 = -x52 * x53 + x52;
        const scalar_t x55 = Fa_inv[4] * x1;
        const scalar_t x56 = Fa_inv[5] * x4;
        const scalar_t x57 = Fa_inv[3] * x7;
        const scalar_t x58 = Fa_inv[5] * x44;
        const scalar_t x59 = Fa_inv[3] * x46;
        const scalar_t x60 = Fa_inv[4] * x48;
        const scalar_t x61 = Fa_inv[5] * x7;
        const scalar_t x62 = Fa_inv[3] * x1;
        const scalar_t x63 = Fa_inv[4] * x4;
        const scalar_t x64 = Fa_inv[4] * x44;
        const scalar_t x65 = Fa_inv[5] * x46;
        const scalar_t x66 = Fa_inv[3] * x48;
        const scalar_t x67 = x12 * x59 - x12 * x64 + x15 * x60 - x15 * x65 + x38 * x55 - x38 * x61 + x40 * x56 - x40 * x62 +
                             x42 * x57 - x42 * x63 + x58 * x9 - x66 * x9;
        const scalar_t x68 = lmbda * x24;
        const scalar_t x69 = Fa_inv[3] * x28 + Fa_inv[4] * x32 + Fa_inv[5] * x36;
        const scalar_t x70 = x37 * x51;
        const scalar_t x71 = mu * (Fa_inv[0] * Fa_inv[3] + Fa_inv[1] * Fa_inv[4] + Fa_inv[2] * Fa_inv[5]);
        const scalar_t x72 = x53 * x71 - x71;
        const scalar_t x73 = -Ja * (x67 * x68 - x69 * x70 + x72);
        const scalar_t x74 = Fa_inv[8] * x16;
        const scalar_t x75 = Fa_inv[6] * x10;
        const scalar_t x76 = Fa_inv[7] * x13;
        const scalar_t x77 = Fa_inv[7] * x44;
        const scalar_t x78 = Fa_inv[8] * x46;
        const scalar_t x79 = Fa_inv[6] * x48;
        const scalar_t x80 = Fa_inv[7] * x10;
        const scalar_t x81 = Fa_inv[8] * x13;
        const scalar_t x82 = Fa_inv[6] * x16;
        const scalar_t x83 = Fa_inv[8] * x44;
        const scalar_t x84 = Fa_inv[6] * x46;
        const scalar_t x85 = Fa_inv[7] * x48;
        const scalar_t x86 = x0 * x79 - x0 * x83 + x3 * x77 - x3 * x84 + x38 * x74 - x38 * x80 + x40 * x75 - x40 * x81 +
                             x42 * x76 - x42 * x82 + x6 * x78 - x6 * x85;
        const scalar_t x87 = Fa_inv[6] * x28 + Fa_inv[7] * x32 + Fa_inv[8] * x36;
        const scalar_t x88 = mu * (Fa_inv[0] * Fa_inv[6] + Fa_inv[1] * Fa_inv[7] + Fa_inv[2] * Fa_inv[8]);
        const scalar_t x89 = -x53 * x88 + x88;
        const scalar_t x90 = Ja * (x68 * x86 + x70 * x87 + x89);
        const scalar_t x91 = x11 * x31 + x14 * x35 + x17 * x27 - x18 * x34 - x19 * x26 + x2 * x30 - x20 * x30 - x21 * x35 -
                             x22 * x27 - x23 * x31 + x26 * x8 + x34 * x5;
        const scalar_t x92 = Fa_inv[0] * x39 + Fa_inv[1] * x41 + Fa_inv[2] * x43;
        const scalar_t x93 = -Ja * (x68 * x91 - x70 * x92);
        const scalar_t x94 = x25 * x55 - x25 * x61 + x27 * x60 - x27 * x65 + x29 * x56 - x29 * x62 + x31 * x58 - x31 * x66 +
                             x33 * x57 - x33 * x63 + x35 * x59 - x35 * x64;
        const scalar_t x95  = Fa_inv[3] * x39 + Fa_inv[4] * x41 + Fa_inv[5] * x43;
        const scalar_t x96  = x0 * x25;
        const scalar_t x97  = 4 * x1;
        const scalar_t x98  = x25 * x3;
        const scalar_t x99  = 4 * x7;
        const scalar_t x100 = x29 * x6;
        const scalar_t x101 = x29 * x3;
        const scalar_t x102 = 4 * x4;
        const scalar_t x103 = x33 * x6;
        const scalar_t x104 = x0 * x33;
        const scalar_t x105 = x12 * x25;
        const scalar_t x106 = 4 * x16;
        const scalar_t x107 = x25 * x9;
        const scalar_t x108 = 4 * x10;
        const scalar_t x109 = x12 * x29;
        const scalar_t x110 = 4 * x13;
        const scalar_t x111 = x15 * x29;
        const scalar_t x112 = x33 * x9;
        const scalar_t x113 = x15 * x33;
        const scalar_t x114 = x30 * x38;
        const scalar_t x115 = x34 * x38;
        const scalar_t x116 = x26 * x40;
        const scalar_t x117 = x34 * x40;
        const scalar_t x118 = x26 * x42;
        const scalar_t x119 = x30 * x42;
        const scalar_t x120 = x12 * x30;
        const scalar_t x121 = 4 * x44;
        const scalar_t x122 = x34 * x9;
        const scalar_t x123 = x12 * x26;
        const scalar_t x124 = 4 * x46;
        const scalar_t x125 = x15 * x34;
        const scalar_t x126 = x26 * x9;
        const scalar_t x127 = 4 * x48;
        const scalar_t x128 = x15 * x30;
        const scalar_t x129 = x35 * x38;
        const scalar_t x130 = x31 * x38;
        const scalar_t x131 = x35 * x40;
        const scalar_t x132 = x27 * x40;
        const scalar_t x133 = x31 * x42;
        const scalar_t x134 = x27 * x42;
        const scalar_t x135 = x0 * x35;
        const scalar_t x136 = x3 * x31;
        const scalar_t x137 = x35 * x6;
        const scalar_t x138 = x27 * x3;
        const scalar_t x139 = x31 * x6;
        const scalar_t x140 = x0 * x27;
        const scalar_t x141 =
                (1.0 / 4.0) * lmbda *
                (Fa_inv[0] * Fa_inv[4] * Fa_inv[8] - Fa_inv[0] * Fa_inv[5] * Fa_inv[7] - Fa_inv[1] * Fa_inv[3] * Fa_inv[8] +
                 Fa_inv[1] * Fa_inv[5] * Fa_inv[6] + Fa_inv[2] * Fa_inv[3] * Fa_inv[7] - Fa_inv[2] * Fa_inv[4] * Fa_inv[6]) *
                (x100 * x97 - x101 * x102 + x102 * x104 + x102 * x117 - x102 * x119 - x103 * x99 + x105 * x106 - x106 * x113 -
                 x106 * x129 + x106 * x134 - x107 * x108 + x108 * x111 + x108 * x130 - x108 * x132 - x109 * x110 + x110 * x112 +
                 x110 * x131 - x110 * x133 + x114 * x97 - x115 * x99 - x116 * x97 + x118 * x99 - x120 * x121 + x121 * x122 +
                 x121 * x135 - x121 * x136 + x123 * x124 - x124 * x125 - x124 * x137 + x124 * x138 - x126 * x127 + x127 * x128 +
                 x127 * x139 - x127 * x140 - x96 * x97 + x98 * x99 + 4 + 3 * mu / lmda);
        const scalar_t x142 = F[8] * x141;
        const scalar_t x143 = Ja * (-x142 + x68 * x94 + x70 * x95);
        const scalar_t x144 = x25 * x74 - x25 * x80 + x26 * x78 - x26 * x85 + x29 * x75 - x29 * x81 + x30 * x79 - x30 * x83 +
                              x33 * x76 - x33 * x82 + x34 * x77 - x34 * x84;
        const scalar_t x145 = Fa_inv[6] * x39 + Fa_inv[7] * x41 + Fa_inv[8] * x43;
        const scalar_t x146 = F[7] * x141;
        const scalar_t x147 = Ja * (-x144 * x68 + x145 * x70 + x146);
        const scalar_t x148 = Fa_inv[0] * x120 - Fa_inv[0] * x122 - Fa_inv[0] * x135 + Fa_inv[0] * x136 - Fa_inv[1] * x123 +
                              Fa_inv[1] * x125 + Fa_inv[1] * x137 - Fa_inv[1] * x138 + Fa_inv[2] * x126 - Fa_inv[2] * x128 -
                              Fa_inv[2] * x139 + Fa_inv[2] * x140;
        const scalar_t x149 = Fa_inv[0] * x45 + Fa_inv[1] * x47 + Fa_inv[2] * x49;
        const scalar_t x150 = Ja * (x148 * x68 + x149 * x70);
        const scalar_t x151 = -Fa_inv[3] * x109 + Fa_inv[3] * x112 + Fa_inv[3] * x131 - Fa_inv[3] * x133 + Fa_inv[4] * x105 -
                              Fa_inv[4] * x113 - Fa_inv[4] * x129 + Fa_inv[4] * x134 - Fa_inv[5] * x107 + Fa_inv[5] * x111 +
                              Fa_inv[5] * x130 - Fa_inv[5] * x132;
        const scalar_t x152 = Fa_inv[3] * x45 + Fa_inv[4] * x47 + Fa_inv[5] * x49;
        const scalar_t x153 = F[5] * x141;
        const scalar_t x154 = Ja * (-x151 * x68 + x152 * x70 + x153);
        const scalar_t x155 = Fa_inv[6] * x101 - Fa_inv[6] * x104 - Fa_inv[6] * x117 + Fa_inv[6] * x119 + Fa_inv[7] * x103 +
                              Fa_inv[7] * x115 - Fa_inv[7] * x118 - Fa_inv[7] * x98 - Fa_inv[8] * x100 - Fa_inv[8] * x114 +
                              Fa_inv[8] * x116 + Fa_inv[8] * x96;
        const scalar_t x156 = Fa_inv[6] * x45 + Fa_inv[7] * x47 + Fa_inv[8] * x49;
        const scalar_t x157 = F[4] * x141;
        const scalar_t x158 = Ja * (x155 * x68 + x156 * x70 - x157);
        const scalar_t x159 = mu * (POW2(Fa_inv[3]) + POW2(Fa_inv[4]) + POW2(Fa_inv[5]));
        const scalar_t x160 = -x159 * x53 + x159;
        const scalar_t x161 = lmbda * x67;
        const scalar_t x162 = x51 * x69;
        const scalar_t x163 = mu * (Fa_inv[3] * Fa_inv[6] + Fa_inv[4] * Fa_inv[7] + Fa_inv[5] * Fa_inv[8]);
        const scalar_t x164 = x163 * x53 - x163;
        const scalar_t x165 = -Ja * (x161 * x86 - x162 * x87 + x164);
        const scalar_t x166 = Ja * (x142 + x161 * x91 + x162 * x92);
        const scalar_t x167 = -Ja * (x161 * x94 - x162 * x95);
        const scalar_t x168 = F[6] * x141;
        const scalar_t x169 = Ja * (x144 * x161 + x145 * x162 - x168);
        const scalar_t x170 = -Ja * (x148 * x161 - x149 * x162 + x153);
        const scalar_t x171 = Ja * (x151 * x161 + x152 * x162);
        const scalar_t x172 = F[3] * x141;
        const scalar_t x173 = Ja * (-x155 * x161 + x156 * x162 + x172);
        const scalar_t x174 = mu * (POW2(Fa_inv[6]) + POW2(Fa_inv[7]) + POW2(Fa_inv[8]));
        const scalar_t x175 = -x174 * x53 + x174;
        const scalar_t x176 = lmbda * x86;
        const scalar_t x177 = x51 * x87;
        const scalar_t x178 = -Ja * (x146 + x176 * x91 - x177 * x92);
        const scalar_t x179 = Ja * (x168 + x176 * x94 + x177 * x95);
        const scalar_t x180 = -Ja * (x144 * x176 - x145 * x177);
        const scalar_t x181 = Ja * (x148 * x176 + x149 * x177 + x157);
        const scalar_t x182 = -Ja * (x151 * x176 - x152 * x177 + x172);
        const scalar_t x183 = Ja * (x155 * x176 + x156 * x177);
        const scalar_t x184 = lmbda * x91;
        const scalar_t x185 = x51 * x92;
        const scalar_t x186 = -Ja * (x184 * x94 - x185 * x95 + x72);
        const scalar_t x187 = Ja * (x144 * x184 + x145 * x185 + x89);
        const scalar_t x188 = -Ja * (x148 * x184 - x149 * x185);
        const scalar_t x189 = F[2] * x141;
        const scalar_t x190 = Ja * (x151 * x184 + x152 * x185 - x189);
        const scalar_t x191 = F[1] * x141;
        const scalar_t x192 = Ja * (-x155 * x184 + x156 * x185 + x191);
        const scalar_t x193 = lmbda * x94;
        const scalar_t x194 = x51 * x95;
        const scalar_t x195 = -Ja * (x144 * x193 - x145 * x194 + x164);
        const scalar_t x196 = Ja * (x148 * x193 + x149 * x194 + x189);
        const scalar_t x197 = -Ja * (x151 * x193 - x152 * x194);
        const scalar_t x198 = F[0] * x141;
        const scalar_t x199 = Ja * (x155 * x193 + x156 * x194 - x198);
        const scalar_t x200 = lmbda * x144;
        const scalar_t x201 = x145 * x51;
        const scalar_t x202 = -Ja * (x148 * x200 - x149 * x201 + x191);
        const scalar_t x203 = Ja * (x151 * x200 + x152 * x201 + x198);
        const scalar_t x204 = -Ja * (x155 * x200 - x156 * x201);
        const scalar_t x205 = lmbda * x148;
        const scalar_t x206 = x149 * x51;
        const scalar_t x207 = -Ja * (x151 * x205 - x152 * x206 + x72);
        const scalar_t x208 = Ja * (x155 * x205 + x156 * x206 + x89);
        const scalar_t x209 = -Ja * (lmbda * x151 * x155 - x152 * x156 * x51 + x164);
        S_lin[0]            = Ja * (lmbda * POW2(x24) + POW2(x37) * x51 + x54);
        S_lin[1]            = x73;
        S_lin[2]            = x90;
        S_lin[3]            = x93;
        S_lin[4]            = x143;
        S_lin[5]            = x147;
        S_lin[6]            = x150;
        S_lin[7]            = x154;
        S_lin[8]            = x158;
        S_lin[9]            = x73;
        S_lin[10]           = Ja * (lmbda * POW2(x67) + x160 + x51 * POW2(x69));
        S_lin[11]           = x165;
        S_lin[12]           = x166;
        S_lin[13]           = x167;
        S_lin[14]           = x169;
        S_lin[15]           = x170;
        S_lin[16]           = x171;
        S_lin[17]           = x173;
        S_lin[18]           = x90;
        S_lin[19]           = x165;
        S_lin[20]           = Ja * (lmbda * POW2(x86) + x175 + x51 * POW2(x87));
        S_lin[21]           = x178;
        S_lin[22]           = x179;
        S_lin[23]           = x180;
        S_lin[24]           = x181;
        S_lin[25]           = x182;
        S_lin[26]           = x183;
        S_lin[27]           = x93;
        S_lin[28]           = x166;
        S_lin[29]           = x178;
        S_lin[30]           = Ja * (lmbda * POW2(x91) + x51 * POW2(x92) + x54);
        S_lin[31]           = x186;
        S_lin[32]           = x187;
        S_lin[33]           = x188;
        S_lin[34]           = x190;
        S_lin[35]           = x192;
        S_lin[36]           = x143;
        S_lin[37]           = x167;
        S_lin[38]           = x179;
        S_lin[39]           = x186;
        S_lin[40]           = Ja * (lmbda * POW2(x94) + x160 + x51 * POW2(x95));
        S_lin[41]           = x195;
        S_lin[42]           = x196;
        S_lin[43]           = x197;
        S_lin[44]           = x199;
        S_lin[45]           = x147;
        S_lin[46]           = x169;
        S_lin[47]           = x180;
        S_lin[48]           = x187;
        S_lin[49]           = x195;
        S_lin[50]           = Ja * (lmbda * POW2(x144) + POW2(x145) * x51 + x175);
        S_lin[51]           = x202;
        S_lin[52]           = x203;
        S_lin[53]           = x204;
        S_lin[54]           = x150;
        S_lin[55]           = x170;
        S_lin[56]           = x181;
        S_lin[57]           = x188;
        S_lin[58]           = x196;
        S_lin[59]           = x202;
        S_lin[60]           = Ja * (lmbda * POW2(x148) + POW2(x149) * x51 + x54);
        S_lin[61]           = x207;
        S_lin[62]           = x208;
        S_lin[63]           = x154;
        S_lin[64]           = x171;
        S_lin[65]           = x182;
        S_lin[66]           = x190;
        S_lin[67]           = x197;
        S_lin[68]           = x203;
        S_lin[69]           = x207;
        S_lin[70]           = Ja * (lmbda * POW2(x151) + POW2(x152) * x51 + x160);
        S_lin[71]           = x209;
        S_lin[72]           = x158;
        S_lin[73]           = x173;
        S_lin[74]           = x183;
        S_lin[75]           = x192;
        S_lin[76]           = x199;
        S_lin[77]           = x204;
        S_lin[78]           = x208;
        S_lin[79]           = x209;
        S_lin[80]           = Ja * (lmbda * POW2(x155) + POW2(x156) * x51 + x175);
    }

    hex8_hessian_from_S_lin(adjugate, jacobian_determinant, S_lin, qx, qy, qz, qw, H);
}

// Substituting 1/24...DONE
// Substituting 2/24...DONE
// Substituting 3/24...DONE
// Substituting 4/24...DONE
// Substituting 5/24...DONE
// Substituting 6/24...DONE
// Substituting 7/24...DONE
// Substituting 8/24...DONE
// Substituting 9/24...DONE
// Substituting 10/24...DONE
// Substituting 11/24...DONE
// Substituting 12/24...DONE
// Substituting 13/24...DONE
// Substituting 14/24...DONE
// Substituting 15/24...DONE
// Substituting 16/24...DONE
// Substituting 17/24...DONE
// Substituting 18/24...DONE
// Substituting 19/24...DONE
// Substituting 20/24...DONE
// Substituting 21/24...DONE
// Substituting 22/24...DONE
// Substituting 23/24...DONE
// Substituting 24/24...DONE
static SFEM_INLINE void hex8_mooney_rivlin_active_strain_hessian_diag(const scalar_t *const SFEM_RESTRICT adjugate,
                                                                         const scalar_t                      jacobian_determinant,
                                                                         const scalar_t                      qx,
                                                                         const scalar_t                      qy,
                                                                         const scalar_t                      qz,
                                                                         const scalar_t                      qw,
                                                                         const scalar_t                      /*lmda*/,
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

    // mundane ops: 1391 divs: 2 sqrts: 0
    // total ops: 1407
    const scalar_t x0  = qx - 1;
    const scalar_t x1  = POW2(x0);
    const scalar_t x2  = qy - 1;
    const scalar_t x3  = POW2(x2);
    const scalar_t x4  = F[4] * Fa_inv[4];
    const scalar_t x5  = F[8] * Fa_inv[8];
    const scalar_t x6  = Fa_inv[0] * x5;
    const scalar_t x7  = F[4] * Fa_inv[5];
    const scalar_t x8  = F[8] * Fa_inv[6];
    const scalar_t x9  = Fa_inv[1] * x8;
    const scalar_t x10 = F[4] * Fa_inv[3];
    const scalar_t x11 = F[8] * Fa_inv[7];
    const scalar_t x12 = Fa_inv[2] * x11;
    const scalar_t x13 = F[5] * Fa_inv[7];
    const scalar_t x14 = F[7] * Fa_inv[5];
    const scalar_t x15 = Fa_inv[0] * x14;
    const scalar_t x16 = F[5] * Fa_inv[8];
    const scalar_t x17 = F[7] * Fa_inv[3];
    const scalar_t x18 = Fa_inv[1] * x17;
    const scalar_t x19 = F[5] * Fa_inv[6];
    const scalar_t x20 = F[7] * Fa_inv[4];
    const scalar_t x21 = Fa_inv[2] * x20;
    const scalar_t x22 = Fa_inv[0] * x11;
    const scalar_t x23 = Fa_inv[1] * x5;
    const scalar_t x24 = Fa_inv[2] * x8;
    const scalar_t x25 = Fa_inv[0] * x20;
    const scalar_t x26 = Fa_inv[1] * x14;
    const scalar_t x27 = Fa_inv[2] * x17;
    const scalar_t x28 = x10 * x12 - x10 * x23 + x13 * x15 - x13 * x27 + x16 * x18 - x16 * x25 + x19 * x21 - x19 * x26 -
                         x22 * x7 - x24 * x4 + x4 * x6 + x7 * x9;
    const scalar_t x29 = F[0] * Fa_inv[0];
    const scalar_t x30 = F[1] * Fa_inv[3];
    const scalar_t x31 = F[2] * Fa_inv[6];
    const scalar_t x32 = x29 + x30 + x31;
    const scalar_t x33 = F[0] * Fa_inv[1];
    const scalar_t x34 = F[1] * Fa_inv[4];
    const scalar_t x35 = F[2] * Fa_inv[7];
    const scalar_t x36 = x33 + x34 + x35;
    const scalar_t x37 = F[0] * Fa_inv[2];
    const scalar_t x38 = F[1] * Fa_inv[5];
    const scalar_t x39 = F[2] * Fa_inv[8];
    const scalar_t x40 = x37 + x38 + x39;
    const scalar_t x41 = Fa_inv[0] * x32 + Fa_inv[1] * x36 + Fa_inv[2] * x40;
    const scalar_t x42 = F[3] * Fa_inv[0];
    const scalar_t x43 = x10 + x19 + x42;
    const scalar_t x44 = F[3] * Fa_inv[1];
    const scalar_t x45 = x13 + x4 + x44;
    const scalar_t x46 = F[3] * Fa_inv[2];
    const scalar_t x47 = x16 + x46 + x7;
    const scalar_t x48 = F[6] * Fa_inv[0];
    const scalar_t x49 = x17 + x48 + x8;
    const scalar_t x50 = F[6] * Fa_inv[1];
    const scalar_t x51 = x11 + x20 + x50;
    const scalar_t x52 = F[6] * Fa_inv[2];
    const scalar_t x53 = x14 + x5 + x52;
    const scalar_t x54 =
            POW2(x32) + POW2(x36) + POW2(x40) + POW2(x43) + POW2(x45) + POW2(x47) + POW2(x49) + POW2(x51) + POW2(x53) + 1;
    const scalar_t x55 = 2 * mu / POW2(x54);
    const scalar_t x56 = mu * (POW2(Fa_inv[0]) + POW2(Fa_inv[1]) + POW2(Fa_inv[2]));
    const scalar_t x57 = 1.0 / x54;
    const scalar_t x58 = -x56 * x57 + x56;
    const scalar_t x59 = lmbda * POW2(x28) + POW2(x41) * x55 + x58;
    const scalar_t x60 = Fa_inv[8] * x20;
    const scalar_t x61 = Fa_inv[6] * x14;
    const scalar_t x62 = Fa_inv[7] * x17;
    const scalar_t x63 = Fa_inv[7] * x48;
    const scalar_t x64 = Fa_inv[8] * x50;
    const scalar_t x65 = Fa_inv[6] * x52;
    const scalar_t x66 = Fa_inv[7] * x14;
    const scalar_t x67 = Fa_inv[8] * x17;
    const scalar_t x68 = Fa_inv[6] * x20;
    const scalar_t x69 = Fa_inv[8] * x48;
    const scalar_t x70 = Fa_inv[6] * x50;
    const scalar_t x71 = Fa_inv[7] * x52;
    const scalar_t x72 = x10 * x64 - x10 * x71 + x4 * x65 - x4 * x69 + x42 * x60 - x42 * x66 + x44 * x61 - x44 * x67 + x46 * x62 -
                         x46 * x68 + x63 * x7 - x7 * x70;
    const scalar_t x73 = lmbda * x28;
    const scalar_t x74 = Fa_inv[6] * x32 + Fa_inv[7] * x36 + Fa_inv[8] * x40;
    const scalar_t x75 = x41 * x55;
    const scalar_t x76 = mu * (Fa_inv[0] * Fa_inv[6] + Fa_inv[1] * Fa_inv[7] + Fa_inv[2] * Fa_inv[8]);
    const scalar_t x77 = -x57 * x76 + x76;
    const scalar_t x78 = x72 * x73 + x74 * x75 + x77;
    const scalar_t x79 = Fa_inv[4] * x5;
    const scalar_t x80 = Fa_inv[5] * x8;
    const scalar_t x81 = Fa_inv[3] * x11;
    const scalar_t x82 = Fa_inv[5] * x48;
    const scalar_t x83 = Fa_inv[3] * x50;
    const scalar_t x84 = Fa_inv[4] * x52;
    const scalar_t x85 = Fa_inv[5] * x11;
    const scalar_t x86 = Fa_inv[3] * x5;
    const scalar_t x87 = Fa_inv[4] * x8;
    const scalar_t x88 = Fa_inv[4] * x48;
    const scalar_t x89 = Fa_inv[5] * x50;
    const scalar_t x90 = Fa_inv[3] * x52;
    const scalar_t x91 = x13 * x82 - x13 * x90 + x16 * x83 - x16 * x88 + x19 * x84 - x19 * x89 + x42 * x79 - x42 * x85 +
                         x44 * x80 - x44 * x86 + x46 * x81 - x46 * x87;
    const scalar_t x92  = Fa_inv[3] * x32 + Fa_inv[4] * x36 + Fa_inv[5] * x40;
    const scalar_t x93  = mu * (Fa_inv[0] * Fa_inv[3] + Fa_inv[1] * Fa_inv[4] + Fa_inv[2] * Fa_inv[5]);
    const scalar_t x94  = x57 * x93 - x93;
    const scalar_t x95  = x73 * x91 - x75 * x92 + x94;
    const scalar_t x96  = adjugate[6] * x59 - adjugate[7] * x95 + adjugate[8] * x78;
    const scalar_t x97  = mu * (POW2(Fa_inv[6]) + POW2(Fa_inv[7]) + POW2(Fa_inv[8]));
    const scalar_t x98  = -x57 * x97 + x97;
    const scalar_t x99  = lmbda * POW2(x72) + x55 * POW2(x74) + x98;
    const scalar_t x100 = mu * (Fa_inv[3] * Fa_inv[6] + Fa_inv[4] * Fa_inv[7] + Fa_inv[5] * Fa_inv[8]);
    const scalar_t x101 = x100 * x57 - x100;
    const scalar_t x102 = lmbda * x72 * x91 + x101 - x55 * x74 * x92;
    const scalar_t x103 = adjugate[6] * x78 - adjugate[7] * x102 + adjugate[8] * x99;
    const scalar_t x104 = mu * (POW2(Fa_inv[3]) + POW2(Fa_inv[4]) + POW2(Fa_inv[5]));
    const scalar_t x105 = -x104 * x57 + x104;
    const scalar_t x106 = lmbda * POW2(x91) + x105 + x55 * POW2(x92);
    const scalar_t x107 = -adjugate[6] * x95 + adjugate[7] * x106 - adjugate[8] * x102;
    const scalar_t x108 = adjugate[6] * x96 + adjugate[7] * x107 + adjugate[8] * x103;
    const scalar_t x109 = x108 * x3;
    const scalar_t x110 = x1 * x109;
    const scalar_t x111 = qz - 1;
    const scalar_t x112 = POW2(x111);
    const scalar_t x113 = adjugate[3] * x59 - adjugate[4] * x95 + adjugate[5] * x78;
    const scalar_t x114 = adjugate[3] * x78 - adjugate[4] * x102 + adjugate[5] * x99;
    const scalar_t x115 = -adjugate[3] * x95 + adjugate[4] * x106 - adjugate[5] * x102;
    const scalar_t x116 = adjugate[3] * x113 + adjugate[4] * x115 + adjugate[5] * x114;
    const scalar_t x117 = x112 * x116;
    const scalar_t x118 = x1 * x117;
    const scalar_t x119 = adjugate[0] * x59 - adjugate[1] * x95 + adjugate[2] * x78;
    const scalar_t x120 = adjugate[0] * x78 - adjugate[1] * x102 + adjugate[2] * x99;
    const scalar_t x121 = -adjugate[0] * x95 + adjugate[1] * x106 - adjugate[2] * x102;
    const scalar_t x122 = adjugate[0] * x119 + adjugate[1] * x121 + adjugate[2] * x120;
    const scalar_t x123 = x112 * x122;
    const scalar_t x124 = x123 * x3;
    const scalar_t x125 = x112 * x2;
    const scalar_t x126 = adjugate[0] * x113 + adjugate[1] * x115 + adjugate[2] * x114;
    const scalar_t x127 = x0 * x126;
    const scalar_t x128 = adjugate[3] * x119 + adjugate[4] * x121 + adjugate[5] * x120;
    const scalar_t x129 = x125 * x128;
    const scalar_t x130 = x111 * x3;
    const scalar_t x131 = adjugate[0] * x96 + adjugate[1] * x107 + adjugate[2] * x103;
    const scalar_t x132 = x0 * x131;
    const scalar_t x133 = adjugate[6] * x119 + adjugate[7] * x121 + adjugate[8] * x120;
    const scalar_t x134 = x130 * x133;
    const scalar_t x135 = x111 * x2;
    const scalar_t x136 = adjugate[3] * x96 + adjugate[4] * x107 + adjugate[5] * x103;
    const scalar_t x137 = x1 * x136;
    const scalar_t x138 = adjugate[6] * x113 + adjugate[7] * x115 + adjugate[8] * x114;
    const scalar_t x139 = x135 * x138;
    const scalar_t x140 = Ja * qw / jacobian_determinant;
    const scalar_t x141 = POW2(qx);
    const scalar_t x142 = x109 * x141;
    const scalar_t x143 = x117 * x141;
    const scalar_t x144 = qx * x126;
    const scalar_t x145 = qx * x131;
    const scalar_t x146 = x136 * x141;
    const scalar_t x147 = POW2(qy);
    const scalar_t x148 = x108 * x147;
    const scalar_t x149 = x141 * x148;
    const scalar_t x150 = qy * x112;
    const scalar_t x151 = x128 * x150;
    const scalar_t x152 = x111 * x147;
    const scalar_t x153 = x133 * x152;
    const scalar_t x154 = qy * x111;
    const scalar_t x155 = x138 * x154;
    const scalar_t x156 = x123 * x147;
    const scalar_t x157 = x1 * x148;
    const scalar_t x158 = POW2(qz);
    const scalar_t x159 = x116 * x158;
    const scalar_t x160 = x1 * x159;
    const scalar_t x161 = x122 * x158;
    const scalar_t x162 = x161 * x3;
    const scalar_t x163 = qz * x3;
    const scalar_t x164 = x133 * x163;
    const scalar_t x165 = qz * x2;
    const scalar_t x166 = x138 * x165;
    const scalar_t x167 = x158 * x2;
    const scalar_t x168 = x128 * x167;
    const scalar_t x169 = x141 * x159;
    const scalar_t x170 = qy * x158;
    const scalar_t x171 = x128 * x170;
    const scalar_t x172 = qz * x147;
    const scalar_t x173 = x133 * x172;
    const scalar_t x174 = qy * qz;
    const scalar_t x175 = x138 * x174;
    const scalar_t x176 = x147 * x161;
    const scalar_t x177 = x12 * x30 + x15 * x35 + x18 * x39 + x21 * x31 - x22 * x38 - x23 * x30 - x24 * x34 - x25 * x39 -
                          x26 * x31 - x27 * x35 + x34 * x6 + x38 * x9;
    const scalar_t x178 = Fa_inv[0] * x43 + Fa_inv[1] * x45 + Fa_inv[2] * x47;
    const scalar_t x179 = lmbda * POW2(x177) + POW2(x178) * x55 + x58;
    const scalar_t x180 = x29 * x60 - x29 * x66 + x30 * x64 - x30 * x71 + x33 * x61 - x33 * x67 + x34 * x65 - x34 * x69 +
                          x37 * x62 - x37 * x68 + x38 * x63 - x38 * x70;
    const scalar_t x181 = lmbda * x177;
    const scalar_t x182 = Fa_inv[6] * x43 + Fa_inv[7] * x45 + Fa_inv[8] * x47;
    const scalar_t x183 = x178 * x55;
    const scalar_t x184 = x180 * x181 + x182 * x183 + x77;
    const scalar_t x185 = x29 * x79 - x29 * x85 + x31 * x84 - x31 * x89 + x33 * x80 - x33 * x86 + x35 * x82 - x35 * x90 +
                          x37 * x81 - x37 * x87 + x39 * x83 - x39 * x88;
    const scalar_t x186 = Fa_inv[3] * x43 + Fa_inv[4] * x45 + Fa_inv[5] * x47;
    const scalar_t x187 = x181 * x185 - x183 * x186 + x94;
    const scalar_t x188 = adjugate[6] * x179 - adjugate[7] * x187 + adjugate[8] * x184;
    const scalar_t x189 = lmbda * POW2(x180) + POW2(x182) * x55 + x98;
    const scalar_t x190 = lmbda * x180 * x185 + x101 - x182 * x186 * x55;
    const scalar_t x191 = adjugate[6] * x184 - adjugate[7] * x190 + adjugate[8] * x189;
    const scalar_t x192 = lmbda * POW2(x185) + x105 + POW2(x186) * x55;
    const scalar_t x193 = -adjugate[6] * x187 + adjugate[7] * x192 - adjugate[8] * x190;
    const scalar_t x194 = adjugate[6] * x188 + adjugate[7] * x193 + adjugate[8] * x191;
    const scalar_t x195 = x194 * x3;
    const scalar_t x196 = x1 * x195;
    const scalar_t x197 = adjugate[3] * x179 - adjugate[4] * x187 + adjugate[5] * x184;
    const scalar_t x198 = adjugate[3] * x184 - adjugate[4] * x190 + adjugate[5] * x189;
    const scalar_t x199 = -adjugate[3] * x187 + adjugate[4] * x192 - adjugate[5] * x190;
    const scalar_t x200 = adjugate[3] * x197 + adjugate[4] * x199 + adjugate[5] * x198;
    const scalar_t x201 = x112 * x200;
    const scalar_t x202 = x1 * x201;
    const scalar_t x203 = adjugate[0] * x179 - adjugate[1] * x187 + adjugate[2] * x184;
    const scalar_t x204 = adjugate[0] * x184 - adjugate[1] * x190 + adjugate[2] * x189;
    const scalar_t x205 = -adjugate[0] * x187 + adjugate[1] * x192 - adjugate[2] * x190;
    const scalar_t x206 = adjugate[0] * x203 + adjugate[1] * x205 + adjugate[2] * x204;
    const scalar_t x207 = x112 * x206;
    const scalar_t x208 = x207 * x3;
    const scalar_t x209 = adjugate[0] * x197 + adjugate[1] * x199 + adjugate[2] * x198;
    const scalar_t x210 = x0 * x125;
    const scalar_t x211 = adjugate[3] * x203 + adjugate[4] * x205 + adjugate[5] * x204;
    const scalar_t x212 = adjugate[0] * x188 + adjugate[1] * x193 + adjugate[2] * x191;
    const scalar_t x213 = x0 * x130;
    const scalar_t x214 = adjugate[6] * x203 + adjugate[7] * x205 + adjugate[8] * x204;
    const scalar_t x215 = adjugate[3] * x188 + adjugate[4] * x193 + adjugate[5] * x191;
    const scalar_t x216 = x1 * x135;
    const scalar_t x217 = adjugate[6] * x197 + adjugate[7] * x199 + adjugate[8] * x198;
    const scalar_t x218 = x141 * x195;
    const scalar_t x219 = x141 * x201;
    const scalar_t x220 = qx * x125;
    const scalar_t x221 = qx * x130;
    const scalar_t x222 = x135 * x141;
    const scalar_t x223 = x147 * x194;
    const scalar_t x224 = x141 * x223;
    const scalar_t x225 = qx * x150;
    const scalar_t x226 = qx * x152;
    const scalar_t x227 = x141 * x154;
    const scalar_t x228 = x147 * x207;
    const scalar_t x229 = x1 * x223;
    const scalar_t x230 = x0 * x150;
    const scalar_t x231 = x1 * x154;
    const scalar_t x232 = x0 * x152;
    const scalar_t x233 = x158 * x200;
    const scalar_t x234 = x1 * x233;
    const scalar_t x235 = x158 * x206;
    const scalar_t x236 = x235 * x3;
    const scalar_t x237 = x0 * x163;
    const scalar_t x238 = x1 * x165;
    const scalar_t x239 = x0 * x167;
    const scalar_t x240 = x141 * x233;
    const scalar_t x241 = qx * x163;
    const scalar_t x242 = qx * x167;
    const scalar_t x243 = x141 * x165;
    const scalar_t x244 = qx * x170;
    const scalar_t x245 = qx * x172;
    const scalar_t x246 = x141 * x174;
    const scalar_t x247 = x147 * x235;
    const scalar_t x248 = x1 * x174;
    const scalar_t x249 = x0 * x170;
    const scalar_t x250 = x0 * x172;
    const scalar_t x251 = -Fa_inv[0] * x13 * x38 + Fa_inv[0] * x16 * x34 + Fa_inv[0] * x35 * x7 - Fa_inv[0] * x39 * x4 +
                          Fa_inv[1] * x10 * x39 - Fa_inv[1] * x16 * x30 + Fa_inv[1] * x19 * x38 - Fa_inv[1] * x31 * x7 -
                          Fa_inv[2] * x10 * x35 + Fa_inv[2] * x13 * x30 - Fa_inv[2] * x19 * x34 + Fa_inv[2] * x31 * x4;
    const scalar_t x252 = Fa_inv[0] * x49 + Fa_inv[1] * x51 + Fa_inv[2] * x53;
    const scalar_t x253 = lmbda * POW2(x251) + POW2(x252) * x55 + x58;
    const scalar_t x254 = Fa_inv[6] * x33 * x7 + Fa_inv[6] * x34 * x46 - Fa_inv[6] * x37 * x4 - Fa_inv[6] * x38 * x44 +
                          Fa_inv[7] * x10 * x37 - Fa_inv[7] * x29 * x7 - Fa_inv[7] * x30 * x46 + Fa_inv[7] * x38 * x42 -
                          Fa_inv[8] * x10 * x33 + Fa_inv[8] * x29 * x4 + Fa_inv[8] * x30 * x44 - Fa_inv[8] * x34 * x42;
    const scalar_t x255 = lmbda * x251;
    const scalar_t x256 = Fa_inv[6] * x49 + Fa_inv[7] * x51 + Fa_inv[8] * x53;
    const scalar_t x257 = x252 * x55;
    const scalar_t x258 = x254 * x255 + x256 * x257 + x77;
    const scalar_t x259 = Fa_inv[3] * x13 * x37 - Fa_inv[3] * x16 * x33 - Fa_inv[3] * x35 * x46 + Fa_inv[3] * x39 * x44 +
                          Fa_inv[4] * x16 * x29 - Fa_inv[4] * x19 * x37 + Fa_inv[4] * x31 * x46 - Fa_inv[4] * x39 * x42 -
                          Fa_inv[5] * x13 * x29 + Fa_inv[5] * x19 * x33 - Fa_inv[5] * x31 * x44 + Fa_inv[5] * x35 * x42;
    const scalar_t x260 = Fa_inv[3] * x49 + Fa_inv[4] * x51 + Fa_inv[5] * x53;
    const scalar_t x261 = x255 * x259 - x257 * x260 + x94;
    const scalar_t x262 = adjugate[6] * x253 - adjugate[7] * x261 + adjugate[8] * x258;
    const scalar_t x263 = lmbda * POW2(x254) + POW2(x256) * x55 + x98;
    const scalar_t x264 = lmbda * x254 * x259 + x101 - x256 * x260 * x55;
    const scalar_t x265 = adjugate[6] * x258 - adjugate[7] * x264 + adjugate[8] * x263;
    const scalar_t x266 = lmbda * POW2(x259) + x105 + POW2(x260) * x55;
    const scalar_t x267 = -adjugate[6] * x261 + adjugate[7] * x266 - adjugate[8] * x264;
    const scalar_t x268 = adjugate[6] * x262 + adjugate[7] * x267 + adjugate[8] * x265;
    const scalar_t x269 = x268 * x3;
    const scalar_t x270 = x1 * x269;
    const scalar_t x271 = adjugate[3] * x253 - adjugate[4] * x261 + adjugate[5] * x258;
    const scalar_t x272 = adjugate[3] * x258 - adjugate[4] * x264 + adjugate[5] * x263;
    const scalar_t x273 = -adjugate[3] * x261 + adjugate[4] * x266 - adjugate[5] * x264;
    const scalar_t x274 = adjugate[3] * x271 + adjugate[4] * x273 + adjugate[5] * x272;
    const scalar_t x275 = x112 * x274;
    const scalar_t x276 = x1 * x275;
    const scalar_t x277 = adjugate[0] * x253 - adjugate[1] * x261 + adjugate[2] * x258;
    const scalar_t x278 = adjugate[0] * x258 - adjugate[1] * x264 + adjugate[2] * x263;
    const scalar_t x279 = -adjugate[0] * x261 + adjugate[1] * x266 - adjugate[2] * x264;
    const scalar_t x280 = adjugate[0] * x277 + adjugate[1] * x279 + adjugate[2] * x278;
    const scalar_t x281 = x112 * x280;
    const scalar_t x282 = x281 * x3;
    const scalar_t x283 = adjugate[0] * x271 + adjugate[1] * x273 + adjugate[2] * x272;
    const scalar_t x284 = adjugate[3] * x277 + adjugate[4] * x279 + adjugate[5] * x278;
    const scalar_t x285 = adjugate[0] * x262 + adjugate[1] * x267 + adjugate[2] * x265;
    const scalar_t x286 = adjugate[6] * x277 + adjugate[7] * x279 + adjugate[8] * x278;
    const scalar_t x287 = adjugate[3] * x262 + adjugate[4] * x267 + adjugate[5] * x265;
    const scalar_t x288 = adjugate[6] * x271 + adjugate[7] * x273 + adjugate[8] * x272;
    const scalar_t x289 = x141 * x269;
    const scalar_t x290 = x141 * x275;
    const scalar_t x291 = x147 * x268;
    const scalar_t x292 = x141 * x291;
    const scalar_t x293 = x147 * x281;
    const scalar_t x294 = x1 * x291;
    const scalar_t x295 = x158 * x274;
    const scalar_t x296 = x1 * x295;
    const scalar_t x297 = x158 * x280;
    const scalar_t x298 = x297 * x3;
    const scalar_t x299 = x141 * x295;
    const scalar_t x300 = x147 * x297;
    H_diagx[0] += x140 * (x0 * x129 + x0 * x134 + x1 * x139 + x110 + x118 + x124 + x125 * x127 + x130 * x132 + x135 * x137);
    H_diagx[1] += x140 * (qx * x129 + qx * x134 + x124 + x125 * x144 + x130 * x145 + x135 * x146 + x139 * x141 + x142 + x143);
    H_diagx[2] += x140 * (qx * x151 + qx * x153 + x141 * x155 + x143 + x144 * x150 + x145 * x152 + x146 * x154 + x149 + x156);
    H_diagx[3] += x140 * (x0 * x151 + x0 * x153 + x1 * x155 + x118 + x127 * x150 + x132 * x152 + x137 * x154 + x156 + x157);
    H_diagx[4] += x140 * (x0 * x164 + x0 * x168 + x1 * x166 + x110 + x127 * x167 + x132 * x163 + x137 * x165 + x160 + x162);
    H_diagx[5] += x140 * (qx * x164 + qx * x168 + x141 * x166 + x142 + x144 * x167 + x145 * x163 + x146 * x165 + x162 + x169);
    H_diagx[6] += x140 * (qx * x171 + qx * x173 + x141 * x175 + x144 * x170 + x145 * x172 + x146 * x174 + x149 + x169 + x176);
    H_diagx[7] += x140 * (x0 * x171 + x0 * x173 + x1 * x175 + x127 * x170 + x132 * x172 + x137 * x174 + x157 + x160 + x176);
    H_diagy[0] += x140 * (x196 + x202 + x208 + x209 * x210 + x210 * x211 + x212 * x213 + x213 * x214 + x215 * x216 + x216 * x217);
    H_diagy[1] += x140 * (x208 + x209 * x220 + x211 * x220 + x212 * x221 + x214 * x221 + x215 * x222 + x217 * x222 + x218 + x219);
    H_diagy[2] += x140 * (x209 * x225 + x211 * x225 + x212 * x226 + x214 * x226 + x215 * x227 + x217 * x227 + x219 + x224 + x228);
    H_diagy[3] += x140 * (x202 + x209 * x230 + x211 * x230 + x212 * x232 + x214 * x232 + x215 * x231 + x217 * x231 + x228 + x229);
    H_diagy[4] += x140 * (x196 + x209 * x239 + x211 * x239 + x212 * x237 + x214 * x237 + x215 * x238 + x217 * x238 + x234 + x236);
    H_diagy[5] += x140 * (x209 * x242 + x211 * x242 + x212 * x241 + x214 * x241 + x215 * x243 + x217 * x243 + x218 + x236 + x240);
    H_diagy[6] += x140 * (x209 * x244 + x211 * x244 + x212 * x245 + x214 * x245 + x215 * x246 + x217 * x246 + x224 + x240 + x247);
    H_diagy[7] += x140 * (x209 * x249 + x211 * x249 + x212 * x250 + x214 * x250 + x215 * x248 + x217 * x248 + x229 + x234 + x247);
    H_diagz[0] += x140 * (x210 * x283 + x210 * x284 + x213 * x285 + x213 * x286 + x216 * x287 + x216 * x288 + x270 + x276 + x282);
    H_diagz[1] += x140 * (x220 * x283 + x220 * x284 + x221 * x285 + x221 * x286 + x222 * x287 + x222 * x288 + x282 + x289 + x290);
    H_diagz[2] += x140 * (x225 * x283 + x225 * x284 + x226 * x285 + x226 * x286 + x227 * x287 + x227 * x288 + x290 + x292 + x293);
    H_diagz[3] += x140 * (x230 * x283 + x230 * x284 + x231 * x287 + x231 * x288 + x232 * x285 + x232 * x286 + x276 + x293 + x294);
    H_diagz[4] += x140 * (x237 * x285 + x237 * x286 + x238 * x287 + x238 * x288 + x239 * x283 + x239 * x284 + x270 + x296 + x298);
    H_diagz[5] += x140 * (x241 * x285 + x241 * x286 + x242 * x283 + x242 * x284 + x243 * x287 + x243 * x288 + x289 + x298 + x299);
    H_diagz[6] += x140 * (x244 * x283 + x244 * x284 + x245 * x285 + x245 * x286 + x246 * x287 + x246 * x288 + x292 + x299 + x300);
    H_diagz[7] += x140 * (x248 * x287 + x248 * x288 + x249 * x283 + x249 * x284 + x250 * x285 + x250 * x286 + x294 + x296 + x300);
}

#endif /* SFEM_HEX8_MOONEY_RIVLIN_LOCAL_H */
