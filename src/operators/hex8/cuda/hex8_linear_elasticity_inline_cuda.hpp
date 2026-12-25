#ifndef CU_HEX8_LINEAR_ELASTICITY_INLINE_HPP
#define CU_HEX8_LINEAR_ELASTICITY_INLINE_HPP

#include "hex8_inline_cuda.hpp"

template <typename scalar_t>
static inline __device__ __host__ void cu_hex8_ref_shape_grad_x(const scalar_t qx,
                                                                const scalar_t qy,
                                                                const scalar_t qz,
                                                                scalar_t *const out) {
    const scalar_t x0 = 1 - qy;
    const scalar_t x1 = 1 - qz;
    const scalar_t x2 = x0 * x1;
    const scalar_t x3 = qy * x1;
    const scalar_t x4 = qz * x0;
    const scalar_t x5 = qy * qz;
    out[0] = -x2;
    out[1] = x2;
    out[2] = x3;
    out[3] = -x3;
    out[4] = -x4;
    out[5] = x4;
    out[6] = x5;
    out[7] = -x5;
}

template <typename scalar_t>
static inline __device__ __host__ void cu_hex8_ref_shape_grad_y(const scalar_t qx,
                                                                const scalar_t qy,
                                                                const scalar_t qz,
                                                                scalar_t *const out) {
    const scalar_t x0 = 1 - qx;
    const scalar_t x1 = 1 - qz;
    const scalar_t x2 = x0 * x1;
    const scalar_t x3 = qx * x1;
    const scalar_t x4 = qz * x0;
    const scalar_t x5 = qx * qz;
    out[0] = -x2;
    out[1] = -x3;
    out[2] = x3;
    out[3] = x2;
    out[4] = -x4;
    out[5] = -x5;
    out[6] = x5;
    out[7] = x4;
}

template <typename scalar_t>
static inline __device__ __host__ void cu_hex8_ref_shape_grad_z(const scalar_t qx,
                                                                const scalar_t qy,
                                                                const scalar_t qz,
                                                                scalar_t *const out) {
    const scalar_t x0 = 1 - qx;
    const scalar_t x1 = 1 - qy;
    const scalar_t x2 = x0 * x1;
    const scalar_t x3 = qx * x1;
    const scalar_t x4 = qx * qy;
    const scalar_t x5 = qy * x0;
    out[0] = -x2;
    out[1] = -x3;
    out[2] = -x4;
    out[3] = -x5;
    out[4] = x2;
    out[5] = x3;
    out[6] = x4;
    out[7] = x5;
}

template <typename scalar_t, typename accumulator_t>
static __host__ __device__ void cu_hex8_linear_elasticity_apply_adj(
        const scalar_t mu,
        const scalar_t lambda,
        const scalar_t *const SFEM_RESTRICT adjugate,
        const scalar_t jacobian_determinant,
        const scalar_t qx,
        const scalar_t qy,
        const scalar_t qz,
        const scalar_t qw,
        const scalar_t *const SFEM_RESTRICT ux,
        const scalar_t *const SFEM_RESTRICT uy,
        const scalar_t *const SFEM_RESTRICT uz,
        accumulator_t *const SFEM_RESTRICT outx,
        accumulator_t *const SFEM_RESTRICT outy,
        accumulator_t *const SFEM_RESTRICT outz) {
    const scalar_t denom = jacobian_determinant;
    scalar_t disp_grad[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    assert(denom > 0);
    {
        scalar_t temp[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        scalar_t grad[8];

        cu_hex8_ref_shape_grad_x(qx, qy, qz, grad);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const scalar_t g = grad[i];
            temp[0] += ux[i] * g;
            temp[3] += uy[i] * g;
            temp[6] += uz[i] * g;
        }

        cu_hex8_ref_shape_grad_y(qx, qy, qz, grad);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const scalar_t g = grad[i];
            temp[1] += ux[i] * g;
            temp[4] += uy[i] * g;
            temp[7] += uz[i] * g;
        }

        cu_hex8_ref_shape_grad_z(qx, qy, qz, grad);
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const scalar_t g = grad[i];
            temp[2] += ux[i] * g;
            temp[5] += uy[i] * g;
            temp[8] += uz[i] * g;
        }

        for (int i = 0; i < 3; i++) {
#pragma unroll
            for (int j = 0; j < 3; j++) {
#pragma unroll
                for (int k = 0; k < 3; k++) {
                    disp_grad[i * 3 + j] += temp[i * 3 + k] * adjugate[k * 3 + j];
                    assert(disp_grad[i * 3 + j] == disp_grad[i * 3 + j]);
                }
            }
        }
    }

    scalar_t *P_tXJinv_t = disp_grad;
    {
        const scalar_t x0 = mu * (disp_grad[1] + disp_grad[3]);
        const scalar_t x1 = mu * (disp_grad[2] + disp_grad[6]);
        const scalar_t x2 = 2 * mu;
        const scalar_t x3 = lambda * (disp_grad[0] + disp_grad[4] + disp_grad[8]);
        const scalar_t x4 = disp_grad[0] * x2 + x3;
        const scalar_t x5 = mu * (disp_grad[5] + disp_grad[7]);
        const scalar_t x6 = disp_grad[4] * x2 + x3;
        const scalar_t x7 = disp_grad[8] * x2 + x3;
        P_tXJinv_t[0] = adjugate[0] * x4 + adjugate[1] * x0 + adjugate[2] * x1;
        P_tXJinv_t[1] = adjugate[3] * x4 + adjugate[4] * x0 + adjugate[5] * x1;
        P_tXJinv_t[2] = adjugate[6] * x4 + adjugate[7] * x0 + adjugate[8] * x1;
        P_tXJinv_t[3] = adjugate[0] * x0 + adjugate[1] * x6 + adjugate[2] * x5;
        P_tXJinv_t[4] = adjugate[3] * x0 + adjugate[4] * x6 + adjugate[5] * x5;
        P_tXJinv_t[5] = adjugate[6] * x0 + adjugate[7] * x6 + adjugate[8] * x5;
        P_tXJinv_t[6] = adjugate[0] * x1 + adjugate[1] * x5 + adjugate[2] * x7;
        P_tXJinv_t[7] = adjugate[3] * x1 + adjugate[4] * x5 + adjugate[5] * x7;
        P_tXJinv_t[8] = adjugate[6] * x1 + adjugate[7] * x5 + adjugate[8] * x7;
    }

    // Scale by quadrature weight
    for (int i = 0; i < 9; i++) {
        P_tXJinv_t[i] *= qw / denom;
        assert(P_tXJinv_t[i] == P_tXJinv_t[i]);
    }

    {
        scalar_t grad[8];
        cu_hex8_ref_shape_grad_x(qx, qy, qz, grad);

#pragma unroll
        for (int i = 0; i < 8; i++) {
            scalar_t g = grad[i];
            outx[i] += P_tXJinv_t[0] * g;
            outy[i] += P_tXJinv_t[3] * g;
            outz[i] += P_tXJinv_t[6] * g;
        }

        cu_hex8_ref_shape_grad_y(qx, qy, qz, grad);

#pragma unroll
        for (int i = 0; i < 8; i++) {
            scalar_t g = grad[i];
            outx[i] += P_tXJinv_t[1] * g;
            outy[i] += P_tXJinv_t[4] * g;
            outz[i] += P_tXJinv_t[7] * g;
        }

        cu_hex8_ref_shape_grad_z(qx, qy, qz, grad);

#pragma unroll
        for (int i = 0; i < 8; i++) {
            scalar_t g = grad[i];
            outx[i] += P_tXJinv_t[2] * g;
            outy[i] += P_tXJinv_t[5] * g;
            outz[i] += P_tXJinv_t[8] * g;
        }
    }

#ifndef NDEBUG
    for (int i = 0; i < 8; i++) {
        assert(outx[i] == outx[i]);
        assert(outy[i] == outy[i]);
        assert(outz[i] == outz[i]);
    }
#endif
}

//--------------------------
// hessian block_0_0
//--------------------------

template<typename scalar_t>
static __host__ __device__ void cu_hex8_linear_elasticity_diag(const scalar_t mu, const scalar_t lambda,
                                                    const scalar_t *const SFEM_RESTRICT adjugate,
                                                    const scalar_t jacobian_determinant,
                                                    scalar_t *const SFEM_RESTRICT element_diag) {
    const scalar_t x0 = adjugate[3] * adjugate[6];
    const scalar_t x1 = lambda * x0;
    const scalar_t x2 = 3 * x1;
    const scalar_t x3 = 6 * mu;
    const scalar_t x4 = x0 * x3;
    const scalar_t x5 = 3 * mu;
    const scalar_t x6 = adjugate[5] * adjugate[8];
    const scalar_t x7 = x5 * x6;
    const scalar_t x8 = POW2(adjugate[5]);
    const scalar_t x9 = 2 * mu;
    const scalar_t x10 = POW2(adjugate[8]);
    const scalar_t x11 = x10 * x9 + x8 * x9;
    const scalar_t x12 = x11 + x7;
    const scalar_t x13 = adjugate[4] * adjugate[7];
    const scalar_t x14 = x13 * x5;
    const scalar_t x15 = POW2(adjugate[4]);
    const scalar_t x16 = POW2(adjugate[7]);
    const scalar_t x17 = x15 * x9 + x16 * x9;
    const scalar_t x18 = x14 + x17;
    const scalar_t x19 = POW2(adjugate[3]);
    const scalar_t x20 = 2 * lambda;
    const scalar_t x21 = POW2(adjugate[6]);
    const scalar_t x22 = 4 * mu;
    const scalar_t x23 = x19 * x20 + x19 * x22 + x20 * x21 + x21 * x22;
    const scalar_t x24 = x12 + x18 + x2 + x23 + x4;
    const scalar_t x25 = (1 / POW2(jacobian_determinant));
    const scalar_t x26 = (1.0 / 18.0) * x25;
    const scalar_t x27 = x24 * x26;
    const scalar_t x28 = adjugate[2] * mu;
    const scalar_t x29 = adjugate[5] * x28;
    const scalar_t x30 = adjugate[8] * x28;
    const scalar_t x31 = x29 + x30;
    const scalar_t x32 = adjugate[1] * mu;
    const scalar_t x33 = adjugate[4] * x32;
    const scalar_t x34 = adjugate[7] * x32;
    const scalar_t x35 = x33 + x34;
    const scalar_t x36 = adjugate[0] * lambda;
    const scalar_t x37 = adjugate[3] * x36;
    const scalar_t x38 = adjugate[0] * x9;
    const scalar_t x39 = adjugate[3] * x38;
    const scalar_t x40 = x37 + x39;
    const scalar_t x41 = adjugate[6] * x36;
    const scalar_t x42 = adjugate[6] * x38;
    const scalar_t x43 = x41 + x42;
    const scalar_t x44 = x31 + x35 + x40 + x43;
    const scalar_t x45 = (1.0 / 6.0) * x25;
    const scalar_t x46 = 6 * x29;
    const scalar_t x47 = 9 * mu;
    const scalar_t x48 = x47 * x6;
    const scalar_t x49 = POW2(adjugate[2]);
    const scalar_t x50 = mu * x49;
    const scalar_t x51 = 2 * x50;
    const scalar_t x52 = x3 * x8;
    const scalar_t x53 = x10 * x3;
    const scalar_t x54 = 6 * x30;
    const scalar_t x55 = x51 + x52 + x53 + x54;
    const scalar_t x56 = x46 + x48 + x55;
    const scalar_t x57 = 6 * x33;
    const scalar_t x58 = x13 * x47;
    const scalar_t x59 = POW2(adjugate[1]);
    const scalar_t x60 = mu * x59;
    const scalar_t x61 = 2 * x60;
    const scalar_t x62 = x15 * x3;
    const scalar_t x63 = x16 * x3;
    const scalar_t x64 = 6 * x34;
    const scalar_t x65 = x61 + x62 + x63 + x64;
    const scalar_t x66 = x57 + x58 + x65;
    const scalar_t x67 = POW2(adjugate[0]);
    const scalar_t x68 = lambda * x67;
    const scalar_t x69 = 2 * x68;
    const scalar_t x70 = mu * x67;
    const scalar_t x71 = 4 * x70;
    const scalar_t x72 = 6 * lambda;
    const scalar_t x73 = x19 * x72;
    const scalar_t x74 = x21 * x72;
    const scalar_t x75 = 12 * mu;
    const scalar_t x76 = x19 * x75;
    const scalar_t x77 = x21 * x75;
    const scalar_t x78 = 6 * x41;
    const scalar_t x79 = adjugate[0] * x75;
    const scalar_t x80 = adjugate[6] * x79;
    const scalar_t x81 = x69 + x71 + x73 + x74 + x76 + x77 + x78 + x80;
    const scalar_t x82 = 6 * x37;
    const scalar_t x83 = adjugate[3] * x79;
    const scalar_t x84 = x82 + x83;
    const scalar_t x85 = 9 * x1;
    const scalar_t x86 = 18 * mu;
    const scalar_t x87 = x0 * x86;
    const scalar_t x88 = x85 + x87;
    const scalar_t x89 = 2 * x70;
    const scalar_t x90 = (1.0 / 9.0) * x25;
    const scalar_t x91 = x90 * (x50 + x60 + x68 + x89);
    const scalar_t x92 = x27 + x91;
    const scalar_t x93 = -x30;
    const scalar_t x94 = x29 + x93;
    const scalar_t x95 = -x34;
    const scalar_t x96 = x33 + x95;
    const scalar_t x97 = -x41 - x42;
    const scalar_t x98 = x40 + x94 + x96 + x97;
    const scalar_t x99 = x11 - x7;
    const scalar_t x100 = -x14 + x17;
    const scalar_t x101 = x100 - x2 + x23 - x4 + x99;
    const scalar_t x102 = x101 * x26;
    const scalar_t x103 = x102 + x91;
    const scalar_t x104 = -x29;
    const scalar_t x105 = x104 + x30;
    const scalar_t x106 = -x33;
    const scalar_t x107 = x106 + x34;
    const scalar_t x108 = -x37 - x39;
    const scalar_t x109 = -x48;
    const scalar_t x110 = -x46;
    const scalar_t x111 = x109 + x110 + x55;
    const scalar_t x112 = -x58;
    const scalar_t x113 = -x57;
    const scalar_t x114 = x112 + x113 + x65;
    const scalar_t x115 = -x85 - x87;
    const scalar_t x116 = -x82 - x83;
    const scalar_t x117 = x51 + x52 + x53 - x54;
    const scalar_t x118 = x109 + x117 + x46;
    const scalar_t x119 = x61 + x62 + x63 - x64;
    const scalar_t x120 = x112 + x119 + x57;
    const scalar_t x121 = x69 + x71 + x73 + x74 + x76 + x77 - x78 - x80;
    const scalar_t x122 = x104 + x93;
    const scalar_t x123 = x106 + x95;
    const scalar_t x124 = x110 + x117 + x48;
    const scalar_t x125 = x113 + x119 + x58;
    const scalar_t x126 = lambda * x13;
    const scalar_t x127 = 3 * x126;
    const scalar_t x128 = x13 * x3;
    const scalar_t x129 = x0 * x5;
    const scalar_t x130 = x19 * x9 + x21 * x9;
    const scalar_t x131 = x129 + x130;
    const scalar_t x132 = x15 * x20 + x15 * x22 + x16 * x20 + x16 * x22;
    const scalar_t x133 = x12 + x127 + x128 + x131 + x132;
    const scalar_t x134 = x133 * x26;
    const scalar_t x135 = adjugate[0] * mu;
    const scalar_t x136 = adjugate[3] * x135;
    const scalar_t x137 = adjugate[6] * x135;
    const scalar_t x138 = x136 + x137;
    const scalar_t x139 = adjugate[1] * lambda;
    const scalar_t x140 = adjugate[4] * x139;
    const scalar_t x141 = adjugate[1] * x9;
    const scalar_t x142 = adjugate[4] * x141;
    const scalar_t x143 = x140 + x142;
    const scalar_t x144 = adjugate[7] * x139;
    const scalar_t x145 = adjugate[7] * x141;
    const scalar_t x146 = x144 + x145;
    const scalar_t x147 = x138 + x143 + x146 + x31;
    const scalar_t x148 = adjugate[0] * x3;
    const scalar_t x149 = adjugate[3] * x148;
    const scalar_t x150 = x0 * x47;
    const scalar_t x151 = x19 * x3;
    const scalar_t x152 = x21 * x3;
    const scalar_t x153 = adjugate[6] * x148;
    const scalar_t x154 = x151 + x152 + x153 + x89;
    const scalar_t x155 = x149 + x150 + x154;
    const scalar_t x156 = lambda * x59;
    const scalar_t x157 = 2 * x156;
    const scalar_t x158 = 4 * x60;
    const scalar_t x159 = x15 * x72;
    const scalar_t x160 = x16 * x72;
    const scalar_t x161 = x15 * x75;
    const scalar_t x162 = x16 * x75;
    const scalar_t x163 = adjugate[1] * x72;
    const scalar_t x164 = adjugate[7] * x163;
    const scalar_t x165 = 12 * x34;
    const scalar_t x166 = x157 + x158 + x159 + x160 + x161 + x162 + x164 + x165;
    const scalar_t x167 = adjugate[4] * x163;
    const scalar_t x168 = 12 * x33;
    const scalar_t x169 = x167 + x168;
    const scalar_t x170 = 9 * x126;
    const scalar_t x171 = x13 * x86;
    const scalar_t x172 = x170 + x171;
    const scalar_t x173 = x90 * (x156 + x50 + x61 + x70);
    const scalar_t x174 = x134 + x173;
    const scalar_t x175 = -x137;
    const scalar_t x176 = x136 + x175;
    const scalar_t x177 = -x144 - x145;
    const scalar_t x178 = x143 + x176 + x177 + x94;
    const scalar_t x179 = -x129 + x130;
    const scalar_t x180 = -x127 - x128 + x132 + x179 + x99;
    const scalar_t x181 = x180 * x26;
    const scalar_t x182 = x173 + x181;
    const scalar_t x183 = -x136;
    const scalar_t x184 = x137 + x183;
    const scalar_t x185 = -x140 - x142;
    const scalar_t x186 = -x150;
    const scalar_t x187 = -x170 - x171 + x186;
    const scalar_t x188 = -x149;
    const scalar_t x189 = -x167 - x168 + x188;
    const scalar_t x190 = x151 + x152 - x153 + x89;
    const scalar_t x191 = x149 + x190;
    const scalar_t x192 = x157 + x158 + x159 + x160 + x161 + x162 - x164 - x165;
    const scalar_t x193 = x175 + x183;
    const scalar_t x194 = x150 + x190;
    const scalar_t x195 = lambda * x6;
    const scalar_t x196 = 3 * x195;
    const scalar_t x197 = x3 * x6;
    const scalar_t x198 = x10 * x20 + x10 * x22 + x20 * x8 + x22 * x8;
    const scalar_t x199 = x131 + x18 + x196 + x197 + x198;
    const scalar_t x200 = x199 * x26;
    const scalar_t x201 = adjugate[2] * lambda;
    const scalar_t x202 = adjugate[5] * x201;
    const scalar_t x203 = adjugate[2] * x9;
    const scalar_t x204 = adjugate[5] * x203;
    const scalar_t x205 = x202 + x204;
    const scalar_t x206 = adjugate[8] * x201;
    const scalar_t x207 = adjugate[8] * x203;
    const scalar_t x208 = x206 + x207;
    const scalar_t x209 = x138 + x205 + x208 + x35;
    const scalar_t x210 = lambda * x49;
    const scalar_t x211 = 2 * x210;
    const scalar_t x212 = 4 * x50;
    const scalar_t x213 = x72 * x8;
    const scalar_t x214 = x10 * x72;
    const scalar_t x215 = x75 * x8;
    const scalar_t x216 = x10 * x75;
    const scalar_t x217 = adjugate[2] * x72;
    const scalar_t x218 = adjugate[8] * x217;
    const scalar_t x219 = 12 * x30;
    const scalar_t x220 = x211 + x212 + x213 + x214 + x215 + x216 + x218 + x219;
    const scalar_t x221 = adjugate[5] * x217;
    const scalar_t x222 = 12 * x29;
    const scalar_t x223 = x221 + x222;
    const scalar_t x224 = 9 * x195;
    const scalar_t x225 = x6 * x86;
    const scalar_t x226 = x224 + x225;
    const scalar_t x227 = x90 * (x210 + x51 + x60 + x70);
    const scalar_t x228 = x200 + x227;
    const scalar_t x229 = -x206 - x207;
    const scalar_t x230 = x176 + x205 + x229 + x96;
    const scalar_t x231 = x100 + x179 - x196 - x197 + x198;
    const scalar_t x232 = x231 * x26;
    const scalar_t x233 = x227 + x232;
    const scalar_t x234 = -x202 - x204;
    const scalar_t x235 = x186 - x224 - x225;
    const scalar_t x236 = x188 - x221 - x222;
    const scalar_t x237 = x211 + x212 + x213 + x214 + x215 + x216 - x218 - x219;
    element_diag[0] =
            jacobian_determinant * (x26 * (x56 + x66 + x81 + x84 + x88) + x27 + x45 * (-x24 - x44));
    element_diag[1] = jacobian_determinant * (-x44 * x45 + x92);
    element_diag[2] = jacobian_determinant * (x103 + x45 * x98);
    element_diag[3] = jacobian_determinant * (x102 + x26 * (x111 + x114 + x115 + x116 + x81) +
                                              x45 * (-x101 - x105 - x107 - x108 - x43));
    element_diag[4] = jacobian_determinant *
                      (x102 + x26 * (x115 + x118 + x120 + x121 + x84) + x45 * (-x101 - x98));
    element_diag[5] = jacobian_determinant * (x103 - x45 * x98);
    element_diag[6] = jacobian_determinant * (x44 * x45 + x92);
    element_diag[7] = jacobian_determinant * (x26 * (x116 + x121 + x124 + x125 + x88) + x27 +
                                              x45 * (-x108 - x122 - x123 - x24 - x97));
    element_diag[8] = jacobian_determinant *
                      (x134 + x26 * (x155 + x166 + x169 + x172 + x56) + x45 * (-x133 - x147));
    element_diag[9] = jacobian_determinant * (-x147 * x45 + x174);
    element_diag[10] = jacobian_determinant * (x178 * x45 + x182);
    element_diag[11] = jacobian_determinant * (x181 + x26 * (x111 + x154 + x166 + x187 + x189) +
                                               x45 * (-x105 - x146 - x180 - x184 - x185));
    element_diag[12] = jacobian_determinant *
                       (x181 + x26 * (x118 + x169 + x187 + x191 + x192) + x45 * (-x178 - x180));
    element_diag[13] = jacobian_determinant * (-x178 * x45 + x182);
    element_diag[14] = jacobian_determinant * (x147 * x45 + x174);
    element_diag[15] = jacobian_determinant * (x134 + x26 * (x124 + x172 + x189 + x192 + x194) +
                                               x45 * (-x122 - x133 - x177 - x185 - x193));
    element_diag[16] = jacobian_determinant *
                       (x200 + x26 * (x155 + x220 + x223 + x226 + x66) + x45 * (-x199 - x209));
    element_diag[17] = jacobian_determinant * (-x209 * x45 + x228);
    element_diag[18] = jacobian_determinant * (x230 * x45 + x233);
    element_diag[19] = jacobian_determinant * (x232 + x26 * (x114 + x154 + x220 + x235 + x236) +
                                               x45 * (-x107 - x184 - x208 - x231 - x234));
    element_diag[20] = jacobian_determinant *
                       (x232 + x26 * (x120 + x191 + x223 + x235 + x237) + x45 * (-x230 - x231));
    element_diag[21] = jacobian_determinant * (-x230 * x45 + x233);
    element_diag[22] = jacobian_determinant * (x209 * x45 + x228);
    element_diag[23] = jacobian_determinant * (x200 + x26 * (x125 + x194 + x226 + x236 + x237) +
                                               x45 * (-x123 - x193 - x199 - x229 - x234));
}

#endif  // CU_HEX8_LINEAR_ELASTICITY_INLINE_HPP
