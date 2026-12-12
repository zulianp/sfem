#ifndef SFEM_MULTISTEP_STRAIN_RATE_KERNELS_HPP
#define SFEM_MULTISTEP_STRAIN_RATE_KERNELS_HPP

// The per-element work of set_multistep_strain_rate (sfem_MultistepStrainRate.hpp): H = sum_k c_k C(x_k) at
// an element's quadrature points, C = F^T F, the states x_k = X + u_k. SFEM_HOST_DEVICE: the host loop and
// the device kernel call the same code. The arguments go by value (pointers to the one memory space).

#include "sfem_base.hpp"
#include "smesh_types.hpp"

namespace sfem {

    /// The most states of a multistep combination (BDF2: 2)
    static constexpr int MSR_MAX_TERMS = 3;

    /// The mesh block, the states and the field: H.data[(c * n_qp + q) * n_elements + e]. pts and ev are the
    /// mesh's SoA buffers' data() as they are, row pointers included, all in the memory the kernel runs in
    /// (smesh keeps a device buffer's row pointers on the device)
    struct MSRView {
        const smesh::geom_t* const* pts{nullptr};
        const idx_t* const*         ev{nullptr};
        int                  terms{0};
        const real_t*        u[MSR_MAX_TERMS]{};
        real_t               c[MSR_MAX_TERMS]{};
        real_t*              H{nullptr};
        int                  n_qp{0};
        ptrdiff_t            n_elements{0};
    };

    SFEM_HOST_DEVICE SFEM_INLINE real_t msr_det3(const real_t* const A) {
        return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
    }

    SFEM_HOST_DEVICE SFEM_INLINE void msr_inv3(const real_t* const A, real_t* const B) {
        const real_t id = 1 / msr_det3(A);
        B[0]            = (A[4] * A[8] - A[5] * A[7]) * id;
        B[1]            = (A[2] * A[7] - A[1] * A[8]) * id;
        B[2]            = (A[1] * A[5] - A[2] * A[4]) * id;
        B[3]            = (A[5] * A[6] - A[3] * A[8]) * id;
        B[4]            = (A[0] * A[8] - A[2] * A[6]) * id;
        B[5]            = (A[2] * A[3] - A[0] * A[5]) * id;
        B[6]            = (A[3] * A[7] - A[4] * A[6]) * id;
        B[7]            = (A[1] * A[6] - A[0] * A[7]) * id;
        B[8]            = (A[0] * A[4] - A[1] * A[3]) * id;
    }

    /// h += c F^T F
    SFEM_HOST_DEVICE SFEM_INLINE void msr_add_cauchy_green(const real_t c, const real_t* const F, real_t* const h) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                real_t a = 0;
                for (int l = 0; l < 3; ++l) a += F[l * 3 + i] * F[l * 3 + j];
                h[i * 3 + j] += c * a;
            }
    }

    /// F = A B (3 x 3, row major)
    SFEM_HOST_DEVICE SFEM_INLINE void msr_mul3(const real_t* const A, const real_t* const B, real_t* const F) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                real_t s = 0;
                for (int l = 0; l < 3; ++l) s += A[i * 3 + l] * B[l * 3 + j];
                F[i * 3 + j] = s;
            }
    }

    /// Writes symmetric h (xx, yy, zz, xy, xz, yz) at point q of element e
    SFEM_HOST_DEVICE SFEM_INLINE void msr_store(const MSRView& v, const ptrdiff_t e, const int q, const real_t* const h) {
        const int SYM[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
        for (int c = 0; c < 6; ++c) v.H[(c * v.n_qp + q) * v.n_elements + e] = h[3 * SYM[c][0] + SYM[c][1]];
    }

    /// TET4 element e (F is constant on a tet: every point the same); 1 if it is not positively oriented
    SFEM_HOST_DEVICE SFEM_INLINE int msr_tet4_element(const MSRView& v, const ptrdiff_t e) {
        const smesh::geom_t* const* const pts = v.pts;
        const idx_t* const* const         ev  = v.ev;

        real_t Dm[9], Dinv[9];
        for (int k = 0; k < 3; ++k)
            for (int d = 0; d < 3; ++d) Dm[d * 3 + k] = (real_t)pts[d][ev[k + 1][e]] - (real_t)pts[d][ev[0][e]];
        if (!(msr_det3(Dm) > 0)) return 1;
        msr_inv3(Dm, Dinv);

        real_t h[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < v.terms; ++k) {
            const real_t* const u = v.u[k];
            real_t              Ds[9], F[9];
            for (int kk = 0; kk < 3; ++kk) {
                const idx_t n0 = ev[0][e], nk = ev[kk + 1][e];
                for (int d = 0; d < 3; ++d) Ds[d * 3 + kk] = ((real_t)pts[d][nk] + u[3 * nk + d]) - ((real_t)pts[d][n0] + u[3 * n0 + d]);
            }
            msr_mul3(Ds, Dinv, F);
            msr_add_cauchy_green(v.c[k], F, h);
        }
        for (int q = 0; q < v.n_qp; ++q) msr_store(v, e, q, h);
        return 0;
    }

    /// dx/dxi at (xi, eta, zeta) of HEX8 corners c in tensor order (sx + 2 sy + 4 sz), J[d * 3 + a]
    SFEM_HOST_DEVICE SFEM_INLINE void msr_hex8_jacobian(const real_t (*const c)[3], const real_t xi, const real_t eta, const real_t zeta, real_t* const J) {
        const real_t w[3][2] = {{1 - xi, xi}, {1 - eta, eta}, {1 - zeta, zeta}};
        for (int d = 0; d < 3; ++d) {
            real_t g0 = 0, g1 = 0, g2 = 0;
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) {
                    g0 += (c[1 + 2 * a + 4 * b][d] - c[0 + 2 * a + 4 * b][d]) * w[1][a] * w[2][b];
                    g1 += (c[a + 2 + 4 * b][d] - c[a + 0 + 4 * b][d]) * w[0][a] * w[2][b];
                    g2 += (c[a + 2 * b + 4][d] - c[a + 2 * b][d]) * w[0][a] * w[1][b];
                }
            J[d * 3 + 0] = g0;
            J[d * 3 + 1] = g1;
            J[d * 3 + 2] = g2;
        }
    }

    /// HEX8 element e at the generated kernels' 2 x 2 x 2 Gauss points: q = qx + 2 qy + 4 qz at (g[qx], g[qy],
    /// g[qz]) on the unit cube, its axes from corner 0 to corners 1, 3 and 4 (the kernels read smesh's corners
    /// in tensor order 0, 1, 3, 2, 4, 5, 7, 6). F = (dx/dxi) (dX/dxi)^-1 of the trilinear map. 1 if the
    /// reference map is not positively oriented at a point (the points before it written).
    SFEM_HOST_DEVICE SFEM_INLINE int msr_hex8_element(const MSRView& v, const ptrdiff_t e) {
        const int    TENSOR[8] = {0, 1, 3, 2, 4, 5, 7, 6};
        const real_t G[2]      = {real_t(0.21132486540518708), real_t(0.78867513459481287)};

        real_t X[8][3];
        for (int t = 0; t < 8; ++t)
            for (int d = 0; d < 3; ++d) X[t][d] = (real_t)v.pts[d][v.ev[TENSOR[t]][e]];

        for (int q = 0; q < 8; ++q) {
            const real_t xi = G[q % 2], eta = G[(q / 2) % 2], zeta = G[q / 4];
            real_t       JX[9], JXinv[9];
            msr_hex8_jacobian(X, xi, eta, zeta, JX);
            if (!(msr_det3(JX) > 0)) return 1;
            msr_inv3(JX, JXinv);

            real_t h[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            for (int k = 0; k < v.terms; ++k) {
                const real_t* const u = v.u[k];
                real_t              x[8][3], Jx[9], F[9];
                for (int t = 0; t < 8; ++t) {
                    const idx_t n = v.ev[TENSOR[t]][e];
                    for (int d = 0; d < 3; ++d) x[t][d] = X[t][d] + u[3 * n + d];
                }
                msr_hex8_jacobian(x, xi, eta, zeta, Jx);
                msr_mul3(Jx, JXinv, F);
                msr_add_cauchy_green(v.c[k], F, h);
            }
            msr_store(v, e, q, h);
        }
        return 0;
    }

}  // namespace sfem

#endif  // SFEM_MULTISTEP_STRAIN_RATE_KERNELS_HPP
