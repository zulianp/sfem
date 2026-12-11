#include "sfem_MultistepStrainRate.hpp"

#include "sfem_Op.hpp"
#include "sfem_PointFields.hpp"
#include "sfem_TimeScheme.hpp"
#include "smesh_mesh.hpp"

#include <cstdio>
#include <string>

namespace sfem {

    namespace {

        const char *const FIELD = "kv_rate_offset";

        SFEM_INLINE real_t det3(const real_t *const A) {
            return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
        }

        SFEM_INLINE void inv3(const real_t *const A, real_t *const B) {
            const real_t id = 1 / det3(A);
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

        // H = sum_k c_k C(x_k) of a TET4 block: F is constant on a tet
        int tet4_block(const TimeScheme &scheme, const smesh::geom_t *const *const pts, const idx_t *const *const ev, PointFields::View &H) {
            static const int SYM[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
            const int        terms     = scheme.multistep_terms();
            const ptrdiff_t  ne        = H.n_elements;
            int              err       = 0;
#pragma omp parallel for reduction(+ : err)
            for (ptrdiff_t e = 0; e < ne; ++e) {
                real_t Dm[9], Dinv[9];
                for (int k = 0; k < 3; ++k)
                    for (int d = 0; d < 3; ++d) Dm[d * 3 + k] = (real_t)pts[d][ev[k + 1][e]] - (real_t)pts[d][ev[0][e]];
                if (!(det3(Dm) > 0)) {
                    err++;
                    continue;
                }
                inv3(Dm, Dinv);

                real_t h[9] = {0};
                for (int k = 0; k < terms; ++k) {
                    const real_t *const u = scheme.multistep_state(k);
                    real_t              Ds[9], F[9];
                    for (int kk = 0; kk < 3; ++kk) {
                        const idx_t n0 = ev[0][e], nk = ev[kk + 1][e];
                        for (int d = 0; d < 3; ++d) {
                            Ds[d * 3 + kk] = ((real_t)pts[d][nk] + u[3 * nk + d]) - ((real_t)pts[d][n0] + u[3 * n0 + d]);
                        }
                    }
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j) {
                            real_t s = 0;
                            for (int l = 0; l < 3; ++l) s += Ds[i * 3 + l] * Dinv[l * 3 + j];
                            F[i * 3 + j] = s;
                        }
                    const real_t c = scheme.multistep_coefficient(k);
                    for (int i = 0; i < 3; ++i)
                        for (int j = 0; j < 3; ++j) {
                            real_t a = 0;
                            for (int l = 0; l < 3; ++l) a += F[l * 3 + i] * F[l * 3 + j];
                            h[i * 3 + j] += c * a;
                        }
                }
                for (int c = 0; c < 6; ++c)
                    for (int q = 0; q < H.n_qp; ++q) H.data[(c * H.n_qp + q) * H.n_elements + e] = h[3 * SYM[c][0] + SYM[c][1]];
            }
            return err;
        }

        // H = sum_k c_k C(x_k) of a HEX8 block at the material's quadrature points: the generated kernels'
        // 2 x 2 x 2 Gauss points, q = qx + 2 qy + 4 qz at (g[qx], g[qy], g[qz]) on the unit cube, the cube's
        // axes from corner 0 to corners 1, 3 and 4 (the kernels read smesh's HEX8 corners in tensor order
        // 0, 1, 3, 2, 4, 5, 7, 6). F = (dx/dxi) (dX/dxi)^-1 of the trilinear map.
        int hex8_block(const TimeScheme &scheme, const smesh::geom_t *const *const pts, const idx_t *const *const ev, PointFields::View &H) {
            static const int    SYM[6][2]   = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
            static const int    TENSOR[8]   = {0, 1, 3, 2, 4, 5, 7, 6};  // corner of the tensor index sx + 2 sy + 4 sz
            static const real_t G[2]        = {real_t(0.21132486540518708), real_t(0.78867513459481287)};
            const int           terms       = scheme.multistep_terms();
            const ptrdiff_t     ne          = H.n_elements;
            int                 err         = 0;

            // dx/dxi at (xi, eta, zeta) of corners c (tensor order), J[d * 3 + a]
            const auto jacobian = [](const real_t (*const c)[3], const real_t xi, const real_t eta, const real_t zeta, real_t *const J) {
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
            };

#pragma omp parallel for reduction(+ : err)
            for (ptrdiff_t e = 0; e < ne; ++e) {
                real_t X[8][3];
                for (int t = 0; t < 8; ++t)
                    for (int d = 0; d < 3; ++d) X[t][d] = (real_t)pts[d][ev[TENSOR[t]][e]];

                for (int q = 0; q < 8; ++q) {
                    const real_t xi = G[q % 2], eta = G[(q / 2) % 2], zeta = G[q / 4];
                    real_t       JX[9], JXinv[9];
                    jacobian(X, xi, eta, zeta, JX);
                    if (!(det3(JX) > 0)) {
                        err++;
                        break;
                    }
                    inv3(JX, JXinv);

                    real_t h[9] = {0};
                    for (int k = 0; k < terms; ++k) {
                        const real_t *const u = scheme.multistep_state(k);
                        real_t              x[8][3], Jx[9], F[9];
                        for (int t = 0; t < 8; ++t) {
                            const idx_t n = ev[TENSOR[t]][e];
                            for (int d = 0; d < 3; ++d) x[t][d] = X[t][d] + u[3 * n + d];
                        }
                        jacobian(x, xi, eta, zeta, Jx);
                        for (int i = 0; i < 3; ++i)
                            for (int j = 0; j < 3; ++j) {
                                real_t s = 0;
                                for (int l = 0; l < 3; ++l) s += Jx[i * 3 + l] * JXinv[l * 3 + j];
                                F[i * 3 + j] = s;
                            }
                        const real_t c = scheme.multistep_coefficient(k);
                        for (int i = 0; i < 3; ++i)
                            for (int j = 0; j < 3; ++j) {
                                real_t a = 0;
                                for (int l = 0; l < 3; ++l) a += F[l * 3 + i] * F[l * 3 + j];
                                h[i * 3 + j] += c * a;
                            }
                    }
                    for (int c = 0; c < 6; ++c) H.data[(c * 8 + q) * ne + e] = h[3 * SYM[c][0] + SYM[c][1]];
                }
            }
            return err;
        }

    }  // namespace

    bool has_multistep_strain_rate(Op &material, Mesh &mesh) {
        auto *fields = dynamic_cast<PointFields *>(&material);
        if (!fields) return false;
        for (size_t b = 0; b < mesh.n_blocks(); ++b) {
            PointFields::View view;
            if (fields->point_field(FIELD, mesh.block(b)->name(), view) == SFEM_SUCCESS) return true;
        }
        return false;
    }

    int set_multistep_strain_rate(Op &material, const TimeScheme &scheme, Mesh &mesh) {
        SFEM_TRACE_SCOPE("set_multistep_strain_rate");

        auto     *fields = dynamic_cast<PointFields *>(&material);
        const int terms  = scheme.multistep_terms();
        if (!fields || terms < 1) {
            fprintf(stderr, "set_multistep_strain_rate: the material's strain rate needs a multistep time scheme (bdf2, backward_euler)\n");
            return SFEM_FAILURE;
        }

        const smesh::geom_t *const *const pts = mesh.points()->data();
        for (size_t b = 0; b < mesh.n_blocks(); ++b) {
            const auto        blk   = mesh.block(b);
            const std::string block = blk->name();
            PointFields::View H;
            if (fields->point_field(FIELD, block, H) != SFEM_SUCCESS) continue;
            const smesh::ElemType type = blk->element_type();
            if (H.n_components != 6 || !(type == smesh::TET4 || (type == smesh::HEX8 && H.n_qp == 8))) {
                fprintf(stderr, "set_multistep_strain_rate: block %s: TET4 or HEX8 only\n", block.c_str());
                return SFEM_FAILURE;
            }
            material.set_value_in_block(block, "kv_shift", scheme.shift());

            // H = sum_k c_k C(x_k) per quadrature point, symmetric: xx, yy, zz, xy, xz, yz
            const auto                elements = blk->elements();
            const idx_t *const *const ev       = elements->data();
            const int                 err      = type == smesh::HEX8 ? hex8_block(scheme, pts, ev, H) : tet4_block(scheme, pts, ev, H);
            if (err) {
                fprintf(stderr, "set_multistep_strain_rate: block %s: %d elements not positively oriented\n", block.c_str(), err);
                return SFEM_FAILURE;
            }
        }
        return SFEM_SUCCESS;
    }

}  // namespace sfem
