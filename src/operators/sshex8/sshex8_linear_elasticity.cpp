#include "sshex8_linear_elasticity.hpp"

#include "sfem_defs.hpp"

#include "hex8_inline_cpu.hpp"
#include "hex8_linear_elasticity_inline_cpu.hpp"
// #include "hex8_quadrature.hpp"
#include "line_quadrature.hpp"
#include "sshex8.hpp"
#include "sshex8_loops.hpp"

#include <math.h>

#ifndef POW3
#define POW3(x) ((x) * (x) * (x))
#endif

#include <stdio.h>
#include <stdlib.h>

// The isoparametric route's quadrature: the rules hex8_linear_elasticity_apply takes for the same
// order, two points for 1 and 2.
static void sshex8_isoparametric_quadrature(int *const n_qp, const scalar_t **const qx, const scalar_t **const qw) {
    int SFEM_HEX8_QUADRATURE_ORDER = 2;
    SFEM_READ_ENV(SFEM_HEX8_QUADRATURE_ORDER, atoi);

    *n_qp = line_q3_n;
    *qx   = line_q3_x;
    *qw   = line_q3_w;
    if (SFEM_HEX8_QUADRATURE_ORDER == 1 || SFEM_HEX8_QUADRATURE_ORDER == 2) {
        *n_qp = line_q2_n;
        *qx   = line_q2_x;
        *qw   = line_q2_w;
    } else if (SFEM_HEX8_QUADRATURE_ORDER == 5) {
        *n_qp = line_q6_n;
        *qx   = line_q6_x;
        *qw   = line_q6_w;
    }
}

int sshex8_linear_elasticity_apply_team(const int                    level,
                                        const ptrdiff_t              nelements,
                                        const ptrdiff_t              /*nnodes*/,
                                        idx_t **const SFEM_RESTRICT  elements,
                                        geom_t **const SFEM_RESTRICT points,
                                        const real_t                 mu,
                                        const real_t                 lambda,
                                        const ptrdiff_t              u_stride,
                                        const real_t *const          ux,
                                        const real_t *const          uy,
                                        const real_t *const          uz,
                                        const ptrdiff_t              out_stride,
                                        real_t *const                outx,
                                        real_t *const                outy,
                                        real_t *const                outz) {
    int             n_qp;
    const scalar_t *qx;
    const scalar_t *qw;
    sshex8_isoparametric_quadrature(&n_qp, &qx, &qw);
    const scalar_t h = 1. / level;

    SSHex8Nodes                    nodes(level);
    SSHex8Values<scalar_t, 3>      eu(level);
    SSHex8Values<accumulator_t, 3> v(level);
    scalar_t                       x[8];
    scalar_t                       y[8];
    scalar_t                       z[8];

#pragma omp for
    for (ptrdiff_t e = 0; e < nelements; ++e) {
        nodes.gather(elements, e);
        nodes.coordinates(points, x, y, z);
        eu.gather(nodes, u_stride, ux, uy, uz);
        v.clear();

        sshex8_micro_elements(level, [&](const int xi, const int yi, const int zi, const int *const SFEM_RESTRICT lev) {
            scalar_t      element_u[24];
            accumulator_t element_out[24] = {0};
            eu.gather_micro(lev, element_u);

            sshex8_at_micro_points(h,
                                   x,
                                   y,
                                   z,
                                   xi,
                                   yi,
                                   zi,
                                   n_qp,
                                   qx,
                                   qw,
                                   [&](const scalar_t *const SFEM_RESTRICT sub_adjugate,
                                       const scalar_t                      sub_determinant,
                                       const scalar_t                      px,
                                       const scalar_t                      py,
                                       const scalar_t                      pz,
                                       const scalar_t                      w) {
                                       hex8_linear_elasticity_apply_adj(mu,
                                                                        lambda,
                                                                        sub_adjugate,
                                                                        sub_determinant,
                                                                        px,
                                                                        py,
                                                                        pz,
                                                                        w,
                                                                        &element_u[0],
                                                                        &element_u[8],
                                                                        &element_u[16],
                                                                        &element_out[0],
                                                                        &element_out[8],
                                                                        &element_out[16]);
                                   });

            v.add_micro(lev, element_out);
        });

        v.scatter(nodes, out_stride, outx, outy, outz);
    }

    return SFEM_SUCCESS;
}

// The plain entry point: one region around sshex8_linear_elasticity_apply_team.
int sshex8_linear_elasticity_apply(const int                    level,
                                   const ptrdiff_t              nelements,
                                   const ptrdiff_t              nnodes,
                                   idx_t **const SFEM_RESTRICT  elements,
                                   geom_t **const SFEM_RESTRICT points,
                                   const real_t                 mu,
                                   const real_t                 lambda,
                                   const ptrdiff_t              u_stride,
                                   const real_t *const          ux,
                                   const real_t *const          uy,
                                   const real_t *const          uz,
                                   const ptrdiff_t              out_stride,
                                   real_t *const                outx,
                                   real_t *const                outy,
                                   real_t *const                outz) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = sshex8_linear_elasticity_apply_team(level, nelements, nnodes, elements, points, mu, lambda, u_stride, ux, uy, uz, out_stride, outx, outy, outz);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}

// The diagonal blocks, packed 00 01 02 11 12 22, of a micro element's 8 nodes: adds a quadrature
// point's. flatten: left to itself gcc calls the kernel once a node, 20% slower.
__attribute__((flatten)) static SFEM_INLINE void hex8_linear_elasticity_block_diag_add(
        const scalar_t                      mu,
        const scalar_t                      lambda,
        const scalar_t *const SFEM_RESTRICT adjugate,
        const scalar_t                      determinant,
        const scalar_t                      qx,
        const scalar_t                      qy,
        const scalar_t                      qz,
        const scalar_t                      qw,
        accumulator_t *const SFEM_RESTRICT  blocks) {
    for (int i = 0; i < 8; i++) {
        scalar_t test_grad[3];
        hex8_ref_shape_grad(i, qx, qy, qz, test_grad);
        linear_elasticity_matrix_sym(mu, lambda, adjugate, determinant, test_grad, test_grad, qw, &blocks[i * 6]);
    }
}

// The diagonal blocks of every micro element at the macro element's Jacobian at each quadrature
// point, as sshex8_linear_elasticity_apply integrates them, added to the packed arrays `out`: the
// six, or three for the entries 00, 11 and 22.
template <typename... Out>
static int sshex8_isoparametric_block_diag(const int                    level,
                                           const ptrdiff_t              nelements,
                                           idx_t **const SFEM_RESTRICT  elements,
                                           geom_t **const SFEM_RESTRICT points,
                                           const real_t                 mu,
                                           const real_t                 lambda,
                                           const ptrdiff_t              out_stride,
                                           Out *const... out) {
    static constexpr int N = sizeof...(Out);
    static_assert(N == 3 || N == 6);
    static constexpr int entries[6] = {0, N == 3 ? 3 : 1, N == 3 ? 5 : 2, 3, 4, 5};

    int             n_qp;
    const scalar_t *qx;
    const scalar_t *qw;
    sshex8_isoparametric_quadrature(&n_qp, &qx, &qw);
    const scalar_t h = 1. / level;

#pragma omp parallel
    {
        SSHex8Nodes                    nodes(level);
        SSHex8Values<accumulator_t, N> v(level);
        scalar_t                       x[8];
        scalar_t                       y[8];
        scalar_t                       z[8];

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            nodes.gather(elements, e);
            nodes.coordinates(points, x, y, z);
            v.clear();

            sshex8_micro_elements(level, [&](const int xi, const int yi, const int zi, const int *const SFEM_RESTRICT lev) {
                accumulator_t blocks[6 * 8] = {0};
                sshex8_at_micro_points(h,
                                       x,
                                       y,
                                       z,
                                       xi,
                                       yi,
                                       zi,
                                       n_qp,
                                       qx,
                                       qw,
                                       [&](const scalar_t *const SFEM_RESTRICT sub_adjugate,
                                           const scalar_t                      sub_determinant,
                                           const scalar_t                      px,
                                           const scalar_t                      py,
                                           const scalar_t                      pz,
                                           const scalar_t                      w) {
                                           hex8_linear_elasticity_block_diag_add(
                                                   mu, lambda, sub_adjugate, sub_determinant, px, py, pz, w, blocks);
                                       });

                accumulator_t element_out[N * 8];
                for (int i = 0; i < 8; i++) {
                    for (int c = 0; c < N; c++) {
                        element_out[c * 8 + i] = blocks[i * 6 + entries[c]];
                    }
                }
                v.add_micro(lev, element_out);
            });

            v.scatter(nodes, out_stride, out...);
        }
    }

    return SFEM_SUCCESS;
}

int sshex8_linear_elasticity_diag(const int                    level,
                                  const ptrdiff_t              nelements,
                                  const ptrdiff_t              /*nnodes*/,
                                  idx_t **const SFEM_RESTRICT  elements,
                                  geom_t **const SFEM_RESTRICT points,
                                  const real_t                 mu,
                                  const real_t                 lambda,
                                  const ptrdiff_t              out_stride,
                                  real_t *const                outx,
                                  real_t *const                outy,
                                  real_t *const                outz) {
    return sshex8_isoparametric_block_diag(level, nelements, elements, points, mu, lambda, out_stride, outx, outy, outz);
}

int sshex8_linear_elasticity_block_diag_sym(const int                    level,
                                            const ptrdiff_t              nelements,
                                            const ptrdiff_t              /*nnodes*/,
                                            idx_t **const SFEM_RESTRICT  elements,
                                            geom_t **const SFEM_RESTRICT points,
                                            const real_t                 mu,
                                            const real_t                 lambda,
                                            const ptrdiff_t              out_stride,
                                            real_t *const                out0,
                                            real_t *const                out1,
                                            real_t *const                out2,
                                            real_t *const                out3,
                                            real_t *const                out4,
                                            real_t *const                out5) {
    return sshex8_isoparametric_block_diag(
            level, nelements, elements, points, mu, lambda, out_stride, out0, out1, out2, out3, out4, out5);
}

// ---------------

int affine_sshex8_linear_elasticity_apply_macro_adjugate_team(const int                             level,
                                                              const ptrdiff_t                       nelements,
                                                              const ptrdiff_t                       nnodes,
                                                              idx_t **const SFEM_RESTRICT           elements,
                                                              geom_t **const SFEM_RESTRICT          points,
                                                              const jacobian_t *const SFEM_RESTRICT macro_adjugate,
                                                              const geom_t *const SFEM_RESTRICT     macro_determinant,
                                                              const real_t                          mu,
                                                              const real_t                          lambda,
                                                              const ptrdiff_t                       u_stride,
                                                              const real_t *const                   ux,
                                                              const real_t *const                   uy,
                                                              const real_t *const                   uz,
                                                              const ptrdiff_t                       out_stride,
                                                              real_t *const                         outx,
                                                              real_t *const                         outy,
                                                              real_t *const                         outz) {
    SFEM_UNUSED(nnodes);
    SFEM_UNUSED(points);
    const scalar_t h = 1. / level;

    return sshex8_symmetric_matrix_apply_team(
            level,
            nelements,
            1,
            elements,
            u_stride,
            ux,
            uy,
            uz,
            out_stride,
            outx,
            outy,
            outz,
            [&](const ptrdiff_t e, const SSHex8Nodes &, scalar_t *const SFEM_RESTRICT element_matrix) {
                scalar_t adjugate[9];
                for (int d = 0; d < 9; d++) {
                    adjugate[d] = (scalar_t)macro_adjugate[e * 9 + d];
                }

                scalar_t sub_adjugate[9];
                scalar_t sub_determinant;
                hex8_sub_adj_0(adjugate, (scalar_t)macro_determinant[e], h, sub_adjugate, &sub_determinant);
                hex8_linear_elasticity_matrix(mu, lambda, sub_adjugate, sub_determinant, element_matrix);
                return element_matrix;
            });
}

// The plain entry point: one region around affine_sshex8_linear_elasticity_apply_macro_adjugate_team.
int affine_sshex8_linear_elasticity_apply_macro_adjugate(const int                             level,
                                                         const ptrdiff_t                       nelements,
                                                         const ptrdiff_t                       nnodes,
                                                         idx_t **const SFEM_RESTRICT           elements,
                                                         geom_t **const SFEM_RESTRICT          points,
                                                         const jacobian_t *const SFEM_RESTRICT macro_adjugate,
                                                         const geom_t *const SFEM_RESTRICT     macro_determinant,
                                                         const real_t                          mu,
                                                         const real_t                          lambda,
                                                         const ptrdiff_t                       u_stride,
                                                         const real_t *const                   ux,
                                                         const real_t *const                   uy,
                                                         const real_t *const                   uz,
                                                         const ptrdiff_t                       out_stride,
                                                         real_t *const                         outx,
                                                         real_t *const                         outy,
                                                         real_t *const                         outz) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = affine_sshex8_linear_elasticity_apply_macro_adjugate_team(level, nelements, nnodes, elements, points, macro_adjugate, macro_determinant, mu, lambda, u_stride, ux, uy, uz, out_stride, outx, outy, outz);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


int affine_sshex8_linear_elasticity_apply(const int                    level,
                                          const ptrdiff_t              nelements,
                                          const ptrdiff_t              /*nnodes*/,
                                          idx_t **const SFEM_RESTRICT  elements,
                                          geom_t **const SFEM_RESTRICT points,
                                          const real_t                 mu,
                                          const real_t                 lambda,
                                          const ptrdiff_t              u_stride,
                                          const real_t *const          ux,
                                          const real_t *const          uy,
                                          const real_t *const          uz,
                                          const ptrdiff_t              out_stride,
                                          real_t *const                outx,
                                          real_t *const                outy,
                                          real_t *const                outz) {
#pragma omp parallel
    sshex8_symmetric_matrix_apply_team(
            level,
            nelements,
            1,
            elements,
            u_stride,
            ux,
            uy,
            uz,
            out_stride,
            outx,
            outy,
            outz,
            [&](const ptrdiff_t, const SSHex8Nodes &nodes, scalar_t *const SFEM_RESTRICT element_matrix) {
                scalar_t x[8];
                scalar_t y[8];
                scalar_t z[8];
                scalar_t sub_adjugate[9];
                scalar_t sub_determinant;
                nodes.coordinates(points, x, y, z);
                sshex8_affine_micro_jacobian(level, x, y, z, sub_adjugate, &sub_determinant);
                hex8_linear_elasticity_matrix(mu, lambda, sub_adjugate, sub_determinant, element_matrix);
                return element_matrix;
            });
    return SFEM_SUCCESS;
}

int affine_sshex8_elasticity_bsr(const int                          level,
                                 const ptrdiff_t                    nelements,
                                 const ptrdiff_t                    /*nnodes*/,
                                 idx_t **const SFEM_RESTRICT        elements,
                                 geom_t **const SFEM_RESTRICT       points,
                                 const real_t                       mu,
                                 const real_t                       lambda,
                                 const count_t *const SFEM_RESTRICT rowptr,
                                 const idx_t *const SFEM_RESTRICT   colidx,
                                 real_t *const SFEM_RESTRICT        values) {
#pragma omp parallel
    {
        SSHex8Nodes nodes(level);
        scalar_t    x[8];
        scalar_t    y[8];
        scalar_t    z[8];
        scalar_t    sub_adjugate[9];
        scalar_t    sub_determinant;

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            nodes.gather(elements, e);
            nodes.coordinates(points, x, y, z);
            sshex8_affine_micro_jacobian(level, x, y, z, sub_adjugate, &sub_determinant);

            scalar_t element_matrix[24 * 24];
            hex8_linear_elasticity_matrix(mu, lambda, sub_adjugate, sub_determinant, element_matrix);

            sshex8_micro_elements(level, [&](const int, const int, const int, const int *const SFEM_RESTRICT lev) {
                idx_t ev[8];
                for (int d = 0; d < 8; d++) {
                    ev[d] = nodes.ev[lev[d]];
                }
                hex8_local_to_global_bsr3(ev, element_matrix, rowptr, colidx, values);
            });
        }
    }

    return SFEM_SUCCESS;
}

int affine_sshex8_linear_elasticity_diag(const int                    level,
                                         const ptrdiff_t              nelements,
                                         const ptrdiff_t              /*nnodes*/,
                                         idx_t **const SFEM_RESTRICT  elements,
                                         geom_t **const SFEM_RESTRICT points,
                                         const real_t                 mu,
                                         const real_t                 lambda,
                                         const ptrdiff_t              out_stride,
                                         real_t *const                outx,
                                         real_t *const                outy,
                                         real_t *const                outz) {
#pragma omp parallel
    {
        SSHex8Nodes                    nodes(level);
        SSHex8Values<accumulator_t, 3> v(level);
        scalar_t                       x[8];
        scalar_t                       y[8];
        scalar_t                       z[8];
        scalar_t                       sub_adjugate[9];
        scalar_t                       sub_determinant;

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            nodes.gather(elements, e);
            nodes.coordinates(points, x, y, z);
            sshex8_affine_micro_jacobian(level, x, y, z, sub_adjugate, &sub_determinant);

            scalar_t element_diag[24];
            hex8_linear_elasticity_diag(mu, lambda, sub_adjugate, sub_determinant, element_diag);

            v.clear();
            sshex8_micro_elements(level, [&](const int, const int, const int, const int *const SFEM_RESTRICT lev) {
                v.add_micro(lev, element_diag);
            });
            v.scatter(nodes, out_stride, outx, outy, outz);
        }
    }

    return SFEM_SUCCESS;
}

int affine_sshex8_linear_elasticity_block_diag_sym(const int                    level,
                                                   const ptrdiff_t              nelements,
                                                   const ptrdiff_t              /*nnodes*/,
                                                   idx_t **const SFEM_RESTRICT  elements,
                                                   geom_t **const SFEM_RESTRICT points,
                                                   const real_t                 mu,
                                                   const real_t                 lambda,
                                                   const ptrdiff_t              out_stride,
                                                   real_t *const                out0,
                                                   real_t *const                out1,
                                                   real_t *const                out2,
                                                   real_t *const                out3,
                                                   real_t *const                out4,
                                                   real_t *const                out5) {
    int             n_qp;
    const scalar_t *qx;
    const scalar_t *qw;
    sshex8_isoparametric_quadrature(&n_qp, &qx, &qw);

#pragma omp parallel
    {
        SSHex8Nodes                    nodes(level);
        SSHex8Values<accumulator_t, 6> v(level);
        scalar_t                       x[8];
        scalar_t                       y[8];
        scalar_t                       z[8];
        scalar_t                       sub_adjugate[9];
        scalar_t                       sub_determinant;

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            nodes.gather(elements, e);
            nodes.coordinates(points, x, y, z);
            sshex8_affine_micro_jacobian(level, x, y, z, sub_adjugate, &sub_determinant);

            accumulator_t blocks[6 * 8] = {0};
            for (int kz = 0; kz < n_qp; kz++) {
                for (int ky = 0; ky < n_qp; ky++) {
                    for (int kx = 0; kx < n_qp; kx++) {
                        hex8_linear_elasticity_block_diag_add(mu,
                                                              lambda,
                                                              sub_adjugate,
                                                              sub_determinant,
                                                              qx[kx],
                                                              qx[ky],
                                                              qx[kz],
                                                              qw[kx] * qw[ky] * qw[kz],
                                                              blocks);
                    }
                }
            }

            accumulator_t element_out[6 * 8];
            for (int i = 0; i < 8; i++) {
                for (int c = 0; c < 6; c++) {
                    element_out[c * 8 + i] = blocks[i * 6 + c];
                }
            }

            v.clear();
            sshex8_micro_elements(level, [&](const int, const int, const int, const int *const SFEM_RESTRICT lev) {
                v.add_micro(lev, element_out);
            });
            v.scatter(nodes, out_stride, out0, out1, out2, out3, out4, out5);
        }
    }

    return SFEM_SUCCESS;
}

// The matrix of the micro elements of macro element i, whose eight corners are `elements`
static SFEM_INLINE void sshex8_linear_elasticity_micro_matrix(const int                     level,
                                                              const ptrdiff_t               i,
                                                              idx_t **const SFEM_RESTRICT   elements,
                                                              geom_t **const SFEM_RESTRICT  points,
                                                              const scalar_t                mu,
                                                              const scalar_t                lambda,
                                                              scalar_t *const SFEM_RESTRICT element_matrix) {
    scalar_t x[8];
    scalar_t y[8];
    scalar_t z[8];
    for (int v = 0; v < 8; v++) {
        const idx_t node = elements[v][i];
        x[v]             = points[0][node];
        y[v]             = points[1][node];
        z[v]             = points[2][node];
    }

    scalar_t sub_adjugate[9];
    scalar_t sub_determinant;
    sshex8_affine_micro_jacobian(level, x, y, z, sub_adjugate, &sub_determinant);
    hex8_linear_elasticity_matrix(mu, lambda, sub_adjugate, sub_determinant, element_matrix);
}

int sshex8_linear_elasticity_element_matrix(int                           level,
                                            const ptrdiff_t               nelements,
                                            const ptrdiff_t               nnodes,
                                            idx_t **const SFEM_RESTRICT   elements,
                                            geom_t **const SFEM_RESTRICT  points,
                                            const real_t                  mu,
                                            const real_t                  lambda,
                                            scalar_t *const SFEM_RESTRICT values) {
    SFEM_UNUSED(nnodes);

#pragma omp parallel for
    for (ptrdiff_t i = 0; i < nelements; ++i) {
        sshex8_linear_elasticity_micro_matrix(level, i, elements, points, mu, lambda, &values[i * 24 * 24]);
    }

    return SFEM_SUCCESS;
}

int sshex8_linear_elasticity_element_matrix_cartesian(int                           level,
                                                      const ptrdiff_t               nelements,
                                                      const ptrdiff_t               nnodes,
                                                      idx_t **const SFEM_RESTRICT   elements,
                                                      geom_t **const SFEM_RESTRICT  points,
                                                      const real_t                  mu,
                                                      const real_t                  lambda,
                                                      scalar_t *const SFEM_RESTRICT values) {
    SFEM_UNUSED(nnodes);

    // Standard HEX8 -> cartesian bit-ordering (x + 2*y + 4*z)
    static const int hex8_to_cartesian[8] = {0, 1, 3, 2, 4, 5, 7, 6};

#pragma omp parallel for
    for (ptrdiff_t i = 0; i < nelements; ++i) {
        scalar_t element_matrix[24 * 24];
        sshex8_linear_elasticity_micro_matrix(level, i, elements, points, mu, lambda, element_matrix);

        scalar_t *const SFEM_RESTRICT out = &values[i * 24 * 24];
        for (int row_c = 0; row_c < 3; row_c++) {
            for (int row_n = 0; row_n < 8; row_n++) {
                for (int col_c = 0; col_c < 3; col_c++) {
                    for (int col_n = 0; col_n < 8; col_n++) {
                        const int std_idx  = (row_c * 8 + row_n) * 24 + (col_c * 8 + col_n);
                        const int cart_idx = (row_c * 8 + hex8_to_cartesian[row_n]) * 24 +
                                             (col_c * 8 + hex8_to_cartesian[col_n]);
                        out[cart_idx] = element_matrix[std_idx];
                    }
                }
            }
        }
    }

    return SFEM_SUCCESS;
}

int sshex8_linear_elasticity_objective_steps(int                               level,
                                             const ptrdiff_t                   nelements,
                                             const ptrdiff_t                   stride,
                                             const ptrdiff_t                   /*nnodes*/,
                                             idx_t **const SFEM_RESTRICT       elements,
                                             geom_t **const SFEM_RESTRICT      points,
                                             const real_t                      mu,
                                             const real_t                      lambda,
                                             const ptrdiff_t                   u_stride,
                                             const real_t *const SFEM_RESTRICT ux,
                                             const real_t *const SFEM_RESTRICT uy,
                                             const real_t *const SFEM_RESTRICT uz,
                                             const ptrdiff_t                   inc_stride,
                                             const real_t *const SFEM_RESTRICT incx,
                                             const real_t *const SFEM_RESTRICT incy,
                                             const real_t *const SFEM_RESTRICT incz,
                                             const int                         nsteps,
                                             const real_t *const SFEM_RESTRICT steps,
                                             real_t *const SFEM_RESTRICT       out) {
    return sshex8_objective_steps(
            level,
            nelements,
            stride,
            elements,
            points,
            u_stride,
            ux,
            uy,
            uz,
            inc_stride,
            incx,
            incy,
            incz,
            nsteps,
            steps,
            out,
            [&](const scalar_t *const SFEM_RESTRICT adjugate,
                const scalar_t                      determinant,
                const scalar_t                      qx,
                const scalar_t                      qy,
                const scalar_t                      qz,
                const scalar_t                      qw,
                const scalar_t *const SFEM_RESTRICT element_ux,
                const scalar_t *const SFEM_RESTRICT element_uy,
                const scalar_t *const SFEM_RESTRICT element_uz,
                scalar_t *const SFEM_RESTRICT       sum) {
                hex8_linear_elasticity_objective_at_qp(
                        adjugate, determinant, qx, qy, qz, qw, mu, lambda, element_ux, element_uy, element_uz, sum);
            });
}
