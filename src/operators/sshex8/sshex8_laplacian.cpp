#include "sshex8_laplacian.hpp"

#include "hex8_inline_cpu.hpp"
#include "hex8_laplacian_inline_cpu.hpp"

#include "hex8_quadrature.hpp"
#include "sfem_mask.hpp"
// #include "sshex8_skeleton_offdiag_stencil.hpp"
#include "sshex8_skeleton_stencil.hpp"
#include "stencil3.hpp"
#include "stencil_cg.hpp"
#include "tet4_inline_cpu.hpp"

#include <math.h>
#include <stdio.h>

#include "sshex8.hpp"
#include "sshex8_loops.hpp"

static SFEM_INLINE void hex8_sub_fff_0(const scalar_t *const SFEM_RESTRICT fff,
                                       const scalar_t                      h,
                                       scalar_t *const SFEM_RESTRICT       sub_fff) {
    sub_fff[0] = fff[0] * h;
    sub_fff[1] = fff[1] * h;
    sub_fff[2] = fff[2] * h;
    sub_fff[3] = fff[3] * h;
    sub_fff[4] = fff[4] * h;
    sub_fff[5] = fff[5] * h;
}

// The micro elements' FFF where the macro element's Jacobian is taken constant, from its centre
static SFEM_INLINE void sshex8_affine_micro_fff(const int                           level,
                                                const scalar_t *const SFEM_RESTRICT x,
                                                const scalar_t *const SFEM_RESTRICT y,
                                                const scalar_t *const SFEM_RESTRICT z,
                                                scalar_t *const SFEM_RESTRICT       fff) {
    scalar_t m_fff[6];
    hex8_fff(x, y, z, 0.5, 0.5, 0.5, m_fff);
    hex8_sub_fff_0(m_fff, (scalar_t)1. / level, fff);
}

int sshex8_laplacian_apply_team(const int                         level,
                                const ptrdiff_t                   nelements,
                                idx_t **const SFEM_RESTRICT       elements,
                                geom_t **const SFEM_RESTRICT      points,
                                const real_t *const SFEM_RESTRICT u,
                                real_t *const SFEM_RESTRICT       values) {
    const int       n_qp = q6_n;
    const scalar_t *qx   = q6_x;
    const scalar_t *qy   = q6_y;
    const scalar_t *qz   = q6_z;
    const scalar_t *qw   = q6_w;
    const scalar_t  h    = 1. / level;

    SSHex8Nodes                    nodes(level);
    SSHex8Values<scalar_t, 1>      eu(level);
    SSHex8Values<accumulator_t, 1> v(level);
    scalar_t                       x[8];
    scalar_t                       y[8];
    scalar_t                       z[8];

#pragma omp for
    for (ptrdiff_t e = 0; e < nelements; ++e) {
        nodes.gather(elements, e);
        nodes.coordinates(points, x, y, z);
        eu.gather(nodes, 1, u);
        v.clear();

        sshex8_micro_elements(level, [&](const int xi, const int yi, const int zi, const int *const SFEM_RESTRICT lev) {
            scalar_t      element_u[8];
            accumulator_t element_vector[8] = {0};
            eu.gather_micro(lev, element_u);

            // Translation
            const scalar_t tx = (scalar_t)xi / level;
            const scalar_t ty = (scalar_t)yi / level;
            const scalar_t tz = (scalar_t)zi / level;

            // Quadrature
            for (int k = 0; k < n_qp; k++) {
                scalar_t m_fff[6];
                scalar_t fff[6];
                hex8_fff(x, y, z, h * qx[k] + tx, h * qy[k] + ty, h * qz[k] + tz, m_fff);
                hex8_sub_fff_0(m_fff, h, fff);
                hex8_laplacian_apply_fff(fff, qx[k], qy[k], qz[k], qw[k], element_u, element_vector);
            }

            v.add_micro(lev, element_vector);
        });

        v.scatter(nodes, 1, values);
    }

    return SFEM_SUCCESS;
}

// The plain entry point: one region around sshex8_laplacian_apply_team.
int sshex8_laplacian_apply(const int                         level,
                           const ptrdiff_t                   nelements,
                           idx_t **const SFEM_RESTRICT       elements,
                           geom_t **const SFEM_RESTRICT      points,
                           const real_t *const SFEM_RESTRICT u,
                           real_t *const SFEM_RESTRICT       values) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = sshex8_laplacian_apply_team(level, nelements, elements, points, u, values);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


int affine_sshex8_laplacian_apply(const int                         level,
                                  const ptrdiff_t                   nelements,
                                  idx_t **const SFEM_RESTRICT       elements,
                                  geom_t **const SFEM_RESTRICT      std_hex8_points,
                                  const real_t *const SFEM_RESTRICT u,
                                  real_t *const SFEM_RESTRICT       values) {
#pragma omp parallel
    {
        SSHex8Nodes                    nodes(level);
        SSHex8Values<scalar_t, 1>      eu(level);
        SSHex8Values<accumulator_t, 1> v(level);

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            scalar_t x[8];
            scalar_t y[8];
            scalar_t z[8];
            scalar_t fff[6];
            nodes.gather(elements, e);
            nodes.coordinates(std_hex8_points, x, y, z);
            eu.gather(nodes, 1, u);
            v.clear();

            sshex8_affine_micro_fff(level, x, y, z, fff);

            // assemblying the elemental matrix is much faster
            accumulator_t laplacian_matrix[8 * 8];
            hex8_laplacian_matrix_fff_integral(fff, laplacian_matrix);
            sshex8_apply_element_matrix(level, laplacian_matrix, eu.data[0], v.data[0]);

            v.scatter(nodes, 1, values);
        }
    }

    return SFEM_SUCCESS;
}

int affine_sshex8_laplacian_diag(const int                    level,
                                 const ptrdiff_t              nelements,
                                 idx_t **const SFEM_RESTRICT  elements,
                                 geom_t **const SFEM_RESTRICT std_hex8_points,
                                 real_t *const SFEM_RESTRICT  diag) {
#pragma omp parallel
    {
        SSHex8Nodes                    nodes(level);
        SSHex8Values<accumulator_t, 1> v(level);

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            scalar_t x[8];
            scalar_t y[8];
            scalar_t z[8];
            scalar_t fff[6];
            nodes.gather(elements, e);
            nodes.coordinates(std_hex8_points, x, y, z);
            v.clear();

            sshex8_affine_micro_fff(level, x, y, z, fff);

            accumulator_t laplacian_diag[8];
            hex8_laplacian_diag_fff_integral(fff, laplacian_diag);

            sshex8_micro_elements(level, [&](const int, const int, const int, const int *const SFEM_RESTRICT lev) {
                v.add_micro(lev, laplacian_diag);
            });

            v.scatter(nodes, 1, diag);
        }
    }

    return SFEM_SUCCESS;
}

// The matrix of the micro elements of macro element i, whose eight corners are `elements`
static SFEM_INLINE void sshex8_laplacian_micro_matrix(const int                          level,
                                                      const ptrdiff_t                    i,
                                                      idx_t **const SFEM_RESTRICT        elements,
                                                      geom_t **const SFEM_RESTRICT       points,
                                                      accumulator_t *const SFEM_RESTRICT element_matrix) {
    scalar_t x[8];
    scalar_t y[8];
    scalar_t z[8];
    for (int v = 0; v < 8; v++) {
        const idx_t node = elements[v][i];
        x[v]             = points[0][node];
        y[v]             = points[1][node];
        z[v]             = points[2][node];
    }

    scalar_t fff[6];
    sshex8_affine_micro_fff(level, x, y, z, fff);
    hex8_laplacian_matrix_fff_integral(fff, element_matrix);
}

int sshex8_laplacian_element_matrix(int                           level,
                                    const ptrdiff_t               nelements,
                                    const ptrdiff_t               /*nnodes*/,
                                    idx_t **const SFEM_RESTRICT   elements,
                                    geom_t **const SFEM_RESTRICT  points,
                                    scalar_t *const SFEM_RESTRICT values) {
#pragma omp parallel for
    for (ptrdiff_t i = 0; i < nelements; ++i) {
        sshex8_laplacian_micro_matrix(level, i, elements, points, &values[i * 64]);
    }

    return SFEM_SUCCESS;
}

int sshex8_laplacian_element_matrix_cartesian(int                           level,
                                              const ptrdiff_t               nelements,
                                              const ptrdiff_t               /*nnodes*/,
                                              idx_t **const SFEM_RESTRICT   elements,
                                              geom_t **const SFEM_RESTRICT  points,
                                              scalar_t *const SFEM_RESTRICT values) {
    static const int hex8_to_cartesian[8] = {
            0,
            1,
            3,
            2,  // Bottom
            4,
            5,
            7,
            6  // Top
    };

#pragma omp parallel for
    for (ptrdiff_t i = 0; i < nelements; ++i) {
        accumulator_t element_matrix[8 * 8];
        sshex8_laplacian_micro_matrix(level, i, elements, points, element_matrix);

        // Convert to cartesian matrix
        for (int row = 0; row < 8; row++) {
            for (int col = 0; col < 8; col++) {
                const int idx  = row * 8 + col;
                const int lidx = hex8_to_cartesian[row] * 8 + hex8_to_cartesian[col];
                // Convert to cartesian matrix
                values[i * 64 + lidx] = element_matrix[idx];
            }
        }
    }

    return SFEM_SUCCESS;
}

int affine_sshex8_laplacian_stencil_apply_fff_team(const int                             level,
                                                   const ptrdiff_t                       nelements,
                                                   idx_t **const SFEM_RESTRICT           elements,
                                                   const jacobian_t *const SFEM_RESTRICT g_fff,
                                                   const real_t *const SFEM_RESTRICT     u,
                                                   real_t *const SFEM_RESTRICT           values) {
    const scalar_t h = 1. / level;

    SSHex8Nodes                    nodes(level);
    SSHex8Values<scalar_t, 1>      eu(level);
    SSHex8Values<accumulator_t, 1> v(level);

#pragma omp for
    for (ptrdiff_t e = 0; e < nelements; ++e) {
        nodes.gather(elements, e);
        eu.gather(nodes, 1, u);
        v.clear();

        scalar_t m_fff[6];
        scalar_t fff[6];
        for (int d = 0; d < 6; d++) {
            m_fff[d] = g_fff[e * 6 + d];
        }
        hex8_sub_fff_0(m_fff, h, fff);

        accumulator_t laplacian_matrix[8 * 8];
        hex8_laplacian_matrix_fff_integral(fff, laplacian_matrix);
        scalar_t laplacian_stencil[3 * 3 * 3];
        hex8_matrix_to_stencil(laplacian_matrix, laplacian_stencil);
        sshex8_stencil(level + 1, level + 1, level + 1, laplacian_stencil, eu.data[0], v.data[0]);
        sshex8_surface_stencil(level + 1,
                               level + 1,
                               level + 1,
                               1,
                               level + 1,
                               (level + 1) * (level + 1),
                               laplacian_matrix,
                               eu.data[0],
                               v.data[0]);

        v.scatter(nodes, 1, values);
    }

    return SFEM_SUCCESS;
}

// The plain entry point: one region around affine_sshex8_laplacian_stencil_apply_fff_team.
int affine_sshex8_laplacian_stencil_apply_fff(const int                             level,
                                              const ptrdiff_t                       nelements,
                                              idx_t **const SFEM_RESTRICT           elements,
                                              const jacobian_t *const SFEM_RESTRICT g_fff,
                                              const real_t *const SFEM_RESTRICT     u,
                                              real_t *const SFEM_RESTRICT           values) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = affine_sshex8_laplacian_stencil_apply_fff_team(level, nelements, elements, g_fff, u, values);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


int affine_sshex8_laplacian_bjacobi_fff(const int                             level,
                                        const ptrdiff_t                       nelements,
                                        idx_t **const SFEM_RESTRICT           elements,
                                        const jacobian_t *const SFEM_RESTRICT g_fff,
                                        const uint16_t *const                 count,
                                        const mask_t *const                   mask,
                                        const real_t *const SFEM_RESTRICT     /*diag*/,
                                        const real_t *const SFEM_RESTRICT     rhs,
                                        real_t *const SFEM_RESTRICT           u) {
    const int           nxe             = sshex8_nxe(level);
    const int           levelp2         = level + 2;
    const int           gnxe            = (level + 3) * (level + 3) * (level + 3);
    const int           nn              = level + 3;
    static const real_t over_relaxation = 1;

#pragma omp parallel
    {
        // Allocation per thread
        idx_t    *ev    = (idx_t *)malloc(nxe * sizeof(idx_t));
        scalar_t *eu    = (scalar_t *)calloc(gnxe, sizeof(scalar_t));
        scalar_t *erhs  = (scalar_t *)calloc(gnxe, sizeof(scalar_t));
        scalar_t *r     = (scalar_t *)calloc(gnxe, sizeof(scalar_t));
        scalar_t *p     = (scalar_t *)calloc(gnxe, sizeof(scalar_t));
        scalar_t *Ap    = (scalar_t *)calloc(gnxe, sizeof(scalar_t));
        int      *emask = (int *)calloc(gnxe, sizeof(int));

        accumulator_t laplacian_matrix[8 * 8];
        scalar_t      laplacian_stencil[3 * 3 * 3];

        const scalar_t h = 1. / level;

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            {  // Gather elemental data
                scalar_t fff[6];
                for (int d = 0; d < 6; d++) {
                    fff[d] = g_fff[e * 6 + d] * h;
                }

                // Gather elemental data
                for (int d = 0; d < nxe; d++) {
                    ev[d] = elements[d][e];
                }

                for (int zi = 1; zi < levelp2; zi++) {
                    for (int yi = 1; yi < levelp2; yi++) {
                        for (int xi = 1; xi < levelp2; xi++) {
                            const int   glidx = sshex8_lidx(levelp2, xi, yi, zi);
                            const int   lidx  = sshex8_lidx(level, xi - 1, yi - 1, zi - 1);
                            const idx_t gidx  = ev[lidx];
                            emask[glidx]      = !!(mask[(gidx) / (sizeof(mask_t) * 8)] & (1 << ((gidx) % (sizeof(mask_t) * 8))));
                            erhs[glidx]       = rhs[gidx];
                        }
                    }
                }

                hex8_laplacian_matrix_fff_integral(fff, laplacian_matrix);
                hex8_matrix_to_stencil(laplacian_matrix, laplacian_stencil);
                // FIXME Handle Neumann conditions
            }

            memset(eu, 0, gnxe * sizeof(scalar_t));

            sshex8_stencil_c_cg(10,
                                0,
                                0,
                                // Grid info
                                nn,
                                nn,
                                nn,
                                laplacian_stencil,
                                emask,
                                erhs,
                                // Temps
                                r,
                                p,
                                Ap,
                                // Out
                                eu);

            // Scatter elemental data
            for (int zi = 1; zi < levelp2; zi++) {
                for (int yi = 1; yi < levelp2; yi++) {
                    for (int xi = 1; xi < levelp2; xi++) {
                        int glidx = sshex8_lidx(levelp2, xi, yi, zi);
                        if (emask[glidx]) continue;

                        const int   lidx = sshex8_lidx(level, xi - 1, yi - 1, zi - 1);
                        const idx_t gidx = ev[lidx];

#pragma omp atomic update
                        u[gidx] += over_relaxation * eu[glidx] / count[gidx];
                    }
                }
            }
        }

        // Clean-up
        free(ev);
        free(emask);
        free(eu);
        free(erhs);
        free(r);
        free(p);
        free(Ap);
    }

    return SFEM_SUCCESS;
}
