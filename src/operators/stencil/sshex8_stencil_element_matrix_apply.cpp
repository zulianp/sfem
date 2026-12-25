#include "sshex8_stencil_element_matrix_apply.hpp"

#include "packed_elements.hpp"
#include "sshex8.hpp"
#include "sshex8_skeleton_stencil.hpp"
#include "stencil3.hpp"

#include <math.h>
#include <string.h>

#define SSHEX8_LINEAR_ELASTICITY_TENSOR_COEFFS 81

int sshex8_stencil_element_matrix_apply_team(const int                           level,
                                        const ptrdiff_t                     nelements,
                                        idx_t **const SFEM_RESTRICT         elements,
                                        const scalar_t *const SFEM_RESTRICT g_element_matrix,
                                        const real_t *const SFEM_RESTRICT   u,
                                        real_t *const SFEM_RESTRICT         values) {
    const int nxe  = sshex8_nxe(level);

    {
        // Allocation per thread
        scalar_t      *eu = (scalar_t *)malloc(nxe * sizeof(scalar_t));
        idx_t         *ev = (idx_t *)malloc(nxe * sizeof(idx_t));
        accumulator_t *v  = (accumulator_t *)malloc(nxe * sizeof(accumulator_t));

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            {
                // Gather elemental data
                for (int d = 0; d < nxe; d++) {
                    ev[d] = elements[d][e];
                }

                for (int d = 0; d < nxe; d++) {
                    eu[d] = u[ev[d]];
                    assert(eu[d] == eu[d]);
                }

                memset(v, 0, nxe * sizeof(accumulator_t));
            }

            const scalar_t *const element_matrix = &g_element_matrix[e * 64];

            scalar_t laplacian_stencil[3 * 3 * 3];
            hex8_matrix_to_stencil(element_matrix, laplacian_stencil);
            sshex8_stencil(
                // count
                level + 1, level + 1, level + 1, 
                // buffers
                laplacian_stencil, eu, v);
            
            sshex8_surface_stencil(
                    // count
                    level + 1, level + 1, level + 1, 
                    // stide
                    1, level + 1, (level + 1) * (level + 1), 
                    // buffers
                    element_matrix, eu, v);

            {
                // Scatter elemental data
                for (int d = 0; d < nxe; d++) {
                    assert(v[d] == v[d]);
#pragma omp atomic update
                    values[ev[d]] += v[d];
                }
            }
        }

        // Clean-up
        free(ev);
        free(eu);
        free(v);
    }

    return SFEM_SUCCESS;
}

// The plain entry point: one region around sshex8_stencil_element_matrix_apply_team.
int sshex8_stencil_element_matrix_apply(const int                           level,
                                        const ptrdiff_t                     nelements,
                                        idx_t **const SFEM_RESTRICT         elements,
                                        const scalar_t *const SFEM_RESTRICT g_element_matrix,
                                        const real_t *const SFEM_RESTRICT   u,
                                        real_t *const SFEM_RESTRICT         values) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = sshex8_stencil_element_matrix_apply_team(level, nelements, elements, g_element_matrix, u, values);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


int sshex8_stencil_element_matrix_apply_hyteg_team(const int                           level,
                                              const ptrdiff_t                     nelements,
                                              idx_t **const SFEM_RESTRICT         elements,
                                              const scalar_t *const SFEM_RESTRICT g_element_matrix,
                                              const scalar_t *const SFEM_RESTRICT g_stencil,
                                              const real_t *const SFEM_RESTRICT   u,
                                              real_t *const SFEM_RESTRICT         values) {
    const int nxe = sshex8_nxe(level);

    {
        // calloc: GCC cannot see the element loop fill all nxe entries before the stencil reads them.
        scalar_t      *eu = (scalar_t *)calloc(nxe, sizeof(scalar_t));
        idx_t         *ev = (idx_t *)malloc(nxe * sizeof(idx_t));
        accumulator_t *v  = (accumulator_t *)malloc(nxe * sizeof(accumulator_t));

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            for (int d = 0; d < nxe; d++) {
                ev[d] = elements[d][e];
            }

            for (int d = 0; d < nxe; d++) {
                eu[d] = u[ev[d]];
                assert(eu[d] == eu[d]);
            }

            memset(v, 0, nxe * sizeof(accumulator_t));

            const scalar_t *const element_matrix = &g_element_matrix[e * 64];
            const scalar_t *const stencil        = &g_stencil[e * 27];
            scalar_t             laplacian_stencil[3 * 3 * 3];
            for (int d = 0; d < 3 * 3 * 3; ++d) {
                laplacian_stencil[d] = stencil[d];
            }

            sshex8_stencil(
                    level + 1,
                    level + 1,
                    level + 1,
                    laplacian_stencil,
                    eu,
                    v);

            sshex8_surface_stencil(
                    level + 1,
                    level + 1,
                    level + 1,
                    1,
                    level + 1,
                    (level + 1) * (level + 1),
                    element_matrix,
                    eu,
                    v);

            for (int d = 0; d < nxe; d++) {
                assert(v[d] == v[d]);
#pragma omp atomic update
                values[ev[d]] += v[d];
            }
        }

        free(ev);
        free(eu);
        free(v);
    }

    return SFEM_SUCCESS;
}

// The plain entry point: one region around sshex8_stencil_element_matrix_apply_hyteg_team.
int sshex8_stencil_element_matrix_apply_hyteg(const int                           level,
                                              const ptrdiff_t                     nelements,
                                              idx_t **const SFEM_RESTRICT         elements,
                                              const scalar_t *const SFEM_RESTRICT g_element_matrix,
                                              const scalar_t *const SFEM_RESTRICT g_stencil,
                                              const real_t *const SFEM_RESTRICT   u,
                                              real_t *const SFEM_RESTRICT         values) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = sshex8_stencil_element_matrix_apply_hyteg_team(level, nelements, elements, g_element_matrix, g_stencil, u, values);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


int sshex8_stencil_element_matrix_apply3_team(const int                           level,
                                         const ptrdiff_t                     nelements,
                                         idx_t **const SFEM_RESTRICT         elements,
                                         const scalar_t *const SFEM_RESTRICT g_element_matrix,
                                         const ptrdiff_t                     u_stride,
                                         const real_t *const SFEM_RESTRICT   ux,
                                         const real_t *const SFEM_RESTRICT   uy,
                                         const real_t *const SFEM_RESTRICT   uz,
                                         const ptrdiff_t                     out_stride,
                                         real_t *const SFEM_RESTRICT         outx,
                                         real_t *const SFEM_RESTRICT         outy,
                                         real_t *const SFEM_RESTRICT         outz) {
    const int nxe = sshex8_nxe(level);
    const int txe = sshex8_txe(level);

    {
        scalar_t *eu[3];
        scalar_t *v[3];

        for (int d = 0; d < 3; d++) {
            eu[d] = (scalar_t *)malloc(nxe * sizeof(scalar_t));
            v[d]  = (scalar_t *)malloc(nxe * sizeof(scalar_t));
        }

        idx_t    *ev = (idx_t *)malloc(nxe * sizeof(idx_t));
        scalar_t *X  = (scalar_t *)malloc(txe * 24 * sizeof(scalar_t));
        scalar_t *Y  = (scalar_t *)malloc(txe * 24 * sizeof(scalar_t));

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            for (int d = 0; d < nxe; d++) {
                ev[d] = elements[d][e];
            }

            for (int d = 0; d < nxe; d++) {
                const ptrdiff_t idx = ev[d] * u_stride;
                eu[0][d]           = ux[idx];
                eu[1][d]           = uy[idx];
                eu[2][d]           = uz[idx];
                assert(eu[0][d] == eu[0][d]);
                assert(eu[1][d] == eu[1][d]);
                assert(eu[2][d] == eu[2][d]);
            }

            sshex8_SoA_pack_elements(level, eu, X);
            packed_elements_matmul_sym(24, txe, 24, &g_element_matrix[e * 24 * 24], X, Y);

            for (int d = 0; d < 3; d++) {
                memset(v[d], 0, nxe * sizeof(scalar_t));
            }

            sshex8_SoA_unpack_add_elements(level, Y, v);

            for (int d = 0; d < nxe; d++) {
                const ptrdiff_t idx = ev[d] * out_stride;

#pragma omp atomic update
                outx[idx] += v[0][d];

#pragma omp atomic update
                outy[idx] += v[1][d];

#pragma omp atomic update
                outz[idx] += v[2][d];
            }
        }

        free(ev);
        free(X);
        free(Y);

        for (int d = 0; d < 3; d++) {
            free(eu[d]);
            free(v[d]);
        }
    }

    return SFEM_SUCCESS;
}

// The plain entry point: one region around sshex8_stencil_element_matrix_apply3_team.
int sshex8_stencil_element_matrix_apply3(const int                           level,
                                         const ptrdiff_t                     nelements,
                                         idx_t **const SFEM_RESTRICT         elements,
                                         const scalar_t *const SFEM_RESTRICT g_element_matrix,
                                         const ptrdiff_t                     u_stride,
                                         const real_t *const SFEM_RESTRICT   ux,
                                         const real_t *const SFEM_RESTRICT   uy,
                                         const real_t *const SFEM_RESTRICT   uz,
                                         const ptrdiff_t                     out_stride,
                                         real_t *const SFEM_RESTRICT         outx,
                                         real_t *const SFEM_RESTRICT         outy,
                                         real_t *const SFEM_RESTRICT         outz) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = sshex8_stencil_element_matrix_apply3_team(level, nelements, elements, g_element_matrix, u_stride, ux, uy, uz, out_stride, outx, outy, outz);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}


static SFEM_INLINE int sshex8_hex8_node(const int x, const int y, const int z) {
    return x + 2 * y + 4 * z;
}

static SFEM_INLINE int sshex8_category(const int cx, const int cy, const int cz) { return cx + 3 * cy + 9 * cz; }

static SFEM_INLINE int sshex8_offset(const int dx, const int dy, const int dz) {
    return (dx + 1) + 3 * (dy + 1) + 9 * (dz + 1);
}

static void sshex8_linear_elasticity_matrix_to_category_stencils(
        const scalar_t *const SFEM_RESTRICT element_matrix,
        scalar_t *const SFEM_RESTRICT       category_stencils) {
    memset(category_stencils, 0, 27 * 27 * 9 * sizeof(scalar_t));

    for (int cz = 0; cz < 3; ++cz) {
        for (int cy = 0; cy < 3; ++cy) {
            for (int cx = 0; cx < 3; ++cx) {
                const int cat = sshex8_category(cx, cy, cz);

                for (int sz = -1; sz <= 0; ++sz) {
                    if ((cz == 0 && sz == -1) || (cz == 2 && sz == 0)) continue;

                    for (int sy = -1; sy <= 0; ++sy) {
                        if ((cy == 0 && sy == -1) || (cy == 2 && sy == 0)) continue;

                        for (int sx = -1; sx <= 0; ++sx) {
                            if ((cx == 0 && sx == -1) || (cx == 2 && sx == 0)) continue;

                            const int row_node = sshex8_hex8_node(-sx, -sy, -sz);

                            for (int vz = 0; vz <= 1; ++vz) {
                                const int dz = sz + vz;
                                for (int vy = 0; vy <= 1; ++vy) {
                                    const int dy = sy + vy;
                                    for (int vx = 0; vx <= 1; ++vx) {
                                        const int dx       = sx + vx;
                                        const int off      = sshex8_offset(dx, dy, dz);
                                        const int col_node = sshex8_hex8_node(vx, vy, vz);
                                        scalar_t *const SFEM_RESTRICT block = &category_stencils[(cat * 27 + off) * 9];

                                        for (int co = 0; co < 3; ++co) {
                                            const scalar_t *const SFEM_RESTRICT row =
                                                    &element_matrix[(co * 8 + row_node) * 24];
                                            for (int ci = 0; ci < 3; ++ci) {
                                                block[co * 3 + ci] += row[ci * 8 + col_node];
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

int sshex8_linear_elasticity_element_matrix_to_category_stencils(
        const ptrdiff_t                     nelements,
        const scalar_t *const SFEM_RESTRICT g_element_matrix,
        scalar_t *const SFEM_RESTRICT       g_category_stencils) {
#pragma omp parallel for
    for (ptrdiff_t e = 0; e < nelements; ++e) {
        sshex8_linear_elasticity_matrix_to_category_stencils(&g_element_matrix[e * 24 * 24],
                                                             &g_category_stencils[e * 27 * 27 * 9]);
    }

    return SFEM_SUCCESS;
}

static void sshex8_linear_elasticity_apply_interior_stencil_global(
        const int                           level,
        const ptrdiff_t                     element,
        idx_t **const SFEM_RESTRICT         elements,
        const scalar_t *const SFEM_RESTRICT category_stencils,
        const ptrdiff_t                     u_stride,
        const real_t *const SFEM_RESTRICT   ux,
        const real_t *const SFEM_RESTRICT   uy,
        const real_t *const SFEM_RESTRICT   uz,
        const ptrdiff_t                     out_stride,
        real_t *const SFEM_RESTRICT         outx,
        real_t *const SFEM_RESTRICT         outy,
        real_t *const SFEM_RESTRICT         outz) {
    if (level <= 1) {
        return;
    }

    const int Lp1     = level + 1;
    const int zstride = Lp1 * Lp1;
    const scalar_t *const SFEM_RESTRICT stencil = &category_stencils[sshex8_category(1, 1, 1) * 27 * 9];

#define SSHEX8_ELASTICITY_LOAD_BLOCK(name_, dx_, dy_, dz_)                                           \
    const int name_##_offset = (dx_) + (dy_) * Lp1 + (dz_) * zstride;                                \
    const scalar_t *const SFEM_RESTRICT name_##_block = &stencil[sshex8_offset(dx_, dy_, dz_) * 9];  \
    const scalar_t name_##_00 = name_##_block[0];                                                    \
    const scalar_t name_##_01 = name_##_block[1];                                                    \
    const scalar_t name_##_02 = name_##_block[2];                                                    \
    const scalar_t name_##_10 = name_##_block[3];                                                    \
    const scalar_t name_##_11 = name_##_block[4];                                                    \
    const scalar_t name_##_12 = name_##_block[5];                                                    \
    const scalar_t name_##_20 = name_##_block[6];                                                    \
    const scalar_t name_##_21 = name_##_block[7];                                                    \
    const scalar_t name_##_22 = name_##_block[8]

    SSHEX8_ELASTICITY_LOAD_BLOCK(bmmm, -1, -1, -1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bcmm, 0, -1, -1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bpmm, 1, -1, -1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bmcm, -1, 0, -1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bccm, 0, 0, -1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bpcm, 1, 0, -1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bmpm, -1, 1, -1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bcpm, 0, 1, -1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bppm, 1, 1, -1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bmmc, -1, -1, 0);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bcmc, 0, -1, 0);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bpmc, 1, -1, 0);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bmcc, -1, 0, 0);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bccc, 0, 0, 0);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bpcc, 1, 0, 0);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bmpc, -1, 1, 0);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bcpc, 0, 1, 0);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bppc, 1, 1, 0);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bmmp, -1, -1, 1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bcmp, 0, -1, 1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bpmp, 1, -1, 1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bmcp, -1, 0, 1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bccp, 0, 0, 1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bpcp, 1, 0, 1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bmpp, -1, 1, 1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bcpp, 0, 1, 1);
    SSHEX8_ELASTICITY_LOAD_BLOCK(bppp, 1, 1, 1);

#define SSHEX8_ELASTICITY_APPLY_BLOCK(name_)                         \
    do {                                                             \
        const idx_t gid = elements[idx + name_##_offset][element];   \
        const ptrdiff_t uidx = gid * u_stride;                       \
        const scalar_t u0 = ux[uidx];                                \
        const scalar_t u1 = uy[uidx];                                \
        const scalar_t u2 = uz[uidx];                                \
        acc0 += name_##_00 * u0 + name_##_01 * u1 + name_##_02 * u2; \
        acc1 += name_##_10 * u0 + name_##_11 * u1 + name_##_12 * u2; \
        acc2 += name_##_20 * u0 + name_##_21 * u1 + name_##_22 * u2; \
    } while (0)

#define SSHEX8_ELASTICITY_APPLY_ALL(apply_) \
    apply_(bmmm);                           \
    apply_(bcmm);                           \
    apply_(bpmm);                           \
    apply_(bmcm);                           \
    apply_(bccm);                           \
    apply_(bpcm);                           \
    apply_(bmpm);                           \
    apply_(bcpm);                           \
    apply_(bppm);                           \
    apply_(bmmc);                           \
    apply_(bcmc);                           \
    apply_(bpmc);                           \
    apply_(bmcc);                           \
    apply_(bccc);                           \
    apply_(bpcc);                           \
    apply_(bmpc);                           \
    apply_(bcpc);                           \
    apply_(bppc);                           \
    apply_(bmmp);                           \
    apply_(bcmp);                           \
    apply_(bpmp);                           \
    apply_(bmcp);                           \
    apply_(bccp);                           \
    apply_(bpcp);                           \
    apply_(bmpp);                           \
    apply_(bcpp);                           \
    apply_(bppp)

    for (int zi = 1; zi < level; ++zi) {
        for (int yi = 1; yi < level; ++yi) {
            int idx = 1 + yi * Lp1 + zi * zstride;
            for (int xi = 1; xi < level; ++xi, ++idx) {
                scalar_t acc0 = 0, acc1 = 0, acc2 = 0;

                SSHEX8_ELASTICITY_APPLY_ALL(SSHEX8_ELASTICITY_APPLY_BLOCK);

                const idx_t gid = elements[idx][element];
                const ptrdiff_t outidx = gid * out_stride;
                outx[outidx] += acc0;
                outy[outidx] += acc1;
                outz[outidx] += acc2;
            }
        }
    }

#undef SSHEX8_ELASTICITY_APPLY_ALL
#undef SSHEX8_ELASTICITY_APPLY_BLOCK
#undef SSHEX8_ELASTICITY_LOAD_BLOCK
}

static void sshex8_linear_elasticity_apply_boundary_stencils(
        const int                           level,
        const scalar_t *const SFEM_RESTRICT category_stencils,
        scalar_t **const SFEM_RESTRICT      eu,
        scalar_t **const SFEM_RESTRICT      v) {
    const int                     Lp1     = level + 1;
    const int                     zstride = Lp1 * Lp1;
    const scalar_t *const SFEM_RESTRICT eu0     = eu[0];
    const scalar_t *const SFEM_RESTRICT eu1     = eu[1];
    const scalar_t *const SFEM_RESTRICT eu2     = eu[2];
    scalar_t *const SFEM_RESTRICT       v0      = v[0];
    scalar_t *const SFEM_RESTRICT       v1      = v[1];
    scalar_t *const SFEM_RESTRICT       v2      = v[2];

    for (int cz = 0; cz < 3; ++cz) {
        const int zi_begin = cz == 0 ? 0 : (cz == 1 ? 1 : level);
        const int zi_end   = cz == 0 ? 0 : (cz == 1 ? level - 1 : level);
        const int dz_begin = cz == 0 ? 0 : -1;
        const int dz_end   = cz == 2 ? 0 : 1;

        for (int cy = 0; cy < 3; ++cy) {
            const int yi_begin = cy == 0 ? 0 : (cy == 1 ? 1 : level);
            const int yi_end   = cy == 0 ? 0 : (cy == 1 ? level - 1 : level);
            const int dy_begin = cy == 0 ? 0 : -1;
            const int dy_end   = cy == 2 ? 0 : 1;

            for (int cx = 0; cx < 3; ++cx) {
                if (cx == 1 && cy == 1 && cz == 1) {
                    continue;
                }

                const int xi_begin = cx == 0 ? 0 : (cx == 1 ? 1 : level);
                const int xi_end   = cx == 0 ? 0 : (cx == 1 ? level - 1 : level);
                const int dx_begin = cx == 0 ? 0 : -1;
                const int dx_end   = cx == 2 ? 0 : 1;
                const int cat      = sshex8_category(cx, cy, cz);

                for (int zi = zi_begin; zi <= zi_end; ++zi) {
                    for (int yi = yi_begin; yi <= yi_end; ++yi) {
                        for (int xi = xi_begin; xi <= xi_end; ++xi) {
                            const int idx = xi + yi * Lp1 + zi * zstride;
                            scalar_t  acc0 = 0, acc1 = 0, acc2 = 0;

                            for (int dz = dz_begin; dz <= dz_end; ++dz) {
                                for (int dy = dy_begin; dy <= dy_end; ++dy) {
                                    for (int dx = dx_begin; dx <= dx_end; ++dx) {
                                        const int nidx = (xi + dx) + (yi + dy) * Lp1 + (zi + dz) * zstride;
                                        const scalar_t *const SFEM_RESTRICT block =
                                                &category_stencils[(cat * 27 + sshex8_offset(dx, dy, dz)) * 9];
                                        const scalar_t u0 = eu0[nidx];
                                        const scalar_t u1 = eu1[nidx];
                                        const scalar_t u2 = eu2[nidx];

                                        acc0 += block[0] * u0 + block[1] * u1 + block[2] * u2;
                                        acc1 += block[3] * u0 + block[4] * u1 + block[5] * u2;
                                        acc2 += block[6] * u0 + block[7] * u1 + block[8] * u2;
                                    }
                                }
                            }

                            v0[idx] += acc0;
                            v1[idx] += acc1;
                            v2[idx] += acc2;
                        }
                    }
                }
            }
        }
    }
}

static void sshex8_linear_elasticity_zero_boundary(
        const int                      level,
        scalar_t **const SFEM_RESTRICT v) {
    const int               Lp1     = level + 1;
    const int               zstride = Lp1 * Lp1;
    scalar_t *const SFEM_RESTRICT v0 = v[0];
    scalar_t *const SFEM_RESTRICT v1 = v[1];
    scalar_t *const SFEM_RESTRICT v2 = v[2];

    for (int cz = 0; cz < 3; ++cz) {
        const int zi_begin = cz == 0 ? 0 : (cz == 1 ? 1 : level);
        const int zi_end   = cz == 0 ? 0 : (cz == 1 ? level - 1 : level);

        for (int cy = 0; cy < 3; ++cy) {
            const int yi_begin = cy == 0 ? 0 : (cy == 1 ? 1 : level);
            const int yi_end   = cy == 0 ? 0 : (cy == 1 ? level - 1 : level);

            for (int cx = 0; cx < 3; ++cx) {
                if (cx == 1 && cy == 1 && cz == 1) {
                    continue;
                }

                const int xi_begin = cx == 0 ? 0 : (cx == 1 ? 1 : level);
                const int xi_end   = cx == 0 ? 0 : (cx == 1 ? level - 1 : level);

                for (int zi = zi_begin; zi <= zi_end; ++zi) {
                    for (int yi = yi_begin; yi <= yi_end; ++yi) {
                        for (int xi = xi_begin; xi <= xi_end; ++xi) {
                            const int idx = xi + yi * Lp1 + zi * zstride;
                            v0[idx] = 0;
                            v1[idx] = 0;
                            v2[idx] = 0;
                        }
                    }
                }
            }
        }
    }
}

static void sshex8_linear_elasticity_scatter_boundary(
        const int                   level,
        const ptrdiff_t             element,
        idx_t **const SFEM_RESTRICT elements,
        scalar_t **const SFEM_RESTRICT v,
        const ptrdiff_t             out_stride,
        real_t *const SFEM_RESTRICT outx,
        real_t *const SFEM_RESTRICT outy,
        real_t *const SFEM_RESTRICT outz) {
    const int                     Lp1     = level + 1;
    const int                     zstride = Lp1 * Lp1;
    const scalar_t *const SFEM_RESTRICT v0 = v[0];
    const scalar_t *const SFEM_RESTRICT v1 = v[1];
    const scalar_t *const SFEM_RESTRICT v2 = v[2];

    for (int cz = 0; cz < 3; ++cz) {
        const int zi_begin = cz == 0 ? 0 : (cz == 1 ? 1 : level);
        const int zi_end   = cz == 0 ? 0 : (cz == 1 ? level - 1 : level);

        for (int cy = 0; cy < 3; ++cy) {
            const int yi_begin = cy == 0 ? 0 : (cy == 1 ? 1 : level);
            const int yi_end   = cy == 0 ? 0 : (cy == 1 ? level - 1 : level);

            for (int cx = 0; cx < 3; ++cx) {
                if (cx == 1 && cy == 1 && cz == 1) {
                    continue;
                }

                const int xi_begin = cx == 0 ? 0 : (cx == 1 ? 1 : level);
                const int xi_end   = cx == 0 ? 0 : (cx == 1 ? level - 1 : level);

                for (int zi = zi_begin; zi <= zi_end; ++zi) {
                    for (int yi = yi_begin; yi <= yi_end; ++yi) {
                        for (int xi = xi_begin; xi <= xi_end; ++xi) {
                            const int       local_idx = xi + yi * Lp1 + zi * zstride;
                            const ptrdiff_t idx       = elements[local_idx][element] * out_stride;

#pragma omp atomic update
                            outx[idx] += v0[local_idx];

#pragma omp atomic update
                            outy[idx] += v1[local_idx];

#pragma omp atomic update
                            outz[idx] += v2[local_idx];
                        }
                    }
                }
            }
        }
    }
}

int sshex8_stencil_element_matrix_apply3_hyteg_stencil_team(
        const int                           level,
        const ptrdiff_t                     nelements,
        idx_t **const SFEM_RESTRICT         elements,
        const scalar_t *const SFEM_RESTRICT g_category_stencils,
        const ptrdiff_t                     u_stride,
        const real_t *const SFEM_RESTRICT   ux,
        const real_t *const SFEM_RESTRICT   uy,
        const real_t *const SFEM_RESTRICT   uz,
        const ptrdiff_t                     out_stride,
        real_t *const SFEM_RESTRICT         outx,
        real_t *const SFEM_RESTRICT         outy,
        real_t *const SFEM_RESTRICT         outz) {
    const int nxe = sshex8_nxe(level);

    {
        scalar_t *eu[3];
        scalar_t *v[3];

        for (int d = 0; d < 3; d++) {
            eu[d] = (scalar_t *)malloc(nxe * sizeof(scalar_t));
            v[d]  = (scalar_t *)malloc(nxe * sizeof(scalar_t));
        }

        idx_t *ev = (idx_t *)malloc(nxe * sizeof(idx_t));

#pragma omp for
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            const scalar_t *const SFEM_RESTRICT category_stencils = &g_category_stencils[e * 27 * 27 * 9];

            sshex8_linear_elasticity_apply_interior_stencil_global(level,
                                                                   e,
                                                                   elements,
                                                                   category_stencils,
                                                                   u_stride,
                                                                   ux,
                                                                   uy,
                                                                   uz,
                                                                   out_stride,
                                                                   outx,
                                                                   outy,
                                                                   outz);

            for (int d = 0; d < nxe; d++) {
                ev[d] = elements[d][e];
            }

            for (int d = 0; d < nxe; d++) {
                const ptrdiff_t idx = ev[d] * u_stride;
                eu[0][d]           = ux[idx];
                eu[1][d]           = uy[idx];
                eu[2][d]           = uz[idx];
                assert(eu[0][d] == eu[0][d]);
                assert(eu[1][d] == eu[1][d]);
                assert(eu[2][d] == eu[2][d]);
            }

            sshex8_linear_elasticity_zero_boundary(level, v);
            sshex8_linear_elasticity_apply_boundary_stencils(level, category_stencils, eu, v);
            sshex8_linear_elasticity_scatter_boundary(level, e, elements, v, out_stride, outx, outy, outz);
        }

        free(ev);

        for (int d = 0; d < 3; d++) {
            free(eu[d]);
            free(v[d]);
        }
    }

    return SFEM_SUCCESS;
}

// The plain entry point: one region around sshex8_stencil_element_matrix_apply3_hyteg_stencil_team.
int sshex8_stencil_element_matrix_apply3_hyteg_stencil(
        const int                           level,
        const ptrdiff_t                     nelements,
        idx_t **const SFEM_RESTRICT         elements,
        const scalar_t *const SFEM_RESTRICT g_category_stencils,
        const ptrdiff_t                     u_stride,
        const real_t *const SFEM_RESTRICT   ux,
        const real_t *const SFEM_RESTRICT   uy,
        const real_t *const SFEM_RESTRICT   uz,
        const ptrdiff_t                     out_stride,
        real_t *const SFEM_RESTRICT         outx,
        real_t *const SFEM_RESTRICT         outy,
        real_t *const SFEM_RESTRICT         outz) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = sshex8_stencil_element_matrix_apply3_hyteg_stencil_team(level, nelements, elements, g_category_stencils, u_stride, ux, uy, uz, out_stride, outx, outy, outz);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}

