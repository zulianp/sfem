#include "sstet4_laplacian.hpp"

#include "hierarchy/sstet4/smesh_sstet4_transfer.impl.hpp"
#include "smesh_fff.hpp"
#include "smesh_sstet4.hpp"
#include "tet4_inline_cpu.hpp"
#include "tet4_laplacian_inline_cpu.hpp"

#include <array>
#include <map>
#include <mutex>

#include <math.h>
#include <stdlib.h>
#include <string.h>

namespace {

    constexpr int MAX_LEVEL = 64;  // its 47905 nodes are below the 2^16 of a column
    constexpr int MAX_ROW   = 64;  // neighbours of a lattice node, itself among them: 18 at level 16

    /// Elements taken at once.
    constexpr int LANES = 8;

    SSTet4LaplacianStencil make_stencil(const int level) {
        SSTet4LaplacianStencil ret;
        ret.level = level;
        ret.nxe   = smesh::sstet4_nxe(level);

        auto lattice = smesh::create_host_buffer<int>(3, ret.nxe);
        auto at      = lattice->data();
        smesh::sstet4_transfer::fill_lattice_coords(level, at[0], at[1], at[2]);

        // The coefficients of each entry, summed over the micro tetrahedra.
        auto row_len = smesh::create_host_buffer<int>(ret.nxe);
        auto cols    = smesh::create_host_buffer<int>(ptrdiff_t(ret.nxe) * MAX_ROW);
        auto sums    = smesh::create_host_buffer<int>(ptrdiff_t(ret.nxe) * MAX_ROW * 6);
        smesh::sstet4_transfer::for_each_microtet(level, [&](const int *const ev) {
            int edge[3][3];
            for (int k = 0; k < 3; ++k) {
                for (int d = 0; d < 3; ++d) edge[k][d] = at[d][ev[k + 1]] - at[d][ev[0]];
            }

            // The gradients of the four functions, times the determinant: 1 or -1, every micro
            // tetrahedron having the volume 1 / level^3 of the element's.
            int g[4][3];
            for (int k = 0; k < 3; ++k) {
                const int *const a = edge[(k + 1) % 3];
                const int *const b = edge[(k + 2) % 3];
                for (int d = 0; d < 3; ++d) g[k + 1][d] = a[(d + 1) % 3] * b[(d + 2) % 3] - a[(d + 2) % 3] * b[(d + 1) % 3];
            }
            for (int d = 0; d < 3; ++d) g[0][d] = -g[1][d] - g[2][d] - g[3][d];
            const int det = edge[0][0] * g[1][0] + edge[0][1] * g[1][1] + edge[0][2] * g[1][2];
            if (det != 1 && det != -1) SFEM_ERROR("sstet4_laplacian_stencil: a micro tetrahedron of determinant %d\n", det);

            for (int i = 0; i < 4; ++i) {
                const ptrdiff_t row = ptrdiff_t(ev[i]) * MAX_ROW;
                int            &len = row_len->data()[ev[i]];
                for (int j = 0; j < 4; ++j) {
                    int s = 0;
                    while (s < len && cols->data()[row + s] != ev[j]) ++s;
                    if (s == len) {
                        if (len == MAX_ROW) SFEM_ERROR("sstet4_laplacian_stencil: more than %d neighbours\n", MAX_ROW);
                        cols->data()[row + len++] = ev[j];
                    }
                    int *const c = &sums->data()[(row + s) * 6];
                    for (int a = 0, d = 0; a < 3; ++a) {
                        for (int b = a; b < 3; ++b, ++d) c[d] += g[i][a] * g[j][b] + (a == b ? 0 : g[i][b] * g[j][a]);
                    }
                }
            }
        });

        ptrdiff_t nnz = 0;
        for (int i = 0; i < ret.nxe; ++i) nnz += row_len->data()[i];
        ret.rowptr  = smesh::create_host_buffer<int>(ret.nxe + 1);
        ret.entries = smesh::create_host_buffer<int>(nnz);
        ret.diag    = smesh::create_host_buffer<int>(ret.nxe);

        std::map<std::array<int, 6>, int> weights;
        int                               n = 0;
        for (int i = 0; i < ret.nxe; ++i) {
            for (int s = 0; s < row_len->data()[i]; ++s) {
                const ptrdiff_t    entry = ptrdiff_t(i) * MAX_ROW + s;
                std::array<int, 6> c;
                std::copy_n(&sums->data()[entry * 6], 6, c.begin());
                const int col    = cols->data()[entry];
                const int weight = weights.emplace(c, int(weights.size())).first->second;
                if (col == i) ret.diag->data()[i] = weight;
                ret.entries->data()[n++] = col | (weight << 16);
            }
            ret.rowptr->data()[i + 1] = n;
        }

        ret.n_weights = int(weights.size());
        if (ret.n_weights >= 1 << 15) SFEM_ERROR("sstet4_laplacian_stencil: %d weights at level %d\n", ret.n_weights, level);
        ret.coeffs = smesh::create_host_buffer<int>(6 * ptrdiff_t(ret.n_weights));
        for (const auto &w : weights) std::copy(w.first.begin(), w.first.end(), &ret.coeffs->data()[6 * w.second]);
        return ret;
    }

}  // namespace

const SSTet4LaplacianStencil &sstet4_laplacian_stencil(const int level) {
    static std::once_flag         made[MAX_LEVEL + 1];
    static SSTet4LaplacianStencil stencils[MAX_LEVEL + 1];
    if (level < 1 || level > MAX_LEVEL) SFEM_ERROR("sstet4_laplacian_stencil: level %d is not in 1..%d\n", level, MAX_LEVEL);
    std::call_once(made[level], [level]() { stencils[level] = make_stencil(level); });
    return stencils[level];
}

int sstet4_macro_fff_fill(const int                              level,
                          const ptrdiff_t                        nelements,
                          idx_t **const SFEM_RESTRICT            elements,
                          geom_t **const SFEM_RESTRICT           points,
                          const ptrdiff_t                        stride,
                          jacobian_t *const SFEM_RESTRICT *const fff) {
    const idx_t *const corners[4] = {elements[smesh::sstet4_lidx(level, 0, 0, 0)],
                                     elements[smesh::sstet4_lidx(level, level, 0, 0)],
                                     elements[smesh::sstet4_lidx(level, 0, level, 0)],
                                     elements[smesh::sstet4_lidx(level, 0, 0, level)]};
    return smesh::tet4_fff_fill(nelements, corners, points, stride, fff);
}

int sstet4_laplacian_apply_fff_team(const int                             level,
                                    const ptrdiff_t                       nelements,
                                    idx_t **const SFEM_RESTRICT           elements,
                                    const jacobian_t *const SFEM_RESTRICT fff,
                                    const real_t *const SFEM_RESTRICT     u,
                                    real_t *const SFEM_RESTRICT           values) {
    const auto                    &s         = sstet4_laplacian_stencil(level);
    const int                      nxe       = s.nxe;
    const int                      n_weights = s.n_weights;
    const int *const SFEM_RESTRICT rowptr    = s.rowptr->data();
    const int *const SFEM_RESTRICT entries   = s.entries->data();
    const int *const SFEM_RESTRICT coeffs    = s.coeffs->data();
    const scalar_t                 h         = scalar_t(1) / level;

    // Zero where the last elements leave lanes free.
    scalar_t *const               scratch = (scalar_t *)calloc(size_t(nxe + n_weights) * LANES, sizeof(scalar_t));
    scalar_t *const SFEM_RESTRICT eu      = scratch;
    scalar_t *const SFEM_RESTRICT weights = &scratch[size_t(nxe) * LANES];

#pragma omp for schedule(static)
    for (ptrdiff_t begin = 0; begin < nelements; begin += LANES) {
        const int lanes = int(MIN(ptrdiff_t(LANES), nelements - begin));

        for (int i = 0; i < nxe; ++i) {
            const idx_t *const ev = &elements[i][begin];
            for (int l = 0; l < lanes; ++l) eu[i * LANES + l] = u[ev[l]];
        }

        scalar_t metric[6][LANES] = {{0}};
        for (int l = 0; l < lanes; ++l) {
            for (int d = 0; d < 6; ++d) metric[d][l] = h * fff[(begin + l) * 6 + d];
        }

        for (int w = 0; w < n_weights; ++w) {
            const scalar_t c[6] = {scalar_t(coeffs[6 * w]),
                                   scalar_t(coeffs[6 * w + 1]),
                                   scalar_t(coeffs[6 * w + 2]),
                                   scalar_t(coeffs[6 * w + 3]),
                                   scalar_t(coeffs[6 * w + 4]),
                                   scalar_t(coeffs[6 * w + 5])};
            scalar_t *const SFEM_RESTRICT weight = &weights[w * LANES];
#pragma omp simd
            for (int l = 0; l < LANES; ++l) {
                weight[l] = c[0] * metric[0][l] + c[1] * metric[1][l] + c[2] * metric[2][l] + c[3] * metric[3][l] +
                            c[4] * metric[4][l] + c[5] * metric[5][l];
            }
        }

        for (int i = 0; i < nxe; ++i) {
            accumulator_t acc[LANES] = {0};
            for (int k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                const scalar_t *const SFEM_RESTRICT weight = &weights[SSTet4LaplacianStencil::weight(entries[k]) * LANES];
                const scalar_t *const SFEM_RESTRICT uk     = &eu[SSTet4LaplacianStencil::column(entries[k]) * LANES];
#pragma omp simd
                for (int l = 0; l < LANES; ++l) acc[l] += weight[l] * uk[l];
            }

            const idx_t *const ev = &elements[i][begin];
            for (int l = 0; l < lanes; ++l) {
#pragma omp atomic update
                values[ev[l]] += acc[l];
            }
        }
    }

    free(scratch);
    return SFEM_SUCCESS;
}

// The plain entry point: one region around sstet4_laplacian_apply_fff_team.
int sstet4_laplacian_apply_fff(const int                             level,
                               const ptrdiff_t                       nelements,
                               idx_t **const SFEM_RESTRICT           elements,
                               const jacobian_t *const SFEM_RESTRICT fff,
                               const real_t *const SFEM_RESTRICT     u,
                               real_t *const SFEM_RESTRICT           values) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = sstet4_laplacian_apply_fff_team(level, nelements, elements, fff, u, values);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}

int sstet4_laplacian_diag(const int                    level,
                          const ptrdiff_t              nelements,
                          idx_t **const SFEM_RESTRICT  elements,
                          geom_t **const SFEM_RESTRICT points,
                          real_t *const SFEM_RESTRICT  values) {
    const auto &s   = sstet4_laplacian_stencil(level);
    auto        fff = smesh::create_host_buffer<jacobian_t>(6, nelements);
    if (sstet4_macro_fff_fill(level, nelements, elements, points, 1, fff->data()) != SFEM_SUCCESS) return SFEM_FAILURE;

    const int *const         diag   = s.diag->data();
    const int *const         coeffs = s.coeffs->data();
    jacobian_t *const *const metric = fff->data();
    const scalar_t           h      = scalar_t(1) / level;
#pragma omp parallel for collapse(2) schedule(static)
    for (int i = 0; i < s.nxe; ++i) {
        for (ptrdiff_t e = 0; e < nelements; ++e) {
            const int *const c   = &coeffs[6 * diag[i]];
            accumulator_t    acc = 0;
            for (int d = 0; d < 6; ++d) acc += c[d] * scalar_t(metric[d][e]);
#pragma omp atomic update
            values[elements[i][e]] += h * acc;
        }
    }
    return SFEM_SUCCESS;
}

int sstet4_laplacian_apply_points_team(const int                         level,
                                       const ptrdiff_t                   nelements,
                                       idx_t **const SFEM_RESTRICT       elements,
                                       geom_t **const SFEM_RESTRICT      points,
                                       const real_t *const SFEM_RESTRICT u,
                                       real_t *const SFEM_RESTRICT       values) {
#pragma omp for schedule(static)
    for (ptrdiff_t e = 0; e < nelements; ++e) {
        smesh::sstet4_transfer::for_each_microtet(level, [&](const int *const lev) {
            idx_t gv[4] = {elements[lev[0]][e], elements[lev[1]][e], elements[lev[2]][e], elements[lev[3]][e]};
            scalar_t fff[6];
            tet4_fff_s(points[0][gv[0]],
                       points[0][gv[1]],
                       points[0][gv[2]],
                       points[0][gv[3]],
                       points[1][gv[0]],
                       points[1][gv[1]],
                       points[1][gv[2]],
                       points[1][gv[3]],
                       points[2][gv[0]],
                       points[2][gv[1]],
                       points[2][gv[2]],
                       points[2][gv[3]],
                       fff);
            accumulator_t v[4];
            tet4_laplacian_apply_fff(fff, u[gv[0]], u[gv[1]], u[gv[2]], u[gv[3]], &v[0], &v[1], &v[2], &v[3]);
            for (int d = 0; d < 4; ++d) {
#pragma omp atomic update
                values[gv[d]] += v[d];
            }
        });
    }

    return SFEM_SUCCESS;
}

// The plain entry point: one region around sstet4_laplacian_apply_points_team.
int sstet4_laplacian_apply_points(const int                         level,
                                  const ptrdiff_t                   nelements,
                                  idx_t **const SFEM_RESTRICT       elements,
                                  geom_t **const SFEM_RESTRICT      points,
                                  const real_t *const SFEM_RESTRICT u,
                                  real_t *const SFEM_RESTRICT       values) {
    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = sstet4_laplacian_apply_points_team(level, nelements, elements, points, u, values);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}
