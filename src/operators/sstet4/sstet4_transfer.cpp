#include "sstet4_transfer.hpp"

#include "hierarchy/sstet4/smesh_sstet4_transfer.impl.hpp"
#include "sfem_base.hpp"
#include "smesh_sstet4.hpp"

#include <algorithm>

#include <stdlib.h>
#include <string.h>

namespace {
    /// Elements taken at once.
    constexpr int LANES = 8;
}  // namespace

SSTet4Transfer sstet4_transfer(const int coarse_level, const int fine_level) {
    if (coarse_level < 1 || fine_level % coarse_level != 0) {
        SFEM_ERROR("sstet4_transfer: level %d is not nested in level %d\n", coarse_level, fine_level);
    }

    SSTet4Transfer ret;
    ret.coarse_nxe      = smesh::sstet4_nxe(coarse_level);
    ret.fine_nxe        = smesh::sstet4_nxe(fine_level);
    ret.nodes           = smesh::create_host_buffer<int>(4 * ret.fine_nxe);
    ret.weights         = smesh::create_host_buffer<real_t>(4 * ret.fine_nxe);
    auto        lattice = smesh::create_host_buffer<int>(3, ret.coarse_nxe);
    auto        at      = smesh::create_host_buffer<int>(3, ret.fine_nxe);
    int **const c       = lattice->data();
    int **const x       = at->data();
    smesh::sstet4_transfer::fill_lattice_coords(coarse_level, c[0], c[1], c[2]);
    smesh::sstet4_transfer::fill_lattice_coords(fine_level, x[0], x[1], x[2]);
    for (int i = 0; i < ret.fine_nxe; ++i) {
        if (smesh::sstet4_transfer::find_weights(coarse_level,
                                                 real_t(x[0][i]) * coarse_level / fine_level,
                                                 real_t(x[1][i]) * coarse_level / fine_level,
                                                 real_t(x[2][i]) * coarse_level / fine_level,
                                                 c[0],
                                                 c[1],
                                                 c[2],
                                                 &ret.nodes->data()[4 * i],
                                                 &ret.weights->data()[4 * i]) != SFEM_SUCCESS) {
            SFEM_ERROR("sstet4_transfer: node %d of the fine tetrahedron is in no coarse one\n", i);
        }
    }
    return ret;
}

int sstet4_prolongate_team(const SSTet4Transfer             &transfer,
                           const ptrdiff_t                   nelements,
                           idx_t **const SFEM_RESTRICT       coarse_elements,
                           idx_t **const SFEM_RESTRICT       fine_elements,
                           const int                         block_size,
                           const real_t *const SFEM_RESTRICT coarse,
                           real_t *const SFEM_RESTRICT       fine) {
    const int                         coarse_nxe = transfer.coarse_nxe;
    const int                         fine_nxe   = transfer.fine_nxe;
    const int *const SFEM_RESTRICT    nodes      = transfer.nodes->data();
    const real_t *const SFEM_RESTRICT weights    = transfer.weights->data();

    // Zero where the last elements leave lanes free.
    real_t *const SFEM_RESTRICT ec = (real_t *)calloc(size_t(coarse_nxe) * block_size * LANES, sizeof(real_t));

#pragma omp for schedule(static)
    for (ptrdiff_t begin = 0; begin < nelements; begin += LANES) {
        const int lanes = int(std::min<ptrdiff_t>(LANES, nelements - begin));

        for (int i = 0; i < coarse_nxe; ++i) {
            const idx_t *const ev = &coarse_elements[i][begin];
            for (int d = 0; d < block_size; ++d) {
                real_t *const SFEM_RESTRICT to = &ec[(i * block_size + d) * LANES];
                for (int l = 0; l < lanes; ++l) to[l] = coarse[ptrdiff_t(ev[l]) * block_size + d];
            }
        }

        for (int i = 0; i < fine_nxe; ++i) {
            const int *const    n  = &nodes[4 * i];
            const real_t *const w  = &weights[4 * i];
            const idx_t *const  ev = &fine_elements[i][begin];
            for (int d = 0; d < block_size; ++d) {
                const real_t *const SFEM_RESTRICT c0 = &ec[(n[0] * block_size + d) * LANES];
                const real_t *const SFEM_RESTRICT c1 = &ec[(n[1] * block_size + d) * LANES];
                const real_t *const SFEM_RESTRICT c2 = &ec[(n[2] * block_size + d) * LANES];
                const real_t *const SFEM_RESTRICT c3 = &ec[(n[3] * block_size + d) * LANES];
                real_t                            value[LANES];
#pragma omp simd
                for (int l = 0; l < LANES; ++l) value[l] = w[0] * c0[l] + w[1] * c1[l] + w[2] * c2[l] + w[3] * c3[l];
                for (int l = 0; l < lanes; ++l) fine[ptrdiff_t(ev[l]) * block_size + d] = value[l];
            }
        }
    }

    free(ec);
    return SFEM_SUCCESS;
}

int sstet4_restrict_team(const SSTet4Transfer               &transfer,
                         const ptrdiff_t                     nelements,
                         idx_t **const SFEM_RESTRICT         coarse_elements,
                         idx_t **const SFEM_RESTRICT         fine_elements,
                         const uint16_t *const SFEM_RESTRICT incidence,
                         const int                           block_size,
                         const real_t *const SFEM_RESTRICT   fine,
                         real_t *const SFEM_RESTRICT         coarse) {
    const int                         coarse_nxe = transfer.coarse_nxe;
    const int                         fine_nxe   = transfer.fine_nxe;
    const int *const SFEM_RESTRICT    nodes      = transfer.nodes->data();
    const real_t *const SFEM_RESTRICT weights    = transfer.weights->data();

    const size_t                n_scratch = size_t(coarse_nxe) * block_size * LANES;
    real_t *const SFEM_RESTRICT ec        = (real_t *)malloc(n_scratch * sizeof(real_t));

#pragma omp for schedule(static)
    for (ptrdiff_t begin = 0; begin < nelements; begin += LANES) {
        const int lanes = int(std::min<ptrdiff_t>(LANES, nelements - begin));
        memset(ec, 0, n_scratch * sizeof(real_t));

        for (int i = 0; i < fine_nxe; ++i) {
            const idx_t *const ev = &fine_elements[i][begin];
            for (int d = 0; d < block_size; ++d) {
                real_t share[LANES] = {0};
                for (int l = 0; l < lanes; ++l) share[l] = fine[ptrdiff_t(ev[l]) * block_size + d] / incidence[ev[l]];
                for (int k = 4 * i; k < 4 * i + 4; ++k) {
                    const real_t w = weights[k];
                    if (w == 0) continue;
                    real_t *const SFEM_RESTRICT to = &ec[(nodes[k] * block_size + d) * LANES];
#pragma omp simd
                    for (int l = 0; l < LANES; ++l) to[l] += w * share[l];
                }
            }
        }

        for (int i = 0; i < coarse_nxe; ++i) {
            const idx_t *const ev = &coarse_elements[i][begin];
            for (int d = 0; d < block_size; ++d) {
                const real_t *const SFEM_RESTRICT from = &ec[(i * block_size + d) * LANES];
                for (int l = 0; l < lanes; ++l) {
#pragma omp atomic update
                    coarse[ptrdiff_t(ev[l]) * block_size + d] += from[l];
                }
            }
        }
    }

    free(ec);
    return SFEM_SUCCESS;
}
