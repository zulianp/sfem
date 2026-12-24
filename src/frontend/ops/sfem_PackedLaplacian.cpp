#include "sfem_PackedLaplacian.hpp"

#include "sfem_defs.hpp"
#include "sfem_logger.hpp"
#include "sfem_macros.hpp"
#include "smesh_env.hpp"
#include "smesh_mesh.hpp"

#include "hex8_laplacian_inline_cpu.hpp"
#include "laplacian.hpp"
#include "tet10_laplacian_inline_cpu.hpp"
#include "tet4_inline_cpu.hpp"
#include "tet4_laplacian_inline_cpu.hpp"

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

namespace {
    smesh::block_idx_t block_id_for_packed(const smesh::Mesh &mesh, const smesh::Mesh::Block &block) {
        for (size_t i = 0; i < mesh.n_blocks(); i++) {
            if (mesh.block(i).get() == &block) {
                return static_cast<smesh::block_idx_t>(i);
            }
        }
        SFEM_ERROR("PackedLaplacian: mesh block not found");
        return 0;
    }
}  // namespace

#include "sfem_FunctionSpace.hpp"
#include "smesh_kernel_data.hpp"
#include "smesh_mesh.hpp"
#include "smesh_spaces.hpp"

#include "sfem_MultiDomainOp.hpp"
#include "sfem_OpTracer.hpp"

#include "sfem_Parameters.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

using PackedIdxType = sfem::FunctionSpace::PackedIdxType;

// #if defined(__GNUC__) || defined(__clang__)
// #define SFEM_PREFETCH_R(addr, locality) __builtin_prefetch((addr), 0, (locality))
// #define SFEM_PREFETCH_W(addr, locality) __builtin_prefetch((addr), 1, (locality))
// #else
// #define SFEM_PREFETCH_R(addr, locality)
// #define SFEM_PREFETCH_W(addr, locality)
// #endif

struct PackedLaplacianScratch {
    struct ThreadData {
        ptrdiff_t max_nodes_per_pack;
        real_t   *in;
        real_t   *out;

        ThreadData(const ptrdiff_t max_nodes_per_pack) : max_nodes_per_pack(max_nodes_per_pack) {
            in  = (real_t *)malloc(max_nodes_per_pack * sizeof(real_t));
            out = (real_t *)calloc(max_nodes_per_pack, sizeof(real_t));
        }

        ~ThreadData() {
            free(in);
            free(out);
        }

        void reset() { memset(out, 0, max_nodes_per_pack * sizeof(real_t)); }
    };

    std::vector<std::unique_ptr<ThreadData>> thread_data;

    real_t *in(int thread_id) { return thread_data[thread_id]->in; }
    real_t *out(int thread_id) { return thread_data[thread_id]->out; }

    void reset() {
#ifdef _OPENMP
#pragma omp parallel
        {
            int thread_id = omp_get_thread_num();
            thread_data[thread_id]->reset();
        }
#else
        thread_data[0]->reset();
#endif
    }

    PackedLaplacianScratch(const ptrdiff_t max_nodes_per_pack) {
#ifdef _OPENMP
        int n_threads = omp_get_max_threads();
        thread_data.resize(n_threads);
#pragma omp parallel
        {
            int thread_id          = omp_get_thread_num();
            thread_data[thread_id] = std::make_unique<ThreadData>(max_nodes_per_pack);
        }
#else
        thread_data.emplace_back(std::make_unique<ThreadData>(max_nodes_per_pack));
#endif
    }

    ~PackedLaplacianScratch() {}
};

template <typename pack_idx_t, int NXE, typename MicroKernel>
struct PackedLaplacianApply {
    template <bool TEAM>
    static int apply(const ptrdiff_t                       n_packs,
                     const ptrdiff_t                       n_elements_per_pack,
                     const ptrdiff_t                       n_elements,
                     const ptrdiff_t                       max_nodes_per_pack,
                     pack_idx_t **const SFEM_RESTRICT      elements,
                     const jacobian_t *const SFEM_RESTRICT fff,
                     const ptrdiff_t *const SFEM_RESTRICT  owned_nodes_ptr,
                     const ptrdiff_t *const SFEM_RESTRICT  n_shared_nodes,
                     const ptrdiff_t *const SFEM_RESTRICT  ghost_ptr,
                     const idx_t *const SFEM_RESTRICT      ghost_idx,
                     const real_t *const SFEM_RESTRICT     u,
                     real_t *const SFEM_RESTRICT           values,
                     PackedLaplacianScratch               &scratch) {
        if constexpr (!TEAM) {
            int ret = SFEM_SUCCESS;
#pragma omp parallel
            {
                const int err = apply<true>(n_packs, n_elements_per_pack, n_elements, max_nodes_per_pack, elements, fff, owned_nodes_ptr, n_shared_nodes, ghost_ptr, ghost_idx, u, values, scratch);
                if (err != SFEM_SUCCESS) {
#pragma omp atomic write
                    ret = err;
                }
            }
            return ret;
        }

        {
#ifdef _OPENMP
            int thread_id = omp_get_thread_num();
#else
            int thread_id = 0;
#endif

            real_t *in  = scratch.in(thread_id);
            real_t *out = scratch.out(thread_id);
            memset(out, 0, max_nodes_per_pack * sizeof(real_t));

#pragma omp for schedule(static)
            for (ptrdiff_t p = 0; p < n_packs; p++) {
                const ptrdiff_t e_start      = p * n_elements_per_pack;
                const ptrdiff_t e_end        = MIN(n_elements, (p + 1) * n_elements_per_pack);
                const ptrdiff_t n_contiguous = owned_nodes_ptr[p + 1] - owned_nodes_ptr[p];
                const ptrdiff_t n_shared     = n_shared_nodes[p];
                const ptrdiff_t n_ghost      = ghost_ptr[p + 1] - ghost_ptr[p];
                const ptrdiff_t n_not_shared = n_contiguous - n_shared;
                const auto      ghosts       = &ghost_idx[ghost_ptr[p]];
                scalar_t *const g_out        = &out[n_contiguous];

                memcpy(in, &u[owned_nodes_ptr[p]], n_contiguous * sizeof(real_t));

                for (ptrdiff_t k = 0; k < n_ghost; ++k) {
                    in[n_contiguous + k] = u[ghosts[k]];
                }

                MicroKernel::apply(e_start, e_end, elements, fff, in, out);

                real_t *const SFEM_RESTRICT acc = &values[owned_nodes_ptr[p]];
                for (ptrdiff_t k = 0; k < n_not_shared; ++k) {
                    // No need for atomic there are no collisions
                    acc[k] += out[k];
                    out[k] = 0;  // Clean-up while hot
                }

                for (ptrdiff_t k = n_not_shared; k < n_contiguous; ++k) {
#pragma omp atomic update
                    acc[k] += out[k];
                    out[k] = 0;  // Clean-up while hot
                }

                for (ptrdiff_t k = 0; k < n_ghost; ++k) {
#pragma omp atomic update
                    values[ghosts[k]] += g_out[k];
                    g_out[k] = 0;  // Clean-up while hot
                }
            }
        }

        return SFEM_SUCCESS;
    }

    /// Atomics-free two-pass apply (paper Alg. 2): owned writes in pass 1,
    /// ghost contributions buffered then CSR-gathered in pass 2.
    template <bool TEAM>
    static int apply_two_pass(const ptrdiff_t                       n_packs,
                              const ptrdiff_t                       n_elements_per_pack,
                              const ptrdiff_t                       n_elements,
                              const ptrdiff_t                       max_nodes_per_pack,
                              pack_idx_t **const SFEM_RESTRICT      elements,
                              const jacobian_t *const SFEM_RESTRICT fff,
                              const ptrdiff_t *const SFEM_RESTRICT  owned_nodes_ptr,
                              const ptrdiff_t *const SFEM_RESTRICT  ghost_ptr,
                              const idx_t *const SFEM_RESTRICT      ghost_idx,
                              const ptrdiff_t                       n_ghost_reduce_rows,
                              const ptrdiff_t *const SFEM_RESTRICT  ghost_reduce_ptr,
                              const ptrdiff_t *const SFEM_RESTRICT  ghost_reduce_idx,
                              const idx_t *const SFEM_RESTRICT      ghost_reduce_dest,
                              real_t *const SFEM_RESTRICT           ghost_buf,
                              const real_t *const SFEM_RESTRICT     u,
                              real_t *const SFEM_RESTRICT           values,
                              PackedLaplacianScratch               &scratch) {
        if constexpr (!TEAM) {
            int ret = SFEM_SUCCESS;
#pragma omp parallel
            {
                const int err = apply_two_pass<true>(n_packs, n_elements_per_pack, n_elements, max_nodes_per_pack, elements, fff, owned_nodes_ptr, ghost_ptr, ghost_idx, n_ghost_reduce_rows, ghost_reduce_ptr, ghost_reduce_idx, ghost_reduce_dest, ghost_buf, u, values, scratch);
                if (err != SFEM_SUCCESS) {
#pragma omp atomic write
                    ret = err;
                }
            }
            return ret;
        }

        {
#ifdef _OPENMP
            int thread_id = omp_get_thread_num();
#else
            int thread_id = 0;
#endif

            real_t *in  = scratch.in(thread_id);
            real_t *out = scratch.out(thread_id);
            memset(out, 0, max_nodes_per_pack * sizeof(real_t));

#pragma omp for schedule(static)
            for (ptrdiff_t p = 0; p < n_packs; p++) {
                const ptrdiff_t e_start      = p * n_elements_per_pack;
                const ptrdiff_t e_end        = MIN(n_elements, (p + 1) * n_elements_per_pack);
                const ptrdiff_t n_contiguous = owned_nodes_ptr[p + 1] - owned_nodes_ptr[p];
                const ptrdiff_t n_ghost      = ghost_ptr[p + 1] - ghost_ptr[p];
                const auto      ghosts       = &ghost_idx[ghost_ptr[p]];
                scalar_t *const g_out        = &out[n_contiguous];

                memcpy(in, &u[owned_nodes_ptr[p]], n_contiguous * sizeof(real_t));

                for (ptrdiff_t k = 0; k < n_ghost; ++k) {
                    in[n_contiguous + k] = u[ghosts[k]];
                }

                MicroKernel::apply(e_start, e_end, elements, fff, in, out);

                real_t *const SFEM_RESTRICT acc = &values[owned_nodes_ptr[p]];
                for (ptrdiff_t k = 0; k < n_contiguous; ++k) {
                    acc[k] += out[k];
                    out[k] = 0;
                }

                const ptrdiff_t ghost_off = ghost_ptr[p];
                for (ptrdiff_t k = 0; k < n_ghost; ++k) {
                    ghost_buf[ghost_off + k] = g_out[k];
                    g_out[k]                 = 0;
                }
            }
        }

#pragma omp for schedule(static)
        for (ptrdiff_t row = 0; row < n_ghost_reduce_rows; ++row) {
            const idx_t     dest  = ghost_reduce_dest[row];
            const ptrdiff_t begin = ghost_reduce_ptr[row];
            const ptrdiff_t end   = ghost_reduce_ptr[row + 1];
            real_t          sum   = 0;
            for (ptrdiff_t j = begin; j < end; ++j) {
                sum += ghost_buf[ghost_reduce_idx[j]];
            }
            values[dest] += sum;
        }

        return SFEM_SUCCESS;
    }
};

template <typename pack_idx_t>
struct Tet4MicroKernel {
    static SFEM_INLINE void apply(const ptrdiff_t                       e_start,
                                  const ptrdiff_t                       e_end,
                                  pack_idx_t **const SFEM_RESTRICT      elements,
                                  const jacobian_t *const SFEM_RESTRICT fff,
                                  const scalar_t *const SFEM_RESTRICT   in,
                                  accumulator_t *const SFEM_RESTRICT    out) {
        static constexpr int VECTOR_SIZE = 64;

        scalar_t out0[VECTOR_SIZE];
        scalar_t out1[VECTOR_SIZE];
        scalar_t out2[VECTOR_SIZE];
        scalar_t out3[VECTOR_SIZE];

        scalar_t u0[VECTOR_SIZE];
        scalar_t u1[VECTOR_SIZE];
        scalar_t u2[VECTOR_SIZE];
        scalar_t u3[VECTOR_SIZE];

        scalar_t fff0[VECTOR_SIZE];
        scalar_t fff1[VECTOR_SIZE];
        scalar_t fff2[VECTOR_SIZE];
        scalar_t fff3[VECTOR_SIZE];
        scalar_t fff4[VECTOR_SIZE];
        scalar_t fff5[VECTOR_SIZE];

        for (ptrdiff_t evbegin = e_start; evbegin < e_end; evbegin += VECTOR_SIZE) {
            const ptrdiff_t nelems = MIN((ptrdiff_t)VECTOR_SIZE, e_end - evbegin);

            // NOTE(zulianp): This transposition could be avoided by having the SoA layout from the start
            for (ptrdiff_t e = 0; e < nelems; e++) {
                const ptrdiff_t eidx = (evbegin + e) * 6;
                fff0[e]              = fff[eidx];
                fff1[e]              = fff[eidx + 1];
                fff2[e]              = fff[eidx + 2];
                fff3[e]              = fff[eidx + 3];
                fff4[e]              = fff[eidx + 4];
                fff5[e]              = fff[eidx + 5];
            }

            for (ptrdiff_t e = 0; e < nelems; e++) {
                const ptrdiff_t eidx = evbegin + e;
                u0[e]                = in[elements[0][eidx]];
                u1[e]                = in[elements[1][eidx]];
                u2[e]                = in[elements[2][eidx]];
                u3[e]                = in[elements[3][eidx]];
            }

#pragma omp simd
            for (ptrdiff_t e = 0; e < nelems; e++) {
                tet4_laplacian_apply_fff_soa(fff0[e],
                                             fff1[e],
                                             fff2[e],
                                             fff3[e],
                                             fff4[e],
                                             fff5[e],
                                             u0[e],
                                             u1[e],
                                             u2[e],
                                             u3[e],
                                             &out0[e],
                                             &out1[e],
                                             &out2[e],
                                             &out3[e]);
            }

            for (ptrdiff_t e = 0; e < nelems; e++) {
                const ptrdiff_t eidx = evbegin + e;
                out[elements[0][eidx]] += out0[e];
                out[elements[1][eidx]] += out1[e];
                out[elements[2][eidx]] += out2[e];
                out[elements[3][eidx]] += out3[e];
            }
        }
    }
};

template <typename pack_idx_t>
struct Hex8MicroKernel {
    static constexpr int    VECTOR_SIZE = 32;
    static SFEM_INLINE void apply(const ptrdiff_t                       e_start,
                                  const ptrdiff_t                       e_end,
                                  pack_idx_t **const SFEM_RESTRICT      elements,
                                  const jacobian_t *const SFEM_RESTRICT fff,
                                  const scalar_t *const SFEM_RESTRICT   in,
                                  accumulator_t *const SFEM_RESTRICT    out) {
        scalar_t out0[VECTOR_SIZE];
        scalar_t out1[VECTOR_SIZE];
        scalar_t out2[VECTOR_SIZE];
        scalar_t out3[VECTOR_SIZE];
        scalar_t out4[VECTOR_SIZE];
        scalar_t out5[VECTOR_SIZE];
        scalar_t out6[VECTOR_SIZE];
        scalar_t out7[VECTOR_SIZE];

        scalar_t u0[VECTOR_SIZE];
        scalar_t u1[VECTOR_SIZE];
        scalar_t u2[VECTOR_SIZE];
        scalar_t u3[VECTOR_SIZE];
        scalar_t u4[VECTOR_SIZE];
        scalar_t u5[VECTOR_SIZE];
        scalar_t u6[VECTOR_SIZE];
        scalar_t u7[VECTOR_SIZE];

        scalar_t fff0[VECTOR_SIZE];
        scalar_t fff1[VECTOR_SIZE];
        scalar_t fff2[VECTOR_SIZE];
        scalar_t fff3[VECTOR_SIZE];
        scalar_t fff4[VECTOR_SIZE];
        scalar_t fff5[VECTOR_SIZE];

        for (ptrdiff_t evbegin = e_start; evbegin < e_end; evbegin += VECTOR_SIZE) {
            const ptrdiff_t nelems = MIN(VECTOR_SIZE, e_end - evbegin);
            // NOTE(zulianp): This transposition could be avoided by having the SoA layout from the start
            for (ptrdiff_t e = 0; e < nelems; e++) {
                const ptrdiff_t eidx = (evbegin + e) * 6;
                fff0[e]              = fff[eidx];
                fff1[e]              = fff[eidx + 1];
                fff2[e]              = fff[eidx + 2];
                fff3[e]              = fff[eidx + 3];
                fff4[e]              = fff[eidx + 4];
                fff5[e]              = fff[eidx + 5];
            }

            for (ptrdiff_t e = 0; e < nelems; e++) {
                const ptrdiff_t eidx = evbegin + e;
                u0[e]                = in[elements[0][eidx]];
                u1[e]                = in[elements[1][eidx]];
                u2[e]                = in[elements[2][eidx]];
                u3[e]                = in[elements[3][eidx]];
                u4[e]                = in[elements[4][eidx]];
                u5[e]                = in[elements[5][eidx]];
                u6[e]                = in[elements[6][eidx]];
                u7[e]                = in[elements[7][eidx]];
            }

#pragma omp simd
            for (ptrdiff_t e = 0; e < nelems; e++) {
                hex8_laplacian_apply_fff_integral_soa(fff0[e],
                                                      fff1[e],
                                                      fff2[e],
                                                      fff3[e],
                                                      fff4[e],
                                                      fff5[e],
                                                      u0[e],
                                                      u1[e],
                                                      u2[e],
                                                      u3[e],
                                                      u4[e],
                                                      u5[e],
                                                      u6[e],
                                                      u7[e],
                                                      &out0[e],
                                                      &out1[e],
                                                      &out2[e],
                                                      &out3[e],
                                                      &out4[e],
                                                      &out5[e],
                                                      &out6[e],
                                                      &out7[e]);
            }

            for (ptrdiff_t e = 0; e < nelems; e++) {
                const ptrdiff_t eidx = evbegin + e;
                out[elements[0][eidx]] += out0[e];
                out[elements[1][eidx]] += out1[e];
                out[elements[2][eidx]] += out2[e];
                out[elements[3][eidx]] += out3[e];
                out[elements[4][eidx]] += out4[e];
                out[elements[5][eidx]] += out5[e];
                out[elements[6][eidx]] += out6[e];
                out[elements[7][eidx]] += out7[e];
            }
        }
    }
};

template <typename pack_idx_t>
struct Tet10MicroKernel {
    static SFEM_INLINE void apply(const ptrdiff_t                       e_start,
                                  const ptrdiff_t                       e_end,
                                  pack_idx_t **const SFEM_RESTRICT      elements,
                                  const jacobian_t *const SFEM_RESTRICT fff,
                                  const scalar_t *const SFEM_RESTRICT   in,
                                  accumulator_t *const SFEM_RESTRICT    out) {
        static constexpr int VECTOR_SIZE = 32;

        scalar_t out0[VECTOR_SIZE];
        scalar_t out1[VECTOR_SIZE];
        scalar_t out2[VECTOR_SIZE];
        scalar_t out3[VECTOR_SIZE];
        scalar_t out4[VECTOR_SIZE];
        scalar_t out5[VECTOR_SIZE];
        scalar_t out6[VECTOR_SIZE];
        scalar_t out7[VECTOR_SIZE];
        scalar_t out8[VECTOR_SIZE];
        scalar_t out9[VECTOR_SIZE];

        scalar_t u0[VECTOR_SIZE];
        scalar_t u1[VECTOR_SIZE];
        scalar_t u2[VECTOR_SIZE];
        scalar_t u3[VECTOR_SIZE];
        scalar_t u4[VECTOR_SIZE];
        scalar_t u5[VECTOR_SIZE];
        scalar_t u6[VECTOR_SIZE];
        scalar_t u7[VECTOR_SIZE];
        scalar_t u8[VECTOR_SIZE];
        scalar_t u9[VECTOR_SIZE];

        scalar_t fff0[VECTOR_SIZE];
        scalar_t fff1[VECTOR_SIZE];
        scalar_t fff2[VECTOR_SIZE];
        scalar_t fff3[VECTOR_SIZE];
        scalar_t fff4[VECTOR_SIZE];
        scalar_t fff5[VECTOR_SIZE];

        for (ptrdiff_t evbegin = e_start; evbegin < e_end; evbegin += VECTOR_SIZE) {
            const ptrdiff_t nelems = MIN((ptrdiff_t)VECTOR_SIZE, e_end - evbegin);

            // NOTE(zulianp): This transposition could be avoided by having the SoA layout from the start
            for (ptrdiff_t e = 0; e < nelems; e++) {
                const ptrdiff_t eidx = (evbegin + e) * 6;
                fff0[e]              = fff[eidx];
                fff1[e]              = fff[eidx + 1];
                fff2[e]              = fff[eidx + 2];
                fff3[e]              = fff[eidx + 3];
                fff4[e]              = fff[eidx + 4];
                fff5[e]              = fff[eidx + 5];
            }

            for (ptrdiff_t e = 0; e < nelems; e++) {
                const ptrdiff_t eidx = evbegin + e;
                u0[e]                = in[elements[0][eidx]];
                u1[e]                = in[elements[1][eidx]];
                u2[e]                = in[elements[2][eidx]];
                u3[e]                = in[elements[3][eidx]];
                u4[e]                = in[elements[4][eidx]];
                u5[e]                = in[elements[5][eidx]];
                u6[e]                = in[elements[6][eidx]];
                u7[e]                = in[elements[7][eidx]];
                u8[e]                = in[elements[8][eidx]];
                u9[e]                = in[elements[9][eidx]];
            }

#pragma omp simd
            for (ptrdiff_t e = 0; e < nelems; e++) {
                tet10_laplacian_apply_fff_soa(fff0[e],
                                              fff1[e],
                                              fff2[e],
                                              fff3[e],
                                              fff4[e],
                                              fff5[e],
                                              u0[e],
                                              u1[e],
                                              u2[e],
                                              u3[e],
                                              u4[e],
                                              u5[e],
                                              u6[e],
                                              u7[e],
                                              u8[e],
                                              u9[e],
                                              &out0[e],
                                              &out1[e],
                                              &out2[e],
                                              &out3[e],
                                              &out4[e],
                                              &out5[e],
                                              &out6[e],
                                              &out7[e],
                                              &out8[e],
                                              &out9[e]);
            }

            for (ptrdiff_t e = 0; e < nelems; e++) {
                const ptrdiff_t eidx = evbegin + e;
                out[elements[0][eidx]] += out0[e];
                out[elements[1][eidx]] += out1[e];
                out[elements[2][eidx]] += out2[e];
                out[elements[3][eidx]] += out3[e];
                out[elements[4][eidx]] += out4[e];
                out[elements[5][eidx]] += out5[e];
                out[elements[6][eidx]] += out6[e];
                out[elements[7][eidx]] += out7[e];
                out[elements[8][eidx]] += out8[e];
                out[elements[9][eidx]] += out9[e];
            }
        }
    }
};

template <bool TEAM, typename pack_idx_t>
static int packed_laplacian_apply(smesh::ElemType                       element_type,
                                  const ptrdiff_t                       n_packs,
                                  const ptrdiff_t                       n_elements_per_pack,
                                  const ptrdiff_t                       n_elements,
                                  const ptrdiff_t                       max_nodes_per_pack,
                                  pack_idx_t **const SFEM_RESTRICT      elements,
                                  const jacobian_t *const SFEM_RESTRICT fff,
                                  const ptrdiff_t *const SFEM_RESTRICT  owned_nodes_ptr,
                                  const ptrdiff_t *const SFEM_RESTRICT  n_shared_nodes,
                                  const ptrdiff_t *const SFEM_RESTRICT  ghost_ptr,
                                  const idx_t *const SFEM_RESTRICT      ghost_idx,
                                  const real_t *const SFEM_RESTRICT     u,
                                  real_t *const SFEM_RESTRICT           values,
                                  PackedLaplacianScratch               &scratch) {
    switch (element_type) {
        case smesh::TET4:
            return PackedLaplacianApply<PackedIdxType, 4, Tet4MicroKernel<PackedIdxType>>::template apply<TEAM>(n_packs,
                                                                                                 n_elements_per_pack,
                                                                                                 n_elements,
                                                                                                 max_nodes_per_pack,
                                                                                                 elements,
                                                                                                 fff,
                                                                                                 owned_nodes_ptr,
                                                                                                 n_shared_nodes,
                                                                                                 ghost_ptr,
                                                                                                 ghost_idx,
                                                                                                 u,
                                                                                                 values,
                                                                                                 scratch);
        case smesh::HEX8:
            return PackedLaplacianApply<PackedIdxType, 8, Hex8MicroKernel<PackedIdxType>>::template apply<TEAM>(n_packs,
                                                                                                 n_elements_per_pack,
                                                                                                 n_elements,
                                                                                                 max_nodes_per_pack,
                                                                                                 elements,
                                                                                                 fff,
                                                                                                 owned_nodes_ptr,
                                                                                                 n_shared_nodes,
                                                                                                 ghost_ptr,
                                                                                                 ghost_idx,
                                                                                                 u,
                                                                                                 values,
                                                                                                 scratch);
        case smesh::TET10:
            return PackedLaplacianApply<PackedIdxType, 10, Tet10MicroKernel<PackedIdxType>>::template apply<TEAM>(n_packs,
                                                                                                   n_elements_per_pack,
                                                                                                   n_elements,
                                                                                                   max_nodes_per_pack,
                                                                                                   elements,
                                                                                                   fff,
                                                                                                   owned_nodes_ptr,
                                                                                                   n_shared_nodes,
                                                                                                   ghost_ptr,
                                                                                                   ghost_idx,
                                                                                                   u,
                                                                                                   values,
                                                                                                   scratch);
        default: {
            SFEM_ERROR("packed_laplacian_apply not implemented for type %s\n", type_to_string(element_type));
            return SFEM_FAILURE;
        }
    }
}

template <bool TEAM, typename pack_idx_t>
static int packed_laplacian_apply_two_pass(smesh::ElemType                       element_type,
                                           const ptrdiff_t                       n_packs,
                                           const ptrdiff_t                       n_elements_per_pack,
                                           const ptrdiff_t                       n_elements,
                                           const ptrdiff_t                       max_nodes_per_pack,
                                           pack_idx_t **const SFEM_RESTRICT      elements,
                                           const jacobian_t *const SFEM_RESTRICT fff,
                                           const ptrdiff_t *const SFEM_RESTRICT  owned_nodes_ptr,
                                           const ptrdiff_t *const SFEM_RESTRICT  ghost_ptr,
                                           const idx_t *const SFEM_RESTRICT      ghost_idx,
                                           const ptrdiff_t                       n_ghost_reduce_rows,
                                           const ptrdiff_t *const SFEM_RESTRICT  ghost_reduce_ptr,
                                           const ptrdiff_t *const SFEM_RESTRICT  ghost_reduce_idx,
                                           const idx_t *const SFEM_RESTRICT      ghost_reduce_dest,
                                           real_t *const SFEM_RESTRICT           ghost_buf,
                                           const real_t *const SFEM_RESTRICT     u,
                                           real_t *const SFEM_RESTRICT           values,
                                           PackedLaplacianScratch               &scratch) {
    switch (element_type) {
        case smesh::TET4:
            return PackedLaplacianApply<PackedIdxType, 4, Tet4MicroKernel<PackedIdxType>>::template apply_two_pass<TEAM>(
                    n_packs,
                    n_elements_per_pack,
                    n_elements,
                    max_nodes_per_pack,
                    elements,
                    fff,
                    owned_nodes_ptr,
                    ghost_ptr,
                    ghost_idx,
                    n_ghost_reduce_rows,
                    ghost_reduce_ptr,
                    ghost_reduce_idx,
                    ghost_reduce_dest,
                    ghost_buf,
                    u,
                    values,
                    scratch);
        case smesh::HEX8:
            return PackedLaplacianApply<PackedIdxType, 8, Hex8MicroKernel<PackedIdxType>>::template apply_two_pass<TEAM>(
                    n_packs,
                    n_elements_per_pack,
                    n_elements,
                    max_nodes_per_pack,
                    elements,
                    fff,
                    owned_nodes_ptr,
                    ghost_ptr,
                    ghost_idx,
                    n_ghost_reduce_rows,
                    ghost_reduce_ptr,
                    ghost_reduce_idx,
                    ghost_reduce_dest,
                    ghost_buf,
                    u,
                    values,
                    scratch);
        case smesh::TET10:
            return PackedLaplacianApply<PackedIdxType, 10, Tet10MicroKernel<PackedIdxType>>::template apply_two_pass<TEAM>(
                    n_packs,
                    n_elements_per_pack,
                    n_elements,
                    max_nodes_per_pack,
                    elements,
                    fff,
                    owned_nodes_ptr,
                    ghost_ptr,
                    ghost_idx,
                    n_ghost_reduce_rows,
                    ghost_reduce_ptr,
                    ghost_reduce_idx,
                    ghost_reduce_dest,
                    ghost_buf,
                    u,
                    values,
                    scratch);
        default: {
            SFEM_ERROR("packed_laplacian_apply_two_pass not implemented for type %s\n", type_to_string(element_type));
            return SFEM_FAILURE;
        }
    }
}

namespace sfem {

    class PackedLaplacian::Impl {
    public:
        std::shared_ptr<FunctionSpace>                       space;  ///< Function space for the operator
        std::shared_ptr<MultiDomainOp>                       domains;
        std::shared_ptr<FunctionSpace::PackedMesh>           packed;
        std::vector<SharedBuffer<jacobian_t>>                fff;
        std::vector<std::shared_ptr<PackedLaplacianScratch>> scratch;
        std::vector<SharedBuffer<real_t>>                    ghost_buf;
        bool                                                 use_two_pass{false};

        // Each block's packs as raw pointers, made at initialize: a product, which every thread of a
        // region runs, then copies no shared pointer.
        struct PackView {
            ptrdiff_t               n_packs{0};
            ptrdiff_t               n_elements_per_pack{0};
            ptrdiff_t               n_elements{0};
            PackedIdxType         **elements{nullptr};
            const jacobian_t       *fff{nullptr};
            const ptrdiff_t        *owned_nodes_ptr{nullptr};
            const ptrdiff_t        *n_shared{nullptr};
            const ptrdiff_t        *ghost_ptr{nullptr};
            const idx_t            *ghost_idx{nullptr};
            ptrdiff_t               n_ghost_reduce_rows{0};
            const ptrdiff_t        *ghost_reduce_ptr{nullptr};
            const ptrdiff_t        *ghost_reduce_idx{nullptr};
            const idx_t            *ghost_reduce_dest{nullptr};
            real_t                 *ghost_buf{nullptr};
            PackedLaplacianScratch *scratch{nullptr};
        };
        std::vector<PackView> views;

#if SFEM_PRINT_THROUGHPUT
        std::unique_ptr<OpTracer> op_profiler;
#endif
        Impl(const std::shared_ptr<FunctionSpace> &space) : space(space) {
#if SFEM_PRINT_THROUGHPUT
            op_profiler = std::make_unique<OpTracer>(space, "PackedLaplacian::apply");
#endif
            use_two_pass = smesh::Env::read("SFEM_PACKED_TWO_PASS", false);
        }
        ~Impl() {}

        void print_info() { domains->print_info(); }

        int iterate(const std::function<int(const OpDomain &)> &func) { return domains->iterate(func); }

        /// The metric of pack block b times the diffusion coefficient `k` of its domain.
        int fill_metric(const int b, const OpDomain &domain) {
            auto mesh_ptr = space->mesh();
            auto fff_src =
                    smesh::FFF::create_AoS(mesh_ptr, smesh::MEMORY_SPACE_HOST, block_id_for_packed(*mesh_ptr, *domain.block));
            if (!fff_src) {
                return SFEM_FAILURE;
            }
            const real_t            k   = domain.parameters->get_real_value("k", 1);
            const ptrdiff_t         n   = domain.block->n_elements() * 6;
            const jacobian_t *const src = fff_src->fff_AoS()->data();
            jacobian_t *const       dst = fff[b]->data();
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < n; ++i) {
                dst[i] = static_cast<jacobian_t>(k * src[i]);
            }
            return SFEM_SUCCESS;
        }
    };

    ptrdiff_t PackedLaplacian::n_dofs_domain() const { return impl_->space->n_dofs(); }

    ptrdiff_t PackedLaplacian::n_dofs_image() const { return impl_->space->n_dofs(); }

    int PackedLaplacian::initialize(const std::vector<std::string> &block_names) {
        SFEM_TRACE_SCOPE("PackedLaplacian::initialize");
        impl_->domains = std::make_shared<MultiDomainOp>(impl_->space, block_names);
        if (impl_->domains->require_supported_types("PackedLaplacian", [](const smesh::ElemType type) {
                return type == smesh::TET4 || type == smesh::TET10 || type == smesh::HEX8;
            }) != SFEM_SUCCESS) {
            return SFEM_FAILURE;
        }

        if (!impl_->space->has_packed_mesh()) {
            fprintf(stderr, "[Warning] PackedLaplacian: Initializing packed mesh, outer states may be inconsistent!\n");
            impl_->space->initialize_packed_mesh();
            fprintf(stderr, "[Warning] PackedLaplacian: Packed mesh initialized\n");
        }
        impl_->packed = impl_->space->packed_mesh();

        impl_->scratch.resize(impl_->packed->n_blocks());
        impl_->ghost_buf.resize(impl_->packed->n_blocks());
        for (int b = 0; b < impl_->packed->n_blocks(); b++) {
            impl_->scratch[b] = std::make_shared<PackedLaplacianScratch>(impl_->packed->max_nodes_per_pack());
            const ptrdiff_t n_ghost = impl_->packed->n_ghost_entries(b);
            impl_->ghost_buf[b]     = create_host_buffer<real_t>(n_ghost > 0 ? n_ghost : 1);
        }

        impl_->fff.resize(impl_->packed->n_blocks());
        for (int b = 0; b < impl_->packed->n_blocks(); b++) {
            auto name   = impl_->packed->block_name(b);
            auto domain = impl_->domains->domains().find(name);
            if (domain == impl_->domains->domains().end()) {
                SFEM_ERROR("Domain %s not found", name.c_str());
            }

            domain->second.user_data = std::static_pointer_cast<void>(std::make_shared<int>(b));
            impl_->fff[b]            = create_host_buffer<jacobian_t>(domain->second.block->n_elements() * 6);

            if (impl_->fill_metric(b, domain->second) != SFEM_SUCCESS) {
                return SFEM_FAILURE;
            }
        }

        impl_->views.resize(impl_->packed->n_blocks());
        for (int b = 0; b < impl_->packed->n_blocks(); b++) {
            auto &v               = impl_->views[b];
            auto  elements        = impl_->packed->elements(b);
            v.n_packs             = impl_->packed->n_packs(b);
            v.n_elements_per_pack = impl_->packed->n_elements_per_pack(b);
            v.n_elements          = elements->extent(1);
            v.elements            = elements->data();
            v.fff                 = impl_->fff[b]->data();
            v.owned_nodes_ptr     = impl_->packed->owned_nodes_ptr(b)->data();
            v.n_shared            = impl_->packed->n_shared(b)->data();
            v.ghost_ptr           = impl_->packed->ghost_ptr(b)->data();
            v.ghost_idx           = impl_->packed->ghost_idx(b)->data();
            v.ghost_buf           = impl_->ghost_buf[b]->data();
            v.scratch             = impl_->scratch[b].get();
            if (impl_->use_two_pass) {
                v.n_ghost_reduce_rows = impl_->packed->n_ghost_reduce_rows(b);
                v.ghost_reduce_ptr    = impl_->packed->ghost_reduce_ptr(b)->data();
                v.ghost_reduce_idx    = impl_->packed->ghost_reduce_idx(b)->data();
                v.ghost_reduce_dest   = impl_->packed->ghost_reduce_dest(b)->data();
            }
        }

        return SFEM_SUCCESS;
    }

    std::unique_ptr<Op> PackedLaplacian::create(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("PackedLaplacian::create");

        assert(1 == space->block_size());

        auto ret = std::make_unique<PackedLaplacian>(space);
        return ret;
    }

    std::shared_ptr<Op> PackedLaplacian::lor(const std::shared_ptr<FunctionSpace> & /*space*/) {
        fprintf(stderr, "PackedLaplacian: no kernels for the elements of a low-order refinement\n");
        return nullptr;
    }

    std::shared_ptr<Op> PackedLaplacian::derefine(const std::shared_ptr<FunctionSpace> &space) {
        auto ret = std::make_shared<PackedLaplacian>(space);
        if (ret->initialize(impl_->domains->block_names()) != SFEM_SUCCESS) return nullptr;
        for (const auto &domain : impl_->domains->domains()) {
            ret->set_value_in_block(domain.first, "k", domain.second.parameters->get_real_value("k", 1));
        }
        return ret;
    }

    PackedLaplacian::PackedLaplacian(const std::shared_ptr<FunctionSpace> &space) : impl_(std::make_unique<Impl>(space)) {}

    PackedLaplacian::~PackedLaplacian() = default;

    int PackedLaplacian::hessian_crs(const real_t *const  /*x*/,
                                     const count_t *const /*rowptr*/,
                                     const idx_t *const   /*colidx*/,
                                     real_t *const        /*values*/) {
        // SFEM_TRACE_SCOPE("PackedLaplacian::hessian_crs");

        // auto mesh  = impl_->space->mesh();
        // auto graph = impl_->space->dof_to_dof_graph();
        // int  err   = SFEM_SUCCESS;

        // impl_->iterate([&](const OpDomain &domain) {
        //     return laplacian_crs(domain.element_type,
        //                          domain.block->n_elements(),
        //                          mesh->n_nodes(),
        //                          domain.block->elements()->data(),
        //                          mesh->points()->data(),
        //                          graph->rowptr()->data(),
        //                          graph->colidx()->data(),
        //                          values);
        // });

        // return err;
        SFEM_ERROR("PackedLaplacian::hessian_crs not implemented");
        return SFEM_FAILURE;
    }

    int PackedLaplacian::hessian_crs_sym(const real_t *const  /*x*/,
                                         const count_t *const /*rowptr*/,
                                         const idx_t *const   /*colidx*/,
                                         real_t *const        /*diag_values*/,
                                         real_t *const        /*off_diag_values*/) {
        SFEM_TRACE_SCOPE("PackedLaplacian::hessian_crs_sym");

        // auto mesh = impl_->space->mesh();
        // int  err  = SFEM_SUCCESS;

        // impl_->iterate([&](const OpDomain &domain) {
        //     return laplacian_crs_sym(domain.element_type,
        //                              domain.block->n_elements(),
        //                              mesh->n_nodes(),
        //                              domain.block->elements()->data(),
        //                              mesh->points()->data(),
        //                              rowptr,
        //                              colidx,
        //                              diag_values,
        //                              off_diag_values);
        // });

        // return err;
        SFEM_ERROR("PackedLaplacian::hessian_crs_sym not implemented");
        return SFEM_FAILURE;
    }

    int PackedLaplacian::hessian_diag(const real_t *const /*x*/, real_t *const /*values*/) {
        SFEM_TRACE_SCOPE("PackedLaplacian::hessian_diag");

        // auto mesh = impl_->space->mesh();
        // int  err  = SFEM_SUCCESS;

        // impl_->iterate([&](const OpDomain &domain) {
        //     return laplacian_diag(domain.element_type,
        //                           domain.block->n_elements(),
        //                           mesh->n_nodes(),
        //                           domain.block->elements()->data(),
        //                           mesh->points()->data(),
        //                           values);
        // });

        // return err;
        SFEM_ERROR("PackedLaplacian::hessian_diag not implemented");
        return SFEM_FAILURE;
    }

    int PackedLaplacian::gradient(const real_t *const /*x*/, real_t *const /*out*/) {
        SFEM_TRACE_SCOPE("PackedLaplacian::gradient");

        // auto mesh = impl_->space->mesh();
        // return impl_->iterate([&](const OpDomain &domain) {
        //     return laplacian_assemble_gradient(domain.element_type,
        //                                        domain.block->n_elements(),
        //                                        mesh->n_nodes(),
        //                                        domain.block->elements()->data(),
        //                                        mesh->points()->data(),
        //                                        x,
        //                                        out);
        // });
        SFEM_ERROR("PackedLaplacian::gradient not implemented");
        return SFEM_FAILURE;
    }

    template <bool TEAM>
    int PackedLaplacian::apply_packs(const real_t *const h, real_t *const out) {
        const ptrdiff_t max_nodes_per_pack = impl_->packed->max_nodes_per_pack();
        return impl_->iterate([&](const OpDomain &domain) {
            const int   b = *static_cast<const int *>(domain.user_data.get());
            const auto &v = impl_->views[b];
            if (impl_->use_two_pass) {
                return packed_laplacian_apply_two_pass<TEAM, PackedIdxType>(domain.element_type,
                                                                            v.n_packs,
                                                                            v.n_elements_per_pack,
                                                                            v.n_elements,
                                                                            max_nodes_per_pack,
                                                                            v.elements,
                                                                            v.fff,
                                                                            v.owned_nodes_ptr,
                                                                            v.ghost_ptr,
                                                                            v.ghost_idx,
                                                                            v.n_ghost_reduce_rows,
                                                                            v.ghost_reduce_ptr,
                                                                            v.ghost_reduce_idx,
                                                                            v.ghost_reduce_dest,
                                                                            v.ghost_buf,
                                                                            h,
                                                                            out,
                                                                            *v.scratch);
            }
            return packed_laplacian_apply<TEAM, PackedIdxType>(domain.element_type,
                                                               v.n_packs,
                                                               v.n_elements_per_pack,
                                                               v.n_elements,
                                                               max_nodes_per_pack,
                                                               v.elements,
                                                               v.fff,
                                                               v.owned_nodes_ptr,
                                                               v.n_shared,
                                                               v.ghost_ptr,
                                                               v.ghost_idx,
                                                               h,
                                                               out,
                                                               *v.scratch);
        });
    }

    int PackedLaplacian::apply(const real_t *const x, const real_t *const h, real_t *const out) {
        SFEM_TRACE_SCOPE("PackedLaplacian::apply");
        SFEM_OP_CAPTURE();
        if (!team_supported()) return apply_packs<false>(h, out);
        return op_team_region(*this, impl_->space->n_dofs(), [&](const Team &team) {
            return team_apply(team, x, h, out, ElementScope::ALL);
        });
    }

    // A packed mesh is a single rank's: OWNED_NOT_SHARED is every element, SHARED_AND_AURA none.
    bool PackedLaplacian::team_supported() const { return !mesh_is_distributed(*impl_->space->mesh()); }

    int PackedLaplacian::team_apply(const Team &team,
                                    const real_t *const /*x*/,
                                    const real_t *const h,
                                    real_t *const       out,
                                    const ElementScope  scope) {
        (void)team;
        if (scope == ElementScope::SHARED_AND_AURA) return SFEM_SUCCESS;
        return apply_packs<true>(h, out);
    }

    int PackedLaplacian::value(const real_t * /*x*/, real_t *const /*out*/) {
        SFEM_TRACE_SCOPE("PackedLaplacian::value");

        // auto mesh = impl_->space->mesh();
        // return impl_->iterate([&](const OpDomain &domain) {
        //     return laplacian_assemble_value(domain.element_type,
        //                                     domain.block->n_elements(),
        //                                     mesh->n_nodes(),
        //                                     domain.block->elements()->data(),
        //                                     mesh->points()->data(),
        //                                     x,
        //                                     out);
        // });
        SFEM_ERROR("PackedLaplacian::value not implemented");
        return SFEM_FAILURE;
    }

    int PackedLaplacian::report(const real_t *const) { return SFEM_SUCCESS; }

    std::shared_ptr<Op> PackedLaplacian::clone() const {
        SFEM_ERROR("IMPLEMENT ME!\n");
        return nullptr;
    }

    void PackedLaplacian::set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) {
        impl_->domains->set_value_in_block(block_name, var_name, value);
        if (var_name != "k") return;
        for (const auto &domain : impl_->domains->domains()) {
            if (!block_name.empty() && block_name != domain.first) continue;
            const int b = *std::static_pointer_cast<int>(domain.second.user_data);
            if (impl_->fill_metric(b, domain.second) != SFEM_SUCCESS) SFEM_ERROR("PackedLaplacian: the metric failed\n");
        }
    }

    void PackedLaplacian::override_element_types(const std::vector<smesh::ElemType> &element_types) {
        impl_->domains->override_element_types(element_types);
    }
}  // namespace sfem

