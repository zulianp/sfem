#include "sfem_NodeObstacleView.hpp"

#include <algorithm>
#include <cmath>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "sfem_BSR.hpp"
#include "sfem_fixed_chunks.hpp"
#include "sfem_TangentValues.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_node_obstacle_kernels.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_NodeObstacleView_cuda.hpp"
#endif

namespace sfem {

    namespace {
        void normal_at(const NodeObstacleView &c, const ptrdiff_t i, real_t *const n) {
            for (int d = 0; d < 3; ++d) n[d] = c.normals[d][i];
        }

        // Its sampled normal where nodes are held (NodeObstacleView::held), else zero.
        void sampled_at(const NodeObstacleView &c, const ptrdiff_t i, real_t *const s) {
            for (int d = 0; d < 3; ++d) s[d] = c.held ? c.sampled[d][i] : real_t(0);
        }

        // Inside a region, the calling thread's share of n: contiguous, as schedule(static) gives.
        void thread_share(const ptrdiff_t n, ptrdiff_t *const first, ptrdiff_t *const end) {
            int tid = 0, threads = 1;
#ifdef _OPENMP
            tid     = omp_get_thread_num();
            threads = omp_get_num_threads();
#endif
            blas_chunk_bounds(n, threads, tid, first, end);
        }
    }  // namespace

    void node_obstacle_frames(const NodeObstacleView &c, const int dir) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_frames(c, dir);
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < c.size; ++i) {
            ::node_obstacle_frame(c.normals[0][i], c.normals[1][i], c.normals[2][i], dir, &c.frames[9 * i]);
        }
    }

    void node_obstacle_hold(const ExecutionContext    &context,
                            const ptrdiff_t            size,
                            const mask_t *const        held,
                            const real_t *const        sampled_gap,
                            const real_t *const *const sampled,
                            real_t *const              gap,
                            real_t *const *const       normals) {
#ifdef SFEM_ENABLE_CUDA
        if (context.space() == EXECUTION_SPACE_DEVICE)
            return d_node_obstacle_hold(size, held, sampled_gap, sampled, gap, normals, context.stream());
#else
        (void)context;
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < size; ++i) {
            ::node_obstacle_hold(held[i],
                                 sampled_gap[i],
                                 sampled[0][i],
                                 sampled[1][i],
                                 sampled[2][i],
                                 &gap[i],
                                 &normals[0][i],
                                 &normals[1][i],
                                 &normals[2][i]);
        }
    }

    void node_obstacle_hold_curvature(const NodeObstacleView &c, real_t *const *const curvature) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_hold_curvature(c, curvature);
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < c.size; ++i) {
            if (!c.held[i]) continue;
            real_t n[3], s[3], C[6];
            normal_at(c, i, n);
            sampled_at(c, i, s);
            for (int k = 0; k < 6; ++k) C[k] = curvature[k][i];
            ::node_obstacle_hold_curvature(c.held[i], ::node_obstacle_share(n, s), C);
            for (int k = 0; k < 6; ++k) curvature[k][i] = C[k];
        }
    }

    void node_obstacle_to_frame(const NodeObstacleView &c,
                                const real_t *const     s,
                                const real_t *const     in,
                                real_t *const           out,
                                const ptrdiff_t         first,
                                const ptrdiff_t         end) {
        for (ptrdiff_t node = first; node < end; ++node) {
            ::node_obstacle_scaled_to_frame(c.frame_of[node] < 0 ? nullptr : &c.frames[9 * (ptrdiff_t)c.frame_of[node]], s ? &s[node * 3] : nullptr, &in[node * 3], &out[node * 3]);
        }
    }

    void node_obstacle_from_frame(const NodeObstacleView &c,
                                  const real_t *const     s,
                                  const real_t *const     in,
                                  real_t *const           out,
                                  const ptrdiff_t         first,
                                  const ptrdiff_t         end) {
        for (ptrdiff_t node = first; node < end; ++node) {
            ::node_obstacle_scaled_from_frame(c.frame_of[node] < 0 ? nullptr : &c.frames[9 * (ptrdiff_t)c.frame_of[node]], s ? &s[node * 3] : nullptr, &in[node * 3], &out[node * 3]);
        }
    }

    void node_obstacle_to_frame(const NodeObstacleView &c, const real_t *const s, const real_t *const in, real_t *const out) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_to_frame(c, s, in, out);
#endif
#pragma omp parallel
        {
            ptrdiff_t first, end;
            thread_share(c.n_nodes, &first, &end);
            node_obstacle_to_frame(c, s, in, out, first, end);
        }
    }

    void node_obstacle_from_frame(const NodeObstacleView &c, const real_t *const s, const real_t *const in, real_t *const out) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_from_frame(c, s, in, out);
#endif
#pragma omp parallel
        {
            ptrdiff_t first, end;
            thread_share(c.n_nodes, &first, &end);
            node_obstacle_from_frame(c, s, in, out, first, end);
        }
    }

    void node_obstacle_upper_bound(const NodeObstacleView &c,
                                   const ptrdiff_t         ndofs,
                                   const real_t            unbounded,
                                   const real_t *const     lift,
                                   real_t *const           ub) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_upper_bound(c, ndofs, unbounded, lift, ub);
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            ub[i] = unbounded;
        }
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < c.size; ++i) {
            const ptrdiff_t dof = (ptrdiff_t)c.idx[i] * 3;
            real_t          n[3], s[3];
            normal_at(c, i, n);
            sampled_at(c, i, s);
            ub[dof] = ::node_obstacle_bound(c.held ? c.held[i] : 0, c.gap[i], n, s, &lift[dof], unbounded);
        }
    }

    void node_obstacle_scaling(const NodeObstacleView &c,
                               const ptrdiff_t         ndofs,
                               const real_t *const     ub,
                               real_t *const           inverse_scale,
                               real_t *const           scale,
                               real_t *const           scaled_bound) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_scaling(c, ndofs, ub, inverse_scale, scale, scaled_bound);
#endif
        real_t *const d = inverse_scale;
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < c.size; ++i) {
            real_t *const di   = &d[(ptrdiff_t)c.idx[i] * 3];
            const real_t  mean = ::node_obstacle_mean(c.held ? c.held[i] : 0, di);
            for (int k = 0; k < 3; ++k) di[k] = mean;
        }
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            const real_t root = d[i] > 0 ? std::sqrt(d[i]) : real_t(1);
            scale[i]          = 1 / root;
            inverse_scale[i]  = root;
            scaled_bound[i]   = ub[i] * root;
        }
    }

    void node_obstacle_offset_gap(const ExecutionContext &context,
                                  const ptrdiff_t         size,
                                  const real_t            shift,
                                  const real_t            cutoff,
                                  const real_t            release,
                                  const real_t *const     p0,
                                  real_t *const           gap,
                                  real_t *const *const    normals) {
#ifdef SFEM_ENABLE_CUDA
        if (context.space() == EXECUTION_SPACE_DEVICE)
            return d_node_obstacle_offset_gap(size, shift, cutoff, release, p0, gap, normals, context.stream());
#else
        (void)context;
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < size; ++i) {
            ::node_obstacle_offset_gap(
                    shift, cutoff, p0 ? release * p0[i] : real_t(0), &gap[i], &normals[0][i], &normals[1][i], &normals[2][i]);
        }
    }

    void node_obstacle_kkt(const NodeObstacleView &c,
                           const real_t *const     k,
                           real_t *const           projected,
                           real_t *const           complementarity,
                           real_t *const           penetration) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_kkt(c, k, projected, complementarity, penetration);
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < c.size; ++i) {
            const ptrdiff_t node = c.idx[i];
            real_t          n[3];
            normal_at(c, i, n);
            c.mu[i]        = ::node_obstacle_kkt(n, &projected[node * 3], c.gap[i], k[node * 3], &complementarity[i]);
            penetration[i] = c.held && ::node_obstacle_prescribed(c.held[i], n) ? real_t(0) : -c.gap[i];
        }
    }

    void node_obstacle_curvature_bsr(const NodeObstacleView &c,
                                     const real_t *const     r,
                                     const real_t *const     k,
                                     const int               curvature,
                                     const real_t            sign,
                                     const count_t *const    rowptr,
                                     const idx_t *const      colidx,
                                     const smesh::PrimitiveType values_type,
                                     void *const             values) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) {
            d_node_obstacle_curvature_bsr(c, r, k, curvature, sign, rowptr, colidx, values_type, values);
            return;
        }
#endif
        with_tangent_values(values_type, values, [&](auto *const v) {
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < c.size; ++i) {
                const ptrdiff_t node = c.idx[i];
                real_t          n[3];
                normal_at(c, i, n);
                const real_t C[6] = {c.curvature[0][i], c.curvature[1][i], c.curvature[2][i], c.curvature[3][i], c.curvature[4][i], c.curvature[5][i]};
                auto *const  B    = bsr_diagonal_block(node, rowptr, colidx, 3, v);
                if (B) ::node_obstacle_curvature(n, C, &r[node * 3], c.gap[i], k[node * 3], curvature, sign, B);
            }
            return SFEM_SUCCESS;
        });
    }

    void node_obstacle_curvature_blocks(const NodeObstacleView &c,
                                        const real_t *const     r,
                                        const real_t *const     k,
                                        const int               curvature,
                                        real_t *const           blocks) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_curvature_blocks(c, r, k, curvature, blocks);
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < c.size; ++i) {
            const ptrdiff_t node = c.idx[i];
            real_t          n[3];
            normal_at(c, i, n);
            const real_t C[6] = {c.curvature[0][i], c.curvature[1][i], c.curvature[2][i], c.curvature[3][i], c.curvature[4][i], c.curvature[5][i]};
            real_t       B[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            ::node_obstacle_curvature(n, C, &r[node * 3], c.gap[i], k[node * 3], curvature, 1, B);
            ::node_obstacle_pack_sym(B, &blocks[6 * i]);
        }
    }

    void node_obstacle_apply_blocks(const NodeObstacleView &c, const real_t *const blocks, const real_t *const in, real_t *const out) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_apply_blocks(c, blocks, in, out);
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < c.size; ++i) {
            const ptrdiff_t node = c.idx[i];
            ::node_obstacle_packed_sym_apply(&blocks[6 * i], &in[node * 3], &out[node * 3]);
        }
    }

    void node_obstacle_extra(const NodeObstacleView &c,
                             const real_t *const     blocks,
                             const real_t            shift,
                             const real_t *const     reference,
                             const real_t *const     in,
                             real_t *const           out) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_extra(c, blocks, shift, reference, in, out);
#endif
#pragma omp parallel for
        for (ptrdiff_t node = 0; node < c.n_nodes; ++node) {
            real_t *const       o = &out[node * 3];
            const real_t *const x = &in[node * 3];
            o[0] = o[1] = o[2] = 0;
            const ptrdiff_t i = c.frame_of[node];
            if (blocks && i >= 0) ::node_obstacle_packed_sym_apply(&blocks[6 * i], x, o);
            if (shift != 0)
                for (int d = 0; d < 3; ++d) o[d] += shift * (reference[node * 3 + d] * x[d]);
        }
    }

    void node_obstacle_add_to_node_blocks(const NodeObstacleView &c,
                                          const real_t *const     blocks,
                                          const real_t            shift,
                                          const real_t *const     reference,
                                          real_t *const           out) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_add_to_node_blocks(c, blocks, shift, reference, out);
#endif
#pragma omp parallel for
        for (ptrdiff_t node = 0; node < c.n_nodes; ++node) {
            const ptrdiff_t i = c.frame_of[node];
            ::node_obstacle_add_to_block(
                    blocks && i >= 0 ? &blocks[6 * i] : nullptr, shift, &reference[node * 3], &out[node * 6]);
        }
    }

    void node_obstacle_apply_blocks(const NodeObstacleView &c,
                                    const real_t *const     blocks,
                                    const real_t *const     in,
                                    real_t *const           out,
                                    const ptrdiff_t         first,
                                    const ptrdiff_t         end) {
        for (ptrdiff_t node = first; node < end; ++node) {
            const ptrdiff_t i = c.frame_of[node];
            if (i >= 0) ::node_obstacle_packed_sym_apply(&blocks[6 * i], &in[node * 3], &out[node * 3]);
        }
    }

    void node_obstacle_blocks_diagonal(const NodeObstacleView &c, const real_t *const blocks, real_t *const d) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_blocks_diagonal(c, blocks, d);
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < c.size; ++i) {
            const ptrdiff_t node = c.idx[i];
            d[node * 3] += blocks[6 * i];
            d[node * 3 + 1] += blocks[6 * i + 3];
            d[node * 3 + 2] += blocks[6 * i + 5];
        }
    }

    void node_obstacle_reaction(const NodeObstacleView &c, real_t *const out) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_reaction(c, out);
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < c.size; ++i) {
            real_t n[3], s[3];
            normal_at(c, i, n);
            sampled_at(c, i, s);
            ::node_obstacle_reaction(c.held ? c.held[i] : 0, c.mu[i], n, s, &out[(ptrdiff_t)c.idx[i] * 3]);
        }
    }

    void node_obstacle_gap_field(const NodeObstacleView &c, real_t *const out) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_gap_field(c, out);
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < c.size; ++i) {
            for (int d = 0; d < 3; ++d) out[(ptrdiff_t)c.idx[i] * 3 + d] = c.gap[i] * c.normals[d][i];
        }
    }

    void node_obstacle_project_velocity(const NodeObstacleView &c, real_t *const v, const real_t dt) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) return d_node_obstacle_project_velocity(c, v, dt);
#endif
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < c.size; ++i) {
            if (c.gap[i] < 0) {
                for (int d = 0; d < 3; ++d) v[(ptrdiff_t)c.idx[i] * 3 + d] += c.gap[i] * c.normals[d][i] / dt;
            }
        }
    }

    void node_obstacle_norms(const NodeObstacleView &c,
                             const ptrdiff_t         n,
                             const real_t *const     projected,
                             const real_t *const     complementarity,
                             const real_t *const     penetration,
                             real_t                 &squares,
                             real_t                 &deepest) {
#ifdef SFEM_ENABLE_CUDA
        if (c.es == EXECUTION_SPACE_DEVICE) {
            return d_node_obstacle_norms(c, n, projected, complementarity, penetration, squares, deepest);
        }
#endif
        const auto blas = sfem::blas<real_t>(c.es);
        squares         = blas->dot(n, projected, projected) + blas->dot(c.size, complementarity, complementarity);
        deepest         = max_or_zero(c.es, c.size, penetration);
    }

    real_t max_or_zero(const ExecutionContext &context, const ptrdiff_t n, const real_t *const x) {
#ifdef SFEM_ENABLE_CUDA
        if (context.space() == EXECUTION_SPACE_DEVICE) return d_max_or_zero(n, x, context.stream());
#else
        (void)context;
#endif
        real_t m = 0;
#pragma omp parallel for reduction(max : m)
        for (ptrdiff_t i = 0; i < n; ++i) m = std::max(m, x[i]);
        return m;
    }

}  // namespace sfem
