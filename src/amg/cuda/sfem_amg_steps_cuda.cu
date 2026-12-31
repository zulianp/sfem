#include "sfem_amg_steps_cuda.hpp"

#include "mask_cuda.cuh"
#include "sfem_aggregation_cuda.hpp"
#include "sfem_amg_codes.hpp"
#include "sfem_amg_cuda.hpp"
#include "sfem_amg_halo_cuda.cuh"
#include "sfem_blas_factory.hpp"
#include "sfem_device_work.cuh"
#include "sfem_independent_set.hpp"
#include "sfem_invert_semidefinite.hpp"
#include "sfem_joined_nodes_cuda.hpp"
#include "sfem_precision.hpp"
#include "sfem_reduction_scratch_cuda.hpp"
#include "sfem_sparse_product_cuda.cuh"

#include <utility>

namespace sfem {

    namespace {

        __global__ void inverse_diagonal_kernel(const ptrdiff_t      n,
                                                const int            bs,
                                                const count_t *const rowptr,
                                                const idx_t *const   colidx,
                                                const float *const   values,
                                                float *const         inverse) {
            SFEM_THREAD_ITEM(i, n);
            const count_t k = d_diagonal_entry(i, rowptr, colidx);
            if (k < 0) {
                for (int d = 0; d < bs * bs; ++d) inverse[i * bs * bs + d] = 0;
                return;
            }
            const float *const D = &values[ptrdiff_t(k) * bs * bs];
            double             a[AMG_MAX_ENTRIES];
            for (int d = 0; d < bs; ++d) {
                for (int e = 0; e < bs; ++e) a[d * bs + e] = 0.5 * (double(D[d * bs + e]) + D[e * bs + d]);
            }
            invert_semidefinite(bs, a, &inverse[i * bs * bs]);
        }

        __global__ void random_kernel(const ptrdiff_t n, const mask_t *const held, real_t *const r) {
            SFEM_THREAD_ITEM(i, n);
            r[i] = held && cu_mask_get(i, held) ? 0 : random_entry(uint64_t(i));
        }

        constexpr int DOT_THREADS = 128;

        // The sum of each block of threads.
        __global__ void dot_kernel(const ptrdiff_t n, const real_t *const x, const real_t *const y, double *const partial) {
            __shared__ double sums[DOT_THREADS];
            const int         lane = threadIdx.x;
            double            sum  = 0;
            for (ptrdiff_t i = (ptrdiff_t)blockIdx.x * blockDim.x + lane; i < n; i += (ptrdiff_t)blockDim.x * gridDim.x) {
                sum += double(x[i]) * y[i];
            }
            sums[lane] = sum;
            for (int half = blockDim.x / 2; half > 0; half /= 2) {
                __syncthreads();
                if (lane < half) sums[lane] += sums[lane + half];
            }
            if (lane == 0) partial[blockIdx.x] = sums[0];
        }

        // x.y, the same in every run: the blocks' sums are added in their order. The prolongation depends on the
        // eigenvalue estimate, in float32 on its last digits.
        double dot(const ptrdiff_t n, const real_t *const x, const real_t *const y, const cudaStream_t stream) {
            const ptrdiff_t blocks  = reduction_blocks(n, DOT_THREADS);
            const auto      scratch = reduction_scratch<double>(blocks);
            dot_kernel<<<blocks, DOT_THREADS, 0, stream>>>(n, x, y, scratch.device);
            SFEM_CHECK_LAUNCH(stream);
            SFEM_CUDA_CHECK(
                    cudaMemcpyAsync(scratch.host, scratch.device, blocks * sizeof(double), cudaMemcpyDeviceToHost, stream));
            SFEM_CUDA_CHECK(cudaStreamSynchronize(stream));
            double sum = 0;
            for (ptrdiff_t b = 0; b < blocks; ++b) sum += scratch.host[b];
            return sum;
        }

        // The vectors of sfem::largest_eigenvalue.
        struct LanczosVectors {
            Operator<real_t>                   &A;
            const int                           bs;
            const float *const                  inverse_diagonal;
            const std::shared_ptr<DeviceWork>   work;
            const AMGHalo *const                halo;
            const mask_t *const                 held;
            const JoinedNodes *const            joined;
            const ptrdiff_t                     dofs  = A.rows();
            const std::shared_ptr<BLAS<real_t>> blas  = sfem::blas<real_t>(ExecutionContext::device(work->stream()));
            const SharedBuffer<real_t>          space = work->buffer<real_t>(3 * dofs);
            // Over the ranks its ghosts are messages: not of the pool, see DeviceMessages.
            const SharedBuffer<real_t> directions =
                    halo ? smesh::create_device_buffer<real_t>(A.cols()) : work->buffer<real_t>(A.cols());
            real_t *const r = space->data(), *const z = r + dofs, *const Ap = z + dofs, *const p = directions->data();

            // Over the ranks; p has the ghosts too.
            double dot(const real_t *const x, const real_t *const y) const {
                const double here = sfem::dot(dofs, x, y, work->stream());
                return halo ? halo->comm()->sum(here) : here;
            }

            void clear(real_t *const x) { SFEM_CUDA_CHECK(cudaMemsetAsync(x, 0, dofs * sizeof(real_t), work->stream())); }

            double precondition() {
                clear(z);
                if (d_block_diagonal_apply(dofs / bs, bs, inverse_diagonal, r, z, work->stream()) != SFEM_SUCCESS) {
                    SFEM_ERROR("smoothed_aggregation: no device kernel for diagonal blocks of %d\n", bs);
                }
                if (joined) d_add_joined(*joined, r, z, work->stream());
                return dot(r, z);
            }

            double start() {
                SFEM_LAUNCH_ITEMS(random_kernel, dofs, work->stream(), dofs, held, r);
                clear(p);
                return precondition();
            }

            double direction(const double beta) {
                blas->axpby(dofs, 1, z, real_t(beta), p);
                clear(Ap);
                if (halo) halo->gather(p, bs, EXECUTION_SPACE_DEVICE);
                A.apply(p, Ap);
                return dot(p, Ap);
            }

            double residual(const double alpha) {
                blas->axpby(dofs, real_t(-alpha), Ap, 1, r);
                return precondition();
            }
        };

        // The host's `orthonormalize`, an aggregate per thread. T: a block in the row of each node that is in one, the
        // aggregates its columns, from first_column on.
        template <int B, int M>
        __global__ void orthonormalize_kernel(const ptrdiff_t      n_aggregates,
                                              const count_t *const first,
                                              const idx_t *const   node,
                                              const Modes          modes,
                                              const idx_t          first_column,
                                              const count_t *const rowptr,
                                              idx_t *const         colidx,
                                              float *const         T,
                                              real_t *const        coarse) {
            SFEM_THREAD_ITEM(a, n_aggregates);
            double v[B * M], G[M * M] = {0}, R[M * M], U[M * M];
            for (count_t k = first[a]; k < first[a + 1]; ++k) {
                modes.at<B, M>(node[k], v);
                for (int d = 0; d < B; ++d) {
                    for (int p = 0; p < M; ++p) {
                        for (int q = p; q < M; ++q) G[p * M + q] += v[d * M + p] * v[d * M + q];
                    }
                }
            }
            orthonormal_factor<M>(G, DEPENDENT_MODE, R, U);
            for (count_t k = first[a]; k < first[a + 1]; ++k) {
                const ptrdiff_t to = rowptr[node[k]];
                colidx[to]         = first_column + idx_t(a);
                modes.at<B, M>(node[k], v);
                for (int d = 0; d < B; ++d) {
                    for (int q = 0; q < M; ++q) {
                        double sum = 0;
                        for (int p = 0; p <= q; ++p) sum += v[d * M + p] * U[p * M + q];
                        T[(to * B + d) * M + q] = float(sum);
                    }
                }
            }
            for (int e = 0; e < M * M; ++e) coarse[a * M * M + e] = real_t(R[e]);
        }

        // What the prolongation is smoothed with.
        struct Smoothing {
            std::shared_ptr<AMGMatrix> A;
            SharedBuffer<float>        inverse_diagonal;
            real_t                     lambda{0};
        };

        // A row of the host's `filtered`: the diagonal first, then the strong connections.
        __global__ void filter_kernel(const ptrdiff_t      n,
                                      const count_t *const rowptr,
                                      const idx_t *const   colidx,
                                      const float *const   values,
                                      const count_t *const srow,
                                      const idx_t *const   scol,
                                      const Modes          mode,
                                      count_t *const       frow,
                                      idx_t *const         fcol,
                                      float *const         fval) {
            const ptrdiff_t i = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x;
            if (i > n) return;
            count_t to = srow[i] + count_t(i);
            frow[i]    = to;
            if (i == n) return;
            const count_t diagonal = to++;
            count_t       s        = srow[i];
            double        kept = 0, dropped = 0, at[1];
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                const idx_t j = colidx[k];
                if (j == i) {
                    kept = values[k];
                } else if (s < srow[i + 1] && scol[s] == j) {
                    fcol[to]   = j;
                    fval[to++] = values[k];
                    ++s;
                } else {
                    mode.at<1, 1>(j, at);
                    dropped += double(values[k]) * at[0];
                }
            }
            fcol[diagonal] = idx_t(i);
            mode.at<1, 1>(i, at);
            fval[diagonal] = float(at[0] != 0 ? kept + dropped / at[0] : kept);
        }

        __global__ void aggregate_key_kernel(const ptrdiff_t    n,
                                             const idx_t *const of,
                                             const idx_t        none,
                                             idx_t *const       key,
                                             idx_t *const       node,
                                             count_t *const     in_one) {
            SFEM_THREAD_ITEM(i, n);
            const bool out = of[i] == SFEM_IDX_INVALID;
            key[i]         = out ? none : of[i];
            node[i]        = idx_t(i);
            in_one[i]      = !out;
        }

        // A T becomes T - omega D^-1 A T, T with one block in the row of each node that is in an aggregate.
        template <int B, int M>
        __global__ void smooth_kernel(const ptrdiff_t      n,
                                      const idx_t *const   of,
                                      const idx_t          first_column,
                                      const count_t *const t_rowptr,
                                      const float *const   T,
                                      const float *const   inverse_diagonal,
                                      const float          omega,
                                      const count_t *const rowptr,
                                      const idx_t *const   colidx,
                                      float *const         values) {
            SFEM_THREAD_ITEM(i, n);
            const float *const Di     = &inverse_diagonal[i * B * B];
            const idx_t        column = of[i] == SFEM_IDX_INVALID ? SFEM_IDX_INVALID : first_column + of[i];
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                float *const P   = &values[ptrdiff_t(k) * B * M];
                const bool   own = colidx[k] == column;
                float        AT[B * M];
#pragma unroll
                for (int e = 0; e < B * M; ++e) AT[e] = P[e];
                for (int d = 0; d < B; ++d) {
                    for (int m = 0; m < M; ++m) {
                        float sum = 0;
#pragma unroll
                        for (int e = 0; e < B; ++e) sum += Di[d * B + e] * AT[e * M + m];
                        P[d * M + m] = (own ? T[(ptrdiff_t(t_rowptr[i]) * B + d) * M + m] : 0.f) - omega * sum;
                    }
                }
            }
        }

        // A dof no mode of its aggregate reaches: 1 on the diagonal.
        __global__ void fill_empty_diagonal_kernel(const ptrdiff_t      n,
                                                   const int            bs,
                                                   const count_t *const rowptr,
                                                   const idx_t *const   colidx,
                                                   float *const         values) {
            SFEM_THREAD_ITEM(i, n);
            const count_t k = d_diagonal_entry(i, rowptr, colidx);
            if (k < 0) return;
            for (int d = 0; d < bs; ++d) {
                float *const entry = &values[(ptrdiff_t(k) * bs + d) * bs + d];
                if (*entry == 0) *entry = 1;
            }
        }

        class DeviceSteps final : public AMGSteps {
        public:
            SharedBuffer<float> inverse_diagonal_blocks(const AMGMatrix &A) override {
                return inverse_diagonal_blocks(A, Keep::RESULT);
            }

            double largest_eigenvalue(Operator<real_t>           &A,
                                      const SharedBuffer<float>  &inverse_diagonal,
                                      const AMGHalo *const        halo   = nullptr,
                                      const SharedBuffer<mask_t> &held   = nullptr,
                                      const JoinedNodes *const    joined = nullptr) override {
                SFEM_TRACE_SCOPE("amg::d_largest_eigenvalue");
                int bs = int(ptrdiff_t(inverse_diagonal->size()) / std::max(ptrdiff_t(1), A.rows()));
                if (halo) bs = halo->comm()->max(bs);  // none on a rank without rows, which gathers all the same
                return sfem::largest_eigenvalue(
                        LanczosVectors{A, bs, inverse_diagonal->data(), work_, halo, held ? held->data() : nullptr, joined});
            }

            StrongGraph strong_graph(const AMGMatrix &A, const float strength) override {
                return d_strong_graph(work_, A, strength);
            }

            Aggregates aggregate(const StrongGraph &graph) override { return d_aggregate(work_, graph); }

            std::shared_ptr<AMGMatrix> coarsen(AMGLevel                       &level,
                                               const StrongGraph              &graph,
                                               const Aggregates               &aggregates,
                                               NearNullSpace                  &space,
                                               const double                    damping,
                                               std::shared_ptr<AMGHalo> *const coarse_halo = nullptr) override {
                switch (level.A->block_size() * 10 + space.modes) {
                    case 11:
                        // A scalar has no operator on the device over the ranks.
                        if (level.halo) return nullptr;
                        return coarsen<1, 1>(level, graph, aggregates, space, damping, coarse_halo);
                    case 23:
                        return coarsen<2, 3>(level, graph, aggregates, space, damping, coarse_halo);
                    case 33:
                        return coarsen<3, 3>(level, graph, aggregates, space, damping, coarse_halo);
                    case 36:
                        return coarsen<3, 6>(level, graph, aggregates, space, damping, coarse_halo);
                    case 66:
                        return coarsen<6, 6>(level, graph, aggregates, space, damping, coarse_halo);
                    default:
                        SFEM_ERROR("smoothed_aggregation: no kernels for blocks of %d with %d modes\n",
                                   level.A->block_size(),
                                   space.modes);
                }
                return nullptr;
            }

        private:
            SharedBuffer<float> inverse_diagonal_blocks(const AMGMatrix &A, const Keep keep) {
                const ptrdiff_t n  = block_rows(A);
                const int       bs = A.block_size();
                if (bs * bs > AMG_MAX_ENTRIES) SFEM_ERROR("inverse_diagonal_blocks: blocks of %d\n", bs);
                const auto ret = d_buffer<float>(work_, keep, n * bs * bs);
                SFEM_LAUNCH_ITEMS(inverse_diagonal_kernel,
                                  n,
                                  work_->stream(),
                                  n,
                                  bs,
                                  A.row_ptr->data(),
                                  A.col_idx->data(),
                                  A.values->data(),
                                  ret->data());
                return ret;
            }

            Smoothing filtered(const AMGMatrix &A, const StrongGraph &graph, const Modes &mode) {
                SFEM_TRACE_SCOPE("amg::d_filtered");
                const ptrdiff_t n      = block_rows(A);
                const ptrdiff_t nnz    = ptrdiff_t(graph.colidx->size()) + n;
                const auto      rowptr = work_->buffer<count_t>(n + 1);
                const auto      colidx = work_->buffer<idx_t>(nnz);
                const auto      values = work_->buffer<float>(nnz);
                SFEM_LAUNCH_ITEMS(filter_kernel,
                                  n + 1,
                                  work_->stream(),
                                  n,
                                  A.row_ptr->data(),
                                  A.col_idx->data(),
                                  A.values->data(),
                                  graph.rowptr->data(),
                                  graph.colidx->data(),
                                  mode,
                                  rowptr->data(),
                                  colidx->data(),
                                  values->data());
                Smoothing ret;
                ret.A                = d_amg_matrix(n, n, 1, 1, rowptr, colidx, values);
                ret.inverse_diagonal = inverse_diagonal_blocks(*ret.A, Keep::WORK);
                ret.lambda           = real_t(AMG_LAMBDA_SAFETY * largest_eigenvalue(*ret.A, ret.inverse_diagonal));
                return ret;
            }

            template <int B, int M>
            std::shared_ptr<AMGMatrix> coarsen(AMGLevel                       &level,
                                               const StrongGraph              &graph,
                                               const Aggregates               &aggregates,
                                               NearNullSpace                  &space,
                                               const double                    damping,
                                               std::shared_ptr<AMGHalo> *const coarse_halo) {
                const cudaStream_t s = work_->stream();
                const ptrdiff_t    n = block_rows(*level.A), nc = aggregates.count;
                const idx_t *const of = aggregates.of_node->data();
                // Over the ranks the coarse nodes are numbered from rank to rank, until all is done.
                ptrdiff_t                        first_column = 0, columns = nc;
                SharedBuffer<ptrdiff_t>          offsets;
                std::unique_ptr<DeviceGhostRows> ghosts;
                if (level.halo) {
                    offsets      = coarse_offsets(*level.halo->comm(), nc);
                    first_column = offsets->data()[level.halo->comm()->rank()];
                    columns      = offsets->data()[level.halo->comm()->size()];
                    ghosts       = std::make_unique<DeviceGhostRows>(work_, level.halo, messages_);
                }
                Smoothing          by{level.A, level.inverse_diagonal, level.lambda};
                if constexpr (B == 1) by = filtered(*level.A, graph, space.view());

                auto                rowptr = work_->buffer<count_t>(n + 1);
                const auto          coarse = smesh::create_device_buffer<real_t>(nc * M * M);
                SharedBuffer<idx_t> colidx;
                SharedBuffer<float> T;
                {
                    SFEM_TRACE_SCOPE("amg::d_orthonormalize");
                    const auto in_one = work_->buffer<count_t>(n), first = work_->buffer<count_t>(nc + 1);
                    const auto key = work_->buffer<idx_t>(n), sorted = work_->buffer<idx_t>(n), node = work_->buffer<idx_t>(n),
                               member = work_->buffer<idx_t>(n);
                    SFEM_LAUNCH_ITEMS(aggregate_key_kernel, n, s, n, of, idx_t(nc), key->data(), node->data(), in_one->data());
                    d_sort_pairs(work_, n, nc, key->data(), sorted->data(), node->data(), member->data());
                    d_first_of(work_, nc, n, sorted->data(), first->data());
                    const ptrdiff_t nnz           = d_row_pointers(work_, n, in_one->data(), rowptr);
                    colidx                        = work_->buffer<idx_t>(nnz);
                    T                             = work_->buffer<float>(nnz * B * M);
                    constexpr auto orthonormalize = orthonormalize_kernel<B, M>;
                    SFEM_LAUNCH_ITEMS(orthonormalize,
                                      nc,
                                      s,
                                      nc,
                                      first->data(),
                                      member->data(),
                                      space.view(),
                                      idx_t(first_column),
                                      rowptr->data(),
                                      colidx->data(),
                                      T->data(),
                                      coarse->data());
                    if (ghosts) {
                        rowptr = ghosts->with_ghosts(rowptr, Keep::WORK);
                        colidx = ghosts->with_ghosts(colidx, 1, Keep::WORK);
                        T      = ghosts->with_ghosts(T, B * M, Keep::WORK);
                    }
                }

                std::shared_ptr<AMGMatrix> P;
                {
                    SFEM_TRACE_SCOPE("amg::d_smoothed_prolongation");
                    const ptrdiff_t rows = ghosts ? ghosts->local() : n;
                    P                    = d_product(work_,
                                                     *by.A,
                                                     *d_amg_matrix(rows, columns, B, M, rowptr, colidx, T),
                                                     ghosts ? Keep::WORK : Keep::RESULT);
                    if (ghosts ? !ghosts->all_ranks(P != nullptr) : !P) return nullptr;
                    constexpr auto smooth = smooth_kernel<B, M>;
                    SFEM_LAUNCH_ITEMS(smooth,
                                      n,
                                      s,
                                      n,
                                      of,
                                      idx_t(first_column),
                                      rowptr->data(),
                                      T->data(),
                                      by.inverse_diagonal->data(),
                                      float(damping / by.lambda),
                                      P->row_ptr->data(),
                                      P->col_idx->data(),
                                      P->values->data());
                    if (ghosts) {
                        const auto p_rowptr = ghosts->with_ghosts(P->row_ptr, Keep::RESULT);
                        const auto p_colidx = ghosts->with_ghosts(P->col_idx, 1, Keep::RESULT);
                        const auto p_values = ghosts->with_ghosts(P->values, B * M, Keep::RESULT);
                        P                   = d_amg_matrix(rows, columns, B, M, p_rowptr, p_colidx, p_values);
                    }
                }
                const auto R   = d_transposed(work_, *P, first_column, nc);
                auto       ret = d_galerkin_product(work_, *level.A, *P, R, product_window, ghosts.get());
                if (!ret) return nullptr;
                if (ghosts) *coarse_halo = d_number_columns(work_, level.halo->comm(), offsets->data(), *P, ret);
                SFEM_LAUNCH_ITEMS(fill_empty_diagonal_kernel,
                                  nc,
                                  s,
                                  nc,
                                  M,
                                  ret->row_ptr->data(),
                                  ret->col_idx->data(),
                                  ret->values->data());
                level.prolongation = P;
                level.restriction  = R;
                const int m        = space.modes;
                space              = NearNullSpace{};
                space.modes        = m;
                space.stored       = coarse;
                return ret;
            }

            std::shared_ptr<DeviceWork> work_ = DeviceWork::create(default_device_stream());
            DeviceMessages              messages_;
        };

    }  // namespace

    std::unique_ptr<AMGSteps> create_device_steps() { return std::make_unique<DeviceSteps>(); }

}  // namespace sfem
