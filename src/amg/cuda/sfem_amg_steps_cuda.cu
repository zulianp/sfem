#include "sfem_amg_steps_cuda.hpp"

#include "sfem_aggregation_cuda.hpp"
#include "sfem_amg_cuda.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_device_work.cuh"
#include "sfem_independent_set.hpp"
#include "sfem_invert_semidefinite.hpp"
#include "sfem_precision.hpp"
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
            double             a[36];
            for (int d = 0; d < bs; ++d) {
                for (int e = 0; e < bs; ++e) a[d * bs + e] = 0.5 * (double(D[d * bs + e]) + D[e * bs + d]);
            }
            invert_semidefinite(bs, a, &inverse[i * bs * bs]);
        }

        __global__ void random_kernel(const ptrdiff_t n, real_t *const r) {
            SFEM_THREAD_ITEM(i, n);
            r[i] = random_entry(uint64_t(i));
        }

        // The vectors of sfem::largest_eigenvalue.
        struct LanczosVectors {
            const AMGMatrix                    &A;
            const float *const                  inverse_diagonal;
            const std::shared_ptr<DeviceWork>   work;
            const ptrdiff_t                     dofs  = A.rows();
            const int                           bs    = A.block_size();
            const std::shared_ptr<BLAS<real_t>> blas  = sfem::blas<real_t>(ExecutionContext::device(work->stream()));
            const SharedBuffer<real_t>          space = work->buffer<real_t>(4 * dofs);
            real_t *const                       r = space->data(), *const z = r + dofs, *const p = z + dofs, *const Ap = p + dofs;

            void clear(real_t *const x) { SFEM_CUDA_CHECK(cudaMemsetAsync(x, 0, dofs * sizeof(real_t), work->stream())); }

            double precondition() {
                clear(z);
                if (d_block_diagonal_apply(dofs / bs, bs, inverse_diagonal, r, z, work->stream()) != SFEM_SUCCESS) {
                    SFEM_ERROR("smoothed_aggregation: no device kernel for diagonal blocks of %d\n", bs);
                }
                return blas->dot(dofs, r, z);
            }

            double start() {
                SFEM_LAUNCH_ITEMS(random_kernel, dofs, work->stream(), dofs, r);
                clear(p);
                return precondition();
            }

            double direction(const double beta) {
                blas->axpby(dofs, 1, z, real_t(beta), p);
                clear(Ap);
                A.apply_(p, Ap);
                return blas->dot(dofs, p, Ap);
            }

            double residual(const double alpha) {
                blas->axpby(dofs, real_t(-alpha), Ap, 1, r);
                return precondition();
            }
        };

        // The modes, in place, orthonormal on each aggregate, one per thread; R (zeros): the coarse level's.
        template <int B, int M>
        __global__ void orthonormalize_kernel(const ptrdiff_t      n_aggregates,
                                              const count_t *const first,
                                              const idx_t *const   node,
                                              const double         tolerance,
                                              real_t *const        modes,
                                              real_t *const        R) {
            SFEM_THREAD_ITEM(a, n_aggregates);
            real_t *const Ra  = &R[a * M * M];
            const auto    dot = [&](const int p, const int q) {
                double sum = 0;
                for (count_t k = first[a]; k < first[a + 1]; ++k) {
                    const real_t *const v = &modes[ptrdiff_t(node[k]) * B * M];
                    for (int d = 0; d < B; ++d) sum += double(v[d * M + p]) * v[d * M + q];
                }
                return sum;
            };
            for (int q = 0; q < M; ++q) {
                const double before = dot(q, q);
                for (int pass = 0; pass < 2; ++pass) {
                    for (int p = 0; p < q; ++p) {
                        const double r = dot(p, q);
                        for (count_t k = first[a]; k < first[a + 1]; ++k) {
                            real_t *const v = &modes[ptrdiff_t(node[k]) * B * M];
                            for (int d = 0; d < B; ++d) v[d * M + q] -= real_t(r * v[d * M + p]);
                        }
                        Ra[p * M + q] += real_t(r);
                    }
                }
                const double after = dot(q, q);
                const bool   rank  = after > tolerance * before && after > 0;
                const double norm  = sqrt(after);
                Ra[q * M + q]      = rank ? real_t(norm) : real_t(0);
                const double by    = rank ? 1 / norm : 0;
                for (count_t k = first[a]; k < first[a + 1]; ++k) {
                    real_t *const v = &modes[ptrdiff_t(node[k]) * B * M];
                    for (int d = 0; d < B; ++d) v[d * M + q] = real_t(by * v[d * M + q]);
                }
            }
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
                                      const real_t *const  mode,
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
            double        kept = 0, dropped = 0;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                const idx_t j = colidx[k];
                if (j == i) {
                    kept = values[k];
                } else if (s < srow[i + 1] && scol[s] == j) {
                    fcol[to]   = j;
                    fval[to++] = values[k];
                    ++s;
                } else {
                    dropped += double(values[k]) * mode[j];
                }
            }
            fcol[diagonal] = idx_t(i);
            fval[diagonal] = float(mode[i] != 0 ? kept + dropped / mode[i] : kept);
        }

        __global__ void aggregate_key_kernel(const ptrdiff_t n, const idx_t *const of, const idx_t none, idx_t *const key, idx_t *const node, count_t *const in_one) {
            SFEM_THREAD_ITEM(i, n);
            const bool out = of[i] == SFEM_IDX_INVALID;
            key[i]         = out ? none : of[i];
            node[i]        = idx_t(i);
            in_one[i]      = !out;
        }

        // T: the modes on the aggregates, one block in the row of each node that is in one.
        __global__ void tentative_kernel(const ptrdiff_t      n,
                                         const int            block,
                                         const idx_t *const   of,
                                         const real_t *const  modes,
                                         const count_t *const rowptr,
                                         idx_t *const         colidx,
                                         float *const         values) {
            SFEM_THREAD_ITEM(i, n);
            if (of[i] == SFEM_IDX_INVALID) return;
            const ptrdiff_t k = rowptr[i];
            colidx[k]         = of[i];
            for (int e = 0; e < block; ++e) values[k * block + e] = float(modes[i * block + e]);
        }

        // A T becomes T - omega D^-1 A T.
        template <int B, int M>
        __global__ void smooth_kernel(const ptrdiff_t      n,
                                      const idx_t *const   of,
                                      const real_t *const  modes,
                                      const float *const   inverse_diagonal,
                                      const float          omega,
                                      const count_t *const rowptr,
                                      const idx_t *const   colidx,
                                      float *const         values) {
            SFEM_THREAD_ITEM(i, n);
            const float *const Di = &inverse_diagonal[i * B * B];
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                float *const P   = &values[ptrdiff_t(k) * B * M];
                const bool   own = colidx[k] == of[i];
                float        AT[B * M];
#pragma unroll
                for (int e = 0; e < B * M; ++e) AT[e] = P[e];
                for (int d = 0; d < B; ++d) {
                    for (int m = 0; m < M; ++m) {
                        float sum = 0;
#pragma unroll
                        for (int e = 0; e < B; ++e) sum += Di[d * B + e] * AT[e * M + m];
                        P[d * M + m] = (own ? float(modes[(i * B + d) * M + m]) : 0.f) - omega * sum;
                    }
                }
            }
        }

        // A dof no mode of its aggregate reaches: 1 on the diagonal.
        __global__ void fill_empty_diagonal_kernel(const ptrdiff_t n, const int bs, const count_t *const rowptr, const idx_t *const colidx, float *const values) {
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

            double largest_eigenvalue(const AMGMatrix &A, const SharedBuffer<float> &inverse_diagonal) override {
                SFEM_TRACE_SCOPE("amg::d_largest_eigenvalue");
                return sfem::largest_eigenvalue(LanczosVectors{A, inverse_diagonal->data(), work_});
            }

            StrongGraph strong_graph(const AMGMatrix &A, const float strength) override { return d_strong_graph(work_, A, strength); }

            Aggregates aggregate(const StrongGraph &graph) override { return d_aggregate(work_, graph); }

            std::shared_ptr<AMGMatrix> coarsen(AMGLevel             &level,
                                               const StrongGraph    &graph,
                                               const Aggregates     &aggregates,
                                               const int             n_modes,
                                               SharedBuffer<real_t> &modes,
                                               const double          damping) override {
                switch (level.A->block_size() * 10 + n_modes) {
                    case 11: return coarsen<1, 1>(level, graph, aggregates, modes, damping);
                    case 22: return coarsen<2, 2>(level, graph, aggregates, modes, damping);
                    case 23: return coarsen<2, 3>(level, graph, aggregates, modes, damping);
                    case 33: return coarsen<3, 3>(level, graph, aggregates, modes, damping);
                    case 36: return coarsen<3, 6>(level, graph, aggregates, modes, damping);
                    case 66: return coarsen<6, 6>(level, graph, aggregates, modes, damping);
                    default: SFEM_ERROR("smoothed_aggregation: no kernels for blocks of %d with %d modes\n", level.A->block_size(), n_modes);
                }
                return nullptr;
            }

        private:
            SharedBuffer<float> inverse_diagonal_blocks(const AMGMatrix &A, const Keep keep) {
                const ptrdiff_t n = block_rows(A);
                const int       bs = A.block_size();
                if (bs > 6) SFEM_ERROR("inverse_diagonal_blocks: blocks of %d\n", bs);
                const auto ret = d_buffer<float>(work_, keep, n * bs * bs);
                SFEM_LAUNCH_ITEMS(inverse_diagonal_kernel, n, work_->stream(), n, bs, A.row_ptr->data(), A.col_idx->data(), A.values->data(), ret->data());
                return ret;
            }

            Smoothing filtered(const AMGMatrix &A, const StrongGraph &graph, const real_t *const mode) {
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
            std::shared_ptr<AMGMatrix> coarsen(AMGLevel             &level,
                                               const StrongGraph    &graph,
                                               const Aggregates     &aggregates,
                                               SharedBuffer<real_t> &modes,
                                               const double          damping) {
                const cudaStream_t s  = work_->stream();
                const ptrdiff_t    n  = block_rows(*level.A), nc = aggregates.count;
                const idx_t *const of = aggregates.of_node->data();
                Smoothing          by{level.A, level.inverse_diagonal, level.lambda};
                if constexpr (B == 1) by = filtered(*level.A, graph, modes->data());

                // Of a copy: the modes stay as they are where a product gives up.
                const auto fine   = work_->buffer<real_t>(n * B * M);
                const auto coarse = smesh::create_device_buffer<real_t>(nc * M * M);
                const auto in_one = work_->buffer<count_t>(n);
                SFEM_CUDA_CHECK(cudaMemcpyAsync(fine->data(), modes->data(), n * B * M * sizeof(real_t), cudaMemcpyDeviceToDevice, s));
                {
                    SFEM_TRACE_SCOPE("amg::d_orthonormalize");
                    const auto key = work_->buffer<idx_t>(n), sorted = work_->buffer<idx_t>(n), node = work_->buffer<idx_t>(n), member = work_->buffer<idx_t>(n);
                    const auto first = work_->buffer<count_t>(nc + 1);
                    SFEM_LAUNCH_ITEMS(aggregate_key_kernel, n, s, n, of, idx_t(nc), key->data(), node->data(), in_one->data());
                    d_sort_pairs(work_, n, nc, key->data(), sorted->data(), node->data(), member->data());
                    d_first_of(work_, nc, n, sorted->data(), first->data());
                    constexpr auto orthonormalize = orthonormalize_kernel<B, M>;
                    SFEM_LAUNCH_ITEMS(orthonormalize,
                                      nc,
                                      s,
                                      nc,
                                      first->data(),
                                      member->data(),
                                      double(by_precision<real_t>(1e-10, 1e-6)),
                                      fine->data(),
                                      coarse->data());
                }

                std::shared_ptr<AMGMatrix> P;
                {
                    SFEM_TRACE_SCOPE("amg::d_smoothed_prolongation");
                    const auto      rowptr = work_->buffer<count_t>(n + 1);
                    const ptrdiff_t nnz    = d_row_pointers(work_, n, in_one->data(), rowptr);
                    const auto      colidx = work_->buffer<idx_t>(nnz);
                    const auto      values = work_->buffer<float>(nnz * B * M);
                    SFEM_LAUNCH_ITEMS(tentative_kernel, n, s, n, B * M, of, fine->data(), rowptr->data(), colidx->data(), values->data());
                    P = d_product(work_, *by.A, *d_amg_matrix(n, nc, B, M, rowptr, colidx, values), Keep::RESULT);
                    if (!P) return nullptr;
                    constexpr auto smooth = smooth_kernel<B, M>;
                    SFEM_LAUNCH_ITEMS(smooth,
                                      n,
                                      s,
                                      n,
                                      of,
                                      fine->data(),
                                      by.inverse_diagonal->data(),
                                      float(damping / by.lambda),
                                      P->row_ptr->data(),
                                      P->col_idx->data(),
                                      P->values->data());
                }
                const auto AP = d_product(work_, *level.A, *P, Keep::WORK);
                if (!AP) return nullptr;
                const auto R   = d_transposed(work_, *P);
                const auto ret = d_product(work_, *R, *AP, Keep::RESULT);
                if (!ret) return nullptr;
                SFEM_LAUNCH_ITEMS(fill_empty_diagonal_kernel, nc, s, nc, M, ret->row_ptr->data(), ret->col_idx->data(), ret->values->data());
                level.prolongation = P;
                level.restriction  = R;
                modes              = coarse;
                return ret;
            }

            std::shared_ptr<DeviceWork> work_ = DeviceWork::create(default_device_stream());
        };

    }  // namespace

    std::unique_ptr<AMGSteps> create_device_steps() { return std::make_unique<DeviceSteps>(); }

}  // namespace sfem
