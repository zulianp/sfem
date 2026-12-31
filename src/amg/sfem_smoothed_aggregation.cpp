#include "sfem_smoothed_aggregation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include "sfem_TangentProjection.hpp"
#include "sfem_aggregation.hpp"
#include "sfem_amg_steps.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_fresh_buffer.hpp"
#include "sfem_independent_set.hpp"
#include "sfem_invert_semidefinite.hpp"
#include "sfem_joined_nodes.hpp"
#include "sfem_mask.hpp"
#include "sfem_precision.hpp"
#include "sfem_team.h"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_amg_steps_cuda.hpp"
#include "sfem_dense_inverse_cuda.hpp"
#endif

namespace sfem {

    namespace {

        constexpr int MAX_BLOCK = 12, MAX_MODES = 6;

        // A mode with this residual is held; the others of its body are free below this share of the bound for rounding.
        constexpr double HELD = 1e-3, HELD_ROUNDING = 0.05;

        // C += A B for row-major blocks.
        template <int N, int K, int M, typename TA, typename TB, typename TC>
        SFEM_FORCE_INLINE void add_product(const TA *const SFEM_RESTRICT a, const TB *const SFEM_RESTRICT b, TC *const SFEM_RESTRICT c) {
#pragma GCC unroll 6
            for (int i = 0; i < N; ++i) {
#pragma GCC unroll 6
                for (int j = 0; j < M; ++j) {
                    TC sum = c[i * M + j];
#pragma GCC unroll 6
                    for (int k = 0; k < K; ++k) sum += TC(a[i * K + k]) * TC(b[k * M + j]);
                    c[i * M + j] = sum;
                }
            }
        }

        std::shared_ptr<AMGMatrix> matrix(const ptrdiff_t              rows,
                                          const ptrdiff_t              cols,
                                          const int                    row_block,
                                          const int                    col_block,
                                          const SharedBuffer<count_t> &rowptr,
                                          const SharedBuffer<idx_t>   &colidx,
                                          const SharedBuffer<float>   &values) {
            return h_bsr_spmv<count_t, idx_t, float, real_t>(rows, cols, row_block, col_block, rowptr, colidx, values, real_t(1));
        }

        // For rows of unequal cost: a level of a few hundred rows must still occupy every thread.
        ptrdiff_t rows_at_a_time(const ptrdiff_t n) {
            return std::max(ptrdiff_t(1), std::min(ptrdiff_t(256), n / (16 * sfem_team_max_threads())));
        }

        void accumulate(const ptrdiff_t n, count_t *const rowptr) {
            for (ptrdiff_t i = 0; i < n; ++i) rowptr[i + 1] += rowptr[i];
        }

        // -tr(A_ij) / sqrt(tr(A_ii) tr(A_jj)), zero where the trace is positive: the coupling of a Laplacian,
        // which the trace of the blocks of isotropic elasticity is up to a factor. A positive entry (the mass
        // terms of a stretched element) joins nothing.
        SharedBuffer<float> couplings(const AMGMatrix &A) {
            SFEM_TRACE_SCOPE("amg::couplings");
            const ptrdiff_t      n      = block_rows(A);
            const int            bs     = A.block_size();
            const count_t *const rowptr = A.row_ptr->data();
            const idx_t *const   colidx = A.col_idx->data();
            const float *const   values = A.values->data();
            auto                 ret    = create_fresh_buffer<float>(A.col_idx->size());
            auto                 diag_  = create_host_buffer<float>(n);
            float *const         c      = ret->data();
            float *const         diag   = diag_->data();
#pragma omp parallel
            {
#pragma omp for schedule(static)
                for (ptrdiff_t i = 0; i < n; ++i) {
                    for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                        const float *const block = &values[ptrdiff_t(k) * bs * bs];
                        float              trace = 0;
                        for (int d = 0; d < bs; ++d) trace += block[d * bs + d];
                        c[k] = std::max(0.f, -trace);
                        if (colidx[k] == i) diag[i] = trace > 0 ? 1 / std::sqrt(trace) : 0;
                    }
                }
#pragma omp for schedule(static)
                for (ptrdiff_t i = 0; i < n; ++i) {
                    // Another rank's node is in no aggregate here.
                    for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) c[k] *= colidx[k] < n ? diag[i] * diag[colidx[k]] : 0;
                }
            }
            return ret;
        }

        // The nodes of each aggregate, ascending: nodes[first[a]] ... nodes[first[a + 1] - 1].
        struct Members {
            SharedBuffer<count_t> first;
            SharedBuffer<idx_t>   nodes;
        };

        Members members(const ptrdiff_t n, const Aggregates &aggregates) {
            Members            ret{create_host_buffer<count_t>(aggregates.count + 1), nullptr};
            const idx_t *const of    = aggregates.of_node->data();
            count_t *const     first = ret.first->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                if (of[i] == SFEM_IDX_INVALID) continue;
#pragma omp atomic update
                first[of[i] + 1]++;
            }
            accumulate(aggregates.count, first);
            ret.nodes           = create_host_buffer<idx_t>(first[aggregates.count]);
            auto           next = create_host_buffer<count_t>(aggregates.count);
            idx_t *const   node = ret.nodes->data();
            count_t *const at   = next->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                if (of[i] == SFEM_IDX_INVALID) continue;
                count_t k;
#pragma omp atomic capture
                k = at[of[i]]++;
                node[first[of[i]] + k] = i;
            }
#pragma omp parallel for schedule(static)
            for (ptrdiff_t a = 0; a < aggregates.count; ++a) std::sort(&node[first[a]], &node[first[a]] + (first[a + 1] - first[a]));
            return ret;
        }

        // T, the modes orthonormal on each aggregate, a B x M block per node (zero where it is in none); sets
        // `space` to the coarse level's modes: the coefficients that give the old ones back.
        template <int B, int M>
        SharedBuffer<float> orthonormalize(const Members  &members,
                                           const ptrdiff_t n_rows,
                                           const ptrdiff_t n_aggregates,
                                           NearNullSpace  &space) {
            SFEM_TRACE_SCOPE("amg::orthonormalize");
            auto                 tentative = create_fresh_buffer<float>(n_rows * B * M);
            auto                 coarse    = create_host_buffer<real_t>(n_aggregates * M * M);
            const count_t *const first     = members.first->data();
            const idx_t *const   node      = members.nodes->data();
            const Modes          modes     = space.view();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t a = 0; a < n_aggregates; ++a) {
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
                    modes.at<B, M>(node[k], v);
                    float *const T = &tentative->data()[ptrdiff_t(node[k]) * B * M];
                    for (int d = 0; d < B; ++d) {
                        for (int q = 0; q < M; ++q) {
                            double sum = 0;
                            for (int p = 0; p <= q; ++p) sum += v[d * M + p] * U[p * M + q];
                            T[d * M + q] = float(sum);
                        }
                    }
                }
                for (int e = 0; e < M * M; ++e) coarse->data()[a * M * M + e] = real_t(R[e]);
            }
            const int m  = space.modes;
            space        = NearNullSpace{};
            space.modes  = m;
            space.stored = coarse;
            return tentative;
        }

        // The vectors of sfem::largest_eigenvalue.
        struct LanczosVectors {
            Operator<real_t>    &A;
            const int            bs;
            const float *const   inverse_diagonal;
            const AMGHalo *const halo;
            const mask_t *const  held;
            const JoinedNodes *const joined;
            const ptrdiff_t      dofs = A.rows();
            // Its sums are the same in every run and for any number of threads, and so is the prolongation.
            const std::shared_ptr<BLAS<real_t>> blas = sfem::blas<real_t>(EXECUTION_SPACE_HOST);
            SharedBuffer<real_t>                work = create_fresh_buffer<real_t>(3 * dofs + A.cols());
            real_t *const r = work->data(), *const z = r + dofs, *const Ap = z + dofs, *const p = Ap + dofs;

            double dot(const real_t *const x, const real_t *const y) const {
                const double here = blas->dot(dofs, x, y);
                return halo ? halo->comm()->sum(here) : here;
            }

            double precondition() {
#pragma omp parallel for schedule(static)
                for (ptrdiff_t i = 0; i < dofs / bs; ++i) {
                    for (int d = 0; d < bs; ++d) {
                        real_t sum = 0;
                        for (int e = 0; e < bs; ++e) sum += inverse_diagonal[i * bs * bs + d * bs + e] * r[i * bs + e];
                        z[i * bs + d] = sum;
                    }
                }
                if (joined) add_joined(*joined, 0, dofs / bs, r, z);
                return dot(r, z);
            }

            double start() {
#pragma omp parallel for schedule(static)
                for (ptrdiff_t i = 0; i < dofs; ++i) r[i] = held && mask_get(i, held) ? 0 : random_entry(uint64_t(i));
                return precondition();
            }

            double direction(const double beta) {
#pragma omp parallel for schedule(static)
                for (ptrdiff_t i = 0; i < dofs; ++i) {
                    p[i]  = z[i] + real_t(beta) * p[i];
                    Ap[i] = 0;
                }
                if (halo) halo->gather(p, bs);
                A.apply(p, Ap);
                return dot(p, Ap);
            }

            double residual(const double alpha) {
#pragma omp parallel for schedule(static)
                for (ptrdiff_t i = 0; i < dofs; ++i) r[i] -= real_t(alpha) * Ap[i];
                return precondition();
            }
        };

        double largest_eigenvalue_of(Operator<real_t>          &A,
                                     const SharedBuffer<float> &inverse_diagonal,
                                     const AMGHalo *const       halo,
                                     const mask_t *const        held   = nullptr,
                                     const JoinedNodes *const   joined = nullptr) {
            SFEM_TRACE_SCOPE("amg::largest_eigenvalue");
            int bs = int(ptrdiff_t(inverse_diagonal->size()) / std::max(ptrdiff_t(1), A.rows()));
            if (halo) bs = halo->comm()->max(bs);  // none on a rank without rows, which gathers all the same
            return largest_eigenvalue(LanczosVectors{A, bs, inverse_diagonal->data(), halo, held, joined});
        }

        // What the prolongation is smoothed with.
        struct Smoothing {
            std::shared_ptr<AMGMatrix> A;
            SharedBuffer<float>        inverse_diagonal;
            real_t                     lambda{0};
        };

        // A scalar A without its weak entries, which would couple each aggregate to all around it where the
        // strong ones follow a direction. They go to the diagonal, so that the mode is mapped to what A maps
        // it to. (The components of a displacement couple through blocks no diagonal block replaces: it is
        // smoothed with all of A.) The entries of other ranks' nodes all stay.
        Smoothing filtered(const AMGMatrix &A, const StrongGraph &graph, const Modes &mode, const AMGHalo *const halo) {
            SFEM_TRACE_SCOPE("amg::filtered");
            const ptrdiff_t      n      = block_rows(A);
            const count_t *const rowptr = A.row_ptr->data();
            const idx_t *const   colidx = A.col_idx->data();
            const float *const   values = A.values->data();
            const count_t *const srow   = graph.rowptr->data();
            const idx_t *const   scol   = graph.colidx->data();
            auto                 frow   = create_fresh_buffer<count_t>(n + 1);
            count_t *const       fr     = frow->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                count_t ghosts = 0;
                if (halo) {
                    for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) ghosts += colidx[k] >= n;
                }
                fr[i + 1] = srow[i + 1] - srow[i] + 1 + ghosts;
            }
            accumulate(n, fr);
            auto                 fcol   = create_fresh_buffer<idx_t>(fr[n]);
            auto                 fval   = create_fresh_buffer<float>(fr[n]);
            idx_t *const         fc     = fcol->data();
            float *const         fv     = fval->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                count_t       to = fr[i], s = srow[i];
                const count_t diagonal = to++;
                double        kept = 0, dropped = 0, at[1];
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const idx_t j = colidx[k];
                    if (j == i) {
                        kept = values[k];
                    } else if (j >= n || (s < srow[i + 1] && scol[s] == j)) {
                        fc[to]   = j;
                        fv[to++] = values[k];
                        s += j < n;
                    } else {
                        mode.at<1, 1>(j, at);
                        dropped += double(values[k]) * at[0];
                    }
                }
                fc[diagonal] = idx_t(i);
                mode.at<1, 1>(i, at);
                fv[diagonal] = float(at[0] != 0 ? kept + dropped / at[0] : kept);
            }
            Smoothing ret;
            ret.A                = matrix(n, A.block_cols_, 1, 1, frow, fcol, fval);
            ret.inverse_diagonal = inverse_diagonal_blocks(*ret.A);
            ret.lambda           = real_t(AMG_LAMBDA_SAFETY * largest_eigenvalue_of(*ret.A, ret.inverse_diagonal, halo));
            return ret;
        }

        // P = (I - damping / lambda D^-1 A) T, T a block for each node, in the column of its aggregate. With a halo
        // the ghosts' rows follow, and the columns are those of `nodes`, which come to include the ghosts' columns.
        template <int B, int M>
        std::shared_ptr<AMGMatrix> smoothed_prolongation(const Smoothing     &by,
                                                         const Aggregates    &aggregates,
                                                         const float *const   T,
                                                         const double         damping,
                                                         const AMGHalo *const halo,
                                                         AMGNodes            &nodes) {
            SFEM_TRACE_SCOPE("amg::smoothed_prolongation");
            const ptrdiff_t      n                = block_rows(*by.A);
            const ptrdiff_t      rows             = halo ? halo->local() : n;
            const count_t *const rowptr           = by.A->row_ptr->data();
            const idx_t *const   colidx           = by.A->col_idx->data();
            const float *const   values           = by.A->values->data();
            const float *const   inverse_diagonal = by.inverse_diagonal->data();
            const float          omega            = float(damping / by.lambda);
            const idx_t *const   of               = aggregates.of_node->data();
            auto                 prow             = create_host_buffer<count_t>(rows + 1);
            count_t *const       pr               = prow->data();

            // The aggregates of row i in ascending order; returns their number.
            const auto columns = [=](const ptrdiff_t i, idx_t *const cols) {
                int nc = 0;
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const idx_t a = of[colidx[k]];
                    if (a == SFEM_IDX_INVALID) continue;
                    int at = nc;
                    while (at > 0 && cols[at - 1] > a) --at;
                    if (at > 0 && cols[at - 1] == a) continue;
                    for (int s = nc; s > at; --s) cols[s] = cols[s - 1];
                    cols[at] = a;
                    ++nc;
                }
                return nc;
            };

            count_t widest = 0;
#pragma omp parallel for schedule(static) reduction(max : widest)
            for (ptrdiff_t i = 0; i < n; ++i) widest = std::max(widest, rowptr[i + 1] - rowptr[i]);

#pragma omp parallel
            {
                auto cols = create_host_buffer<idx_t>(widest + 1);
#pragma omp for schedule(static)
                for (ptrdiff_t i = 0; i < n; ++i) pr[i + 1] = columns(i, cols->data());
            }
            if (halo) halo->gather(pr + 1, 1);
            accumulate(rows, pr);

            auto         pcol = create_fresh_buffer<idx_t>(pr[rows]);
            auto         pval = create_fresh_buffer<float>(ptrdiff_t(pr[rows]) * B * M);
            idx_t *const pc   = pcol->data();
            float *const pv   = pval->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                idx_t *const cols = &pc[pr[i]];
                const int    nc   = columns(i, cols);
                float *const row  = &pv[ptrdiff_t(pr[i]) * B * M];
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const idx_t j = colidx[k];
                    if (of[j] == SFEM_IDX_INVALID) continue;
                    const int c = int(std::lower_bound(cols, cols + nc, of[j]) - cols);
                    add_product<B, B, M>(&values[ptrdiff_t(k) * B * B], &T[ptrdiff_t(j) * B * M], &row[c * B * M]);
                }
                const float *const Di = &inverse_diagonal[i * B * B];
                for (int c = 0; c < nc; ++c) {
                    float smoothed[B * M] = {0};
                    add_product<B, B, M>(Di, &row[c * B * M], smoothed);
                    const bool own = cols[c] == of[i];
                    for (int d = 0; d < B * M; ++d) {
                        row[c * B * M + d] = (own ? T[i * B * M + d] : 0.f) - omega * smoothed[d];
                    }
                }
            }
            if (halo) {
                nodes = halo->gather_columns(pr, pc, nodes);
#pragma omp parallel
                halo->gather_rows(pr, pv, B * M);
            }
            return matrix(rows, halo ? nodes.size() : aggregates.count, B, M, prow, pcol, pval);
        }

        AMGTranspose transposed(const AMGMatrix &P) {
            SFEM_TRACE_SCOPE("amg::transposed");
            const ptrdiff_t      n = block_rows(P), nc = P.block_cols_;
            const count_t *const pr = P.row_ptr->data();
            const idx_t *const   pc = P.col_idx->data();
            const ptrdiff_t      chunk = rows_at_a_time(nc);
            AMGTranspose         ret{create_host_buffer<count_t>(nc + 1), create_fresh_buffer<idx_t>(pr[n]), create_fresh_buffer<count_t>(pr[n])};
            auto                 next = create_host_buffer<count_t>(nc);
            count_t *const       rr = ret.row_ptr->data(), *const at = next->data(), *const entry = ret.entry->data();
            idx_t *const         row = ret.row->data();
#pragma omp parallel for schedule(static)
            for (count_t k = 0; k < pr[n]; ++k) {
#pragma omp atomic update
                rr[pc[k] + 1]++;
            }
            accumulate(nc, rr);
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                for (count_t k = pr[i]; k < pr[i + 1]; ++k) {
                    count_t to;
#pragma omp atomic capture
                    to = at[pc[k]]++;
                    entry[rr[pc[k]] + to] = k;  // ascending k is ascending i
                }
            }
#pragma omp parallel for schedule(dynamic, chunk)
            for (ptrdiff_t c = 0; c < nc; ++c) {
                std::sort(&entry[rr[c]], &entry[rr[c]] + (rr[c + 1] - rr[c]));
                for (count_t l = rr[c]; l < rr[c + 1]; ++l) row[l] = idx_t(std::upper_bound(pr, pr + n + 1, entry[l]) - pr - 1);
            }
            return ret;
        }

        struct Pattern {
            SharedBuffer<count_t> rowptr;
            SharedBuffer<idx_t>   colidx;
            count_t               widest{0};
        };

        // The rows of A B, A of n rows, B of nc columns; the columns of a row ascending.
        Pattern product_pattern(const ptrdiff_t      n,
                                const count_t *const ar,
                                const idx_t *const   ac,
                                const count_t *const br,
                                const idx_t *const   bc,
                                const ptrdiff_t      nc) {
            SFEM_TRACE_SCOPE("amg::product_pattern");
            const ptrdiff_t chunk = rows_at_a_time(n);
            Pattern         ret;
            ret.rowptr        = create_host_buffer<count_t>(n + 1);
            count_t *const cr = ret.rowptr->data();
            idx_t         *cc = nullptr;
#pragma omp parallel
            {
                auto           last_ = create_host_buffer<count_t>(nc);  // the last row with a column, + 1 or negative
                count_t *const last  = last_->data();
#pragma omp for schedule(dynamic, chunk)
                for (ptrdiff_t i = 0; i < n; ++i) {
                    const count_t mark  = count_t(i + 1);
                    count_t       count = 0;
                    for (count_t k = ar[i]; k < ar[i + 1]; ++k) {
                        for (count_t l = br[ac[k]]; l < br[ac[k] + 1]; ++l) {
                            count += last[bc[l]] != mark;
                            last[bc[l]] = mark;
                        }
                    }
                    cr[i + 1] = count;
                }
#pragma omp single
                {
                    for (ptrdiff_t i = 0; i < n; ++i) ret.widest = std::max(ret.widest, cr[i + 1]);
                    accumulate(n, cr);
                    ret.colidx = create_fresh_buffer<idx_t>(cr[n]);
                    cc         = ret.colidx->data();
                }
#pragma omp for schedule(dynamic, chunk)
                for (ptrdiff_t i = 0; i < n; ++i) {
                    const count_t mark = -count_t(i + 1);
                    idx_t        *to   = &cc[cr[i]];
                    for (count_t k = ar[i]; k < ar[i + 1]; ++k) {
                        for (count_t l = br[ac[k]]; l < br[ac[k] + 1]; ++l) {
                            if (last[bc[l]] == mark) continue;
                            last[bc[l]] = mark;
                            *to++       = bc[l];
                        }
                    }
                    std::sort(&cc[cr[i]], to);
                }
            }
            return ret;
        }

        // The ghosts' rows behind those of `rows`, whose columns are P's: both sets become places in the larger `nodes`.
        void add_ghosts(const AMGHalo &halo, Pattern &rows, AMGMatrix &P, AMGNodes &nodes) {
            const ptrdiff_t n = halo.owned(), local = halo.local();
            auto            rowptr = create_host_buffer<count_t>(local + 1);
            count_t *const  row    = rowptr->data();
            for (ptrdiff_t i = 0; i < n; ++i) row[i + 1] = rows.rowptr->data()[i + 1] - rows.rowptr->data()[i];
            halo.gather(row + 1, 1);
            accumulate(local, row);
            auto               colidx = create_fresh_buffer<idx_t>(row[local]);
            idx_t *const       to     = colidx->data();
            const idx_t *const from   = rows.colidx->data();
#pragma omp parallel for schedule(static)
            for (count_t k = 0; k < row[n]; ++k) to[k] = from[k];
            const AMGNodes larger = halo.gather_columns(row, to, nodes);
            rows.rowptr           = rowptr;
            rows.colidx           = colidx;

            const auto         places = nodes.places_in(larger);
            const idx_t *const place  = places->data();
            idx_t *const       pc     = P.col_idx->data();
#pragma omp parallel for schedule(static)
            for (size_t k = 0; k < P.col_idx->size(); ++k) pc[k] = place[pc[k]];
            nodes = larger;
        }

        // P^T A P for blocks of N x N and N x M, the sums taken in double. The values of A P exist for a window of
        // coarse rows at a time. With a halo the rows of A are those of the owned nodes: the ghosts' of A P come from
        // their owners, all at once.
        template <int N, int M>
        std::shared_ptr<AMGMatrix> galerkin_product(const AMGMatrix     &A,
                                                    AMGMatrix           &P,
                                                    const AMGTranspose  &R,
                                                    const size_t         window,
                                                    const AMGHalo *const halo,
                                                    AMGNodes            &nodes) {
            const ptrdiff_t      n = block_rows(A), nc = ptrdiff_t(R.row_ptr->size()) - 1;
            const ptrdiff_t      rows = halo ? halo->local() : n;
            const count_t *const ar = A.row_ptr->data(), *const pr = P.row_ptr->data(), *const rr = R.row_ptr->data();
            const idx_t *const   ac = A.col_idx->data(), *const pc = P.col_idx->data(), *const rc = R.row->data();
            const count_t *const entry = R.entry->data();
            const float *const   av = A.values->data(), *const pv = P.values->data();
            Pattern AP = product_pattern(n, ar, ac, pr, pc, P.block_cols_);
            if (halo) add_ghosts(*halo, AP, P, nodes);
            const ptrdiff_t      columns = halo ? nodes.size() : nc;
            const count_t *const br = AP.rowptr->data();
            const idx_t *const   bc = AP.colidx->data();
            const Pattern        C       = product_pattern(nc, rr, rc, br, bc, columns);
            const count_t *const cr = C.rowptr->data();
            const idx_t *const   cc = C.colidx->data();
            auto                 cval = create_fresh_buffer<float>(ptrdiff_t(cr[nc]) * M * M);
            float *const         cv   = cval->data();

            SFEM_TRACE_SCOPE("amg::product_values");
            const ptrdiff_t     windows = halo ? 1 : product_windows(size_t(br[n]) * N * M * sizeof(float), window, nc);
            auto                first_  = create_host_buffer<count_t>(rows + 1);  // the block of A P that a row begins with
            count_t *const      first   = first_->data();
            SharedBuffer<float> bval;
#pragma omp parallel
            {
                auto           place_ = create_host_buffer<count_t>(columns);  // of a column in the row
                auto           sums_  = create_host_buffer<double>(ptrdiff_t(std::max(AP.widest, C.widest)) * M * M);
                count_t *const place  = place_->data();
                double *const  sums   = sums_->data();
                for (ptrdiff_t w = 0; w < windows; ++w) {
                    const ptrdiff_t begin = nc * w / windows, end = nc * (w + 1) / windows;
                    // The rows of A P that the window's need: the others are empty.
#pragma omp for schedule(static)
                    for (ptrdiff_t i = 0; i < rows; ++i) first[i + 1] = windows > 1 ? 0 : br[i + 1] - br[i];
                    if (windows > 1) {
#pragma omp for schedule(static)
                        for (count_t k = rr[begin]; k < rr[end]; ++k) {
#pragma omp atomic write
                            first[rc[k] + 1] = br[rc[k] + 1] - br[rc[k]];
                        }
                    }
#pragma omp single
                    {
                        accumulate(rows, first);
                        const size_t size = size_t(first[rows]) * N * M;
                        if (!bval || bval->size() < size) {
                            bval = nullptr;
                            bval = create_fresh_buffer<float>(ptrdiff_t(windows > 1 ? size + size / 16 : size));
                        }
                    }
                    float *const bv = bval->data();
#pragma omp for schedule(dynamic, rows_at_a_time(n))
                    for (ptrdiff_t i = 0; i < n; ++i) {
                        const count_t count = first[i + 1] - first[i];
                        if (count == 0) continue;
                        const idx_t *const cols = &bc[br[i]];
                        for (count_t k = 0; k < count; ++k) place[cols[k]] = k;
                        std::fill(sums, sums + ptrdiff_t(count) * N * M, 0.);
                        for (count_t k = ar[i]; k < ar[i + 1]; ++k) {
                            const float *const a = &av[ptrdiff_t(k) * N * N];
                            for (count_t l = pr[ac[k]]; l < pr[ac[k] + 1]; ++l) {
                                add_product<N, N, M>(a, &pv[ptrdiff_t(l) * N * M], &sums[ptrdiff_t(place[pc[l]]) * N * M]);
                            }
                        }
                        float *const out = &bv[ptrdiff_t(first[i]) * N * M];
                        for (ptrdiff_t e = 0; e < ptrdiff_t(count) * N * M; ++e) out[e] = float(sums[e]);
                    }
                    if (halo) halo->gather_rows(first, bv, N * M);
#pragma omp for schedule(dynamic, rows_at_a_time(nc))
                    for (ptrdiff_t c = begin; c < end; ++c) {
                        const count_t      count = cr[c + 1] - cr[c];
                        const idx_t *const cols  = &cc[cr[c]];
                        for (count_t k = 0; k < count; ++k) place[cols[k]] = k;
                        std::fill(sums, sums + ptrdiff_t(count) * M * M, 0.);
                        for (count_t k = rr[c]; k < rr[c + 1]; ++k) {
                            const idx_t        i = rc[k];
                            const float *const p = &pv[ptrdiff_t(entry[k]) * N * M];
                            float              r[M * N];
                            for (int m = 0; m < M; ++m) {
                                for (int b = 0; b < N; ++b) r[m * N + b] = p[b * M + m];
                            }
                            const idx_t *const b_cols = &bc[br[i]];
                            const float *const b      = &bv[ptrdiff_t(first[i]) * N * M];
                            for (count_t l = 0; l < br[i + 1] - br[i]; ++l) {
                                add_product<M, N, M>(r, &b[ptrdiff_t(l) * N * M], &sums[ptrdiff_t(place[b_cols[l]]) * M * M]);
                            }
                        }
                        float *const out = &cv[ptrdiff_t(cr[c]) * M * M];
                        for (ptrdiff_t e = 0; e < ptrdiff_t(count) * M * M; ++e) out[e] = float(sums[e]);
                    }
                }
            }
            return matrix(nc, columns, M, M, C.rowptr, C.colidx, cval);
        }

        // The columns of the coarse matrix C and of P, places in `nodes`, become numbers on this rank: the owned nodes,
        // then the ghosts. Returns the coarse level's halo.
        std::shared_ptr<AMGHalo> number_columns(const AMGHalo &halo, const AMGNodes &nodes, AMGMatrix &P, AMGMatrix &C) {
            SFEM_TRACE_SCOPE("amg::number_columns");
            const ptrdiff_t      nc = block_rows(C), ghosts = nodes.size() - nc;
            const idx_t          first = idx_t(nodes.first), end = idx_t(nodes.first + nc);
            const int            entries = C.row_block_size() * C.col_block_size();
            const count_t *const cr      = C.row_ptr->data();
            idx_t *const         cc      = C.col_idx->data();
            float *const         cv      = C.values->data();
            const auto           number  = [=](const idx_t place) {
                return place >= end ? place : (place >= first ? place - first : place + idx_t(nc));
            };
#pragma omp parallel for schedule(static)
            for (ptrdiff_t c = 0; c < nc; ++c) {
                // The owned columns follow each other: they change places with those before them.
                idx_t *const begin = &cc[cr[c]], *const last = &cc[cr[c + 1]];
                idx_t *const own = std::lower_bound(begin, last, first), *const after = std::lower_bound(own, last, end);
                float *const v = &cv[ptrdiff_t(cr[c]) * entries];
                std::rotate(v, v + (own - begin) * entries, v + (after - begin) * entries);
                std::rotate(begin, own, after);
                for (idx_t *k = begin; k < last; ++k) *k = number(*k);
            }
            idx_t *const pc = P.col_idx->data();
#pragma omp parallel for schedule(static)
            for (size_t k = 0; k < P.col_idx->size(); ++k) pc[k] = number(pc[k]);

            const int ranks   = halo.comm()->size();
            const auto offsets = coarse_offsets(*halo.comm(), nc);
            auto owner = create_host_buffer<int>(ghosts);
            auto there = create_host_buffer<idx_t>(ghosts);
            for (ptrdiff_t g = 0; g < ghosts; ++g) {
                const idx_t global = nodes.number->data()[g < first ? g : g + nc];
                const int   r =
                        int(std::upper_bound(offsets->data(), offsets->data() + ranks + 1, ptrdiff_t(global)) - offsets->data()) -
                        1;
                owner->data()[g] = r;
                there->data()[g] = idx_t(global - offsets->data()[r]);
            }
            return AMGHalo::create(halo.comm(), nc, owner, there);
        }

        // A dof no mode of its aggregate reaches: 1 on the diagonal.
        void fill_empty_diagonal(AMGMatrix &A) {
            const ptrdiff_t      n      = block_rows(A);
            const int            bs     = A.block_size();
            const count_t *const rowptr = A.row_ptr->data();
            const idx_t *const   colidx = A.col_idx->data();
            float *const         values = A.values->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                float *const D = bsr_diagonal_block(i, rowptr, colidx, bs, values);
                if (!D) continue;
                for (int d = 0; d < bs; ++d) {
                    if (D[d * bs + d] == 0) D[d * bs + d] = 1;
                }
            }
        }

        // The aggregates of the ghosts too, as places in `nodes`.
        Aggregates with_ghosts(const AMGHalo &halo, const Aggregates &aggregates, AMGNodes &nodes) {
            const ptrdiff_t    first = coarse_offsets(*halo.comm(), aggregates.count)->data()[halo.comm()->rank()];
            auto               of  = create_host_buffer<idx_t>(halo.local());
            const idx_t *const own = aggregates.of_node->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < halo.owned(); ++i)
                of->data()[i] = own[i] == SFEM_IDX_INVALID ? own[i] : idx_t(first + own[i]);
            halo.gather(of->data(), 1);
            nodes = AMGNodes::create(first, aggregates.count).with(halo.local() - halo.owned(), of->data() + halo.owned());
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < halo.owned(); ++i)
                of->data()[i] = own[i] == SFEM_IDX_INVALID ? own[i] : idx_t(nodes.first + own[i]);
            return {of, nodes.size()};
        }

        // Some rows of a transpose.
        AMGTranspose rows_of(const AMGTranspose &R, const ptrdiff_t first, const ptrdiff_t count) {
            auto rowptr = create_host_buffer<count_t>(count + 1);
            std::copy(R.row_ptr->data() + first, R.row_ptr->data() + first + count + 1, rowptr->data());
            return {rowptr, R.row, R.entry};
        }

        // Fills in the level's prolongation and restriction and returns the next level's matrix; `modes`
        // becomes that level's.
        template <int B, int M>
        std::shared_ptr<AMGMatrix> coarsen(AMGLevel                       &level,
                                           const StrongGraph              &graph,
                                           const Aggregates               &aggregates,
                                           NearNullSpace                  &space,
                                           const double                    damping,
                                           const size_t                    window,
                                           std::shared_ptr<AMGHalo> *const coarse_halo) {
            const ptrdiff_t n      = block_rows(*level.A);
            const AMGHalo *const halo   = level.halo.get();
            Smoothing       by{level.A, level.inverse_diagonal, level.lambda};
            if constexpr (B == 1) by = filtered(*level.A, graph, space.view(), halo);
            const auto T = orthonormalize<B, M>(members(n, aggregates), halo ? halo->local() : n, aggregates.count, space);
            AMGNodes   nodes;
            const auto seen = halo ? with_ghosts(*halo, aggregates, nodes) : aggregates;
            if (halo) halo->gather(T->data(), B * M);
            level.prolongation = smoothed_prolongation<B, M>(by, seen, T->data(), damping, halo, nodes);
            level.restriction  = transposed(*level.prolongation);
            if (halo) level.restriction = rows_of(level.restriction, nodes.first, aggregates.count);
            auto ret = galerkin_product<B, M>(*level.A, *level.prolongation, level.restriction, window, halo, nodes);
            if (halo) {
                *coarse_halo                    = number_columns(*halo, nodes, *level.prolongation, *ret);
                level.prolongation->block_cols_ = (*coarse_halo)->local();
            }
            fill_empty_diagonal(*ret);
            return ret;
        }

        std::shared_ptr<AMGMatrix> coarsen(AMGLevel                       &level,
                                           const StrongGraph              &graph,
                                           const Aggregates               &aggregates,
                                           NearNullSpace                  &space,
                                           const double                    damping,
                                           const size_t                    window,
                                           std::shared_ptr<AMGHalo> *const coarse_halo) {
            switch (level.A->block_size() * 10 + space.modes) {
                case 11:
                    return coarsen<1, 1>(level, graph, aggregates, space, damping, window, coarse_halo);
                case 23:
                    return coarsen<2, 3>(level, graph, aggregates, space, damping, window, coarse_halo);
                case 33:
                    return coarsen<3, 3>(level, graph, aggregates, space, damping, window, coarse_halo);
                case 36:
                    return coarsen<3, 6>(level, graph, aggregates, space, damping, window, coarse_halo);
                case 66:
                    return coarsen<6, 6>(level, graph, aggregates, space, damping, window, coarse_halo);
                default: SFEM_ERROR("smoothed_aggregation: no kernels for blocks of %d with %d modes\n", level.A->block_size(), space.modes);
            }
            return nullptr;
        }

        bool on_device(const AMGMatrix &A) { return A.row_ptr->mem_space() == smesh::MEMORY_SPACE_DEVICE; }

        std::shared_ptr<AMGMatrix> matrix_on_host(const AMGMatrix &A) {
            return matrix(block_rows(A),
                          A.block_cols_,
                          A.row_block_size(),
                          A.col_block_size(),
                          copy_to_host(A.row_ptr),
                          copy_to_host(A.col_idx),
                          copy_to_host(A.values));
        }

        // V: a symmetric matrix of m rows, on return its eigenvectors by columns; d: the eigenvalues.
        bool eigensystem(const int m, double *const V, double *const d) {
            switch (m) {
                case 1:
                    d[0] = V[0];
                    V[0] = 1;
                    return true;
                case 3:
                    return tangent_projection::symmetric_eigensystem<double, 3>(V, d);
                case 6:
                    return tangent_projection::symmetric_eigensystem<double, 6>(V, d);
                default:
                    SFEM_ERROR("free_modes: no eigensystem of %d modes\n", m);
            }
            return false;
        }

        // The modes of the bodies nothing holds: of each connected part of A, orthonormal, those that A maps to zero up to
        // `rounding`, of a body that is held in some directions only the others; zero elsewhere. Their energy would not tell: a
        // beam held at one end bends with as little as rounding leaves. A body too slender for its residual to tell counts as
        // held if some of its modes are, by HELD_ROUNDING: its inverse without the bending takes 1.6 times the iterations.
        // part: the dofs' parts.
        void free_modes(const AMGMatrix    &A,
                        const double *const modes,
                        const int           m,
                        const double        rounding,
                        idx_t *const        part,
                        double *const       free) {
            const ptrdiff_t      n      = block_rows(A);
            const int            bs     = A.block_size();
            const count_t *const rowptr = A.row_ptr->data();
            const idx_t *const   colidx = A.col_idx->data();
            const float *const   values = A.values->data();
            auto                 queue_ = create_host_buffer<idx_t>(n);
            idx_t *const         queue  = queue_->data();
            for (ptrdiff_t i = 0; i < n * bs; ++i) part[i] = SFEM_IDX_INVALID;

            ptrdiff_t end = 0, parts = 0;
            for (ptrdiff_t s = 0; s < n; ++s) {
                if (part[s * bs] != SFEM_IDX_INVALID) continue;
                const ptrdiff_t begin = end;
                const auto      reach = [&](const idx_t i) {
                    if (part[i * bs] != SFEM_IDX_INVALID) return;
                    for (int d = 0; d < bs; ++d) part[i * bs + d] = idx_t(parts);
                    queue[end++] = i;
                };
                reach(idx_t(s));
                for (ptrdiff_t at = begin; at < end; ++at) {
                    for (count_t k = rowptr[queue[at]]; k < rowptr[queue[at] + 1]; ++k) reach(colidx[k]);
                }
                ++parts;

                const auto dofs = [&](const auto &f) {
                    for (ptrdiff_t at = begin; at < end; ++at) {
                        for (int d = 0; d < bs; ++d) f(ptrdiff_t(queue[at]) * bs + d);
                    }
                };
                // Orthonormal; a dependent one is zero.
                dofs([&](const ptrdiff_t i) {
                    for (int q = 0; q < m; ++q) free[i * m + q] = modes[i * m + q];
                });
                for (int q = 0; q < m; ++q) {
                    double before = 0, after = 0;
                    dofs([&](const ptrdiff_t i) { before += free[i * m + q] * free[i * m + q]; });
                    for (int pass = 0; pass < 2; ++pass) {
                        for (int p = 0; p < q; ++p) {
                            double r = 0;
                            dofs([&](const ptrdiff_t i) { r += free[i * m + p] * free[i * m + q]; });
                            dofs([&](const ptrdiff_t i) { free[i * m + q] -= r * free[i * m + p]; });
                        }
                    }
                    dofs([&](const ptrdiff_t i) { after += free[i * m + q] * free[i * m + q]; });
                    const double by = after > 1e-6 * before ? 1 / std::sqrt(after) : 0;
                    dofs([&](const ptrdiff_t i) { free[i * m + q] *= by; });
                }

                double forces[MAX_MODES * MAX_MODES] = {0}, largest = 0;  // (A V)^T A V
                for (ptrdiff_t at = begin; at < end; ++at) {
                    const ptrdiff_t i = queue[at];
                    for (int d = 0; d < bs; ++d) {
                        const double *const v = &free[(i * bs + d) * m];
                        if (std::all_of(v, v + m, [](const double value) { return value == 0; })) continue;  // fill_empty_diagonal
                        double Av[MAX_BLOCK] = {0}, sum = 0;
                        for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                            for (int e = 0; e < bs; ++e) {
                                const double a = values[(ptrdiff_t(k) * bs + d) * bs + e];
                                sum += std::abs(a);
                                for (int q = 0; q < m; ++q) Av[q] += a * free[(ptrdiff_t(colidx[k]) * bs + e) * m + q];
                            }
                        }
                        largest = std::max(largest, sum);
                        for (int p = 0; p < m; ++p) {
                            for (int q = 0; q < m; ++q) forces[p * m + q] += Av[p] * Av[q];
                        }
                    }
                }
                if (largest == 0) continue;
                double own[MAX_MODES];
                for (int k = 0; k < m * m; ++k) forces[k] /= largest * largest;
                const bool   found = eigensystem(m, forces, own);
                const bool   held  = *std::max_element(own, own + m) > HELD * HELD;
                const double bound = held ? HELD_ROUNDING * rounding : rounding;
                dofs([&](const ptrdiff_t i) {
                    double of_body[MAX_MODES];
                    for (int q = 0; q < m; ++q) {
                        of_body[q] = 0;
                        for (int p = 0; p < m && found && own[q] <= bound * bound; ++p) {
                            of_body[q] += free[i * m + p] * forces[p * m + q];
                        }
                    }
                    std::copy(of_body, of_body + m, &free[i * m]);
                });
            }
        }

        FreeModes free_modes(const AMGMatrix &A, const NearNullSpace &space, const double rounding) {
            const ptrdiff_t n = A.rows();
            const int       m = space.modes;
            FreeModes       ret;
            ret.values = create_host_buffer<double>(n * m);
            ret.part   = create_host_buffer<idx_t>(n);
            free_modes(
                    A, evaluate(space, block_rows(A), A.block_size())->data(), m, rounding, ret.part->data(), ret.values->data());
            const double *const values = ret.values->data();
            if (std::any_of(values, values + n * m, [](const double v) { return v != 0; })) ret.modes = m;
            for (ptrdiff_t i = 0; i < block_rows(A); ++i) {
                const float *const D = bsr_diagonal_block(
                        i, A.row_ptr->data(), A.col_idx->data(), A.block_size(), (const float *)A.values->data());
                for (int d = 0; D && d < A.block_size(); ++d)
                    ret.shift = std::max(ret.shift, double(D[d * (A.block_size() + 1)]));
            }
            return ret;
        }

    }  // namespace

    SharedBuffer<float> dense_inverse(const AMGMatrix &A, const NearNullSpace &space, const double rounding) {
#ifdef SFEM_ENABLE_CUDA
        if (on_device(A)) return d_dense_inverse(A, free_modes(*matrix_on_host(A), copy_to_host(space), rounding));
#endif
        SFEM_TRACE_SCOPE("amg::dense_inverse");
        const ptrdiff_t n     = A.rows();
        const int       bs    = A.block_size();
        const auto      modes = free_modes(A, space, rounding);
        const int       m     = modes.modes;
        auto            L_    = create_host_buffer<double>(n * n);
        auto            used_ = create_host_buffer<uint8_t>(n);
        auto            ret   = create_host_buffer<float>(n * n);
        double *const   L     = L_->data();
        uint8_t *const  used  = used_->data();
        for (ptrdiff_t i = 0; i < block_rows(A); ++i) {
            for (count_t k = A.row_ptr->data()[i]; k < A.row_ptr->data()[i + 1]; ++k) {
                for (int d = 0; d < bs; ++d) {
                    for (int e = 0; e < bs; ++e) {
                        L[(i * bs + d) * n + ptrdiff_t(A.col_idx->data()[k]) * bs + e] =
                                A.values->data()[(ptrdiff_t(k) * bs + d) * bs + e];
                    }
                }
            }
        }
        // (A + s F F^T)^-1 - F F^T / s, F the free modes.
        const double *const free       = m ? modes.values->data() : nullptr;
        const idx_t *const  part       = m ? modes.part->data() : nullptr;
        const double        shift      = modes.shift;
        const auto          along_free = [=](const ptrdiff_t i, const ptrdiff_t j) {
            double sum = 0;
            if (m && part[i] == part[j]) {
                for (int k = 0; k < m; ++k) sum += free[i * m + k] * free[j * m + k];
            }
            return sum;
        };
        if (m) {
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                for (ptrdiff_t j = 0; j < n; ++j) L[i * n + j] += shift * along_free(i, j);
            }
        }
        // Cholesky by rows, a vanishing pivot leaving its row out.
#pragma omp parallel
        for (ptrdiff_t j = 0; j < n; ++j) {
#pragma omp single
            {
                const double before = L[j * n + j];
                double       pivot  = before;
                for (ptrdiff_t k = 0; k < j; ++k) pivot -= L[j * n + k] * L[j * n + k];
                used[j]      = pivot > 1e-6 * before && pivot > 0;
                L[j * n + j] = used[j] ? std::sqrt(pivot) : 1;
            }
#pragma omp for schedule(static)
            for (ptrdiff_t i = j + 1; i < n; ++i) {
                double sum = 0;
                if (used[j]) {
                    sum = L[i * n + j];
#pragma omp simd reduction(- : sum)
                    for (ptrdiff_t k = 0; k < j; ++k) sum -= L[i * n + k] * L[j * n + k];
                }
                L[i * n + j] = sum / L[j * n + j];
            }
        }
#pragma omp parallel
        {
            auto          x_ = create_host_buffer<double>(n);
            double *const x  = x_->data();
#pragma omp for schedule(dynamic, 1)
            for (ptrdiff_t c = 0; c < n; ++c) {
                if (!used[c]) continue;
                std::fill(x, x + n, 0.);
                x[c] = 1;
                for (ptrdiff_t i = c; i < n; ++i) {
                    double sum = x[i];
#pragma omp simd reduction(- : sum)
                    for (ptrdiff_t k = c; k < i; ++k) sum -= L[i * n + k] * x[k];
                    x[i] = used[i] ? sum / L[i * n + i] : 0;
                }
                for (ptrdiff_t i = n - 1; i >= 0; --i) {
                    x[i]           = used[i] ? x[i] / L[i * n + i] : 0;
                    const double s = x[i];
#pragma omp simd
                    for (ptrdiff_t k = 0; k < i; ++k) x[k] -= L[i * n + k] * s;
                }
                for (ptrdiff_t i = 0; i < n; ++i) ret->data()[c * n + i] = float(m ? x[i] - along_free(i, c) / shift : x[i]);
            }
        }
        return ret;
    }

    namespace {

        class HostSteps final : public AMGSteps {
        public:
            SharedBuffer<float> inverse_diagonal_blocks(const AMGMatrix &A) override { return sfem::inverse_diagonal_blocks(A); }

            double largest_eigenvalue(Operator<real_t>           &A,
                                      const SharedBuffer<float>  &inverse_diagonal,
                                      const AMGHalo *const        halo,
                                      const SharedBuffer<mask_t> &held,
                                      const JoinedNodes *const    joined) override {
                return largest_eigenvalue_of(A, inverse_diagonal, halo, held ? held->data() : nullptr, joined);
            }

            StrongGraph strong_graph(const AMGMatrix &A, const float strength) override {
                return sfem::strong_graph(block_rows(A), A.row_ptr->data(), A.col_idx->data(), couplings(A)->data(), strength);
            }

            Aggregates aggregate(const StrongGraph &graph) override {
                return sfem::aggregate(ptrdiff_t(graph.rowptr->size()) - 1, graph);
            }

            std::shared_ptr<AMGMatrix> coarsen(AMGLevel                       &level,
                                               const StrongGraph              &graph,
                                               const Aggregates               &aggregates,
                                               NearNullSpace                  &space,
                                               const double                    damping,
                                               std::shared_ptr<AMGHalo> *const coarse_halo) override {
                return sfem::coarsen(level, graph, aggregates, space, damping, product_window, coarse_halo);
            }
        };

        // The level's matrix of all ranks, and what follows it.
        std::shared_ptr<AMGHierarchy> gathered(const AMGLevel &level, const NearNullSpace &space, const AMGOptions &options) {
            SFEM_TRACE_SCOPE("amg::gathered");
            const AMGHalo         &halo  = *level.halo;
            const auto            &comm  = *halo.comm();
            const auto            &A     = *level.A;
            const int              ranks = comm.size(), bs = A.block_size(), entries = bs * bs;
            const ptrdiff_t *const offset = halo.offsets();
            const ptrdiff_t        n = halo.owned(), total = offset[ranks], first = offset[comm.rank()];
            const count_t *const   rowptr = A.row_ptr->data();
            const idx_t *const     colidx = A.col_idx->data();

            // Every rank's `here` one after the other, `width` for each of its items.
            const auto all = [&](const auto &here, const std::vector<ptrdiff_t> &items, const int width) {
                using T = std::remove_cv_t<std::remove_pointer_t<decltype(here->data())>>;
                std::vector<int> counts(ranks), places(ranks);
                ptrdiff_t        size = 0;
                for (int r = 0; r < ranks; ++r) {
                    counts[r] = int(items[r] * width);
                    places[r] = int(size);
                    size += items[r] * width;
                }
                if (size > ptrdiff_t(std::numeric_limits<int>::max())) SFEM_ERROR("amg: %td entries to gather, too many\n", size);
                auto ret = create_fresh_buffer<T>(size);
                comm.allgatherv(here->data(), counts[comm.rank()], ret->data(), counts.data(), places.data());
                return ret;
            };
            std::vector<ptrdiff_t> rows(ranks), nonzeros(ranks);
            for (int r = 0; r < ranks; ++r) rows[r] = offset[r + 1] - offset[r];
            const ptrdiff_t nnz = rowptr[n];
            comm.allgather(&nnz, nonzeros.data(), 1);

            // The rows owned here, their columns ascending in the numbers over all ranks: gathered they are in place.
            auto           length = create_host_buffer<count_t>(n);
            auto           column = create_fresh_buffer<idx_t>(nnz);
            auto           value  = create_fresh_buffer<float>(nnz * entries);
            count_t *const len    = length->data();
            idx_t *const   col    = column->data();
            float *const   val    = value->data();
#pragma omp parallel
            {
                std::vector<std::pair<idx_t, count_t>> row;
#pragma omp for schedule(static)
                for (ptrdiff_t i = 0; i < n; ++i) {
                    const count_t begin = rowptr[i];
                    len[i]              = rowptr[i + 1] - begin;
                    row.resize(len[i]);
                    for (count_t k = 0; k < len[i]; ++k) {
                        const idx_t c = colidx[begin + k];
                        row[k]        = {c < n ? idx_t(first + c) : halo.ghosts()[c - n], begin + k};
                    }
                    std::sort(row.begin(), row.end());
                    for (count_t k = 0; k < len[i]; ++k) {
                        const float *const from = &A.values->data()[ptrdiff_t(row[k].second) * entries];
                        col[begin + k]          = row[k].first;
                        std::copy(from, from + entries, &val[ptrdiff_t(begin + k) * entries]);
                    }
                }
            }
            const auto lengths = all(length, rows, 1);
            const auto columns = all(column, nonzeros, 1);
            const auto values  = all(value, nonzeros, entries);
            auto       starts  = create_host_buffer<count_t>(total + 1);
            std::copy(lengths->data(), lengths->data() + total, starts->data() + 1);
            accumulate(total, starts->data());

            NearNullSpace modes;
            modes.modes     = space.modes;
            const auto own  = evaluate(space, n, bs);
            auto       here = create_host_buffer<real_t>(own->size());
            std::copy(own->data(), own->data() + own->size(), here->data());
            modes.stored = all(here, rows, bs * space.modes);
            return std::make_shared<AMGHierarchy>(
                    smoothed_aggregation(matrix(total, total, bs, bs, starts, columns, values), modes, options));
        }

    }  // namespace

    std::unique_ptr<AMGSteps> create_host_steps() { return std::make_unique<HostSteps>(); }

    SharedBuffer<float> inverse_diagonal_blocks(const AMGMatrix &A) {
#ifdef SFEM_ENABLE_CUDA
        if (on_device(A)) return create_device_steps()->inverse_diagonal_blocks(A);
#endif
        SFEM_TRACE_SCOPE("amg::inverse_diagonal_blocks");
        const ptrdiff_t n   = block_rows(A);
        const int       bs  = A.block_size();
        auto            ret = create_fresh_buffer<float>(n * bs * bs);
        if (bs > MAX_BLOCK) SFEM_ERROR("inverse_diagonal_blocks: blocks of %d\n", bs);
#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n; ++i) {
            const float *const D = bsr_diagonal_block(i, A.row_ptr->data(), A.col_idx->data(), bs, (const float *)A.values->data());
            if (!D) continue;
            double a[MAX_BLOCK * MAX_BLOCK];
            for (int d = 0; d < bs; ++d) {
                for (int e = 0; e < bs; ++e) a[d * bs + e] = 0.5 * (double(D[d * bs + e]) + D[e * bs + d]);
            }
            invert_semidefinite(bs, a, &ret->data()[i * bs * bs]);
        }
        return ret;
    }

    AMGLevel smoothed_level(const std::shared_ptr<AMGMatrix> &A, const std::shared_ptr<AMGHalo> &halo) {
#ifdef SFEM_ENABLE_CUDA
        const auto steps = on_device(*A) ? create_device_steps() : create_host_steps();
#else
        const auto steps = create_host_steps();
#endif
        AMGLevel ret;
        ret.A                = A;
        ret.halo             = halo;
        ret.inverse_diagonal = steps->inverse_diagonal_blocks(*A);
        if (A->block_size() <= 3) ret.joined = join_nodes(*A, ret.inverse_diagonal);
        ret.lambda = real_t(AMG_LAMBDA_SAFETY *
                            steps->largest_eigenvalue(*A, ret.inverse_diagonal, halo.get(), nullptr, ret.joined.get()));
        return ret;
    }

    double AMGHierarchy::operator_complexity() const {
        double sum = 0;
        for (const auto &level : levels) sum += double(level.A->values->size());
        return levels.empty() ? 0 : sum / double(levels.front().A->values->size());
    }

    AMGHierarchy smoothed_aggregation(const std::shared_ptr<AMGMatrix> &A,
                                      const NearNullSpace              &near_null,
                                      const AMGOptions                 &given,
                                      const std::shared_ptr<AMGHalo>   &halo) {
        SFEM_TRACE_SCOPE("smoothed_aggregation");
        const auto   options = given.resolved(on_device(*A) ? EXECUTION_SPACE_DEVICE : EXECUTION_SPACE_HOST);
        AMGHierarchy ret;
        AMGLevel     level;
        level.A              = A;
        level.halo           = halo;
        const bool  says     = options.verbose && (!halo || halo->comm()->rank() == 0);
        const auto  total    = [&](const ptrdiff_t here) { return halo ? halo->comm()->sum(here) : here; };
        auto        space    = near_null;
        const float strength = float(options.strength >= 0 ? options.strength : (A->block_size() == 1 ? 0.3 : 0.1));
        HostSteps   host;
        AMGSteps   *steps = &host;
#ifdef SFEM_ENABLE_CUDA
        // The device's work memory lives as long as its steps.
        std::unique_ptr<AMGSteps> device = on_device(*A) ? create_device_steps() : nullptr;
        if (device) steps = device.get();
#endif
        const auto continue_on_host = [&]() {
            level.A = matrix_on_host(*level.A);
            space   = copy_to_host(space);
            steps   = &host;
            if (level.inverse_diagonal) level.inverse_diagonal = copy_to_host(level.inverse_diagonal);
        };
        while (true) {
            const ptrdiff_t n = block_rows(*level.A), dofs = total(level.A->rows());
            const bool      gathers = halo && dofs <= std::max(options.gathered_dofs, options.coarsest_dofs);
            // The ranks take the same steps in the same place, or their messages would not meet.
            const ptrdiff_t most = halo ? halo->comm()->max(n) : n;
            const bool      inverts = !halo && dofs <= options.coarsest_dofs;
            if (on_device(*level.A) && (gathers || (most <= options.device_rows && !inverts))) continue_on_host();
            if (gathers) {
                if (says) printf("amg level %zu: %td dofs, on every rank from here on\n", ret.levels.size(), dofs);
                auto each    = options;
                each.verbose = says;
                ret.gathered = gathered(level, space, each);
                break;
            }
            level.inverse_diagonal = steps->inverse_diagonal_blocks(*level.A);
            if (inverts) break;
            level.lambda =
                    real_t(AMG_LAMBDA_SAFETY * steps->largest_eigenvalue(*level.A, level.inverse_diagonal, level.halo.get()));
            if (int(ret.levels.size()) + 1 >= options.max_levels) break;

            auto graph      = steps->strong_graph(*level.A, strength);
            auto aggregates = steps->aggregate(graph);
            if (says) {
                const auto per_row = [n](const auto &colidx) { return double(colidx->size()) / double(n); };
                printf("amg level %zu: %td dofs, %.1f blocks per row, %.1f of them strong, lambda %g, %.1f nodes per aggregate\n",
                       ret.levels.size(),
                       dofs,
                       per_row(level.A->col_idx),
                       per_row(graph.colidx),
                       double(level.lambda),
                       double(n) / double(std::max(ptrdiff_t(1), aggregates.count)));
            }
            // Nothing left to join: what remains is solved here.
            const ptrdiff_t coarse = total(aggregates.count);
            if (coarse == 0 || coarse * space.modes >= dofs) break;

            AMGLevel next;
            next.A = steps->coarsen(level, graph, aggregates, space, double(options.prolongation_damping), &next.halo);
            if (!next.A) {  // rows too wide for the device
                continue_on_host();
                graph      = StrongGraph{copy_to_host(graph.rowptr), copy_to_host(graph.colidx), copy_to_host(graph.coupling)};
                aggregates = Aggregates{copy_to_host(aggregates.of_node), aggregates.count};
                next.A     = steps->coarsen(level, graph, aggregates, space, double(options.prolongation_damping), &next.halo);
            }
            if (ret.levels.empty() && level.A->block_size() <= 3) {
                // The prolongation took the eigenvalue without them, being smoothed without.
                level.joined = join_nodes(*level.A, level.inverse_diagonal);
                if (total(level.joined != nullptr) > 0) {
                    level.lambda =
                            real_t(AMG_LAMBDA_SAFETY *
                                   steps->largest_eigenvalue(
                                           *level.A, level.inverse_diagonal, level.halo.get(), nullptr, level.joined.get()));
                }
            }
            ret.levels.push_back(level);
            level = next;
        }
        if (!halo && level.A->rows() <= 10 * options.coarsest_dofs) {
            ret.coarsest_inverse = dense_inverse(*level.A, space);
        }
        ret.levels.push_back(level);
        if (says && !ret.gathered) {
            printf("amg level %zu: %td dofs, %s; %.2f times the entries of the first\n",
                   ret.levels.size() - 1,
                   level.A->rows(),
                   ret.coarsest_inverse ? "inverted" : "smoothed",
                   ret.operator_complexity());
        }
        return ret;
    }

}  // namespace sfem
