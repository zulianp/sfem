#include "sfem_smoothed_aggregation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <omp.h>

#include "sfem_aggregation.hpp"
#include "sfem_amg_steps.hpp"
#include "sfem_fresh_buffer.hpp"
#include "sfem_independent_set.hpp"
#include "sfem_invert_semidefinite.hpp"
#include "sfem_precision.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_amg_steps_cuda.hpp"
#endif

namespace sfem {

    namespace {

        constexpr int MAX_BLOCK = 6;

        // The mean energy that single precision leaves the unit modes of a body nothing holds, over the largest
        // row sum of the coarsest matrix, is below: up to 2e-5 for beams of 1:100. That of a body held at one
        // end is above: 2e-3 for beams of 1:400.
        constexpr double ROUNDING = 1e-4;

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
        ptrdiff_t rows_at_a_time(const ptrdiff_t n) { return std::max(ptrdiff_t(1), std::min(ptrdiff_t(256), n / (16 * omp_get_max_threads()))); }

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
                    for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) c[k] *= diag[i] * diag[colidx[k]];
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

        // The modes, in place, orthonormal on each aggregate; returns the coarse level's modes: the
        // coefficients that give the old ones back. A mode that depends on those before it on an
        // aggregate becomes zero there.
        SharedBuffer<real_t> orthonormalize(const Members &members, const ptrdiff_t n_aggregates, const int bs, const int m, real_t *const modes) {
            SFEM_TRACE_SCOPE("amg::orthonormalize");
            auto                 ret   = create_host_buffer<real_t>(n_aggregates * m * m);
            real_t *const        R     = ret->data();
            const count_t *const first = members.first->data();
            const idx_t *const   node  = members.nodes->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t a = 0; a < n_aggregates; ++a) {
                real_t *const Ra  = &R[a * m * m];
                const auto    dot = [&](const int p, const int q) {
                    double sum = 0;
                    for (count_t k = first[a]; k < first[a + 1]; ++k) {
                        const real_t *const v = &modes[ptrdiff_t(node[k]) * bs * m];
                        for (int d = 0; d < bs; ++d) sum += double(v[d * m + p]) * v[d * m + q];
                    }
                    return sum;
                };
                const auto add = [&](const double f, const int p, const int q) {  // mode q += f mode p
                    for (count_t k = first[a]; k < first[a + 1]; ++k) {
                        real_t *const v = &modes[ptrdiff_t(node[k]) * bs * m];
                        for (int d = 0; d < bs; ++d) v[d * m + q] += real_t(f * v[d * m + p]);
                    }
                };
                for (int q = 0; q < m; ++q) {
                    const double before = dot(q, q);
                    for (int pass = 0; pass < 2; ++pass) {
                        for (int p = 0; p < q; ++p) {
                            const double r = dot(p, q);
                            add(-r, p, q);
                            Ra[p * m + q] += real_t(r);
                        }
                    }
                    const double after = dot(q, q);
                    const bool   rank  = after > double(by_precision<real_t>(1e-10, 1e-6)) * before && after > 0;
                    const double norm  = std::sqrt(after);
                    Ra[q * m + q]      = rank ? real_t(norm) : real_t(0);
                    const double by    = rank ? 1 / norm : 0;
                    for (count_t k = first[a]; k < first[a + 1]; ++k) {
                        real_t *const v = &modes[ptrdiff_t(node[k]) * bs * m];
                        for (int d = 0; d < bs; ++d) v[d * m + q] = real_t(by * v[d * m + q]);
                    }
                }
            }
            return ret;
        }

        // The vectors of sfem::largest_eigenvalue.
        struct LanczosVectors {
            const AMGMatrix     &A;
            const float *const   inverse_diagonal;
            const ptrdiff_t      dofs = A.rows();
            const int            bs   = A.block_size();
            SharedBuffer<real_t> work = create_fresh_buffer<real_t>(4 * dofs);
            real_t *const        r = work->data(), *const z = r + dofs, *const p = z + dofs, *const Ap = p + dofs;

            double precondition() {
                double rz = 0;
#pragma omp parallel for schedule(static) reduction(+ : rz)
                for (ptrdiff_t i = 0; i < dofs / bs; ++i) {
                    for (int d = 0; d < bs; ++d) {
                        real_t sum = 0;
                        for (int e = 0; e < bs; ++e) sum += inverse_diagonal[i * bs * bs + d * bs + e] * r[i * bs + e];
                        z[i * bs + d] = sum;
                        rz += double(sum) * r[i * bs + d];
                    }
                }
                return rz;
            }

            double start() {
#pragma omp parallel for schedule(static)
                for (ptrdiff_t i = 0; i < dofs; ++i) r[i] = random_entry(uint64_t(i));
                return precondition();
            }

            double direction(const double beta) {
#pragma omp parallel for schedule(static)
                for (ptrdiff_t i = 0; i < dofs; ++i) {
                    p[i]  = z[i] + real_t(beta) * p[i];
                    Ap[i] = 0;
                }
                A.apply_(p, Ap);
                double pAp = 0;
#pragma omp parallel for schedule(static) reduction(+ : pAp)
                for (ptrdiff_t i = 0; i < dofs; ++i) pAp += double(p[i]) * Ap[i];
                return pAp;
            }

            double residual(const double alpha) {
#pragma omp parallel for schedule(static)
                for (ptrdiff_t i = 0; i < dofs; ++i) r[i] -= real_t(alpha) * Ap[i];
                return precondition();
            }
        };

        double largest_eigenvalue_of(const AMGMatrix &A, const float *const inverse_diagonal) {
            SFEM_TRACE_SCOPE("amg::largest_eigenvalue");
            return largest_eigenvalue(LanczosVectors{A, inverse_diagonal});
        }

        // What the prolongation is smoothed with.
        struct Smoothing {
            std::shared_ptr<AMGMatrix> A;
            SharedBuffer<float>        inverse_diagonal;
            real_t                     lambda{0};
        };

        // A scalar A without its weak entries, which would couple each aggregate to all around it where the
        // strong ones follow a direction. They go to the diagonal, so that `mode` is mapped to what A maps
        // it to. (The components of a displacement couple through blocks no diagonal block replaces: it is
        // smoothed with all of A.)
        Smoothing filtered(const AMGMatrix &A, const StrongGraph &graph, const real_t *const mode) {
            SFEM_TRACE_SCOPE("amg::filtered");
            const ptrdiff_t      n      = block_rows(A);
            const count_t *const rowptr = A.row_ptr->data();
            const idx_t *const   colidx = A.col_idx->data();
            const float *const   values = A.values->data();
            const count_t *const srow   = graph.rowptr->data();
            const idx_t *const   scol   = graph.colidx->data();
            auto                 frow   = create_fresh_buffer<count_t>(n + 1);
            auto                 fcol   = create_fresh_buffer<idx_t>(srow[n] + n);
            auto                 fval   = create_fresh_buffer<float>(srow[n] + n);
            count_t *const       fr     = frow->data();
            idx_t *const         fc     = fcol->data();
            float *const         fv     = fval->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                const count_t end      = srow[i + 1] + count_t(i) + 1;
                count_t       to       = srow[i] + count_t(i), s = srow[i];
                const count_t diagonal = to++;
                double        kept = 0, dropped = 0;
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const idx_t j = colidx[k];
                    if (j == i) {
                        kept = values[k];
                    } else if (s < srow[i + 1] && scol[s] == j) {
                        fc[to]   = j;
                        fv[to++] = values[k];
                        ++s;
                    } else {
                        dropped += double(values[k]) * mode[j];
                    }
                }
                fr[i + 1]    = end;
                fc[diagonal] = idx_t(i);
                fv[diagonal] = float(mode[i] != 0 ? kept + dropped / mode[i] : kept);
            }
            Smoothing ret;
            ret.A                = matrix(n, n, 1, 1, frow, fcol, fval);
            ret.inverse_diagonal = inverse_diagonal_blocks(*ret.A);
            ret.lambda           = real_t(AMG_LAMBDA_SAFETY * largest_eigenvalue_of(*ret.A, ret.inverse_diagonal->data()));
            return ret;
        }

        // P = (I - damping / lambda D^-1 A) T, T the modes on the aggregates.
        template <int B, int M>
        std::shared_ptr<AMGMatrix> smoothed_prolongation(const Smoothing    &by,
                                                         const Aggregates   &aggregates,
                                                         const real_t *const modes,
                                                         const double        damping) {
            SFEM_TRACE_SCOPE("amg::smoothed_prolongation");
            const ptrdiff_t      n                = block_rows(*by.A);
            const count_t *const rowptr           = by.A->row_ptr->data();
            const idx_t *const   colidx           = by.A->col_idx->data();
            const float *const   values           = by.A->values->data();
            const float *const   inverse_diagonal = by.inverse_diagonal->data();
            const float          omega            = float(damping / by.lambda);
            const idx_t *const   of               = aggregates.of_node->data();
            auto                 prow             = create_host_buffer<count_t>(n + 1);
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
            accumulate(n, pr);

            auto         pcol = create_fresh_buffer<idx_t>(pr[n]);
            auto         pval = create_fresh_buffer<float>(ptrdiff_t(pr[n]) * B * M);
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
                    add_product<B, B, M>(&values[ptrdiff_t(k) * B * B], &modes[ptrdiff_t(j) * B * M], &row[c * B * M]);
                }
                const float *const Di = &inverse_diagonal[i * B * B];
                for (int c = 0; c < nc; ++c) {
                    float smoothed[B * M] = {0};
                    add_product<B, B, M>(Di, &row[c * B * M], smoothed);
                    const bool own = cols[c] == of[i];
                    for (int d = 0; d < B * M; ++d) {
                        row[c * B * M + d] = (own ? float(modes[i * B * M + d]) : 0.f) - omega * smoothed[d];
                    }
                }
            }
            return matrix(n, aggregates.count, B, M, prow, pcol, pval);
        }

        // The transpose, its columns ascending.
        template <int B, int M>
        std::shared_ptr<AMGMatrix> transposed(const AMGMatrix &P) {
            SFEM_TRACE_SCOPE("amg::transposed");
            const ptrdiff_t      n = block_rows(P), nc = P.block_cols_;
            const count_t *const pr = P.row_ptr->data();
            const idx_t *const   pc = P.col_idx->data();
            const float *const   pv = P.values->data();
            const ptrdiff_t      chunk = rows_at_a_time(nc);
            auto                 rrow = create_host_buffer<count_t>(nc + 1);
            auto                 next = create_host_buffer<count_t>(nc);
            auto                 rcol = create_fresh_buffer<idx_t>(pr[n]);
            auto                 from = create_fresh_buffer<count_t>(pr[n]);
            auto                 rval = create_fresh_buffer<float>(ptrdiff_t(pr[n]) * B * M);
            count_t *const       rr = rrow->data(), *const at = next->data(), *const source = from->data();
            idx_t *const         rc = rcol->data();
            float *const         rv = rval->data();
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
                    source[rr[pc[k]] + to] = k;  // ascending k is ascending i
                }
            }
#pragma omp parallel for schedule(dynamic, chunk)
            for (ptrdiff_t c = 0; c < nc; ++c) {
                std::sort(&source[rr[c]], &source[rr[c]] + (rr[c + 1] - rr[c]));
                for (count_t l = rr[c]; l < rr[c + 1]; ++l) {
                    const count_t k = source[l];
                    rc[l]           = idx_t(std::upper_bound(pr, pr + n + 1, k) - pr - 1);
                    for (int b = 0; b < B; ++b) {
                        for (int m = 0; m < M; ++m) rv[ptrdiff_t(l) * B * M + m * B + b] = pv[ptrdiff_t(k) * B * M + b * M + m];
                    }
                }
            }
            return matrix(nc, n, M, B, rrow, rcol, rval);
        }

        // C = A B, blocks N x K and K x M; the columns of a row ascending. The sums are taken in double.
        template <int N, int K, int M>
        std::shared_ptr<AMGMatrix> product(const AMGMatrix &A, const AMGMatrix &B) {
            const ptrdiff_t      n = block_rows(A), nc = B.block_cols_;
            const count_t *const ar = A.row_ptr->data(), *const br = B.row_ptr->data();
            const idx_t *const   ac = A.col_idx->data(), *const bc = B.col_idx->data();
            const float *const   av = A.values->data(), *const bv = B.values->data();
            const ptrdiff_t      chunk = rows_at_a_time(n);
            auto                 crow = create_host_buffer<count_t>(n + 1);
            count_t *const       cr   = crow->data();

            {
                SFEM_TRACE_SCOPE("amg::product_pattern");
#pragma omp parallel
                {
                    auto           last_ = create_host_buffer<count_t>(nc);  // the last row with a column, + 1
                    count_t *const last  = last_->data();
#pragma omp for schedule(dynamic, chunk)
                    for (ptrdiff_t i = 0; i < n; ++i) {
                        count_t count = 0;
                        for (count_t k = ar[i]; k < ar[i + 1]; ++k) {
                            for (count_t l = br[ac[k]]; l < br[ac[k] + 1]; ++l) {
                                count += last[bc[l]] != i + 1;
                                last[bc[l]] = i + 1;
                            }
                        }
                        cr[i + 1] = count;
                    }
                }
                accumulate(n, cr);
            }
            auto         ccol = create_fresh_buffer<idx_t>(cr[n]);
            auto         cval = create_fresh_buffer<float>(ptrdiff_t(cr[n]) * N * M);
            idx_t *const cc   = ccol->data();
            float *const cv   = cval->data();
            count_t      widest = 0;
#pragma omp parallel for schedule(static) reduction(max : widest)
            for (ptrdiff_t i = 0; i < n; ++i) widest = std::max(widest, cr[i + 1] - cr[i]);

            SFEM_TRACE_SCOPE("amg::product_values");
#pragma omp parallel
            {
                auto           place_ = create_host_buffer<count_t>(nc);  // of a column in the row, + 1
                auto           sums_  = create_host_buffer<double>(ptrdiff_t(widest) * N * M);
                count_t *const place  = place_->data();
                double *const  sums   = sums_->data();
#pragma omp for schedule(dynamic, chunk)
                for (ptrdiff_t i = 0; i < n; ++i) {
                    const count_t count = cr[i + 1] - cr[i];
                    idx_t *const  cols  = &cc[cr[i]];
                    count_t       c     = 0;
                    for (count_t k = ar[i]; k < ar[i + 1]; ++k) {
                        for (count_t l = br[ac[k]]; l < br[ac[k] + 1]; ++l) {
                            if (place[bc[l]]) continue;
                            place[bc[l]] = 1;
                            cols[c++]    = bc[l];
                        }
                    }
                    std::sort(cols, cols + count);
                    for (count_t k = 0; k < count; ++k) place[cols[k]] = k + 1;
                    std::fill(sums, sums + ptrdiff_t(count) * N * M, 0.);
                    for (count_t k = ar[i]; k < ar[i + 1]; ++k) {
                        const float *const a = &av[ptrdiff_t(k) * N * K];
                        for (count_t l = br[ac[k]]; l < br[ac[k] + 1]; ++l) {
                            add_product<N, K, M>(a, &bv[ptrdiff_t(l) * K * M], &sums[ptrdiff_t(place[bc[l]] - 1) * N * M]);
                        }
                    }
                    float *const out = &cv[ptrdiff_t(cr[i]) * N * M];
                    for (ptrdiff_t e = 0; e < ptrdiff_t(count) * N * M; ++e) out[e] = float(sums[e]);
                    for (count_t k = 0; k < count; ++k) place[cols[k]] = 0;
                }
            }
            return matrix(n, nc, N, M, crow, ccol, cval);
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

        // Fills in the level's prolongation and restriction and returns the next level's matrix; `modes`
        // becomes that level's.
        template <int B, int M>
        std::shared_ptr<AMGMatrix> coarsen(AMGLevel             &level,
                                           const StrongGraph    &graph,
                                           const Aggregates     &aggregates,
                                           SharedBuffer<real_t> &modes,
                                           const double          damping) {
            const ptrdiff_t n      = block_rows(*level.A);
            Smoothing       by{level.A, level.inverse_diagonal, level.lambda};
            if constexpr (B == 1) by = filtered(*level.A, graph, modes->data());
            const auto coarse  = orthonormalize(members(n, aggregates), aggregates.count, B, M, modes->data());
            level.prolongation = smoothed_prolongation<B, M>(by, aggregates, modes->data(), damping);
            level.restriction  = transposed<B, M>(*level.prolongation);
            modes              = coarse;
            auto ret           = product<M, B, M>(*level.restriction, *product<B, B, M>(*level.A, *level.prolongation));
            fill_empty_diagonal(*ret);
            return ret;
        }

        std::shared_ptr<AMGMatrix> coarsen(AMGLevel             &level,
                                           const StrongGraph    &graph,
                                           const Aggregates     &aggregates,
                                           const int             n_modes,
                                           SharedBuffer<real_t> &modes,
                                           const double          damping) {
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

        // The modes of the bodies nothing holds: of each connected part of A, orthonormal, where their energy is
        // that of rounding (a body held anywhere, or with a mass, has more); zero elsewhere. part: the dofs' parts.
        void free_modes(const AMGMatrix &A, const real_t *const modes, const int m, idx_t *const part, double *const free) {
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

                double energy = 0, largest = 0;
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
                        for (int q = 0; q < m; ++q) energy += v[q] * Av[q];
                    }
                }
                if (energy > ROUNDING * m * largest) {
                    dofs([&](const ptrdiff_t i) {
                        for (int q = 0; q < m; ++q) free[i * m + q] = 0;
                    });
                }
            }
        }

        // The inverse of the last level's matrix; on a body nothing holds the pseudoinverse, which leaves out
        // the modes the matrix maps to zero: up to rounding, whose inverse would be all there is.
        SharedBuffer<float> dense_inverse(const AMGMatrix &A, const real_t *const modes, const int m) {
            SFEM_TRACE_SCOPE("amg::dense_inverse");
            const ptrdiff_t n     = A.rows();
            const int       bs    = A.block_size();
            auto            L_    = create_host_buffer<double>(n * n);
            auto            used_ = create_host_buffer<uint8_t>(n);
            auto            ret   = create_host_buffer<float>(n * n);
            double *const   L     = L_->data();
            uint8_t *const  used  = used_->data();
            for (ptrdiff_t i = 0; i < block_rows(A); ++i) {
                for (count_t k = A.row_ptr->data()[i]; k < A.row_ptr->data()[i + 1]; ++k) {
                    for (int d = 0; d < bs; ++d) {
                        for (int e = 0; e < bs; ++e) {
                            L[(i * bs + d) * n + ptrdiff_t(A.col_idx->data()[k]) * bs + e] = A.values->data()[(ptrdiff_t(k) * bs + d) * bs + e];
                        }
                    }
                }
            }
            // (A + s F F^T)^-1 - F F^T / s, F the free modes.
            auto          free_ = create_host_buffer<double>(n * m);
            auto          part_ = create_host_buffer<idx_t>(n);
            double *const free  = free_->data();
            idx_t *const  part  = part_->data();
            free_modes(A, modes, m, part, free);
            double shift = 0;
            for (ptrdiff_t i = 0; i < n; ++i) shift = std::max(shift, L[i * n + i]);
            const auto along_free = [=](const ptrdiff_t i, const ptrdiff_t j) {
                double sum = 0;
                if (part[i] == part[j]) {
                    for (int k = 0; k < m; ++k) sum += free[i * m + k] * free[j * m + k];
                }
                return sum;
            };
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                for (ptrdiff_t j = 0; j < n; ++j) L[i * n + j] += shift * along_free(i, j);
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
                    for (ptrdiff_t i = 0; i < n; ++i) ret->data()[c * n + i] = float(x[i] - along_free(i, c) / shift);
                }
            }
            return ret;
        }

        class HostSteps final : public AMGSteps {
        public:
            SharedBuffer<float> inverse_diagonal_blocks(const AMGMatrix &A) override { return sfem::inverse_diagonal_blocks(A); }

            double largest_eigenvalue(const AMGMatrix &A, const SharedBuffer<float> &inverse_diagonal) override {
                return largest_eigenvalue_of(A, inverse_diagonal->data());
            }

            StrongGraph strong_graph(const AMGMatrix &A, const float strength) override {
                return sfem::strong_graph(block_rows(A), A.row_ptr->data(), A.col_idx->data(), couplings(A)->data(), strength);
            }

            Aggregates aggregate(const StrongGraph &graph) override {
                return sfem::aggregate(ptrdiff_t(graph.rowptr->size()) - 1, graph);
            }

            std::shared_ptr<AMGMatrix> coarsen(AMGLevel             &level,
                                               const StrongGraph    &graph,
                                               const Aggregates     &aggregates,
                                               const int             n_modes,
                                               SharedBuffer<real_t> &modes,
                                               const double          damping) override {
                return sfem::coarsen(level, graph, aggregates, n_modes, modes, damping);
            }
        };

        bool on_device(const AMGMatrix &A) { return A.row_ptr->mem_space() == smesh::MEMORY_SPACE_DEVICE; }

        std::shared_ptr<AMGMatrix> matrix_on_host(const AMGMatrix &A) {
            return matrix(block_rows(A), A.block_cols_, A.row_block_size(), A.col_block_size(), copy_to_host(A.row_ptr), copy_to_host(A.col_idx), copy_to_host(A.values));
        }

    }  // namespace

    std::unique_ptr<AMGSteps> create_host_steps() { return std::make_unique<HostSteps>(); }

    SharedBuffer<float> inverse_diagonal_blocks(const AMGMatrix &A) {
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

    double AMGHierarchy::operator_complexity() const {
        double sum = 0;
        for (const auto &level : levels) sum += double(level.A->values->size());
        return levels.empty() ? 0 : sum / double(levels.front().A->values->size());
    }

    AMGHierarchy smoothed_aggregation(const std::shared_ptr<AMGMatrix> &A,
                                      const SharedBuffer<real_t>       &near_null,
                                      const int                         n_modes,
                                      const AMGOptions                 &options) {
        SFEM_TRACE_SCOPE("smoothed_aggregation");
        AMGHierarchy ret;
        AMGLevel     level;
        level.A = A;
        auto        modes    = near_null;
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
            modes   = copy_to_host(modes);
            steps   = &host;
            if (level.inverse_diagonal) level.inverse_diagonal = copy_to_host(level.inverse_diagonal);
        };
        while (true) {
            const ptrdiff_t n = block_rows(*level.A);
            if (on_device(*level.A) && n <= options.device_rows) continue_on_host();
            level.inverse_diagonal = steps->inverse_diagonal_blocks(*level.A);
            if (level.A->rows() <= options.coarsest_dofs) break;
            level.lambda = real_t(AMG_LAMBDA_SAFETY * steps->largest_eigenvalue(*level.A, level.inverse_diagonal));
            if (int(ret.levels.size()) + 1 >= options.max_levels) break;

            auto graph      = steps->strong_graph(*level.A, strength);
            auto aggregates = steps->aggregate(graph);
            if (options.verbose) {
                const auto per_row = [n](const auto &colidx) { return double(colidx->size()) / double(n); };
                printf("amg level %zu: %td dofs, %.1f blocks per row, %.1f of them strong, lambda %g, %.1f nodes per aggregate\n",
                       ret.levels.size(),
                       level.A->rows(),
                       per_row(level.A->col_idx),
                       per_row(graph.colidx),
                       double(level.lambda),
                       double(n) / double(std::max(ptrdiff_t(1), aggregates.count)));
            }
            // Nothing left to join: what remains is solved here.
            if (aggregates.count == 0 || aggregates.count * n_modes >= level.A->rows()) break;

            AMGLevel next;
            next.A = steps->coarsen(level, graph, aggregates, n_modes, modes, double(options.prolongation_damping));
            if (!next.A) {  // rows too wide for the device
                continue_on_host();
                graph      = StrongGraph{copy_to_host(graph.rowptr), copy_to_host(graph.colidx), copy_to_host(graph.coupling)};
                aggregates = Aggregates{copy_to_host(aggregates.of_node), aggregates.count};
                next.A     = steps->coarsen(level, graph, aggregates, n_modes, modes, double(options.prolongation_damping));
            }
            ret.levels.push_back(level);
            level = next;
        }
        if (level.A->rows() <= 10 * options.coarsest_dofs) {
            if (on_device(*level.A)) continue_on_host();
            ret.coarsest_inverse = dense_inverse(*level.A, modes->data(), n_modes);
        }
        ret.levels.push_back(level);
        if (options.verbose) {
            printf("amg level %zu: %td dofs, %s; %.2f times the entries of the first\n",
                   ret.levels.size() - 1,
                   level.A->rows(),
                   ret.coarsest_inverse ? "inverted" : "smoothed",
                   ret.operator_complexity());
        }
        return ret;
    }

}  // namespace sfem
