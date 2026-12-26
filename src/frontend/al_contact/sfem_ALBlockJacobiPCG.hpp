#ifndef SFEM_AL_BLOCK_JACOBI_PCG_HPP
#define SFEM_AL_BLOCK_JACOBI_PCG_HPP

#include <cassert>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "sfem_BSR.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_SolverExec.hpp"
#include "sfem_Team.hpp"
#include "sfem_TeamReduction.hpp"
#include "sfem_base.hpp"

namespace sfem {

    /// The self-contact solvers' CG on the host: from x = 0, block Jacobi with 3 x 3 blocks, the recurrences, stopping
    /// test and negative-curvature stop of ConjugateGradient, in one team region and with its vector work fused into two
    /// passes per iteration: (1) r -= alpha Ap, z = D^-1 r and r . z; (2) x += alpha p, p = z + beta p. The product
    /// overwrites Ap and takes p . Ap in the same pass.
    class ALBlockJacobiPCG {
    public:
        using Sums = TeamReduction<real_t, 1>;

        /// D^-1, the inverse of each node's symmetric 3 x 3 block (00 01 02 11 12 22; cofactors).
        void set_block_diagonal(const ptrdiff_t n_nodes, const real_t* const D) {
            if (!inverse_ || (ptrdiff_t)inverse_->size() != 6 * n_nodes) inverse_ = create_host_buffer<real_t>(6 * n_nodes);
            real_t* const Di = inverse_->data();
#pragma omp parallel for
            for (ptrdiff_t a = 0; a < n_nodes; ++a) {
                const real_t* const d = &D[6 * a];
                const real_t  c00 = d[3] * d[5] - d[4] * d[4], c01 = d[2] * d[4] - d[1] * d[5], c02 = d[1] * d[4] - d[2] * d[3];
                const real_t  c11 = d[0] * d[5] - d[2] * d[2], c12 = d[1] * d[2] - d[0] * d[4], c22 = d[0] * d[3] - d[1] * d[1];
                const real_t  det = d[0] * c00 + d[1] * c01 + d[2] * c02;
                const real_t  s   = 1 / det;
                real_t* const o   = &Di[6 * a];
                o[0] = c00 * s, o[1] = c01 * s, o[2] = c02 * s, o[3] = c11 * s, o[4] = c12 * s, o[5] = c22 * s;
            }
        }

        /// Whether it has its preconditioner.
        bool ready() const { return inverse_ != nullptr; }

        /// The team's sum of one partial per thread, joined in thread order. A barrier.
        real_t join(const Team& team, const real_t part) {
            parts_[8 * (size_t)team.tid] = part;
            team.barrier();
            real_t sum = 0;
            for (int t = 0; t < team.threads; ++t) sum += parts_[8 * (size_t)t];
            return sum;
        }

        /// The thread's rows of y = A x (overwritten) for the 3 x 3 BSR matrix, and the team's x . A x, by the team's
        /// chunks. x complete before; on return y complete on the thread's team rows, the sum the same in every thread.
        template <typename V>
        static real_t bsr_apply_dot(const Team&                       team,
                                    Sums&                             sums,
                                    const count_t* const              rowptr,
                                    const idx_t* const                colidx,
                                    const V* const                    values,
                                    const real_t* const SFEM_RESTRICT x,
                                    real_t* const SFEM_RESTRICT       y) {
            real_t out[1];
            sums.sum(
                    team,
                    {real_t(0)},
                    false,
                    [&](const ptrdiff_t b, const ptrdiff_t e, real_t(&v)[1]) {
                        for (ptrdiff_t k = b; k < e; ++k) y[k] = 0;
                        bsr_spmv_rows<count_t, idx_t, V, real_t>(
                                b / 3, e / 3, 3, 3, rowptr, rowptr + 1, colidx, values, real_t(1), x, y);
                        real_t acc = v[0];
                        for (ptrdiff_t k = b; k < e; ++k) acc += x[k] * y[k];
                        v[0] = acc;
                    },
                    out);
            return out[0];
        }

        /// x = A^-1 b to atol or rtol of the first residual, in at most max_it iterations. `product(team, sums, p, Ap)`,
        /// called by every thread of the team, is the product and its dot (bsr_apply_dot, or one of its own with `join`).
        /// Returns the iterations; *negative whether it stopped on non-positive curvature.
        template <typename Product>
        int solve(const ptrdiff_t                   n,
                  const real_t* const SFEM_RESTRICT b,
                  real_t* const SFEM_RESTRICT       x,
                  const real_t                      atol,
                  const real_t                      rtol,
                  const int                         max_it,
                  const Product&                    product,
                  bool* const                       negative) {
            if (!r_ || (ptrdiff_t)r_->size() != n) {
                r_  = create_host_buffer<real_t>(n);
                z_  = create_host_buffer<real_t>(n);
                p_  = create_host_buffer<real_t>(n);
                Ap_ = create_host_buffer<real_t>(n);
            }
            team_reduction_buffer(sums_, n);
            int nt = 1;
#ifdef _OPENMP
            nt = omp_get_max_threads();
#endif
            parts_.assign(8 * (size_t)nt, 0);

            real_t* const SFEM_RESTRICT       r          = r_->data();
            real_t* const SFEM_RESTRICT       z          = z_->data();
            real_t* const SFEM_RESTRICT       pp         = p_->data();
            real_t* const SFEM_RESTRICT       q          = Ap_->data();
            const real_t* const SFEM_RESTRICT Di         = inverse_->data();
            int                               iterations = 0;
            bool                              neg        = false;

#pragma omp parallel
            {
                const Team team = Team::current(n);
                Sums       sums(sums_.data(), team_chunk_count(n), nullptr);
                assert(team.begin % 3 == 0 && team.end % 3 == 0);

                // z = D^-1 r on the nodes of [bb, ee), and r . z
                const auto precondition = [&](const ptrdiff_t bb, const ptrdiff_t ee) {
                    real_t acc = 0;
                    for (ptrdiff_t i = bb; i < ee; i += 3) {
                        const real_t* const d  = &Di[2 * i];  // 6 per node = 2 per dof
                        const real_t        r0 = r[i], r1 = r[i + 1], r2 = r[i + 2];
                        z[i]     = d[0] * r0 + d[1] * r1 + d[2] * r2;
                        z[i + 1] = d[1] * r0 + d[3] * r1 + d[4] * r2;
                        z[i + 2] = d[2] * r0 + d[4] * r1 + d[5] * r2;
                        acc += r0 * z[i] + r1 * z[i + 1] + r2 * z[i + 2];
                    }
                    return acc;
                };

                // r = b (x = 0), z = D^-1 r, rtz
                real_t out[1];
                for (ptrdiff_t i = team.begin; i < team.end; ++i) x[i] = 0, r[i] = b[i];
                sums.sum(
                        team,
                        {real_t(0)},
                        false,
                        [&](const ptrdiff_t bb, const ptrdiff_t ee, real_t(&v)[1]) { v[0] += precondition(bb, ee); },
                        out);
                const real_t rtz0 = out[0];
                real_t       rtz  = rtz0;
                int          it   = 0;
                bool         stop = rtz0 == 0, pending = false, mine_neg = false;
                real_t       alpha = 0;

                if (!stop) {
                    for (ptrdiff_t i = team.begin; i < team.end; ++i) pp[i] = z[i];
                    team.barrier();
                    const real_t ptAp = product(team, sums, pp, q);
                    if (!(ptAp > 0)) {
                        // The first direction of non-positive curvature, scaled by |curvature| (as sfem's CG)
                        const real_t s = rtz / std::abs(ptAp);
                        for (ptrdiff_t i = team.begin; i < team.end; ++i) x[i] = s * pp[i];
                        mine_neg = true;
                        stop     = true;
                    } else {
                        alpha   = rtz / ptAp;
                        pending = true;
                    }
                }

                for (; !stop && it < max_it; ++it) {
                    // (1) r -= alpha Ap, z = D^-1 r, r . z
                    sums.sum(
                            team,
                            {real_t(0)},
                            false,
                            [&](const ptrdiff_t bb, const ptrdiff_t ee, real_t(&v)[1]) {
                                for (ptrdiff_t i = bb; i < ee; ++i) r[i] -= alpha * q[i];
                                v[0] += precondition(bb, ee);
                            },
                            out);
                    const real_t beta = out[0] / rtz;
                    rtz               = out[0];

                    // (2) x += alpha p, p = z + beta p
                    for (ptrdiff_t i = team.begin; i < team.end; ++i) {
                        x[i] += alpha * pp[i];
                        pp[i] = z[i] + beta * pp[i];
                    }
                    pending = false;
                    team.barrier();

                    const real_t ptAp = product(team, sums, pp, q);
                    if (!(ptAp > 0)) {
                        mine_neg = true;
                        break;
                    }
                    alpha   = rtz / ptAp;
                    pending = true;

                    const real_t anorm = std::sqrt(rtz);
                    if (anorm < atol || anorm / std::sqrt(rtz0) < rtol) break;
                }

                if (pending)
                    for (ptrdiff_t i = team.begin; i < team.end; ++i) x[i] += alpha * pp[i];
                if (team.leader()) {
                    iterations = it;
                    neg        = mine_neg;
                }
            }
            *negative = neg;
            return iterations;
        }

        void account(MemoryLedger& ledger, const MemoryLedger::Category category) const {
            for (const auto* b : {&inverse_, &r_, &z_, &p_, &Ap_}) ledger.add(category, *b);
        }

    private:
        SharedBuffer<real_t> inverse_, r_, z_, p_, Ap_;
        std::vector<real_t>  sums_;
        std::vector<real_t>  parts_;  // 8 per thread (a cache line each)
    };

}  // namespace sfem

#endif  // SFEM_AL_BLOCK_JACOBI_PCG_HPP
