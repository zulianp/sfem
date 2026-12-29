#ifndef SFEM_CG_HPP
#define SFEM_CG_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>

#include "sfem_MatrixFreeLinearSolver.hpp"
#include "sfem_operator_factory.hpp"

#include "sfem_BLAS_openmp.hpp"
#include "sfem_ConjugateGradientKernels_openmp.hpp"
#include "sfem_SolverExec.hpp"
#include "sfem_precision.hpp"

// https://en.wikipedia.org/wiki/Conjugate_gradient_method
namespace sfem {

    template <typename T>
    class ConjugateGradient final : public MatrixFreeLinearSolver<T>, public TeamOperator<T> {
    public:
        /// Built for the execution space es, on op.
        static std::shared_ptr<ConjugateGradient<T>> create(const std::shared_ptr<Operator<T>> &op, const ExecutionSpace es);
        // Operator
        std::shared_ptr<Operator<T>> apply_op;
        std::shared_ptr<Operator<T>> preconditioner_op;

        std::shared_ptr<BLAS<T>> blas;
        ConjugateGradientKernels<T>                impl;

        std::function<void(T*)> interceptor;

        // Solver parameters
        T              rtol{by_precision<T>(1e-10, 1e-7)};
        T              atol{1e-16};
        int            max_it{10000};
        int            check_each{1};
        ptrdiff_t      n_dofs{SFEM_PTRDIFF_INVALID};
        int            iterations_{0};
        bool           verbose{true};
        // If true, apply_op / preconditioner overwrite their output.
        // Default false: most ops accumulate (y += Ax).
        bool           apply_overwrites_output{false};
        // Use fused CG vector kernels from impl (OpenMP / CUDA). Set false for separate BLAS baseline.
        bool           fusion{true};
        // Inside Newton on an energy: stop at the first direction of non-positive curvature,
        // returning the iterate so far (a descent direction, its directions all of positive
        // curvature), or on the first direction that direction itself scaled by |curvature|
        // (Nocedal and Wright, Algorithm 7.1). Off, the iteration runs on and loses its meaning.
        bool           stop_on_negative_curvature{false};

        int iterations() const override { return iterations_; }

        /// Whether the last apply stopped on a direction of non-positive curvature.
        bool negative_curvature() const { return negative_curvature_; }

        /// The last direction p of the last apply, that of non-positive curvature where it stopped on one.
        const T* last_direction() const { return work_p_; }

        void set_stop_on_negative_curvature(const bool val) { stop_on_negative_curvature = val; }

        ExecutionContext execution_context() const override { return blas ? blas->context() : ExecutionContext(EXECUTION_SPACE_INVALID); }

        void set_atol(const T val) { atol = val; }

        void set_rtol(const T val) { rtol = val; }

        void set_verbose(const bool val) { verbose = val; }

        void set_apply_overwrites_output(const bool val) { apply_overwrites_output = val; }

        void set_fusion(const bool val) { fusion = val; }

        /// \deprecated Use set_fusion
        void set_host_fusion(const bool val) { set_fusion(val); }

        inline std::ptrdiff_t rows() const override { return n_dofs; }
        inline std::ptrdiff_t cols() const override { return n_dofs; }

        /// A distributed operator (ParallelOperator) makes the solve distributed: its rows are the
        /// rank's owned ones, x and the work vectors span its allocation (owned, ghost and aura
        /// entries), the sums are over the ranks.
        void set_op(const std::shared_ptr<Operator<T>>& op) override {
            apply_op = op;
            adopt(*op);
        }

        std::shared_ptr<ShiftableOperator<T>> shiftable_preconditioner() const override {
            return std::dynamic_pointer_cast<ShiftableOperator<T>>(preconditioner_op);
        }
        int set_op_and_diag_shift(const std::shared_ptr<Operator<T>>& op, const SharedBuffer<T>& diag) override {
            assert(this->execution_space() == (enum ExecutionSpace)diag->mem_space());
            auto J         = op;  // + sfem::diag_op(diag, execution_space());
            this->apply_op = J;
            adopt(*op);

            if (preconditioner_op) {
                auto shiftable = std::dynamic_pointer_cast<ShiftableOperator<T>>(preconditioner_op);
                if (shiftable) {
                    return shiftable->shift(diag);
                } else {
                    SFEM_ERROR(
                            "Tried to call shift on object that is not subclass of "
                            "ShiftableOperator!\n");
                    return SFEM_FAILURE;
                }
            }

            return SFEM_SUCCESS;
        }

        int set_op_and_diag_shift(const std::shared_ptr<Operator<T>>&          op,
                                  const std::shared_ptr<SparseBlockVector<T>>& sbv,
                                  const SharedBuffer<T>&                       diag) override {
            assert(this->execution_space() == (enum ExecutionSpace)diag->mem_space());
            this->apply_op = op;  // + sfem::create_sparse_block_vector_mult(op->rows(), sbv, diag);
            adopt(*op);

            if (preconditioner_op) {
                auto shiftable = std::dynamic_pointer_cast<ShiftableOperator<T>>(preconditioner_op);

                if (shiftable) {
                    return shiftable->shift(sbv, diag);
                } else {
                    SFEM_ERROR(
                            "Tried to call shift on object that is not subclass of "
                            "ShiftableOperator!\n");
                    assert(false);
                    return SFEM_FAILURE;
                }
            }

            return SFEM_SUCCESS;
        }

        void set_preconditioner_op(const std::shared_ptr<Operator<T>>& op) override { preconditioner_op = op; }

        void set_max_it(const int it) override { max_it = it; }

        void set_preconditioner(std::function<void(const T* const, T* const)>&& in) { preconditioner_op = in; }

        void default_init() {
            blas             = OpenMPBLAS<T>::create();
            OpenMPConjugateGradientKernels<T>::build(impl);
        }

        bool good() const { return blas && blas->good() && apply_op && (!fusion || impl.good()); }

        void monitor(const int iter, const T residual, const T relative_residual, const T alpha) {
            if (!verbose) return;
            if (!span_.root()) return;

            if (iter == max_it || iter == 0 || iter % check_each == 0 || relative_residual < rtol) {
                std::cout << iter << ": residual abs: " << residual << ", rel: " << relative_residual << " (rtol = " << rtol
                          << ", atol = " << atol << ", alpha = " << alpha << ")\n";
            }
        }

        /// One iteration, written once for its executor (sfem_SolverExec.hpp): on the host, when
        /// the operator (and the preconditioner) have a team form, the whole run in one region;
        /// otherwise vector by vector through the BLAS.
        int apply(const ptrdiff_t n, const T* const b, T* const x) {
            SFEM_TRACE_SCOPE("ConjugateGradient::apply");
            negative_curvature_ = false;
            iterations_         = 0;
            if (!good()) {
                assert(0);
                return SFEM_FAILURE;
            }
            ensure_workspace(n, preconditioner_op != nullptr);

            if (team_capable()) {
                if (prepare_team(n) != SFEM_SUCCESS) return SFEM_FAILURE;
#pragma omp parallel
                team_run(team(), n, b, x);
                return team_info_;
            }

            BlasExec<T> e(*blas, n, span_.allocation, span_.ranks());
            return preconditioner_op ? run_precond(e, *apply_op, *preconditioner_op, n, b, x) : run_basic(e, *apply_op, n, b, x);
        }

        int apply(const T* const b, T* const x) override {
            assert(n_dofs >= 0);
            if (this->n_dofs < 0) {
                std::cerr << "Error uninitiaized n_dofs. Set set_n_dofs to set the number of dofs\n";
                return 1;
            }

            return apply(this->n_dofs, b, x);
        }

        void set_n_dofs(const ptrdiff_t n) override { this->n_dofs = n; }

        // As a team operator (a coarse solver in a region): where the operator (and the
        // preconditioner) have team forms, on the host.
        Team team() const override { return team_op()->team(); }
        bool team_capable() const override {
            auto A = team_op();
            auto M = team_prec();
            return A && A->team_capable() && (!preconditioner_op || (M && M->team_capable())) &&
                   this->execution_space() == EXECUTION_SPACE_HOST;
        }
        // It reads beyond the calling thread's rows only in a product, after its barrier.
        bool input_in_share() const override { return true; }
        int  prepare() override {
            if (!good()) return SFEM_FAILURE;
            ensure_workspace(n_dofs, preconditioner_op != nullptr);
            return prepare_team(n_dofs);
        }
        // A solver's run changes what it reports (iterations, curvature), the team leader's to write.
        void team_apply(const Team& team, const T* const b, T* const x) const override {
            const_cast<ConjugateGradient*>(this)->team_run(team, n_dofs, b, x);
        }
        int team_status() const override { return team_info_; }

        ~ConjugateGradient() { destroy_workspace(); }

    private:
        bool      negative_curvature_{false};
        SolveSpan<T> span_;
        T*        work_r_{nullptr};
        T*        work_z_{nullptr};
        T*        work_p_{nullptr};
        T*        work_Ap_{nullptr};
        ptrdiff_t work_n_{-1};
        // The sums of a run in one region (TeamReduction), and its outcome (the leader's).
        std::vector<T> team_sums_;
        int            team_info_{SFEM_FAILURE};

        // The operator and the preconditioner in team form (the fields are public, set directly).
        std::shared_ptr<TeamOperator<T>> team_op() const { return std::dynamic_pointer_cast<TeamOperator<T>>(apply_op); }
        std::shared_ptr<TeamOperator<T>> team_prec() const { return std::dynamic_pointer_cast<TeamOperator<T>>(preconditioner_op); }

        // A failed check stops the job: across ranks it cannot be told to the others, who go on to
        // the run's sums, and on one rank no other run applies these operators. Both are prepared
        // whatever the other gave (a prepare may gather over the ranks).
        int prepare_team(const ptrdiff_t n) {
            const bool op_ok   = team_op()->prepare() == SFEM_SUCCESS;
            const bool prec_ok = !preconditioner_op || team_prec()->prepare() == SFEM_SUCCESS;
            if (!op_ok || !prec_ok) SFEM_ERROR("ConjugateGradient: the %s failed its checks\n", !op_ok ? "operator" : "preconditioner");
            team_reduction_buffer(team_sums_, n);
            return SFEM_SUCCESS;
        }

        // The whole run by every thread of the region, each with its team.
        void team_run(const Team& team, const ptrdiff_t n, const T* const b, T* const x) {
            if (team.leader()) {
                negative_curvature_ = false;
                iterations_         = 0;
            }
            TeamReduction<T, 1> sums(team_sums_.data(), team_chunk_count(n), span_.ranks());
            TeamExec<T>         e(team, sums);
            auto&               A = *team_op();
            const int r = preconditioner_op ? run_precond(e, A, *team_prec(), n, b, x) : run_basic(e, A, n, b, x);
            if (team.leader()) team_info_ = r;
        }

        bool use_fusion() const { return fusion && impl.good(); }

        void destroy_workspace() {
            if (!blas) {
                work_r_ = work_z_ = work_p_ = work_Ap_ = nullptr;
                work_n_                                = -1;
                return;
            }
            if (work_r_) {
                blas->destroy(work_r_);
                work_r_ = nullptr;
            }
            if (work_z_) {
                blas->destroy(work_z_);
                work_z_ = nullptr;
            }
            if (work_p_) {
                blas->destroy(work_p_);
                work_p_ = nullptr;
            }
            if (work_Ap_) {
                blas->destroy(work_Ap_);
                work_Ap_ = nullptr;
            }
            work_n_ = -1;
        }

        void adopt(const Operator<T>& op) {
            n_dofs = op.rows();
            span_  = SolveSpan<T>::of(op);
        }

        void ensure_workspace(const ptrdiff_t n_owned, const bool need_z) {
            // The ghost and aura entries of a distributed product's vectors: zero, and scratch.
            const ptrdiff_t n = span_.size(n_owned);
            if (work_n_ == n && work_r_ && work_p_ && work_Ap_ && (!need_z || work_z_)) {
                return;
            }

            destroy_workspace();
            work_r_  = blas->allocate(n);
            work_p_  = blas->allocate(n);
            work_Ap_ = blas->allocate(n);
            blas->zeros(n, work_r_);
            blas->zeros(n, work_p_);
            blas->zeros(n, work_Ap_);
            if (need_z) {
                work_z_ = blas->allocate(n);
                blas->zeros(n, work_z_);
            }
            work_n_ = n;
        }

        // x += alpha p; r -= alpha Ap; optionally return (r,r)
        T update_x_r(const ptrdiff_t n,
                     const T         alpha,
                     const T* const  p,
                     const T* const  Ap,
                     T* const        x,
                     T* const        r,
                     const bool      with_rtr) const {
            if (use_fusion()) {
                if (with_rtr) {
                    return impl.update_x_r_and_rtr(n, alpha, p, Ap, x, r);
                }
                impl.update_x_r(n, alpha, p, Ap, x, r);
                return T(0);
            }

            blas->axpby(n, alpha, p, T(1), x);
            blas->axpby(n, -alpha, Ap, T(1), r);
            return with_rtr ? blas->dot(n, r, r) : T(0);
        }

        void update_p(const ptrdiff_t n, const T beta, const T* const z, T* const p) const {
            if (use_fusion()) {
                impl.update_p(n, beta, z, p);
            } else {
                blas->axpby(n, T(1), z, beta, p);
            }
        }

        // x += alpha p; r -= alpha Ap, and with_rtr (r, r): the BLAS's fused kernels or, in a
        // region, one pass over the thread's entries.
        T x_r(BlasExec<T>& e, const ptrdiff_t n, const T alpha, const T* const p, const T* const Ap, T* const x, T* const r, const bool with_rtr) {
            const T rtr = update_x_r(n, alpha, p, Ap, x, r, with_rtr);
            return with_rtr ? e.sum(rtr) : rtr;
        }

        T x_r(TeamExec<T>& e, const ptrdiff_t, const T alpha, const T* const p, const T* const Ap, T* const x, T* const r, const bool with_rtr) {
            if (!with_rtr) {
                const Team& team = e.team();
                for (ptrdiff_t i = team.begin; i < team.end; i++) {
                    x[i] = alpha * p[i] + x[i];
                    r[i] = -alpha * Ap[i] + r[i];
                }
                return T(0);
            }
            return e.sweep_sum([=](const ptrdiff_t i) {
                x[i] = alpha * p[i] + x[i];
                r[i] = -alpha * Ap[i] + r[i];
                return r[i] * r[i];
            });
        }

        // p <- z + beta p.
        void z_p(BlasExec<T>&, const ptrdiff_t n, const T beta, const T* const z, T* const p) { update_p(n, beta, z, p); }
        void z_p(TeamExec<T>& e, const ptrdiff_t, const T beta, const T* const z, T* const p) { e.axpby(T(1), z, beta, p); }

        // The leader's: what the iteration says and keeps.
        template <class E>
        void say(E& e, const int iter, const T residual, const T relative, const T alpha) {
            if (e.leader()) monitor(iter, residual, relative, alpha);
        }

        template <class E>
        void intercept(E& e, T* const x) {
            if (!interceptor) return;
            e.barrier();
            if (e.leader()) interceptor(x);
            e.barrier();
        }

        template <class E, class Op>
        int run_basic(E& e, Op& A, const ptrdiff_t n, const T* const b, T* const x) {
            T* r  = work_r_;
            T* p  = work_p_;
            T* Ap = work_Ap_;

            e.apply(A, x, r, apply_overwrites_output);
            e.axpby(T(1), b, T(-1), r);

            const T rtr0    = e.dot(r, r);
            const T r_norm0 = sqrt(rtr0);
            say(e, 0, r_norm0, 1, 0);

            T rtr = rtr0;

            if (rtr0 == 0) {
                return SFEM_SUCCESS;
            }
            // Every sum below is every rank's: a value that is not finite ends the solve on all of them.
            if (!std::isfinite(rtr0)) return SFEM_FAILURE;

            e.copy(r, p);

            int info = SFEM_FAILURE;
            int it   = 0;
            for (; it < max_it; it++) {
                e.apply(A, p, Ap, apply_overwrites_output);

                const T ptAp = e.dot(p, Ap);
                if (!std::isfinite(ptAp)) break;
                if (stop_on_negative_curvature && !(ptAp > 0)) {
                    if (e.leader()) negative_curvature_ = true;
                    if (it == 0) e.axpby(rtr / std::abs(ptAp), p, T(1), x);
                    info = SFEM_SUCCESS;
                    break;
                }
                if (ptAp == 0) break;
                const T alpha = rtr / ptAp;

                assert(rtr != 0);

                // Fuse x/r updates + (r,r) into one backend pass
                const T rtr_new = x_r(e, n, alpha, p, Ap, x, r, true);
                const T beta    = rtr_new / rtr;
                rtr             = rtr_new;
                z_p(e, n, beta, r, p);

                T r_norm = sqrt(rtr_new);

                say(e, it + 1, r_norm, r_norm / r_norm0, alpha);
                if (r_norm < atol || rtr_new == 0 || r_norm / r_norm0 < rtol) {
                    ++it;
                    info = SFEM_SUCCESS;
                    break;
                }
                if (!std::isfinite(r_norm)) break;

                intercept(e, x);
            }
            if (e.leader()) iterations_ = it;
            return info;
        }

        template <class E, class Op, class Prec>
        int run_precond(E& e, Op& A, Prec& M, const ptrdiff_t n, const T* const b, T* const x) {
            T* r  = work_r_;
            T* z  = work_z_;
            T* p  = work_p_;
            T* Ap = work_Ap_;

            e.apply(A, x, r, apply_overwrites_output);
            e.axpby(T(1), b, T(-1), r);

            const T rtr0    = e.dot(r, r);
            const T r_norm0 = sqrt(rtr0);
            say(e, 0, r_norm0, 1, 0);

            if (rtr0 == 0) {
                return SFEM_SUCCESS;
            }
            // Every sum below is every rank's: a value that is not finite ends the solve on all of them.
            if (!std::isfinite(rtr0) || max_it <= 0) return SFEM_FAILURE;

            e.apply(M, r, z, apply_overwrites_output);
            e.copy(z, p);

            e.apply(A, p, Ap, apply_overwrites_output);

            const T rtz0 = e.dot(r, z);
            T       rtz  = rtz0;

            // r.z = 0 leaves no direction to go on in. With an M that is positive definite r is zero, up to underflow;
            // with one that is singular or indefinite it need not be.
            const auto no_direction = [&]() {
                const T r_norm = sqrt(e.dot(r, r));
                return r_norm <= atol || r_norm <= rtol * r_norm0 ? SFEM_SUCCESS : SFEM_FAILURE;
            };
            if (rtz == 0) return no_direction();
            const bool flexible = !preconditioner_op->is_linear();

            // |r|_M = sqrt(r.z), for an M that is positive definite. With a symmetric one that is not, each step is still
            // the minimum of A's energy over the directions so far: the solve goes on, measured by |r| from the first
            // r.z < 0 on.
            bool       by_r      = rtz0 < 0;
            const auto converged = [&](const int step, const T alpha, const T rtr) {
                const T anorm = sqrt(by_r ? rtr : rtz);
                const T rnorm = anorm / (by_r ? r_norm0 : sqrt(rtz0));
                say(e, step, anorm, rnorm, alpha);
                return anorm < atol || rnorm < rtol;
            };

            T alpha = 0;
            {
                const T ptAp = e.dot(p, Ap);
                if (!std::isfinite(rtz) || !std::isfinite(ptAp)) return SFEM_FAILURE;
                if (stop_on_negative_curvature && !(ptAp > 0)) {
                    if (e.leader()) {
                        negative_curvature_ = true;
                        iterations_         = 0;
                    }
                    e.axpby(rtz / std::abs(ptAp), p, T(1), x);
                    return SFEM_SUCCESS;
                }
                if (ptAp == 0) return SFEM_FAILURE;
                alpha = rtz / ptAp;
                x_r(e, n, alpha, p, Ap, x, r, false);
            }

            int it = 1;  // the step above

            if constexpr (std::is_same_v<E, BlasExec<T>>) {
                // The backend's run of the loop below (device builds, SFEM_CG_DEVICE_RUN): where nothing
                // reads an iteration on the host (no monitor, interceptor or curvature stop), the sums
                // are this rank's, and M is a Jacobi-type preconditioner (ShiftableOperator), whose
                // apply is kernels alone: the run captures it into a graph, where a preconditioner that
                // waits on the stream (an inner solve's dot read on the host) would fail the capture
                // inside its own error check. Fusion off (the separate-BLAS baseline) and max_it <= 1
                // (the loop below then takes no iteration) keep the host's loop. The curvature stop is
                // the run's own (CGDeviceRun::stop_on_negative_curvature).
                auto shiftable = shiftable_preconditioner();
                if (impl.run_precond && use_fusion() && max_it > 1 && shiftable && !verbose && !interceptor &&
                    !e.across_ranks() && !by_r) {
                    CGDeviceRun<T> run;
                    run.n            = n;
                    run.x            = x;
                    run.r            = r;
                    run.z            = z;
                    run.p            = p;
                    run.Ap           = Ap;
                    run.rtz          = rtz;
                    run.rtz0         = rtz0;
                    run.atol         = atol;
                    run.rtol         = rtol;
                    run.max_it       = max_it;
                    run.stop_on_negative_curvature = stop_on_negative_curvature;
                    run.precondition = [&](const T* const in, T* const out) { e.apply(M, in, out, true); };
                    run.product      = [&](const T* const in, T* const out) { e.apply(A, in, out, true); };
                    run.allocation   = e.allocation();
                    run.stream       = blas->context().stream();
                    {
                        ptrdiff_t   n_blocks = 0;
                        int         bytes    = 0;
                        const void* blocks   = shiftable->device_blocks3(n_blocks, bytes);
                        if (blocks && n_blocks * 3 == n) {
                            run.m_blocks       = blocks;
                            run.m_blocks_bytes = bytes;
                        }
                    }
                    const CGDeviceRunResult<T> ran = impl.run_precond(run);
                    if (ran.ran) {
                        iterations_ = ran.iterations;
                        if (ran.negative_curvature) {
                            negative_curvature_ = true;
                            return SFEM_SUCCESS;
                        }
                        if (ran.no_direction) return no_direction();
                        if (!(ran.rtz < 0)) return ran.converged ? SFEM_SUCCESS : SFEM_FAILURE;
                        // It stopped after the first step with r.z < 0: the loop below goes on from there.
                        it   = ran.iterations;
                        rtz  = ran.rtz;
                        by_r = true;
                        if (converged(it, 0, e.dot(r, r))) return SFEM_SUCCESS;
                    }
                }
            }

            int info = SFEM_FAILURE;
            for (; it < max_it; it++) {
                e.apply(M, r, z, apply_overwrites_output);

                const T rtz_new = e.dot(r, z);
                if (rtz_new == 0) {
                    info = no_direction();
                    break;
                }
                if (!std::isfinite(rtz_new)) break;

                assert(rtz != 0);
                // z.(r - r before) / (r.z before), of which the step r -= alpha Ap leaves one more sum: for an M that is
                // not the same matrix in every iteration.
                const T beta = flexible ? -alpha * e.dot(z, Ap) / rtz : rtz_new / rtz;
                rtz          = rtz_new;

                z_p(e, n, beta, z, p);

                e.apply(A, p, Ap, apply_overwrites_output);

                const T ptAp = e.dot(p, Ap);
                if (!std::isfinite(ptAp)) break;
                if (stop_on_negative_curvature && !(ptAp > 0)) {
                    if (e.leader()) negative_curvature_ = true;
                    info = SFEM_SUCCESS;
                    break;
                }
                if (ptAp == 0) break;
                alpha = rtz / ptAp;

                by_r        = by_r || rtz < 0;
                const T rtr = x_r(e, n, alpha, p, Ap, x, r, by_r);

                if (converged(it + 1, alpha, rtr)) {
                    ++it;
                    info = SFEM_SUCCESS;
                    break;
                }

                intercept(e, x);
            }
            if (e.leader()) iterations_ = it;
            return info;
        }
    };

    template <typename T>
    std::shared_ptr<ConjugateGradient<T>> h_cg() {
        auto cg = std::make_shared<ConjugateGradient<T>>();
        cg->default_init();
        return cg;
    }
    template <typename T>
    std::shared_ptr<ConjugateGradient<T>> create_cg(const std::shared_ptr<Operator<T>> &op, const ExecutionSpace es) {
        return ConjugateGradient<T>::create(op, es);
    }

}  // namespace sfem

#endif  // SFEM_CG_HPP
