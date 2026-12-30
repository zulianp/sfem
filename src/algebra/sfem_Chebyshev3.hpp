#ifndef SFEM_CHEB3_HPP
#define SFEM_CHEB3_HPP

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <vector>

#include "sfem_PowerMethod.hpp"
#include "sfem_BLAS_openmp.hpp"
#include "sfem_SolverExec.hpp"
#include "sfem_precision.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

// 3-term Chebyshev iteration (smoother / polynomial preconditioner), of A or, with a preconditioner M, of M A:
// the eigenvalue estimate and its bounds are then those of M A.
namespace sfem {


    /// As a smoother or a preconditioner it is a team operator where its operator is one (host):
    /// its iterations then run on the threads of the caller's region (sfem_TeamOperator.hpp).
    template <typename T>
    class Chebyshev3 : public MatrixFreeLinearSolver<T>, public TeamOperator<T> {
    public:
        /// Built for the execution space es, on op.
        static std::shared_ptr<Chebyshev3<T>> create(const std::shared_ptr<Operator<T>> &op, const ExecutionSpace es);
        // Operator
        std::function<void(const T* const, T* const)> apply_op;
        std::shared_ptr<Operator<T>>                  preconditioner_op;
        /// p = beta p + M (A x - rhs) in one pass over the rows, x null for zero; where set, instead of the products with
        /// A and M one after the other, which it must agree with. Of whole vectors: a team does without.
        std::function<void(const T* const rhs, const T* const x, const T beta, T* const p)> preconditioned_residual;

        /// p = beta p + M (Ax - rhs) and x = x - alpha p in one pass over the nodes, Ax null for zero and p not read for
        /// beta = 0: for a preconditioner of 3 x 3 blocks on the device (ShiftableOperator::device_blocks3), whose iterations
        /// are four kernels otherwise.
        std::function<void(const ptrdiff_t   n_blocks,
                           const void* const blocks,
                           const int         scalar_bytes,
                           const T           alpha,
                           const T           beta,
                           const T* const    rhs,
                           const T* const    Ax,
                           T* const          p,
                           T* const          x)>
                block_step;

        std::shared_ptr<BLAS<T>>        blas;
        std::shared_ptr<PowerMethod<T>> power_method;

        SharedBuffer<T> p_, temp_;

        // Solver parameters
        T   atol{by_precision<T>(1e-10, 1e-7)};
        T   rtol{by_precision<T>(1e-10, 1e-7)};
        T   eigen_solver_tol{1e-6};
        int eigen_solver_max_it{1000};
        int max_it{3};
        mutable int iterations_{0};

        T         eig_max{0};
        T         scale_eig_max{1};
        T         scale_eig_min{0.06};
        ptrdiff_t n_dofs{SFEM_PTRDIFF_INVALID};
        bool      is_initial_guess_zero{false};
        bool      verbose{true};
        // If true, apply_op overwrites its output (e.g. BSR SpMV with scale_output==0).
        // Default false: most ops accumulate (y += Ax); zeros() before each apply_op.
        bool apply_overwrites_output{false};


        int iterations() const override { return iterations_; }

        void set_atol(const T val) { atol = val; }
        void set_rtol(const T val) { rtol = val; }

        void set_verbose(const bool val) { verbose = val; }
        void set_apply_overwrites_output(const bool val) { apply_overwrites_output = val; }

        ExecutionContext execution_context() const override { return blas ? blas->context() : ExecutionContext(EXECUTION_SPACE_INVALID); }

        void set_initial_guess_zero(const bool val) override { is_initial_guess_zero = val; }

        /// A distributed operator makes the smoother distributed (SolveSpan): its power method's
        /// norms are over the ranks.
        void set_op(const std::shared_ptr<Operator<T>>& op) override {
            n_dofs         = op->rows();
            span_          = SolveSpan<T>::of(*op);
            this->apply_op = [=](const T* const x, T* const y) { op->apply(x, y); };
            op_            = op;
            team_op_       = std::dynamic_pointer_cast<TeamOperator<T>>(op);
        }

        // As a team operator: the operator's rows, ready where the operator is (host).
        Team team() const override { return team_op_->team(); }
        bool team_capable() const override {
            return team_op_ && team_op_->team_capable() && this->execution_space() == EXECUTION_SPACE_HOST &&
                   (!preconditioner_op || (team_preconditioner_ && team_preconditioner_->team_capable()));
        }
        int prepare() override {
            team_reduction_buffer(team_sums_, n_dofs);
            const bool op_ok             = !team_op_ || team_op_->prepare() == SFEM_SUCCESS;
            const bool preconditioner_ok = !team_preconditioner_ || team_preconditioner_->prepare() == SFEM_SUCCESS;
            // Not initialised, or its estimate failed (init): no bounds to iterate with.
            return op_ok && preconditioner_ok && eig_max > 0 ? SFEM_SUCCESS : SFEM_FAILURE;
        }
        void team_apply(const Team& team, const T* const rhs, T* const x) const override {
            team_solve(team, rhs, x, is_initial_guess_zero);
        }
        void team_solve(const Team& team, const T* const rhs, T* const x, const bool zero_guess) const override {
            TeamReduction<T, 1> sums(team_sums_.data(), team_chunk_count(n_dofs), span_.ranks());
            TeamExec<T>         e(team, sums);
            run(e, *team_op_, team_preconditioner_.get(), rhs, x, p_->data(), temp_->data(), zero_guess);
        }

        /// Before init. It adds to its output, as a Jacobi does.
        void set_preconditioner_op(const std::shared_ptr<Operator<T>>& op) override {
            preconditioner_op    = op;
            team_preconditioner_ = std::dynamic_pointer_cast<TeamOperator<T>>(op);
            eig_max              = 0;
        }

        void default_init() {
            this->blas = OpenMPBLAS<T>::create();
            ensure_power_method();
        }

        void ensure_power_method() {
            if (!power_method) {
                auto blas_impl           = this->blas;
                power_method             = std::make_shared<PowerMethod<T>>();
                const SolveSpan<T>* span = &span_;
                power_method->norm2      = [blas_impl, span](const std::ptrdiff_t n, const T* const x) {
                    return std::sqrt(span->sum(blas_impl->dot(n, x, x)));
                };
                power_method->scal  = [blas_impl](const std::ptrdiff_t n, const T alpha, T* const x) {
                    blas_impl->scal(n, alpha, x);
                };
                power_method->zeros = [blas_impl](const std::size_t n, T* const x) { blas_impl->zeros(n, x); };
            }
        }

        bool good() const { return blas->good() && apply_op; }

        void monitor(const int iter, const T residual) {
            if (!span_.root()) return;
            if (iter == max_it || iter % 100 == 0 || residual < atol) {
                std::cout << iter << ": " << residual << "\n";
            }
        }

        T max_eigen_value(T* const guess_eigenvector, T* const work) {
            assert(power_method);
            if (!preconditioner_op) {
                return power_method->max_eigen_value(
                        apply_op, eigen_solver_max_it, this->eigen_solver_tol, this->rows(), guess_eigenvector, work);
            }
            const ptrdiff_t n         = span_.size(this->rows());
            auto            blas_impl = blas;
            auto            Ax = Buffer<T>::own(n, blas->allocate(n), [blas_impl](void* ptr) { blas_impl->destroy(ptr); });
            return power_method->max_eigen_value(
                    [&](const T* const x, T* const y) {
                        blas->zeros(n, Ax->data());
                        apply_op(x, Ax->data());
                        preconditioner_op->apply(Ax->data(), y);
                    },
                    eigen_solver_max_it,
                    this->eigen_solver_tol,
                    this->rows(),
                    guess_eigenvector,
                    work);
        }

        int init_with_ones() {
            SFEM_TRACE_SCOPE("Chebyshev3::init_with_ones");
            T*   work      = blas->allocate(this->rows());
            auto blas_impl = blas;
            auto ones      = Buffer<T>::own(this->rows(), work, [blas_impl](void* ptr) { blas_impl->destroy(ptr); });
            this->blas->values(n_dofs, 1, ones->data());
            return init(ones->data());
        }

        int init_with_random() {
            SFEM_TRACE_SCOPE("Chebyshev3::init_with_random");
            T*   work          = blas->allocate(this->rows());
            auto blas_impl     = blas;
            auto random_vector = Buffer<T>::own(this->rows(), work, [blas_impl](void* ptr) { blas_impl->destroy(ptr); });
            assert(this->execution_space() == EXECUTION_SPACE_HOST);

            auto v = random_vector->data();
            for (ptrdiff_t i = 0; i < this->rows(); i++) {
                v[i] = -0.5 + rand() * 1.0 / RAND_MAX;
            }

            return init(random_vector->data());
        }

        /// With the largest eigenvalue known, instead of an estimate.
        int init_with_max_eigen_value(const T lambda) {
            const ptrdiff_t n         = span_.size(this->rows());
            auto            blas_impl = blas;
            p_                        = Buffer<T>::own(n, blas->allocate(n), [blas_impl](void* ptr) { blas_impl->destroy(ptr); });
            temp_                     = Buffer<T>::own(n, blas->allocate(n), [blas_impl](void* ptr) { blas_impl->destroy(ptr); });
            eig_max                   = std::isfinite(lambda) && lambda > 0 ? lambda : T(0);
            return eig_max > 0 ? SFEM_SUCCESS : SFEM_FAILURE;
        }

        /// SFEM_FAILURE, with apply failing until an init succeeds, when the estimate is not finite
        /// (every rank's: its norms are summed over the ranks).
        int init(const T* const guess_eigenvector) {
            // The products' vectors: a distributed operator's allocation, zero beyond the rows.
            const ptrdiff_t n           = span_.size(this->rows());
            T*              eigenvector = blas->allocate(n);
            T*              work        = blas->allocate(n);
            blas->zeros(n, eigenvector);
            blas->zeros(n, work);
            blas->copy(this->rows(), guess_eigenvector, eigenvector);

            eig_max = max_eigen_value(eigenvector, work);

            auto blas_impl = blas;
            p_             = Buffer<T>::own(n, work, [blas_impl](void* ptr) { blas_impl->destroy(ptr); });
            temp_          = Buffer<T>::own(n, eigenvector, [blas_impl](void* ptr) { blas_impl->destroy(ptr); });
            if (!std::isfinite(eig_max)) {
                if (span_.root()) fprintf(stderr, "Chebyshev3: the power method's estimate is not finite\n");
                eig_max = 0;
                return SFEM_FAILURE;
            }
            return SFEM_SUCCESS;
        }

        int apply(const T* const b, T* const x) override {
            SFEM_TRACE_SCOPE("Chebyshev3::apply");
            if (!good() || !(eig_max > 0)) return SFEM_FAILURE;
            if (team_capable()) return team_region_apply<T>(*this, b, x);
            BlasExec<T> e(*blas, n_dofs, span_.allocation, span_.ranks());
            run(e, *op_, preconditioner_op.get(), b, x, p_->data(), temp_->data(), is_initial_guess_zero);
            return 0;
        }

        void                  set_n_dofs(const ptrdiff_t n) override { this->n_dofs = n; }
        void                  set_max_it(const int it) override { max_it = it; }
        inline std::ptrdiff_t rows() const override { return n_dofs; }
        inline std::ptrdiff_t cols() const override { return n_dofs; }

    private:
        std::shared_ptr<Operator<T>>     op_;
        std::shared_ptr<TeamOperator<T>> team_op_;
        std::shared_ptr<TeamOperator<T>> team_preconditioner_;
        SolveSpan<T>                     span_;
        // The executor's sums (Chebyshev takes none; TeamExec is built over them).
        mutable std::vector<T> team_sums_;

        // p <- beta p - rhs + Ax; x <- x - alpha p: the BLAS's three calls or, in a region, one pass
        // over the thread's entries.
        static void update(BlasExec<T>& e, const T alpha, const T beta, const T* const rhs, const T* const Ax, T* const p, T* const x) {
            auto& blas = e.blas();
            blas.axpby(e.size(), T(-1), rhs, beta, p);
            blas.axpy(e.size(), T(1), Ax, p);
            blas.axpy(e.size(), -alpha, p, x);
        }

        static void update(TeamExec<T>& e, const T alpha, const T beta, const T* const rhs, const T* const Ax, T* const p, T* const x) {
            const Team& team = e.team();
            for (ptrdiff_t i = team.begin; i < team.end; i++) {
                const T pi = beta * p[i] - rhs[i] + Ax[i];
                p[i]       = pi;
                x[i] -= alpha * pi;
            }
        }

        // x <- x - alpha p
        static void step_x(BlasExec<T>& e, const T alpha, const T* const p, T* const x) { e.blas().axpy(e.size(), -alpha, p, x); }
        static void step_x(TeamExec<T>& e, const T alpha, const T* const p, T* const x) { e.axpby(-alpha, p, T(1), x); }

        /// The iterations, written once for their executor (sfem_SolverExec.hpp); x zero on entry
        /// with zero_guess, M null without a preconditioner.
        template <class E, class Op>
        void run(E& e, Op& A, Op* const M, const T* const rhs, T* const x, T* const p, T* const temp, const bool zero_guess) const {
            if (max_it <= 0) {
                if (e.leader()) iterations_ = 0;
                return;
            }

            const T eig_max  = this->eig_max * scale_eig_max;
            const T eig_min  = scale_eig_min * eig_max;
            const T eig_avg  = (eig_min + eig_max) / 2;
            const T eig_diff = (eig_min - eig_max) / 2;

            T alpha = T(1) / eig_avg;
            T beta  = 0;
            T dea   = 0;

            if constexpr (std::is_same_v<E, BlasExec<T>>) {
                if (preconditioned_residual) {
                    preconditioned_residual(rhs, zero_guess ? nullptr : x, 0, p);
                    step_x(e, alpha, p, x);
                    for (int it = 1; it < max_it; it++) {
                        dea   = eig_diff * alpha;
                        beta  = (it == 1 ? T(0.5) : T(0.25)) * dea * dea;
                        alpha = T(1) / (eig_avg - (beta / alpha));
                        preconditioned_residual(rhs, x, beta, p);
                        step_x(e, alpha, p, x);
                    }
                    iterations_ = max_it;
                    return;
                }
                ptrdiff_t         n_blocks  = 0;
                int               bytes     = 0;
                const auto        shiftable = block_step ? dynamic_cast<const ShiftableOperator<T>*>(M) : nullptr;
                const void* const blocks    = shiftable ? shiftable->device_blocks3(n_blocks, bytes) : nullptr;
                if (blocks && n_blocks * 3 == e.size()) {
                    if (!zero_guess) e.apply(A, x, temp, apply_overwrites_output);
                    block_step(n_blocks, blocks, bytes, alpha, 0, rhs, zero_guess ? nullptr : temp, p, x);
                    for (int it = 1; it < max_it; it++) {
                        dea   = eig_diff * alpha;
                        beta  = (it == 1 ? T(0.5) : T(0.25)) * dea * dea;
                        alpha = T(1) / (eig_avg - (beta / alpha));
                        e.apply(A, x, temp, apply_overwrites_output);
                        block_step(n_blocks, blocks, bytes, alpha, beta, rhs, temp, p, x);
                    }
                    iterations_ = max_it;
                    return;
                }
            }

            // Iteration 0: p = A x - rhs (or p = -rhs if x==0), then x -= alpha p
            if (M) {
                if (zero_guess) {
                    e.scale_into(T(-1), rhs, temp);
                } else {
                    e.apply(A, x, temp, apply_overwrites_output);
                    e.axpby(T(-1), rhs, T(1), temp);
                }
                e.apply(*M, temp, p, false);
            } else if (zero_guess) {
                e.scale_into(T(-1), rhs, p);
            } else {
                e.apply(A, x, p, apply_overwrites_output);
                e.axpby(T(-1), rhs, T(1), p);
            }
            e.barrier();  // every thread has read x and temp
            step_x(e, alpha, p, x);

            int it = 1;
            for (; it < max_it; it++) {
                // Iteration 1, then i >= 2: the SpMV first (independent of p), then the update.
                dea   = eig_diff * alpha;
                beta  = (it == 1 ? T(0.5) : T(0.25)) * dea * dea;
                alpha = T(1) / (eig_avg - (beta / alpha));
                e.apply(A, x, temp, apply_overwrites_output);
                if (M) {
                    e.axpby(T(-1), rhs, T(1), temp);
                    e.axpby(T(0), temp, beta, p);
                    e.apply(*M, temp, p, true);
                    e.barrier();
                    step_x(e, alpha, p, x);
                } else {
                    e.barrier();
                    update(e, alpha, beta, rhs, temp, p, x);
                }
            }
            if (e.leader()) iterations_ = it;
        }
    };

    template <typename T>
    std::shared_ptr<Chebyshev3<T>> h_cheb3(const std::shared_ptr<Operator<T>>& op) {
        auto ret    = std::make_shared<Chebyshev3<T>>();
        ret->n_dofs = op->rows();
        ret->set_op(op);
        ret->default_init();
        return ret;
    }
    template <typename T>
    std::shared_ptr<Chebyshev3<T>> create_cheb3(const std::shared_ptr<Operator<T>> &op, const ExecutionSpace es) {
        return Chebyshev3<T>::create(op, es);
    }

}  // namespace sfem

#endif  // SFEM_CHEB3_HPP
