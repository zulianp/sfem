#ifndef SFEM_MULTIGRID_HPP
#define SFEM_MULTIGRID_HPP

#include <algorithm>
#include <math.h>
#include <cassert>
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
#include "sfem_ParallelOperator.hpp"
#include "sfem_SolverExec.hpp"
#include "sfem_aliases.hpp"

#include "sfem_BLAS_openmp.hpp"
#include "sfem_precision.hpp"
#include "sfem_tpl_blas.hpp"

// https://en.wikipedia.org/wiki/Conjugate_gradient_method
namespace sfem {

    /// level 0 is the finest
    ///
    /// A cycle is written once for its executors (sfem_SolverExec.hpp), one per level: on the host,
    /// where every level's operator, smoother and transfers have a team form, the whole apply runs
    /// in one region, each level's rows split among its threads (TeamExec); otherwise, and on the
    /// device, vector by vector through the BLAS (BlasExec).
    template <typename T>
    class Multigrid final : public Operator<T>, public TeamOperator<T> {
    public:
        /// Empty, for the execution space es: levels are added after.
        static std::shared_ptr<Multigrid<T>> create(const ExecutionSpace es);
        std::shared_ptr<BLAS<T>> blas_;
        bool        verbose{true};
        bool        debug{false};

        // The value is the cycle index, the coarse-level visits per pass: V 1, W 2 (a larger index is valid). K: each
        // level between the finest and the coarsest is solved by two steps of flexible CG with the cycle from it down as
        // the preconditioner (Notay and Vassilevski, Recursive Krylov-based multigrid cycles, 2008): for coarse spaces
        // whose V-cycle weakens with every level. Its matrices must be symmetric positive semidefinite.
        enum class CycleType : int { V = 1, W = 2, K = -1 };

        enum CycleReturnCode { CYCLE_CONTINUE = 0, CYCLE_CONVERGED = 1, CYCLE_FAILURE = 2 };

        class Memory {
        public:
            SharedBuffer<T> rhs;
            SharedBuffer<T> solution;
            SharedBuffer<T> work;
            SharedBuffer<T> diag;
            SharedBuffer<T>  step, step_image;  // of a K-cycle: the second step, and the operator times the first
            SharedBuffer<T>  sums;              // of KrylovSteps
            inline ptrdiff_t size() const { return solution->size(); }
            ~Memory() {}
        };


        ExecutionContext execution_context() const override { return blas_ ? blas_->context() : ExecutionContext(EXECUTION_SPACE_INVALID); }

        /// SFEM_SUCCESS where a cycle saw the residual below atol, or below rtol times that of the x it
        /// started from, or where no tolerance is set (both 0: max_it cycles were asked for) and the
        /// residuals stayed finite. The residual is tested in each cycle, before its coarse correction,
        /// and not after the last one. With a tolerance it ends where STALLED cycles do not get a hundredth below
        /// the STALLED before them; the first may raise the residual, which on thin domains they do.
        int apply(const T* const rhs, T* const x) override {
            SFEM_TRACE_SCOPE("Multigrid::apply");

            ensure_init();
            if (team_capable()) return team_region_apply<T>(*this, rhs, x);

            BlasLevels levels{*this};
            run(levels, rhs, x);
            return status_;
        }

        /// x += the correction of the coarser levels for the residual r of the finest: a cycle without the finest level's
        /// smoothing and without a product with its operator. For smoothing of another kind around it. Fails with one level.
        int correct(const T* const r, T* const x) {
            SFEM_TRACE_SCOPE("Multigrid::correct");
            ensure_init();
            if (n_levels() < 2) return SFEM_FAILURE;
            if (!team_capable()) {
                BlasLevels levels{*this};
                auto       lv = levels.make(finest_level());
                RunState   s;
                return coarse_correction(levels, lv.e, finest_level(), r, x, s) == CYCLE_FAILURE ? SFEM_FAILURE : SFEM_SUCCESS;
            }
            if (prepare() != SFEM_SUCCESS) return SFEM_FAILURE;
            int status = SFEM_SUCCESS;
#pragma omp parallel
            {
                const Team            team = this->team();
                TeamLevels            levels{*this, team.tid, team.threads};
                auto                  lv = levels.make(finest_level());
                RunState              s;
                const CycleReturnCode ret = coarse_correction(levels, lv.e, finest_level(), r, x, s);
                if (lv.e.leader() && ret == CYCLE_FAILURE) status = SFEM_FAILURE;
            }
            return status;
        }

        /// The lines of a K-cycle around its products (krylov_cycle) with the scalars left on the device, which the host waits
        /// for otherwise. On one rank.
        struct KrylovSteps {
            ptrdiff_t n_sums{0};  // the entries of `sums`, which `first` leaves for `second`
            /// b -= (x.b / x.Ax) Ax, or nothing unless x.Ax > 0.
            std::function<void(const ptrdiff_t n, const T* const x, const T* const Ax, T* const b, T* const sums)> first;
            /// Then x = the two steps along x and d, or nothing.
            std::function<void(const ptrdiff_t n,
                               const T* const  d,
                               const T* const  Ax,
                               const T* const  Ad,
                               const T* const  b,
                               T* const        x,
                               T* const        sums)>
                    second;
        };
        KrylovSteps krylov_steps;

        /// The cycles of the last apply.
        int iterations() const { return iterations_; }

        // As a team operator (a preconditioner in a region): the finest level's rows.
        Team team() const override { return team_operator(operator_[finest_level()])->team(); }
        bool team_capable() const override {
            if (this->execution_space() != EXECUTION_SPACE_HOST || n_levels() == 0) return false;
            for (int l = 0; l < n_levels(); l++) {
                if (!capable(operator_[l]) || !capable(smoother_[l])) return false;
                if (l != coarsest_level() && !capable(restriction_[l])) return false;
                if (l != finest_level() && !capable(prolongation_[l])) return false;
            }
            return true;
        }
        int prepare() override {
            ensure_init();
            const int n = n_levels();
            team_operators_.assign(n, nullptr);
            team_smoothers_.assign(n, nullptr);
            team_restrictions_.assign(n, nullptr);
            team_prolongations_.assign(n, nullptr);
            team_sums_.resize(n);
            int failed = -1;
            for (int l = 0; l < n; l++) {
                team_operators_[l] = team_operator(operator_[l]);
                team_smoothers_[l] = team_operator(smoother_[l]);
                if (l != coarsest_level()) team_restrictions_[l] = team_operator(restriction_[l]);
                if (l != finest_level()) team_prolongations_[l] = team_operator(prolongation_[l]);
                // Every level's every part, whatever another gave (a prepare may gather over the
                // ranks); a failed one stops the job once all are done.
                for (auto op : {team_operators_[l], team_smoothers_[l], team_restrictions_[l], team_prolongations_[l]}) {
                    if (op && op->prepare() != SFEM_SUCCESS && failed < 0) failed = l;
                }
                team_reduction_buffer(team_sums_[l], level_owned_[l]);
            }
            if (failed >= 0) SFEM_ERROR("Multigrid: a team part of level %d failed its checks\n", failed);
            return SFEM_SUCCESS;
        }
        // A run changes what it reports (iterations), the team leader's to write.
        void team_apply(const Team& team, const T* const rhs, T* const x) const override {
            TeamLevels levels{*this, team.tid, team.threads};
            const_cast<Multigrid*>(this)->run(levels, rhs, x);
        }
        int team_status() const override { return status_; }
        bool is_linear() const override { return cycle_type_ != CycleType::K; }

        void clear() {
            prolongation_.clear();
            restriction_.clear();
            smoother_.clear();
        }

        void set_cycle_type(const CycleType val) { cycle_type_ = val; }

        inline int n_levels() const { return smoother_.size(); }

        inline std::ptrdiff_t rows() const override { return operator_[finest_level()]->rows(); }
        inline std::ptrdiff_t cols() const override { return operator_[finest_level()]->cols(); }

        // Fine level prolongation has to be null
        // Coarse level restriction has to be null
        inline void add_level(const std::shared_ptr<Operator<T>>& op,
                              const std::shared_ptr<Operator<T>>& smoother_or_solver,
                              const std::shared_ptr<Operator<T>>& prolongation,
                              const std::shared_ptr<Operator<T>>& restriction) {
            operator_.push_back(op);
            smoother_.push_back(smoother_or_solver);
            prolongation_.push_back(prolongation);
            restriction_.push_back(restriction);
        }

        /// Another operator and smoother (or solver) for a level, of the same rows; its vectors stay.
        void set_level(const int                           l,
                       const std::shared_ptr<Operator<T>>& op,
                       const std::shared_ptr<Operator<T>>& smoother_or_solver) {
            operator_[l] = op;
            smoother_[l] = smoother_or_solver;
        }

        void default_init() {
            blas() = OpenMPBLAS<T>::create();
        }

        inline std::shared_ptr<BLAS<T>>& blas() { return blas_; }

        void set_max_it(const int val) { max_it_ = val; }

        void set_atol(const T val) { atol_ = val; }

        /// Relative to the residual of the x apply is called with: one operator application more.
        void set_rtol(const T val) { rtol_ = val; }

        // The caller promises that x is zero when apply is called, as it is for a
        // preconditioner inside a Krylov method. Coarse levels need no promise: the cycle
        // zeroes their solution before descending.
        void set_initial_guess_zero(const bool val) { initial_guess_zero_ = val; }

        std::vector<std::shared_ptr<Operator<T>>>& operators() { return operator_; }
        std::vector<std::shared_ptr<Operator<T>>>& restrictions() { return restriction_; }
        std::vector<std::shared_ptr<Operator<T>>>  smoothers() { return smoother_; }


    private:
        std::vector<std::shared_ptr<Operator<T>>> operator_;
        std::vector<std::shared_ptr<Operator<T>>> smoother_;

        std::vector<std::shared_ptr<Operator<T>>> prolongation_;
        std::vector<std::shared_ptr<Operator<T>>> restriction_;

        // Internals: each level's vectors (the finest level's rhs and solution are the caller's),
        // and what a solve on its operator spans (owned rows, allocation, ranks).
        std::vector<std::shared_ptr<Memory>> memory_;
        std::vector<std::ptrdiff_t>          level_owned_;
        std::vector<std::ptrdiff_t>          level_alloc_;
        std::vector<SolveSpan<T>>            level_span_;

        // The levels in team form and their sums (prepare).
        std::vector<std::shared_ptr<TeamOperator<T>>> team_operators_;
        std::vector<std::shared_ptr<TeamOperator<T>>> team_smoothers_;
        std::vector<std::shared_ptr<TeamOperator<T>>> team_restrictions_;
        std::vector<std::shared_ptr<TeamOperator<T>>> team_prolongations_;
        mutable std::vector<std::vector<T>>           team_sums_;

        int       max_it_{10};
        int       iterations_{0};
        int       status_{SFEM_FAILURE};
        CycleType cycle_type_{CycleType::V};
        T         atol_{by_precision<T>(1e-10, 1e-5)};
        T         rtol_{0};
        bool      initial_guess_zero_{false};

        static std::shared_ptr<TeamOperator<T>> team_operator(const std::shared_ptr<Operator<T>>& op) {
            return std::dynamic_pointer_cast<TeamOperator<T>>(op);
        }
        static bool capable(const std::shared_ptr<Operator<T>>& op) {
            auto t = team_operator(op);
            return t && t->team_capable();
        }

        // Tell a smoother whether its solution is zero on entry. Only a MatrixFreeLinearSolver
        // can use the hint; any other operator is applied unchanged.
        static void hint_zero_guess(const std::shared_ptr<Operator<T>>& smoother, const bool zero) {
            if (auto s = std::dynamic_pointer_cast<MatrixFreeLinearSolver<T>>(smoother)) s->set_initial_guess_zero(zero);
        }

        // The finest level's residual norms of a run, for its report.
        struct RunState {
            int it{0};
            T   norm0{1};
            T   previous{1};
            T   target{0};    // the tolerance
            T   lowest{0};    // of the present STALLED cycles
            T   lowest_before{0};  // of those before them
        };
        static constexpr int STALLED = 10;

        // A level's executor over the threads of the region: the level's rows split among the same
        // threads (thread 0 takes none under MPI), its sums over the ranks.
        struct TeamLevel {
            Team                team;
            TeamReduction<T, 1> sums;
            TeamExec<T>         e;

            TeamLevel(const Multigrid& mg, const int l, const int tid, const int threads)
                : team(Team::of(mg.level_owned_[l], tid, threads, mg.level_span_[l].comm != nullptr)),
                  sums(mg.team_sums_[l].data(), team_chunk_count(mg.level_owned_[l]), mg.level_span_[l].ranks()),
                  e(team, sums) {}
            TeamLevel(const TeamLevel&) = delete;
        };

        struct TeamLevels {
            const Multigrid& mg;
            int              tid, threads;

            TeamLevel         make(const int l) const { return TeamLevel(mg, l, tid, threads); }
            TeamOperator<T>&  op(const int l) const { return *mg.team_operators_[l]; }
            TeamOperator<T>&  restriction(const int l) const { return *mg.team_restrictions_[l]; }
            TeamOperator<T>&  prolongation(const int l) const { return *mg.team_prolongations_[l]; }

            void smooth(TeamExec<T>& e, const int l, const T* const b, T* const x, const bool zero_guess) const {
                auto& s = *mg.team_smoothers_[l];
                if (!s.input_in_share()) e.barrier();
                s.team_solve(e.team(), b, x, zero_guess);
            }
            int solve_coarse(TeamExec<T>& e, const int l, const T* const b, T* const x) const {
                auto& s = *mg.team_smoothers_[l];
                if (!s.input_in_share()) e.barrier();
                s.team_apply(e.team(), b, x);
                e.barrier();  // the leader writes the status
                return s.team_status();
            }
            // Under MPI a restriction adds into its output's ghost and aura entries before it sends
            // them to their owners: they start from zero (the leader's, before the product's barrier).
            void zero_ghosts(TeamExec<T>& e, const int l, T* const y) const {
                if (!e.leader()) return;
                for (std::ptrdiff_t i = mg.level_owned_[l]; i < mg.level_alloc_[l]; i++) y[i] = 0;
            }
        };

        // A level's executor through the BLAS: its owned rows, its allocation zeroed before a product.
        struct BlasLevel {
            BlasExec<T> e;

            BlasLevel(Multigrid& mg, const int l)
                : e(*mg.blas(), mg.level_owned_[l], mg.level_alloc_[l], mg.level_span_[l].ranks()) {}
            BlasLevel(const BlasLevel&) = delete;
        };

        struct BlasLevels {
            Multigrid& mg;

            BlasLevel     make(const int l) const { return BlasLevel(mg, l); }
            Operator<T>&  op(const int l) const { return *mg.operator_[l]; }
            Operator<T>&  restriction(const int l) const { return *mg.restriction_[l]; }
            Operator<T>&  prolongation(const int l) const { return *mg.prolongation_[l]; }

            void smooth(BlasExec<T>&, const int l, const T* const b, T* const x, const bool zero_guess) const {
                hint_zero_guess(mg.smoother_[l], zero_guess);
                mg.smoother_[l]->apply(b, x);
                hint_zero_guess(mg.smoother_[l], false);
            }
            int  solve_coarse(BlasExec<T>&, const int l, const T* const b, T* const x) const { return mg.smoother_[l]->apply(b, x); }
            void zero_ghosts(BlasExec<T>&, const int, T* const) const {}
        };

        inline int finest_level() const { return 0; }

        inline int coarsest_level() const { return n_levels() - 1; }

        inline int coarser_level(int level) const { return level + 1; }

        inline int finer_level(int level) const { return level - 1; }

        void ensure_init() {
            if (memory_.empty()) {
                init();
            }
        }

        bool verbose_rank0() const { return level_span_.empty() || level_span_[finest_level()].root(); }

        int init() {
            assert(prolongation_.size() == restriction_.size());
            assert(operator_.size() == smoother_.size());

            memory_.clear();
            memory_.resize(this->n_levels());
            level_owned_.resize(this->n_levels());
            level_alloc_.resize(this->n_levels());
            level_span_.resize(this->n_levels());

            for (int l = 0; l < n_levels(); l++) {
                // Distributed (more than one rank): the operator's owned rows and its allocation.
                level_span_[l]  = SolveSpan<T>::of(*operator_[l]);
                level_owned_[l] = level_span_[l].comm ? operator_[l]->rows() : smoother_[l]->rows();
                level_alloc_[l] = level_span_[l].comm ? level_span_[l].allocation : smoother_[l]->rows();

                memory_[l] = std::make_shared<Memory>();

                auto blas_impl = this->blas();
                auto own       = [&](const ptrdiff_t n) {
                    return Buffer<T>::own(n, blas_impl->allocate(n), [blas_impl](void* ptr) { blas_impl->destroy(ptr); });
                };
                if (l != finest_level()) {
                    memory_[l]->solution = own(level_alloc_[l]);
                    memory_[l]->rhs      = own(level_alloc_[l]);
                }
                memory_[l]->work = own(level_alloc_[l]);
                if (cycle_type_ == CycleType::K && l != finest_level() && l != coarsest_level()) {
                    memory_[l]->step       = own(level_alloc_[l]);
                    memory_[l]->step_image = own(level_alloc_[l]);
                    if (krylov_steps.first) memory_[l]->sums = own(krylov_steps.n_sums);
                }
            }

            return 0;
        }

        /// The cycles, written once for their executors.
        template <class Levels>
        void run(Levels& levels, const T* const b, T* const x) {
            RunState        s;
            int             it  = 0;
            CycleReturnCode ret = CYCLE_CONTINUE;
            s.target            = atol_;
            if (rtol_ > 0) {
                auto  lv   = levels.make(finest_level());
                T*    work = memory_[finest_level()]->work->data();
                lv.e.apply(levels.op(finest_level()), x, work, false);
                lv.e.axpby(1, b, -1, work);
                s.target = std::max(atol_, rtol_ * norm2(lv.e, work));
            }
            for (; it < max_it_; it++) {
                s.it = it;
                ret  = cycle(levels, finest_level(), b, x, s);
                if (ret != CYCLE_CONTINUE) break;
            }
            auto lv = levels.make(finest_level());
            if (lv.e.leader()) {
                iterations_ = it;
                status_     = ret == CYCLE_CONVERGED || (ret == CYCLE_CONTINUE && !(atol_ > 0) && !(rtol_ > 0)) ? SFEM_SUCCESS : SFEM_FAILURE;
            }
        }

        template <class E>
        T norm2(E& e, const T* const v) {
            return std::sqrt(e.dot(v, v));
        }

        // Two steps of flexible CG for x, zero at the start; b becomes the residual of the first.
        template <class Levels, class E>
        void krylov_cycle(Levels& levels, E& e, const int level, T* const b, T* const x, RunState& s) {
            T* const Ax = memory_[level]->step_image->data();
            T* const d  = memory_[level]->step->data();
            T* const Ad = memory_[level]->work->data();
            cycle(levels, level, b, x, s);
            e.apply(levels.op(level), x, Ax, false);
            if constexpr (std::is_same_v<Levels, BlasLevels>) {
                if (krylov_steps.first && memory_[level]->sums && !level_span_[level].comm) {
                    T* const sums = memory_[level]->sums->data();
                    krylov_steps.first(level_owned_[level], x, Ax, b, sums);
                    e.zeros(d);
                    cycle(levels, level, b, d, s);
                    e.apply(levels.op(level), d, Ad, false);
                    krylov_steps.second(level_owned_[level], d, Ax, Ad, b, x, sums);
                    return;
                }
            }
            const T *const of_x[2] = {x, x}, *const by_x[2] = {Ax, b};
            T xs[2];
            e.dots(2, of_x, by_x, xs);
            const T xAx = xs[0], xb = xs[1];
            if (!(xAx > 0)) return;  // zero, or along a negative curvature: the cycle's own
            const T first = xb / xAx;
            e.axpby(-first, Ax, 1, b);
            e.zeros(d);
            cycle(levels, level, b, d, s);
            e.apply(levels.op(level), d, Ad, false);
            const T *const of_d[3] = {d, d, d}, *const by_d[3] = {Ax, Ad, b};
            T ds[3];
            e.dots(3, of_d, by_d, ds);
            const T dAx = ds[0], dAd = ds[1], db = ds[2];
            const T left   = dAd - dAx * dAx / xAx;
            const T second = left > 0 ? db / left : T(0);
            e.axpby(second, d, first - second * dAx / xAx, x);
        }

        /// x += the correction of the levels coarser than `level` for its residual r, which may be its work vector.
        template <class Levels, class E>
        CycleReturnCode coarse_correction(Levels& levels, E& e, const int level, const T* const r, T* const x, RunState& s) {
            const int coarse   = coarser_level(level);
            auto      lc       = levels.make(coarse);
            auto&     ec       = lc.e;
            T* const  b_coarse = memory_[coarse]->rhs->data();
            T* const  x_coarse = memory_[coarse]->solution->data();
            T* const  work     = memory_[level]->work->data();

            // Restriction
            levels.zero_ghosts(ec, coarse, b_coarse);
            ec.apply(levels.restriction(level), r, b_coarse, false);
            ec.zeros(x_coarse);

            CycleReturnCode ret = CYCLE_CONTINUE;
            if (cycle_type_ == CycleType::K && coarse != coarsest_level()) {
                krylov_cycle(levels, ec, coarse, b_coarse, x_coarse, s);
            } else {
                ret = cycle(levels, coarse, b_coarse, x_coarse, s);
            }

            if (debug) {
                const T c = norm2(ec, x_coarse);
                if (e.leader()) printf("|| c_H || = %g\n", (double)c);
            }

            if (debug) {
                e.apply(levels.prolongation(coarse), x_coarse, work, false);
                const T c = norm2(e, work);
                if (e.leader()) printf("|| c_h || = %g\n", (double)c);
            }

            // Prolongation of the coarse space correction
            e.add(levels.prolongation(coarse), x_coarse, x, work);
            return ret;
        }

        template <class Levels>
        CycleReturnCode cycle(Levels& levels, const int level, const T* const b, T* const x, RunState& s) {
            auto  lv   = levels.make(level);
            auto& e    = lv.e;
            T*    work = memory_[level]->work->data();
            const bool say = verbose && e.leader() && verbose_rank0();

            if (coarsest_level() == level) {
                e.zeros(x);
                if (levels.solve_coarse(e, level, b, x) != SFEM_SUCCESS) return CYCLE_FAILURE;
                if (debug) {
                    e.apply(levels.op(level), x, work, false);
                    e.axpby(1, b, -1, work);
                    const T r = norm2(e, work);
                    if (e.leader()) printf("|| r_H || = %g\n", (double)r);
                }
                // One level: its solver's solution is the solution.
                return level == finest_level() ? CYCLE_CONVERGED : CYCLE_CONTINUE;
            }

            const int visits = cycle_type_ == CycleType::K ? 1 : static_cast<int>(cycle_type_);
            for (int k = 0; k < visits; k++) {
                // Pre-smoothing starts from zero on a coarse level's first pass (the parent
                // zeroed it) and on the finest level's first pass of the first cycle when the
                // caller said so; nowhere else. Post-smoothing always starts from the corrected,
                // non-zero solution.
                const bool zero_guess = k == 0 && (level != finest_level() || (initial_guess_zero_ && s.it == 0));
                levels.smooth(e, level, b, x, zero_guess);

                {
                    // Compute residual
                    e.residual(levels.op(level), b, x, work, false);

                    if (finest_level() == level) {
                        const T norm_residual = norm2(e, work);

                        if (s.it == 0) {
                            s.norm0    = norm_residual;
                            s.previous = norm_residual;

                            if (say) {
                                printf("Multigrid\n");
                                printf("iter\tabs\t\trel\t\trate\n");
                                printf("%d\t%g\t-\t\t-\n", s.it, (double)(norm_residual));
                            }
                        } else if (say) {
                            printf("%d\t%g\t%g\t%g\n",
                                   s.it,
                                   (double)(norm_residual),
                                   (double)(norm_residual / s.norm0),
                                   (double)(norm_residual / s.previous));

                            fflush(stderr);
                            fflush(stdout);
                        }

                        s.previous = norm_residual;
                        if (norm_residual < s.target || norm_residual == 0) {
                            return CYCLE_CONVERGED;
                        }
                        if (!std::isfinite(norm_residual)) return CYCLE_FAILURE;
                        if (s.target > 0 && k == 0 && s.it > 0) {
                            const int i = (s.it - 1) % STALLED;
                            s.lowest    = i == 0 ? norm_residual : std::min(s.lowest, norm_residual);
                            if (i == STALLED - 1) {
                                if (s.it > STALLED && !(s.lowest < T(0.99) * s.lowest_before)) {
                                    if (e.leader() && verbose_rank0()) {
                                        fprintf(stderr,
                                                "Multigrid: stalled after %d cycles at the residual %g, the tolerance is %g\n",
                                                s.it,
                                                (double)norm_residual,
                                                (double)s.target);
                                    }
                                    return CYCLE_FAILURE;
                                }
                                s.lowest_before = s.lowest;
                            }
                        }
                    }
                }

                // A coarse solve that stopped short of its tolerance is still a correction: the
                // finest level's residual decides.
                coarse_correction(levels, e, level, work, x, s);

                if (debug) {
                    e.apply(levels.op(level), x, work, false);
                    e.axpby(1, b, -1, work);
                    const T r = norm2(e, work);
                    if (e.leader()) printf("|| r_h || = %g\n", (double)r);
                }

                levels.smooth(e, level, b, x, false);
            }

            return CYCLE_CONTINUE;
        }
    };

    template <typename T>
    std::shared_ptr<Multigrid<T>> h_mg() {
        auto mg = std::make_shared<Multigrid<T>>();
        mg->default_init();
        return mg;
    }

    template <typename T>
    std::shared_ptr<Multigrid<T>> create_mg(const ExecutionSpace es) {
        return Multigrid<T>::create(es);
    }

}  // namespace sfem

#endif  // SFEM_MULTIGRID_HPP
