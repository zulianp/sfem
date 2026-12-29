#ifndef SFEM_NONLINEAR_SOLVER_HPP
#define SFEM_NONLINEAR_SOLVER_HPP

#include <cstdio>
#include <memory>

#include "sfem_TimeScheme.hpp"
#include "sfem_base.hpp"

namespace sfem {
    class Checkpoint;

    /// The step a nonlinear solve belongs to: it ends at t + dt. `scheme` is the time scheme the
    /// material holds, or null without inertia.
    struct StepContext {
        real_t                      t{0};
        real_t                      dt{0};
        std::shared_ptr<TimeScheme> scheme;
    };

    struct NonlinearReport {
        enum class Status {
            CONVERGED,
            /// The merit could no longer resolve a decrease (LineSearchResult::Status::AT_RESOLUTION).
            CONVERGED_AT_RESOLUTION,
            /// The iteration cap, not a tolerance, stopped it.
            MAX_IT,
            /// A fixed-iteration scheme (NewtonOptions::fixed_iterations) ran its iterations: its
            /// state is accepted, converged or not.
            ITERATIONS_DONE,
            /// The measure grew past divergence_factor times its first value.
            DIVERGED,
            NON_FINITE,
            LINE_SEARCH_FAILED,
            /// The linearisation or the step's inner solve failed outright.
            STEP_FAILED,
            /// NewtonOptions::stop_after_full_step: the first step taken whole ended the solve (an
            /// outer loop's inexact phase).
            FULL_STEP,
            /// The step's own region bounded the update (LinearizedStep::bound): the iterate is
            /// on its boundary.
            BOUNDED
        };

        Status status{Status::STEP_FAILED};
        int    iterations{0};
        int    linear_iterations{0};
        /// Linearised solves that stopped on their cap rather than their tolerance.
        int    capped_linear_solves{0};
        /// Iterations repeated on the projected tangent (NewtonOptions::tangent_projection: on_failure).
        int    projections{0};
        /// Linearised solves repeated with the obstacle's curvature projected, those that then shifted
        /// the tangent's diagonal, and the largest fraction of it they shifted by.
        int    curvature_projections{0};
        int    shifted_solves{0};
        real_t max_shift{0};
        /// Solves whose reference is the start's residual to first order, r(x) + K(x) increment:
        /// moving the prescribed values alone made the start unevaluable (NewtonSolver).
        int    linearized_references{0};
        real_t reference{0};
        real_t final_measure{0};
        real_t min_alpha{1};

        bool converged() const { return status == Status::CONVERGED || status == Status::CONVERGED_AT_RESOLUTION; }
        /// The step's state stands: converged, or the end of a fixed-iteration scheme.
        bool accepted() const { return converged() || status == Status::ITERATIONS_DONE; }
        /// Ended by a rule an outer loop set (FULL_STEP, BOUNDED): neither converged nor failed, the
        /// outer loop judges the iterate.
        bool stopped_by_rule() const { return status == Status::FULL_STEP || status == Status::BOUNDED; }
    };

    const char *to_string(const NonlinearReport::Status status);

    /// Solves one step's nonlinear problem in place: x arrives with its constrained values and
    /// the starting guess, and leaves with the solution.
    class NonlinearSolver {
    public:
        virtual ~NonlinearSolver()                                                     = default;
        virtual NonlinearReport solve(const StepContext &context, real_t *const x) = 0;

        /// The step's solution x is accepted.
        virtual int commit(const real_t *const x) = 0;

        /// What it carries from one step to the next (its step's state, a control's estimate) into a
        /// checkpoint and back (Playground's checkpoints). A solver that does not say fails.
        virtual int write_state(Checkpoint &) const { return unsupported_state(); }
        virtual int read_state(const Checkpoint &) { return unsupported_state(); }

    protected:
        static int unsupported_state() {
            fprintf(stderr, "this nonlinear solver cannot save its state in a checkpoint\n");
            return SFEM_FAILURE;
        }
    };

}  // namespace sfem

#endif  // SFEM_NONLINEAR_SOLVER_HPP
