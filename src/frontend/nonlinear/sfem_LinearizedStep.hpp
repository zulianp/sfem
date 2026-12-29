#ifndef SFEM_LINEARIZED_STEP_HPP
#define SFEM_LINEARIZED_STEP_HPP

#include <memory>

#include "sfem_Merit.hpp"
#include "sfem_NonlinearSolver.hpp"
#include "sfem_base.hpp"

namespace sfem {
    class MemoryLedger;

    /// What a step says about an iterate: the stationarity `value` the tolerance applies to, its
    /// scale `reference`, and whether the iterate is `admissible` (a constraint met to its own
    /// tolerance, `infeasibility` how far it is from that).
    struct StepMeasure {
        real_t value{0};
        real_t reference{0};
        bool   admissible{true};
        real_t infeasibility{0};
    };

    /// The linearised problem inside a Newton iteration, and what decides that the iteration is
    /// done. Without constraints it is a Krylov solve of the tangent; a constrained back-end (an
    /// obstacle, a penalty, a multigrid that bounds its corrections) solves its constrained
    /// counterpart and measures convergence on its optimality conditions.
    class LinearizedStep {
    public:
        virtual ~LinearizedStep() = default;

        virtual const char *name() const = 0;

        /// Once per step, before its first iterate.
        virtual int begin_step(const StepContext &) { return SFEM_SUCCESS; }

        /// The measure at x, whose residual is r (the constrained rows zero).
        virtual StepMeasure measure(const real_t *const x, const real_t *const r) = 0;

        /// What Newton goes on to with the measure: once per step, before its first linearisation.
        virtual void set_tolerance(const real_t) {}

        /// Build the linearisation at x.
        virtual int linearize(const real_t *const x, const real_t *const r) = 0;

        /// dx arrives zero but on the constrained dofs, where it holds the increment the correction
        /// must make there (nonzero only in the solve set_carries_increment announces), and keeps it.
        /// The correction dx at x: K dx = -r, or the constrained problem it stands for. Returns
        /// SFEM_SUCCESS when the inner solver met its tolerance; a solve stopped by its cap
        /// returns SFEM_FAILURE with its last iterate in dx, for the line search to judge.
        virtual int solve(const real_t *const x, const real_t *const r, real_t *const dx) = 0;

        /// On around the solve of the correction that carries a prescribed boundary increment
        /// (the first of a step whose prescribed values moved), off for Newton's iterations: Newton
        /// takes that correction whole, with no line search to judge it and no iteration to repeat.
        /// The same on every rank.
        virtual void set_carries_increment(const bool /*on*/) {}

        /// The update Newton is about to take, x + alpha dx, after its line search. A step with a
        /// region of its own (a trust region about its linearisation point) moves x to where the
        /// update leaves it (or onto its boundary, if x is outside already) and returns true: Newton
        /// ends with BOUNDED. False leaves x as it is, and Newton takes the update. The same on
        /// every rank.
        virtual bool bound(const real_t *const /*dx*/, const real_t /*alpha*/, real_t *const /*x*/) { return false; }

        /// A merit of its own, or null for the function's (energy or residual).
        virtual std::shared_ptr<Merit> merit() { return nullptr; }

        /// Once per step, after its solution is accepted.
        virtual int end_step(const real_t *const) { return SFEM_SUCCESS; }

        /// Whether `set_tangent_projection` can make the linearisation positive semidefinite.
        virtual bool tangent_projection_supported() const { return false; }

        /// The linearisations that follow on the tangent projected to positive semidefinite per
        /// quadrature point (Function::set_tangent_projection), or on the tangent itself.
        virtual void set_tangent_projection(const bool /*on*/) {}

        /// What it keeps between steps: its tangent and its solver's vectors (MemoryLedger).
        virtual void account(MemoryLedger & /*ledger*/) const {}

        /// What it carries from one step to the next and reads again (a reference stiffness, an
        /// estimate's vector) into a checkpoint and back. A step that does not say fails: one that
        /// carries nothing says so.
        virtual int write_state(Checkpoint &) const {
            fprintf(stderr, "%s: this step cannot save its state in a checkpoint\n", name());
            return SFEM_FAILURE;
        }
        virtual int read_state(const Checkpoint &) {
            fprintf(stderr, "%s: this step cannot read its state from a checkpoint\n", name());
            return SFEM_FAILURE;
        }

        /// Inner iterations of the last `solve`.
        virtual int iterations() const = 0;

        /// Whether the last `solve` stopped on a direction of non-positive curvature: the
        /// linearisation is indefinite at the iterate.
        virtual bool met_negative_curvature() const { return false; }

        /// Whether the last `solve` followed the nonlinear problem itself, dx leading to its solution or
        /// to an iterate of less merit: Newton takes it whole, with no line search.
        virtual bool solved_nonlinear() const { return false; }

        /// Whether the last `solve` was repeated with the obstacle's curvature projected, and the
        /// largest fraction of its diagonal the tangent was shifted by (0: none).
        virtual bool   projected_curvature() const { return false; }
        virtual real_t diagonal_shift() const { return 0; }

        /// Whether a converged solve of a linear function lands on its solution: true when the
        /// linearisation is the function's own, false for a constraint the step linearises (an
        /// obstacle's gap), whose iterate Newton must measure like any other.
        virtual bool solves_linear_function_exactly() const { return true; }
    };

}  // namespace sfem

#endif  // SFEM_LINEARIZED_STEP_HPP
