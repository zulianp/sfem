#ifndef SFEM_MERIT_HPP
#define SFEM_MERIT_HPP

#include <memory>
#include <string>

#include "sfem_base.hpp"

namespace sfem {

    class Function;

    /// A scalar the Newton step must decrease, evaluated along a direction h from x.
    class Merit {
    public:
        virtual ~Merit() = default;

        virtual const char *name() const = 0;

        /// m(x + steps[i] h) into out[i], assigned; +inf where it cannot be evaluated (an
        /// inverted element, a non-finite value).
        virtual int evaluate(const real_t *const x,
                             const real_t *const h,
                             const int           nsteps,
                             const real_t *const steps,
                             real_t *const       out) = 0;

        /// m(x), given the residual r at x.
        virtual real_t at(const real_t *const x, const real_t *const r) = 0;

        /// dm/ds at s = 0 along h, given the residual r at x and m0 = m(x).
        virtual real_t slope(const real_t *const x, const real_t *const r, const real_t *const h, const real_t m0) = 0;

        /// Whether `slope` is r . h: at any point where the residual is known it is then the merit's slope there.
        virtual bool residual_is_gradient() const { return false; }

        /// For a merit of the residual of a problem that minimises an energy: whether the energy falls along h all the way
        /// to the last trial, x + step h, by its slopes at both ends: down at x, where `slope` was asked for last, and not up
        /// at the trial. Where the energy is not convex along h, as for a body that leaves an unstable place in its seat, the
        /// residual rises on the way down, and no step that decreases it leads on. False for a merit that is the energy.
        virtual bool energy_falls(const real_t *const /*h*/) { return false; }

        /// Whether one call evaluates many steps for about the cost of one, so a line search
        /// asks for its whole schedule at once rather than step by step.
        virtual bool batched() const = 0;

        /// The residual at x + step h, the constrained rows zero, into r when the last trial this
        /// merit evaluated was that step and it computed the residual there; false otherwise.
        /// Saves Newton recomputing what the line search already has.
        virtual bool residual_at(const real_t /*step*/, real_t *const /*r*/) const { return false; }
    };

    /// The sum of the operators' potentials, `Function::energy_merit`. Its slope is r . h. On one rank only.
    std::shared_ptr<Merit> create_energy_merit(const std::shared_ptr<Function> &f);

    /// 1/2 ||R||^2, `Function::residual_merit`. Its slope along a Newton direction, K h = -r,
    /// is -||r||^2. On several ranks over their owned rows.
    std::shared_ptr<Merit> create_residual_merit(const std::shared_ptr<Function> &f);

    /// "energy", "residual", or "auto": the energy where `f` has one, otherwise and on several ranks the residual.
    std::shared_ptr<Merit> create_merit(const std::shared_ptr<Function> &f, const std::string &choice);

}  // namespace sfem

#endif  // SFEM_MERIT_HPP
