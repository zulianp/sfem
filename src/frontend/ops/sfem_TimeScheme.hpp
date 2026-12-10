#pragma once

#include <iosfwd>
#include <memory>
#include <string>

#include "sfem_ForwardDeclarations.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "sfem_logger.hpp"

namespace sfem {
    class MemoryLedger;

    class Op;

    /// How a time derivative in a material's form is discretised.
    ///
    /// A material written with `gen.dt(u)` names no scheme.  Its kernels take
    /// the derivative as `u_dot = shift * u + z`: one scalar weight on the
    /// unknown and one pre-combined history vector.  Every one-step method the
    /// library needs is that shape -- backward Euler is `shift = 1/dt` with
    /// `z = -u_old/dt`, Newmark is `shift = gamma/(beta*dt)` with `z` built
    /// from the previous velocity and acceleration -- so the material is
    /// compiled once and the scheme arrives here.  PETSc's TS calls the weight
    /// the shift and forms `shift * F_u_dot + F_u` from it; the same Jacobian
    /// falls out of SFEM's differentiation with nothing added, because the
    /// shift is an ordinary scalar coefficient in the form.
    ///
    /// This is an object the material `Op` holds, not an operator beside it.
    /// The reason is the residual-based merit: `Function::value` reduces
    /// `0.5 * ||Function::gradient(x)||^2` whenever any operator reduces
    /// node-wise, so the residual and the merit are two assemblies of the same
    /// quantity.  They agree only if both read the same shift and the same
    /// history.  Handing those to the material through `set_value_in_block` and
    /// `set_field` would make that an ordering convention between operators;
    /// asking one object makes it a property of the object.
    ///
    /// `begin_step` and `advance` exist for the same reason.  The shift and the
    /// history belong to the *step*: they are built from the state at the start
    /// of it and never from the current iterate.  `Function::value_steps`
    /// re-assembles the residual at every trial step length of a line search,
    /// so anything that recomputed them from `x` would move the merit under the
    /// search.  Computing them in `Op::update(x)`, which runs once per Newton
    /// iteration and is handed the iterate, would leave that safety to
    /// convention; a step boundary that is its own call does not.
    ///
    /// A scheme whose method contributes a separable term of its own -- the
    /// inertia of an elastodynamic problem, say -- publishes it through
    /// `inertia_op`, and the operator that holds the scheme contributes it.
    /// It has to reach the residual somehow, because the node-wise merit sees
    /// only what `Function::gradient` assembles; going through the holder is
    /// what makes `f->add_operator(material)` the whole story.  Handing the
    /// term to the caller instead would let it be forgotten, and a forgotten
    /// inertia is worse than a forgotten load: the shift and the history are
    /// still in the residual, so the scheme would be half applied.
    /// While one is alive on the calling thread, an operator's scheme term (its inertia) is left out of
    /// what the operator assembles: the assembled stored tangent (InexactOptions bsr, the SELL format)
    /// holds the material alone, whose rows sum to zero, so its difference form is exact; the inertia
    /// is applied beside it (Op::inexact_apply), fused into the store's pass when it is diagonal.
    class InertiaLeftOut {
    public:
        InertiaLeftOut() { ++depth(); }
        ~InertiaLeftOut() { --depth(); }
        InertiaLeftOut(const InertiaLeftOut &)            = delete;
        InertiaLeftOut &operator=(const InertiaLeftOut &) = delete;
        static bool active() { return depth() > 0; }

    private:
        static int &depth() {
            static thread_local int d = 0;
            return d;
        }
    };

    class TimeScheme {
    public:
        virtual ~TimeScheme() = default;

        /// The weight on the unknown, `d(u_dot)/du`.
        virtual real_t shift() const = 0;

        /// The rest of `u_dot`, everything the history contributes.
        virtual const real_t *history() const = 0;

        /// A coefficient of the method itself, by name -- `dt`, and whatever
        /// else the method defines.  Present so a caller can read what the
        /// scheme is doing without going through the generic `Op` string ABI.
        virtual real_t weight(const char *name) const = 0;

        /// Open a step: build the shift and the history from the state carried
        /// out of the last one.  Everything the solve reads is fixed here.
        virtual void begin_step(real_t t, real_t dt) = 0;

        /// Close a step at the solution `x`: reconstruct whatever derived
        /// states the method carries, then rotate them.
        virtual void advance(const real_t *const x) = 0;

        /// The state it carries between steps (SCHEME).
        virtual void account(MemoryLedger & /*ledger*/) const {}

        /// The state the method carries from one step to the next, into the folder `dir` (which
        /// must exist) and back: a run restarted from it takes the next step as this one would
        /// (Playground::write_state, a restart). Unsupported by default.
        virtual int write_state(const std::string & /*dir*/) const { return SFEM_FAILURE; }
        virtual int read_state(const std::string & /*dir*/) { return SFEM_FAILURE; }

        /// The same state into a stream of the caller's and back (sfem_StateFiles), for a caller
        /// that keeps it inside a file of its own: a checkpoint that is one file, written aside and
        /// renamed, instead of a folder beside it. Unsupported by default.
        virtual int write_state(std::ostream & /*out*/) const { return SFEM_FAILURE; }
        virtual int read_state(std::istream & /*in*/) { return SFEM_FAILURE; }

        /// The derived states this method implies at an arbitrary `x`, without
        /// advancing the step.
        ///
        /// This is how a caller gets a velocity or an acceleration to export,
        /// and it is on this interface rather than on the concrete schemes so
        /// that the diagnostic follows whichever scheme was selected.  A driver
        /// that spells the reconstruction itself is writing a second copy of
        /// the method, and the two drift: `hyperelasticity_bdf2` exported
        /// `(v - v_n)/dt` while the inertia in its own residual used the BDF2
        /// acceleration `9/(4 dt^2) * (u - u_hat)`, so the field labelled
        /// "acceleration" disagreed with the operator by O(dt) -- 8 percent by
        /// the eighth step of a cantilever.  Nothing fed it back, so no
        /// trajectory was wrong, but anyone reading the output was reading a
        /// different quantity from the one being solved.
        ///
        /// `velocity` is required and is exactly `shift * x + history`, the
        /// derivative the material's kernels read.  `acceleration` may be null,
        /// and must be null for a scheme whose method defines none: a
        /// first-order method has no second derivative to report, and
        /// `has_acceleration` says which is which.
        virtual void reconstruct(const real_t *const x,
                                 real_t *const       velocity,
                                 real_t *const       acceleration) const = 0;

        /// Where Newton starts the step `begin_step` opened: the method's
        /// predictor, or the state carried out of the last step.
        virtual void start(real_t *const x) const = 0;

        /// The derived states carried out of the last `advance`, the ones the
        /// next step is built from -- for a method that modifies them on the
        /// way out, not what `reconstruct` gives at the solution.  Valid until
        /// the next `begin_step`.  `acceleration` may be null, and must be for
        /// a method without one.
        virtual void carried_state(real_t *const velocity, real_t *const acceleration) const = 0;

        /// Set the state carried into the next step: the solution `u` and its
        /// velocity (`acceleration` may be null) -- an initial condition, or a
        /// restart from a solution saved without `write_state`.  A multistep
        /// method has no older solutions then and starts again as on its first
        /// step.  Unsupported by default.
        virtual int set_carried_state(const real_t *const /*u*/,
                                      const real_t *const /*velocity*/,
                                      const real_t *const /*acceleration*/) {
            return SFEM_FAILURE;
        }

        /// The history as a linear multistep combination, for a method whose
        /// history is one: `history() = sum_k multistep_coefficient(k) *
        /// multistep_state(k)` over `k < multistep_terms()`, the states being
        /// the solutions of past steps.  Valid from `begin_step` to `advance`.
        ///
        /// A material whose rate is that of a nonlinear function g of the
        /// unknown -- a strain rate dC/dt with C = F^T F, which a variational
        /// viscosity needs to stay a potential -- discretises it as
        /// `shift * g(u) + sum_k multistep_coefficient(k) * g(multistep_state(k))`,
        /// the same method applied to g.  The pre-combined `history()` cannot
        /// give that, because g does not commute with the combination.
        ///
        /// 0 terms (the default) for a method whose history is not of this
        /// form: Newmark carries a velocity and an acceleration, not past
        /// solutions.
        virtual int           multistep_terms() const { return 0; }
        virtual real_t        multistep_coefficient(const int /*k*/) const { return 0; }
        virtual const real_t *multistep_state(const int /*k*/) const { return nullptr; }

        /// Whether `reconstruct` can fill an acceleration.  True exactly when
        /// the method carries a separable second-derivative term, which is the
        /// same condition as `inertia_op` being non-null.
        virtual bool has_acceleration() const { return false; }

        /// The separable term this method contributes to the residual, if it
        /// has one.  Called by the operator holding the scheme, not by the
        /// caller.
        virtual std::shared_ptr<Op> inertia_op() const { return nullptr; }

        /// Register the operator that holds this scheme.
        ///
        /// A scheme is sized for a whole function space, so one serves every
        /// time-dependent material on it -- but the separable term reaches the
        /// residual through the holder, and two holders would add it twice.
        /// That is silently wrong rather than loudly wrong, so it is refused
        /// here instead.
        void claim(const void *const holder) {
            if (holder_ && holder_ != holder) {
                SFEM_ERROR(
                        "a TimeScheme contributes its own term through the operator holding it, "
                        "so it can be held by one operator only\n");
            }
            holder_ = holder;
        }

        void release(const void *const holder) {
            if (holder_ == holder) {
                holder_ = nullptr;
            }
        }

    private:
        const void *holder_{nullptr};
    };

    /// An `Op` whose form carries a time derivative, and can therefore be
    /// handed the scheme that discretises it.
    ///
    /// Separate from `Op` on purpose.  Most operators have no time derivative,
    /// and a method on the base class that almost nothing can honour is the
    /// string-keyed ABI again with a compiler-checked name on it.  Separate
    /// from the generated class too, so a caller attaches a scheme without
    /// naming the material: `dynamic_pointer_cast<TimeSteppable>` both asks
    /// whether this operator has a rate and yields the way to set it.
    class TimeSteppable {
    public:
        virtual ~TimeSteppable() = default;

        virtual void set_time_scheme(const std::shared_ptr<TimeScheme> &scheme) = 0;
    };

}  // namespace sfem
