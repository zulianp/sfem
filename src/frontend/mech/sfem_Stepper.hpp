#ifndef SFEM_STEPPER_HPP
#define SFEM_STEPPER_HPP

#include <functional>
#include <limits>
#include <memory>
#include <string>

#include "sfem_HistoryDependent.hpp"
#include "sfem_NonlinearSolver.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

namespace sfem {

    class Function;
    class Constraint;
    class Checkpoint;

    struct StepperOptions {
        real_t t0{0};
        real_t dt{1};
        /// Steps of length dt from t0; step k ends at t0 + k dt.
        int steps{1};
        /// How often a failed step is retried with half its length. The rest of its interval follows
        /// in equal steps (of at most max_growth times the last), so the run reaches t0 + k dt as it
        /// would have.
        int max_cutbacks{0};
        /// After a shortened step each step is at most this many times the last one's length, up
        /// to dt: a multistep scheme stays stable only for a bounded ratio (BDF2, 1 + sqrt(2)).
        real_t max_growth{std::numeric_limits<real_t>::infinity()};
        /// > 0: steps of dt / 2^level, the level kept from step to step. A failed step raises it
        /// (at most max_cutbacks), and grow_after steps in a row accepted at a level lower it by
        /// one; the step that would pass the grid ends on it. A run that cannot get past a hard
        /// stretch takes it at the level it needed, rather than halving each interval anew and
        /// growing back within it (contact: a run of impacts). max_growth does not apply: the
        /// lengths at most double.
        int grow_after{0};
        /// Accuracy control (in place of grow_after): every interval of dt is crossed in sub-steps
        /// whose lengths the error estimators choose (Stepper::add_error_estimate). A converged
        /// sub-step whose largest error ratio is above 1 is solved again, shorter (not below dt_min);
        /// an accepted one sets the next length, dt (1 / ratio)^(1 / order) times the safety factor,
        /// within [max_shrink, max_grow] times this one and at most dt. The rest of the interval
        /// is split into equal sub-steps, the last one ending on the grid. Failures halve as without.
        bool   adaptive{false};
        real_t dt_min{0};
        real_t safety{real_t(0.9)};
        real_t max_shrink{real_t(0.2)};
        real_t max_grow{2};
    };

    /// An error estimate of a converged step from x_n to x: the error over its tolerance (`ratio`,
    /// accepted at most 1) and how it scales with the step's length (ratio ~ dt^order).
    struct ErrorRatio {
        real_t ratio{0};
        real_t order{1};
    };

    /// A step as an observer sees it.
    struct StepRecord {
        int                         step{0};
        real_t                      t{0};
        real_t                      dt{0};
        const real_t               *x{nullptr};
        NonlinearReport             report;
        int                         attempts{0};
        /// The step that ends the run.
        bool                        last{false};
        /// The run goes on from a checkpoint (Stepper::read_state): `initial` sees its state, which
        /// the run that wrote it already reported.
        bool                        restarted{false};
        std::shared_ptr<TimeScheme> scheme;
    };

    class StepObserver {
    public:
        virtual ~StepObserver() = default;
        /// The initial state, before the first step.
        virtual int initial(const StepRecord &) { return SFEM_SUCCESS; }
        /// A step's solution, before it is committed: the residual and the scheme are still
        /// the step's.
        virtual int converged(const StepRecord &) { return SFEM_SUCCESS; }
        /// After the step is committed and the scheme has carried its state out of it.
        /// SFEM_STOPPED_FOR_RESTART (sfem_Checkpoint.hpp) ends the run there, with that status: a
        /// checkpoint was written and the run is to be continued from it.
        virtual int committed(const StepRecord &) { return SFEM_SUCCESS; }
        /// A step that could not be solved, after its last attempt.
        virtual int failed(const StepRecord &) { return SFEM_SUCCESS; }
        /// A step's solution, before `converged`: true solves the same step again (its length,
        /// from the same start), with what the observer changed in between. A partitioned coupling
        /// iterates the step with it (ldp_fsi's coupling iterations: the fluid's drag on the solid,
        /// recomputed from the velocity the solid just reached).
        virtual bool resolve(const StepRecord &) { return false; }
        /// What it carries over a restart (a counter, the length of a file it appends to) into a
        /// checkpoint and back (Stepper::write_state). Read before `initial` of the restarted run.
        virtual int write_state(Checkpoint &) const { return SFEM_SUCCESS; }
        virtual int read_state(const Checkpoint &) { return SFEM_SUCCESS; }
    };

    /// The one place the step sequence of a time-dependent elasticity problem is written:
    ///
    ///   1. the time-dependent conditions move to the step's end, scheduled releases happen;
    ///   2. the time scheme and the history-dependent materials open the step;
    ///   3. the nonlinear solve starts from the scheme's start, or from the last state;
    ///      the solver carries its constrained values onto the prescribed ones;
    ///   4. the solution is committed: the solver, the histories, the scheme;
    ///
    /// with the observers around it. A failed step is solved again from the last state, then with
    /// half its length up to `max_cutbacks` times; the rest of its interval follows in equal steps
    /// of at most max_growth times the last, the last one ending at t0 + k dt.
    class Stepper {
    public:
        Stepper(const std::shared_ptr<Function>        &f,
                const std::shared_ptr<NonlinearSolver> &solver,
                const StepperOptions                   &options);
        ~Stepper();

        /// The scheme the material holds (TimeSteppable::set_time_scheme); none without inertia.
        void set_time_scheme(const std::shared_ptr<TimeScheme> &scheme);
        void add_history(const std::shared_ptr<HistoryDependent> &history);
        /// Called at every step attempt once the scheme and the histories opened it, before the
        /// predictor: what the step reads from the scheme (a material's multistep strain rate).
        void add_step_start(const std::function<int(const StepContext &)> &start);
        /// Called with the end time of every step attempt: Dirichlet and Neumann `set_time`.
        void add_time_dependent(const std::function<int(const real_t)> &set_time);
        /// The constraint is removed from the function at the first step ending at or after t.
        void add_release(const std::shared_ptr<Constraint> &constraint, const real_t t);
        void add_observer(const std::shared_ptr<StepObserver> &observer);

        /// The start of each step's solve, x from the last state x_n, in place of the scheme's start
        /// (time.predictor). Called after the conditions moved to the step's end; a start that
        /// cannot be evaluated is followed, as the scheme's, by a solve from x_n.
        using Predictor = std::function<int(const StepContext &context, const real_t *const x_n, real_t *const x)>;
        void set_predictor(const Predictor &predictor);

        /// With options.adaptive: an estimate of each converged step (StepperOptions::adaptive).
        using ErrorEstimate = std::function<ErrorRatio(const StepContext &context, const real_t *const x_n, const real_t *const x)>;
        void add_error_estimate(const std::string &name, const ErrorEstimate &estimate);

        /// Runs every step from the state in x, which it leaves at the last solution.
        /// SFEM_FAILURE when a step could not be solved, SFEM_STOPPED_FOR_RESTART when an observer
        /// stopped the run after a checkpoint.
        int run(real_t *const x);

        /// Where the run is: the time and the count of the last committed step (t0 and 0 before the
        /// first).
        real_t t() const;
        int    step() const;

        /// The position in the run (time, step count, the grid interval, the last step's length,
        /// grow_after's level and run of accepted steps)
        /// into a checkpoint and back: a run that reads it goes on from there, on the grid of
        /// t0 + k dt, as the run that wrote it would have.
        int write_state(Checkpoint &checkpoint) const;
        int read_state(const Checkpoint &checkpoint);

        const StepperOptions &options() const;

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_STEPPER_HPP
