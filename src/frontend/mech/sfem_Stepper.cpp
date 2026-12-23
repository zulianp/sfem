#include "sfem_Stepper.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include "sfem_Checkpoint.hpp"
#include "sfem_Function.hpp"
#include "sfem_blas_factory.hpp"

namespace sfem {

    class Stepper::Impl {
    public:
        struct Release {
            std::shared_ptr<Constraint> constraint;
            real_t                      t{0};
            bool                        released{false};
        };

        std::shared_ptr<Function>                       f;
        std::shared_ptr<NonlinearSolver>                solver;
        StepperOptions                                  options;
        std::shared_ptr<TimeScheme>                     scheme;
        std::vector<std::shared_ptr<HistoryDependent>>  histories;
        std::vector<std::function<int(const real_t)>>   time_dependent;
        std::vector<std::function<int(const StepContext &)>> step_starts;
        std::vector<Release>                            releases;
        std::vector<std::shared_ptr<StepObserver>>      observers;
        Predictor                                       predictor;
        std::vector<std::pair<std::string, ErrorEstimate>> estimates;

        /// The run's position: the time and count of the last committed step, the grid interval
        /// it is in, the last step's length (0: dt).
        real_t t{0};
        int    step{0};
        int    grid{0};
        real_t last_dt{0};
        /// grow_after: the steps are dt / 2^level; `streak` steps accepted in a row at it.
        int    level{0};
        int    streak{0};
        /// adaptive: the next sub-step's length (0: dt).
        real_t proposal{0};
        bool   restarted{false};

        /// Every observer, whatever another returned: an observer can gather from every rank. Its
        /// outcome is decided by all ranks together, so all stop or none: a failure, else a stop
        /// for a restart.
        template <typename Call>
        int notify(Call &&call) {
            int outcome[2] = {0, 0};  // failed, stopped
            for (auto &o : observers) {
                const int rc = call(*o);
                outcome[0] |= rc != SFEM_SUCCESS && rc != SFEM_STOPPED_FOR_RESTART;
                outcome[1] |= rc == SFEM_STOPPED_FOR_RESTART;
            }
            auto comm = f->space()->mesh()->comm();
            if (comm->size() > 1) comm->max(outcome, 2, smesh::TypeToEnum<int>::value());
            return outcome[0] ? SFEM_FAILURE : (outcome[1] ? SFEM_STOPPED_FOR_RESTART : SFEM_SUCCESS);
        }

        /// An outcome every rank reaches at the same point of the run (`ok` on this rank), taken
        /// over the ranks with one max: a failure all ranks share is returned, as on one rank (a
        /// load profile that cannot be read at t); one the ranks do not share stops the job, for
        /// what the run returns must be every rank's.
        int agree(const bool ok, const char *const what) const {
            auto comm   = f->space()->mesh()->comm();
            bool failed = !ok;
            if (comm->size() > 1) {
                // Whether some rank failed and whether some rank did not, in one message.
                int some[2] = {!ok, ok};
                comm->max(some, 2, smesh::TypeToEnum<int>::value());
                if (some[0] && some[1]) SFEM_ERROR("Stepper: rank %d%s: %s\n", comm->rank(), ok ? " (another rank failed)" : "", what);
                failed = some[0];
            }
            if (!failed) return SFEM_SUCCESS;
            // Every rank's: rank 0 says why.
            if (comm->rank() == 0) fprintf(stderr, "Stepper: %s\n", what);
            return SFEM_FAILURE;
        }

        /// Moves the conditions to `t`; releases a constraint once t reaches its time, and takes
        /// the release back if a shorter attempt ends before it.
        int set_time(const real_t t, const real_t tol) {
            for (auto &r : releases) {
                const bool due = t >= r.t - tol;
                if (due && !r.released) {
                    f->remove_constraint(r.constraint);
                    r.released = true;
                } else if (!due && r.released) {
                    f->add_constraint(r.constraint);
                    r.released = false;
                }
            }
            for (auto &set : time_dependent) {
                if (set(t) != SFEM_SUCCESS) return SFEM_FAILURE;
            }
            return SFEM_SUCCESS;
        }
    };

    Stepper::Stepper(const std::shared_ptr<Function>        &f,
                     const std::shared_ptr<NonlinearSolver> &solver,
                     const StepperOptions                   &options)
        : impl_(std::make_unique<Impl>()) {
        impl_->f       = f;
        impl_->solver  = solver;
        impl_->options = options;
    }

    Stepper::~Stepper() = default;

    void Stepper::set_time_scheme(const std::shared_ptr<TimeScheme> &scheme) { impl_->scheme = scheme; }
    void Stepper::add_history(const std::shared_ptr<HistoryDependent> &history) { impl_->histories.push_back(history); }
    void Stepper::add_step_start(const std::function<int(const StepContext &)> &start) { impl_->step_starts.push_back(start); }
    void Stepper::add_time_dependent(const std::function<int(const real_t)> &set_time) {
        impl_->time_dependent.push_back(set_time);
    }
    void Stepper::add_release(const std::shared_ptr<Constraint> &constraint, const real_t t) {
        impl_->releases.push_back({constraint, t, false});
    }
    void Stepper::add_observer(const std::shared_ptr<StepObserver> &observer) { impl_->observers.push_back(observer); }
    void Stepper::set_predictor(const Predictor &predictor) { impl_->predictor = predictor; }
    void Stepper::add_error_estimate(const std::string &name, const ErrorEstimate &estimate) { impl_->estimates.emplace_back(name, estimate); }

    const StepperOptions &Stepper::options() const { return impl_->options; }

    real_t Stepper::t() const { return impl_->restarted || impl_->step > 0 ? impl_->t : impl_->options.t0; }
    int    Stepper::step() const { return impl_->step; }

    int Stepper::write_state(Checkpoint &c) const {
        auto &impl = *impl_;
        if (c.put_numbers("stepper",
                          {{"t", (double)t()},
                           {"step", (double)impl.step},
                           {"grid", (double)impl.grid},
                           {"last_dt", (double)impl.last_dt},
                           {"level", (double)impl.level},
                           {"streak", (double)impl.streak},
                           {"proposal", (double)impl.proposal},
                           {"t0", (double)impl.options.t0},
                           {"dt", (double)impl.options.dt}})) {
            return SFEM_FAILURE;
        }
        for (auto &o : impl.observers) {
            if (o->write_state(c) != SFEM_SUCCESS) return SFEM_FAILURE;
        }
        return SFEM_SUCCESS;
    }

    int Stepper::read_state(const Checkpoint &c) {
        auto                         &impl = *impl_;
        std::map<std::string, double> numbers;
        double                        t = 0, step = 0, grid = 0, last_dt = 0, level = 0, streak = 0, t0 = 0, dt = 0;
        if (c.get_numbers("stepper", numbers) || checkpoint_number(numbers, "t", &t) || checkpoint_number(numbers, "step", &step) ||
            checkpoint_number(numbers, "grid", &grid) || checkpoint_number(numbers, "last_dt", &last_dt) ||
            checkpoint_number(numbers, "level", &level) || checkpoint_number(numbers, "streak", &streak) ||
            checkpoint_number(numbers, "t0", &t0) || checkpoint_number(numbers, "dt", &dt)) {
            return SFEM_FAILURE;
        }
        // The grid t0 + k dt goes on: the same start and step length.
        if ((real_t)t0 != impl.options.t0 || (real_t)dt != impl.options.dt) {
            fprintf(stderr, "Stepper: the checkpoint's grid is t0 = %g, dt = %g; this run's t0 = %g, dt = %g\n", t0, dt,
                    (double)impl.options.t0, (double)impl.options.dt);
            return SFEM_FAILURE;
        }
        impl.t         = (real_t)t;
        impl.step      = (int)step;
        impl.grid      = (int)grid;
        impl.last_dt   = (real_t)last_dt;
        impl.level     = (int)level;
        impl.streak    = (int)streak;
        double proposal = 0;  // optional: checkpoints before adaptive steps have none
        impl.proposal  = checkpoint_number(numbers, "proposal", &proposal) ? 0 : (real_t)proposal;
        impl.restarted = true;
        for (auto &o : impl.observers) {
            if (o->read_state(c) != SFEM_SUCCESS) return SFEM_FAILURE;
        }
        return SFEM_SUCCESS;
    }

    int Stepper::run(real_t *const x) {
        SFEM_TRACE_SCOPE("Stepper::run");

        auto           &impl  = *impl_;
        auto           &f     = impl.f;
        const auto      opts  = impl.options;
        const ptrdiff_t ndofs = f->space()->n_dofs();
        auto            blas  = sfem::blas<real_t>(f->execution_space());
        auto            x_n   = create_buffer<real_t>(ndofs, f->execution_space());

        const real_t t_end = opts.t0 + opts.steps * opts.dt;
        const real_t tol   = real_t(1e-10) * opts.dt;
        // A step ending this close to its interval's end ends on it. Step lengths that are
        // remainders (target - t) carry rounding, and growth by max_growth doubles it on every
        // remainder-and-grow cycle: after ~100 cycles a step falls short of the grid by ~1e-12 s and
        // the next would be that sliver, which Newton cannot take (LDP24T, 2026-11-20).
        const real_t snap  = real_t(1e-6) * opts.dt;

        // From the start, or from where a checkpoint left the run (read_state).
        if (!impl.restarted) {
            impl.t       = opts.t0;
            impl.step    = 0;
            impl.grid    = 0;
            impl.last_dt = opts.dt;
            impl.level   = 0;
            impl.streak  = 0;
            impl.proposal = 0;
        }
        real_t &t    = impl.t;
        int    &step = impl.step;
        // The grid: interval k ends at t0 + k dt exactly, rather than at a sum that has gathered
        // rounding. After a cut the rest of the interval is split into equal steps, each at most
        // max_growth times the last (and at most dt): the last one ends on the grid, no remainder is
        // left over, and the run is back on full steps as soon as the growth bound allows.
        int    &grid    = impl.grid;
        real_t &last_dt = impl.last_dt;
        bool    on_grid = true;
        // grow_after: the level's length, the rest of the interval if that is shorter.
        const bool adaptive = opts.adaptive;
        const bool levels   = opts.grow_after > 0 && !adaptive;
        real_t    &proposal = impl.proposal;
        int       &level    = impl.level;
        int       &streak   = impl.streak;
        auto       at_level = [&](const real_t rest) { return std::min(std::ldexp(opts.dt, -level), rest); };

        StepRecord record;
        record.t      = t;
        record.step   = step;
        record.x         = x;
        record.scheme    = impl.scheme;
        record.restarted = impl.restarted;

        // x is the initial state as given: the solver of the first step carries it onto the
        // prescribed values (NewtonSolver's first iteration), rather than setting them here.
        if (impl.agree(impl.set_time(t, tol) == SFEM_SUCCESS, "the conditions could not be set to the start") != SFEM_SUCCESS) {
            return SFEM_FAILURE;
        }
        blas->copy(ndofs, x, x_n->data());
        if (impl.notify([&](StepObserver &o) { return o.initial(record); }) != SFEM_SUCCESS) return SFEM_FAILURE;

        while (t < t_end - tol) {
            const real_t target  = opts.t0 + (grid + 1) * opts.dt;
            const real_t allowed = std::min(opts.dt, opts.max_growth * last_dt);
            const real_t rest    = target - t;
            real_t       dt      = levels ? at_level(rest) : rest / std::max(real_t(1), std::ceil(rest / allowed - real_t(1e-6)));
            if (adaptive) {
                // Equal sub-steps of at most the proposal to the interval's end
                const real_t want = proposal > 0 ? std::min(proposal, allowed) : allowed;
                dt                = rest / std::max(real_t(1), std::ceil(rest / want - real_t(1e-6)));
            }
            int          cuts    = 0;
            int          rejected = 0;
            real_t       grow     = INFINITY;  // adaptive: the accepted sub-step's next-length factor

            NonlinearReport report;
            int             attempts = 0;
            // The step, solved again while an observer asks for it (StepObserver::resolve).
            for (;;) {
                for (;;) {
                    const real_t t_new = t + dt >= target - snap ? target : t + dt;
                    if (impl.agree(impl.set_time(t_new, tol) == SFEM_SUCCESS, "the conditions could not be moved to the step's end") !=
                        SFEM_SUCCESS) {
                        return SFEM_FAILURE;
                    }
                    if (impl.scheme) impl.scheme->begin_step(t, dt);
                    for (auto &h : impl.histories) h->begin_step(t_new, dt, x_n->data());

                    const StepContext context{t, dt, impl.scheme};
                    for (auto &start : impl.step_starts) {
                        if (impl.agree(start(context) == SFEM_SUCCESS, "the step could not be opened") != SFEM_SUCCESS) return SFEM_FAILURE;
                    }

                    // The predictor's or the scheme's start, and the last state if the start cannot be
                    // evaluated: right after an impact the predicted start can invert elements the
                    // last state does not.
                    const bool predicted = impl.scheme != nullptr || impl.predictor;
                    if (impl.predictor) {
                        if (impl.agree(impl.predictor(context, x_n->data(), x) == SFEM_SUCCESS, "the predictor failed") != SFEM_SUCCESS) {
                            return SFEM_FAILURE;
                        }
                    } else if (predicted) {
                        impl.scheme->start(x);
                    } else {
                        blas->copy(ndofs, x_n->data(), x);
                    }
                    report = impl.solver->solve(context, x);
                    attempts++;

                    if (predicted && report.status == NonlinearReport::Status::NON_FINITE && report.iterations == 0) {
                        blas->copy(ndofs, x_n->data(), x);
                        report = impl.solver->solve(context, x);
                        attempts++;
                    }

                    if (report.accepted() && adaptive && !impl.estimates.empty()) {
                        // The worst estimate decides: rejected above 1 (unless at dt_min), else the next length
                        real_t      worst = 0, factor = INFINITY;
                        const char *which = "";
                        for (auto &[name, estimate] : impl.estimates) {
                            const ErrorRatio e = estimate(context, x_n->data(), x);
                            const real_t     r = std::isfinite(e.ratio) ? e.ratio : real_t(1e30);
                            const real_t     g = opts.safety * std::pow(std::max(r, real_t(1e-30)), -1 / e.order);
                            if (r > worst) worst = r, which = name.c_str();
                            factor = std::min(factor, g);
                        }
                        auto comm = f->space()->mesh()->comm();
                        if (comm->size() > 1) {
                            real_t m[2] = {worst, -factor};
                            comm->max(m, 2, smesh::TypeToEnum<real_t>::value());
                            worst = m[0], factor = -m[1];
                        }
                        const bool at_floor = dt <= opts.dt_min * (1 + real_t(1e-6));
                        if (worst > 1 && !at_floor) {
                            const real_t shorter = std::max(opts.dt_min, dt * std::max(opts.max_shrink, std::min(factor, real_t(0.9))));
                            if (comm->rank() == 0)
                                printf("Stepper: step at t = %g rejected, dt %.4g -> %.4g (%s error ratio %.3g)\n", (double)t, (double)dt, (double)shorter, which,
                                       (double)worst);
                            rejected++;
                            dt = shorter;
                            continue;
                        }
                        grow = std::min(opts.max_grow, std::max(opts.max_shrink, factor));
                    }
                    if (report.accepted()) break;

                    record.step     = step + 1;
                    record.t        = t_new;
                    record.dt       = dt;
                    record.report   = report;
                    record.attempts = attempts;
                    impl.notify([&](StepObserver &o) { return o.failed(record); });

                    if (levels) {
                        // The level persists: the steps after this one keep it until they grow.
                        streak = 0;
                        if (level == opts.max_cutbacks) {
                            blas->copy(ndofs, x_n->data(), x);
                            return SFEM_FAILURE;
                        }
                        level++;
                        dt = at_level(rest);
                        continue;
                    }
                    if (cuts == opts.max_cutbacks) {
                        blas->copy(ndofs, x_n->data(), x);
                        return SFEM_FAILURE;
                    }
                    cuts++;
                    dt /= 2;
                    if (adaptive) dt = std::max(dt, opts.dt_min);
                }
                record.step     = step + 1;
                record.t        = t + dt >= target - snap ? target : t + dt;
                record.dt       = dt;
                record.report   = report;
                record.attempts = attempts;
                record.last     = record.t >= t_end - tol;
                bool again      = false;
                for (auto &o : impl.observers) again = o->resolve(record) || again;
                // Solved again on every rank or on none.
                if (!impl.observers.empty()) {
                    auto comm = f->space()->mesh()->comm();
                    if (comm->size() > 1) again = comm->max(int(again)) != 0;
                }
                if (!again) break;
                // A solve asked for again is not a failed attempt: the step's attempts count from
                // the last one.
                attempts = 0;
            }

            on_grid = t + dt >= target - snap;
            t       = on_grid ? target : t + dt;
            grid += on_grid;
            last_dt = dt;
            step++;
            if (adaptive) {
                // The next length: the estimators' (a failed attempt caps it at this one's)
                proposal = std::isfinite(grow) ? dt * grow : dt;
                if (cuts > 0) proposal = std::min(proposal, dt);
                proposal = std::max(std::min(proposal, opts.dt), opts.dt_min);
                (void)rejected;
            }
            if (levels && ++streak >= opts.grow_after && level > 0) {
                level--;
                streak = 0;
            }

            record.step     = step;
            record.t        = t;
            record.dt       = dt;
            record.report   = report;
            record.attempts = attempts;
            record.last     = t >= t_end - tol;
            if (impl.notify([&](StepObserver &o) { return o.converged(record); }) != SFEM_SUCCESS) return SFEM_FAILURE;

            if (impl.agree(impl.solver->commit(x) == SFEM_SUCCESS, "the solver could not commit the step") != SFEM_SUCCESS) return SFEM_FAILURE;
            for (auto &h : impl.histories) h->advance(x_n->data(), x);
            if (impl.scheme) impl.scheme->advance(x);
            blas->copy(ndofs, x, x_n->data());

            const int committed = impl.notify([&](StepObserver &o) { return o.committed(record); });
            if (committed != SFEM_SUCCESS) return committed;
        }

        return SFEM_SUCCESS;
    }

}  // namespace sfem
