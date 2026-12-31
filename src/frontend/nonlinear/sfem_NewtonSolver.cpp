#include "sfem_NewtonSolver.hpp"
#include "sfem_Checkpoint.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "sfem_Function.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_OwnedReductions.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_operator_factory.hpp"

namespace sfem {

    const char *to_string(const NonlinearReport::Status status) {
        switch (status) {
            case NonlinearReport::Status::CONVERGED:
                return "converged";
            case NonlinearReport::Status::CONVERGED_AT_RESOLUTION:
                return "converged_at_resolution";
            case NonlinearReport::Status::MAX_IT:
                return "max_it";
            case NonlinearReport::Status::ITERATIONS_DONE:
                return "iterations_done";
            case NonlinearReport::Status::DIVERGED:
                return "diverged";
            case NonlinearReport::Status::NON_FINITE:
                return "non_finite";
            case NonlinearReport::Status::LINE_SEARCH_FAILED:
                return "line_search_failed";
            case NonlinearReport::Status::STEP_FAILED:
                return "step_failed";
            case NonlinearReport::Status::FULL_STEP:
                return "full_step";
            case NonlinearReport::Status::BOUNDED:
                return "bounded";
        }
        return "unknown";
    }

    class NewtonSolver::Impl {
    public:
        std::shared_ptr<Function>                                 f;
        std::shared_ptr<LinearizedStep>                           step;
        NewtonOptions                                             options;
        std::shared_ptr<BLAS<real_t>>                             blas;
        ptrdiff_t                                                 ndofs{0};
        std::unique_ptr<OwnedReductions>                          reductions;
        SharedBuffer<real_t>                                      r;
        SharedBuffer<real_t>                                      dx;
        SharedBuffer<real_t>                                      moved;
        SharedBuffer<real_t>                                      increment;
        SharedBuffer<real_t>                                      trial;
        std::shared_ptr<Merit>                                    default_merit;
        std::vector<std::function<void(const NewtonIteration &)>> monitors;

        void notify(const NewtonIteration &iteration) const {
            for (auto &m : monitors) m(iteration);
        }

        /// The residual at x, the constrained rows zero, and its measure. With `known` the
        /// residual is already in r.
        int residual(const real_t *const x, StepMeasure &measure, const bool known = false) {
            f->update(x);
            if (!known) {
                blas->zeros(ndofs, r->data());
                if (!reductions->all(f->gradient(x, r->data()) == SFEM_SUCCESS)) return SFEM_FAILURE;
                f->set_value_to_constrained_dofs(0, r->data());
            }
            measure = step->measure(x, r->data());
            return SFEM_SUCCESS;
        }

        /// Whether the step s along dx decreases a merit whose values are too close to tell: by its slope at both
        /// ends, which the residual gives with digits to spare (the approximate Wolfe condition of Hager and Zhang,
        /// "A new conjugate gradient method with guaranteed descent and an efficient line search", SIAM J. Optim.
        /// 16, 2005). Then the residual at x + s dx is in r.
        bool descends(Merit &merit, const real_t *const x, const real_t s, const real_t slope, const real_t c1) {
            if (!merit.residual_is_gradient() || !(slope < 0)) return false;
            if (!trial) trial = create_buffer<real_t>(ndofs, f->execution_space());
            blas->zaxpby(ndofs, 1, x, s, dx->data(), trial->data());
            StepMeasure measure;
            if (residual(trial->data(), measure) == SFEM_SUCCESS && std::isfinite(measure.value) &&
                merit.slope(trial->data(), r->data(), dx->data(), 0) <= (2 * c1 - 1) * slope) {
                return true;
            }
            f->update(x);
            return false;
        }

        /// What the last linearised solve fell back on, into the report's totals.
        void count_fallbacks(NonlinearReport &report) const {
            const real_t shift = step->diagonal_shift();
            report.curvature_projections += step->projected_curvature();
            report.shifted_solves += shift > 0;
            report.max_shift = std::max(report.max_shift, shift);
        }

        std::shared_ptr<Merit> merit() {
            if (auto own = step->merit()) return own;
            if (!default_merit) default_merit = create_merit(f, options.merit);
            return default_merit;
        }
    };

    NewtonSolver::NewtonSolver(const std::shared_ptr<Function>       &f,
                               const std::shared_ptr<LinearizedStep> &step,
                               const NewtonOptions                   &options)
        : impl_(std::make_unique<Impl>()) {
        auto &impl   = *impl_;
        impl.f       = f;
        impl.step    = step;
        impl.options = options;

        const ExecutionSpace es = f->execution_space();
        impl.blas               = blas<real_t>(es);
        impl.ndofs              = f->space()->n_dofs();
        impl.reductions         = std::make_unique<OwnedReductions>(f->space(), es);
        impl.r                  = create_buffer<real_t>(impl.ndofs, es);
        impl.dx                 = create_buffer<real_t>(impl.ndofs, es);
    }

    NewtonSolver::~NewtonSolver() = default;

    void NewtonSolver::add_monitor(const std::function<void(const NewtonIteration &)> &monitor) {
        impl_->monitors.push_back(monitor);
    }

    int NewtonSolver::commit(const real_t *const x) { return impl_->step->end_step(x); }
    int NewtonSolver::write_state(Checkpoint &c) const { return impl_->step->write_state(c); }
    int NewtonSolver::read_state(const Checkpoint &c) { return impl_->step->read_state(c); }

    const NewtonOptions &NewtonSolver::options() const { return impl_->options; }

    void NewtonSolver::account(MemoryLedger &ledger) const {
        auto &impl = *impl_;
        if (impl.step) impl.step->account(ledger);
        for (auto *buffer : {&impl.r, &impl.dx, &impl.moved, &impl.increment, &impl.trial}) ledger.add(MemoryLedger::NEWTON, *buffer);
    }
    NewtonOptions       &NewtonSolver::options() { return impl_->options; }

    NonlinearReport NewtonSolver::solve(const StepContext &context, real_t *const x) {
        SFEM_TRACE_SCOPE("NewtonSolver::solve");

        auto           &impl  = *impl_;
        auto           &opts  = impl.options;
        const ptrdiff_t ndofs = impl.ndofs;
        real_t *const   r     = impl.r->data();
        real_t *const   dx    = impl.dx->data();
        LineSearch      line_search(opts.line_search);

        NonlinearReport report;
        // Every failure below is decided by all ranks together (OwnedReductions::all).
        if (!impl.reductions->all(impl.step->begin_step(context) == SFEM_SUCCESS)) {
            report.status = NonlinearReport::Status::STEP_FAILED;
            return report;
        }
        // Every evaluation reads x over all local elements: its ghost and aura copies from their
        // owners, once; the steps then keep them.
        if (impl.f->space()->synchronize(x, impl.f->execution_space()) != SFEM_SUCCESS) {
            // A gather left unfinished on one rank: its neighbours cannot be told.
            SFEM_ERROR("NewtonSolver: the gather of x did not complete\n");
        }

        std::shared_ptr<Merit> merit;
        if (opts.line_search.enabled) {
            merit = impl.merit();
            if (!merit) {
                report.status = NonlinearReport::Status::STEP_FAILED;
                return report;
            }
        }

        // Every step starts on the tangent the options name.
        bool projected = opts.tangent_projection == TangentProjection::ALWAYS;
        // The tangent itself is taken back after a full step: the first time at once, and then where the
        // residual has fallen to a tenth of `indefinite_at`, its measure where the tangent last failed.
        // At every full step instead Newton can go back and forth between the two without an end.
        bool   taken_back = false, whole = false;
        real_t indefinite_at = 0;
        if (opts.tangent_projection != TangentProjection::NONE) {
            if (!impl.step->tangent_projection_supported()) {
                fprintf(stderr,
                        "NewtonSolver: the %s step cannot project its tangent (an assembled BSR tangent and operators "
                        "that project theirs)\n",
                        impl.step->name());
                report.status = NonlinearReport::Status::STEP_FAILED;
                return report;
            }
            impl.step->set_tangent_projection(projected);
        }

        // A linear function is solved by one full step whose linear solve met its tolerance: its
        // accuracy is the linear solver's, and a second step would only repeat the solve.
        const bool linear = impl.f->is_linear() && impl.step->solves_linear_function_exactly();

        NewtonIteration log;
        // The merits of this step's iterates, the last line_search.nonmonotone of them: the
        // nonmonotone line search measures a step against their largest.
        std::vector<real_t> recent;
        real_t          tol = 0;
        int             count = 0;
        log.x               = x;
        log.residual        = r;

        // The tangent failed at the iterate: the iteration again from there on the projected one.
        auto project = [&]() {
            projected     = true;
            whole         = false;
            indefinite_at = log.measure.value;
            ++report.projections;
            impl.step->set_tangent_projection(true);
        };

        // Newton from x, its constrained values held where they are (the corrections are zero
        // there). `solved`: the step that led to x solved a linear problem.
        auto iterate = [&](bool solved) -> NonlinearReport::Status {
            bool known = false;
            // The iteration is repeated from the same x (project_below_alpha), whose merit the
            // nonmonotone window already holds.
            bool repeated = false;
            // What the residual has to fall below after a step whose decrease the merit could not show, or that
            // changed x by no more than its rounding: such steps can go on for as many iterations as there are.
            real_t unseen = std::numeric_limits<real_t>::infinity();
            for (int it = 0;; ++it) {
                log.iteration = count;

                if (impl.residual(x, log.measure, known) != SFEM_SUCCESS) return NonlinearReport::Status::STEP_FAILED;
                report.final_measure = log.measure.value;
                if (count == 0) {
                    report.reference = log.measure.reference;
                    tol              = std::max(opts.atol, opts.rtol * report.reference);
                    impl.step->set_tolerance(tol);
                }
                log.tolerance = tol;
                impl.notify(log);
                log.discarded = false;

                if (!std::isfinite(log.measure.value)) return NonlinearReport::Status::NON_FINITE;
                if ((log.measure.value <= tol || solved) && log.measure.admissible) return NonlinearReport::Status::CONVERGED;
                if (log.measure.value > opts.divergence_factor * std::max(report.reference, tol)) return NonlinearReport::Status::DIVERGED;
                if (log.measure.value >= unseen && log.measure.admissible && !opts.fixed_iterations) {
                    return NonlinearReport::Status::CONVERGED_AT_RESOLUTION;
                }
                unseen = std::numeric_limits<real_t>::infinity();
                if (it == opts.max_it) return opts.fixed_iterations ? NonlinearReport::Status::ITERATIONS_DONE : NonlinearReport::Status::MAX_IT;

                if (projected && whole && opts.tangent_projection == TangentProjection::ON_FAILURE &&
                    (!taken_back || log.measure.value <= indefinite_at / 10)) {
                    // Back to the tangent itself, whose Newton converges quadratically where it is
                    // positive definite; a failure there is retried projected again.
                    projected  = false;
                    taken_back = true;
                    impl.step->set_tangent_projection(false);
                }
                log.projected = projected;
                {
                    SFEM_TRACE_SCOPE("NewtonSolver::linearize");
                    if (!impl.reductions->all(impl.step->linearize(x, r) == SFEM_SUCCESS)) return NonlinearReport::Status::STEP_FAILED;
                }

                {
                    SFEM_TRACE_SCOPE("NewtonSolver::step");
                    impl.blas->zeros(ndofs, dx);
                    log.linear_capped = !impl.reductions->all(impl.step->solve(x, r, dx) == SFEM_SUCCESS);
                }
                // The solve sets the owned rows; x + s dx keeps every copy consistent from here.
                if (impl.f->space()->synchronize(dx, impl.f->execution_space()) != SFEM_SUCCESS) {
                    SFEM_ERROR("NewtonSolver: the gather of the step did not complete\n");
                }
                log.linear_iterations = impl.step->iterations();
                report.linear_iterations += log.linear_iterations;
                report.capped_linear_solves += log.linear_capped;
                impl.count_fallbacks(report);
                report.iterations = ++count;

                const real_t size = impl.reductions->norm2(dx);
                if (!std::isfinite(size)) return NonlinearReport::Status::STEP_FAILED;
                const bool rounding = size > 0 && size <= 64 * std::numeric_limits<real_t>::epsilon() * impl.reductions->norm2(x);

                // On the last of fixed iterations no iteration is left to repeat on the projected tangent.
                const bool repeats = opts.tangent_projection == TangentProjection::ON_FAILURE && !projected &&
                                     !(opts.fixed_iterations && it + 1 == opts.max_it);
                if (repeats && impl.step->met_negative_curvature()) {
                    // The tangent is indefinite here (CG's curvature is a global sum, the same on
                    // every rank): the iteration again from x on the projected tangent, rather than
                    // along the truncated direction CG returned.
                    project();
                    continue;
                }

                bool       descends = false;
                const bool searched = merit && !impl.step->solved_nonlinear();
                if (searched) {
                    const real_t m0    = merit->at(x, r);
                    const real_t slope = merit->slope(x, r, dx, m0);
                    if (!repeated) {
                        recent.push_back(m0);
                        if ((int)recent.size() > std::max(1, opts.line_search.nonmonotone)) recent.erase(recent.begin());
                    }
                    repeated               = false;
                    const real_t reference = *std::max_element(recent.begin(), recent.end());
                    log.line_search        = line_search.search(*merit, x, dx, m0, slope, reference);
                    if (log.line_search.status == LineSearchResult::Status::NO_DECREASE && rounding && log.measure.admissible) {
                        log.line_search.status = LineSearchResult::Status::AT_RESOLUTION;
                    }
                    if (opts.line_search.enabled && opts.line_search.rule == LineSearchOptions::Rule::ARMIJO &&
                        log.line_search.status != LineSearchResult::Status::NON_FINITE &&
                        std::abs(slope) < line_search.resolution(m0)) {
                        // Below the merit's resolution its rounding picks the step: a short one, or none. The
                        // first step of the schedule, as long as it halves the residual.
                        const real_t s = opts.line_search.steps.front();
                        descends       = log.line_search.alpha != s && impl.descends(*merit, x, s, slope, opts.line_search.c1);
                        if (descends) {
                            log.line_search.status = LineSearchResult::Status::ACCEPTED;
                            log.line_search.alpha  = s;
                            log.line_search.merit  = m0;
                            unseen                 = log.measure.value / 2;
                        } else if (log.line_search.status == LineSearchResult::Status::ACCEPTED) {
                            unseen = log.measure.value;
                        }
                    }
                } else {
                    log.line_search        = LineSearchResult();
                    log.line_search.status = LineSearchResult::Status::ACCEPTED;
                    log.line_search.alpha  = 1;
                }
                if (rounding) unseen = log.measure.value / 2;

                switch (log.line_search.status) {
                    case LineSearchResult::Status::ACCEPTED:
                    case LineSearchResult::Status::DESCENT:
                    case LineSearchResult::Status::BEST_DECREASE:
                    case LineSearchResult::Status::NONMONOTONE:
                        if (repeats && opts.line_search.rule != LineSearchOptions::Rule::DAMPED &&
                            log.line_search.alpha < opts.project_below_alpha) {
                            // A direction the merit decreases along only for a tiny step: the
                            // tangent is indefinite here, as for no decrease at all. The step is
                            // not taken: the next iterate's monitor shows x where it was, the step
                            // discarded. On the last of fixed iterations no iteration is left to
                            // repeat, and the short step is taken. The damped rule shortens a step
                            // without comparing merits, which says nothing about the tangent.
                            project();
                            known                 = false;
                            repeated              = true;
                            log.line_search.alpha = 0;
                            log.discarded         = true;
                            continue;
                        }
                        break;
                    case LineSearchResult::Status::AT_RESOLUTION:
                        return NonlinearReport::Status::CONVERGED_AT_RESOLUTION;
                    case LineSearchResult::Status::NO_DECREASE:
                    case LineSearchResult::Status::NON_FINITE:
                        if (repeats) {
                            // The tangent is indefinite here: the iteration again from x, on the
                            // projected tangent.
                            project();
                            known    = false;
                            repeated = true;
                            continue;
                        }
                        return NonlinearReport::Status::LINE_SEARCH_FAILED;
                }

                report.min_alpha = std::min(report.min_alpha, log.line_search.alpha);
                if (impl.step->bound(dx, log.line_search.alpha, x)) return NonlinearReport::Status::BOUNDED;
                impl.blas->axpy(ndofs, log.line_search.alpha, dx, x);
                whole = log.line_search.alpha == 1;
                if (opts.stop_after_full_step && log.line_search.alpha == 1) return NonlinearReport::Status::FULL_STEP;
                solved = linear && !log.linear_capped && log.line_search.alpha == 1;
                known  = descends || (searched && merit->residual_at(log.line_search.alpha, r));
            }
        };

        // x arrives with its constrained values where the last state left them. Setting them to
        // the prescribed ones alone shears the layer of elements at the boundary, by more than an
        // element when the increment is large against the mesh, so the increment is carried by
        // Newton itself: the tangent at x, a fraction of the increment in the constrained entries
        // of dx and the interior following it, taken whole, then Newton with the boundary held
        // there. A fraction whose solve fails is halved and tried again from the last converged
        // state, at most `increment_halvings` times. The tolerance and the divergence test keep
        // their reference at the state with the boundary set (the start).
        if (!impl.increment) impl.increment = create_buffer<real_t>(ndofs, impl.f->execution_space());
        real_t *const increment = impl.increment->data();
        impl.blas->copy(ndofs, x, increment);
        impl.f->apply_constraints(increment);
        impl.blas->axpy(ndofs, -1, x, increment);
        if (!(impl.reductions->norm2(increment) > 0)) {
            report.status = iterate(false);
            return report;
        }

        if (!impl.moved) impl.moved = create_buffer<real_t>(ndofs, impl.f->execution_space());
        real_t *const start = impl.moved->data();
        impl.blas->copy(ndofs, x, start);
        impl.f->apply_constraints(start);
        if (impl.residual(start, log.measure) != SFEM_SUCCESS) {
            report.status = NonlinearReport::Status::STEP_FAILED;
            return report;
        }
        report.reference = log.measure.reference;
        StepMeasure at_x;
        if (impl.residual(x, at_x) != SFEM_SUCCESS) {
            report.status = NonlinearReport::Status::STEP_FAILED;
            return report;
        }
        if (!std::isfinite(at_x.value)) {
            report.status = NonlinearReport::Status::NON_FINITE;
            return report;
        }
        if (!std::isfinite(report.reference)) {
            // The start cannot be evaluated: the boundary moved alone inverts elements next to it
            // (a large increment against the mesh). Its residual to first order from x stands in,
            // r(x) + K(x) increment on the free rows, the force the increment puts on them. Not
            // x's own residual: x is the last converged state, whose residual is at the solver's
            // resolution and would make every iterate of the step look diverged.
            if (!impl.reductions->all(impl.f->apply(x, increment, r) == SFEM_SUCCESS)) {
                report.status = NonlinearReport::Status::STEP_FAILED;
                return report;
            }
            impl.f->set_value_to_constrained_dofs(0, r);
            log.measure      = impl.step->measure(start, r);
            report.reference = log.measure.reference;
            ++report.linearized_references;
            if (!std::isfinite(report.reference)) {
                report.status = NonlinearReport::Status::NON_FINITE;
                return report;
            }
        }
        tol           = std::max(opts.atol, opts.rtol * report.reference);
        impl.step->set_tolerance(tol);
        log.x         = start;
        log.tolerance = tol;
        impl.notify(log);
        log.x = x;
        count = 1;

        // From here `start` is the last converged state; the fractions are powers of two, so
        // their sum reaches 1 exactly.
        impl.blas->copy(ndofs, x, start);
        real_t done = 0, fraction = 1;
        for (int halvings = 0;;) {
            const real_t s = std::min(fraction, 1 - done);

            if (impl.residual(x, at_x) != SFEM_SUCCESS) {
                report.status = NonlinearReport::Status::STEP_FAILED;
                return report;
            }
            {
                SFEM_TRACE_SCOPE("NewtonSolver::linearize");
                if (!impl.reductions->all(impl.step->linearize(x, r) == SFEM_SUCCESS)) {
                    report.status = NonlinearReport::Status::STEP_FAILED;
                    return report;
                }
            }
            {
                SFEM_TRACE_SCOPE("NewtonSolver::step");
                impl.blas->zaxpby(ndofs, s, increment, 0, increment, dx);
                impl.step->set_carries_increment(true);
                log.linear_capped = !impl.reductions->all(impl.step->solve(x, r, dx) == SFEM_SUCCESS);
                impl.step->set_carries_increment(false);
            }
            if (impl.f->space()->synchronize(dx, impl.f->execution_space()) != SFEM_SUCCESS) {
                SFEM_ERROR("NewtonSolver: the gather of the step did not complete\n");
            }
            log.linear_iterations = impl.step->iterations();
            report.linear_iterations += log.linear_iterations;
            report.capped_linear_solves += log.linear_capped;
            impl.count_fallbacks(report);
            report.iterations = count;
            if (!std::isfinite(impl.reductions->norm2(dx))) {
                report.status = NonlinearReport::Status::STEP_FAILED;
                return report;
            }

            impl.blas->axpy(ndofs, 1, dx, x);
            if (done + s == 1) impl.f->apply_constraints(x);
            log.line_search        = LineSearchResult();
            log.line_search.status = LineSearchResult::Status::ACCEPTED;
            log.line_search.alpha  = 1;
            log.discarded          = false;

            const auto status = iterate(linear && !log.linear_capped);
            // A fraction ended by the outer loop's rule (FULL_STEP, BOUNDED) is done as far as
            // Newton goes: the next fraction follows, and the last one's status is the solve's.
            if (status == NonlinearReport::Status::CONVERGED || status == NonlinearReport::Status::CONVERGED_AT_RESOLUTION ||
                status == NonlinearReport::Status::ITERATIONS_DONE || status == NonlinearReport::Status::FULL_STEP ||
                status == NonlinearReport::Status::BOUNDED) {
                done += s;
                if (done == 1) {
                    report.status = status;
                    return report;
                }
                impl.blas->copy(ndofs, x, start);
                fraction = std::min(real_t(1), 2 * s);
            } else {
                if (++halvings > opts.increment_halvings) {
                    report.status = status;
                    return report;
                }
                impl.blas->copy(ndofs, start, x);
                fraction = s / 2;
            }
            count++;
        }
    }

}  // namespace sfem
