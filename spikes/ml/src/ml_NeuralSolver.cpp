#include "ml_NeuralSolver.hpp"

#include <algorithm>
#include <cmath>

namespace sfem {
    namespace ml {

        std::shared_ptr<NeuralSolver> NeuralSolver::create(const std::shared_ptr<Function> &f,
                                                           const Network                   &network,
                                                           const torch::Device             &device,
                                                           const NeuralSolverOptions       &options) {
            auto problem = Problem::create(f, device);
            if (!problem) return nullptr;
            std::shared_ptr<NeuralSolver> ret(new NeuralSolver());
            ret->problem_ = problem;
            ret->network_ = network;
            ret->device_  = device;
            ret->options_ = options;
            ret->history_ = network->initial_history(problem->meshes());
            if (options.fused) ret->fused_ = FusedNetwork::create(network, problem->meshes(), problem->sfem_device());
            return ret;
        }

        NonlinearReport NeuralSolver::solve(const StepContext &, real_t *const x) {
            SFEM_TRACE_SCOPE("NeuralSolver::solve");
            using Status = NonlinearReport::Status;
            torch::NoGradGuard no_grad;
            NonlinearReport    report;
            auto              &f = *problem_->function();

            f.apply_constraints(x);
            problem_->update_free_dofs(!fused_);  // a constraint can have been released since the last step

            if (fused_) return solve_fused(x);

            // A failed solve leaves the history as it found it, for the shorter step that follows.
            const History before = history_;
            const auto    fail   = [&](const Status status) {
                history_      = before;
                report.status = status;
                return report;
            };

            torch::Tensor g;
            real_t        norm     = 0;
            const auto    evaluate = [&]() {
                if (problem_->gradient(x, g) != SFEM_SUCCESS) return false;
                norm = g.norm().item<real_t>();
                return true;
            };
            if (!evaluate()) return fail(Status::STEP_FAILED);
            report.reference     = norm;
            report.final_measure = norm;
            for (auto &m : monitors_) m({0, norm, 0});
            if (!std::isfinite(norm)) return fail(Status::NON_FINITE);
            const real_t tolerance = std::max(options_.atol, options_.rtol * norm);

            auto iterate = problem_->view(x);
            while (norm > tolerance && report.iterations < options_.max_it) {
                const auto gradient = to_network(g, device_);
                const auto proposal = network_->forward(problem_->meshes(), gradient, history_);
                iterate += to_sfem(proposal.update, problem_->sfem_device());
                History next = {gradient, proposal.update, proposal.log_scale};

                int halvings = 0;
                for (;; ++halvings) {
                    if (!evaluate()) return fail(Status::STEP_FAILED);
                    if (std::isfinite(norm)) break;
                    if (halvings == options_.max_halvings) return fail(Status::NON_FINITE);
                    iterate -= to_sfem(next.last_update, problem_->sfem_device()) * std::ldexp(1.0, -halvings - 1);
                }
                const double alpha = std::ldexp(1.0, -halvings);
                if (halvings) {
                    next.last_update = next.last_update * alpha;
                    next.log_scale   = next.log_scale + std::log(alpha);
                }
                history_ = next;

                report.iterations++;
                report.min_alpha     = std::min(report.min_alpha, (real_t)alpha);
                report.final_measure = norm;
                for (auto &m : monitors_) m({report.iterations, norm, halvings});
                if (norm > options_.divergence_factor * report.reference) return fail(Status::DIVERGED);
            }
            if (norm <= tolerance) {
                report.status = Status::CONVERGED;
            } else if (options_.fixed_iterations) {
                report.status = Status::ITERATIONS_DONE;
            } else {
                return fail(Status::MAX_IT);
            }
            return report;
        }

        // The iterations of solve, in as few launches as they take. The history is the network's own copy until
        // the end, so a failed solve leaves history_ as it found it.
        NonlinearReport NeuralSolver::solve_fused(real_t *const x) {
            using Status = NonlinearReport::Status;
            NonlinearReport report;
            auto            iterate  = problem_->view(x);
            const auto      evaluate = [&](const FusedJudged judged, const unsigned long long handle) {
                torch::Tensor g;
                if (problem_->gradient(x, g, false) != SFEM_SUCCESS) return false;
                fused_->judge(g, judged, handle);
                return true;
            };
            const auto iteration = [&](const unsigned long long handle) {
                fused_->step(iterate);
                return evaluate(FusedJudged::ITERATION, handle);
            };
            const auto fail = [&](const Status status) {
                report.status = status;
                return report;
            };

            fused_->begin(problem_->meshes(), history_, {options_.atol, options_.rtol, options_.divergence_factor, options_.max_it});
            // Outside the graph: a function's first gradient can allocate what the later ones only read.
            if (!evaluate(FusedJudged::START, 0)) return fail(Status::STEP_FAILED);
            const bool recorded = options_.recorded && problem_->function()->gradient_recordable();

            FusedState state;
            for (int seen = 0;;) {
                if (!recorded || !fused_->loop(iteration)) {
                    while (fused_->wait().stop == FusedStop::RUNNING) {
                        if (!iteration(0)) return fail(Status::STEP_FAILED);
                    }
                }
                state             = fused_->wait();
                const auto notify = [&](const int halvings) {
                    for (; seen <= state.iterations; ++seen) {
                        const int here = seen == state.iterations ? halvings : 0;
                        for (auto &m : monitors_) m({seen, (real_t)fused_->norms()[seen], here});
                    }
                };
                int halvings = 0;
                for (auto &h = fused_->history(); state.stop == FusedStop::NON_FINITE && state.iterations; ++halvings) {
                    if (halvings == options_.max_halvings) return fail(Status::NON_FINITE);
                    iterate -= to_sfem(h.last_update, problem_->sfem_device()) * std::ldexp(1.0, -halvings - 1);
                    if (!evaluate(FusedJudged::AGAIN, 0)) return fail(Status::STEP_FAILED);
                    state = fused_->wait();
                }
                if (halvings) {
                    const double alpha = std::ldexp(1.0, -halvings);
                    fused_->history().last_update *= alpha;
                    fused_->history().log_scale += std::log(alpha);
                    report.min_alpha = std::min(report.min_alpha, (real_t)alpha);
                }
                notify(halvings);
                if (state.stop != FusedStop::RUNNING) break;
            }

            report.iterations    = state.iterations;
            report.reference     = (real_t)state.reference;
            report.final_measure = (real_t)state.norm;
            if (state.stop == FusedStop::NON_FINITE) return fail(Status::NON_FINITE);
            if (state.stop == FusedStop::DIVERGED) return fail(Status::DIVERGED);
            if (state.stop == FusedStop::MAX_IT && !options_.fixed_iterations) return fail(Status::MAX_IT);
            report.status = state.stop == FusedStop::CONVERGED ? Status::CONVERGED : Status::ITERATIONS_DONE;
            std::swap(history_, fused_->history());
            return report;
        }

    }  // namespace ml
}  // namespace sfem
