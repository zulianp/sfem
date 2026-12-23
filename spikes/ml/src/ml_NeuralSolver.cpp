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
            return ret;
        }

        NonlinearReport NeuralSolver::solve(const StepContext &, real_t *const x) {
            SFEM_TRACE_SCOPE("NeuralSolver::solve");
            using Status = NonlinearReport::Status;
            torch::NoGradGuard no_grad;
            NonlinearReport    report;
            auto              &f = *problem_->function();

            f.apply_constraints(x);
            problem_->update_free_dofs();  // a constraint can have been released since the last step

            // A failed solve leaves the history as it found it, for the shorter step that follows.
            const History before = history_;
            const auto    fail   = [&](const Status status) {
                history_      = before;
                report.status = status;
                return report;
            };

            torch::Tensor g;
            if (problem_->gradient(x, g) != SFEM_SUCCESS) return fail(Status::STEP_FAILED);
            real_t norm          = g.norm().item<real_t>();
            report.reference     = norm;
            report.final_measure = norm;
            for (auto &m : monitors_) m({0, norm, 0});
            if (!std::isfinite(norm)) return fail(Status::NON_FINITE);
            const real_t tolerance = std::max(options_.atol, options_.rtol * norm);

            auto iterate = problem_->view(x);
            while (norm > tolerance && report.iterations < options_.max_it) {
                const auto gradient = to_network(g, device_);
                const auto proposal = network_->forward(problem_->meshes(), gradient, history_);
                auto       step     = to_sfem(proposal.update, problem_->sfem_device());
                iterate += step;

                int halvings = 0;
                for (;; ++halvings) {
                    if (problem_->gradient(x, g) != SFEM_SUCCESS) return fail(Status::STEP_FAILED);
                    norm = g.norm().item<real_t>();
                    if (std::isfinite(norm)) break;
                    if (halvings == options_.max_halvings) return fail(Status::NON_FINITE);
                    step *= 0.5;
                    iterate -= step;
                }
                const double alpha = std::ldexp(1.0, -halvings);
                history_           = {gradient,
                                      halvings ? proposal.update * alpha : proposal.update,
                                      halvings ? proposal.log_scale + std::log(alpha) : proposal.log_scale};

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

    }  // namespace ml
}  // namespace sfem
