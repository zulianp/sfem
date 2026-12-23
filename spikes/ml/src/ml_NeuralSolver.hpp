#ifndef SFEM_ML_NEURAL_SOLVER_HPP
#define SFEM_ML_NEURAL_SOLVER_HPP

#include <functional>
#include <memory>

#include "ml_FusedNetwork.hpp"
#include "ml_Problem.hpp"

#include "sfem_NonlinearSolver.hpp"

namespace sfem {
    namespace ml {

        struct NeuralSolverOptions {
            int max_it{30};
            /// The step ends after max_it iterations and its state is accepted (ITERATIONS_DONE), as
            /// the network is trained; off, the cap is a failure and the Stepper cuts the step back.
            bool fixed_iterations{true};
            /// Converged when the residual's norm is at most max(atol, rtol * its first value).
            real_t atol{real_t(1e-9)};
            real_t rtol{0};
            /// Diverged when it exceeds this multiple of its first value.
            real_t divergence_factor{real_t(1e4)};
            /// An update at which the gradient cannot be evaluated (an inverted element) is halved at
            /// most this many times; the network then sees the update that was applied.
            int max_halvings{8};
            /// The network in fused half-precision kernels (FusedNetwork) where they apply; off, in LibTorch.
            bool fused{true};
            /// The fused iterations as one CUDA graph, the stopping test on the device, for a function whose gradient
            /// can be recorded; off, launched and judged one by one.
            bool recorded{true};
        };

        struct NeuralIteration {
            int    iteration{0};
            real_t residual{0};
            int    halvings{0};
        };

        /// The learned optimizer in Newton's place: x <- x + network(gradient at x, history), one
        /// gradient per iteration and neither a Hessian nor a linear solve.
        class NeuralSolver final : public NonlinearSolver {
        public:
            /// Null for a function the network cannot serve (Problem::create).
            static std::shared_ptr<NeuralSolver> create(const std::shared_ptr<Function> &f,
                                                        const Network                   &network,
                                                        const torch::Device             &device,
                                                        const NeuralSolverOptions       &options = NeuralSolverOptions());

            NonlinearReport solve(const StepContext &context, real_t *const x) override;
            /// The history goes on to the next step; it was kept by solve.
            int commit(const real_t *const) override { return SFEM_SUCCESS; }

            bool fused() const { return fused_ != nullptr; }
            /// How many times the iterations ran as one graph: 0 where they are launched one by one.
            int recorded_loops() const { return fused_ ? fused_->recorded_loops() : 0; }

            /// What the network remembers of its last iteration. What is handed out here outlives one more solve;
            /// the one after that can write into it.
            const History &history() const { return history_; }
            void           set_history(const History &h) { history_ = {h.last_gradient.clone(), h.last_update.clone(), h.log_scale.clone()}; }

            void add_monitor(const std::function<void(const NeuralIteration &)> &monitor) { monitors_.push_back(monitor); }

        private:
            NeuralSolver() = default;

            NonlinearReport solve_fused(real_t *const x);

            std::shared_ptr<Problem>                                  problem_;
            Network                                                   network_{nullptr};
            std::shared_ptr<FusedNetwork>                             fused_;  ///< null: network_ runs
            torch::Device                                             device_{torch::kCPU};
            NeuralSolverOptions                                       options_;
            History                                                   history_;
            std::vector<std::function<void(const NeuralIteration &)>> monitors_;
        };

    }  // namespace ml
}  // namespace sfem

#endif  // SFEM_ML_NEURAL_SOLVER_HPP
