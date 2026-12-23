#ifndef SFEM_ML_CASCADE_SOLVER_HPP
#define SFEM_ML_CASCADE_SOLVER_HPP

#include <memory>

#include "ml_NeuralSolver.hpp"

#include "sfem_NewtonSolver.hpp"
#include "sfem_blas_factory.hpp"

namespace sfem {
    namespace ml {

        /// The learned optimizer until it has reduced the residual by a given factor, then Newton
        /// from where it left: Newton decides what a solution is, the network only where it starts.
        ///
        /// Newton keeps its options, and its tolerance keeps its meaning: rtol is relative to the
        /// residual at the step's start, not to the smaller one the network leaves. A step fails only
        /// where Newton alone fails: the network's state is dropped when it raised the energy (or the
        /// network failed), and when Newton fails from it Newton solves again from the step's start.
        class CascadeSolver final : public NonlinearSolver {
        public:
            struct Stats {
                int solves{0};
                int network_iterations{0};
                int reached{0};    ///< the network met its reduction within its cap
                int discarded{0};  ///< the network's state was not used
                int restarted{0};  ///< Newton failed from it and solved from the start
            };

            /// `neural` switches at NeuralSolverOptions::rtol times the residual at the step's start, or
            /// after max_it iterations without reaching it (fixed_iterations: Newton goes on from there).
            static std::shared_ptr<CascadeSolver> create(const std::shared_ptr<Function>     &f,
                                                         const std::shared_ptr<NeuralSolver> &neural,
                                                         const std::shared_ptr<NewtonSolver> &newton);

            /// The report is Newton's; `reference` is the residual at the step's start.
            NonlinearReport solve(const StepContext &context, real_t *const x) override;
            int             commit(const real_t *const x) override;

            const Stats &stats() const { return stats_; }

        private:
            CascadeSolver() = default;

            std::shared_ptr<Function>     f_;
            std::shared_ptr<NeuralSolver> neural_;
            std::shared_ptr<NewtonSolver> newton_;
            std::shared_ptr<BLAS<real_t>> blas_;
            SharedBuffer<real_t>          start_;
            Stats                         stats_;
        };

    }  // namespace ml
}  // namespace sfem

#endif  // SFEM_ML_CASCADE_SOLVER_HPP
