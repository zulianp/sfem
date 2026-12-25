#include "ml_CascadeSolver.hpp"

#include <algorithm>
#include <cmath>

namespace sfem {
    namespace ml {

        std::shared_ptr<CascadeSolver> CascadeSolver::create(const std::shared_ptr<Function>     &f,
                                                             const std::shared_ptr<NeuralSolver> &neural,
                                                             const std::shared_ptr<NewtonSolver> &newton) {
            if (!f || !neural || !newton) return nullptr;
            std::shared_ptr<CascadeSolver> ret(new CascadeSolver());
            ret->f_      = f;
            ret->neural_ = neural;
            ret->newton_ = newton;
            ret->blas_   = blas<real_t>(f->execution_space());
            ret->start_  = create_buffer<real_t>(f->space()->n_dofs(), f->execution_space());
            return ret;
        }

        NonlinearReport CascadeSolver::solve(const StepContext &context, real_t *const x) {
            SFEM_TRACE_SCOPE("CascadeSolver::solve");
            const ptrdiff_t n = f_->space()->n_dofs();
            stats_.solves++;

            // As it arrived: Newton carries a moved boundary itself, from the last state's values.
            blas_->copy(n, x, start_->data());
            const History history = neural_->history();

            const bool guarded = f_->has_energy_merit();
            real_t     before = 0, after = 0;
            bool       usable = true;
            if (guarded) {
                f_->apply_constraints(x);
                usable = f_->energy_merit(x, &before) == SFEM_SUCCESS;
            }
            const NonlinearReport network = neural_->solve(context, x);
            stats_.network_iterations += network.iterations;
            stats_.reached += network.converged();
            usable = usable && network.accepted();
            if (usable && guarded) usable = f_->energy_merit(x, &after) == SFEM_SUCCESS && after <= before;

            if (usable) {
                // Newton's rtol stays relative to the step's start, not to the residual it takes over.
                auto               &options = newton_->options();
                const NewtonOptions own     = options;
                options.atol                = std::max(own.atol, own.rtol * network.reference);
                options.rtol                = 0;
                NonlinearReport report      = newton_->solve(context, x);
                options                     = own;
                report.reference            = network.reference;
                if (report.accepted()) return report;
                stats_.restarted++;
            } else {
                stats_.discarded++;
            }

            blas_->copy(n, start_->data(), x);
            const NonlinearReport report = newton_->solve(context, x);
            // A step that is cut back is tried again with the history it had.
            if (!report.accepted()) neural_->set_history(history);
            return report;
        }

        int CascadeSolver::commit(const real_t *const x) {
            const int neural = neural_->commit(x), newton = newton_->commit(x);
            return neural == SFEM_SUCCESS && newton == SFEM_SUCCESS ? SFEM_SUCCESS : SFEM_FAILURE;
        }

    }  // namespace ml
}  // namespace sfem
