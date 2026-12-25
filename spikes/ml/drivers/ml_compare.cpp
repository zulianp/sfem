// The learned optimizer against SFEM's Newton, on the same steps from the same starts.
//
//   ml_compare case.yaml --weights weights.pt [--device auto|cuda|mps|cpu] [--budgets 10,30,100]
//              [--switches 1e-1,1e-2] [--formats BSR,MF] [--rtol 1e-3] [--csv file] [--set key=value]...
//
// The run follows the reference, Newton with a tight tolerance. At every step each
// candidate solves the same problem from the same start (the learned one with its history of the
// steps before):
//
//   neural K       K iterations of the network: K gradients, K passes of the network
//   cg K           one Newton step, CG capped at K
//   newton         Newton to --rtol, CG to 1e-2
//   cascade s      the network until the residual is s times the first (at most 30 iterations), then
//                  that Newton to the same tolerance; its, CG its: Newton's
//
// cg, newton and cascade once per tangent format (--formats: BSR assembled, MF matrix-free, INEXACT
// stored), CG with SFEM's default preconditioner, the 3 x 3 block diagonal,
//
// and is measured by the energy it leaves, (G - G*) / (G_start - G*), the residual, |g| / |g_start|,
// and its wall time. The table gives geometric means over the steps, and median times (the first call
// of the network warms the device up).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "ml_CascadeSolver.hpp"

#include "sfem_API.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_NewtonSolver.hpp"
#include "sfem_Playground.hpp"
#include "sfem_UnconstrainedStep.hpp"

namespace {

    using namespace sfem;

    struct Candidate {
        std::string                      name;
        std::shared_ptr<NonlinearSolver> solver;
        double                           log_energy{0}, log_residual{0}, worst_energy{0};
        std::vector<double>              seconds;
        int                              steps{0}, failures{0}, worse{0}, iterations{0}, linear_iterations{0};
    };

    class Comparison final : public NonlinearSolver {
    public:
        Comparison(const std::shared_ptr<Function>        &f,
                   const std::shared_ptr<NonlinearSolver> &reference,
                   std::vector<Candidate>                  candidates,
                   FILE                                   *csv)
            : f_(f), reference_(reference), candidates_(std::move(candidates)), csv_(csv) {
            const auto es = f->execution_space();
            const auto n  = f->space()->n_dofs();
            blas_         = blas<real_t>(es);
            start_        = create_buffer<real_t>(n, es);
            trial_        = create_buffer<real_t>(n, es);
            residual_     = create_buffer<real_t>(n, es);
            if (csv_) fprintf(csv_, "step,solver,energy,residual,seconds,iterations,linear_iterations,accepted\n");
        }

        NonlinearReport solve(const StepContext &context, real_t *const x) override {
            const auto n = f_->space()->n_dofs();
            f_->apply_constraints(x);
            blas_->copy(n, x, start_->data());
            const real_t start_energy   = energy(x);
            const real_t start_residual = residual(x);

            const auto report = reference_->solve(context, x);
            if (!report.accepted()) return report;
            const real_t best = energy(x);
            step_++;

            for (auto &c : candidates_) {
                blas_->copy(n, start_->data(), trial_->data());
                const auto   begin   = std::chrono::steady_clock::now();
                const auto   r       = c.solver->solve(context, trial_->data());
                const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
                // A capped Newton is not converged, but its iterate stands.
                const bool   stands = r.accepted() || r.status == NonlinearReport::Status::MAX_IT;
                // Below 1e-14 of the start the difference of two energies is rounding.
                const double e = std::max(1e-14, (double)((energy(trial_->data()) - best) / (start_energy - best)));
                const double g = residual(trial_->data()) / start_residual;
                if (csv_) {
                    fprintf(csv_, "%d,%s,%g,%g,%g,%d,%d,%d\n", step_, c.name.c_str(), e, g, seconds, r.iterations, r.linear_iterations, (int)stands);
                }
                c.seconds.push_back(seconds);
                c.steps++;
                c.iterations += r.iterations;
                c.linear_iterations += r.linear_iterations;
                if (!stands || !std::isfinite(e) || !std::isfinite(g)) {
                    c.failures++;
                    continue;
                }
                c.log_energy += std::log10(e);
                c.log_residual += std::log10(g);
                c.worst_energy = std::max(c.worst_energy, e);
                c.worse += e > 1;
            }
            return report;
        }

        int commit(const real_t *const x) override {
            int status = reference_->commit(x);
            for (auto &c : candidates_) status = c.solver->commit(x) != SFEM_SUCCESS ? SFEM_FAILURE : status;
            return status;
        }

        void print() const {
            printf("%-16s %12s %12s %12s %10s %8s %8s %9s\n", "solver", "energy gap", "worst gap", "residual", "ms/step", "its", "CG its", "failures");
            for (const auto &c : candidates_) {
                const int           good  = std::max(1, c.steps - c.failures);
                std::vector<double> times = c.seconds;
                std::sort(times.begin(), times.end());
                printf("%-16s %12.3e %12.3e %12.3e %10.3f %8.1f %8.1f %4d/%d\n",
                       c.name.c_str(),
                       std::pow(10, c.log_energy / good),
                       c.worst_energy,
                       std::pow(10, c.log_residual / good),
                       times.empty() ? 0 : 1e3 * times[times.size() / 2],
                       (double)c.iterations / std::max(1, c.steps),
                       (double)c.linear_iterations / std::max(1, c.steps),
                       c.failures,
                       c.steps);
            }
        }

    private:
        real_t energy(const real_t *const x) {
            real_t e = 0;
            f_->energy_merit(x, &e);
            return e;
        }
        real_t residual(const real_t *const x) {
            const auto n = f_->space()->n_dofs();
            blas_->zeros(n, residual_->data());
            f_->gradient(x, residual_->data());
            f_->apply_zero_constraints(residual_->data());
            return blas_->norm2(n, residual_->data());
        }

        std::shared_ptr<Function>        f_;
        std::shared_ptr<NonlinearSolver> reference_;
        std::vector<Candidate>           candidates_;
        FILE                            *csv_;
        std::shared_ptr<BLAS<real_t>>    blas_;
        SharedBuffer<real_t>             start_, trial_, residual_;
        int                              step_{0};
    };

    std::shared_ptr<NewtonSolver> newton(const std::shared_ptr<Function> &f, const LinearSolverOptions &linear, const NewtonOptions &options) {
        return std::make_shared<NewtonSolver>(f, UnconstrainedStep::create(f, f->execution_space(), linear), options);
    }

}  // namespace

int main(int argc, char *argv[]) {
    auto ctx = sfem::initialize(argc, argv);

    std::string path, weights, device_name = "auto", csv_path, budgets = "10,30,100", switches = "1e-1,1e-2", formats = "BSR,MF";
    double                   rtol = 1e-3;
    std::vector<std::string> overrides;
    for (int i = 1; i < argc; ++i) {
        const bool has_value = i + 1 < argc;
        if (!strcmp(argv[i], "--weights") && has_value) {
            weights = argv[++i];
        } else if (!strcmp(argv[i], "--device") && has_value) {
            device_name = argv[++i];
        } else if (!strcmp(argv[i], "--budgets") && has_value) {
            budgets = argv[++i];
        } else if (!strcmp(argv[i], "--switches") && has_value) {
            switches = argv[++i];
        } else if (!strcmp(argv[i], "--formats") && has_value) {
            formats = argv[++i];
        } else if (!strcmp(argv[i], "--rtol") && has_value) {
            rtol = atof(argv[++i]);
        } else if (!strcmp(argv[i], "--csv") && has_value) {
            csv_path = argv[++i];
        } else if (!strcmp(argv[i], "--set") && has_value) {
            overrides.push_back(argv[++i]);
        } else if (path.empty() && argv[i][0] != '-') {
            path = argv[i];
        } else {
            path.clear();
            break;
        }
    }
    if (path.empty() || weights.empty()) {
        fprintf(stderr,
                "usage: %s case.yaml --weights weights.pt [--device name] [--budgets a,b] [--switches a,b] [--formats a,b] "
                "[--rtol r] [--csv file] [--set key=value]...\n",
                argv[0]);
        return SFEM_FAILURE;
    }

    try {
        auto config     = ElasticityCase::read(path, overrides);
        auto playground = config ? Playground::create(ctx->communicator(), *config) : nullptr;
        if (!playground) return SFEM_FAILURE;
        if (const char *const reason = ml::unsupported(*config)) {
            fprintf(stderr, "ml_compare: %s\n", reason);
            return SFEM_FAILURE;
        }
        auto f = playground->function();

        const auto device  = ml::device_from_name(device_name);
        auto       network = ml::load_weights(weights);
        network->to(device);

        const auto read = [](const std::string &text) {
            std::vector<std::string> values;
            std::stringstream        list(text);
            for (std::string v; std::getline(list, v, ',');) values.push_back(v);
            return values;
        };
        std::vector<int> its;
        for (const auto &k : read(budgets)) its.push_back(std::stoi(k));

        std::vector<Candidate> candidates;
        for (const int k : its) {
            ml::NeuralSolverOptions options;
            options.max_it = k;
            options.atol   = 0;
            auto neural    = ml::NeuralSolver::create(f, network, device, options);
            if (!neural) return SFEM_FAILURE;
            Candidate c;
            c.name   = "neural " + std::to_string(k);
            c.solver = neural;
            candidates.push_back(c);
        }
        for (const auto &format : read(formats)) {
            auto add = [&](const std::string &name, const LinearSolverOptions &linear, const NewtonOptions &options) {
                Candidate c;
                c.name   = name + " " + format;
                c.solver = newton(f, linear, options);
                candidates.push_back(c);
            };
            LinearSolverOptions linear;
            linear.format = format;
            for (const int k : its) {
                NewtonOptions one_step;
                one_step.max_it           = 1;
                one_step.fixed_iterations = true;
                linear.max_it             = k;
                linear.rtol               = 1e-12;
                add("cg " + std::to_string(k), linear, one_step);
            }
            linear.max_it = LinearSolverOptions().max_it;
            linear.rtol   = 1e-2;
            NewtonOptions options;
            options.rtol = rtol;
            add("newton", linear, options);
        }
        std::vector<std::shared_ptr<ml::CascadeSolver>> cascaded;
        std::vector<std::string>                        cascade_names;
        for (const auto &reduction : read(switches))
            for (const auto &format : read(formats)) {
                ml::NeuralSolverOptions options;
                options.rtol = std::stod(reduction);
                LinearSolverOptions linear;
                linear.format = format;
                linear.rtol   = 1e-2;
                NewtonOptions newton_options;
                newton_options.rtol = rtol;
                auto neural         = ml::NeuralSolver::create(f, network, device, options);
                if (!neural) return SFEM_FAILURE;
                cascaded.push_back(ml::CascadeSolver::create(f, neural, newton(f, linear, newton_options)));
                Candidate c;
                c.name = "cascade " + reduction + " " + format;
                cascade_names.push_back(c.name);
                c.solver = cascaded.back();
                candidates.push_back(c);
            }

        NewtonOptions tight;
        tight.rtol       = 1e-9;
        tight.atol       = 1e-14;
        FILE *csv        = csv_path.empty() ? nullptr : fopen(csv_path.c_str(), "w");
        auto  comparison = std::make_shared<Comparison>(f, newton(f, LinearSolverOptions(), tight), candidates, csv);
        playground->stepper().set_solver(comparison);
        const int status = playground->run();
        printf("%td dofs, network on %s\n", f->space()->n_dofs(), device.str().c_str());
        comparison->print();
        for (size_t i = 0; i < cascaded.size(); ++i) {
            const auto &s = cascaded[i]->stats();
            printf("%s: %.1f network iterations a step, reduction met in %d of %d steps, state discarded in %d, Newton restarted "
                   "in %d\n",
                   cascade_names[i].c_str(),
                   (double)s.network_iterations / std::max(1, s.solves),
                   s.reached,
                   s.solves,
                   s.discarded,
                   s.restarted);
        }
        if (csv) fclose(csv);
        return status;
    } catch (const std::exception &e) {
        fprintf(stderr, "ml_compare: %s\n", e.what());
        return SFEM_FAILURE;
    }
}
