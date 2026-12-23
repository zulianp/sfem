// The elasticity playground with the learned optimizer in Newton's place.
//
//   ml_run case.yaml --weights weights.pt [--device auto|cuda|mps|cpu] [--iterations 30]
//          [--rtol 0] [--set key=value]...
//
// The case, its outputs and its probes are the playground's (docs/playground); solver.* is not read.
// With --rtol > 0 the iterations are a cap: a step that does not meet it is cut back, as Newton's.

#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "ml_NeuralSolver.hpp"

#include "sfem_API.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Playground.hpp"

int main(int argc, char *argv[]) {
    auto ctx = sfem::initialize(argc, argv);

    std::string                   path, weights, device_name = "auto";
    std::vector<std::string>      overrides;
    sfem::ml::NeuralSolverOptions options;
    for (int i = 1; i < argc; ++i) {
        const bool has_value = i + 1 < argc;
        if (!strcmp(argv[i], "--weights") && has_value) {
            weights = argv[++i];
        } else if (!strcmp(argv[i], "--device") && has_value) {
            device_name = argv[++i];
        } else if (!strcmp(argv[i], "--iterations") && has_value) {
            options.max_it = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--rtol") && has_value) {
            options.rtol = atof(argv[++i]);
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
        fprintf(stderr, "usage: %s case.yaml --weights weights.pt [--device name] [--iterations n] [--rtol r] [--set key=value]...\n", argv[0]);
        return SFEM_FAILURE;
    }
    options.fixed_iterations = !(options.rtol > 0);

    try {
        auto config     = sfem::ElasticityCase::read(path, overrides);
        auto playground = config ? sfem::Playground::create(ctx->communicator(), *config) : nullptr;
        if (!playground) return SFEM_FAILURE;

        const auto device  = sfem::ml::device_from_name(device_name);
        auto       network = sfem::ml::load_weights(weights);
        network->to(device);
        auto solver = sfem::ml::NeuralSolver::create(playground->function(), network, device, options);
        if (!solver) return SFEM_FAILURE;
        playground->stepper().set_solver(solver);
        return playground->run();
    } catch (const std::exception &e) {
        fprintf(stderr, "ml_run: %s\n", e.what());
        return SFEM_FAILURE;
    }
}
