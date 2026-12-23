// The elasticity playground with the learned optimizer in Newton's place.
//
//   ml_run case.yaml [--weights weights.pt] [--solver neural|cascade|newton] [--device auto|cuda|mps|cpu]
//          [--iterations 30] [--rtol r] [--divergence-factor 1e4] [--fused 1|0] [--recorded 1|0] [--start inertial|gravity|adaptive]
//          [--damping rate] [--set key=value]...
//
// neural (the default): the network alone, --iterations a step; solver.* is not read. With --rtol the
// iterations are a cap: a step that does not meet it is cut back, as Newton's.
//
// The network's step fails when the residual grows past --divergence-factor times the step's first. NeDO has no
// such check: its first updates have a fixed size, which a fine mesh turns into a large residual.
//
// With SFEM and the network on CUDA, the network runs in fused half-precision kernels (src/ml_FusedNetwork.hpp);
// --fused 0 runs it in LibTorch, as everywhere else; --recorded 0 launches the iterations one by one instead
// of as one CUDA graph.
//
// cascade: the network until the residual is --rtol (0.1) times the step's first, at most --iterations,
// then the case's own Newton (solver.*) from there.
//
// newton: the case's own Newton, without a network, for a reference with the same time stepping.
//
// --start and --damping are NeDO's time stepping (src/ml_StepStart.hpp); g is loads.body_force.g.
//
// The case, its outputs and its probes are the playground's (docs/playground).

#include <cstdio>
#include <cstring>
#include <stdexcept>

#include "ml_CascadeSolver.hpp"
#include "ml_StepStart.hpp"

#include "sfem_API.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Playground.hpp"

int main(int argc, char *argv[]) {
    auto ctx = sfem::initialize(argc, argv);

    std::string                   path, weights, device_name = "auto", mode = "neural";
    std::vector<std::string>      overrides;
    sfem::ml::NeuralSolverOptions options;
    sfem::ml::StepStartOptions    start;
    for (int i = 1; i < argc; ++i) {
        const bool has_value = i + 1 < argc;
        if (!strcmp(argv[i], "--weights") && has_value) {
            weights = argv[++i];
        } else if (!strcmp(argv[i], "--device") && has_value) {
            device_name = argv[++i];
        } else if (!strcmp(argv[i], "--iterations") && has_value) {
            options.max_it = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "--solver") && has_value) {
            mode = argv[++i];
        } else if (!strcmp(argv[i], "--rtol") && has_value) {
            options.rtol = atof(argv[++i]);
        } else if (!strcmp(argv[i], "--divergence-factor") && has_value) {
            options.divergence_factor = atof(argv[++i]);
        } else if (!strcmp(argv[i], "--fused") && has_value) {
            options.fused = atoi(argv[++i]) != 0;
        } else if (!strcmp(argv[i], "--recorded") && has_value) {
            options.recorded = atoi(argv[++i]) != 0;
        } else if (!strcmp(argv[i], "--start") && has_value) {
            start.mode = argv[++i];
        } else if (!strcmp(argv[i], "--damping") && has_value) {
            start.damping_rate = atof(argv[++i]);
        } else if (!strcmp(argv[i], "--set") && has_value) {
            overrides.push_back(argv[++i]);
        } else if (path.empty() && argv[i][0] != '-') {
            path = argv[i];
        } else {
            path.clear();
            break;
        }
    }
    const bool cascade = mode == "cascade", newton_only = mode == "newton";
    if (path.empty() || (weights.empty() && !newton_only) || (!cascade && !newton_only && mode != "neural")) {
        fprintf(stderr, "usage: %s case.yaml [--weights weights.pt] [--solver neural|cascade|newton] [--device name] [--iterations n] [--rtol r] [--divergence-factor f] [--fused 1|0] [--recorded 1|0] [--start mode] [--damping rate] [--set key=value]...\n", argv[0]);
        return SFEM_FAILURE;
    }
    options.fixed_iterations = cascade || !(options.rtol > 0);
    if (cascade && !(options.rtol > 0)) options.rtol = 0.1;

    try {
        auto config     = sfem::ElasticityCase::read(path, overrides);
        auto playground = config ? sfem::Playground::create(ctx->communicator(), *config) : nullptr;
        if (!playground) return SFEM_FAILURE;
        if (config->root().has_child("contact")) {
            fprintf(stderr, "ml_run: the network does not know contact\n");
            return SFEM_FAILURE;
        }

        if (start.mode != "inertial" || start.damping_rate != 0) {
            const auto root = config->root();
            if (root.has_child("loads") && root["loads"].has_child("body_force")) root["loads"]["body_force"]["g"] >> start.g;
            sfem::ml::set_step_start(*playground, start);
        }
        if (newton_only) return playground->run();

        const auto device  = sfem::ml::device_from_name(device_name);
        auto       network = sfem::ml::load_weights(weights);
        network->to(device);
        auto solver = sfem::ml::NeuralSolver::create(playground->function(), network, device, options);
        if (!solver) return SFEM_FAILURE;
        printf("ml_run: the network runs %s\n", solver->fused() ? "in the fused kernels" : "in LibTorch");
        if (!cascade) {
            playground->stepper().set_solver(solver);
            return playground->run();
        }

        // The case's Newton, which the playground owns.
        std::shared_ptr<sfem::NewtonSolver> newton(std::shared_ptr<void>(), &playground->newton());
        auto both = sfem::ml::CascadeSolver::create(playground->function(), solver, newton);
        playground->stepper().set_solver(both);
        const int   status = playground->run();
        const auto &s      = both->stats();
        printf("cascade: %d solves, %d network iterations, its reduction met in %d, its state discarded in %d, Newton restarted in %d\n",
               s.solves, s.network_iterations, s.reached, s.discarded, s.restarted);
        return status;
    } catch (const std::exception &e) {
        fprintf(stderr, "ml_run: %s\n", e.what());
        return SFEM_FAILURE;
    }
}
