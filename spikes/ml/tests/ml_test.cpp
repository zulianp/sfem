// The spike's checks, on SFEM's host space and the CPU network, so that they run anywhere:
//
//   the loss's gradient against finite differences of SFEM's energy, through the whole network;
//   the graph read from SFEM: a node is one of its own neighbours, as in NeDO;
//   packed meshes against the meshes one by one;
//   the weights' file round trip;
//   with arguments (weights from scripts/import_weights.py, reference from tests/reference_from_nedo.py),
//   the network and its training gradients against the authors' code;
//   on CUDA, the fused kernels against LibTorch, and their iterations in one graph against one by one;
//   NeDO's start and damping on a free fall, whose steps are known;
//   the untrained solver stands still, and a failed solve leaves no trace;
//   the cascade gives Newton's solution to Newton's tolerance, also behind a harmful network.

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <stdexcept>

#include "ml_CascadeSolver.hpp"
#include "ml_FusedNetwork.hpp"
#include "ml_Muon.hpp"
#include "ml_StepStart.hpp"
#include "ml_Trainer.hpp"

#include "sfem_API.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Playground.hpp"
#include "sfem_UnconstrainedStep.hpp"

using namespace sfem;

namespace {
    int failures = 0;

    void check(const bool ok, const char *const what, const double value) {
        printf("%s  %s (%.3e)\n", ok ? "ok  " : "FAIL", what, value);
        failures += !ok;
    }

    const char *const CASE = R"(
mesh:
  box: {n: [%d, 2, 2], min: [0, 0, 0], max: [1, 0.5, 0.5]}
  sidesets: [{name: left, plane: {axis: x, at: min}}]
material: {type: GeneratedNeoHookeanOgden, young_modulus: 1.0e5, poisson_ratio: 0.3}
loads: {body_force: {density: 1000, g: [0, 0, -9.81]}}
dirichlet_conditions: [{type: sideset, format: name, name: left, component: [0, 2], value: [0, 0]}]
regime: dynamic
dynamics: {scheme: bdf2, max_order: 1, density: 1000}
time: {dt: 0.01, steps: 2, max_cutbacks: 0}
)";

    std::unique_ptr<Playground> playground(const int n, const std::vector<std::string> &overrides = {}) {
        char yaml[2048];
        snprintf(yaml, sizeof(yaml), CASE, n);
        auto config = ElasticityCase::parse(yaml, ".", overrides);
        return config ? Playground::create(Communicator::world(), *config) : nullptr;
    }

    /// A network that proposes something: its output layers start at zero.
    ml::Network random_network() {
        torch::manual_seed(1);
        ml::Network        network;
        torch::NoGradGuard no_grad;
        network->direction_head[2]->as<torch::nn::Linear>()->weight.normal_(0, 0.1);
        network->scale_head[2]->as<torch::nn::Linear>()->weight.normal_(0, 0.1);
        return network;
    }

    double distance(const torch::Tensor &a, const torch::Tensor &b) { return ((a - b).norm() / b.norm()).item<double>(); }

    void test_unsupported_cases() {
        const auto refused = [](const char *const extra) {
            char yaml[2048];
            snprintf(yaml, sizeof(yaml), CASE, 2);
            const auto config = ElasticityCase::parse(std::string(yaml) + extra, ".");
            if (!config) throw std::runtime_error("test_unsupported_cases: not a case");
            return ml::unsupported(*config) != nullptr;
        };
        const char *const rotation = "constraints: [{type: rotation, sideset: left, axis: x, center: [0, 0, 0], ";
        check(!refused(""), "a case without contact or torque control is accepted", 0);
        check(!refused((std::string(rotation) + "angle: 1}]\n").c_str()), "a rotation by an angle is accepted", 0);
        check(refused((std::string(rotation) + "control: {torque: 5}}]\n").c_str()), "torque control is refused", 0);
        check(refused("contact: {backend: ssmgc}\n"), "contact is refused", 0);
    }

    /// The trainer's sampled material is the one a case file with the same two numbers gives.
    void test_engineering_parameters() {
        for (const bool device : {false, true}) {
            if (device && !torch::cuda::is_available()) {
                printf("skip  the engineering parameters on the device: no CUDA device\n");
                return;
            }
            for (const std::string type : {"GeneratedNeoHookeanOgden", "GeneratedStableNeoHookean"}) {
                const auto gradient = [&](const char *const young, const char *const poisson, const bool set) {
                    std::vector<std::string> overrides = {"material.type=" + type,
                                                          std::string("material.young_modulus=") + young,
                                                          std::string("material.poisson_ratio=") + poisson};
                    if (device) overrides.push_back("execution_space=device");
                    auto pg      = playground(4, overrides);
                    auto f       = pg->function();
                    auto problem = ml::Problem::create(f, torch::kCPU);
                    if (set) ml::set_engineering_parameters(*pg->material(), *f->space()->mesh(), 1e5, 0.3);
                    pg->scheme()->begin_step(0, 1);  // a long step: the stiffness outweighs the inertia
                    auto x = create_buffer<real_t>(f->space()->n_dofs(), f->execution_space());
                    torch::manual_seed(3);
                    auto view = problem->view(x->data());
                    view.copy_(torch::randn({problem->n_nodes(), 3}, torch::kFloat64) * 1e-3);
                    torch::Tensor g;
                    problem->gradient(x->data(), g);
                    return g.to(torch::kCPU).to(torch::kFloat64).clone();
                };
                const auto   expected = gradient("1.0e5", "0.3", false);
                const double other    = distance(gradient("3.0e5", "0.1", false), expected);
                const double error    = distance(gradient("3.0e5", "0.1", true), expected);
                check(error < 1e-10 && other > 0.1,
                      (type + (device ? " on the device" : " on the host") + ": E and nu as in a case file").c_str(),
                      error);
            }
        }
    }

    void test_loss_gradient() {
        auto pg      = playground(4);
        auto f       = pg->function();
        auto problem = ml::Problem::create(f, torch::kCPU);
        auto network = random_network();
        network->to(torch::kFloat64);
        auto meshes              = problem->meshes();
        meshes.free              = meshes.free.to(torch::kFloat64);
        meshes.inverse_degree    = meshes.inverse_degree.to(torch::kFloat64);
        meshes.inverse_free_dofs = meshes.inverse_free_dofs.to(torch::kFloat64);
        meshes.inverse_nodes     = meshes.inverse_nodes.to(torch::kFloat64);
        meshes.membership        = meshes.membership.to(torch::kFloat64);

        const auto n = f->space()->n_dofs();
        auto       x = create_buffer<real_t>(n, EXECUTION_SPACE_HOST);
        auto       y = create_buffer<real_t>(n, EXECUTION_SPACE_HOST);
        pg->scheme()->begin_step(0, 0.01);
        torch::manual_seed(2);
        problem->view(x->data()).normal_(0, 1e-3);
        f->apply_constraints(x->data());

        torch::Tensor g;
        problem->gradient(x->data(), g);
        const auto  g0 = g.to(torch::kFloat64).clone();
        ml::History history{torch::randn_like(g0), 1e-2 * torch::randn_like(g0), torch::full({1, 3}, std::log(1e-2), torch::kFloat64)};

        const auto energy = [&]() {
            torch::NoGradGuard no_grad;
            const auto         p = network->forward(meshes, g0, history);
            problem->view(y->data()).copy_(problem->view(x->data()) + p.update);
            real_t e = 0;
            f->energy_merit(y->data(), &e);
            return (double)e;
        };

        energy();  // y = x + update
        problem->gradient(y->data(), g);
        const auto proposal = network->forward(meshes, g0, history);
        const auto out      = ml::output_gradients(meshes, proposal, g.to(torch::kFloat64), /*normalize=*/false);
        torch::autograd::backward({proposal.direction, proposal.log_scale_step}, {out.direction, out.log_scale_step});

        // Along one random direction in all the parameters at once.
        double                     slope = 0;
        std::vector<torch::Tensor> along;
        torch::NoGradGuard         no_grad;
        for (auto &p : network->parameters()) {
            along.push_back(torch::randn_like(p));
            slope += (p.grad() * along.back()).sum().item<double>();
        }
        const auto move = [&](const double s) {
            size_t i = 0;
            for (auto &p : network->parameters()) p.add_(along[i++], s);
        };
        // A central difference: a right gradient leaves an error that falls as the square of the step.
        double error[2];
        for (int k = 0; k < 2; ++k) {
            const double eps = k ? 1e-6 : 1e-5;
            move(eps);
            const double plus = energy();
            move(-2 * eps);
            const double minus = energy();
            move(eps);
            const double fd = (plus - minus) / (2 * eps);
            error[k]        = std::abs(fd - slope) / std::abs(fd);
        }
        check(error[1] < 1e-7 && error[1] < 0.05 * error[0], "loss gradient against finite differences of SFEM's energy", error[1]);
        printf("      (step 10 times longer: %.3e)\n", error[0]);
    }

    void test_graph() {
        auto       pg    = playground(4);
        const auto m     = ml::Problem::create(pg->function(), torch::kCPU)->meshes();
        const auto self  = torch::arange(m.n_nodes()).unsqueeze(1);
        const auto loops = (m.neighbours == self).sum(1);
        check(torch::equal(loops, torch::ones_like(loops)), "a node is one of its own neighbours, once", (double)loops.sum().item<int64_t>());
        // HEX8: a corner has the 8 nodes of its element, itself among them.
        const double corner = 1 / m.inverse_degree.max().item<double>();
        check(corner == 8, "a corner's neighbours", corner);
    }

    void test_packing() {
        auto a = playground(4), b = playground(7);
        auto pa = ml::Problem::create(a->function(), torch::kCPU), pb = ml::Problem::create(b->function(), torch::kCPU);
        auto network = random_network();

        torch::NoGradGuard no_grad;
        torch::manual_seed(3);
        const auto ga = 1e3 * torch::randn({pa->n_nodes(), 3}), gb = 1e-6 * torch::randn({pb->n_nodes(), 3});
        const auto ha = network->initial_history(pa->meshes()), hb = network->initial_history(pb->meshes());
        const auto ua = network->forward(pa->meshes(), ga, ha).update, ub = network->forward(pb->meshes(), gb, hb).update;
        const auto packed = network->forward(ml::PackedMeshes::concatenate({pa->meshes(), pb->meshes()}),
                                             torch::cat({ga, gb}),
                                             {torch::cat({ha.last_gradient, hb.last_gradient}),
                                              torch::cat({ha.last_update, hb.last_update}),
                                              torch::cat({ha.log_scale, hb.log_scale})});
        const double error = distance(packed.update, torch::cat({ua, ub}));
        check(error < 1e-5, "two meshes packed against one by one, gradients 1e9 apart", error);
        const double constrained = (ua * (1 - pa->meshes().free)).abs().max().item<double>();
        check(constrained == 0 && pa->meshes().free.min().item<double>() == 0, "constrained dofs do not move", constrained);
        const auto scaled = network->forward(pa->meshes(), 1e4 * ga, ha).update;
        check(distance(scaled, ua) < 1e-5, "the update does not depend on the gradient's units", distance(scaled, ua));
    }

    void test_weights(const char *const released) {
        const std::string path    = "ml_test_weights.pt";
        auto              network = random_network();
        ml::save_weights(network, path);
        auto   loaded = ml::load_weights(path);
        double error  = 0;
        for (size_t i = 0; i < network->parameters().size(); ++i) {
            error = std::max(error, (network->parameters()[i] - loaded->parameters()[i]).abs().max().item<double>());
        }
        check(error == 0, "weights written and read back", error);
        std::remove(path.c_str());
        if (released) check(ml::load_weights(released)->n_parameters() == network->n_parameters(), "the authors' weights load", (double)network->n_parameters());
    }

    /// The port against the authors' code: tests/reference_from_nedo.py.
    void test_reference(const char *const weights, const char *const reference) {
        std::ifstream           is(reference, std::ios::binary);
        const std::vector<char> bytes((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
        const auto              values = torch::pickle_load(bytes).toGenericDict();
        const auto              at     = [&](const std::string &name) { return values.at(name).toTensor(); };

        auto             network = ml::load_weights(weights);
        const auto       edges = at("edges"), gradient = at("gradient");
        const auto       free = (~at("pinned")).to(torch::kFloat32).unsqueeze(1).expand({-1, 3}).contiguous();
        const auto       sorted = edges[0].argsort();
        const auto       m      = ml::PackedMeshes::create(edges[0].index_select(0, sorted), edges[1].index_select(0, sorted), free);

        const auto p = network->forward(m, gradient, {at("last_gradient"), at("last_update"), at("log_scale")});
        check(distance(p.update, at("update") * free) < 1e-5, "the authors' update", distance(p.update, at("update") * free));
        check(distance(p.log_scale, at("new_log_scale")) < 1e-6, "the authors' scale", distance(p.log_scale, at("new_log_scale")));

        const auto out = ml::output_gradients(m, p, at("loss_gradient"), /*normalize=*/true);
        torch::autograd::backward({p.direction, p.log_scale_step}, {out.direction, out.log_scale_step});
        double worst = 0;
        for (const auto &q : network->named_parameters()) worst = std::max(worst, distance(q.value().grad(), at("grad." + q.key())));
        check(worst < 1e-4, "the authors' training gradients, the worst parameter", worst);
    }

    torch::Tensor network_update(ml::Network &network, const ml::PackedMeshes &m, const torch::Tensor &gradient, const ml::History &history) {
        return network->forward(m, gradient.to(torch::kFloat32), history).update;
    }

    /// The same iterations through both, from the same history each time. The kernels multiply in half
    /// precision, whose rounding is 5e-4: the measure is LibTorch in single precision with rounded weights.
    void test_fused(const char *const weights) {
        if (!torch::cuda::is_available()) {
            printf("skip  the fused kernels: no CUDA device\n");
            return;
        }
        torch::NoGradGuard  no_grad;
        const torch::Device cuda(torch::kCUDA);
        auto                network = weights ? ml::load_weights(weights) : random_network();
        network->to(cuda);
        // What rounding the weights alone does to an update, for scale.
        auto rounded = weights ? ml::load_weights(weights) : random_network();
        rounded->to(cuda);
        for (auto &p : rounded->parameters()) p.copy_(p.to(torch::kFloat16));
        torch::manual_seed(5);
        // Less than a tile of 16, a full one, blocks with a rest, several blocks in every kernel.
        for (const int64_t n : {5, 16, 153, 5000}) {
            auto       a     = torch::randint(n, {4 * n}), b = torch::randint(n, {4 * n});
            const auto self  = torch::arange(n);
            const auto key   = std::get<0>(at::_unique(torch::cat({a * n + b, b * n + a, self * n + self})));
            const auto free  = (torch::rand({n, 3}) > 0.1).to(torch::kFloat32);
            auto       m     = ml::PackedMeshes::create(key.div(n, "floor"), key.remainder(n), free);
            for (auto *t : {&m.neighbours, &m.inverse_degree, &m.mesh_of_node, &m.membership, &m.free, &m.inverse_free_dofs, &m.inverse_nodes}) {
                *t = t->to(cuda);
            }
            auto fused = ml::FusedNetwork::create(network, m, cuda);
            check(fused != nullptr, "the fused kernels take the network", (double)n);
            if (!fused) return;

            auto   history = network->initial_history(m);
            double update = 0, scale = 0, norm = 0, moved = 0, rounding = 0;
            bool   exact  = true;
            const ml::FusedLimits limits{0, 0, 1e30, 10};
            for (int it = 0; it < 6; ++it) {
                // SFEM's gradient is float64 or float32, with any units.
                const auto type     = it % 2 ? torch::kFloat32 : torch::kFloat64;
                const auto gradient = torch::randn({n, 3}, torch::TensorOptions(type).device(cuda)) * std::pow(1e3, it - 2);
                const auto expected = network->forward(m, gradient.to(torch::kFloat32), history);
                const auto x        = torch::ones({n, 3}, torch::TensorOptions(type).device(cuda));
                torch::cuda::synchronize();
                fused->begin(m, history, limits);
                fused->judge(gradient, ml::FusedJudged::START);
                const double found = fused->wait().norm;
                fused->step(x);
                fused->judge(gradient, ml::FusedJudged::ITERATION);
                fused->wait();
                const auto &next = fused->history();
                update              = std::max(update, distance(next.last_update, expected.update));
                scale               = std::max(scale, (next.log_scale - expected.log_scale).abs().max().item<double>());
                moved               = std::max(moved, distance(x, 1 + expected.update.to(type)));
                norm                = std::max(norm, std::abs(found / (gradient * m.free).norm().item<double>() - 1));
                const auto coarse   = network_update(rounded, m, gradient, history);
                rounding            = std::max(rounding, distance(coarse, expected.update));
                exact = exact && torch::equal(next.last_gradient, (gradient.to(torch::kFloat32) * m.free));
                history             = {next.last_gradient.clone(), expected.update, expected.log_scale};
            }
            const std::string name = "fused against LibTorch, " + std::to_string(n) + " nodes: ";
            // Half precision moves a badly conditioned input's update by up to a few percent, whoever computes it.
            check(update < std::max(5e-3, 2 * rounding), (name + "the update").c_str(), update);
            check(scale < std::max(5e-3, 2 * rounding), (name + "the log of the scale").c_str(), scale);
            printf("      with only the weights rounded: %.3e\n", rounding);
            check(moved < 1e-4, (name + "the iterate").c_str(), moved);
            check(norm < 1e-6, (name + "the residual's norm").c_str(), norm);
            check(exact, (name + "the gradient it remembers").c_str(), 0);
        }
    }

    /// One graph and launches one by one are the same iterations, whatever ends them, and leave the same history.
    void test_recorded() {
        if (!torch::cuda::is_available() || default_device_stream() == nullptr) {
            printf("skip  the recorded iterations: no CUDA device\n");
            return;
        }
        torch::NoGradGuard  no_grad;
        const torch::Device cuda(torch::kCUDA);
        auto                pg = playground(8, {"execution_space=device"});
        auto                f  = pg->function();
        const auto          n  = f->space()->n_dofs();
        const auto          x  = torch::from_blob(pg->solution()->data(), {n}, torch::TensorOptions(torch::CppTypeToScalarType<real_t>::value).device(cuda));
        pg->scheme()->begin_step(0, 0.01);
        x.zero_();
        check(!f->gradient_recordable() ? false : true, "the function's gradient can be recorded", 0);

        struct Run {
            NonlinearReport     report[2];
            std::vector<double> norms;
            std::vector<int>    halvings;
            torch::Tensor       x;
            ml::History         history;
            int                 loops{0};
        };
        const auto run = [&](const bool recorded, ml::NeuralSolverOptions options, const double length) {
            auto network = random_network();
            network->direction_head[2]->as<torch::nn::Linear>()->weight.mul_(length);
            network->scale_head[2]->as<torch::nn::Linear>()->weight.mul_(length);
            network->to(cuda);
            options.recorded = recorded;
            auto solver      = ml::NeuralSolver::create(f, network, cuda, options);
            Run  ret;
            check(solver->fused(), "the solver takes the fused kernels", 0);
            solver->add_monitor([&](const ml::NeuralIteration &i) {
                ret.norms.push_back(i.residual);
                ret.halvings.push_back(i.halvings);
            });
            // Twice: the second updates the first one's graph, and starts from its history.
            for (auto &report : ret.report) {
                x.zero_();
                report = solver->solve({}, pg->solution()->data());
            }
            ret.x       = x.clone();
            ret.history = solver->history();
            ret.loops   = solver->recorded_loops();
            return ret;
        };
        ml::NeuralSolverOptions options;
        options.max_it            = 7;
        options.divergence_factor = 1e30;
        const auto compare = [&](const char *const name, const double length, const NonlinearReport::Status expected) {
            const auto a = run(true, options, length), b = run(false, options, length);
            const std::string head = std::string("one graph against one by one, ") + name + ": ";
            bool same = a.norms.size() == b.norms.size() && a.halvings == b.halvings;
            double norms = 0;
            for (size_t i = 0; same && i < a.norms.size(); ++i) {
                if (std::isfinite(b.norms[i]) || std::isfinite(a.norms[i])) norms = std::max(norms, std::abs(a.norms[i] / b.norms[i] - 1));
            }
            for (int s = 0; s < 2; ++s) {
                same = same && a.report[s].status == expected && b.report[s].status == expected && a.report[s].iterations == b.report[s].iterations;
            }
            check(same, (head + "the iterations and how they end").c_str(), a.report[1].iterations);
            check(a.loops >= 2 && b.loops == 0, (head + "graphs launched").c_str(), a.loops);
            // The gradient's sums on the device have no fixed order.
            check(norms < 1e-4, (head + "the norms").c_str(), norms);
            if (a.report[1].iterations) check(distance(a.x, b.x) < 1e-4, (head + "the iterate").c_str(), distance(a.x, b.x));
            check((a.history.log_scale - b.history.log_scale).abs().max().item<double>() < 1e-4, (head + "the history").c_str(), 0);
            int most = 0;
            for (const int h : a.halvings) most = std::max(most, h);
            printf("      %d iterations, %d halvings at most, the last norm %.3e of the first\n", a.report[1].iterations, most, a.norms.back() / a.norms.front());
            return a;
        };
        using Status = NonlinearReport::Status;
        const auto all = compare("all iterations", 1, Status::ITERATIONS_DONE);
        // Between the norms that were met, so the stop falls inside the run.
        options.divergence_factor = 0.5 * (all.norms[2] + all.norms[3]) / all.norms[0];
        printf("      norms:");
        for (const double v : all.norms) printf(" %.4e", v);
        printf("\n");
        if (all.norms[3] > all.norms[2]) compare("diverging", 1, Status::DIVERGED);
        options.divergence_factor = 1e30;
        options.atol              = 1e30;
        compare("converged at the start", 1, Status::CONVERGED);
        options.atol             = 1e-9;
        options.fixed_iterations = false;
        compare("a cap that is a failure", 1, Status::MAX_IT);
        options.fixed_iterations = true;
        options.max_it           = 12;
        options.max_halvings     = 40;
        compare("elements inverted on the way", 60, Status::ITERATIONS_DONE);
    }

    void test_solver() {
        auto                    pg = playground(4);
        const auto              n  = pg->function()->space()->n_dofs();
        ml::NeuralSolverOptions options;
        options.max_it = 3;
        auto untrained = ml::NeuralSolver::create(pg->function(), ml::Network(), torch::kCPU, options);
        pg->stepper().set_solver(untrained);
        check(pg->run() == SFEM_SUCCESS, "the Playground runs with the solver in Newton's place", 0);

        torch::NoGradGuard no_grad;
        const auto         x = torch::from_blob(pg->solution()->data(), {n}, torch::CppTypeToScalarType<real_t>::value);
        check(x.abs().max().item<double>() == 0, "the untrained network stands still", x.abs().max().item<double>());

        // An unreachable tolerance under a cap fails; the next solve must then repeat it exactly.
        options.fixed_iterations = false;
        auto solver              = ml::NeuralSolver::create(pg->function(), random_network(), torch::kCPU, options);
        pg->scheme()->begin_step(0, 0.01);
        x.zero_();
        const auto first = solver->solve({}, pg->solution()->data());
        const auto after = x.clone();
        x.zero_();
        const auto second = solver->solve({}, pg->solution()->data());
        check(first.status == NonlinearReport::Status::MAX_IT && second.status == first.status, "a capped solve is not accepted", first.final_measure);
        // To rounding: threads sum the gradient in no fixed order.
        check(distance(x, after) < 1e-5 && after.norm().item<double>() > 0, "a failed solve leaves the history as it was", distance(x, after));
    }

    // Newton after the network meets the tolerance Newton alone meets, measured from the step's start,
    // and a network that only does harm costs time, not the step.
    void test_cascade() {
        auto       pg = playground(4);
        const auto f  = pg->function();
        const auto n  = f->space()->n_dofs();
        const auto x  = torch::from_blob(pg->solution()->data(), {n}, torch::CppTypeToScalarType<real_t>::value);
        const auto newton_of = [&](const double rtol) {
            NewtonOptions options;
            options.rtol = rtol;
            return std::make_shared<NewtonSolver>(f, UnconstrainedStep::create(f, EXECUTION_SPACE_HOST), options);
        };
        pg->scheme()->begin_step(0, 0.01);
        x.zero_();
        const auto alone = newton_of(1e-8)->solve({}, pg->solution()->data());
        const auto exact = x.clone();
        check(alone.converged(), "Newton alone converges", alone.final_measure / alone.reference);

        ml::NeuralSolverOptions options;
        options.max_it = 2;
        for (const bool harmful : {false, true}) {
            auto network = harmful ? random_network() : ml::Network();
            if (harmful) {
                // Any step this long raises the energy.
                torch::NoGradGuard no_grad;
                for (auto &p : network->parameters()) p.mul_(20);
            }
            auto newton  = newton_of(1e-8);
            auto cascade = ml::CascadeSolver::create(f, ml::NeuralSolver::create(f, network, torch::kCPU, options), newton);
            x.zero_();
            const auto report = cascade->solve({}, pg->solution()->data());
            const std::string name = harmful ? "cascade, a harmful network: " : "cascade, an idle network: ";
            check(report.converged() && distance(x, exact) < 1e-7, (name + "Newton's solution").c_str(), distance(x, exact));
            check(std::abs(report.reference / alone.reference - 1) < 1e-10, (name + "the start's reference").c_str(), report.reference / alone.reference);
            check(newton->options().rtol == 1e-8 && newton->options().atol == NewtonOptions().atol, (name + "Newton's options stand").c_str(), 0);
            check(cascade->stats().discarded + cascade->stats().restarted == (harmful ? 1 : 0), (name + "states dropped").c_str(), cascade->stats().discarded);
        }
    }

    /// Newton, noting the residual each step starts from.
    class Starts final : public NonlinearSolver {
    public:
        Starts(NewtonSolver &newton, std::vector<double> &first) : newton_(newton), first_(first) {}
        NonlinearReport solve(const StepContext &context, real_t *const x) override {
            const auto report = newton_.solve(context, x);
            first_.push_back(report.reference);
            return report;
        }
        int commit(const real_t *const x) override { return newton_.commit(x); }

    private:
        NewtonSolver        &newton_;
        std::vector<double> &first_;
    };

    void test_step_start() {
        // Nothing holds the body: it falls rigidly, v_k = exp(-c dt) v_{k-1} + g dt.
        const double dt = 0.01, rate = 8, keep = std::exp(-rate * dt), g = -9.81;
        for (const char *const mode : {"inertial", "gravity", "adaptive"}) {
            char yaml[2048];
            snprintf(yaml, sizeof(yaml), CASE, 2);
            std::string text = yaml;
            const auto  from = text.find("dirichlet_conditions"), to = text.find("regime");
            text.erase(from, to - from);
            auto config = ElasticityCase::parse(text, ".", {"time.steps=3"});
            auto pg     = Playground::create(Communicator::world(), *config);

            std::vector<double> first;
            pg->stepper().set_solver(std::make_shared<Starts>(pg->newton(), first));
            ml::set_step_start(*pg, {mode, rate, {0, 0, g}});
            check(pg->run() == SFEM_SUCCESS, "a free fall runs", 0);
            double u = 0, v = 0;
            for (int k = 0; k < 3; ++k) {
                v = keep * v + g * dt;
                u += dt * v;
            }
            const std::string name = std::string("a damped free fall, start ") + mode;
            check(std::abs(pg->solution()->data()[2] / u - 1) < 1e-6, (name + ": the displacement").c_str(), pg->solution()->data()[2] / u - 1);
            // gravity starts at the solution, adaptive once it has seen a step.
            const double ratio = first[1] / first[0];
            const bool   right = !strcmp(mode, "inertial") ? std::abs(ratio - 1) < 1e-6 : !strcmp(mode, "gravity") ? first[1] < 1e-3 * 9.81 * 1000 * 0.25 : ratio < 1e-3;
            check(right, (name + ": the second step's first residual").c_str(), first[1]);
        }
    }

    void test_muon() {
        torch::manual_seed(4);
        // Newton-Schulz as Muon uses it brings the singular values near 1, not to 1.
        const auto s = torch::linalg_svdvals(ml::Muon::orthogonalize(torch::randn({96, 384})));
        check(s.min().item<double>() > 0.5 && s.max().item<double>() < 1.5, "Muon's update is near orthogonal", s.min().item<double>());
    }
}  // namespace

int main(int argc, char *argv[]) {
    auto ctx = sfem::initialize(argc, argv);
    check(ml::Network()->n_parameters() > 0, "parameters", (double)ml::Network()->n_parameters());
    test_unsupported_cases();
    test_engineering_parameters();
    test_loss_gradient();
    test_graph();
    test_packing();
    test_weights(argc > 1 ? argv[1] : nullptr);
    if (argc > 2) test_reference(argv[1], argv[2]);
    test_fused(argc > 1 ? argv[1] : nullptr);
    test_recorded();
    test_solver();
    test_cascade();
    test_step_start();
    test_muon();
    printf("%d failures\n", failures);
    return failures != 0;
}
