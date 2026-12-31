// The playground with a rigid obstacle: a free block dropped onto a hemisphere.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Playground.hpp"
#include "sfem_playground_test_history.hpp"
#include "sfem_test.hpp"
#include "sfem_unprojected_test_material.hpp"

namespace {
    const char *const DROP = R"(
mesh:
  box: {n: [4, 4, 4], min: [0, 0, 0.05], max: [2, 1, 1]}
  packed: false
material:
  type: MooneyRivlinProny
  C10: 4000
  C01: 2000
  K: 160000
  relaxation: {iso: {prony: [{g: 0.15, tau: 0.1}, {g: 0.15, tau: 1.0}, {g: 0.10, tau: 10.0}, {g: 0.05, tau: 100.0}]}}
loads:
  body_force: {density: 10, g: [0, 0, -9.81]}
contact: {backend: node_sdf, nodes: skin, obstacle: {direction: z, shape: {type: hemisphere, plane: 0}}}
regime: dynamic
dynamics: {scheme: newmark, density: 10}
time: {dt: 0.01, t_end: 0.3}
solver: {newton: {max_it: 19, atol: 1e-8, rtol: 1e-9, verbose: false}}
output:
  probes: [{type: contact}]
)";

    std::unique_ptr<sfem::Playground> assemble(const char *yaml, std::vector<std::string> overrides) {
        // The residual's rounding in float32 is up to 1e-5 of the reference.
        if (sizeof(real_t) == 4) overrides.insert(overrides.begin(), {"solver.newton.atol=1e-6", "solver.newton.rtol=1e-5"});
        auto config = sfem::ElasticityCase::parse(yaml, "", overrides);
        if (!config) return nullptr;
        return sfem::Playground::create(sfem::Communicator::world(), *config);
    }
}  // namespace

// Every step converges on KKT. The block falls 0.05 in free flight, so it first touches at
// t = sqrt(0.1 / 9.81) ~ 0.101; then the obstacle pushes it up, its reaction on the block along
// +z. Under Newmark (stabilised) and under BDF2.
int test_block_lands_on_the_hemisphere() {
    for (const std::string scheme : {"newmark", "bdf2"}) {
        const std::string csv = "test_block_lands_on_the_hemisphere_" + scheme + ".csv";
        auto              pg  = assemble(DROP, {"dynamics.scheme=" + scheme, "output.history_csv=" + csv});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

        auto   rows  = sfem::test::read_history(csv);
        double first = -1, impulse = 0;
        for (auto &row : rows) {
            if (row["status"] < 0) continue;
            if (row["touched"] > 0 && first < 0) first = row["t"];
            impulse += row["reaction_z"] * row["dt"];
        }
        printf("  %s: first contact at t = %g, impulse along z %g\n", scheme.c_str(), first, impulse);
        SFEM_TEST_ASSERT(first > 0.09 && first < 0.13);
        SFEM_TEST_ASSERT(impulse > 0);
        std::remove(csv.c_str());
    }
    return SFEM_TEST_SUCCESS;
}

// BDF2 retries a failed step at half its length, then grows the steps back at most twofold, the
// ratio its variable-step formula is stable for: the block dropped at dt 0.08 (which BDF2 takes
// whole) with Newton cut at two iterations, so that steps fail and are shortened.
int test_bdf2_steps_grow_back_twofold() {
    const std::string csv = "test_bdf2_steps_grow_back_twofold.csv";
    // In float32 the residual of these long steps is rounded at 1e-4 of the first one: a tolerance above it, which
    // two iterations reach at dt 0.08 but not at twice that.
    const bool   single = sizeof(real_t) == 4;
    const double dt     = single ? 0.16 : 0.08;
    auto         pg     = assemble(DROP,
                                   {"dynamics.scheme=bdf2", "time.dt=" + std::to_string(dt), "time.t_end=0.48", "solver.newton.max_it=2",
                                    single ? "solver.newton.rtol=3e-4" : "solver.newton.rtol=1e-9", "output.history_csv=" + csv});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    double last = 0, shortest = 1;
    int    steps = 0;
    for (auto &row : sfem::test::read_history(csv)) {
        if (row["status"] < 0 || row["step"] < 1) continue;
        if (last > 0) SFEM_TEST_ASSERT(row["dt"] <= 2 * last * (1 + sfem::test::tol(1e-12, 1e-5)));
        shortest = std::min(shortest, row["dt"]);
        last     = row["dt"];
        steps++;
    }
    printf("  %d steps, the shortest %g, the last %g\n", steps, shortest, last);
    SFEM_TEST_ASSERT(shortest < dt * 0.75);
    std::remove(csv.c_str());
    return SFEM_TEST_SUCCESS;
}

#ifdef SFEM_ENABLE_CUDA
// The same drop on the device: the contact, the QP and the time scheme there, and the run the
// host's to rounding.
int test_device_matches_host() {
    double first[2] = {-1, -1}, impulse[2] = {0, 0};
    int    newton[2] = {0, 0};
    for (int device = 0; device < 2; ++device) {
        const std::string csv = std::string("test_device_matches_host_") + (device ? "device" : "host") + ".csv";
        auto              pg  = assemble(DROP, {"output.history_csv=" + csv, std::string("execution_space=") + (device ? "device" : "host")});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        for (auto &row : sfem::test::read_history(csv)) {
            if (row["status"] < 0) continue;
            if (row["touched"] > 0 && first[device] < 0) first[device] = row["t"];
            impulse[device] += row["reaction_z"] * row["dt"];
            newton[device] += (int)row["newton"];
        }
        std::remove(csv.c_str());
    }
    printf("  host: contact at %g, impulse %.12g, %d Newton; device: contact at %g, impulse %.12g, %d Newton\n",
           first[0], impulse[0], newton[0], first[1], impulse[1], newton[1]);
    SFEM_TEST_ASSERT(first[0] == first[1]);
    // Host and device round differently, and in float32 each is 1e-5 to 1e-4 from the impulse in double.
    SFEM_TEST_ASSERT(std::abs(impulse[1] - impulse[0]) <= sfem::test::tol(1e-6, 7e-5) * std::abs(impulse[0]));
    return SFEM_TEST_SUCCESS;
}
#endif

// The drop with the tangent stored in single precision (solver.linear.storage_bytes 4): the
// material's, the inertia's and the obstacle curvature's shares assembled into floats, on the host
// and the device. The Newton residual stays in double, so every step converges as in double, and
// the contact is the same to float's rounding.
int test_single_precision_tangent() {
#if SFEM_REAL_T_IS_FLOAT32
    return SFEM_TEST_SUCCESS;
#else
    struct Run {
        const char *space;
        int         bytes;
    };
    std::vector<Run> runs = {{"host", 8}, {"host", 4}};
#ifdef SFEM_ENABLE_CUDA
    runs.push_back({"device", 4});
#endif
    std::vector<double> first(runs.size(), -1), impulse(runs.size(), 0);
    for (size_t k = 0; k < runs.size(); ++k) {
        const std::string csv = std::string("test_single_precision_tangent_") + runs[k].space + std::to_string(runs[k].bytes) + ".csv";
        auto pg = assemble(DROP, {"output.history_csv=" + csv, std::string("execution_space=") + runs[k].space,
                                  "solver.linear.storage_bytes=" + std::to_string(runs[k].bytes)});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        for (auto &row : sfem::test::read_history(csv)) {
            if (row["status"] < 0) continue;
            if (row["touched"] > 0 && first[k] < 0) first[k] = row["t"];
            impulse[k] += row["reaction_z"] * row["dt"];
        }
        std::remove(csv.c_str());
        printf("  %s, %d bytes: contact at %g, impulse %.12g\n", runs[k].space, runs[k].bytes, first[k], impulse[k]);
    }
    for (size_t k = 1; k < runs.size(); ++k) {
        SFEM_TEST_ASSERT(first[k] == first[0]);
        SFEM_TEST_ASSERT(std::abs(impulse[k] - impulse[0]) <= 1e-6 * std::abs(impulse[0]));
    }
    return SFEM_TEST_SUCCESS;
#endif
}

// The drop with the QP's tangent applied term by term (ObstacleTangent): the material through its
// stored tangent (solver.linear.format INEXACT), the obstacle's curvature as blocks. In double the
// run is the assembled one's to rounding; in half precision to the store's. On the device too,
// against the host's assembled run.
int test_composed_tangent() {
    struct Run {
        const char *name;
        const char *inexact;  // INEXACT's options, or SELL's (`solver.linear.sell`)
        double      tol;
        const char *space;
        const char *format = "INEXACT";
    };
    std::vector<Run> runs = {{"BSR", "", 0, "host"},
                             {"points f64", "{store: points, encoding: f64}", 1e-6, "host"},
                             {"element_matrix f64", "{store: element_matrix, encoding: f64}", 1e-6, "host"},
                             {"points f16", "{store: points, encoding: f16}", 1e-3, "host"},
                             {"bsr f16", "{store: bsr, encoding: f16}", 1e-3, "host"},
                             {"SELL f32", "{encoding: f32}", 1e-5, "host", "SELL"},
                             {"SELL f16", "{encoding: f16}", 1e-3, "host", "SELL"},
                             // The inertia beside the stored material tangent: fused into its pass (the
                             // default, above) or a pass of its own.
                             {"bsr f16 separate", "{store: bsr, encoding: f16, inertia: separate}", 1e-3, "host"},
                             {"SELL f16 separate", "{encoding: f16, inertia: separate}", 1e-3, "host", "SELL"}};
#ifdef SFEM_ENABLE_CUDA
    runs.push_back({"device points f64", "{store: points, encoding: f64}", 1e-6, "device"});
    runs.push_back({"device element_matrix f64", "{store: element_matrix, encoding: f64}", 1e-6, "device"});
    runs.push_back({"device points i8md", "{store: points, encoding: i8md}", 1e-2, "device"});
    runs.push_back({"device bsr f16", "{store: bsr, encoding: f16}", 1e-3, "device"});
    runs.push_back({"device SELL f32", "{encoding: f32}", 1e-5, "device", "SELL"});
    runs.push_back({"device SELL f16", "{encoding: f16}", 1e-3, "device", "SELL"});
    runs.push_back({"device bsr f16 separate", "{store: bsr, encoding: f16, inertia: separate}", 1e-3, "device"});
    runs.push_back({"device SELL f16 separate", "{encoding: f16, inertia: separate}", 1e-3, "device", "SELL"});
#endif
    std::vector<double> first(runs.size(), -1), impulse(runs.size(), 0);
    std::vector<int>    newton(runs.size(), 0), qp(runs.size(), 0);
    for (size_t k = 0; k < runs.size(); ++k) {
        const std::string        csv       = "test_composed_tangent.csv";
        std::vector<std::string> overrides = {"output.history_csv=" + csv, std::string("execution_space=") + runs[k].space};
        if (k > 0) {
            const bool sell = std::string(runs[k].format) == "SELL";
            overrides.push_back(std::string("solver.linear.format=") + runs[k].format);
            overrides.push_back(std::string(sell ? "solver.linear.sell=" : "solver.linear.inexact=") + runs[k].inexact);
        }
        auto pg = assemble(DROP, overrides);
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        for (auto &row : sfem::test::read_history(csv)) {
            if (row["status"] < 0) continue;
            if (row["touched"] > 0 && first[k] < 0) first[k] = row["t"];
            impulse[k] += row["reaction_z"] * row["dt"];
            newton[k] += (int)row["newton"];
            qp[k] += (int)row["linear"];
        }
        std::remove(csv.c_str());
        printf("  %-25s contact at %g, impulse %.12g, %d Newton, %d QP iterations\n", runs[k].name, first[k], impulse[k], newton[k], qp[k]);
    }
    for (size_t k = 1; k < runs.size(); ++k) {
        SFEM_TEST_ASSERT(first[k] == first[0]);
        SFEM_TEST_ASSERT(std::abs(impulse[k] - impulse[0]) <=
                         std::max(real_t(runs[k].tol), sfem::test::tol(0, 1e-4)) * std::abs(impulse[0]));
    }
    return SFEM_TEST_SUCCESS;
}

// The memory probe's ledger: per tangent format the bytes of its numbers, in the order of their
// widths, the BSR's index arrays only with BSR, and work vectors only with a composed tangent.
int test_memory_probe() {
    struct Run {
        const char *name;
        const char *format;
        const char *inexact;
        int         storage_bytes;
    };
    const int full   = sizeof(real_t);
    const Run runs[] = {{"BSR", "BSR", "", full},
                        {"BSR f32", "BSR", "", 4},
                        {"points f16", "INEXACT", "{store: points, encoding: f16}", full},
                        {"element_matrix i8pair", "INEXACT", "{store: element_matrix, encoding: i8pair}", full}};
    double values[4] = {0}, structure[4] = {0}, work[4] = {0}, mesh[4] = {0}, step[4] = {0};
    for (int k = 0; k < 4; ++k) {
        const std::string        csv       = "test_memory_probe.csv";
        std::vector<std::string> overrides = {"output.history_csv=" + csv,
                                              "time.t_end=0.02",
                                              "output.probes=[{type: contact}, {type: memory}]",
                                              std::string("solver.linear.format=") + runs[k].format,
                                              "solver.linear.storage_bytes=" + std::to_string(runs[k].storage_bytes)};
        if (runs[k].inexact[0]) overrides.push_back(std::string("solver.linear.inexact=") + runs[k].inexact);
        auto pg = assemble(DROP, overrides);
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto rows = sfem::test::read_history(csv);
        SFEM_TEST_ASSERT(!rows.empty());
        auto &last   = rows.back();
        values[k]    = last["bytes_tangent_values"];
        structure[k] = last["bytes_tangent_structure"];
        work[k]      = last["bytes_tangent_work"];
        mesh[k]      = last["bytes_mesh"];
        step[k]      = last["bytes_step"];
        std::remove(csv.c_str());
        printf("  %-22s values %g, structure %g, work %g, mesh %g, step %g bytes\n", runs[k].name, values[k], structure[k], work[k], mesh[k], step[k]);
    }
    SFEM_TEST_ASSERT(full == 4 ? values[0] == values[1] : values[0] > values[1]);
    SFEM_TEST_ASSERT(values[1] > values[2] && values[1] > values[3]);
    SFEM_TEST_ASSERT(structure[0] > 0 && structure[0] == structure[1] && structure[2] == 0 && structure[3] == 0);
    SFEM_TEST_ASSERT(work[0] == 0 && work[1] == 0 && work[2] > 0 && work[3] > 0);
    for (int k = 0; k < 4; ++k) SFEM_TEST_ASSERT(mesh[k] > 0 && mesh[k] == mesh[0] && step[k] > 0);
    return SFEM_TEST_SUCCESS;
}

// The QP capped at 8 iterations: MPRGP stops short, and the step is solved again with the curvature
// projected, then with the tangent's diagonal shifted. The composed tangent (in double) gets through
// the same way. Its MPRGP steps by the power method's estimate where the assembled one's take
// Gershgorin's bound, so 8 iterations end elsewhere and the steps are cut differently: the
// contact agrees, not the path.
int test_composed_tangent_fallback() {
    size_t steps[2]   = {0, 0};
    double impulse[2] = {0, 0};
    for (int composed = 0; composed < 2; ++composed) {
        const std::string        csv       = "test_composed_tangent_fallback.csv";
        std::vector<std::string> overrides = {"contact.node_sdf.qp.max_it=8", "time.t_end=0.12", "output.history_csv=" + csv};
        if (composed) {
            overrides.push_back("solver.linear.format=INEXACT");
            overrides.push_back("solver.linear.inexact={store: points, encoding: f64}");
        }
        auto pg = assemble(DROP, overrides);
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto rows       = sfem::test::read_history(csv);
        steps[composed] = rows.size();
        // history.csv counts the fallbacks: the curvature projected on every solve the cap stopped,
        // a shift only after it.
        int caps = 0, shifted = 0;
        for (auto &row : rows) {
            if (row["status"] >= 0) impulse[composed] += row["reaction_z"] * row["dt"];
            caps += (int)row["curvature_caps"];
            shifted += (int)row["shifted"];
            SFEM_TEST_ASSERT((row["shifted"] > 0) == (row["max_shift"] > 0));
        }
        printf("  %s: %d solves with the curvature projected, %d shifted\n", composed ? "composed" : "assembled", caps, shifted);
        SFEM_TEST_ASSERT(caps > 0 && shifted <= caps);
        std::remove(csv.c_str());
    }
    printf("  assembled: %zu rows, impulse %.12g; composed: %zu rows, impulse %.12g\n", steps[0], impulse[0], steps[1], impulse[1]);
    SFEM_TEST_ASSERT(std::abs(impulse[1] - impulse[0]) <= sfem::test::tol(1e-3, 1e-4) * std::abs(impulse[0]));
    return SFEM_TEST_SUCCESS;
}

// The ssmgc back-end on the same drop, linear and refined: in flight (t < 0.1) the body falls as it
// does with node_sdf, the two obstacle steps solving the same unconstrained problem.
int test_ssmgc_free_flight_matches_node_sdf() {
    const std::vector<std::string> linear = {"material={type: LinearElasticity, mu: 12000, lmbda: 152000}",
                                             "mesh.semistructured_level=2",
                                             "time.t_end=0.05",
                                             "output.probes=[{type: control_point, at: [1, 0.5, 0.05]}]"};
    double uz[2] = {0, 0};
    for (int backend = 0; backend < 2; ++backend) {
        const std::string csv = std::string("test_ssmgc_free_flight_") + (backend ? "ssmgc" : "node_sdf") + ".csv";
        auto overrides = linear;
        overrides.push_back(std::string("contact.backend=") + (backend ? "ssmgc" : "node_sdf"));
        overrides.push_back("output.history_csv=" + csv);
        auto pg = assemble(DROP, overrides);
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        for (auto &row : sfem::test::read_history(csv)) uz[backend] = row["uz"];
        std::remove(csv.c_str());
    }
    printf("  u_z at t = 0.05: node_sdf %.12g, ssmgc %.12g\n", uz[0], uz[1]);
    SFEM_TEST_ASSERT(uz[0] < -0.009);
    SFEM_TEST_ASSERT(std::abs(uz[1] - uz[0]) <= sfem::test::tol(1e-8, 1e-5) * std::abs(uz[0]));
    return SFEM_TEST_SUCCESS;
}

#ifdef SFEM_ENABLE_CUDA
// The ssmgc back-end through the landing on the device: the generated material's micro-element
// hierarchy, SSMGC and the step's contact loops there, every step's Newton count and the impulse
// the host's.
int test_ssmgc_device_matches_host() {
    const std::vector<std::string> linear = {"material={type: LinearElasticity, mu: 12000, lmbda: 152000}",
                                             "mesh.semistructured_level=2",
                                             "contact.backend=ssmgc",
                                             "time.t_end=0.15"};
    double              impulse[2] = {0, 0};
    std::vector<double> newton[2];
    for (int device = 0; device < 2; ++device) {
        const std::string csv = std::string("test_ssmgc_device_matches_host_") + (device ? "device" : "host") + ".csv";
        auto overrides = linear;
        overrides.push_back("output.history_csv=" + csv);
        overrides.push_back(std::string("execution_space=") + (device ? "device" : "host"));
        auto pg = assemble(DROP, overrides);
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        for (auto &row : sfem::test::read_history(csv)) {
            if (row["status"] < 0) continue;
            impulse[device] += row["reaction_z"] * row["dt"];
            newton[device].push_back(row["newton"]);
        }
        std::remove(csv.c_str());
    }
    printf("  ssmgc impulse: host %.12g, device %.12g\n", impulse[0], impulse[1]);
    SFEM_TEST_ASSERT(impulse[0] > 0);
    // In float32 the last iterations are at the residual's rounding, which the two do not share.
    SFEM_TEST_ASSERT(newton[0].size() == newton[1].size() && (sizeof(real_t) == 4 || newton[0] == newton[1]));
    SFEM_TEST_ASSERT(std::abs(impulse[1] - impulse[0]) <= sfem::test::tol(1e-6, 5e-5) * std::abs(impulse[0]));
    return SFEM_TEST_SUCCESS;
}
#endif

// SSMGC coarsens the material and the mesh: a nonlinear material, a mesh that is not refined, or
// the high-order basis is refused.
int test_ssmgc_refusals() {
    SFEM_TEST_ASSERT(assemble(DROP, {"contact.backend=ssmgc", "mesh.semistructured_level=2",
                                     "material={type: NeoHookeanOgden, mu: 12000, lmbda: 152000}"}) == nullptr);
    SFEM_TEST_ASSERT(assemble(DROP, {"contact.backend=ssmgc", "material={type: LinearElasticity}"}) == nullptr);
    SFEM_TEST_ASSERT(assemble(DROP, {"contact.backend=ssmgc", "material={type: LinearElasticity}", "mesh.semistructured_level=2",
                                     "mesh.basis=high_order"}) == nullptr);
    return SFEM_TEST_SUCCESS;
}

// A coarse free block that lands within one long step: SSMGC diverges until its residual overflows. The step fails and is
// cut, as with any solver, and the run reaches its end.
int test_ssmgc_divergence_cuts_the_step() {
    const std::string csv = "test_ssmgc_divergence_cuts_the_step.csv";
    auto              pg  = assemble(R"(
mesh: {box: {n: [3, 3, 3]}, semistructured_level: 4}
material: {type: LinearElasticity, mu: 1, lmbda: 4}
loads: {body_force: {density: 1, g: [0, 0, -10]}}
contact: {backend: ssmgc, obstacle: {direction: z, shape: {type: hemisphere, plane: 0}}}
regime: dynamic
dynamics: {scheme: newmark, density: 1}
time: {dt: 0.15, t_end: 0.3}
output: {probes: [{type: contact}]}
)",
                                     {"output.history_csv=" + csv});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    double most = 0, end = 0;
    for (auto &row : sfem::test::read_history(csv)) {
        most = std::max(most, row["attempts"]);
        end  = row["t"];
    }
    std::remove(csv.c_str());
    printf("  up to %g attempts a step, the last step at t = %g\n", most, end);
    // In float32 the solve on the projected curvature is good enough for the step.
    SFEM_TEST_ASSERT(most > (sizeof(real_t) == 8 ? 1 : 0));
    SFEM_TEST_ASSERT(std::abs(end - 0.3) < 1e-6);
    return SFEM_TEST_SUCCESS;
}

// A traction of 1 on a disc of the block's top face, radius 0.3 about its centre: the plane
// restricted by center and radius, so the obstacle carries pi 0.3^2 of load (to the staircase of
// the faces' barycentres), not the whole face's 1. A center without a radius is refused.
int test_disc_traction() {
    const char *const yaml = R"(
mesh:
  box: {n: [20, 20, 4]}
  sidesets:
    - {name: top, plane: {axis: z, at: max}}
    - {name: disc, plane: {axis: z, at: max, center: [0.5, 0.5, 1], radius: 0.3}}
material: {type: NeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: top, component: [0, 1], value: [0, 0]}
loads:
  neumann:
    - {type: sideset, format: name, name: disc, component: 2, value: -1}
contact: {backend: node_sdf, obstacle: {direction: z, shape: {type: plane, plane: 0}}}
regime: steady
solver: {newton: {verbose: false}}
output:
  probes: [{type: contact}]
)";
    std::string no_radius = yaml;
    no_radius.replace(no_radius.find(", radius: 0.3"), std::string(", radius: 0.3").size(), "");
    SFEM_TEST_ASSERT(assemble(no_radius.c_str(), {}) == nullptr);
    const std::string csv = "test_disc_traction.csv";
    auto              pg  = assemble(yaml, {"output.history_csv=" + csv});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    auto         rows = sfem::test::read_history(csv);
    const double disc = M_PI * 0.09;
    printf("  reaction_z %.6g, disc pi 0.3^2 = %.6g\n", rows[1]["reaction_z"], disc);
    SFEM_TEST_ASSERT(std::abs(rows[1]["reaction_z"] - disc) < 0.05 * disc);
    std::remove(csv.c_str());
    return SFEM_TEST_SUCCESS;
}

// A block clamped at its top whose base starts 0.1 inside a plane, with no load: at the default
// gap_tol Newton pushes it out onto the plane; with contact.node_sdf.gap_tol = 0.2, more than the
// penetration, the start is admissible and stays as it is.
int test_gap_tol() {
    const char *const yaml = R"(
mesh:
  box: {n: [4, 4, 4]}
  sidesets: [{name: top, plane: {axis: z, at: max}}]
material: {type: NeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: top, component: [0, 1, 2], value: [0, 0, 0]}
contact: {backend: node_sdf, obstacle: {direction: z, shape: {type: plane, plane: 0.1}}}
regime: quasi_static
time: {dt: 1, t_end: 1}
solver: {newton: {verbose: false}}
)";
    real_t lowest[2] = {1, 1};
    for (int loose = 0; loose < 2; ++loose) {
        auto pg = assemble(yaml, loose ? std::vector<std::string>{"contact.node_sdf.gap_tol=0.2"} : std::vector<std::string>{});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto       mesh = pg->function()->space()->mesh();
        const auto z    = mesh->points()->data()[2];
        const auto u    = pg->solution()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) lowest[loose] = std::min(lowest[loose], z[i] + u[i * 3 + 2]);
    }
    printf("  lowest point %.12g at the default gap_tol, %.12g at 0.2 (plane 0.1)\n", (double)lowest[0], (double)lowest[1]);
    SFEM_TEST_ASSERT(std::abs(lowest[0] - real_t(0.1)) < sfem::test::tol(1e-8, 5e-7));
    SFEM_TEST_ASSERT(lowest[1] == 0);
    return SFEM_TEST_SUCCESS;
}

// A block pressed onto a plane by a traction of 0.5 on its unit top face, held there only
// laterally: in a static step the obstacle's force is the whole reaction, and it balances the load,
// steady and quasi-static alike.
int test_static_reaction_balances_load() {
    const char *const yaml = R"(
mesh:
  box: {n: [4, 4, 4]}
  sidesets: [{name: top, plane: {axis: z, at: max}}]
material: {type: NeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: top, component: [0, 1], value: [0, 0]}
loads:
  neumann:
    - {type: sideset, format: name, name: top, component: 2, value: -0.5}
contact: {backend: node_sdf, obstacle: {direction: z, shape: {type: plane, plane: 0}}}
time: {dt: 1, t_end: 1}
solver: {newton: {verbose: false}}
output:
  probes: [{type: contact}]
)";
    for (const std::string regime : {"steady", "quasi_static"}) {
        const std::string csv = "test_static_reaction_" + regime + ".csv";
        auto              pg  = assemble(yaml, {"regime=" + regime, "output.history_csv=" + csv});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto rows = sfem::test::read_history(csv);
        SFEM_TEST_ASSERT(rows.size() == 2);
        printf("  %s: reaction_z %.12g (load 0.5)\n", regime.c_str(), rows[1]["reaction_z"]);
        SFEM_TEST_ASSERT(std::abs(rows[1]["reaction_z"] - 0.5) < sfem::test::tol(1e-8, 3e-5));
        std::remove(csv.c_str());
    }
    // The same with the QP's tangent applied term by term, its constrained rows the identity: the
    // material matrix-free, and through its stored tangent.
    for (const std::string format : {"MF", "INEXACT"}) {
        const std::string csv = "test_static_reaction_" + format + ".csv";
        auto              pg  = assemble(yaml, {"regime=steady", "solver.linear.format=" + format,
                                               "solver.linear.inexact={store: points, encoding: f64}", "output.history_csv=" + csv});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto rows = sfem::test::read_history(csv);
        printf("  %s: reaction_z %.12g (load 0.5)\n", format.c_str(), rows[1]["reaction_z"]);
        SFEM_TEST_ASSERT(std::abs(rows[1]["reaction_z"] - 0.5) < sfem::test::tol(1e-8, 3e-5));
        std::remove(csv.c_str());
    }
    // Under inertia, loaded at once, the block rings and the scheme's dissipation settles it: then
    // the obstacle's force is the load. BDF2's reaction is the force; damped Newmark's force is 2
    // beta of its reaction (ContactStabilisedNewmarkScheme).
    const std::vector<std::vector<std::string>> dynamic = {
            {"dynamics={scheme: bdf2, density: 1}"},
            {"dynamics={scheme: newmark, density: 1, gamma: 0.6, beta: 0.3025}"},
    };
    for (const auto &scheme : dynamic) {
        const std::string csv       = "test_static_reaction_dynamic.csv";
        auto              overrides = scheme;
        overrides.insert(overrides.end(), {"regime=dynamic", "time={dt: 1, t_end: 120}", "output.history_csv=" + csv});
        auto pg = assemble(yaml, overrides);
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto rows = sfem::test::read_history(csv);
        printf("  %s: reaction_z %.12g after %zu steps (load 0.5)\n", scheme[0].c_str(), rows.back()["reaction_z"], rows.size() - 1);
        SFEM_TEST_ASSERT(std::abs(rows.back()["reaction_z"] - 0.5) < sfem::test::tol(1e-6, 3e-5));
        std::remove(csv.c_str());
    }
    return SFEM_TEST_SUCCESS;
}

// A block clamped at its top whose base starts 0.1 inside a plane: the release lets it out in four
// quasi-static steps, each a converged equilibrium; at the end the base rests on the plane.
int test_release_from_penetration() {
    const char *const yaml = R"(
mesh:
  box: {n: [4, 4, 4]}
  sidesets: [{name: top, plane: {axis: z, at: max}}]
material: {type: NeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: top, component: [0, 1, 2], value: [0, 0, 0]}
contact:
  backend: node_sdf
  obstacle:
    direction: z
    shape: {type: plane, plane: 0.1}
  node_sdf:
    release: {type: linear_ramp, start_time: 0, end_time: 1, start_value: 0, end_value: 1}
regime: quasi_static
time: {dt: 0.25, t_end: 1, max_cutbacks: 4}
solver: {newton: {verbose: false}}
)";
    auto pg = assemble(yaml, {});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    auto       mesh   = pg->function()->space()->mesh();
    const auto z      = mesh->points()->data()[2];
    const auto u      = pg->solution()->data();
    real_t     lowest = 1;
    for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) lowest = std::min(lowest, z[i] + u[i * 3 + 2]);
    printf("  lowest point %.12g (plane 0.1)\n", (double)lowest);
    SFEM_TEST_ASSERT(std::abs(lowest - real_t(0.1)) < sfem::test::tol(1e-8, 5e-7));
    return SFEM_TEST_SUCCESS;
}

// Utopia's scheme: the box 10% inside the plane, pushed out at once by four Newton steps damped by
// 0.8, the obstacle's curvature left out. The four steps end the solve: the plane's gap is linear,
// so each step's QP puts the box on it and 0.2^4 of the penetration is left. Without
// fixed_iterations the same four steps are a failed solve. A QP its max_it stops is the step: no
// retry, so the QP's iterations stay within its cap.
int test_utopia_scheme() {
    const char *const yaml = R"(
mesh:
  box: {n: [4, 4, 4]}
  sidesets: [{name: top, plane: {axis: z, at: max}}]
material: {type: NeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: top, component: [0, 1, 2], value: [0, 0, 0]}
contact:
  backend: node_sdf
  obstacle:
    direction: z
    shape: {type: plane, plane: 0.1}
  node_sdf:
    curvature: false
regime: steady
solver: {newton: {max_it: 4, fixed_iterations: true, verbose: false, line_search: {rule: damped, damping: 0.8}}}
)";
    SFEM_TEST_ASSERT(assemble(yaml, {"solver.newton.fixed_iterations=false"})->run() != SFEM_SUCCESS);

    auto pg = assemble(yaml, {});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    auto       mesh   = pg->function()->space()->mesh();
    const auto z      = mesh->points()->data()[2];
    const auto u      = pg->solution()->data();
    real_t     lowest = 1;
    for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) lowest = std::min(lowest, z[i] + u[i * 3 + 2]);
    printf("  lowest point after four damped steps %.12g (expected %.12g)\n", (double)lowest, 0.1 - 0.1 * 0.0016);
    SFEM_TEST_ASSERT(std::abs(lowest - real_t(0.1 - 0.1 * 0.0016)) < sfem::test::tol(1e-8, 5e-7));

    const std::string history = "sfem_utopia_scheme_history.csv";
    auto capped = assemble(yaml, {"contact.node_sdf.qp={max_it: 2, accept_capped: true}", "output.history_csv=" + history});
    SFEM_TEST_ASSERT(capped != nullptr);
    SFEM_TEST_ASSERT(capped->run() == SFEM_SUCCESS);
    int linear = 0;
    for (auto &row : sfem::test::read_history(history)) {
        if (row["status"] >= 0) linear += (int)row["linear"];
    }
    printf("  QP iterations with max_it 2: %d over four steps\n", linear);
    SFEM_TEST_ASSERT(linear > 0 && linear <= 4 * 2);
    std::remove(history.c_str());
    return SFEM_TEST_SUCCESS;
}

// contact.node_sdf.qp.capped_projects with tangent_projection: on_failure, read from the case: a QP that
// max_it stopped on the tangent itself repeats the iteration on the projected tangent. The box 10%
// inside the plane, four of Utopia's damped steps (no merit to fail), its QPs capped at three
// iterations: without the option nothing is projected, and a capped QP is solved again (curvature
// capped, diagonal shifted); with it the first iteration is repeated projected. With accept_capped too, capped_projects comes first, and accept_capped takes the
// capped QP on the projected tangent: no QP is solved again, each within its cap.
int test_capped_qp_projects() {
    const char *const yaml = R"(
mesh:
  box: {n: [4, 4, 4]}
  sidesets: [{name: top, plane: {axis: z, at: max}}]
material: {type: MooneyRivlinProny, C10: 1, C01: 0.5, K: 20}
dirichlet_conditions:
  - {type: sideset, format: name, name: top, component: [0, 1, 2], value: [0, 0, 0]}
contact:
  backend: node_sdf
  obstacle:
    direction: z
    shape: {type: plane, plane: 0.1}
regime: quasi_static
time: {dt: 1, t_end: 1}
solver:
  newton: {max_it: 4, fixed_iterations: true, verbose: false, tangent_projection: on_failure,
           line_search: {rule: damped, damping: 0.8}}
)";
    const std::string history = "sfem_capped_qp_projects_history.csv";
    const char *const qps[]   = {"{max_it: 3}", "{max_it: 3, capped_projects: true}",
                                 "{max_it: 3, capped_projects: true, accept_capped: true}"};
    for (int c = 0; c < 3; ++c) {
        auto pg = assemble(yaml, {std::string("contact.node_sdf.qp=") + qps[c], "output.history_csv=" + history});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        int projections = 0, linear = 0, newton = 0;
        for (auto &row : sfem::test::read_history(history)) {
            if (row["status"] < 0) continue;
            projections += (int)row["projections"];
            linear += (int)row["linear"];
            newton += (int)row["newton"];
        }
        printf("  qp %s: %d Newton iterations, %d QP iterations, %d projections\n", qps[c], newton, linear, projections);
        std::remove(history.c_str());
        SFEM_TEST_ASSERT(newton > 0);
        // Projected at the first iteration, and kept: the damped steps are never whole.
        SFEM_TEST_ASSERT(projections == (c == 0 ? 0 : 1));
        if (c == 2) {
            SFEM_TEST_ASSERT(linear <= 3 * newton);
        } else {
            SFEM_TEST_ASSERT(linear > 3 * newton);
        }
    }

    // newton.project_below_alpha above every step of an Armijo schedule would discard every step:
    // refused. At or below its largest step it is taken.
    const std::string schedule = "solver.newton.line_search={steps: [0.5, 0.25]}";
    SFEM_TEST_ASSERT(assemble(yaml, {schedule, "solver.newton.project_below_alpha=0.6"}) == nullptr);
    SFEM_TEST_ASSERT(assemble(yaml, {schedule, "solver.newton.project_below_alpha=0.5"}) != nullptr);
    return SFEM_TEST_SUCCESS;
}

// solver.newton.tangent_projection by itself (auto) is on_failure for a material that projects its tangent and
// none for one that does not, which on_failure refuses. A capped QP asks for the projection, as above.
int test_projection_by_default() {
    const char *const yaml    = R"(
mesh:
  box: {n: [4, 4, 4]}
  sidesets: [{name: top, plane: {axis: z, at: max}}]
material: {type: NeoHookeanOgden, mu: 1, lmbda: 20}
dirichlet_conditions:
  - {type: sideset, format: name, name: top, component: [0, 1, 2], value: [0, 0, 0]}
contact:
  backend: node_sdf
  obstacle:
    direction: z
    shape: {type: plane, plane: 0.1}
  node_sdf: {qp: {max_it: 3, capped_projects: true}}
regime: quasi_static
time: {dt: 1, t_end: 1}
solver:
  newton: {max_it: 4, fixed_iterations: true, verbose: false, line_search: {rule: damped, damping: 0.8}}
)";
    sfem::OpFactory::register_op("Unprojected", sfem::test::Unprojected::create);
    const std::string history = "sfem_projection_by_default_history.csv";
    const std::string other   = "material={type: Unprojected, mu: 1, lmbda: 20}";
    const struct {
        std::vector<std::string> keys;
        int                      projections;
    } cases[] = {{{}, 1}, {{"solver.newton.tangent_projection=none"}, 0}, {{other}, 0}};
    for (const auto &c : cases) {
        auto keys = c.keys;
        keys.push_back("output.history_csv=" + history);
        auto pg = assemble(yaml, keys);
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        int projections = 0;
        for (auto &row : sfem::test::read_history(history)) {
            if (row["status"] >= 0) projections += (int)row["projections"];
        }
        std::remove(history.c_str());
        printf("  %s: %d projections\n", c.keys.empty() ? "by default" : c.keys[0].c_str(), projections);
        SFEM_TEST_ASSERT(projections == c.projections);
    }
    SFEM_TEST_ASSERT(assemble(yaml, {other, "solver.newton.tangent_projection=on_failure"}) == nullptr);
    return SFEM_TEST_SUCCESS;
}

// TET10 (a TET4 cube promoted by the playground) pressed onto a plane by a traction of 0.5 on its
// unit top face: every node of the TRI6 faces is a contact node, and the obstacle's force balances
// the load, the QP's tangent assembled (BSR) or stored (INEXACT, auto: bsr f16 on the host). The
// promoted mesh has no file ids for its nodes, so initial conditions on it are refused.
int test_tet10_contact() {
    auto       cube = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 3, 3, 3, 0, 0, 0, 1, 1, 1);
    const auto dir  = (std::filesystem::temp_directory_path() /
                      ("sfem_tet10_contact_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    SFEM_TEST_ASSERT(cube->write(smesh::Path(dir) / "cube") == SFEM_SUCCESS);
    const std::string yaml = "mesh: {path: " + dir + "/cube, promote_to_p2: true, sidesets: [{name: top, plane: {axis: z, at: max}}]}\n" + R"(
material: {type: NeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: top, component: [0, 1], value: [0, 0]}
loads:
  neumann:
    - {type: sideset, format: name, name: top, component: 2, value: -0.5}
contact: {backend: node_sdf, obstacle: {direction: z, shape: {type: plane, plane: 0}}}
regime: steady
solver: {newton: {verbose: false}}
output:
  probes: [{type: contact}]
)";
    for (const std::string format : {"BSR", "INEXACT", "INEXACT, nonlinear_multigrid"}) {
        const std::string csv = "test_tet10_contact.csv";
        const std::string solver = format.find("nonlinear") == std::string::npos ? "mprgp" : "nonlinear_multigrid";
        auto              pg     = assemble(yaml.c_str(),
                                            {"solver.linear.format=" + format.substr(0, format.find(',')),
                                             "solver.linear.inexact={store: auto, encoding: auto}",
                                             "contact.node_sdf.qp={solver: " + solver + "}",
                                             "output.history_csv=" + csv});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->function()->space()->element_type() == smesh::TET10);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto rows = sfem::test::read_history(csv);
        printf("  TET10 %s: reaction_z %.12g (load 0.5)\n", format.c_str(), rows[1]["reaction_z"]);
        SFEM_TEST_ASSERT(rows[1]["touched"] == 1);
        SFEM_TEST_ASSERT(std::abs(rows[1]["reaction_z"] - 0.5) < sfem::test::tol(1e-8, 3e-5));
        if (solver != "mprgp") SFEM_TEST_ASSERT(rows[1]["newton"] == 1 && rows[1]["capped"] == 0);
        std::remove(csv.c_str());
    }
    SFEM_TEST_ASSERT(assemble(yaml.c_str(), {"initial_conditions={displacement: {components: [a, b, c]}}"}) == nullptr);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A stiff block dropped onto the floor: until its nodes are at the floor nothing but its inertia holds it, and the step that
// brings it there is no way for the nodes to be clipped to. By multigrid Newton takes the iterations it takes by MPRGP.
int test_multigrid_qp_of_a_falling_block() {
    const char *const yaml = R"(
mesh: {box: {n: [12, 12, 12], min: [0, 0, 0.15], max: [1, 1, 1.15], type: TET4}}
material: {type: NeoHookeanOgden, mu: 1.0e10, lmbda: 1.0e10}
contact: {backend: node_sdf, obstacle: {direction: z, shape: {type: plane, plane: 0}}}
regime: dynamic
dynamics: {scheme: newmark, density: 2000}
time: {dt: 0.01, steps: 3, max_cutbacks: 4}
solver: {newton: {max_it: 30, atol: 1e-3, rtol: 1e-6, verbose: false}, linear: {format: BSR}}
output:
  probes: [{type: contact}]
)";
    if (sizeof(real_t) == 4) return SFEM_TEST_SKIPPED;  // the inertia is below the rounding of the stiffness
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_falling_block_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    const std::string        velocity = dir + "/velocity.raw", csv = dir + "/history.csv";
    std::vector<std::string> spaces = {"host"};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back("device");
#endif
    for (const auto &es : spaces) {
        int newton[2] = {0, 0}, linear[2] = {0, 0};
        for (const int multigrid : {0, 1}) {
            const std::vector<std::string> set = {
                    "execution_space=" + es,
                    std::string("contact.node_sdf.qp={solver: ") + (multigrid ? "multigrid}" : "mprgp}"),
                    "output.history_csv=" + csv,
                    "initial_conditions={velocity: {file: " + velocity + "}}"};
            const size_t        n_nodes = 13 * 13 * 13 + 12 * 12 * 12;
            std::vector<real_t> falling(3 * n_nodes, 0);
            for (size_t i = 0; i < n_nodes; ++i) falling[3 * i + 2] = -10;
            std::ofstream(velocity, std::ios::binary)
                    .write((const char *)falling.data(), std::streamsize(falling.size() * sizeof(real_t)));
            std::shared_ptr<sfem::Playground> pg = assemble(yaml, set);
            SFEM_TEST_ASSERT(pg != nullptr);
            SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
            auto rows = sfem::test::read_history(csv);
            SFEM_TEST_ASSERT(rows.size() == 4 && rows.back()["touched"] == 1);
            for (size_t k = 1; k < rows.size(); ++k) {
                newton[multigrid] += int(rows[k]["newton"]);
                linear[multigrid] += int(rows[k]["linear"]);
            }
            std::remove(csv.c_str());
        }
        printf("  %s: %d Newton iterations by MPRGP, %d by multigrid with %d cycles\n",
               es.c_str(),
               newton[0],
               newton[1],
               linear[1]);
        SFEM_TEST_ASSERT(newton[1] <= newton[0] + 2 && linear[1] < 400);
    }
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// contact.node_sdf.qp.solver: multigrid and nonlinear_multigrid against MPRGP: a rubber block pressed onto a hemisphere in
// four load steps, the levels of one tangent serving others, host and device. The steps are the same, those of the
// nonlinear cycles one Newton iteration each whatever length its line search starts from, and a run restarted at the second
// from a checkpoint takes those of the run that wrote it, to the bit on one thread.
int test_multigrid_qp_in_a_case() {
    const char *const yaml = R"(
mesh:
  box: {n: [10, 10, 10], min: [0, 0, 0.01], max: [1, 1, 1.01]}
  sidesets: [{name: top, plane: {axis: z, at: max}}]
material: {type: NeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: top, component: [0, 1, 2], value: [0, 0, -0.12],
     profile: {type: linear_ramp, start_time: 0, end_time: 4, start_value: 0, end_value: 1}}
contact: {backend: node_sdf, nodes: skin, obstacle: {direction: z, shape: {type: hemisphere, plane: 0}}}
regime: quasi_static
time: {dt: 1, t_end: 4}
solver: {newton: {verbose: false, atol: 1e-9, rtol: 1e-8}}
output:
  probes: [{type: contact}]
)";
    const auto        dir = (std::filesystem::temp_directory_path() /
                             ("sfem_multigrid_qp_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                                    .string();
    std::filesystem::create_directories(dir);
    const auto last = [](const std::shared_ptr<sfem::Playground> &pg) {
        auto x = pg->solution();
#ifdef SFEM_ENABLE_CUDA
        if (x->mem_space() == smesh::MEMORY_SPACE_DEVICE) x = smesh::to_host(x);
#endif
        return std::vector<real_t>(x->data(), x->data() + x->size());
    };
    const auto apart = [](const std::vector<real_t> &a, const std::vector<real_t> &b) {
        double most = 0, largest = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            most    = std::max(most, std::abs(double(a[i]) - b[i]));
            largest = std::max(largest, std::abs(double(a[i])));
        }
        return most / largest;
    };
    std::vector<std::string> spaces = {"host"};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back("device");
#endif
    std::vector<real_t> reference;
    for (const auto &es : spaces) {
        for (const std::string solver : {"mprgp", "multigrid", "nonlinear_multigrid", "nonlinear_multigrid, damped"}) {
            const bool               cycles = solver.find("nonlinear") == 0, damped = solver.find("damped") != std::string::npos;
            const std::string        csv = dir + "/history.csv";
            std::vector<std::string> set = {"execution_space=" + es,
                                            "contact.node_sdf.qp={solver: " + solver.substr(0, solver.find(',')) + "}",
                                            "output.history_csv=" + csv};
            if (damped) set.push_back("solver.newton.line_search={rule: damped, damping: 0.8}");
            std::shared_ptr<sfem::Playground> pg = assemble(yaml, set);
            SFEM_TEST_ASSERT(pg != nullptr);
            SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
            const auto x = last(pg);
            if (reference.empty()) reference = x;
            const double off    = apart(reference, x);
            int          newton = 0, linear = 0, attempts = 0, capped = 0;
            auto         rows = sfem::test::read_history(csv);
            for (size_t k = 1; k < rows.size(); ++k) {
                newton += int(rows[k]["newton"]);
                linear += int(rows[k]["linear"]);
                attempts += int(rows[k]["attempts"]);
                capped += int(rows[k]["capped"]);
            }
            printf("  %s, %s: %d Newton, %d QP iterations, %d solves stopped, %.1e from the first's displacements\n",
                   es.c_str(),
                   solver.c_str(),
                   newton,
                   linear,
                   capped,
                   off);
            SFEM_TEST_ASSERT(rows.size() == 5 && attempts == 4 && rows.back()["touched"] == 1);
            SFEM_TEST_ASSERT(off < sfem::test::tol(1e-6, 1e-2));
            // In single precision a cycle may end where Newton still finds something to do.
            if (cycles) SFEM_TEST_ASSERT(newton <= sfem::test::tol(4, 12) && capped == 0);
            std::remove(csv.c_str());
        }
        // With a tangent that is projected throughout, of a material that has one.
        std::vector<real_t> projected[2];
        for (const int cycles : {0, 1}) {
            const std::string                 csv = dir + "/history.csv";
            std::shared_ptr<sfem::Playground> pg =
                    assemble(yaml,
                             {"execution_space=" + es,
                              "material={type: MooneyRivlinProny, C10: 0.4, C01: 0.1, K: 3}",
                              "solver.newton.tangent_projection=always",
                              "solver.linear.format=BSR",
                              std::string("contact.node_sdf.qp={solver: ") + (cycles ? "nonlinear_multigrid}" : "mprgp}"),
                              "output.history_csv=" + csv});
            SFEM_TEST_ASSERT(pg != nullptr);
            SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
            projected[cycles] = last(pg);
            auto rows         = sfem::test::read_history(csv);
            int  newton = 0, capped = 0;
            for (size_t k = 1; k < rows.size(); ++k) {
                newton += int(rows[k]["newton"]);
                capped += int(rows[k]["capped"]);
            }
            const double off = apart(projected[0], projected[cycles]);
            printf("  %s, projected tangent, %s: %d Newton, %d solves stopped, %.1e from MPRGP's displacements\n",
                   es.c_str(),
                   cycles ? "nonlinear_multigrid" : "mprgp",
                   newton,
                   capped,
                   off);
            SFEM_TEST_ASSERT(rows.size() == 5 && off < sfem::test::tol(1e-6, 1e-2));
            if (cycles) SFEM_TEST_ASSERT(newton <= sfem::test::tol(4, 12) && capped == 0);
            std::remove(csv.c_str());
        }
        // All of it in one step, whose start turns elements inside out: Newton measures against the start's forces to first
        // order, and so do the cycles, after the QP that carries the increment.
        {
            const std::string                 csv = dir + "/history.csv";
            std::shared_ptr<sfem::Playground> pg  = assemble(
                    yaml,
                    {"execution_space=" + es,
                     "contact.node_sdf.qp={solver: nonlinear_multigrid}",
                     "time.dt=4",
                     std::string("solver.newton={verbose: false, atol: 0, rtol: ") + (sizeof(real_t) == 8 ? "1e-8}" : "1e-4}"),
                     "output.history_csv=" + csv});
            SFEM_TEST_ASSERT(pg != nullptr);
            SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
            auto         rows = sfem::test::read_history(csv);
            const double off  = apart(reference, last(pg));
            printf("  %s, nonlinear_multigrid in one step: %g Newton, %g iterations, %g solves stopped, %.1e from the first's\n",
                   es.c_str(),
                   rows[1]["newton"],
                   rows[1]["linear"],
                   rows[1]["capped"],
                   off);
            SFEM_TEST_ASSERT(rows.size() == 2 && rows[1]["attempts"] == 1 && rows[1]["linearized_references"] == 1);
            SFEM_TEST_ASSERT(rows[1]["capped"] == 0 && rows[1]["linear"] < 100 && off < sfem::test::tol(1e-6, 1e-2));
            std::remove(csv.c_str());
        }
    }

#ifdef _OPENMP
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    std::vector<std::vector<real_t>> ends;
    for (const std::string solver : {"multigrid", "nonlinear_multigrid"}) {
        const std::string                 mg = "contact.node_sdf.qp={solver: " + solver + "}", state = dir + "/" + solver;
        std::shared_ptr<sfem::Playground> whole =
                assemble(yaml, {mg, "output.checkpoint={path: " + state + ", every_steps: 2, keep: 9, async: false}"});
        SFEM_TEST_ASSERT(whole != nullptr);
        SFEM_TEST_ASSERT(whole->run() == SFEM_SUCCESS);
        std::shared_ptr<sfem::Playground> rest = assemble(yaml, {mg, "restart=" + state + "/step_00000002.ckpt"});
        SFEM_TEST_ASSERT(rest != nullptr);
        SFEM_TEST_ASSERT(rest->stepper().step() == 2);
        SFEM_TEST_ASSERT(rest->run() == SFEM_SUCCESS);
        printf("  %s restarted at step 2: %g apart\n", solver.c_str(), apart(last(whole), last(rest)));
        ends.push_back(last(whole));
        ends.push_back(last(rest));
    }
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    SFEM_TEST_ASSERT(ends[0] == ends[1] && ends[2] == ends[3]);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// Under inertia node_sdf takes Newmark, which it stabilises, or BDF2; backward Euler, which has no
// inertia, is refused, and ssmgc takes Newmark alone. Without inertia node_sdf solves steady and
// quasi-static contact; ssmgc does not.
int test_obstacle_needs_newmark() {
    SFEM_TEST_ASSERT(assemble(DROP, {"dynamics.scheme=bdf2"}) != nullptr);
    SFEM_TEST_ASSERT(assemble(DROP, {"dynamics.scheme=backward_euler"}) == nullptr);
    SFEM_TEST_ASSERT(assemble(DROP, {"dynamics.scheme=bdf2", "contact.backend=ssmgc", "mesh.semistructured_level=2",
                                     "material={type: LinearElasticity}"}) == nullptr);
    SFEM_TEST_ASSERT(assemble(DROP, {"regime=quasi_static"}) != nullptr);
    SFEM_TEST_ASSERT(assemble(DROP, {"regime=quasi_static", "contact.backend=ssmgc", "mesh.semistructured_level=2",
                                     "material={type: LinearElasticity}"}) == nullptr);
    return SFEM_TEST_SUCCESS;
}

// A hemisphere much wider than the body has its top where a small one has it: the block, which
// falls 0.05, touches at the same time.
int test_wide_hemisphere() {
    const std::string csv = "test_wide_hemisphere.csv";
    for (const char *radius : {"0.5", "3", "10"}) {
        auto pg = assemble(
                DROP, {std::string("contact.obstacle.shape.radius=") + radius, "time.t_end=0.13", "output.history_csv=" + csv});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        double first = -1;
        for (auto &row : sfem::test::read_history(csv)) {
            if (row["status"] >= 0 && row["touched"] > 0 && first < 0) first = row["t"];
        }
        printf("  radius %s: first contact at t = %g\n", radius, first);
        SFEM_TEST_ASSERT(first > 0.09 && first < 0.13);
    }
    std::remove(csv.c_str());
    return SFEM_TEST_SUCCESS;
}

// The exported contact force is the reaction the contact probe reports, whichever fields are
// written with it: a block sliding onto a hemisphere off its centre, whose normals turn.
int test_contact_force_field_is_the_reaction() {
    namespace fs          = std::filesystem;
    const std::string out = "test_contact_force_field", csv = out + ".csv";
    for (const char *fields : {"[contact_force]", "[gap, contact_force]"}) {
        auto pg = assemble(DROP,
                           {"mesh={box: {n: [4, 4, 4], min: [0, 0, 0.005], max: [2, 1, 1]}, semistructured_level: 2, packed: false}",
                            "material={type: LinearElasticity, mu: 12000, lmbda: 152000}",
                            "loads.body_force.g=[6, 0, -9.81]",
                            "contact.backend=ssmgc",
                            "time.t_end=0.1",
                            "contact.obstacle.shape={type: hemisphere, plane: 0, center: [0.7, 0.4, -0.25], radius: 0.25}",
                            std::string("output.fields=") + fields,
                            "output.path=" + out,
                            "output.history_csv=" + csv});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        pg.reset();

        double worst    = 0;
        int    compared = 0;
        for (auto &row : sfem::test::read_history(csv)) {
            const double probe[3] = {row["reaction_x"], row["reaction_y"], row["reaction_z"]};
            const double norm     = std::sqrt(probe[0] * probe[0] + probe[1] * probe[1] + probe[2] * probe[2]);
            if (row["status"] < 0 || norm < 1) continue;
            double difference = 0;
            for (int d = 0; d < 3; ++d) {
                char prefix[64];
                snprintf(prefix, sizeof(prefix), "contact_force.%d.%09d.", d, (int)row["step"]);
                double sum = 0;
                for (auto &e : fs::recursive_directory_iterator(out)) {
                    if (e.path().filename().string().find(prefix) != 0) continue;
                    std::ifstream f(e.path(), std::ios::binary);
                    for (real_t v; f.read(reinterpret_cast<char *>(&v), sizeof(v));) sum += v;
                }
                difference += (sum - probe[d]) * (sum - probe[d]);
            }
            worst = std::max(worst, std::sqrt(difference) / norm);
            ++compared;
        }
        printf("  ssmgc %s: %d steps in contact, largest relative difference %g\n", fields, compared, worst);
        SFEM_TEST_ASSERT(compared > 3 && worst < sfem::test::tol(1e-10, 1e-5));
        fs::remove_all(out);
        std::remove(csv.c_str());
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_block_lands_on_the_hemisphere);
    SFEM_RUN_TEST(test_bdf2_steps_grow_back_twofold);
    SFEM_RUN_TEST(test_single_precision_tangent);
    SFEM_RUN_TEST(test_composed_tangent);
    SFEM_RUN_TEST(test_composed_tangent_fallback);
    SFEM_RUN_TEST(test_obstacle_needs_newmark);
    SFEM_RUN_TEST(test_static_reaction_balances_load);
    SFEM_RUN_TEST(test_tet10_contact);
    SFEM_RUN_TEST(test_multigrid_qp_of_a_falling_block);
    SFEM_RUN_TEST(test_multigrid_qp_in_a_case);
    SFEM_RUN_TEST(test_gap_tol);
    SFEM_RUN_TEST(test_disc_traction);
    SFEM_RUN_TEST(test_release_from_penetration);
    SFEM_RUN_TEST(test_utopia_scheme);
    SFEM_RUN_TEST(test_capped_qp_projects);
    SFEM_RUN_TEST(test_projection_by_default);
    SFEM_RUN_TEST(test_ssmgc_free_flight_matches_node_sdf);
    SFEM_RUN_TEST(test_ssmgc_refusals);
    SFEM_RUN_TEST(test_ssmgc_divergence_cuts_the_step);
    SFEM_RUN_TEST(test_wide_hemisphere);
    SFEM_RUN_TEST(test_contact_force_field_is_the_reaction);
    SFEM_RUN_TEST(test_memory_probe);
#ifdef SFEM_ENABLE_CUDA
    SFEM_RUN_TEST(test_device_matches_host);
    SFEM_RUN_TEST(test_ssmgc_device_matches_host);
#endif
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
