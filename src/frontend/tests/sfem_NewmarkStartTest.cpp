// Newmark from its first step: with the forces, the prescribed motion and the strain present at
// t = 0, the displacement and the velocity converge with dt^2. From a zero acceleration they
// converge with dt.

#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Function.hpp"
#include "sfem_Playground.hpp"
#include "sfem_Stepper.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_test.hpp"

namespace {
    // The tolerances what each precision reaches
    const std::string BODY = std::string(R"(
mesh:
  box: {n: [3, 3, 3]}
  sidesets:
    - {name: x0, plane: {axis: x, at: min}}
    - {name: x1, plane: {axis: x, at: max}}
material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}
regime: dynamic
dynamics: {density: 2}
log: {level: quiet}
)") + (sizeof(real_t) == 4
               ? "solver: {newton: {verbose: false, atol: 1e-6, rtol: 1e-6}, linear: {rtol: 1e-6}}\n"
               : "solver: {newton: {verbose: false, atol: 1e-12, rtol: 1e-12, line_search: {enabled: false}}, linear: {rtol: 1e-10}}\n");

    const std::string CLAMP =
            "dirichlet_conditions=[{type: sideset, format: name, name: x0, component: [0, 1, 2], value: [0, 0, 0]}]";
    const std::string GRAVITY = "loads={body_force: {density: 2, g: [0, 0.1, -0.3]}}";

    std::string where = "host";

    struct State {
        std::vector<real_t> u, v;
    };

    bool run(const std::vector<std::string> &overrides, const real_t T, const int steps, State &out) {
        auto o = overrides;
        o.push_back("execution_space=" + where);
        char time[80];
        snprintf(time, sizeof(time), "time={dt: %.17g, steps: %d}", (double)(T / steps), steps);
        o.push_back(time);
        auto config = sfem::ElasticityCase::parse(BODY, "", o);
        if (!config) return false;
        auto pg = sfem::Playground::create(sfem::Communicator::world(), *config);
        if (!pg || pg->run() != SFEM_SUCCESS) return false;
        const auto n = pg->function()->space()->n_dofs();
        auto       u = pg->solution();
        auto       v = sfem::create_buffer<real_t>(n, pg->function()->execution_space());
        pg->scheme()->carried_state(v->data(), nullptr);
#ifdef SFEM_ENABLE_CUDA
        u = smesh::to_host(u);
        v = smesh::to_host(v);
#endif
        out.u.assign(u->data(), u->data() + n);
        out.v.assign(v->data(), v->data() + n);
        return true;
    }

    real_t distance(const std::vector<real_t> &a, const std::vector<real_t> &b) {
        real_t s = 0;
        for (size_t i = 0; i < a.size(); ++i) s += (a[i] - b[i]) * (a[i] - b[i]);
        return std::sqrt(s);
    }

    int second_order(const char *name, const std::vector<std::string> &overrides, const int steps = 16) {
        const real_t T = 1;
        State        s[3];
        for (int k = 0; k < 3; ++k) SFEM_TEST_ASSERT(run(overrides, T, steps << k, s[k]));
        const real_t order_u = std::log2(distance(s[0].u, s[1].u) / distance(s[1].u, s[2].u));
        const real_t order_v = std::log2(distance(s[0].v, s[1].v) / distance(s[1].v, s[2].v));
        printf("  %-46s order %.2f in the displacement, %.2f in the velocity\n", name, (double)order_u, (double)order_v);
        SFEM_TEST_ASSERT(order_u > 1.8 && order_u < 2.3);
        SFEM_TEST_ASSERT(order_v > 1.8 && order_v < 2.3);
        return SFEM_TEST_SUCCESS;
    }
}  // namespace

// u = g t^2 / 2: Newmark holds a constant acceleration exactly.
int test_free_fall_is_exact() {
    for (const char *mass : {"lumped", "consistent"}) {
        State s;
        SFEM_TEST_ASSERT(run({GRAVITY, std::string("dynamics.mass=") + mass}, 1, 5, s));
        real_t error = 0;
        for (size_t i = 0; i < s.u.size(); i += 3) {
            error = std::max({error,
                              std::abs(s.u[i]),
                              std::abs(s.u[i + 1] - real_t(0.05)),
                              std::abs(s.u[i + 2] + real_t(0.15)),
                              std::abs(s.v[i + 1] - real_t(0.1)),
                              std::abs(s.v[i + 2] + real_t(0.3))});
        }
        printf("  free fall, %s mass: error %.2g\n", mass, (double)error);
        SFEM_TEST_ASSERT(error < sfem::test::tol(1e-10, 2e-6));
    }
    return SFEM_TEST_SUCCESS;
}

int test_load_at_the_start() {
    SFEM_TEST_ASSERT(second_order("gravity, lumped mass", {CLAMP, GRAVITY}) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(second_order("gravity, consistent mass", {CLAMP, GRAVITY, "dynamics.mass=consistent"}) == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
}

// The rate-dependent stress reads the velocity of the prescribed nodes too.
int test_prescribed_motion() {
    const std::string viscous = "material={type: GeneratedLinearKelvinVoigt, mu: 1, lmbda: 2, eta_s: 0.2, eta_b: 0.1}";
    const std::string moved =
            "dirichlet_conditions=[{type: sideset, format: name, name: x0, component: [0, 1, 2], value: [0, 0.1, 0], "
            "profile: {type: sine, period: 5}}]";
    const std::string pulled =
            "dirichlet_conditions=[{type: sideset, format: name, name: x0, component: [0, 1, 2], value: [-0.1, 0, 0], "
            "profile: {type: smooth_ramp, start_time: 0, end_time: 3}}]";
    SFEM_TEST_ASSERT(second_order("viscous, a boundary with a velocity", {viscous, moved}) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(second_order("viscous, a boundary with an acceleration", {viscous, pulled}) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(second_order("viscous, consistent mass", {viscous, moved, GRAVITY, "dynamics.mass=consistent"}) ==
                     SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(second_order("Neo-Hookean, a rotation",
                                  {"material={type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}",
                                   CLAMP,
                                   "constraints=[{type: rotation, sideset: x1, axis: x, center: [0, 0.5, 0.5], angle: 0.4, "
                                   "profile: {type: linear_ramp, start_time: 0, end_time: 2}}]"},
                                  sizeof(real_t) == 4 ? 8 : 16) == SFEM_TEST_SUCCESS);  // the errors above the rounding
    return SFEM_TEST_SUCCESS;
}

// A wrong velocity at the start changes its sign from one step to the next: after an odd number of
// steps the prescribed nodes would have twice the velocity they are given, or none.
int test_prescribed_velocity() {
    const real_t pi   = std::acos(real_t(-1));
    const int    n    = 21;
    const real_t rate = real_t(0.1) * 2 * pi / 5 * std::cos(2 * pi / 5);
    State        s;
    SFEM_TEST_ASSERT(
            run({"dirichlet_conditions=[{type: sideset, format: name, name: x0, component: [0, 1, 2], value: [0, 0.1, 0], "
                 "profile: {type: sine, period: 5}}]"},
                1,
                n,
                s));
    const real_t u      = real_t(0.1) * std::sin(2 * pi / 5);
    real_t       error  = 0;
    int          n_seen = 0;
    for (size_t i = 0; i < s.u.size(); i += 3) {
        if (s.u[i] != 0 || std::abs(s.u[i + 1] - u) > sfem::test::tol(1e-14, 3e-8)) continue;  // not a prescribed node
        error = std::max(error, std::abs(s.v[i + 1] - rate));
        n_seen++;
    }
    printf("  velocity %g of %d prescribed nodes after %d steps: error %.2g\n", (double)rate, n_seen, n, (double)error);
    // The nodes of a 4 x 4 side; a rank sees its own and its ghosts.
    SFEM_TEST_ASSERT(sfem::Communicator::world()->size() > 1 ? n_seen > 0 : n_seen == 16);
    SFEM_TEST_ASSERT(error < 1e-2 * std::abs(rate));
    return SFEM_TEST_SUCCESS;
}

int test_strained_at_the_start() {
    if (sfem::Communicator::world()->size() > 1) {
        printf("  strained at the start: a generated mesh has no file numbering under MPI, skipped\n");
        return SFEM_TEST_SUCCESS;
    }
    // A stretch of the clamped box, in the numbering of the mesh the playground builds.
    auto config = sfem::ElasticityCase::parse(BODY, "", {CLAMP, "time={dt: 1, steps: 1}"});
    auto pg     = sfem::Playground::create(sfem::Communicator::world(), *config);
    SFEM_TEST_ASSERT(pg != nullptr);
    auto                space = pg->function()->space();
    auto                xyz   = space->mesh()->points()->data();
    auto                ids   = space->file_node_ids();
    std::vector<real_t> u(space->n_dofs());
    for (ptrdiff_t i = 0; i < space->mesh()->n_nodes(); ++i) {
        const ptrdiff_t at = ids ? ids->data()[i] : i;
        u[3 * at + 0]      = real_t(0.05) * xyz[0][i];
        u[3 * at + 1]      = real_t(0.03) * xyz[0][i] * xyz[0][i];
        u[3 * at + 2]      = 0;
    }
    const auto dir = std::filesystem::temp_directory_path() / ("sfem_newmark_start_" + std::to_string((long)getpid()));
    std::filesystem::create_directories(dir);
    const std::string file = (dir / "u0.raw").string();
    std::ofstream(file, std::ios::binary).write(reinterpret_cast<const char *>(u.data()), u.size() * sizeof(real_t));

    const std::string strained = "initial_conditions={displacement: {file: " + file + "}}";
    // Relaxed in that state, a series of weight g leaves 1 - g of the isochoric stress: what the
    // initial frame shows.
    real_t difference = 0, scale = 0;
    {
        std::vector<real_t> reaction[2];
        const char *const   materials[2] = {
                "material={type: GeneratedMooneyRivlinProny, C10: 0.5, C01: 0.1, K: 3, relaxation: {iso: {prony: [{g: 0.3, tau: "
                "0.5}]}}}",
                "material={type: GeneratedMooneyRivlinProny, C10: 0.35, C01: 0.07, K: 3}"};
        for (int k = 0; k < 2; ++k) {
            const auto path = dir / std::to_string(k);
            auto       c    = sfem::ElasticityCase::parse(BODY,
                                                          "",
                                                          {materials[k],
                                                           CLAMP,
                                                           strained,
                                                           "regime=quasi_static",
                                                           "time={dt: 0.1, steps: 1}",
                                                           "execution_space=" + where,
                                                           "output={path: " + path.string() + ", fields: [material_reaction]}"});
            auto       p    = sfem::Playground::create(sfem::Communicator::world(), *c);
            SFEM_TEST_ASSERT(p != nullptr);
            SFEM_TEST_ASSERT(p->run() == SFEM_SUCCESS);
            p = nullptr;
            for (int d = 0; d < 3; ++d) {
                std::vector<char> bytes;
                for (auto &f : std::filesystem::directory_iterator(path / "out")) {
                    const auto name = f.path().filename().string();
                    if (name.rfind("material_reaction." + std::to_string(d) + ".000000000.", 0) != 0) continue;
                    std::ifstream in(f.path(), std::ios::binary);
                    bytes.assign(std::istreambuf_iterator<char>(in), {});
                }
                SFEM_TEST_ASSERT(bytes.size() == u.size() / 3 * sizeof(real_t));
                const real_t *const values = reinterpret_cast<const real_t *>(bytes.data());
                reaction[k].insert(reaction[k].end(), values, values + u.size() / 3);
            }
        }
        for (size_t i = 0; i < u.size(); ++i) {
            difference = std::max(difference, std::abs(reaction[0][i] - reaction[1][i]));
            scale      = std::max(scale, std::abs(reaction[1][i]));
        }
        printf("  the initial stress of a relaxed material: %.2g of its size off\n", (double)(difference / scale));
    }

    const int neohookean = second_order(
            "Neo-Hookean, stretched", {"material={type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}", CLAMP, strained}, 32);
    const int prony = second_order("Mooney-Rivlin with a Prony series, stretched",
                                   {"material={type: GeneratedMooneyRivlinProny, C10: 0.5, C01: 0.1, K: 3, relaxation: {iso: "
                                    "{prony: [{g: 0.3, tau: 0.5}]}}}",
                                    CLAMP,
                                    strained,
                                    GRAVITY},
                                   32);
    std::filesystem::remove_all(dir);
    SFEM_TEST_ASSERT(scale > 0 && difference < sfem::test::tol(1e-10, 1e-5) * scale);
    SFEM_TEST_ASSERT(neohookean == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(prony == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_free_fall_is_exact);
    SFEM_RUN_TEST(test_load_at_the_start);
    SFEM_RUN_TEST(test_prescribed_motion);
    SFEM_RUN_TEST(test_prescribed_velocity);
    SFEM_RUN_TEST(test_strained_at_the_start);
#ifdef SFEM_ENABLE_CUDA
    where = "device";
    printf("On the device\n");
    SFEM_RUN_TEST(test_free_fall_is_exact);
    SFEM_RUN_TEST(test_load_at_the_start);
    SFEM_RUN_TEST(test_prescribed_motion);
    SFEM_RUN_TEST(test_prescribed_velocity);
    SFEM_RUN_TEST(test_strained_at_the_start);
#endif
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
