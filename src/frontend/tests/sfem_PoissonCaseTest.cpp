// The Poisson driver's problem (sfem::Poisson) against the series solution of -div(grad u) = 1 on
// the unit square, extended along y: the order of convergence of each element, the same solution
// from every format and preconditioner, the flux of a Neumann condition, coefficients and sources
// per block, the written output, and the cases that are refused. On the host and the device.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include <unistd.h>

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_GeometricMultigrid.hpp"
#include "sfem_Poisson.hpp"
#include "sfem_PoissonCase.hpp"
#include "sfem_Transfer.hpp"
#include "sfem_test.hpp"
#include "smesh_semistructured.hpp"

namespace {
    using Overrides = std::vector<std::string>;

    std::string space = "host";

#ifdef SFEM_ENABLE_CUSPARSE
    constexpr bool DEVICE_CRS = true;
#else
    constexpr bool DEVICE_CRS = false;
#endif

    // u = 0 on the four sides that y runs along.
    const char *const SQUARE = R"(
mesh:
  box: {type: HEX8, n: [8, 2, 8]}
  sidesets:
    - {name: x0, plane: {axis: x, at: min}}
    - {name: x1, plane: {axis: x, at: max}}
    - {name: z0, plane: {axis: z, at: min}}
    - {name: z1, plane: {axis: z, at: max}}
loads: {source: {value: 1}}
dirichlet_conditions:
  - {type: sideset, format: name, name: x0, value: 0, component: 0}
  - {type: sideset, format: name, name: x1, value: 0, component: 0}
  - {type: sideset, format: name, name: z0, value: 0, component: 0}
  - {type: sideset, format: name, name: z1, value: 0, component: 0}
solver: {linear: {rtol: 1e-10}}
log: {level: quiet}
)";

    // u = 0 below, a flux through the top.
    const char *const COLUMN = R"(
mesh:
  box: {n: [4, 4, 4], max: [1, 1, 2]}
  sidesets:
    - {name: bottom, plane: {axis: z, at: min}}
    - {name: top, plane: {axis: z, at: max}}
material: {kappa: 4}
loads:
  neumann:
    - {type: sideset, format: name, name: top, value: 3, component: 0}
dirichlet_conditions:
  - {type: sideset, format: name, name: bottom, value: 5, component: 0}
solver: {linear: {rtol: 1e-12}}
log: {level: quiet}
)";

    std::unique_ptr<sfem::Poisson> assemble(const char *const yaml, Overrides overrides) {
        // The tolerances above are out of float32's reach; an override of the test's own comes after this one.
        if (sizeof(real_t) == 4) overrides.insert(overrides.begin(), "solver.linear.rtol=1e-6");
        overrides.push_back("execution_space=" + space);
        auto config = sfem::PoissonCase::parse(yaml, "", overrides);
        return config ? sfem::Poisson::create(sfem::Communicator::world(), *config) : nullptr;
    }

    sfem::SharedBuffer<real_t> on_host(const sfem::Poisson &p) {
#ifdef SFEM_ENABLE_CUDA
        if (space == "device") return smesh::to_host(p.solution());
#endif
        return p.solution();
    }

    // u = x (1 - x) / 2 - sum over odd k of 4 / (pi k)^3 sin(k pi x) cosh(k pi (z - 1/2)) / cosh(k pi / 2).
    double square(const double x, const double z) {
        double u = x * (1 - x) / 2;
        for (int k = 1; k < 200; k += 2) {
            const double a = M_PI * k;
            const double s = std::abs(z - 0.5);
            // The ratio of the cosh without their overflow.
            const double ratio = std::exp(a * (s - 0.5)) * (1 + std::exp(-2 * a * s)) / (1 + std::exp(-a));
            u -= 4 / (a * a * a) * std::sin(a * x) * ratio;
        }
        return u;
    }

    /// The root mean square over the nodes of u - exact, over the ranks; negative on a failure.
    template <typename Exact>
    double error(const char *const yaml, const Overrides &overrides, const Exact &exact, int *const iterations = nullptr) {
        auto p = assemble(yaml, overrides);
        if (!p || p->run() != SFEM_SUCCESS) return -1;
        if (iterations) *iterations = p->iterations();
        auto            fs     = p->function()->space();
        auto            points = fs->mesh()->points()->data();
        auto            u      = on_host(*p);
        const ptrdiff_t n      = fs->n_dofs_owned();
        double          sum    = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            const double e = u->data()[i] - exact(points[0][i], points[1][i], points[2][i]);
            sum += e * e;
        }
        auto comm = fs->mesh()->comm();
        return std::sqrt(comm->sum(sum) / comm->sum(n));
    }

    double square_error(const Overrides &overrides, int *const iterations = nullptr) {
        return error(SQUARE, overrides, [](double x, double, double z) { return square(x, z); }, iterations);
    }

    /// How close the errors of two ways to one solution are, relative.
    const double agreement = sfem::test::tol(1e-5, 3e-3);

    bool distributed() { return sfem::Communicator::world()->size() > 1; }
    bool root() { return sfem::Communicator::world()->rank() == 0; }

    /// n x 2 x n cubes.
    std::string box(const int n) {
        const auto m = std::to_string(n);
        return "mesh.box={n: [" + m + ", 2, " + m + "], max: [1, " + std::to_string(2. / n) + ", 1]}";
    }
}  // namespace

int test_order() {
    struct {
        const char *what;
        Overrides   overrides;
        int         coarse;
        double      order;  // at least
        bool        one_rank;
    } const cases[] = {
            {"HEX8", {}, 8, 1.9, false},
            {"TET4", {"mesh.box.type=TET4"}, 8, 1.9, false},
            {"TET10", {"mesh.box.type=TET4", "mesh.promote_to_p2=true"}, 4, 2.7, true},  // 3 without the corners
            {"HEX8 in macro elements of 4", {"mesh.semistructured_level=4"}, 4, 1.9, false},
            {"TET4 in macro elements of 4", {"mesh.box.type=TET4", "mesh.semistructured_level=4"}, 4, 1.85, false},
            {"TET4 in macro elements of 3", {"mesh.box.type=TET4", "mesh.semistructured_level=3"}, 4, 1.85, false},
    };
    for (const auto &c : cases) {
        if (c.one_rank && distributed()) continue;
        double e[2];
        for (int k = 0; k < 2; ++k) {
            Overrides o{box(c.coarse << k)};
            o.insert(o.end(), c.overrides.begin(), c.overrides.end());
            e[k] = square_error(o);
            SFEM_TEST_ASSERT(e[k] > 0);
        }
        const double order = std::log2(e[0] / e[1]);
        if (root()) printf("%s %-28s error %.3e %.3e, order %.2f\n", space.c_str(), c.what, e[0], e[1], order);
        SFEM_TEST_ASSERT(order > c.order);
    }
    return SFEM_TEST_SUCCESS;
}

int test_formats() {
    const double reference = square_error({});
    SFEM_TEST_ASSERT(reference > 0);
#ifdef SFEM_ENABLE_CUSPARSE
    const bool device_crs = true;
#else
    const bool device_crs = false;
#endif
    for (const std::string format : {"MF", "CRS", "SELL"}) {
        const bool available = format == "MF" || (!distributed() && (space == "host" || (format == "CRS" && device_crs)));
        if (!available) {
            // Assembled on one rank only, where each rank used to solve its own problem; SELL on the host only.
            auto p = assemble(SQUARE, {"solver.linear.format=" + format});
            SFEM_TEST_ASSERT(p && p->run() != SFEM_SUCCESS);
            continue;
        }
        for (const char *const preconditioner : {"jacobi", "none"}) {
            for (const char *const packed : {"true", "false"}) {
                const double e = square_error({"solver.linear.format=" + format,
                                               std::string("solver.linear.preconditioner=") + preconditioner,
                                               std::string("mesh.packed=") + packed});
                SFEM_TEST_ASSERT(std::abs(e - reference) < agreement * reference);
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// Without a type, a semi-structured mesh takes the operator of its macro elements, which has the solution and
// the iterations of the one by micro elements; an assembled matrix and another mesh take GeneratedLaplace.
int test_operators() {
    const auto name = [](const Overrides &o) {
        auto p = assemble(SQUARE, o);
        return p ? std::string(p->material()->name()) : std::string();
    };
    const std::string macro = space == "host" ? "Laplacian" : "gpu:Laplacian";
    for (const char *const type : {"HEX8", "TET4"}) {
        const Overrides o{std::string("mesh.box.type=") + type, "mesh.semistructured_level=4", "material={kappa: 2}"};
        Overrides       micro = o;
        micro.push_back("material={type: GeneratedLaplace, kappa: 2}");
        SFEM_TEST_ASSERT(name(o) == macro && name(micro) != macro);
        SFEM_TEST_ASSERT(name({std::string("mesh.box.type=") + type}) != macro);

        int          its[2];
        const double a = square_error(o, &its[0]), b = square_error(micro, &its[1]);
        if (root()) printf("%s %s, iterations by macro and by micro elements: %d %d\n", space.c_str(), type, its[0], its[1]);
        SFEM_TEST_ASSERT(a > 0 && std::abs(a - b) < agreement * a);
        // In float32 the last iterations are of rounding, not of the operator.
        SFEM_TEST_ASSERT(sizeof(real_t) == 4 || std::abs(its[0] - its[1]) <= 1);
    }
    SFEM_TEST_ASSERT(distributed() || name({"mesh.semistructured_level=4", "solver.linear.format=CRS"}) != macro);
    return SFEM_TEST_SUCCESS;
}

// One V-cycle per iteration: on cubes they do not grow with the level, where Jacobi's double. On flat
// elements, where an undamped smoother amplifies, they grow (a point smoother) but stay the fewer.
int test_multigrid() {
    for (const double thickness : {0.5, 0.125, 0.05}) {
        int mg[2], jacobi[2];
        for (int k = 0; k < 2; ++k) {
            const Overrides o{"mesh.box={n: [4, 2, 4], max: [1, " + std::to_string(thickness) + ", 1]}",
                              "mesh.semistructured_level=" + std::to_string(2 << k)};
            Overrides       cycle = o;
            cycle.push_back("solver.linear.preconditioner=multigrid");
            const double a = square_error(o, &jacobi[k]);
            const double b = square_error(cycle, &mg[k]);
            SFEM_TEST_ASSERT(a > 0 && std::abs(a - b) < agreement * a);
        }
        if (root()) {
            printf("%s thickness %g, iterations at levels 2 and 4: jacobi %d %d, multigrid %d %d\n",
                   space.c_str(),
                   thickness,
                   jacobi[0],
                   jacobi[1],
                   mg[0],
                   mg[1]);
        }
        SFEM_TEST_ASSERT(3 * mg[1] < jacobi[1]);
        // The default smoother, a polynomial of as many products, is no worse than the damped sweeps.
        int             sweeps;
        const Overrides smoothed{"mesh.box={n: [4, 2, 4], max: [1, " + std::to_string(thickness) + ", 1]}",
                                 "mesh.semistructured_level=4",
                                 "solver.linear.preconditioner=multigrid",
                                 "solver.linear.multigrid.smoother=jacobi"};
        SFEM_TEST_ASSERT(square_error(smoothed, &sweeps) > 0);
        if (root()) printf("%s thickness %g, level 4: multigrid with Jacobi %d\n", space.c_str(), thickness, sweeps);
        SFEM_TEST_ASSERT(mg[1] <= sweeps + 1);
        if (thickness == 0.5) SFEM_TEST_ASSERT(mg[1] <= mg[0] + 2);
    }
    if (distributed()) return SFEM_TEST_SUCCESS;  // a failed set-up ends the job there
    // It needs the levels of a semi-structured mesh.
    SFEM_TEST_ASSERT(assemble(SQUARE, {"solver.linear.preconditioner=multigrid"}) == nullptr);
    return SFEM_TEST_SUCCESS;
}

// The cycles alone, without a Krylov method around them: as few on every level, whatever their settings, and
// the solution of CG with Jacobi.
int test_multigrid_solver() {
    // In float32 the cycles go on into the rounding, until the multigrid sees that they stall, up to 60 or more: they
    // are counted to a tolerance above it.
    const Overrides solver{"solver.linear.type=multigrid", sizeof(real_t) == 4 ? "solver.linear.max_it=300" : "solver.linear.max_it=60"};
    const auto solve = [](Overrides o, int *const cycles) {
        const double e = square_error(o, cycles);
        if (sizeof(real_t) == 4) {
            o.push_back("solver.linear.rtol=1e-4");
            if (!(square_error(o, cycles) > 0)) return -1.;
        }
        return e;
    };
    struct {
        const char *what;
        Overrides   overrides;
        bool        one_rank, host;
    } const cases[] = {
            {"HEX8", {}, false, false},
            {"TET4", {"mesh.box.type=TET4"}, false, false},
            {"checkerboard", {"mesh.box.checkerboard=true"}, false, false},
            {"W-cycle", {"solver.linear.multigrid.cycle=W"}, false, false},
            {"3 sweeps", {"solver.linear.multigrid.smoothing_steps=3"}, false, false},
            {"Jacobi", {"solver.linear.multigrid.smoother=jacobi"}, false, false},
            {"coarsest level CRS", {"solver.linear.multigrid.coarse_format=CRS"}, true, !DEVICE_CRS},
            {"TET4, coarsest level CRS",
             {"mesh.box.type=TET4", "solver.linear.multigrid.coarse_format=CRS"},
             true,
             !DEVICE_CRS},
    };
    for (const auto &c : cases) {
        if ((c.one_rank && distributed()) || (c.host && space != "host")) continue;
        int cycles[3];
        for (int k = 0; k < 3; ++k) {
            Overrides reference{"mesh.box={n: [4, 2, 4], max: [1, 0.5, 1]}", "mesh.semistructured_level=" + std::to_string(2 << k)};
            for (const auto &o : c.overrides) {
                if (o.compare(0, 5, "mesh.") == 0) reference.push_back(o);
            }
            Overrides o = reference;
            o.insert(o.end(), solver.begin(), solver.end());
            o.insert(o.end(), c.overrides.begin(), c.overrides.end());
            const double a = square_error(reference);
            const double b = solve(o, &cycles[k]);
            if (root()) printf("%s %s level %d: %d cycles, error %.6e, CG %.6e\n", space.c_str(), c.what, 2 << k, cycles[k], b, a);
            SFEM_TEST_ASSERT(a > 0 && std::abs(a - b) < agreement * a);
        }
        // The lattice's micro tetrahedra get flatter with every level.
        const int grow = std::string(c.what).compare(0, 4, "TET4") == 0 ? 6 : 2;
        SFEM_TEST_ASSERT(cycles[2] <= cycles[1] + grow && cycles[2] < 25);
    }

    // Every node of the coarsest level is constrained.
    if (!distributed()) {
        const Overrides one{"mesh.box={n: [1, 1, 1]}", "mesh.semistructured_level=8"};
        const double    reference = square_error(one);
        for (const char *const smoother : {"chebyshev", "jacobi"}) {
            Overrides o = one;
            o.insert(o.end(), solver.begin(), solver.end());
            o.push_back(std::string("solver.linear.multigrid.smoother=") + smoother);
            int          cycles = 0;
            const double e      = solve(o, &cycles);
            printf("%s one macro element, %s: %d cycles\n", space.c_str(), smoother, cycles);
            SFEM_TEST_ASSERT(e > 0 && std::abs(e - reference) < agreement * reference && cycles < 25);
        }
    }

    // The coarsest level is the mesh before its refinement.
    for (const char *const type : {"HEX8", "TET4"}) {
        const std::string box = std::string("mesh.box={type: ") + type + ", n: [4, 2, 4]}";
        auto              p = assemble(SQUARE, {box, "mesh.semistructured_level=4"}), unrefined = assemble(SQUARE, {box});
        SFEM_TEST_ASSERT(p && unrefined);
        auto levels = sfem::create_gmg_data(p->function());
        SFEM_TEST_ASSERT(levels && levels->functions.size() == 3);
        const auto dofs = [&](const int l) { return levels->functions[l]->space()->n_dofs_global(); };
        if (root()) printf("%s %s levels of %ld, %ld and %ld dofs\n", space.c_str(), type, (long)dofs(0), (long)dofs(1), (long)dofs(2));
        SFEM_TEST_ASSERT(dofs(2) == unrefined->function()->space()->n_dofs_global());
        SFEM_TEST_ASSERT(dofs(0) > 5 * dofs(1) && dofs(1) > 4 * dofs(2));
    }

    // Too few cycles are a failure.
    auto p = assemble(SQUARE, {"mesh.semistructured_level=2", "solver.linear.type=multigrid", "solver.linear.max_it=2"});
    SFEM_TEST_ASSERT(p && p->run() != SFEM_SUCCESS);
    if (distributed()) return SFEM_TEST_SUCCESS;  // a failed set-up ends the job there

    // What it does not go with.
    const Overrides wrong[] = {{},
                               {"mesh.semistructured_level=2", "solver.linear.format=CRS"},
                               {"mesh.semistructured_level=2", "solver.linear.preconditioner=jacobi"},
                               {"mesh.semistructured_level=2", "solver.linear.multigrid.cycle=F"},
                               {"mesh.semistructured_level=2", "solver.linear.multigrid.smoother=ilu"},
                               {"mesh.semistructured_level=2", "solver.linear.multigrid.smoothing_steps=0"},
                               {"mesh.semistructured_level=2", "solver.linear.multigrid.coarse_format=CSR"}};
    for (Overrides o : wrong) {
        o.push_back("solver.linear.type=multigrid");
        SFEM_TEST_ASSERT(assemble(SQUARE, o) == nullptr);
    }
    return SFEM_TEST_SUCCESS;
}

// Every owned node of the finer level gets the constant of the coarser one, on several ranks also a node inside an
// edge or a face whose elements are all of other ranks: on 7 ranks there are such.
int test_prolongation_of_constants() {
    const auto space_of = [](const std::string &type) -> std::shared_ptr<sfem::FunctionSpace> {
        auto p = assemble(SQUARE, {"mesh.box={type: " + type + ", n: [4, 2, 4]}", "mesh.semistructured_level=4"});
        return p ? p->function()->space() : nullptr;
    };
    for (const std::string type : {"HEX8", "TET4"}) {
        auto fine = space_of(type);
        SFEM_TEST_ASSERT(fine != nullptr);
        for (const int level : {2, 1}) {
            auto coarse = fine->derefine(level);
            auto P      = sfem::create_hierarchical_prolongation(coarse, fine, sfem::EXECUTION_SPACE_HOST);
            auto x = sfem::create_host_buffer<real_t>(coarse->n_dofs()), y = sfem::create_host_buffer<real_t>(fine->n_dofs());
            std::fill(x->data(), x->data() + coarse->n_dofs(), real_t(1));
            SFEM_TEST_ASSERT(P->apply(x->data(), y->data()) == SFEM_SUCCESS);
            ptrdiff_t wrong = 0;
            for (ptrdiff_t i = 0; i < fine->n_dofs_owned(); ++i) wrong += !(std::abs(y->data()[i] - 1) < 1e-6);
            wrong = fine->mesh()->comm()->sum(wrong);
            if (root()) printf("%s level %d to 4: %td nodes without the constant\n", type.c_str(), level, wrong);
            SFEM_TEST_ASSERT(wrong == 0);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// A thin box held at one edge: the first cycles raise the residual, the others lower it steadily. And a tolerance
// below the rounding: the cycles end when they no longer lower the residual.
int test_multigrid_stall() {
    const Overrides thin{"mesh.box={n: [4, 4, 4], max: [0.05, 1, 1]}",
                         "mesh.semistructured_level=4",
                         "mesh.sidesets=[{name: z0, plane: {axis: z, at: min}}]",
                         "loads={source: {value: 1}}",
                         "dirichlet_conditions=[{type: sideset, format: name, name: z0, value: 0, component: 0}]",
                         "solver.linear={type: multigrid, rtol: 1e-2, max_it: 1000, multigrid: {smoother: jacobi}}"};
    auto            p = assemble(SQUARE, thin);
    SFEM_TEST_ASSERT(p != nullptr);
    const int status = p->run();
    if (root())
        printf("%s thin box: %d cycles, relative residual %.1e\n", space.c_str(), p->iterations(), p->relative_residual());
    SFEM_TEST_ASSERT(status == SFEM_SUCCESS && p->iterations() > 20);

    p = assemble(SQUARE, {"mesh.semistructured_level=4", "solver.linear={type: multigrid, max_it: 2000, rtol: 1e-30, atol: 0}"});
    SFEM_TEST_ASSERT(p && p->run() != SFEM_SUCCESS);
    if (root())
        printf("%s beyond the rounding: %d cycles, relative residual %.1e\n",
               space.c_str(),
               p->iterations(),
               p->relative_residual());
    SFEM_TEST_ASSERT(p->iterations() < 200 && p->relative_residual() < sfem::test::tol(1e-10, 5e-5));
    return SFEM_TEST_SUCCESS;
}

// Where rounding holds the residual above a tolerance that the precision allows for, the solution is there.
int test_rounding_above_the_tolerance() {
    const char *const rtol = sizeof(real_t) == 4 ? "solver.linear.rtol=3e-7" : "solver.linear.rtol=5e-16";
    for (const char *const solver : {"solver.linear.type=multigrid", "solver.linear.preconditioner=multigrid", "solver.linear.max_it=9000"}) {
        const Overrides fine{"mesh.box={n: [4, 2, 4], max: [1, 0.5, 1]}", "mesh.semistructured_level=8"};
        const double    reference = square_error(fine);
        auto            p         = assemble(SQUARE, {fine[0], fine[1], rtol, solver});
        SFEM_TEST_ASSERT(reference > 0 && p);
        const int status = p->run();
        if (root()) {
            printf("%s %s: %d iterations, relative residual %.1e\n",
                   space.c_str(),
                   solver,
                   p->iterations(),
                   p->relative_residual());
        }
        SFEM_TEST_ASSERT(status == SFEM_SUCCESS && p->relative_residual() > std::numeric_limits<real_t>::epsilon());
        const double e = square_error({fine[0], fine[1], rtol, solver});
        SFEM_TEST_ASSERT(std::abs(e - reference) < agreement * reference);
    }
    return SFEM_TEST_SUCCESS;
}

// The tolerance is that of the residual, whatever the solver stops on: CG with multigrid ends on flat elements where
// sqrt(r . z) has it and the residual is a hundred times larger.
int test_residual_tolerance() {
    // In float32 the solution of the flatter box has 2 % of rounding, and no solver says that it converged.
    const std::string thickness = sizeof(real_t) == 4 ? "0.2" : "0.02";
    for (const std::string type : {"HEX8", "TET4"}) {
        for (const char *const linear : {"{type: cg, preconditioner: multigrid}", "{type: cg, preconditioner: jacobi}"}) {
            auto p = assemble(SQUARE,
                              {"mesh.box={type: " + type + ", n: [4, 4, 4], max: [" + thickness + ", 1, 1]}",
                               "mesh.semistructured_level=4",
                               "mesh.sidesets=[{name: z0, plane: {axis: z, at: min}}]",
                               "dirichlet_conditions=[{type: sideset, format: name, name: z0, value: 0, component: 0}]",
                               std::string("solver.linear=") + linear});
            SFEM_TEST_ASSERT(p != nullptr);
            const int status = p->run();
            if (root()) {
                printf("%s %s %s: %d iterations, relative residual %.1e\n",
                       space.c_str(),
                       type.c_str(),
                       linear,
                       p->iterations(),
                       p->relative_residual());
            }
            SFEM_TEST_ASSERT(status == SFEM_SUCCESS && p->relative_residual() <= sfem::test::tol(1e-8, 1e-3));
        }
    }
    // Loose tolerances: the first solve may leave the residual as large as it was.
    const std::string z0    = "mesh.sidesets=[{name: z0, plane: {axis: z, at: min}}]";
    const std::string fixed = "dirichlet_conditions=[{type: sideset, format: name, name: z0, value: 0, component: 0}]";
    for (const double rtol : {0.5, 0.1, 1e-2, 1e-3}) {
        const auto given = "rtol: " + std::to_string(rtol) + "}";
        for (const std::string type : {"HEX8", "TET4"}) {
            auto p = assemble(SQUARE,
                              {"mesh.box={type: " + type + ", n: [4, 4, 4], max: [" + thickness + ", 1, 1]}",
                               "mesh.semistructured_level=4",
                               z0,
                               fixed,
                               "solver.linear={type: cg, preconditioner: multigrid, " + given});
            SFEM_TEST_ASSERT(p && p->run() == SFEM_SUCCESS && p->relative_residual() <= rtol);
        }
        auto p = assemble(SQUARE,
                          {"mesh.box={type: HEX8, checkerboard: true, n: [4, 4, 4]}",
                           "mesh.semistructured_level=4",
                           z0,
                           fixed,
                           "material={blocks: [{name: white, kappa: 1}, {name: black, kappa: 1e6}]}",
                           "solver.linear={type: cg, preconditioner: jacobi, " + given});
        SFEM_TEST_ASSERT(p && p->run() == SFEM_SUCCESS && p->relative_residual() <= rtol);
    }
    // max_it is that of all solves together.
    for (const int max_it : {44, 60}) {
        auto p = assemble(
                SQUARE,
                {"mesh.box={type: HEX8, n: [4, 4, 4], max: [0.02, 1, 1]}",
                 "mesh.semistructured_level=4",
                 z0,
                 fixed,
                 "solver.linear={type: cg, preconditioner: multigrid, rtol: 1e-8, max_it: " + std::to_string(max_it) + "}"});
        SFEM_TEST_ASSERT(p != nullptr);
        const int  status  = p->run();
        const bool reached = p->relative_residual() <= 1e-8;
        SFEM_TEST_ASSERT(p->iterations() <= max_it && (status == SFEM_SUCCESS) == reached);
    }
    return SFEM_TEST_SUCCESS;
}

// kappa du/dz = 3 at the top: u = 5 + 3 z / 4, which the elements represent.
int test_flux() {
    for (const char *const type : {"HEX8", "TET4"}) {
        const double e =
                error(COLUMN, {std::string("mesh.box.type=") + type}, [](double, double, double z) { return 5 + 0.75 * z; });
        if (root()) printf("%s flux, error %.1e\n", space.c_str(), e);
        SFEM_TEST_ASSERT(e >= 0 && e < sfem::test::tol(1e-6, 5e-3));
    }
    // On a refined mesh too, which the multigrid needs.
    for (const char *const type : {"HEX8", "TET4"}) {
        for (const char *const preconditioner : {"jacobi", "multigrid"}) {
            const double e = error(COLUMN,
                                   {std::string("mesh.box.type=") + type,
                                    "mesh.semistructured_level=4",
                                    std::string("solver.linear.preconditioner=") + preconditioner},
                                   [](double, double, double z) { return 5 + 0.75 * z; });
            if (root()) printf("%s flux, error %.1e\n", space.c_str(), e);
            SFEM_TEST_ASSERT(e >= 0 && e < sfem::test::tol(1e-6, 5e-3));
        }
    }
    return SFEM_TEST_SUCCESS;
}

// The column in two blocks, lower and upper, written to a file with its sidesets: read whole, and the
// upper block alone, whose sideset then has another block number than in the file. A sideset names its faces by
// the elements' numbers in the file, so mesh.reorder refuses it; the nodes keep theirs, but for the new ones of a
// refined mesh.
int test_file_sidesets() {
    auto comm  = sfem::Communicator::world();
    int  token = int(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000007);
    comm->broadcast(&token, 1, 0);
    const auto dir = std::filesystem::temp_directory_path() / ("sfem_file_sidesets_" + space + "_" + std::to_string(token));
    if (root()) {
        std::filesystem::create_directories(dir);
        auto mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 4, 4, 4, 0, 0, 0, 1, 1, 2);
        auto upper = mesh->select_elements([](const geom_t, const geom_t, const geom_t z) { return z > 1; });
        SFEM_TEST_ASSERT(upper.size() == 1 && mesh->split_block(upper[0].second, "upper") == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(mesh->write(smesh::Path(dir.string()) / "column") == SFEM_SUCCESS);
        auto refined = smesh::to_semistructured(2, sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 2), true, false);
        SFEM_TEST_ASSERT(refined && refined->write(smesh::Path(dir.string()) / "refined") == SFEM_SUCCESS);
        for (const bool top : {false, true}) {
            auto sides = sfem::Sideset::create_from_selector(
                    mesh, [=](const geom_t, const geom_t, const geom_t z) { return top ? z > 2 - 1e-5 : z < 1e-5; });
            int written = 0;
            for (const auto &s : sides) {
                if (!s->size()) continue;
                SFEM_TEST_ASSERT(mesh->block(s->block_id())->name() == "upper" ? top : !top);
                SFEM_TEST_ASSERT(s->write(smesh::Path(dir.string()) / (top ? "top" : "bottom")) == SFEM_SUCCESS);
                ++written;
            }
            SFEM_TEST_ASSERT(written == 1);
        }
    }
    comm->barrier();
    const std::string d     = dir.string();
    const std::string whole = "mesh={path: " + d + "/column, sidesets: [{name: bottom, file: " + d + "/bottom}, {name: top, file: " + d + "/top}]}";
    const std::string part  = "mesh={path: " + d + "/column, blocks: [upper], sidesets: [{name: bottom, plane: {axis: z, at: min}}, {name: top, file: " +
                             d + "/top}]}";
    const std::string own   = "loads.neumann=[{type: sideset, format: file, path: " + d + "/top, value: 3, component: 0}]";
    const auto        exact = [](const double z0) { return [z0](double, double, double z) { return 5 + 0.75 * (z - z0); }; };
    // Refined, the elements keep their numbers and the file's nodes theirs: 0 to 24 are the bottom's.
    std::string bottom = "dirichlet_conditions=[{type: nodeset, component: 0, value: 5, nodes: [0";
    for (int i = 1; i < 25; ++i) bottom += ", " + std::to_string(i);
    bottom += "]}]";
    const std::string mg   = "solver.linear.type=multigrid";
    const std::string fine = "mesh.semistructured_level=2";
    const double      e[6] = {error(COLUMN, {whole}, exact(0)),
                              error(COLUMN, {whole, own}, exact(0)),
                              error(COLUMN, {part}, exact(1)),
                              error(COLUMN, {part, own}, exact(1)),
                              error(COLUMN, {whole, own, fine, mg}, exact(0)),
                              error(COLUMN, {whole, bottom}, exact(0))};
    if (root()) {
        printf("%s errors: whole %g %g, upper block %g %g, refined %g, listed nodes %g\n",
               space.c_str(),
               e[0],
               e[1],
               e[2],
               e[3],
               e[4],
               e[5]);
    }
    for (const double error : e) SFEM_TEST_ASSERT(error >= 0 && error < sfem::test::tol(1e-6, 1e-5));

    {
        auto            column  = sfem::Mesh::create_from_file(sfem::Communicator::self(), smesh::Path(d) / "column");
        auto            p       = assemble(COLUMN, {whole, fine});
        SFEM_TEST_ASSERT(column && p);
        auto            fs      = p->function()->space();
        auto            ids     = fs->file_node_ids();
        const ptrdiff_t n_owned = fs->n_dofs_owned();
        ptrdiff_t       of_file = 0;
        SFEM_TEST_ASSERT(ids != nullptr);
        for (ptrdiff_t i = 0; i < fs->mesh()->n_nodes(); ++i) {
            const ptrdiff_t id = ids->data()[i];
            if (id >= column->n_nodes()) continue;
            of_file += i < n_owned;
            for (int k = 0; k < 3; ++k) {
                SFEM_TEST_ASSERT(std::abs(fs->mesh()->points()->data()[k][i] - column->points()->data()[k][id]) < 1e-6);
            }
        }
        SFEM_TEST_ASSERT(comm->sum(of_file) == column->n_nodes());
    }

    const std::string planes = "mesh={path: " + d +
                               "/column, reorder: hilbert3, sidesets: [{name: bottom, plane: {axis: z, at: min}}, "
                               "{name: top, plane: {axis: z, at: max}}]}";
    const std::string plain  = "mesh.packed=false";
    for (const Overrides &o : {Overrides{planes}, Overrides{planes, bottom}, Overrides{planes, bottom, plain}}) {
        const double reordered = error(COLUMN, o, exact(0));
        if (root()) printf("%s errors: reordered %g\n", space.c_str(), reordered);
        SFEM_TEST_ASSERT(reordered >= 0 && reordered < sfem::test::tol(1e-6, 1e-5));
    }
    if (!distributed()) {  // a failed set-up ends the job there
        SFEM_TEST_ASSERT(assemble(COLUMN, {whole, "mesh.reorder=hilbert3"}) == nullptr);
        SFEM_TEST_ASSERT(assemble(COLUMN, {planes, own}) == nullptr);
        SFEM_TEST_ASSERT(assemble(COLUMN, {planes, bottom, fine}) == nullptr);
        SFEM_TEST_ASSERT(assemble(COLUMN, {"mesh.path=" + d + "/refined", fine}) == nullptr);  // refined already
    }
    comm->barrier();
    if (root()) std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

int test_blocks() {
    // The same value in both blocks is the uniform problem.
    const Overrides board{box(8), "mesh.box.checkerboard=true"};
    Overrides       same = board, twice = board, half = board;
    same.push_back("material={blocks: [{name: white, kappa: 1}, {name: black, kappa: 1}]}");
    const double uniform = square_error({box(8)});
    const double e       = square_error(same);
    SFEM_TEST_ASSERT(uniform > 0 && std::abs(e - uniform) < agreement * uniform);

    // kappa and s doubled in one block, and halved in the other: the blocks' values reach the blocks
    // they name, and the two problems, one twice the other, have one solution.
    twice.push_back("material={kappa: 1, blocks: [{name: white, kappa: 2}, {name: black}]}");
    twice.push_back("loads.source={value: 1, blocks: [{name: white, value: 2}]}");
    half.push_back("material={kappa: 1, blocks: [{name: white}, {name: black, kappa: 0.5}]}");
    half.push_back("loads.source={value: 1, blocks: [{name: black, value: 0.5}]}");
    auto a = assemble(SQUARE, twice);
    auto b = assemble(SQUARE, half);
    SFEM_TEST_ASSERT(a && b && a->run() == SFEM_SUCCESS && b->run() == SFEM_SUCCESS);
    auto            ua = on_host(*a), ub = on_host(*b);
    const ptrdiff_t n    = a->function()->space()->n_dofs_owned();
    double          diff = 0, away = 0;
    auto            points = a->function()->space()->mesh()->points()->data();
    for (ptrdiff_t i = 0; i < n; ++i) {
        diff = std::max(diff, (double)std::abs(ua->data()[i] - ub->data()[i]));
        away = std::max(away, (double)std::abs(ua->data()[i] - square(points[0][i], points[2][i])));
    }
    auto comm = sfem::Communicator::world();
    SFEM_TEST_ASSERT(comm->max(diff) < sfem::test::tol(1e-8, 1e-6));
    SFEM_TEST_ASSERT(comm->max(away) > 1e-3);  // not the uniform problem's

    // A block left out has the coefficient of the material.
    Overrides left_out            = twice;
    left_out[left_out.size() - 2] = "material={kappa: 1, blocks: [{name: white, kappa: 2}]}";
    auto c                        = assemble(SQUARE, left_out);
    SFEM_TEST_ASSERT(c && c->run() == SFEM_SUCCESS);
    auto uc = on_host(*c);
    diff    = 0;
    for (ptrdiff_t i = 0; i < n; ++i) diff = std::max(diff, (double)std::abs(ua->data()[i] - uc->data()[i]));
    SFEM_TEST_ASSERT(comm->max(diff) < sfem::test::tol(1e-10, 1e-7));

    if (distributed()) return SFEM_TEST_SUCCESS;  // a failed set-up ends the job there
    for (const char *const wrong : {"material={blocks: [{name: white, kappa: 2}]}",
                                    "material={type: GeneratedLaplace, blocks: [{name: white, kappa: 2}, {name: black}]}",
                                    "material={kappa: 1, blocks: [{name: red, kappa: 2}]}"}) {
        SFEM_TEST_ASSERT(assemble(SQUARE, {"mesh.box.checkerboard=true", wrong}) == nullptr);
    }
    SFEM_TEST_ASSERT(assemble(SQUARE, {"loads.source={value: 1, blocks: [{name: red, value: 2}]}"}) == nullptr);
    return SFEM_TEST_SUCCESS;
}

// The files of a run on any number of ranks: a mesh, whole, and the solution at its nodes.
int test_output() {
    auto comm  = sfem::Communicator::world();
    int  token = int(std::chrono::steady_clock::now().time_since_epoch().count() % 1000000007);
    comm->broadcast(&token, 1, 0);
    const auto dir = std::filesystem::temp_directory_path() / ("sfem_poisson_" + space + "_" + std::to_string(token));
    struct {
        const char *type;
        int         refine;
        ptrdiff_t   nodes;
    } const cases[] = {{"HEX8", 0, 125}, {"HEX8", 2, 729}, {"TET4", 2, 0}};
    for (const auto &c : cases) {
        auto p = assemble(COLUMN,
                          {"output.path=" + dir.string(),
                           std::string("mesh.box.type=") + c.type,
                           "mesh.semistructured_level=" + std::to_string(c.refine)});
        SFEM_TEST_ASSERT(p && p->run() == SFEM_SUCCESS);
        auto            fs      = p->function()->space();
        const ptrdiff_t n_nodes = comm->sum(fs->n_dofs_owned());
        const ptrdiff_t n_macro = comm->sum(distributed() ? fs->mesh()->distributed()->n_elements_owned() : fs->mesh()->n_elements());
        SFEM_TEST_ASSERT(!c.nodes || n_nodes == c.nodes);
        double worst = 0;
        if (root()) {
            auto                mesh = sfem::Mesh::create_from_file(sfem::Communicator::self(), smesh::Path((dir / "mesh").string()));
            std::vector<real_t> u(n_nodes + 1);
            FILE               *file = fopen((dir / "out" / ("u.000000000.float" + std::to_string(8 * sizeof(real_t)))).c_str(), "rb");
            SFEM_TEST_ASSERT(mesh && file != nullptr);
            const size_t read = fread(u.data(), sizeof(real_t), u.size(), file);
            fclose(file);
            SFEM_TEST_ASSERT(read == size_t(n_nodes) && mesh->n_nodes() == n_nodes);
            SFEM_TEST_ASSERT(std::filesystem::exists(dir / "out" / "time.txt"));
            for (ptrdiff_t i = 0; i < n_nodes; ++i) {
                worst = std::max(worst, std::abs(u[i] - (5 + 0.75 * mesh->points()->data()[2][i])));
            }
            SFEM_TEST_ASSERT(mesh->n_elements() == n_macro * (c.refine ? c.refine * c.refine * c.refine : 1));
            std::filesystem::remove_all(dir);
        }
        comm->barrier();
        SFEM_TEST_ASSERT(comm->max(worst) < sfem::test::tol(1e-6, 1e-3));
    }
    return SFEM_TEST_SUCCESS;
}

int test_refused() {
    // Misspelt keys, and what has no meaning here.
    SFEM_TEST_ASSERT(sfem::PoissonCase::parse(SQUARE, "", {"loads.sources.value=1"}) == nullptr);
    SFEM_TEST_ASSERT(sfem::PoissonCase::parse(SQUARE, "", {"regime=dynamic"}) == nullptr);
    SFEM_TEST_ASSERT(sfem::PoissonCase::parse(SQUARE, "", {"material={kapa: 2}"}) == nullptr);
    SFEM_TEST_ASSERT(sfem::PoissonCase::parse(SQUARE, "", {"material={kappa: 1, blocks: [{name: white, kapa: 2}]}"}) == nullptr);
    if (distributed()) return SFEM_TEST_SUCCESS;  // a failed set-up ends the job there
    SFEM_TEST_ASSERT(assemble("mesh: {box: {n: [2, 2, 2]}}", {}) == nullptr);
    SFEM_TEST_ASSERT(assemble(SQUARE, {"mesh.box.type=PYRAMID5"}) == nullptr);
    SFEM_TEST_ASSERT(assemble(COLUMN,
                              {"loads.neumann=[{type: sideset, format: name, name: top, value: 3, component: 0, profile: "
                               "{type: linear}}]"}) == nullptr);
    // A mistake in the options of the multigrid, also where they are not used.
    for (const char *const wrong : {"smoother=ilu", "cycle=F", "smoothing_steps=-3", "coarse_format=MFF"}) {
        SFEM_TEST_ASSERT(assemble(SQUARE, {std::string("solver.linear.multigrid.") + wrong}) == nullptr);
    }
    // The status of a solve that has not converged.
    auto p = assemble(SQUARE, {"solver.linear.max_it=2"});
    SFEM_TEST_ASSERT(p && p->run() != SFEM_SUCCESS && p->relative_residual() > 1e-10);
    return SFEM_TEST_SUCCESS;
}

int test_not_distributed() {
    SFEM_TEST_ASSERT(assemble(SQUARE, {}) == nullptr);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    std::vector<std::string> spaces{"host"};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back("device");
#endif
    if (distributed()) {
        // The device product has no exchange between ranks.
        space = "device";
        SFEM_RUN_TEST(test_not_distributed);
        spaces.resize(1);
    }
    for (const auto &s : spaces) {
        space = s;
        SFEM_RUN_TEST(test_order);
        SFEM_RUN_TEST(test_formats);
        SFEM_RUN_TEST(test_operators);
        SFEM_RUN_TEST(test_multigrid);
        SFEM_RUN_TEST(test_multigrid_solver);
        SFEM_RUN_TEST(test_prolongation_of_constants);
        SFEM_RUN_TEST(test_multigrid_stall);
        SFEM_RUN_TEST(test_rounding_above_the_tolerance);
        SFEM_RUN_TEST(test_residual_tolerance);
        SFEM_RUN_TEST(test_flux);
        SFEM_RUN_TEST(test_file_sidesets);
        SFEM_RUN_TEST(test_blocks);
        SFEM_RUN_TEST(test_output);
        SFEM_RUN_TEST(test_refused);
    }
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
