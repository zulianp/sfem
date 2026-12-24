// The Poisson driver's problem (sfem::Poisson) against the series solution of -div(grad u) = 1 on
// the unit square, extended along y: the order of convergence of each element, the same solution
// from every format and preconditioner, the flux of a Neumann condition, coefficients and sources
// per block, the written output, and the cases that are refused. On the host and the device.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include <unistd.h>

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_Poisson.hpp"
#include "sfem_PoissonCase.hpp"
#include "sfem_test.hpp"

namespace {
    using Overrides = std::vector<std::string>;

    std::string space = "host";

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
material: {type: GeneratedLaplace, kappa: 4}
loads:
  neumann:
    - {type: sideset, format: name, name: top, value: 3, component: 0}
dirichlet_conditions:
  - {type: sideset, format: name, name: bottom, value: 5, component: 0}
solver: {linear: {rtol: 1e-12}}
log: {level: quiet}
)";

    std::unique_ptr<sfem::Poisson> assemble(const char *const yaml, Overrides overrides) {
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
    real_t square(const real_t x, const real_t z) {
        real_t u = x * (1 - x) / 2;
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
        return error(SQUARE, overrides, [](real_t x, real_t, real_t z) { return square(x, z); }, iterations);
    }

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
            {"HEX8 in macro elements of 4", {"mesh.refine=4"}, 4, 1.9, true},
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
                SFEM_TEST_ASSERT(std::abs(e - reference) < 1e-5 * reference);
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// One V-cycle per iteration: on cubes they do not grow with the level, where Jacobi's double. On flat
// elements, where an undamped smoother amplifies, they grow (a point smoother) but stay the fewer.
int test_multigrid() {
    if (distributed()) return SFEM_TEST_SUCCESS;
    for (const double thickness : {0.5, 0.125, 0.05}) {
        int mg[2], jacobi[2];
        for (int k = 0; k < 2; ++k) {
            const Overrides o{"mesh.box={n: [4, 2, 4], max: [1, " + std::to_string(thickness) + ", 1]}",
                              "mesh.refine=" + std::to_string(2 << k)};
            Overrides       cycle = o;
            cycle.push_back("solver.linear.preconditioner=multigrid");
            const double a = square_error(o, &jacobi[k]);
            const double b = square_error(cycle, &mg[k]);
            SFEM_TEST_ASSERT(a > 0 && std::abs(a - b) < 1e-5 * a);
        }
        printf("%s thickness %g, iterations at levels 2 and 4: jacobi %d %d, multigrid %d %d\n",
               space.c_str(),
               thickness,
               jacobi[0],
               jacobi[1],
               mg[0],
               mg[1]);
        SFEM_TEST_ASSERT(3 * mg[1] < jacobi[1]);
        if (thickness == 0.5) SFEM_TEST_ASSERT(mg[1] <= mg[0] + 1);
    }
    // It needs the levels of a semi-structured mesh.
    SFEM_TEST_ASSERT(assemble(SQUARE, {"solver.linear.preconditioner=multigrid"}) == nullptr);
    return SFEM_TEST_SUCCESS;
}

// kappa du/dz = 3 at the top: u = 5 + 3 z / 4, which the elements represent.
int test_flux() {
    for (const char *const type : {"HEX8", "TET4"}) {
        const double e =
                error(COLUMN, {std::string("mesh.box.type=") + type}, [](real_t, real_t, real_t z) { return 5 + 0.75 * z; });
        SFEM_TEST_ASSERT(e >= 0 && e < 1e-6);
    }
    if (distributed()) return SFEM_TEST_SUCCESS;
    // On a refined mesh too, which the multigrid needs.
    for (const char *const preconditioner : {"jacobi", "multigrid"}) {
        const double e = error(COLUMN,
                               {"mesh.refine=4", std::string("solver.linear.preconditioner=") + preconditioner},
                               [](real_t, real_t, real_t z) { return 5 + 0.75 * z; });
        SFEM_TEST_ASSERT(e >= 0 && e < 1e-6);
    }
    return SFEM_TEST_SUCCESS;
}

// The column in two blocks, lower and upper, written to a file with its sidesets: read whole, and the
// upper block alone, whose sideset then has another block number than in the file. A sideset names its faces by
// the elements' numbers in the file, so mesh.reorder refuses it.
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
    const auto        exact = [](const real_t z0) { return [z0](real_t, real_t, real_t z) { return 5 + 0.75 * (z - z0); }; };
    const double      e[4]  = {error(COLUMN, {whole}, exact(0)),
                               error(COLUMN, {whole, own}, exact(0)),
                               error(COLUMN, {part}, exact(1)),
                               error(COLUMN, {part, own}, exact(1))};
    if (root()) printf("%s errors: whole %g %g, upper block %g %g\n", space.c_str(), e[0], e[1], e[2], e[3]);
    for (const double error : e) SFEM_TEST_ASSERT(error >= 0 && error < 1e-6);

    if (!distributed()) {  // a failed set-up ends the job there
        SFEM_TEST_ASSERT(assemble(COLUMN, {whole, "mesh.reorder=hilbert3"}) == nullptr);
        const std::string planes = "mesh={path: " + d + "/column, reorder: hilbert3, sidesets: [{name: bottom, plane: {axis: z, at: min}}, "
                                   "{name: top, plane: {axis: z, at: max}}]}";
        const double reordered = error(COLUMN, {planes}, exact(0));
        SFEM_TEST_ASSERT(reordered >= 0 && reordered < 1e-6);
        SFEM_TEST_ASSERT(assemble(COLUMN, {planes, own}) == nullptr);
    }
    comm->barrier();
    if (root()) std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

int test_blocks() {
    // The same value in both blocks is the uniform problem.
    const Overrides board{box(8), "mesh.box.checkerboard=true"};
    Overrides       same = board, twice = board, half = board;
    same.push_back("material={type: GeneratedLaplace, blocks: [{name: white, kappa: 1}, {name: black, kappa: 1}]}");
    const double uniform = square_error({box(8)});
    const double e       = square_error(same);
    SFEM_TEST_ASSERT(uniform > 0 && std::abs(e - uniform) < 1e-5 * uniform);

    // kappa and s doubled in one block, and halved in the other: the blocks' values reach the blocks
    // they name, and the two problems, one twice the other, have one solution.
    twice.push_back("material={type: GeneratedLaplace, kappa: 1, blocks: [{name: white, kappa: 2}, {name: black}]}");
    twice.push_back("loads.source={value: 1, blocks: [{name: white, value: 2}]}");
    half.push_back("material={type: GeneratedLaplace, kappa: 1, blocks: [{name: white}, {name: black, kappa: 0.5}]}");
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
    SFEM_TEST_ASSERT(comm->max(diff) < 1e-8);
    SFEM_TEST_ASSERT(comm->max(away) > 1e-3);  // not the uniform problem's

    if (distributed()) return SFEM_TEST_SUCCESS;  // a failed set-up ends the job there
    SFEM_TEST_ASSERT(assemble(SQUARE,
                              {"mesh.box.checkerboard=true",
                               "material={type: GeneratedLaplace, blocks: [{name: white, kappa: 2}]}"}) == nullptr);
    SFEM_TEST_ASSERT(assemble(SQUARE, {"loads.source={value: 1, blocks: [{name: red, value: 2}]}"}) == nullptr);
    return SFEM_TEST_SUCCESS;
}

int test_output() {
    if (distributed()) return SFEM_TEST_SUCCESS;
    const auto dir = std::filesystem::temp_directory_path() / ("sfem_poisson_" + space + "_" + std::to_string(getpid()));
    auto       p   = assemble(SQUARE, {"output.path=" + dir.string()});
    SFEM_TEST_ASSERT(p && p->run() == SFEM_SUCCESS);
    auto                u = on_host(*p);
    std::vector<double> written(u->size());
    FILE               *file = fopen((dir / "out" / "u.000000000.float64").c_str(), "rb");
    SFEM_TEST_ASSERT(file != nullptr);
    const size_t read = fread(written.data(), sizeof(double), written.size(), file);
    fclose(file);
    const bool mesh = std::filesystem::exists(dir / "mesh" / "meta.yaml");
    std::filesystem::remove_all(dir);
    SFEM_TEST_ASSERT(mesh && read == written.size());
    for (size_t i = 0; i < written.size(); ++i) SFEM_TEST_ASSERT(written[i] == (double)u->data()[i]);
    return SFEM_TEST_SUCCESS;
}

int test_refused() {
    // Misspelt keys, and what has no meaning here.
    SFEM_TEST_ASSERT(sfem::PoissonCase::parse(SQUARE, "", {"loads.sources.value=1"}) == nullptr);
    SFEM_TEST_ASSERT(sfem::PoissonCase::parse(SQUARE, "", {"regime=dynamic"}) == nullptr);
    if (distributed()) return SFEM_TEST_SUCCESS;  // a failed set-up ends the job there
    SFEM_TEST_ASSERT(assemble("mesh: {box: {n: [2, 2, 2]}}", {}) == nullptr);
    SFEM_TEST_ASSERT(assemble(SQUARE, {"mesh.box.type=PYRAMID5"}) == nullptr);
    SFEM_TEST_ASSERT(assemble(COLUMN,
                              {"loads.neumann=[{type: sideset, format: name, name: top, value: 3, component: 0, profile: "
                               "{type: linear}}]"}) == nullptr);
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
        SFEM_RUN_TEST(test_multigrid);
        SFEM_RUN_TEST(test_flux);
        SFEM_RUN_TEST(test_file_sidesets);
        SFEM_RUN_TEST(test_blocks);
        SFEM_RUN_TEST(test_output);
        SFEM_RUN_TEST(test_refused);
    }
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
