// Small cases through the whole playground, one per regime.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#ifdef _OPENMP
#include <omp.h>
#endif
#include <cstring>
#include <iterator>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>

#include "sfem_API.hpp"
#include "sfem_Checkpoint.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Function.hpp"
#include "sfem_Playground.hpp"
#include "sfem_playground_test_history.hpp"
#include "sfem_test.hpp"

namespace {
    std::unique_ptr<sfem::Playground> assemble(const char *yaml, const std::vector<std::string> &overrides = {}) {
        auto config = sfem::ElasticityCase::parse(yaml, "", overrides);
        if (!config) return nullptr;
        return sfem::Playground::create(sfem::Communicator::world(), *config);
    }

}  // namespace

// A body whose active strain is the same everywhere takes that shape without stress; with a ball inside,
// the same elements in one block or in two that alternate give the same solution.
int test_active_strain_inclusion() {
    const char *const yaml     = R"(
mesh:
  box: {n: [4, 4, 4]}
  sidesets:
    - {name: x0, plane: {axis: x, at: min}}
    - {name: y0, plane: {axis: y, at: min}}
    - {name: z0, plane: {axis: z, at: min}}
material: {type: NeoHookeanOgdenActiveStrainPacked, mu: 1, lambda: 1}
fields:
  - name: active_strain
    inclusion: {a11: 1.5, radius: 100}
    profile: {type: linear_ramp, start_time: 0, end_time: 1}
dirichlet_conditions:
  - {type: sideset, format: name, name: x0, component: 0, value: 0}
  - {type: sideset, format: name, name: y0, component: 1, value: 0}
  - {type: sideset, format: name, name: z0, component: 2, value: 0}
regime: quasi_static
time: {dt: 0.25, t_end: 1}
solver: {newton: {verbose: false, atol: 1e-10, rtol: 0}, linear: {format: MF, preconditioner: none}}
log: {level: quiet}
)";
    const std::string material = "material.type=";
    for (const std::string type : {"NeoHookeanOgdenActiveStrainPacked", "MooneyRivlinActiveStrainPacked"}) {
        for (const bool volume_preserving : {false, true}) {
            for (const char *const blocks : {"false", "true"}) {
                auto pg =
                        assemble(yaml,
                                 {material + type,
                                  std::string("mesh.box.checkerboard=") + blocks,
                                  std::string("fields.0.inclusion.volume_preserving=") + (volume_preserving ? "true" : "false")});
                SFEM_TEST_ASSERT(pg != nullptr);
                SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
                const real_t        side      = volume_preserving ? 1 / std::sqrt(real_t(1.5)) : real_t(1);
                const real_t        stretch[] = {1.5, side, side};
                auto                mesh      = pg->function()->space()->mesh();
                auto                xyz       = mesh->points()->data();
                const real_t *const u         = pg->solution()->data();
                real_t              error     = 0;
                for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
                    for (int d = 0; d < 3; ++d) error = std::max(error, std::abs(u[3 * i + d] - (stretch[d] - 1) * xyz[d][i]));
                }
                printf("  %s, volume_preserving %d, checkerboard %s: off the stress-free shape by %.2e\n",
                       type.c_str(),
                       (int)volume_preserving,
                       blocks,
                       (double)error);
                SFEM_TEST_ASSERT(error < sfem::test::tol(1e-6, 1e-5));
            }
        }

        std::map<std::array<int, 3>, std::array<real_t, 3>> displacement;
        real_t                                              difference = 0, size = 0;
        for (const char *const blocks : {"false", "true"}) {
            auto pg = assemble(yaml,
                               {material + type,
                                std::string("mesh.box.checkerboard=") + blocks,
                                "fields.0.inclusion.radius=0.3",
                                "fields.0.inclusion.a11=0.7",
                                "fields.0.inclusion.center=[0.6, 0.5, 0.4]"});
            SFEM_TEST_ASSERT(pg != nullptr);
            SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
            auto                mesh = pg->function()->space()->mesh();
            auto                xyz  = mesh->points()->data();
            const real_t *const u    = pg->solution()->data();
            for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
                std::array<int, 3> at;
                for (int d = 0; d < 3; ++d) at[d] = (int)std::lround(4 * xyz[d][i]);
                const auto entry = displacement.insert({at, {u[3 * i], u[3 * i + 1], u[3 * i + 2]}}).first;
                for (int d = 0; d < 3; ++d) {
                    difference = std::max(difference, std::abs(u[3 * i + d] - entry->second[d]));
                    size       = std::max(size, std::abs(u[3 * i + d]));
                }
            }
        }
        printf("  %s, a ball: %.2e between one block and two, displacement %.2e\n",
               type.c_str(),
               (double)difference,
               (double)size);
        SFEM_TEST_ASSERT(displacement.size() == 125 && size > 1e-2 && difference < sfem::test::tol(1e-7, 5e-6));

        // The same ball from a file, one value of the stretch per element of the two blocks; refused on a reordered mesh.
        auto space = sfem::FunctionSpace::create(
                sfem::Mesh::create_hex8_checkerboard_cube(sfem::Communicator::world(), 4, 4, 4, 0, 0, 0, 1, 1, 1), 3);
        auto                mesh = space->mesh();
        auto                xyz  = mesh->points()->data();
        std::vector<real_t> Fa;
        for (const auto &block : mesh->blocks()) {
            auto elements = block->elements()->data();
            for (ptrdiff_t e = 0; e < block->n_elements(); ++e) {
                const real_t center[] = {0.6, 0.5, 0.4};
                real_t       d2       = 0;
                for (int d = 0; d < 3; ++d) {
                    real_t c = 0;
                    for (int v = 0; v < 8; ++v) c += xyz[d][elements[v][e]] / 8;
                    d2 += (c - center[d]) * (c - center[d]);
                }
                const real_t a = d2 <= 0.09 ? 0.7 : 1;
                Fa.insert(Fa.end(), {a, 0, 0, 0, 1, 0, 0, 0, 1});
            }
        }
        const std::string path = "active_strain_" + type + ".raw";
        std::ofstream(path, std::ios::binary).write((const char *)Fa.data(), (std::streamsize)(Fa.size() * sizeof(real_t)));
        const std::vector<std::string> from_file = {
                material + type, "mesh.box.checkerboard=true", "fields=[{name: active_strain, file: " + path + "}]"};
        auto pg = assemble(yaml, from_file);
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto                mesh_f = pg->function()->space()->mesh();
        auto                xyz_f  = mesh_f->points()->data();
        const real_t *const u      = pg->solution()->data();
        real_t              off    = 0;
        for (ptrdiff_t i = 0; i < mesh_f->n_nodes(); ++i) {
            std::array<int, 3> at;
            for (int d = 0; d < 3; ++d) at[d] = (int)std::lround(4 * xyz_f[d][i]);
            for (int d = 0; d < 3; ++d) off = std::max(off, std::abs(u[3 * i + d] - displacement.at(at)[d]));
        }
        printf("  %s, the ball from a file: off by %.2e\n", type.c_str(), (double)off);
        SFEM_TEST_ASSERT(off < sfem::test::tol(1e-7, 2e-6));

        auto reordered = from_file;
        reordered.push_back("mesh.reorder=hilbert3");
        SFEM_TEST_ASSERT(assemble(yaml, reordered) == nullptr);
        std::filesystem::remove(path);
    }
    return SFEM_TEST_SUCCESS;
}

// Linear elasticity with the affine displacement u = A X on the whole boundary: trilinear elements
// represent it exactly, so the interior nodes take it to the solver's tolerance.
int test_steady_linear_patch() {
    const char *const yaml = R"(
mesh:
  box: {n: [3, 3, 3]}
  sidesets:
    - {name: x0, plane: {axis: x, at: min}}
    - {name: x1, plane: {axis: x, at: max}}
    - {name: y0, plane: {axis: y, at: min}}
    - {name: y1, plane: {axis: y, at: max}}
    - {name: z0, plane: {axis: z, at: min}}
    - {name: z1, plane: {axis: z, at: max}}
material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}
regime: steady
solver: {newton: {verbose: false, rtol: 1e-12}}
)";
    // The boundary values are set below, node by node, from u = A X.
    auto pg = assemble(yaml);
    SFEM_TEST_ASSERT(pg != nullptr);

    const real_t A[3][3] = {{0.01, 0.02, -0.01}, {0.0, -0.015, 0.005}, {0.02, 0.0, 0.01}};
    auto         f       = pg->function();
    auto         mesh    = f->space()->mesh();
    auto         xyz     = mesh->points()->data();
    const auto   n       = mesh->n_nodes();

    std::vector<idx_t> boundary;
    for (ptrdiff_t i = 0; i < n; ++i) {
        bool on = false;
        for (int d = 0; d < 3; ++d) on = on || std::abs(xyz[d][i]) < 1e-8 || std::abs(xyz[d][i] - 1) < 1e-8;
        if (on) boundary.push_back((idx_t)i);
    }
    auto dc = std::make_shared<sfem::DirichletConditions>(f->space());
    for (int d = 0; d < 3; ++d) {
        auto values = (real_t *)malloc(boundary.size() * sizeof(real_t));
        auto nodes  = (idx_t *)malloc(boundary.size() * sizeof(idx_t));
        for (size_t k = 0; k < boundary.size(); ++k) {
            const idx_t i = boundary[k];
            nodes[k]      = i;
            values[k]     = A[d][0] * xyz[0][i] + A[d][1] * xyz[1][i] + A[d][2] * xyz[2][i];
        }
        dc->add_condition(boundary.size(), boundary.size(), nodes, d, values);
    }
    f->add_constraint(dc);

    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    const real_t *const u = pg->solution()->data();
    for (ptrdiff_t i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d) {
            const real_t exact = A[d][0] * xyz[0][i] + A[d][1] * xyz[1][i] + A[d][2] * xyz[2][i];
            SFEM_TEST_ASSERT(std::abs(u[i * 3 + d] - exact) < sfem::test::tol(1e-10, 3e-8));
        }
    }
    return SFEM_TEST_SUCCESS;
}

const char *const STRETCH = R"(
mesh:
  box: {n: [3, 3, 3]}
  sidesets:
    - {name: left, plane: {axis: x, at: min}}
    - {name: right, plane: {axis: x, at: max}}
material: {type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
  - type: sideset
    format: name
    name: right
    component: 0
    value: 0.4
    profile: {type: linear_ramp, start_time: 0, end_time: 1, start_value: 0, end_value: 1}
regime: quasi_static
time: {dt: 0.25, t_end: 1}
solver: {newton: {verbose: false}}
)";

// The load ramps with time and every step converges; the stretched face ends where it was put.
int test_quasi_static_stretch() {
    auto pg = assemble(STRETCH);
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    auto       mesh = pg->function()->space()->mesh();
    auto       xyz  = mesh->points()->data();
    const auto u    = pg->solution()->data();
    real_t worst = 0;
    int    on_face = 0;
    for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
        if (std::abs(xyz[0][i] - 1) < 1e-6) {
            worst = std::max(worst, std::abs(u[i * 3] - real_t(0.4)));
            on_face++;
        }
    }
    printf("  %d nodes on the pulled face, largest deviation %g\n", on_face, (double)worst);
    SFEM_TEST_ASSERT(on_face == 16);
    SFEM_TEST_ASSERT(worst < 1e-14);
    return SFEM_TEST_SUCCESS;
}

// mesh.blocks: of a bar split at x = 0.5 into two blocks only "near" is read and stretched. The
// space holds only its nodes, and through packing each keeps its id in the file.
int test_mesh_blocks() {
    auto bar = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 6, 3, 3, 0, 0, 0, 1, 0.5, 0.5);
    auto picked = bar->select_elements([](const geom_t x, const geom_t, const geom_t) { return x < 0.5; });
    SFEM_TEST_ASSERT(picked.size() == 1);
    SFEM_TEST_ASSERT(bar->split_block(picked[0].second, "near") == SFEM_SUCCESS);
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_mesh_blocks_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    SFEM_TEST_ASSERT(bar->write(smesh::Path(dir) / "bar") == SFEM_SUCCESS);

    std::string yaml = std::string("mesh: {path: ") + dir + R"(/bar, blocks: [near],
  sidesets: [{name: left, plane: {axis: x, at: min}}, {name: right, plane: {axis: x, at: max}}]}
material: {type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
  - {type: sideset, format: name, name: right, component: 0, value: 0.1}
regime: steady
solver: {newton: {verbose: false}}
)";
    auto pg = assemble(yaml.c_str());
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    auto mesh = pg->function()->space()->mesh();
    SFEM_TEST_EQ(mesh->n_nodes(), (ptrdiff_t)(4 * 4 * 4));
    auto map = mesh->node_mapping();
    SFEM_TEST_ASSERT(map != nullptr);
    const auto u        = pg->solution()->data();
    int        on_right = 0;
    for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
        for (int d = 0; d < 3; ++d) {
            SFEM_TEST_ASSERT(mesh->points()->data()[d][i] == bar->points()->data()[d][map->data()[i]]);
        }
        if (std::abs(mesh->points()->data()[0][i] - 0.5) < 1e-6) {
            SFEM_TEST_ASSERT(std::abs(u[i * 3] - real_t(0.1)) < 1e-14);
            on_right++;
        }
    }
    SFEM_TEST_EQ(on_right, 16);

    // Read whole, the packed mesh still maps its nodes to the file's.
    auto whole = assemble((std::string("mesh: {path: ") + dir + "/bar}\nmaterial: {type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}\n").c_str());
    SFEM_TEST_ASSERT(whole != nullptr);
    auto wm   = whole->function()->space()->mesh();
    auto wmap = wm->node_mapping();
    SFEM_TEST_ASSERT(wmap != nullptr);
    SFEM_TEST_EQ(wm->n_nodes(), bar->n_nodes());
    for (ptrdiff_t i = 0; i < wm->n_nodes(); ++i) {
        for (int d = 0; d < 3; ++d) {
            SFEM_TEST_ASSERT(wm->points()->data()[d][i] == bar->points()->data()[d][wmap->data()[i]]);
        }
    }

    // Initial conditions in the file's numbering (component d of file node k is 3k + d) reach each
    // node through node_mapping, read by blocks and read whole and packed alike.
    for (int d = 0; d < 3; ++d) {
        std::ofstream file(dir + "/u" + std::to_string(d) + ".float64", std::ios::binary);
        for (ptrdiff_t k = 0; k < bar->n_nodes(); ++k) {
            const double v = 3 * k + d;
            file.write(reinterpret_cast<const char *>(&v), sizeof(v));
        }
    }
    const std::string ic = "initial_conditions:\n  displacement: {components: [" + dir + "/u0.float64, " + dir + "/u1.float64, " + dir +
                           "/u2.float64]}\n";
    for (const std::string blocks : {", blocks: [near]", ""}) {
        auto read = assemble(
                (std::string("mesh: {path: ") + dir + "/bar" + blocks + "}\nmaterial: {type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}\n" + ic)
                        .c_str());
        SFEM_TEST_ASSERT(read != nullptr);
        auto       rm  = read->function()->space()->mesh();
        const auto ids = rm->node_mapping()->data();
        const auto x   = read->solution()->data();
        for (ptrdiff_t i = 0; i < rm->n_nodes(); ++i) {
            for (int d = 0; d < 3; ++d) SFEM_TEST_ASSERT(x[i * 3 + d] == real_t(3 * ids[i] + d));
        }
    }
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A density per block: a free body whose halves weigh 10 and 1000 falls as one, without strain, when
// its inertia and its weight have the same densities; not when they differ. A block the mesh lacks is refused.
int test_density_per_block() {
    auto cube   = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 3, 3, 3, 0, 0, 0, 1, 1, 1);
    auto picked = cube->select_elements([](const geom_t x, const geom_t, const geom_t) { return x < 0.5; });
    SFEM_TEST_ASSERT(picked.size() == 1);
    SFEM_TEST_ASSERT(cube->split_block(picked[0].second, "near") == SFEM_SUCCESS);
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_density_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    SFEM_TEST_ASSERT(cube->write(smesh::Path(dir) / "cube") == SFEM_SUCCESS);
    const std::string yaml = std::string("mesh: {path: ") + dir + R"(/cube}
material: {type: GeneratedLinearElasticity, mu: 1000, lmbda: 1000}
loads: {body_force: {density: 10, blocks: [{name: near, density: 1000}], g: [0, 0, -9.81]}}
regime: dynamic
dynamics: {scheme: bdf2, max_order: 1, density: 10, blocks: [{name: near, density: 1000}]}
time: {dt: 0.01, steps: 3}
solver: {newton: {verbose: false}, linear: {rtol: 1.0e-12, max_it: 2000}}
)";
    const real_t fall = real_t(-9.81) * real_t(0.01) * real_t(0.01) * (1 + 2 + 3);
    for (const std::string scheme : {"bdf2", "newmark"}) {
        for (const bool same : {true, false}) {
            std::vector<std::string> overrides{"dynamics.scheme=" + scheme};
            if (scheme == "newmark") overrides[0] = "dynamics={scheme: newmark, density: 10, blocks: [{name: near, density: 1000}]}";
            if (!same) overrides.push_back("dynamics.blocks.0.density=500");
            auto pg = assemble(yaml.c_str(), overrides);
            SFEM_TEST_ASSERT(pg != nullptr);
            SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
            const auto u  = pg->solution();
            real_t     lo = 1e30, hi = -1e30;
            for (size_t i = 2; i < u->size(); i += 3) {
                lo = std::min(lo, u->data()[i]);
                hi = std::max(hi, u->data()[i]);
            }
            printf("  %s, %s densities: u_z in [%.6e, %.6e]\n", scheme.c_str(), same ? "the same" : "different", (double)lo, (double)hi);
            // Newmark from rest: g t^2 / 2 but for the unknown initial acceleration, so only the rigidity.
            if (same) SFEM_TEST_ASSERT(hi - lo <= sfem::test::tol(1e-6, 5e-5) * std::abs(lo) && lo < 0);
            if (same && scheme == "bdf2") SFEM_TEST_ASSERT(std::abs(lo - fall) <= sfem::test::tol(1e-6, 2e-5) * std::abs(fall));
            if (!same) SFEM_TEST_ASSERT(hi - lo > 1e-2 * std::abs(lo));
        }
    }
    for (const char *const key : {"dynamics.blocks.0.name=nowhere", "loads.body_force.blocks.0.name=nowhere"}) {
        SFEM_TEST_ASSERT(assemble(yaml.c_str(), {key}) == nullptr);
    }
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A block that material.blocks leaves out, or lists by its name only, has the values of the material: a stretched
// cube of a soft and a stiff half. Without such values the case is refused.
int test_material_of_every_block() {
    auto cube   = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 4, 4, 4, 0, 0, 0, 1, 1, 1);
    auto picked = cube->select_elements([](const geom_t x, const geom_t, const geom_t) { return x < 0.5; });
    SFEM_TEST_ASSERT(picked.size() == 1);
    SFEM_TEST_ASSERT(cube->split_block(picked[0].second, "near") == SFEM_SUCCESS);
    const std::string other = cube->block(cube->block(0)->name() == "near" ? 1 : 0)->name();
    const auto        dir   = (std::filesystem::temp_directory_path() /
                               ("sfem_material_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                                      .string();
    std::filesystem::create_directories(dir);
    SFEM_TEST_ASSERT(cube->write(smesh::Path(dir) / "cube") == SFEM_SUCCESS);
    const std::string yaml = std::string("mesh: {path: ") + dir + R"(/cube,
  sidesets: [{name: bottom, plane: {axis: z, at: min}}, {name: top, plane: {axis: z, at: max}}]}
material: {type: GeneratedLinearElasticity}
dirichlet_conditions:
  - {type: sideset, format: name, name: bottom, component: [0, 1, 2], value: [0, 0, 0]}
  - {type: sideset, format: name, name: top, component: 2, value: 0.1}
regime: steady
solver: {newton: {verbose: false}, linear: {rtol: 1.0e-12, max_it: 2000}}
)";
    const std::string type = "material={type: GeneratedLinearElasticity, ", near = "{name: near, mu: 10, lmbda: 20}";
    const auto        solve = [&](const std::string &material) -> sfem::SharedBuffer<real_t> {
        auto pg = assemble(yaml.c_str(), {type + material});
        return pg && pg->run() == SFEM_SUCCESS ? pg->solution() : nullptr;
    };
    auto listed  = solve("blocks: [" + near + ", {name: " + other + ", mu: 1, lmbda: 2}]}");
    auto uniform = solve("mu: 1, lmbda: 2}");
    SFEM_TEST_ASSERT(listed != nullptr && uniform != nullptr);
    const auto difference = [&](const sfem::SharedBuffer<real_t> &u) {
        double d = 0;
        for (size_t i = 0; i < listed->size(); ++i) d = std::max(d, std::abs(double(u->data()[i] - listed->data()[i])));
        return d;
    };
    SFEM_TEST_ASSERT(difference(uniform) > 1e-4);
    for (const std::string &rest : {std::string(), ", {name: " + other + "}"}) {
        auto u = solve("mu: 1, lmbda: 2, blocks: [" + near + rest + "]}");
        SFEM_TEST_ASSERT(u != nullptr && difference(u) < 1e-10);
        SFEM_TEST_ASSERT(assemble(yaml.c_str(), {type + "assume_affine: true, blocks: [" + near + rest + "]}"}) == nullptr);
    }
    SFEM_TEST_ASSERT(assemble(yaml.c_str(), {type + "mu: 1, lmbda: 2, blocks: [{name: nowhere, mu: 2}]}"}) == nullptr);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A plane restricted to a block: the bottom face of a cube split at x = 0.5 is cut by both blocks,
// and a Dirichlet value on the plane within block "near" holds only that half. A block the mesh
// lacks is refused.
int test_plane_within_block() {
    auto cube   = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 4, 4, 4, 0, 0, 0, 1, 1, 1);
    auto picked = cube->select_elements([](const geom_t x, const geom_t, const geom_t) { return x < 0.5; });
    SFEM_TEST_ASSERT(picked.size() == 1);
    SFEM_TEST_ASSERT(cube->split_block(picked[0].second, "near") == SFEM_SUCCESS);
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_plane_block_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    SFEM_TEST_ASSERT(cube->write(smesh::Path(dir) / "cube") == SFEM_SUCCESS);

    auto case_for = [&](const std::string &block) {
        return std::string("mesh: {path: ") + dir + "/cube, packed: false,\n" +
               "  sidesets: [{name: top, plane: {axis: y, at: max}}, {name: bottom, plane: {axis: y, at: min, block: " + block + "}}]}\n" +
               R"(material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: top, component: [0, 1, 2], value: [0, 0, 0]}
  - {type: sideset, format: name, name: bottom, component: 1, value: 0.1}
regime: steady
solver: {newton: {verbose: false}}
)";
    };
    SFEM_TEST_ASSERT(assemble(case_for("far").c_str()) == nullptr);

    auto pg = assemble(case_for("near").c_str());
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    auto       mesh = pg->function()->space()->mesh();
    auto       xyz  = mesh->points()->data();
    const auto u    = pg->solution()->data();
    int        held = 0, free = 0;
    for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
        if (std::abs(xyz[1][i]) > 1e-8) continue;
        if (xyz[0][i] < 0.5 - 1e-8) {
            SFEM_TEST_ASSERT(u[i * 3 + 1] == real_t(0.1));
            held++;
        } else if (xyz[0][i] > 0.5 + 1e-8) {
            SFEM_TEST_ASSERT(u[i * 3 + 1] != real_t(0.1));
            free++;
        }
    }
    SFEM_TEST_ASSERT(held == 10 && free == 10);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A tabulated profile names its table relative to the case, as every other path in it: a
// condition's own profile and the loads' profile both read p.csv beside the case, from anywhere.
int test_tabulated_beside_case() {
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_tabulated_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    std::ofstream(dir + "/p.csv") << "0, 0\n1, 1\n";

    const char *const yaml = R"(
mesh:
  box: {n: [2, 2, 2]}
  sidesets:
    - {name: x0, plane: {axis: x, at: min}}
    - {name: x1, plane: {axis: x, at: max}}
material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: x0, component: [0, 1, 2], value: [0, 0, 0]}
loads:
  neumann:
    - {type: sideset, format: name, name: x1, component: 0, value: 0.1, profile: {type: tabulated, path: p.csv}}
  profile: {type: tabulated, path: p.csv}
regime: quasi_static
time: {dt: 1, t_end: 1}
solver: {newton: {verbose: false}}
)";
    auto config = sfem::ElasticityCase::parse(yaml, dir, {});
    SFEM_TEST_ASSERT(config != nullptr);
    auto pg = sfem::Playground::create(sfem::Communicator::world(), *config);
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// Two control points in one history, told apart by their names: a bar pulled at its free end
// moves there and not at its held end.
int test_named_probes() {
    const std::string csv  = "test_named_probes.csv";
    const char *const yaml = R"(
mesh:
  box: {n: [4, 1, 1], max: [4, 1, 1]}
  sidesets:
    - {name: x0, plane: {axis: x, at: min}}
    - {name: x1, plane: {axis: x, at: max}}
material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: x0, component: [0, 1, 2], value: [0, 0, 0]}
loads:
  neumann:
    - {type: sideset, format: name, name: x1, component: 0, value: 0.1}
regime: quasi_static
time: {dt: 1, t_end: 1}
solver: {newton: {verbose: false}}
output:
  probes: [{type: control_point, at: [4, 0, 0], name: tip}, {type: control_point, at: [0, 0, 0], name: root}]
)";
    auto pg = assemble(yaml, {"output.history_csv=" + csv});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    auto rows = sfem::test::read_history(csv);
    SFEM_TEST_ASSERT(rows.size() == 2);
    SFEM_TEST_ASSERT(rows[1].count("tip_ux") && rows[1].count("root_ux") && !rows[1].count("ux"));
    SFEM_TEST_ASSERT(rows[1]["tip_ux"] > 0 && rows[1]["root_ux"] == 0);
    std::remove(csv.c_str());
    return SFEM_TEST_SUCCESS;
}

#ifdef SFEM_ENABLE_CUDA
// A ramped traction on a TET4 block's face (TRI3) on the device: each step's displacement the
// host's to rounding, so the device takes the traction's current value at every step.
int test_device_traction_matches_host() {
    auto       cube = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 3, 3, 3, 0, 0, 0, 1, 1, 1);
    const auto dir  = (std::filesystem::temp_directory_path() /
                      ("sfem_device_traction_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    SFEM_TEST_ASSERT(cube->write(smesh::Path(dir) / "cube") == SFEM_SUCCESS);
    const std::string yaml = std::string("mesh: {path: ") + dir + R"(/cube, packed: false,
  sidesets: [{name: x0, plane: {axis: x, at: min}}, {name: x1, plane: {axis: x, at: max}}]}
material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: x0, component: [0, 1, 2], value: [0, 0, 0]}
loads:
  neumann:
    - {type: sideset, format: name, name: x1, component: 1, value: 0.05,
       profile: {type: linear_ramp, start_time: 0, end_time: 3, start_value: 0, end_value: 1}}
regime: quasi_static
time: {dt: 1, t_end: 3}
solver: {newton: {verbose: false, rtol: 1e-12}}
output:
  probes: [{type: control_point, at: [1, 1, 1]}]
)";
    std::vector<std::map<std::string, double>> rows[2];
    for (int device = 0; device < 2; ++device) {
        const std::string csv = dir + (device ? "/device.csv" : "/host.csv");
        auto pg = assemble(yaml.c_str(), {"output.history_csv=" + csv, std::string("execution_space=") + (device ? "device" : "host")});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        rows[device] = sfem::test::read_history(csv);
    }
    SFEM_TEST_ASSERT(rows[0].size() == 4 && rows[1].size() == 4);
    for (int k = 1; k <= 3; ++k) {
        printf("  t = %g: uy host %.12g, device %.12g\n", rows[0][k]["t"], rows[0][k]["uy"], rows[1][k]["uy"]);
        SFEM_TEST_ASSERT(std::abs(rows[1][k]["uy"] - rows[0][k]["uy"]) <= sfem::test::tol(1e-10, 6e-6) * std::abs(rows[0][k]["uy"]));
    }
    SFEM_TEST_ASSERT(rows[0][3]["uy"] > rows[0][1]["uy"] && rows[0][1]["uy"] > 0);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}
#endif

// A TET4 mesh with a hyperelastic material: the packed layout (the default) solves the stretch as
// the plain one does, node for node through node_mapping. TET4 has only an affine kernel, whatever
// the operator's affine preference. Packing reorders this mesh's nodes, so packed with
// renumber: false is refused rather than computed in the wrong numbering. Whole, and split at
// x = 0.5 into two blocks, each packed on its own.
int tet4_packed_matches_plain(const bool split) {
    auto cube = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 3, 3, 3, 0, 0, 0, 1, 1, 1);
    if (split) {
        auto picked = cube->select_elements([](const geom_t x, const geom_t, const geom_t) { return x < 0.5; });
        SFEM_TEST_ASSERT(picked.size() == 1);
        SFEM_TEST_ASSERT(cube->split_block(picked[0].second, "near") == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(cube->n_blocks() == 2);
    }
    const auto dir  = (std::filesystem::temp_directory_path() /
                      ("sfem_tet4_packed_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    SFEM_TEST_ASSERT(cube->write(smesh::Path(dir) / "cube") == SFEM_SUCCESS);

    const std::string yaml = std::string("mesh: {path: ") + dir + R"(/cube,
  sidesets: [{name: left, plane: {axis: x, at: min}}, {name: right, plane: {axis: x, at: max}}]}
material: {type: GeneratedNeoHookeanOgden, young_modulus: 2.4, poisson_ratio: 0.2}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
  - {type: sideset, format: name, name: right, component: 0, value: 0.2}
regime: steady
solver: {newton: {verbose: false}}
)";
    // Each run's displacement in the file's numbering.
    std::vector<real_t> u[2];
    for (const bool packed : {true, false}) {
        auto pg = assemble(yaml.c_str(), {std::string("mesh.packed=") + (packed ? "true" : "false")});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        const auto x    = pg->solution();
        auto       mesh = pg->function()->space()->mesh();
        auto       map  = mesh->node_mapping();
        u[packed].assign(x->size(), 0);
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            const ptrdiff_t file = map ? map->data()[i] : i;
            for (int d = 0; d < 3; ++d) u[packed][file * 3 + d] = x->data()[i * 3 + d];
        }
    }
    SFEM_TEST_ASSERT(assemble(yaml.c_str(), {"mesh.renumber=false"}) == nullptr);
    real_t worst = 0, scale = 0;
    for (size_t i = 0; i < u[0].size(); ++i) {
        worst = std::max(worst, std::abs(u[0][i] - u[1][i]));
        scale = std::max(scale, std::abs(u[0][i]));
    }
    printf("  packed against plain (%s): %.3g of %.3g\n", split ? "two blocks" : "one block", (double)worst, (double)scale);
    // Compared at what rtol 1e-8 guarantees, not below: near it the last Newton step's merit
    // decrease, ~|r|^2, is below the energy's rounding, and the plain layout's atomic sums decide
    // between the full step (|r|/|r0| 6.7e-12) and half of it (6.2e-9). Measured on MI300A, 200 plain
    // solves against the packed one: at most 5.0e-9 of the largest displacement.
    SFEM_TEST_ASSERT(scale > 0.1 && worst <= 1e-7 * scale);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

int test_tet4_packed_matches_plain() {
    SFEM_TEST_ASSERT(tet4_packed_matches_plain(false) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(tet4_packed_matches_plain(true) == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
}

// A cantilever dropped under gravity, by each scheme with inertia: every step converges, and the
// tip falls.
int test_dynamic_cantilever() {
    const char *const yaml = R"(
mesh:
  box: {n: [6, 2, 2], min: [0, 0, 0], max: [3, 1, 1]}
  sidesets:
    - {name: clamp, plane: {axis: x, at: min}}
material: {type: GeneratedNeoHookeanOgden, mu: 50, lmbda: 100}
loads:
  body_force: {density: 1, g: [0, -1, 0]}
dirichlet_conditions:
  - {type: sideset, format: name, name: clamp, component: [0, 1, 2], value: [0, 0, 0]}
regime: dynamic
time: {dt: 0.05, steps: 5}
dynamics: {scheme: newmark, density: 1}
solver: {newton: {verbose: false}}
)";
    for (const char *scheme : {"newmark", "bdf2"}) {
        auto pg = assemble(yaml, {std::string("dynamics.scheme=") + scheme});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

        auto   mesh = pg->function()->space()->mesh();
        auto   xyz  = mesh->points()->data();
        real_t tip  = 0;
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            if (std::abs(xyz[0][i] - 3) < 1e-8) tip = std::min(tip, pg->solution()->data()[i * 3 + 1]);
        }
        printf("  %s: tip deflection %g\n", scheme, (double)tip);
        SFEM_TEST_ASSERT(tip < 0);
    }
    return SFEM_TEST_SUCCESS;
}

// dynamics.max_order 1: every BDF2 step its startup step (the elastodynamic backward Euler). The
// first step is that in both orders, bit for bit; over five steps they part. Refused with another
// scheme, and outside 1, 2.
int test_bdf2_max_order() {
    const char *const yaml = R"(
mesh:
  box: {n: [6, 2, 2], min: [0, 0, 0], max: [3, 1, 1]}
  sidesets:
    - {name: clamp, plane: {axis: x, at: min}}
material: {type: GeneratedNeoHookeanOgden, mu: 50, lmbda: 100}
loads:
  body_force: {density: 1, g: [0, -1, 0]}
dirichlet_conditions:
  - {type: sideset, format: name, name: clamp, component: [0, 1, 2], value: [0, 0, 0]}
regime: dynamic
time: {dt: 0.05, steps: 5}
dynamics: {scheme: bdf2, density: 1}
solver: {newton: {verbose: false}}
)";
    sfem::test::SerialScope serial;
    std::vector<real_t>     u[2][2];  // [steps 1, 5][order 1, 2]
    for (int s = 0; s < 2; ++s) {
        for (int order = 1; order <= 2; ++order) {
            auto pg = assemble(yaml, {std::string("dynamics.max_order=") + std::to_string(order), std::string("time.steps=") + (s ? "5" : "1")});
            SFEM_TEST_ASSERT(pg != nullptr);
            SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
            auto x = pg->solution();
            u[s][order - 1].assign(x->data(), x->data() + x->size());
        }
    }
    real_t parted = 0;
    for (size_t i = 0; i < u[1][0].size(); ++i) parted = std::max(parted, std::abs(u[1][0][i] - u[1][1][i]));
    printf("  one step: %s; five steps: max |u_1 - u_2| %.3e\n", u[0][0] == u[0][1] ? "identical" : "different", (double)parted);
    SFEM_TEST_ASSERT(u[0][0] == u[0][1]);
    SFEM_TEST_ASSERT(parted > 1e-6);

    SFEM_TEST_ASSERT(assemble(yaml, {"dynamics.max_order=3"}) == nullptr);
    SFEM_TEST_ASSERT(assemble(yaml, {"dynamics.scheme=newmark", "dynamics.max_order=1"}) == nullptr);
    return SFEM_TEST_SUCCESS;
}

// The multigrid's levels hold the inertia of the time step they were built for. BDF2's second step has another
// coefficient than its first: with the old levels CG stopped at its cap from there on.
int test_multigrid_follows_the_time_step() {
    const std::string csv = "test_multigrid_follows_the_time_step.csv";
    auto              pg  = assemble(R"(
mesh:
  box: {n: [4, 4, 4]}
  semistructured_level: 4
  packed: false
  sidesets: [{name: left, plane: {axis: x, at: min}}]
material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 1}
loads: {body_force: {density: 1, g: [0, 0, -1]}}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
regime: dynamic
time: {dt: 0.01, steps: 4}
dynamics: {scheme: bdf2, density: 1}
solver:
  newton: {verbose: false}
  linear: {type: cg, format: MF, preconditioner: multigrid, rtol: 1e-8, max_it: 200}
)",
                                     {"output.history_csv=" + csv});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    auto rows = sfem::test::read_history(csv);
    SFEM_TEST_ASSERT(rows.size() == 5);
    for (auto &row : rows) {
        printf("  step %g: %g linear iterations\n", row["step"], row["linear"]);
        SFEM_TEST_ASSERT(row["capped"] == 0 && row["linear"] <= 10);
    }
    std::remove(csv.c_str());
    return SFEM_TEST_SUCCESS;
}

// What is written is the case's to say: the displacement always, the velocity and the
// acceleration only when output.fields names them, and only in a dynamic regime.
int test_output_fields() {
    const char *const yaml = R"(
mesh:
  box: {n: [3, 1, 1], min: [0, 0, 0], max: [3, 1, 1]}
  packed: false
  sidesets:
    - {name: clamp, plane: {axis: x, at: min}}
material: {type: GeneratedNeoHookeanOgden, mu: 50, lmbda: 100}
loads:
  body_force: {density: 1, g: [0, -1, 0]}
dirichlet_conditions:
  - {type: sideset, format: name, name: clamp, component: [0, 1, 2], value: [0, 0, 0]}
regime: dynamic
time: {dt: 0.05, steps: 2}
dynamics: {scheme: newmark, density: 1}
solver: {newton: {verbose: false}}
)";
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_output_fields_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    auto written = [&](const std::string &out, const char *field) {
        int n = 0;
        for (auto &entry : std::filesystem::directory_iterator(out + "/out")) {
            n += entry.path().filename().string().rfind(std::string(field) + ".", 0) == 0;
        }
        return n;
    };
    const struct {
        const char *fields;
        int         velocity;
    } cases[] = {{nullptr, 0}, {"[disp, velocity, acceleration]", 9}};
    for (const auto &c : cases) {
        const std::string out       = dir + (c.fields ? "/named" : "/default");
        std::vector<std::string> overrides = {"output.path=" + out};
        if (c.fields) overrides.push_back(std::string("output.fields=") + c.fields);
        auto pg = assemble(yaml, overrides);
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        printf("  fields %s: disp %d, velocity %d, acceleration %d files\n", c.fields ? c.fields : "(none)", written(out, "disp"),
               written(out, "velocity"), written(out, "acceleration"));
        // Three exports (the initial state and two steps) of three components.
        SFEM_TEST_ASSERT(written(out, "disp") == 9);
        SFEM_TEST_ASSERT(written(out, "velocity") == c.velocity && written(out, "acceleration") == c.velocity);
    }
    SFEM_TEST_ASSERT(assemble(yaml, {"regime=quasi_static", "output.path=" + dir + "/static", "output.fields=[velocity]"}) == nullptr);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// output.export_dt 0.2 over twelve steps of 0.05: the initial state and t = 0.2, 0.4, 0.6 are
// written, whatever the step count; it replaces export_freq, and is a positive time.
int test_export_dt() {
    const char *const yaml = R"(
mesh:
  box: {n: [3, 1, 1], min: [0, 0, 0], max: [3, 1, 1]}
  packed: false
  sidesets:
    - {name: clamp, plane: {axis: x, at: min}}
material: {type: GeneratedNeoHookeanOgden, mu: 50, lmbda: 100}
loads:
  body_force: {density: 1, g: [0, -1, 0]}
dirichlet_conditions:
  - {type: sideset, format: name, name: clamp, component: [0, 1, 2], value: [0, 0, 0]}
regime: dynamic
time: {dt: 0.05, steps: 12}
dynamics: {scheme: newmark, density: 1}
solver: {newton: {verbose: false}}
)";
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_export_dt_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    auto pg = assemble(yaml, {"output.path=" + dir, "output.export_dt=0.2"});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    std::ifstream       in(dir + "/out/time.txt");
    std::vector<double> times;
    for (double t; in >> t;) times.push_back(t);
    printf("  %zu exports:", times.size());
    for (double t : times) printf(" %g", t);
    printf("\n");
    SFEM_TEST_ASSERT(times.size() == 4);
    for (int k = 0; k < 4; ++k) SFEM_TEST_ASSERT(std::abs(times[k] - 0.2 * k) < 1e-12);
    std::filesystem::remove_all(dir);

    SFEM_TEST_ASSERT(assemble(yaml, {"output.path=" + dir, "output.export_dt=0.2", "output.export_freq=2"}) == nullptr);
    SFEM_TEST_ASSERT(assemble(yaml, {"output.path=" + dir, "output.export_dt=0"}) == nullptr);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A bar twisted at one end by a rotation about its axis, ramped over two quasi-static steps: the
// twisted face sits at the rigid rotation of its reference positions.
int test_rotation_constraint() {
    const char *const yaml = R"(
mesh:
  box: {n: [4, 2, 2], min: [0, 0, 0], max: [2, 1, 1]}
  sidesets:
    - {name: left, plane: {axis: x, at: min}}
    - {name: right, plane: {axis: x, at: max}}
material: {type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
constraints:
  - type: rotation
    sideset: right
    axis: x
    center: [0, 0.5, 0.5]
    angle: 0.3
    profile: {type: linear_ramp, start_time: 0, end_time: 2, start_value: 0, end_value: 1}
regime: quasi_static
time: {dt: 1, steps: 2}
solver: {newton: {verbose: false}}
)";
    auto pg = assemble(yaml);
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    auto         mesh = pg->function()->space()->mesh();
    auto         xyz  = mesh->points()->data();
    const auto   u    = pg->solution()->data();
    const real_t c = std::cos(real_t(0.3)), s = std::sin(real_t(0.3));
    int          twisted = 0;
    for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
        if (std::abs(xyz[0][i] - 2) > 1e-6) continue;
        const real_t q1 = xyz[1][i] - real_t(0.5), q2 = xyz[2][i] - real_t(0.5);
        SFEM_TEST_ASSERT(std::abs(u[i * 3 + 1] - (c * q1 - s * q2 - q1)) < 1e-12);
        SFEM_TEST_ASSERT(std::abs(u[i * 3 + 2] - (s * q1 + c * q2 - q2)) < 1e-12);
        twisted++;
    }
    SFEM_TEST_ASSERT(twisted == 9);
    return SFEM_TEST_SUCCESS;
}

// hold_axial: the twisted face keeps its position along the axis; without it the twist moves it.
int test_rotation_hold_axial() {
    real_t largest[2] = {0, 0};
    for (int hold = 0; hold < 2; ++hold) {
        const std::string yaml = std::string(R"(
mesh:
  box: {n: [4, 2, 2], min: [0, 0, 0], max: [2, 1, 1]}
  sidesets:
    - {name: left, plane: {axis: x, at: min}}
    - {name: right, plane: {axis: x, at: max}}
material: {type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
constraints:
  - {type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], angle: 1.2, hold_axial: )") +
                                 (hold ? "true" : "false") + R"(,
     profile: {type: linear_ramp, start_time: 0, end_time: 4, start_value: 0, end_value: 1}}
regime: quasi_static
time: {dt: 1, steps: 4}
solver: {newton: {verbose: false}}
)";
        auto pg = assemble(yaml.c_str());
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto       mesh = pg->function()->space()->mesh();
        auto       xyz  = mesh->points()->data();
        const auto u    = pg->solution()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            if (std::abs(xyz[0][i] - 2) > 1e-6) continue;
            largest[hold] = std::max(largest[hold], std::abs(u[i * 3 + 0]));
        }
    }
    SFEM_TEST_ASSERT(largest[1] == 0);
    SFEM_TEST_ASSERT(largest[0] > 1e-6);
    return SFEM_TEST_SUCCESS;
}

// A sine profile: the twisted face follows angle * sin(2 pi t / period).
int test_sine_rotation() {
    const char *const yaml = R"(
mesh:
  box: {n: [4, 2, 2], min: [0, 0, 0], max: [2, 1, 1]}
  sidesets:
    - {name: left, plane: {axis: x, at: min}}
    - {name: right, plane: {axis: x, at: max}}
material: {type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
constraints:
  - {type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], angle: 0.3, profile: {type: sine, period: 4}}
regime: quasi_static
time: {dt: 1, steps: 3}
solver: {newton: {verbose: false}}
)";
    auto pg = assemble(yaml);
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    // At t = 3 the angle is 0.3 sin(3 pi / 2) = -0.3.
    auto         mesh = pg->function()->space()->mesh();
    auto         xyz  = mesh->points()->data();
    const auto   u    = pg->solution()->data();
    const real_t c = std::cos(real_t(-0.3)), s = std::sin(real_t(-0.3));
    int          twisted = 0;
    for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
        if (std::abs(xyz[0][i] - 2) > 1e-6) continue;
        const real_t q1 = xyz[1][i] - real_t(0.5), q2 = xyz[2][i] - real_t(0.5);
        SFEM_TEST_ASSERT(std::abs(u[i * 3 + 1] - (c * q1 - s * q2 - q1)) < 1e-12);
        SFEM_TEST_ASSERT(std::abs(u[i * 3 + 2] - (s * q1 + c * q2 - q2)) < 1e-12);
        twisted++;
    }
    SFEM_TEST_ASSERT(twisted == 9);
    return SFEM_TEST_SUCCESS;
}

const char *const PRONY_TORSION = R"(
mesh:
  box: {n: [6, 2, 2], min: [0, 0, 0], max: [3, 1, 1]}
  packed: false
  sidesets:
    - {name: left, plane: {axis: x, at: min}}
    - {name: right, plane: {axis: x, at: max}}
material:
  type: GeneratedMooneyRivlinProny
  C10: 0.3
  C01: 0.05
  K: 5
  relaxation: {iso: {prony: [{g: 0.5, tau: 1}]}}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
regime: quasi_static
time: {dt: 0.5, t_end: 4}
solver: {newton: {verbose: false, atol: 1e-11, rtol: 0}}
output:
  probes: [{type: torque, constraint: 0}]
)";

// A Prony solid twisted, held and released: the torque grows over the ramp, relaxes at constant
// twist, and vanishes with the grip.
int test_prony_torsion_release() {
    const std::string csv = "test_prony_torsion_release.csv";
    auto              pg  = assemble(PRONY_TORSION,
                                     {"output.history_csv=" + csv,
                                      "constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], angle: 0.4, "
                                      "profile: {type: linear_ramp, start_time: 0, end_time: 1, start_value: 0, end_value: 1}, "
                                      "release: 2.5}]"});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    auto rows = sfem::test::read_history(csv);
    SFEM_TEST_ASSERT(rows.size() == 9);
    // Rows 1..8 end at t = 0.5, 1, ..., 4: ramp to t = 1, hold to 2, released from 2.5.
    for (int k = 1; k <= 8; ++k) printf("  t = %g: angle %g, released %g, torque %g\n", rows[k]["t"], rows[k]["angle"], rows[k]["released"], rows[k]["torque"]);
    SFEM_TEST_ASSERT(rows[2]["torque"] > rows[1]["torque"] && rows[1]["torque"] > 0);
    SFEM_TEST_ASSERT(rows[3]["torque"] < rows[2]["torque"] && rows[4]["torque"] < rows[3]["torque"]);
    SFEM_TEST_ASSERT(real_t(rows[4]["angle"]) == real_t(0.4) && rows[4]["released"] == 0);
    SFEM_TEST_ASSERT(rows[5]["released"] == 1 && rows[5]["angle"] == 0);
    for (int k = 5; k <= 8; ++k) SFEM_TEST_ASSERT(std::abs(rows[k]["torque"]) < sfem::test::tol(1e-6, 1e-4) * rows[2]["torque"]);
    std::remove(csv.c_str());
    return SFEM_TEST_SUCCESS;
}

// The Prony probe on the twisted bar: its one term (tau = 1) is loaded while the twist ramps, then
// relaxes under the held twist at its own rate, and gamma is the step's factor, between g_inf = 0.5
// and 1.
int test_prony_probe() {
    const std::string csv = "test_prony_probe.csv";
    auto              pg  = assemble(PRONY_TORSION,
                                     {"output.history_csv=" + csv,
                                      "output.probes=[{type: torque, constraint: 0}, {type: prony}]",
                                      "constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], angle: 0.4, "
                                      "profile: {type: linear_ramp, start_time: 0, end_time: 1, start_value: 0, end_value: 1}}]"});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    auto rows = sfem::test::read_history(csv);
    SFEM_TEST_ASSERT(rows.size() == 9);
    SFEM_TEST_ASSERT(rows[1].count("iso_gamma") && rows[1].count("iso_H0") && !rows[1].count("iso_H1"));
    for (int k = 1; k <= 8; ++k) printf("  t = %g: gamma %g, H0 %g\n", rows[k]["t"], rows[k]["iso_gamma"], rows[k]["iso_H0"]);
    SFEM_TEST_ASSERT(rows[2]["iso_H0"] > rows[1]["iso_H0"] && rows[1]["iso_H0"] > 0);
    // Under the held twist the relaxed stress hardly changes (the interior creeps a little), so
    // each step decays the history by exp(-dt / tau) = exp(-0.5).
    for (int k = 3; k <= 8; ++k) SFEM_TEST_ASSERT(std::abs(rows[k]["iso_H0"] / rows[k - 1]["iso_H0"] - std::exp(-0.5)) < sfem::test::tol(1e-4, 2e-4));
    SFEM_TEST_ASSERT(rows[1]["iso_gamma"] > 0.5 && rows[1]["iso_gamma"] < 1);
    std::remove(csv.c_str());
    return SFEM_TEST_SUCCESS;
}

// The history snapshots of the twisted bar: at t = 1 and t = 2 a stress history and the one term's
// history per element; under the held twist the term decays by exp(-1) between them.
int test_history_snapshots() {
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_history_snapshots_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    auto pg = assemble(PRONY_TORSION,
                       {"output.path=" + dir,
                        "output.history_snapshots={times: [1, 2]}",
                        "constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], angle: 0.4, "
                        "profile: {type: linear_ramp, start_time: 0, end_time: 1, start_value: 0, end_value: 1}}]"});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    auto read = [&](const int k, const std::string &suffix) {
        std::vector<real_t> v;
        for (auto &entry : std::filesystem::directory_iterator(dir + "/history/" + std::to_string(k))) {
            const std::string name = entry.path().filename().string();
            if (name.size() < suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
            std::ifstream f(entry.path(), std::ios::binary);
            v.resize(std::filesystem::file_size(entry.path()) / sizeof(real_t));
            f.read(reinterpret_cast<char *>(v.data()), v.size() * sizeof(real_t));
        }
        return v;
    };
    auto norm = [](const std::vector<real_t> &v) {
        double s = 0;
        for (const double x : v) s += x * x;
        return std::sqrt(s);
    };
    const std::string type(smesh::TypeToString<real_t>::value());
    const auto        H1 = read(0, ".H0." + type), H2 = read(1, ".H0." + type), S1 = read(0, ".Shist." + type);
    // 6 x 2 x 2 hexahedra, 6 components (or 9) per element.
    printf("  %zu values, |H0(1)| %g, |H0(2)| / |H0(1)| %g (exp(-1) %g)\n", H1.size(), norm(H1), norm(H2) / norm(H1), std::exp(-1.0));
    SFEM_TEST_ASSERT(!H1.empty() && H1.size() == H2.size() && S1.size() == H1.size() && H1.size() % 24 == 0);
    SFEM_TEST_ASSERT(norm(H1) > 0 && norm(S1) > 0);
    SFEM_TEST_ASSERT(std::abs(norm(H2) / norm(H1) - std::exp(-1.0)) < 1e-3);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// The rotation driven by its torque: every step ends with the probe's torque on the ramped
// target, and under the held torque the Prony solid keeps turning.
int test_torque_control() {
    const std::string csv = "test_torque_control.csv";
    const double      T   = 2e-3;
    auto              pg  = assemble(PRONY_TORSION,
                                     {"output.history_csv=" + csv,
                                      "constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], "
                                      "control: {torque: 2e-3, tol: " + std::string(sizeof(real_t) == 4 ? "1e-5" : "1e-8") + "}, "
                                      "profile: {type: linear_ramp, start_time: 0, end_time: 1, start_value: 0, end_value: 1}}]"});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    auto rows = sfem::test::read_history(csv);
    SFEM_TEST_ASSERT(rows.size() == 9);
    for (int k = 1; k <= 8; ++k) {
        const double target = T * std::min(1.0, rows[k]["t"]);
        printf("  t = %g: angle %g, torque %g (target %g), %g Newton\n", rows[k]["t"], rows[k]["angle"], rows[k]["torque"], target, rows[k]["newton"]);
        SFEM_TEST_ASSERT(std::abs(rows[k]["torque"] - target) <= sfem::test::tol(1e-8, 1e-5) * T);
    }
    // Creep: the angle grows at constant torque.
    for (int k = 3; k <= 8; ++k) SFEM_TEST_ASSERT(rows[k]["angle"] > rows[k - 1]["angle"]);
    std::remove(csv.c_str());
    return SFEM_TEST_SUCCESS;
}

// The Prony solid twisted and held with steps far longer than its relaxation time ends relaxed;
// started from that twist in a second run, it is at rest there: under the same held twist and
// short steps, the torque stays the relaxed one. Strained into the twist within the first step
// instead, it would carry the instantaneous torque, twice the relaxed one at g = 0.5.
int test_prony_starts_relaxed() {
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_prony_relaxed_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    const std::string csv[2] = {dir + "/relax.csv", dir + "/restart.csv"};

    auto relax = assemble(PRONY_TORSION,
                          {"output.history_csv=" + csv[0],
                           "output.path=" + dir + "/relax",
                           "time={dt: 50, t_end: 100}",
                           "constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], angle: 0.4, "
                           "profile: {type: linear_ramp, start_time: 0, end_time: 50, start_value: 0, end_value: 1}}]"});
    SFEM_TEST_ASSERT(relax != nullptr);
    SFEM_TEST_ASSERT(relax->run() == SFEM_SUCCESS);
    auto         relaxed = sfem::test::read_history(csv[0]);
    const double T       = relaxed.back()["torque"];
    SFEM_TEST_ASSERT(relaxed.size() == 3 && T > 0);

    std::string components;
    for (int d = 0; d < 3; ++d) {
        components += (d ? ", " : "") + dir + "/relax/out/disp." + std::to_string(d) + ".000000002." + std::string(smesh::TypeToString<real_t>::value());
    }
    auto restart = assemble(PRONY_TORSION,
                            {"output.history_csv=" + csv[1],
                             "time={dt: 0.01, t_end: 0.05}",
                             "initial_conditions={displacement: {components: [" + components + "]}}",
                             "constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], angle: 0.4}]"});
    SFEM_TEST_ASSERT(restart != nullptr);
    SFEM_TEST_ASSERT(restart->run() == SFEM_SUCCESS);
    auto rows = sfem::test::read_history(csv[1]);
    SFEM_TEST_ASSERT(rows.size() == 6);
    for (int k = 1; k <= 5; ++k) {
        printf("  t = %g: torque %g, relaxed %g\n", rows[k]["t"], rows[k]["torque"], T);
        SFEM_TEST_ASSERT(std::abs(rows[k]["torque"] - T) <= sfem::test::tol(1e-6, 7e-6) * T);
    }
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

namespace {
    /// One thread while it lives: runs compared to the bit, for threaded reductions and scatters
    /// do not add in the same order from one run to the next.
    struct OneThread {
#ifdef _OPENMP
        int threads{omp_get_max_threads()};
        OneThread() { omp_set_num_threads(1); }
        ~OneThread() { omp_set_num_threads(threads); }
#endif
    };
}  // namespace

// A restart takes the next steps as the run it was saved from would, to the bit: the Prony bar
// twisted under inertia (BDF2, its history and the Prony terms' all carried), 12 steps straight
// against 6, a checkpoint (Playground::write_checkpoint), and a new case with `restart` for the
// other 6.
int test_restart_matches_straight_run() {
    OneThread one;
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_restart_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    const std::vector<std::string> common = {
            "regime=dynamic",
            "dynamics={scheme: bdf2, density: 1}",
            "constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], angle: 0.4, "
            "profile: {type: linear_ramp, start_time: 0, end_time: 1, start_value: 0, end_value: 1}}]"};
    auto with = [&](std::vector<std::string> more) {
        more.insert(more.begin(), common.begin(), common.end());
        return more;
    };

    auto straight = assemble(PRONY_TORSION, with({"time={dt: 0.25, t_end: 3}"}));
    SFEM_TEST_ASSERT(straight != nullptr);
    SFEM_TEST_ASSERT(straight->run() == SFEM_SUCCESS);

    auto first = assemble(PRONY_TORSION, with({"time={dt: 0.25, t_end: 1.5}"}));
    SFEM_TEST_ASSERT(first != nullptr);
    SFEM_TEST_ASSERT(first->run() == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(first->write_checkpoint(smesh::Path(dir + "/state")) == SFEM_SUCCESS);

    auto second = assemble(PRONY_TORSION, with({"time={dt: 0.25, t_end: 3}", "restart=" + dir + "/state"}));
    SFEM_TEST_ASSERT(second != nullptr);
    SFEM_TEST_ASSERT(second->stepper().step() == 6 && second->stepper().t() == real_t(1.5));
    SFEM_TEST_ASSERT(second->run() == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(second->stepper().step() == 12);

    const ptrdiff_t n    = straight->function()->space()->n_dofs();
    const real_t   *a    = straight->solution()->data();
    const real_t   *b    = second->solution()->data();
    real_t          diff = 0, scale = 0;
    for (ptrdiff_t i = 0; i < n; ++i) {
        diff  = std::max(diff, std::abs(a[i] - b[i]));
        scale = std::max(scale, std::abs(a[i]));
    }
    printf("  max |restarted - straight| %g of max |x| %g\n", (double)diff, (double)scale);
    SFEM_TEST_ASSERT(scale > 0 && diff == 0);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

namespace {
    std::string file_bytes(const std::string &path) {
        std::ifstream in(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
}  // namespace

// output.checkpoint: a run stopped at its wall limit (here at once: after every first step) writes a
// checkpoint and returns SFEM_STOPPED_FOR_RESTART; the case restarted from the checkpoint folder
// until it ends reaches the straight run's solution to the bit, and its history.csv and time.txt are
// the straight run's, byte for byte. Two checkpoints are kept.
int test_checkpoint_stops_and_restarts() {
    OneThread one;
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_checkpoint_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    const std::vector<std::string> common = {
            "regime=dynamic",
            "dynamics={scheme: bdf2, density: 1}",
            "time={dt: 0.25, t_end: 3}",
            "constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], angle: 0.4, "
            "profile: {type: linear_ramp, start_time: 0, end_time: 1, start_value: 0, end_value: 1}}]"};
    auto with = [&](const std::string &out, std::vector<std::string> more) {
        more.insert(more.begin(), common.begin(), common.end());
        more.push_back("output.history_csv=" + dir + "/" + out + "/history.csv");
        more.push_back("output.path=" + dir + "/" + out + "/fields");
        return more;
    };

    auto straight = assemble(PRONY_TORSION, with("straight", {}));
    SFEM_TEST_ASSERT(straight != nullptr && straight->run() == SFEM_SUCCESS);

    const ptrdiff_t n = straight->function()->space()->n_dofs();
    // Every way of writing: each rank with POSIX I/O or collective MPI-IO, sync or async.
    for (const char *how : {"io: posix, async: true", "io: posix, async: false", "io: mpiio, async: true",
                            "io: mpiio, async: false"}) {
        printf("  checkpoints with %s\n", how);
        const std::string out  = std::string("stopped_") + how[4] + how[18];
        const std::string ckpt = "output.checkpoint={path: " + dir + "/" + out + "/ckpt, every_steps: 4, keep: 2, wall_limit: 1e-9, " +
                                 how + "}";
        auto              run  = assemble(PRONY_TORSION, with(out, {ckpt}));
        SFEM_TEST_ASSERT(run != nullptr);
        int status = run->run(), runs = 1;
        while (status == sfem::SFEM_STOPPED_FOR_RESTART && runs < 20) {
            run.reset();
            run = assemble(PRONY_TORSION, with(out, {ckpt, "restart=" + dir + "/" + out + "/ckpt"}));
            SFEM_TEST_ASSERT(run != nullptr);
            status = run->run();
            runs++;
        }
        SFEM_TEST_ASSERT(status == SFEM_SUCCESS && runs == 12);
        SFEM_TEST_ASSERT(std::memcmp(straight->solution()->data(), run->solution()->data(), n * sizeof(real_t)) == 0);
        run.reset();
        for (const char *file : {"/history.csv", "/fields/out/time.txt"}) {
            const auto a = file_bytes(dir + "/straight" + file), b = file_bytes(dir + "/" + out + file);
            printf("  %s: %zu bytes, %s\n", file, a.size(), a == b ? "the same" : "different");
            SFEM_TEST_ASSERT(!a.empty() && a == b);
        }
        int kept = 0;
        for (auto &e : std::filesystem::directory_iterator(dir + "/" + out + "/ckpt")) kept += e.path().extension() == ".ckpt";
        SFEM_TEST_ASSERT(kept == 2);
    }
    straight.reset();
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// Playground::write_checkpoint before run: from a fresh case, a restart starts the run with its
// output (mesh, the initial export, the files' headers); from a restarted case, it keeps the output
// its checkpoint kept. Chained so, the run ends with the straight run's solution and files.
int test_checkpoint_before_run() {
    OneThread one;
    const auto dir = (std::filesystem::temp_directory_path() /
                      ("sfem_before_run_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                             .string();
    std::filesystem::create_directories(dir);
    const std::vector<std::string> common = {
            "regime=dynamic",
            "dynamics={scheme: bdf2, density: 1}",
            "constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], angle: 0.4, "
            "profile: {type: linear_ramp, start_time: 0, end_time: 1, start_value: 0, end_value: 1}}]",
            "output.quantities=true"};
    auto with = [&](const std::string &out, const char *t_end, std::vector<std::string> more) {
        more.insert(more.begin(), common.begin(), common.end());
        more.push_back(std::string("time={dt: 0.25, t_end: ") + t_end + "}");
        more.push_back("output.history_csv=" + dir + "/" + out + "/history.csv");
        more.push_back("output.path=" + dir + "/" + out + "/fields");
        return more;
    };
    const auto state = [&](const char *name) { return dir + "/" + name; };

    auto straight = assemble(PRONY_TORSION, with("straight", "3", {}));
    SFEM_TEST_ASSERT(straight != nullptr && straight->run() == SFEM_SUCCESS);

    auto fresh = assemble(PRONY_TORSION, with("chain", "3", {}));
    SFEM_TEST_ASSERT(fresh != nullptr && fresh->write_checkpoint(smesh::Path(state("s0"))) == SFEM_SUCCESS);
    fresh.reset();
    auto first = assemble(PRONY_TORSION, with("chain", "1.5", {"restart=" + state("s0")}));
    SFEM_TEST_ASSERT(first != nullptr && first->run() == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(first->write_checkpoint(smesh::Path(state("s1"))) == SFEM_SUCCESS);
    first.reset();
    auto restored = assemble(PRONY_TORSION, with("chain", "3", {"restart=" + state("s1")}));
    SFEM_TEST_ASSERT(restored != nullptr && restored->write_checkpoint(smesh::Path(state("s2"))) == SFEM_SUCCESS);
    restored.reset();
    auto last = assemble(PRONY_TORSION, with("chain", "3", {"restart=" + state("s2")}));
    SFEM_TEST_ASSERT(last != nullptr && last->run() == SFEM_SUCCESS && last->stepper().step() == 12);

    const ptrdiff_t n = straight->function()->space()->n_dofs();
    SFEM_TEST_ASSERT(std::memcmp(straight->solution()->data(), last->solution()->data(), n * sizeof(real_t)) == 0);
    straight.reset();
    last.reset();
    const std::string type(smesh::TypeToString<real_t>::value());
    for (const std::string file : {std::string("/history.csv"), std::string("/fields/out/time.txt"), std::string("/fields/quantities.yaml"),
                                   "/fields/out/disp.0.000000000." + type, "/fields/out/disp.0.000000012." + type}) {
        const auto a = file_bytes(dir + "/straight" + file), b = file_bytes(dir + "/chain" + file);
        printf("  %s: %zu bytes, %s\n", file.c_str(), a.size(), a == b ? "the same" : "different");
        SFEM_TEST_ASSERT(!a.empty() && a == b);
    }
    SFEM_TEST_ASSERT(std::filesystem::exists(dir + "/chain/fields/mesh"));
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A twist of 0.24 rad in one step moves the corners of the end face by about 2.7 of these
// elements. Set on the face alone, the increment inverts the layer behind it and the step fails;
// carried by Newton's first iteration, the interior follows and it converges. The case also has
// no solver section, which reads the defaults.
int test_boundary_increment_is_carried() {
    const char *const yaml = R"(
mesh:
  box: {n: [8, 16, 16], min: [0, 0, 0], max: [0.05, 0.1, 0.1]}
  packed: false
  sidesets:
    - {name: left, plane: {axis: x, at: min}}
    - {name: right, plane: {axis: x, at: max}}
material: {type: GeneratedMooneyRivlinProny, C10: 0.3, C01: 0.05, K: 50}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
constraints:
  - {type: rotation, sideset: right, axis: x, center: [0, 0.05, 0.05], angle: 0.24}
regime: quasi_static
time: {dt: 1, steps: 1}
)";
    auto pg = assemble(yaml);
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    auto         mesh = pg->function()->space()->mesh();
    auto         xyz  = mesh->points()->data();
    const auto   u    = pg->solution()->data();
    const real_t c = std::cos(real_t(0.24)), s = std::sin(real_t(0.24));
    int          twisted = 0;
    for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
        if (std::abs(xyz[0][i] - real_t(0.05)) > 1e-8) continue;
        const real_t q1 = xyz[1][i] - real_t(0.05), q2 = xyz[2][i] - real_t(0.05);
        SFEM_TEST_ASSERT(std::abs(u[i * 3 + 1] - (c * q1 - s * q2 - q1)) < 1e-12);
        SFEM_TEST_ASSERT(std::abs(u[i * 3 + 2] - (s * q1 + c * q2 - q2)) < 1e-12);
        twisted++;
    }
    SFEM_TEST_ASSERT(twisted == 17 * 17);
    return SFEM_TEST_SUCCESS;
}

// A twist of 0.3 rad in one step of a nearly incompressible bar, with no profile to cut back:
// carried whole, the lifted state lands where the tangent is indefinite and Newton stalls;
// carried in fractions, each from the last converged state, it converges.
int test_large_increment_in_fractions() {
    const char *const yaml = R"(
mesh:
  box: {n: [40, 8, 8], min: [0, 0, 0], max: [1, 0.2, 0.2]}
  packed: false
  sidesets:
    - {name: left, plane: {axis: x, at: min}}
    - {name: right, plane: {axis: x, at: max}}
material: {type: GeneratedNeoHookeanOgden, mu: 0.6, lmbda: 50}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
constraints:
  - {type: rotation, sideset: right, axis: x, center: [0, 0.1, 0.1], angle: 0.3}
regime: quasi_static
time: {dt: 1, steps: 1}
solver: {newton: {verbose: false}}
)";
    auto pg = assemble(yaml);
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    auto         mesh = pg->function()->space()->mesh();
    auto         xyz  = mesh->points()->data();
    const auto   u    = pg->solution()->data();
    const real_t c = std::cos(real_t(0.3)), s = std::sin(real_t(0.3));
    for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
        if (std::abs(xyz[0][i] - 1) > 1e-8) continue;
        const real_t q1 = xyz[1][i] - real_t(0.1), q2 = xyz[2][i] - real_t(0.1);
        SFEM_TEST_ASSERT(std::abs(u[i * 3 + 1] - (c * q1 - s * q2 - q1)) < 1e-12);
        SFEM_TEST_ASSERT(std::abs(u[i * 3 + 2] - (s * q1 + c * q2 - q2)) < 1e-12);
    }
    return SFEM_TEST_SUCCESS;
}

#ifdef SFEM_ENABLE_CHOLMOD
// solver.linear.type cholmod: the twisted bar of test_rotation_constraint, each step carrying the
// face's increment (the eliminated columns of the constrained dofs), solved by the factorisation and
// by CG to 1e-12: the same Newton iterations and solution. Formats it does not take are refused.
int test_cholmod_matches_cg() {
    const char *const yaml = R"(
mesh:
  box: {n: [4, 2, 2], min: [0, 0, 0], max: [2, 1, 1]}
  sidesets:
    - {name: left, plane: {axis: x, at: min}}
    - {name: right, plane: {axis: x, at: max}}
material: {type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}
dirichlet_conditions:
  - {type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}
constraints:
  - type: rotation
    sideset: right
    axis: x
    center: [0, 0.5, 0.5]
    angle: 0.3
    profile: {type: linear_ramp, start_time: 0, end_time: 2, start_value: 0, end_value: 1}
regime: quasi_static
time: {dt: 1, steps: 2}
solver: {newton: {verbose: false, rtol: 1e-11}}
)";
    std::vector<real_t>              u[2];
    std::vector<double>              newton[2];
    const std::vector<std::string>   linear[2] = {{"solver.linear={rtol: 1e-12, max_it: 10000}"}, {"solver.linear={type: cholmod}"}};
    for (int c = 0; c < 2; ++c) {
        const std::string csv = std::string("test_cholmod_matches_cg_") + (c ? "cholmod" : "cg") + ".csv";
        auto overrides = linear[c];
        overrides.push_back("output.history_csv=" + csv);
        auto pg = assemble(yaml, overrides);
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto x = pg->solution();
        u[c].assign(x->data(), x->data() + x->size());
        for (auto &row : sfem::test::read_history(csv)) newton[c].push_back(row["newton"]);
        std::remove(csv.c_str());
    }
    real_t diff = 0, scale = 0;
    for (size_t i = 0; i < u[0].size(); ++i) {
        diff  = std::max(diff, std::abs(u[1][i] - u[0][i]));
        scale = std::max(scale, std::abs(u[0][i]));
    }
    printf("  cholmod against cg: max |du| %.3e of max |u| %.3e, newton %g %g\n", diff, scale, newton[1][0], newton[1][1]);
    SFEM_TEST_ASSERT(newton[0] == newton[1]);
    SFEM_TEST_ASSERT(diff <= sfem::test::tol(1e-9, 5e-7) * scale);

    // BSR stored in real_t on the host only.
    SFEM_TEST_ASSERT(assemble(yaml, {"solver.linear={type: cholmod, format: MF}"}) == nullptr);
    if (sizeof(real_t) == 8) SFEM_TEST_ASSERT(assemble(yaml, {"solver.linear={type: cholmod, storage_bytes: 4}"}) == nullptr);
    return SFEM_TEST_SUCCESS;
}
#endif

// time.predictor constraint_blend: a bar twisted from both ends, -0.2 and 0.2 rad in four steps.
// Started from the twist blended along the bar, Newton ends where it ends from the last state (to
// its tolerance) in fewer iterations. One rotation, or an unknown predictor, is refused.
int test_constraint_blend_predictor() {
    const char *const yaml = R"(
mesh:
  box: {n: [12, 3, 3], min: [-1, -0.25, -0.25], max: [1, 0.25, 0.25]}
  sidesets:
    - {name: left, plane: {axis: x, at: min}}
    - {name: right, plane: {axis: x, at: max}}
material: {type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}
constraints:
  - {type: rotation, sideset: left, axis: x, center: [0, 0, 0], angle: -0.2, hold_axial: true,
     profile: {type: linear_ramp, start_time: 0, end_time: 4, start_value: 0, end_value: 1}}
  - {type: rotation, sideset: right, axis: x, center: [0, 0, 0], angle: 0.2, hold_axial: true,
     profile: {type: linear_ramp, start_time: 0, end_time: 4, start_value: 0, end_value: 1}}
regime: quasi_static
time: {dt: 1, steps: 4}
solver: {newton: {verbose: false, rtol: 1e-12}, linear: {rtol: 1e-10}}
)";
    std::vector<real_t> u[2];
    double              newton[2] = {0, 0};
    for (int blend = 0; blend < 2; ++blend) {
        const std::string csv = std::string("test_constraint_blend_") + (blend ? "blend" : "last") + ".csv";
        auto pg = assemble(yaml, {std::string("time.predictor=") + (blend ? "constraint_blend" : "scheme"), "output.history_csv=" + csv});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto x = pg->solution();
        u[blend].assign(x->data(), x->data() + x->size());
        for (auto &row : sfem::test::read_history(csv)) newton[blend] += row["newton"];
        std::remove(csv.c_str());
    }
    real_t diff = 0, scale = 0;
    for (size_t i = 0; i < u[0].size(); ++i) {
        diff  = std::max(diff, std::abs(u[1][i] - u[0][i]));
        scale = std::max(scale, std::abs(u[0][i]));
    }
    printf("  Newton iterations: from the last state %g, from the blend %g; max |du| %.3e of %.3e\n", newton[0], newton[1], (double)diff, (double)scale);
    SFEM_TEST_ASSERT(newton[1] < newton[0]);
    SFEM_TEST_ASSERT(diff <= sfem::test::tol(1e-8, 3e-5) * scale);

    SFEM_TEST_ASSERT(assemble(yaml, {"time.predictor=extrapolate"}) == nullptr);
    SFEM_TEST_ASSERT(assemble(yaml,
                              {"time.predictor=constraint_blend",
                               "constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0, 0], angle: 0.2}]",
                               "dirichlet_conditions=[{type: sideset, format: name, name: left, component: [0, 1, 2], value: [0, 0, 0]}]"}) ==
                     nullptr);
    return SFEM_TEST_SUCCESS;
}

// A target of zero, at the end of a step or for the first ones, is met to the tolerance of the
// torque's amplitude: no failed attempt, no shortened step.
int test_torque_control_through_zero() {
    const std::string csv = "test_torque_control_through_zero.csv";
    for (const char *profile : {"{type: linear_ramp, start_time: 0.5, end_time: 1.5}", "{type: sine, period: 2}"}) {
        auto pg = assemble(PRONY_TORSION,
                           {"output.history_csv=" + csv,
                            "time.dt=0.5",
                            "time.t_end=2",
                            std::string("constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], "
                                        "control: {torque: 2e-3}, profile: ") +
                                    profile + "}]"});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        auto rows = sfem::test::read_history(csv);
        printf("  %s: %zu steps, the last torque %g\n", profile, rows.size() - 1, rows.back()["torque"]);
        SFEM_TEST_ASSERT(rows.size() == 5);
        for (auto &row : rows) SFEM_TEST_ASSERT(row["step"] == 0 || row["attempts"] == 1);
    }
    std::remove(csv.c_str());
    return SFEM_TEST_SUCCESS;
}

// Newton solves of a fixed number of iterations are accepted, and the torque control goes on from
// them to its target.
int test_torque_control_fixed_iterations() {
    const std::string csv = "test_torque_control_fixed_iterations.csv";
    auto              pg  = assemble(PRONY_TORSION,
                                     {"output.history_csv=" + csv,
                                      "time.dt=0.25",
                                      "time.t_end=1",
                                      "solver.newton={verbose: false, max_it: 3, atol: 1e-11, rtol: 0, fixed_iterations: true}",
                                      "constraints=[{type: rotation, sideset: right, axis: x, center: [0, 0.5, 0.5], "
                                      "control: {torque: 5e-2}, profile: {type: linear_ramp, start_time: 0, end_time: 1}}]"});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    for (auto &row : sfem::test::read_history(csv)) {
        if (row["step"] == 0) continue;
        const double target = 5e-2 * row["t"];
        printf("  t = %g: torque %g (target %g), %g Newton\n", row["t"], row["torque"], target, row["newton"]);
        SFEM_TEST_ASSERT(std::abs(row["torque"] - target) <= sfem::test::tol(1e-6, 3e-5) * 5e-2);
    }
    std::remove(csv.c_str());
    return SFEM_TEST_SUCCESS;
}

// The frame before the first step holds no inertia: a body shifted rigidly has no reaction there.
int test_first_material_reaction() {
    namespace fs             = std::filesystem;
    const std::string folder = "test_first_material_reaction";
    fs::create_directories(folder);
    {
        std::ofstream f(folder + "/u.raw", std::ios::binary);
        const real_t  u[3] = {0, 0, real_t(0.5)};
        for (int i = 0; i < 27; ++i) f.write(reinterpret_cast<const char *>(u), sizeof(u));
    }
    for (const char *scheme : {"newmark", "bdf2"}) {
        const std::string out = folder + "/" + scheme;
        auto              pg  = assemble(
                "mesh: {box: {n: [2, 2, 2]}, packed: false}\n"
                "material: {type: GeneratedLinearElasticity, mu: 1, lmbda: 2}\n"
                "regime: dynamic\ntime: {dt: 0.1, steps: 1}\ndynamics: {density: 3}\n"
                "solver: {newton: {verbose: false}}\n",
                {std::string("dynamics.scheme=") + scheme,
                 "initial_conditions={displacement: {file: " + folder + "/u.raw}}",
                 "output={path: " + out + ", export_freq: 1, fields: [material_reaction]}"});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        pg.reset();
        int frames = 0;
        for (auto &e : fs::recursive_directory_iterator(out)) {
            const auto name = e.path().filename().string();
            if (name.find("material_reaction.2.000000000") != 0) continue;
            std::ifstream f(e.path(), std::ios::binary);
            double        largest = 0;
            for (real_t v; f.read(reinterpret_cast<char *>(&v), sizeof(v));) largest = std::max(largest, (double)std::abs(v));
            printf("  %s: the first frame's largest reaction %g\n", scheme, largest);
            SFEM_TEST_ASSERT(largest < 1e-12);
            ++frames;
        }
        SFEM_TEST_ASSERT(frames == 1);
    }
    fs::remove_all(folder);
    return SFEM_TEST_SUCCESS;
}

// Initial values are in the numbering of the mesh file, whatever mesh.reorder and the packing make of the nodes.
int test_initial_conditions_of_a_reordered_mesh() {
    namespace fs             = std::filesystem;
    const std::string folder = "test_initial_conditions_of_a_reordered_mesh";
    fs::create_directories(folder);
    const auto initial = [](geom_t *const *const xyz, const ptrdiff_t i, const int d) {
        return real_t(1e-3) * (xyz[d][i] + 2 * xyz[(d + 1) % 3][i] + 4 * xyz[(d + 2) % 3][i]);
    };
    {
        auto cube = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 3, 3, 3, 0, 0, 0, 1, 1, 1);
        SFEM_TEST_ASSERT(cube->write(smesh::Path(folder) / "cube") == SFEM_SUCCESS);
        std::ofstream f(folder + "/u.raw", std::ios::binary);
        for (ptrdiff_t i = 0; i < cube->n_nodes(); ++i) {
            for (int d = 0; d < 3; ++d) {
                const real_t u = initial(cube->points()->data(), i, d);
                f.write(reinterpret_cast<const char *>(&u), sizeof(u));
            }
        }
    }
    for (const std::string reorder : {"none", "hilbert3"}) {
        for (const std::string packed : {"false", "true"}) {
            auto pg = assemble(
                    "material: {type: GeneratedNeoHookeanOgden, mu: 1, lmbda: 2}\n"
                    "regime: dynamic\ntime: {dt: 0.1, steps: 1}\ndynamics: {scheme: bdf2, density: 1}\n"
                    "solver: {newton: {verbose: false}}\n",
                    {"mesh={path: " + folder + "/cube, reorder: " + reorder + ", packed: " + packed + "}",
                     "initial_conditions={displacement: {file: " + folder + "/u.raw}}"});
            SFEM_TEST_ASSERT(pg != nullptr);
            auto      mesh  = pg->function()->space()->mesh();
            ptrdiff_t wrong = 0;
            for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
                for (int d = 0; d < 3; ++d) wrong += pg->solution()->data()[3 * i + d] != initial(mesh->points()->data(), i, d);
            }
            printf("  reorder %s, packed %s: %td of %td initial values at another node\n",
                   reorder.c_str(),
                   packed.c_str(),
                   wrong,
                   3 * mesh->n_nodes());
            SFEM_TEST_ASSERT(wrong == 0);
        }
    }
    fs::remove_all(folder);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_steady_linear_patch);
    SFEM_RUN_TEST(test_quasi_static_stretch);
    SFEM_RUN_TEST(test_active_strain_inclusion);
    SFEM_RUN_TEST(test_mesh_blocks);
    SFEM_RUN_TEST(test_tet4_packed_matches_plain);
    SFEM_RUN_TEST(test_plane_within_block);
    SFEM_RUN_TEST(test_density_per_block);
    SFEM_RUN_TEST(test_material_of_every_block);
    SFEM_RUN_TEST(test_tabulated_beside_case);
    SFEM_RUN_TEST(test_named_probes);
#ifdef SFEM_ENABLE_CUDA
    SFEM_RUN_TEST(test_device_traction_matches_host);
#endif
    SFEM_RUN_TEST(test_dynamic_cantilever);
    SFEM_RUN_TEST(test_bdf2_max_order);
    SFEM_RUN_TEST(test_multigrid_follows_the_time_step);
    SFEM_RUN_TEST(test_output_fields);
    SFEM_RUN_TEST(test_export_dt);
    SFEM_RUN_TEST(test_rotation_constraint);
    SFEM_RUN_TEST(test_rotation_hold_axial);
    SFEM_RUN_TEST(test_sine_rotation);
    SFEM_RUN_TEST(test_prony_torsion_release);
    SFEM_RUN_TEST(test_torque_control);
    SFEM_RUN_TEST(test_torque_control_through_zero);
    SFEM_RUN_TEST(test_torque_control_fixed_iterations);
    SFEM_RUN_TEST(test_first_material_reaction);
    SFEM_RUN_TEST(test_initial_conditions_of_a_reordered_mesh);
    SFEM_RUN_TEST(test_prony_starts_relaxed);
    SFEM_RUN_TEST(test_restart_matches_straight_run);
    SFEM_RUN_TEST(test_checkpoint_stops_and_restarts);
    SFEM_RUN_TEST(test_checkpoint_before_run);
    SFEM_RUN_TEST(test_prony_probe);
    SFEM_RUN_TEST(test_history_snapshots);
    SFEM_RUN_TEST(test_boundary_increment_is_carried);
    SFEM_RUN_TEST(test_large_increment_in_fractions);
    SFEM_RUN_TEST(test_constraint_blend_predictor);
#ifdef SFEM_ENABLE_CHOLMOD
    SFEM_RUN_TEST(test_cholmod_matches_cg);
#endif
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
