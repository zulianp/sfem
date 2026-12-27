// Conditions on the boundary, on several ranks against the same on one: loads and follower
// pressures (energy, gradient, product, matrix), the contact surface, conditions derefined with a
// value per node, and the files of a step. Each on faces that every rank holds some of and on faces
// one rank holds alone. The vectors are compared at every rank's owned nodes, by position.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_ContactConditions.hpp"
#include "sfem_ContactSurface.hpp"
#include "sfem_ssmgc.hpp"
#include "sfem_test.hpp"
#include "smesh_grid.hpp"
#include "smesh_semistructured.hpp"

namespace {
    using Key   = std::array<long, 3>;
    using Space = std::shared_ptr<sfem::FunctionSpace>;
    using Faces = std::function<bool(const geom_t, const geom_t, const geom_t)>;

    const double tolerance = sizeof(real_t) == 4 ? 1e-4 : 1e-11;

    // The nodes are at multiples of 1/32 (the tetrahedra have one in the middle of each cell), which geom_t holds exactly.
    Key key(const geom_t *const *const points, const ptrdiff_t i) {
        return {std::lround(points[0][i] * 32), std::lround(points[1][i] * 32), std::lround(points[2][i] * 32)};
    }

    Space make_space(const std::shared_ptr<sfem::Communicator> &comm,
                     const smesh::ElemType                      type,
                     const int                                  level,
                     const int                                  block_size,
                     const int                                  n = 4) {
        // INVALID: hexahedra below tetrahedra
        auto mesh = type == smesh::WEDGE6    ? smesh::extrude(sfem::Mesh::create_tri3_square(comm, n, n, 0, 0, 1, 1), 1, n)
                    : type == smesh::INVALID ? sfem::Mesh::create_hex8_tet4_cube(comm, n, n, n)
                                             : sfem::Mesh::create_cube(comm, type, n, n, n, 0, 0, 0, 1, 1, 1);
        if (level > 1) mesh = smesh::to_semistructured(level, mesh, true, false);
        return sfem::FunctionSpace::create(mesh, block_size);
    }

    // A smooth field at every node of the rank, ghosts included.
    std::vector<real_t> field(const sfem::FunctionSpace &space, const double shift, const double scale) {
        const int           bs     = space.block_size();
        auto                points = space.mesh()->points();
        const auto          p      = points->data();
        std::vector<real_t> x(space.n_dofs());
        for (ptrdiff_t i = 0; i < space.n_dofs(); ++i) {
            const ptrdiff_t v = i / bs;
            const int       d = i % bs;
            x[i]              = scale * std::sin(2 * p[0][v] + (d + 1) * p[1][v] - 3 * p[2][v] + d + shift);
        }
        return x;
    }

    // The largest difference over the ranks' owned dofs, against the largest serial entry.
    double difference(const sfem::FunctionSpace &one,
                      const std::vector<real_t> &a,
                      const sfem::FunctionSpace &ranks,
                      const std::vector<real_t> &b) {
        const int                bs = one.block_size();
        auto                     po = one.mesh()->points(), pr = ranks.mesh()->points();
        std::map<Key, ptrdiff_t> at;
        for (ptrdiff_t i = 0; i < one.mesh()->n_nodes(); ++i) at[key(po->data(), i)] = i;
        if (ptrdiff_t(at.size()) != one.mesh()->n_nodes()) return 1e30;  // two nodes at one position
        double worst = 0, scale = 0;
        for (const real_t v : a) scale = std::max(scale, std::abs(double(v)));
        for (ptrdiff_t i = 0; i < ranks.n_dofs_owned(); ++i) {
            const auto found = at.find(key(pr->data(), i / bs));
            worst = std::max(worst, found == at.end() ? 1e30 : std::abs(double(b[i]) - double(a[found->second * bs + i % bs])));
        }
        return sfem::Communicator::world()->max(worst / scale);
    }

    double relative(const real_t one, const real_t of_the_ranks) {
        return std::abs(double(sfem::Communicator::world()->sum(of_the_ranks)) - double(one)) / std::abs(double(one));
    }

    // out += A h for the assembled tangent at x.
    int multiply_assembled(sfem::Op            &op,
                           sfem::FunctionSpace &space,
                           const real_t *const  x,
                           const real_t *const  h,
                           real_t *const        out) {
        auto                graph  = space.node_to_node_graph();
        const count_t      *rowptr = graph->rowptr()->data();
        const idx_t        *colidx = graph->colidx()->data();
        std::vector<real_t> values(graph->nnz() * 9, 0);
        if (op.hessian_bsr(x, rowptr, colidx, values.data()) != SFEM_SUCCESS) return SFEM_FAILURE;
        for (ptrdiff_t i = 0; i < space.mesh()->n_nodes(); ++i) {
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                for (int r = 0; r < 3; ++r) {
                    for (int c = 0; c < 3; ++c) out[3 * i + r] += values[k * 9 + 3 * r + c] * h[3 * ptrdiff_t(colidx[k]) + c];
                }
            }
        }
        return SFEM_SUCCESS;
    }

    struct Set {
        const char *name;
        Faces       faces;
    };

    const Set sets[2] = {
            {"two sides", [](const geom_t x, const geom_t, const geom_t z) { return x > 1 - 1e-5 || z > 1 - 1e-5; }},
            {"a corner", [](const geom_t x, const geom_t y, const geom_t z) { return z < 1e-5 && x < 0.25 && y < 0.25; }}};

    struct Kind {
        const char     *name;
        smesh::ElemType type;
        int             level;
    };

    // On the last three a load can be on faces of two types
    const Kind kinds[7] = {{"HEX8", smesh::HEX8, 1},
                           {"TET4", smesh::TET4, 1},
                           {"SSHEX8", smesh::HEX8, 4},
                           {"SSTET4", smesh::TET4, 4},
                           {"WEDGE6", smesh::WEDGE6, 1},
                           {"HEX8 and TET4", smesh::INVALID, 1},
                           {"SSHEX8 and SSTET4", smesh::INVALID, 4}};

    int report(const char *const what, const double error) {
        if (sfem::Communicator::world()->rank() == 0 && !(error < tolerance))
            printf("  %s: relative difference %.3g\n", what, error);
        return error < tolerance ? 0 : 1;
    }
}  // namespace

// A dead load and a follower pressure. Their energies, summed over the ranks, count each face once; every owned row of
// the gradient and of the tangent has all its faces, those of other ranks' elements too.
int test_loads() {
    auto world = sfem::Communicator::world();
    int  wrong = 0;
    for (const auto &kind : kinds) {
        Space space[2] = {make_space(sfem::Communicator::self(), kind.type, kind.level, 3),
                          make_space(world, kind.type, kind.level, 3)};
        for (const auto &set : sets) {
            for (const bool pressure : {false, true}) {
                std::vector<real_t> g[2], product[2], assembled[2];
                real_t              energy[2] = {0, 0}, along[2][3] = {};
                int                 failed = 0;
                for (int k = 0; k < 2; ++k) {
                    sfem::NeumannConditions::Condition c;
                    c.sidesets          = sfem::Sideset::create_from_selector(space[k]->mesh(), set.faces);
                    c.value             = 1.5;
                    c.component         = 1;
                    c.follower_pressure = pressure;
                    auto op             = sfem::NeumannConditions::create(space[k], {c});
                    failed |= !op;
                    if (world->max(failed)) break;
                    const auto   x = field(*space[k], 0, 0.1), h = field(*space[k], 1, 1);
                    const real_t steps[3] = {0, 0.5, 1};
                    g[k].assign(space[k]->n_dofs(), 0);
                    product[k]   = g[k];
                    assembled[k] = g[k];
                    failed |= op->gradient(x.data(), g[k].data()) || op->value(x.data(), &energy[k]) ||
                              op->value_steps(x.data(), h.data(), 3, steps, along[k]);
                    if (pressure) {
                        failed |= op->apply(x.data(), h.data(), product[k].data()) ||
                                  multiply_assembled(*op, *space[k], x.data(), h.data(), assembled[k].data());
                    }
                }
                SFEM_TEST_ASSERT(world->max(failed) == 0);
                const std::string name =
                        std::string(kind.name) + ", " + (pressure ? "pressure" : "load") + " on " + set.name + ", ";
                wrong += report((name + "gradient").c_str(), difference(*space[0], g[0], *space[1], g[1]));
                wrong += report((name + "energy").c_str(), relative(energy[0], energy[1]));
                for (int s = 0; s < 3; ++s)
                    wrong += report((name + "energy along a step").c_str(), relative(along[0][s], along[1][s]));
                if (pressure) {
                    wrong += report((name + "product").c_str(), difference(*space[0], product[0], *space[1], product[1]));
                    wrong += report((name + "matrix").c_str(), difference(*space[0], product[0], *space[1], assembled[1]));
                }
            }
        }
    }
    SFEM_TEST_ASSERT(wrong == 0);
    return SFEM_TEST_SUCCESS;
}

// The contact surface: over the ranks its faces and constrained nodes are those of one rank, each once, at the positions
// of the mesh, also after a displacement.
int test_contact_surface() {
    auto world = sfem::Communicator::world();
    int  wrong = 0;
    for (const auto &kind : kinds) {
        for (const auto &set : sets) {
            if (&set == sets && &kind >= kinds + 4) continue;  // faces of two types
            std::map<Key, int> nodes[2];
            real_t             faces[2] = {0, 0}, area[2][3] = {};
            real_t             error = 0;
            for (int k = 0; k < 2; ++k) {
                auto space   = make_space(k ? world : sfem::Communicator::self(), kind.type, kind.level, 3);
                auto mesh    = space->mesh();
                auto points  = mesh->points();
                auto surface = sfem::ContactSurface::create(
                        space, sfem::Sideset::create_from_selector(mesh, set.faces), sfem::EXECUTION_SPACE_HOST);
                surface->reset_points();
                const auto x = field(*space, 0, 0.1);
                surface->displace_points(x.data());

                const auto map = surface->geometry_node_mapping(), constrained = surface->node_mapping();
                for (size_t i = 0; i < constrained->size(); ++i) {
                    nodes[k][key(points->data(), constrained->data()[i])]++;
                    error = std::max(error,
                                     real_t(constrained->data()[i] != map->data()[i] ||
                                            constrained->data()[i] >= space->n_dofs_owned() / 3));
                }
                for (size_t i = 0; i < map->size(); ++i) {
                    for (int d = 0; d < 3; ++d) {
                        const real_t expected = points->data()[d][map->data()[i]] + x[3 * ptrdiff_t(map->data()[i]) + d];
                        error                 = std::max(error, real_t(std::abs(surface->points()->data()[d][i] - expected)));
                    }
                }
                // The faces' vector areas, of triangles or parallelograms at rest
                const auto   sides = surface->elements()->data();
                const auto   p     = surface->rest_points()->data();
                const real_t part  = smesh::elem_num_nodes(surface->element_type()) == 3 ? 0.5 : 1;
                const auto   last  = smesh::elem_num_nodes(surface->element_type()) - 1;
                faces[k]           = surface->elements()->extent(1);
                for (size_t e = 0; e < surface->elements()->extent(1); ++e) {
                    real_t a[3], b[3];
                    for (int d = 0; d < 3; ++d) {
                        a[d] = p[d][sides[1][e]] - p[d][sides[0][e]];
                        b[d] = p[d][sides[last][e]] - p[d][sides[0][e]];
                    }
                    for (int d = 0; d < 3; ++d)
                        area[k][d] += part * (a[(d + 1) % 3] * b[(d + 2) % 3] - a[(d + 2) % 3] * b[(d + 1) % 3]);
                }
            }
            const long n_nodes = world->sum(ptrdiff_t(nodes[1].size()));
            for (const auto &n : nodes[1]) error = std::max(error, real_t(n.second != 1 || !nodes[0].count(n.first)));
            const std::string name = std::string(kind.name) + ", contact surface on " + set.name + ", ";
            wrong += report((name + "points").c_str(), world->max(error) < 1e-6 ? 0 : 1);
            wrong += report((name + "faces").c_str(), relative(faces[0], faces[1]));
            for (int d = 0; d < 3; ++d)
                wrong += report((name + "area").c_str(), std::abs(double(world->sum(area[1][d]) - area[0][d])));
            if (n_nodes != long(nodes[0].size())) {
                if (world->rank() == 0) printf("  %s%ld nodes of %zu\n", name.c_str(), n_nodes, nodes[0].size());
                ++wrong;
            }
        }
    }
    SFEM_TEST_ASSERT(wrong == 0);
    return SFEM_TEST_SUCCESS;
}

#ifdef SFEM_ENABLE_SRESAMPLE
namespace {
    // A ball below the cube, which it reaches into around (x, 0, z) = (0.5, 0, 0.5)
    geom_t ball(const geom_t x, const geom_t y, const geom_t z) {
        return geom_t(0.55) - std::sqrt((x - geom_t(.5)) * (x - geom_t(.5)) + (y + geom_t(.5)) * (y + geom_t(.5)) +
                                        (z - geom_t(.5)) * (z - geom_t(.5)));
    }

    std::shared_ptr<smesh::Grid<geom_t>> ball_sdf() {
        return smesh::create_sdf(sfem::Communicator::self(), 65, 33, 65, -.2, -.3, -.2, 1.2, .3, 1.2, ball);
    }
}  // namespace

// The masses of the contact nodes: every node of the faces is one rank's, with the areas of all the faces at it, also
// those that other ranks alone hold; a rank can hold faces and own none of their nodes.
int test_contact_masses() {
    auto world = sfem::Communicator::world();
    auto sdf   = ball_sdf();
    int  wrong = 0;
    for (const auto type : {smesh::HEX8, smesh::TET4}) {
        for (const int level : {1, 2}) {
            for (const int n : {2, 4}) {
                for (const double part : {1., 0.5}) {
                    std::map<Key, double> mass[2];
                    for (int k = 0; k < 2; ++k) {
                        auto space    = make_space(k ? world : sfem::Communicator::self(), type, level, 3, n);
                        auto faces    = [part](const geom_t x, const geom_t y, const geom_t) { return y < 1e-5 && x < part + 1e-5; };
                        auto contact  = sfem::ContactConditions::create(space,
                                                                       sdf,
                                                                       sfem::Sideset::create_from_selector(space->mesh(), faces),
                                                                       sfem::EXECUTION_SPACE_HOST);
                        auto points   = space->mesh()->points();
                        auto nodes    = contact->node_mapping();
                        auto of_nodes = contact->surface_mass();
                        for (size_t i = 0; i < nodes->size(); ++i) {
                            mass[k][key(points->data(), nodes->data()[i])] += of_nodes->data()[i];
                        }
                    }
                    double error = 0;
                    for (const auto &m : mass[1]) error = std::max(error, std::abs(m.second / mass[0][m.first] - 1));
                    const long n_nodes = world->sum(ptrdiff_t(mass[1].size()));
                    error              = world->max(error);
                    if (n_nodes != long(mass[0].size()) || !(error < 1e-5)) {
                        if (world->rank() == 0) {
                            printf("  %s level %d, %d^3, %g of the side: %ld contact nodes of %zu, relative error of a mass %.3g\n",
                                   smesh::type_to_string(type), level, n, part, n_nodes, mass[0].size(), error);
                        }
                        ++wrong;
                    }
                }
            }
        }
    }
    SFEM_TEST_ASSERT(wrong == 0);
    return SFEM_TEST_SUCCESS;
}

// A cube pressed onto the ball: the displacement is that of one rank.
int test_contact_solution() {
    auto world = sfem::Communicator::world();
    auto sdf   = ball_sdf();
    auto input = std::make_shared<sfem::YAMLNoIndent>();
    // float32 does not reach the tolerances of float64
    const bool single = sizeof(real_t) == 4;
    input->parse(std::string(single ? "atol: 1e-6\nrtol: 1e-4\n" : "atol: 1e-10\nrtol: 1e-9\n") +
                 "max_it: 100\nenable_mixed_precision: false\ncoarse_op_type: MF\n");
    for (const auto type : {smesh::HEX8, smesh::TET4}) {
        Space               space[2];
        std::vector<real_t> u[2];
        int                 iterations[2] = {0, 0}, failed = 0;
        for (int k = 0; k < 2; ++k) {
            space[k]  = make_space(k ? world : sfem::Communicator::self(), type, 2, 3, 2);
            auto mesh = space[k]->mesh();
            auto f    = sfem::Function::create(space[k]);
            auto op   = sfem::create_op(space[k], "LinearElasticity", sfem::EXECUTION_SPACE_HOST);
            op->initialize();
            f->add_operator(op);
            sfem::DirichletConditions::Condition c[3];
            for (int d = 0; d < 3; ++d) {
                c[d].sidesets = sfem::Sideset::create_from_selector(
                        mesh, [](const geom_t, const geom_t y, const geom_t) { return y > 1 - 1e-5; });
                c[d].component = d;
                c[d].value     = d == 1 ? -0.02 : 0;
            }
            f->add_constraint(sfem::create_dirichlet_conditions(space[k], {c[0], c[1], c[2]}, sfem::EXECUTION_SPACE_HOST));
            auto side    = [](const geom_t, const geom_t y, const geom_t) { return y < 1e-5; };
            auto contact = sfem::ContactConditions::create(
                    space[k], sdf, sfem::Sideset::create_from_selector(mesh, side), sfem::EXECUTION_SPACE_HOST);
            contact->init();
            u[k].assign(space[k]->n_dofs(), 0);
            std::vector<real_t> b(space[k]->n_dofs(), 0);
            f->apply_constraints(u[k].data());
            f->apply_constraints(b.data());
            auto solver = sfem::create_ssmgc(f, contact, input);
            failed |= solver->apply(b.data(), u[k].data()) != SFEM_SUCCESS;
            iterations[k] = solver->iterations();
        }
        const double error = difference(*space[0], u[0], *space[1], u[1]);
        if (world->rank() == 0) {
            printf("  %s: %d iterations, %d on one rank, relative difference %.3g\n",
                   smesh::type_to_string(type), iterations[1], iterations[0], error);
        }
        SFEM_TEST_ASSERT(world->max(failed) == 0);
        SFEM_TEST_ASSERT(error < (single ? 1e-3 : 1e-6));
        // The coarser levels have the contact of all the ranks
        SFEM_TEST_EQ(iterations[1], iterations[0]);
    }
    return SFEM_TEST_SUCCESS;
}
#endif

// Conditions with a value per node, taken to a coarser level.
int test_derefined_values() {
    auto world = sfem::Communicator::world();
    int  wrong = 0;
    for (const auto &kind : {kinds[2], kinds[3]}) {
        for (const auto &set : sets) {
            for (const bool as_zero : {false, true}) {
                Space               coarse[2];
                std::vector<real_t> x[2];
                for (int k = 0; k < 2; ++k) {
                    auto fine = make_space(k ? world : sfem::Communicator::self(), kind.type, kind.level, 3);
                    coarse[k] = fine->derefine(2);
                    sfem::DirichletConditions::Condition c;
                    c.sidesets            = sfem::Sideset::create_from_selector(fine->mesh(), set.faces);
                    c.component           = 1;
                    auto       conditions = sfem::DirichletConditions::create(fine, {c});
                    auto      &condition  = conditions->conditions()[0];
                    const auto values     = field(*fine, 0, 1);
                    condition.values      = sfem::create_host_buffer<real_t>(condition.nodeset->size());
                    for (size_t i = 0; i < condition.nodeset->size(); ++i) {
                        condition.values->data()[i] = values[3 * ptrdiff_t(condition.nodeset->data()[i]) + 1];
                    }
                    x[k].assign(coarse[k]->n_dofs(), 7);
                    conditions->derefine(coarse[k], as_zero)->apply(x[k].data());
                }
                const std::string name = std::string(kind.name) + ", " + (as_zero ? "zeros" : "values") + " on " + set.name;
                wrong += report(name.c_str(), difference(*coarse[0], x[0], *coarse[1], x[1]));
            }
        }
    }
    SFEM_TEST_ASSERT(wrong == 0);
    return SFEM_TEST_SUCCESS;
}

// The files of a step on several ranks are the one of a field: an entry per node of the whole mesh, in its numbering.
int test_files_of_a_step() {
    auto              world = sfem::Communicator::world();
    const std::string base  = "sfem_parallel_boundary_np" + std::to_string(world->size());
    int               wrong = 0;
    for (const int block_size : {1, 3}) {
        auto                space = make_space(world, smesh::HEX8, 1, block_size);
        auto                ids   = space->mesh()->distributed()->node_mapping()->data();
        std::vector<real_t> x(space->n_dofs());
        for (ptrdiff_t i = 0; i < space->n_dofs(); ++i) x[i] = real_t(ids[i / block_size] * block_size + i % block_size);

        const std::string folder = base + "_" + std::to_string(block_size);
        sfem::Output      output(space);
        output.set_output_dir(smesh::Path(folder));
        // One file has one number per node: the components go to files of their own, or nowhere.
        if (block_size > 1) wrong += output.write_step("x", 3, x.data()) == SFEM_SUCCESS;
        output.enable_AoS_to_SoA(true);
        wrong += output.write("x", x.data()) != SFEM_SUCCESS;
        wrong += output.write_step("x", 3, x.data()) != SFEM_SUCCESS;
        wrong += output.write_time_step("y", 0.5, x.data()) != SFEM_SUCCESS;
        world->barrier();
        if (world->rank() == 0) {
            const std::string type = "." + std::string(smesh::TypeToString<real_t>::value());
            for (int b = 0; b < block_size; ++b) {
                const std::string component = block_size > 1 ? "." + std::to_string(b) : "";
                for (const std::string name : {"x" + component, "x" + component + ".000000003", "y" + component + ".000000000"}) {
                    const std::string path = folder + "/" + name + type;
                    std::ifstream     file(path, std::ios::binary);
                    const std::string bytes((std::istreambuf_iterator<char>(file)), {});
                    const ptrdiff_t   n  = ptrdiff_t(bytes.size() / sizeof(real_t));
                    bool              ok = n == 125;
                    for (ptrdiff_t i = 0; ok && i < n; ++i) {
                        real_t value;
                        std::copy_n(bytes.data() + i * sizeof(real_t), sizeof(real_t), reinterpret_cast<char *>(&value));
                        ok = value == real_t(i * block_size + b);
                    }
                    if (!ok) printf("  %s: not the field (%td entries)\n", path.c_str(), n);
                    wrong += !ok;
                    std::remove(path.c_str());
                }
            }
            std::remove(folder.c_str());
        }
    }
    SFEM_TEST_ASSERT(world->sum(wrong) == 0);
    return SFEM_TEST_SUCCESS;
}

// SMESH_OUTPUT_COMPRESS holds for the fields written on one rank too.
int test_compressed_field() {
    auto world = sfem::Communicator::world();
    if (world->rank() != 0) return SFEM_TEST_SUCCESS;
    const std::string folder = "sfem_parallel_boundary_smz_np" + std::to_string(world->size());
    const char       *before = std::getenv("SMESH_OUTPUT_COMPRESS");
    const std::string value  = before ? before : "";
    setenv("SMESH_OUTPUT_COMPRESS", "range:1e-4", 1);
    auto space = make_space(sfem::Communicator::self(), smesh::HEX8, 4, 1);
    {
        const std::vector<real_t> x = field(*space, 0, 1);
        sfem::Output              output(space);
        output.set_output_dir(smesh::Path(folder));
        const std::string path = folder + "/x." + std::string(smesh::TypeToString<real_t>::value());
        std::remove(path.c_str());  // of a run that failed
        SFEM_TEST_ASSERT(output.write("x", x.data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(!std::ifstream(path).good());
        SFEM_TEST_ASSERT(std::ifstream(path + ".smz").good());
        auto read = smesh::Buffer<real_t>::from_file(smesh::Path(path + ".smz"));
        SFEM_TEST_ASSERT(read && read->size() == x.size());
        for (size_t i = 0; i < x.size(); ++i) SFEM_TEST_ASSERT(std::abs(read->data()[i] - x[i]) < 1e-3);
        std::remove((path + ".smz").c_str());
        std::remove(folder.c_str());
    }
    if (before) {
        setenv("SMESH_OUTPUT_COMPRESS", value.c_str(), 1);
    } else {
        unsetenv("SMESH_OUTPUT_COMPRESS");
    }
    return SFEM_TEST_SUCCESS;
}

// On several ranks the faces of the neighbours' elements come through the sidesets: without them a pressure is refused,
// on every rank, also where one alone has a surface.
int test_pressure_without_sidesets() {
    auto                               world = sfem::Communicator::world();
    auto                               space = make_space(world, smesh::HEX8, 1, 3);
    sfem::NeumannConditions::Condition c;
    c.follower_pressure = true;
    c.element_type      = smesh::QUAD4;
    c.value             = 1;
    if (world->rank() == 0) c.surface = sfem::create_host_buffer<idx_t>(4, 0);
    SFEM_TEST_ASSERT(world->sum(int(sfem::NeumannConditions::create(space, {c}) != nullptr)) == 0);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    if (sfem::Communicator::world()->size() == 1) {
        printf("sfem_ParallelBoundaryTest: nothing tested, it needs several ranks\n");
        SFEM_UNIT_TEST_FINALIZE();
        return SFEM_UNIT_TEST_ERR();
    }
    SFEM_RUN_TEST(test_loads);
    SFEM_RUN_TEST(test_contact_surface);
#ifdef SFEM_ENABLE_SRESAMPLE
    SFEM_RUN_TEST(test_contact_masses);
    SFEM_RUN_TEST(test_contact_solution);
#endif
    SFEM_RUN_TEST(test_derefined_values);
    SFEM_RUN_TEST(test_files_of_a_step);
    SFEM_RUN_TEST(test_compressed_field);
    SFEM_RUN_TEST(test_pressure_without_sidesets);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
