#include "sfem_test.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "sfem_API.hpp"
#include "sfem_NeumannConditions.hpp"

namespace {

    real_t dot(const ptrdiff_t n, const real_t *const a, const real_t *const b) {
        real_t value = 0;
        for (ptrdiff_t i = 0; i < n; ++i) value += a[i] * b[i];
        return value;
    }

    int verify_derivatives(const std::shared_ptr<sfem::NeumannConditions> &op,
                           const std::shared_ptr<sfem::FunctionSpace>     &space) {
        const ptrdiff_t ndofs  = space->n_dofs();
        const ptrdiff_t nnodes = space->mesh()->n_nodes();
        auto            x      = sfem::create_host_buffer<real_t>(ndofs);
        auto            h      = sfem::create_host_buffer<real_t>(ndofs);
        auto            xp     = sfem::create_host_buffer<real_t>(ndofs);
        auto            xm     = sfem::create_host_buffer<real_t>(ndofs);
        auto            g      = sfem::create_host_buffer<real_t>(ndofs);
        auto            gp     = sfem::create_host_buffer<real_t>(ndofs);
        auto            gm     = sfem::create_host_buffer<real_t>(ndofs);
        auto            ah     = sfem::create_host_buffer<real_t>(ndofs);
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            x->data()[i] = real_t(0.003) * ((i % 11) - 5);
            h->data()[i] = real_t(0.002) * ((i % 7) - 3);
        }

        // The follower load's force is quadratic in the displacement: a central difference is exact with any step.
        const real_t eps = sfem::by_precision<real_t>(1e-6, 0.5);
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            xp->data()[i] = x->data()[i] + eps * h->data()[i];
            xm->data()[i] = x->data()[i] - eps * h->data()[i];
        }

        std::fill(g->data(), g->data() + ndofs, real_t(0));
        std::fill(gp->data(), gp->data() + ndofs, real_t(0));
        std::fill(gm->data(), gm->data() + ndofs, real_t(0));
        std::fill(ah->data(), ah->data() + ndofs, real_t(0));
        SFEM_TEST_ASSERT(op->gradient(x->data(), g->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->gradient(xp->data(), gp->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->gradient(xm->data(), gm->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->apply(x->data(), h->data(), ah->data()) == SFEM_SUCCESS);

        real_t vp = 0, vm = 0;
        SFEM_TEST_ASSERT(op->value(xp->data(), &vp) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->value(xm->data(), &vm) == SFEM_SUCCESS);
        SFEM_TEST_APPROXEQ((vp - vm) / (2 * eps), dot(ndofs, g->data(), h->data()), sfem::test::tol(1e-9, 1e-6));
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            SFEM_TEST_APPROXEQ((gp->data()[i] - gm->data()[i]) / (2 * eps), ah->data()[i], sfem::test::tol(2e-9, 6e-7));
        }

        auto rowptr = sfem::create_host_buffer<count_t>(nnodes + 1);
        auto colidx = sfem::create_host_buffer<idx_t>(nnodes * nnodes);
        auto matrix = sfem::create_host_buffer<real_t>(nnodes * nnodes * 9);
        auto mh     = sfem::create_host_buffer<real_t>(ndofs);
        for (ptrdiff_t i = 0; i <= nnodes; ++i) rowptr->data()[i] = i * nnodes;
        for (ptrdiff_t i = 0; i < nnodes; ++i) {
            for (ptrdiff_t j = 0; j < nnodes; ++j) colidx->data()[i * nnodes + j] = j;
        }
        std::fill(matrix->data(), matrix->data() + nnodes * nnodes * 9, real_t(0));
        std::fill(mh->data(), mh->data() + ndofs, real_t(0));
        SFEM_TEST_ASSERT(op->hessian_bsr(x->data(), rowptr->data(), colidx->data(), matrix->data()) == SFEM_SUCCESS);
        for (ptrdiff_t i = 0; i < nnodes; ++i) {
            for (ptrdiff_t j = 0; j < nnodes; ++j) {
                const real_t *const block = &matrix->data()[(i * nnodes + j) * 9];
                for (int di = 0; di < 3; ++di) {
                    for (int dj = 0; dj < 3; ++dj) mh->data()[3 * i + di] += block[3 * di + dj] * h->data()[3 * j + dj];
                }
            }
        }
        SFEM_ASSERT_ARRAY_APPROX_EQ(ndofs, mh->data(), ah->data(), sfem::test::tol(1e-12, 5e-9));
        return SFEM_TEST_SUCCESS;
    }

    sfem::SharedBuffer<idx_t *> tetra_surface(const std::shared_ptr<sfem::Mesh> &mesh, const bool reverse) {
        const idx_t *const *elements = mesh->elements(0)->data();
        idx_t               nodes[4] = {elements[0][0], elements[1][0], elements[3][0], elements[4][0]};
        auto                points   = mesh->points()->data();
        real_t              a[3], b[3], c[3];
        for (int d = 0; d < 3; ++d) {
            a[d] = points[d][nodes[1]] - points[d][nodes[0]];
            b[d] = points[d][nodes[2]] - points[d][nodes[0]];
            c[d] = points[d][nodes[3]] - points[d][nodes[0]];
        }
        const real_t det =
                a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
        if (det < 0) std::swap(nodes[1], nodes[2]);

        const int faces[4][3] = {{1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1}};
        auto      surface     = sfem::create_host_buffer<idx_t>(3, 4);
        for (int e = 0; e < 4; ++e) {
            surface->data()[0][e] = nodes[faces[e][0]];
            surface->data()[1][e] = nodes[faces[e][reverse ? 2 : 1]];
            surface->data()[2][e] = nodes[faces[e][reverse ? 1 : 2]];
        }
        return surface;
    }

    sfem::SharedBuffer<idx_t *> cube_surface(const std::shared_ptr<sfem::Mesh> &mesh) {
        const idx_t *const *elements    = mesh->elements(0)->data();
        const int           faces[6][4] = {{0, 3, 2, 1}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}};
        auto                surface     = sfem::create_host_buffer<idx_t>(4, 6);
        for (int e = 0; e < 6; ++e) {
            for (int v = 0; v < 4; ++v) surface->data()[v][e] = elements[faces[e][v]][0];
        }
        return surface;
    }

}  // namespace

int test_tri3_follower_pressure() {
    auto                               mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 1, 1, 1);
    auto                               space = sfem::FunctionSpace::create(mesh, 3);
    sfem::NeumannConditions::Condition condition;
    condition.element_type      = smesh::TRI3;
    condition.surface           = tetra_surface(mesh, false);
    condition.value             = 2.5;
    condition.follower_pressure = true;
    auto op                     = sfem::NeumannConditions::create(space, {condition});
    SFEM_TEST_ASSERT(!op->is_linear());
    SFEM_TEST_ASSERT(verify_derivatives(op, space) == SFEM_TEST_SUCCESS);

    auto zero        = sfem::create_host_buffer<real_t>(space->n_dofs());
    auto translation = sfem::create_host_buffer<real_t>(space->n_dofs());
    auto g0          = sfem::create_host_buffer<real_t>(space->n_dofs());
    auto gt          = sfem::create_host_buffer<real_t>(space->n_dofs());
    std::fill(zero->data(), zero->data() + space->n_dofs(), real_t(0));
    std::fill(g0->data(), g0->data() + space->n_dofs(), real_t(0));
    std::fill(gt->data(), gt->data() + space->n_dofs(), real_t(0));
    for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
        translation->data()[3 * i]     = 0.2;
        translation->data()[3 * i + 1] = -0.1;
        translation->data()[3 * i + 2] = 0.3;
    }
    SFEM_TEST_ASSERT(op->gradient(zero->data(), g0->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op->gradient(translation->data(), gt->data()) == SFEM_SUCCESS);
    SFEM_ASSERT_ARRAY_APPROX_EQ(space->n_dofs(), g0->data(), gt->data(), sfem::test::tol(1e-13, 2e-7));
    real_t translated_value = 0;
    SFEM_TEST_ASSERT(op->value(translation->data(), &translated_value) == SFEM_SUCCESS);
    SFEM_TEST_APPROXEQ(translated_value, 0, sfem::test::tol(1e-13, 5e-8));
    for (int d = 0; d < 3; ++d) {
        real_t resultant = 0;
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) resultant += g0->data()[3 * i + d];
        SFEM_TEST_APPROXEQ(resultant, 0, 1e-13);
    }

    condition.surface = tetra_surface(mesh, true);
    auto reversed     = sfem::NeumannConditions::create(space, {condition});
    auto gr           = sfem::create_host_buffer<real_t>(space->n_dofs());
    std::fill(gr->data(), gr->data() + space->n_dofs(), real_t(0));
    SFEM_TEST_ASSERT(reversed->gradient(zero->data(), gr->data()) == SFEM_SUCCESS);
    for (ptrdiff_t i = 0; i < space->n_dofs(); ++i) SFEM_TEST_APPROXEQ(gr->data()[i], -g0->data()[i], 1e-13);
    return SFEM_TEST_SUCCESS;
}

int test_quad4_follower_pressure() {
    auto                               mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 1, 1, 1);
    auto                               space = sfem::FunctionSpace::create(mesh, 3);
    sfem::NeumannConditions::Condition condition;
    condition.element_type      = smesh::QUAD4;
    condition.surface           = cube_surface(mesh);
    condition.value             = 1.75;
    condition.follower_pressure = true;
    auto op                     = sfem::NeumannConditions::create(space, {condition});
    return verify_derivatives(op, space);
}

// Two conditions whose lists start with the same sideset, in both orders: each has its own faces.
int test_shared_first_sideset() {
    auto       mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 3, 2, 2, 0, 0, 0, 1, 1, 1);
    auto       space = sfem::FunctionSpace::create(mesh, 3);
    const auto plane = [&](const geom_t at) {
        return sfem::Sideset::create_from_selector(
                mesh, [at](const geom_t x, const geom_t, const geom_t) { return std::abs(x - at) < 1e-5; })[0];
    };
    const auto left = plane(0), right = plane(1);

    sfem::NeumannConditions::Condition one, both;
    one.sidesets   = {left};
    one.component  = 0;
    one.value      = 1;
    both.sidesets  = {left, right};
    both.component = 1;
    both.value     = 1;
    for (const bool one_first : {true, false}) {
        using List     = std::vector<sfem::NeumannConditions::Condition>;
        auto   op      = sfem::NeumannConditions::create(space, one_first ? List{one, both} : List{both, one});
        auto   x       = sfem::create_host_buffer<real_t>(space->n_dofs());
        auto   g       = sfem::create_host_buffer<real_t>(space->n_dofs());
        real_t load[3] = {0, 0, 0};
        SFEM_TEST_ASSERT(op->gradient(x->data(), g->data()) == SFEM_SUCCESS);
        for (ptrdiff_t i = 0; i < space->n_dofs(); ++i) load[i % 3] += g->data()[i];
        SFEM_TEST_APPROXEQ(load[0], -1, 1e-6);
        SFEM_TEST_APPROXEQ(load[1], -2, 1e-6);
        SFEM_TEST_APPROXEQ(load[2], 0, 1e-12);
    }
    return SFEM_TEST_SUCCESS;
}

// On a refined mesh the loads are those of the mesh of its micro elements, node by node: a traction and a
// pressure on two sides that meet. A value per face counts for the macro element's face.
int test_refined_mesh() {
    const int  n = 2, level = 4;
    const auto two_sides = [](const geom_t x, const geom_t, const geom_t z) { return x > 1 - 1e-5 || z > 1 - 1e-5; };
    for (const auto type : {smesh::HEX8, smesh::TET4}) {
        auto       coarse  = sfem::Mesh::create_cube(sfem::Communicator::self(), type, n, n, n, 0, 0, 0, 1, 1, 1);
        auto       plain   = sfem::Mesh::create_cube(sfem::Communicator::self(), type, n * level, n * level, n * level, 0, 0, 0, 1, 1, 1);
        auto       refined = smesh::to_semistructured(level, coarse, true, false);
        const auto node    = [&](const std::shared_ptr<sfem::Mesh> &mesh, const ptrdiff_t i) {
            int id = 0;
            for (int d = 0; d < 3; ++d) id = id * (n * level + 1) + (int)std::lround(mesh->points()->data()[d][i] * n * level);
            return id;
        };
        for (const bool pressure : {false, true}) {
            std::vector<double> loads[2];
            for (int k = 0; k < 2; ++k) {
                auto                               mesh  = k ? refined : plain;
                auto                               space = sfem::FunctionSpace::create(mesh, 3);
                sfem::NeumannConditions::Condition c;
                c.sidesets          = sfem::Sideset::create_from_selector(mesh, two_sides);
                c.value             = 1.5;
                c.component         = 1;
                c.follower_pressure = pressure;
                auto op             = sfem::NeumannConditions::create(space, {c});
                SFEM_TEST_ASSERT(op != nullptr);
                // The macro elements' faces, not a list of their micro elements'.
                SFEM_TEST_EQ(op->conditions()[0].surface->extent(1),
                             (size_t)(2 * n * n * (k ? 1 : level * level) * (type == smesh::HEX8 ? 1 : 2)));
                std::vector<real_t> x(space->n_dofs(), 0), g(space->n_dofs(), 0);
                SFEM_TEST_ASSERT(op->gradient(x.data(), g.data()) == SFEM_SUCCESS);
                loads[k].assign(3 * (n * level + 1) * (n * level + 1) * (n * level + 1), 0);
                for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
                    for (int d = 0; d < 3; ++d) loads[k][3 * node(mesh, i) + d] += g[3 * i + d];
                }
            }
            double worst = 0, largest = 0;
            for (size_t i = 0; i < loads[0].size(); ++i) {
                worst   = std::max(worst, std::abs(loads[0][i] - loads[1][i]));
                largest = std::max(largest, std::abs(loads[0][i]));
            }
            printf("  %s, %s: largest load %g, difference %g\n", smesh::type_to_string(type), pressure ? "pressure" : "traction", largest, worst);
            SFEM_TEST_ASSERT(largest > 0 && worst < 1e-6 * largest);
            double sum = 0;
            for (size_t i = 1; i < loads[1].size(); i += 3) sum += loads[1][i];
            SFEM_TEST_ASSERT(pressure || std::abs(std::abs(sum) - 2 * 1.5) < 1e-6);
        }

        // Face e with the value e + 1: the sum of the faces' own loads.
        auto            space = sfem::FunctionSpace::create(refined, 1);
        auto            side  = sfem::Sideset::create_from_selector(refined, two_sides);
        const ptrdiff_t faces = side[0]->size();
        SFEM_TEST_ASSERT(side.size() == 1 && faces > 0);
        sfem::NeumannConditions::Condition all{.sidesets = side, .values = sfem::create_host_buffer<real_t>(faces), .value = 1};
        std::vector<sfem::NeumannConditions::Condition> single;
        for (ptrdiff_t e = 0; e < faces; ++e) {
            all.values->data()[e] = e + 1;
            auto parent = sfem::create_host_buffer<element_idx_t>(1);
            auto lfi    = sfem::create_host_buffer<int16_t>(1);
            parent->data()[0] = side[0]->parent()->data()[e];
            lfi->data()[0]    = side[0]->lfi()->data()[e];
            single.push_back({.sidesets = {std::make_shared<sfem::Sideset>(refined->comm(), parent, lfi)}, .value = real_t(e + 1)});
        }
        std::vector<real_t> a(space->n_dofs(), 0), b(space->n_dofs(), 0);
        SFEM_TEST_ASSERT(sfem::NeumannConditions::create(space, {all})->gradient(nullptr, a.data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(sfem::NeumannConditions::create(space, single)->gradient(nullptr, b.data()) == SFEM_SUCCESS);
        SFEM_ASSERT_ARRAY_APPROX_EQ(space->n_dofs(), a.data(), b.data(), sfem::test::tol(1e-12, 2e-7));

        // One polynomial per macro element has other loads.
        space->set_semi_structured_basis(sfem::FunctionSpace::SemiStructuredBasis::HIGH_ORDER);
        SFEM_TEST_ASSERT(sfem::NeumannConditions::create(space, {all}) == nullptr);
    }
    return SFEM_TEST_SUCCESS;
}

// The sides of a box of hexahedra next to tetrahedra, or of wedges, have faces of two types: the load is the
// side's area, its first moments those of the area, with one value and with one per face, plain and refined.
int test_faces_of_two_types() {
    auto       self    = sfem::Communicator::self();
    const auto mixed   = smesh::Mesh::create_hex8_tet4_cube(self, 2, 4, 2, 0, 0, 0, 1, 2, 3);
    const auto wedges  = smesh::extrude(smesh::Mesh::create_tri3_square(self, 2, 3, 0, 0, 1, 2), 3, 2);
    const auto surface = [](const geom_t x, const geom_t, const geom_t z) { return x < 1e-5 || z < 1e-5; };
    for (const auto &mesh : {mixed, wedges, smesh::to_semistructured(2, mixed), smesh::to_semistructured(4, mixed)}) {
        for (const int side : {-1, 0, 1, 2}) {
            const auto selected = [&](const geom_t x, const geom_t y, const geom_t z) {
                return side < 0 ? surface(x, y, z) : (side == 0 ? x : side == 1 ? y : z) < 1e-5;
            };
            const double area = side < 0 ? 6 + 2 : side == 0 ? 6 : side == 1 ? 3 : 2;
            const double at_y = side < 0 ? 6 + 2 : side == 0 ? 6 : side == 1 ? 0 : 2;  // its integral of y
            const auto   sets = sfem::Sideset::create_from_selector(mesh, selected);
            ptrdiff_t    n    = 0;
            for (const auto &s : sets) n += s->size();
            for (const bool per_face : {false, true}) {
                sfem::NeumannConditions::Condition c;
                c.sidesets = sets;
                c.value    = per_face ? 1 : 1.5;
                if (per_face) {
                    c.values = sfem::create_host_buffer<real_t>(n);
                    std::fill_n(c.values->data(), n, real_t(1.5));
                }
                auto space = sfem::FunctionSpace::create(mesh, 1);
                auto op    = sfem::NeumannConditions::create(space, {c});
                SFEM_TEST_ASSERT(op != nullptr);
                std::vector<real_t> x(space->n_dofs(), 0), g(space->n_dofs(), 0);
                SFEM_TEST_ASSERT(op->gradient(x.data(), g.data()) == SFEM_SUCCESS);
                double sum = 0, moment = 0;
                for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
                    sum += g[i];
                    moment += double(g[i]) * mesh->points()->data()[1][i];
                }
                SFEM_TEST_APPROXEQ(sum, -1.5 * area, 1e-5);
                SFEM_TEST_APPROXEQ(moment, -1.5 * at_y, 1e-5);
            }
        }
    }

    // The value of a face stays its own when the faces are taken apart by type
    const auto sets = sfem::Sideset::create_from_selector(mixed, surface);
    ptrdiff_t  n    = 0;
    for (const auto &s : sets) n += s->size();
    auto                               space = sfem::FunctionSpace::create(mixed, 1);
    sfem::NeumannConditions::Condition all;
    all.sidesets = sets;
    all.value    = 1;
    all.values   = sfem::create_host_buffer<real_t>(n);
    std::vector<sfem::NeumannConditions::Condition> single;
    ptrdiff_t                                       face = 0;
    for (const auto &s : sets) {
        for (ptrdiff_t i = 0; i < s->size(); ++i, ++face) {
            all.values->data()[face] = face + 1;
            auto parent              = sfem::create_host_buffer<smesh::element_idx_t>(1);
            auto lfi                 = sfem::create_host_buffer<smesh::i16>(1);
            parent->data()[0]        = s->parent()->data()[i];
            lfi->data()[0]           = s->lfi()->data()[i];
            single.push_back({.sidesets = {sfem::Sideset::create(s->comm(), parent, lfi, s->block_id())},
                              .value    = real_t(face + 1)});
        }
    }
    std::vector<real_t> x(space->n_dofs(), 0), g[2];
    for (int k = 0; k < 2; ++k) {
        g[k].assign(space->n_dofs(), 0);
        auto op = k ? sfem::NeumannConditions::create(space, single) : sfem::NeumannConditions::create(space, {all});
        SFEM_TEST_ASSERT(op && op->gradient(x.data(), g[k].data()) == SFEM_SUCCESS);
    }
    for (size_t i = 0; i < x.size(); ++i) SFEM_TEST_APPROXEQ(g[0][i], g[1][i], 1e-5);
    return SFEM_TEST_SUCCESS;
}

#ifdef SFEM_ENABLE_RYAML
int test_tri3_yaml_follower_pressure() {
    auto mesh  = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 1, 1, 1);
    auto space = sfem::FunctionSpace::create(mesh, 3);
    auto op    = sfem::NeumannConditions::create_from_yaml(
            space,
            "neumann_conditions:\n"
            "- type: pressure\n"
            "  format: expr\n"
            "  parent: [0]\n"
            "  lfi: [0]\n"
            "  value: 0.75\n");
    SFEM_TEST_ASSERT(op != nullptr);
    SFEM_TEST_ASSERT(op->conditions()[0].element_type == smesh::TRI3);
    return verify_derivatives(op, space);
}

int test_quad4_yaml_follower_pressure() {
    auto mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 1, 1, 1);
    auto space = sfem::FunctionSpace::create(mesh, 3);
    auto op    = sfem::NeumannConditions::create_from_yaml(
            space,
            "neumann_conditions:\n"
            "- type: pressure\n"
            "  format: expr\n"
            "  parent: [0]\n"
            "  lfi: [5]\n"
            "  value: 0.75\n");
    SFEM_TEST_ASSERT(op != nullptr);
    SFEM_TEST_ASSERT(op->conditions()[0].element_type == smesh::QUAD4);
    return verify_derivatives(op, space);
}

int test_neumann_yaml_profile() {
    auto mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 1, 1, 1);
    auto space = sfem::FunctionSpace::create(mesh, 3);
    auto op    = sfem::NeumannConditions::create_from_yaml(
            space,
            "neumann_conditions:\n"
               "- type: sideset\n"
               "  format: expr\n"
               "  parent: [0]\n"
               "  lfi: [0]\n"
               "  value: 4\n"
               "  component: 0\n"
               "  profile: {type: linear_ramp, start_time: 0, end_time: 2, start_value: 0, end_value: 1}\n");
    SFEM_TEST_ASSERT(op != nullptr);
    SFEM_TEST_ASSERT(op->set_time(real_t(0.5)) == SFEM_SUCCESS);
    SFEM_TEST_APPROXEQ(op->conditions()[0].value, 1, 1e-15);
    SFEM_TEST_ASSERT(op->set_time(real_t(3)) == SFEM_SUCCESS);
    SFEM_TEST_APPROXEQ(op->conditions()[0].value, 4, 1e-15);
    return SFEM_TEST_SUCCESS;
}
#endif

// A value for each face, or the job ends: with faces of one type and of two. In processes of their own, before the
// library is initialised in this one: threads and MPI do not survive a fork.
static int test_number_of_values(int argc, char *argv[]) {
    for (const bool two_types : {false, true}) {
        for (const int missing : {0, 1, -1}) {
            std::fflush(nullptr);
            const pid_t pid = fork();
            if (pid < 0) return EXIT_FAILURE;
            if (!pid) {
                auto context = sfem::initialize(argc, argv);
                auto self    = sfem::Communicator::self();
                auto mesh    = two_types ? sfem::Mesh::create_hex8_tet4_cube(self, 2, 2, 2) : sfem::Mesh::create_hex8_cube(self, 2, 2, 2);
                sfem::NeumannConditions::Condition c;
                c.sidesets  = sfem::Sideset::create_from_selector(mesh, [](const geom_t x, const geom_t, const geom_t) { return x < 1e-5; });
                ptrdiff_t n = 0;
                for (const auto &s : c.sidesets) n += s->size();
                c.values = sfem::create_host_buffer<real_t>(n - missing);
                auto op  = sfem::NeumannConditions::create(sfem::FunctionSpace::create(mesh, 1), {c});
                _exit(op ? EXIT_SUCCESS : 2);
            }
            int status = 0;
            waitpid(pid, &status, 0);
            const bool accepted = WIFEXITED(status) && WEXITSTATUS(status) == EXIT_SUCCESS;
            if (accepted != (missing == 0)) {
                std::printf("%d values too few, faces of %d types: %s\n", missing, two_types ? 2 : 1, accepted ? "accepted" : "refused");
                return EXIT_FAILURE;
            }
        }
    }
    return EXIT_SUCCESS;
}

int main(int argc, char *argv[]) {
    if (test_number_of_values(argc, argv) != EXIT_SUCCESS) return EXIT_FAILURE;
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_tri3_follower_pressure);
    SFEM_RUN_TEST(test_quad4_follower_pressure);
    SFEM_RUN_TEST(test_shared_first_sideset);
    SFEM_RUN_TEST(test_refined_mesh);
    SFEM_RUN_TEST(test_faces_of_two_types);
#ifdef SFEM_ENABLE_RYAML
    SFEM_RUN_TEST(test_tri3_yaml_follower_pressure);
    SFEM_RUN_TEST(test_quad4_yaml_follower_pressure);
    SFEM_RUN_TEST(test_neumann_yaml_profile);
#endif
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
