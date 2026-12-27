#include "sfem_test.hpp"

#include "sfem_API.hpp"
#include "sfem_InertiaPotential.hpp"
#include "sfem_Function.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

namespace {

    real_t dot(const ptrdiff_t n, const real_t *const a, const real_t *const b) {
        real_t ret = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            ret += a[i] * b[i];
        }
        return ret;
    }

}  // namespace

int test_bdf2_inertia_potential_derivatives() {
    auto mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 1, 1, 1);
    auto space = sfem::FunctionSpace::create(mesh, 3);

    const ptrdiff_t ndofs = space->n_dofs();
    auto            mass  = sfem::create_host_buffer<real_t>(ndofs);
    auto            u_hat = sfem::create_host_buffer<real_t>(ndofs);
    auto            x     = sfem::create_host_buffer<real_t>(ndofs);
    auto            h     = sfem::create_host_buffer<real_t>(ndofs);
    auto            g     = sfem::create_host_buffer<real_t>(ndofs);
    auto            g_p   = sfem::create_host_buffer<real_t>(ndofs);
    auto            g_m   = sfem::create_host_buffer<real_t>(ndofs);
    auto            ah    = sfem::create_host_buffer<real_t>(ndofs);
    auto            x_p   = sfem::create_host_buffer<real_t>(ndofs);
    auto            x_m   = sfem::create_host_buffer<real_t>(ndofs);

    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        mass->data()[i]  = 1 + real_t(0.125) * ((i % 5) + 1);
        u_hat->data()[i] = real_t(0.01) * ((i % 7) - 3);
        x->data()[i]     = real_t(0.02) * ((i % 11) - 5);
        h->data()[i]     = real_t(0.005) * ((i % 13) - 6);
    }

    sfem::InertiaPotential op(space);
    op.set_alpha(7.25);
    op.set_mass(mass);
    op.set_u_hat(u_hat);
    SFEM_TEST_ASSERT(op.initialize() == SFEM_SUCCESS);

    real_t value = 0;
    SFEM_TEST_ASSERT(op.value(x->data(), &value) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(value > 0);

    SFEM_TEST_ASSERT(op.gradient(x->data(), g->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op.apply(x->data(), h->data(), ah->data()) == SFEM_SUCCESS);

    // The potential is quadratic: a central difference is exact with any step.
    const real_t eps = sfem::by_precision<real_t>(1e-6, 1);
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        x_p->data()[i] = x->data()[i] + eps * h->data()[i];
        x_m->data()[i] = x->data()[i] - eps * h->data()[i];
    }

    real_t v_p = 0;
    real_t v_m = 0;
    SFEM_TEST_ASSERT(op.value(x_p->data(), &v_p) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op.value(x_m->data(), &v_m) == SFEM_SUCCESS);
    const real_t fd_value = (v_p - v_m) / (2 * eps);
    const real_t gdoth    = dot(ndofs, g->data(), h->data());
    SFEM_TEST_ASSERT(std::abs(fd_value - gdoth) < sfem::test::tol(1e-8, 1e-6));

    SFEM_TEST_ASSERT(op.gradient(x_p->data(), g_p->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(op.gradient(x_m->data(), g_m->data()) == SFEM_SUCCESS);
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        const real_t fd_apply = (g_p->data()[i] - g_m->data()[i]) / (2 * eps);
        SFEM_TEST_ASSERT(std::abs(fd_apply - ah->data()[i]) < sfem::test::tol(1e-8, 3e-7));
    }

    return SFEM_TEST_SUCCESS;
}

namespace {

    /// A TET4 cube split at x = 0.5 into two blocks.
    std::shared_ptr<sfem::Mesh> two_blocks() {
        auto mesh   = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), 4, 3, 3, 0, 0, 0, 1, 1, 1);
        auto picked = mesh->select_elements([](const geom_t x, const geom_t, const geom_t) { return x < 0.5; });
        if (picked.size() != 1 || mesh->split_block(picked[0].second, "near") != SFEM_SUCCESS) return nullptr;
        return mesh;
    }

}  // namespace

/// A density per block: every tetrahedron gives a quarter of its own mass to each of its nodes. The
/// consistent mass has the same row sums, a block without density adds nothing, the coarser
/// space keeps the densities.
int test_density_per_block() {
    auto mesh = two_blocks();
    SFEM_TEST_ASSERT(mesh && mesh->n_blocks() == 2);
    auto            space = sfem::FunctionSpace::create(mesh, 3);
    const ptrdiff_t ndofs = space->n_dofs();
    auto            X     = mesh->points()->data();

    for (const real_t near : {real_t(1000), real_t(0)}) {
        const real_t        common = 10;
        std::vector<real_t> expected(ndofs, 0), diag(ndofs, 0), ones(ndofs, 1), rows(ndofs, 0);
        for (const auto &block : mesh->blocks()) {
            const real_t rho   = block->name() == "near" ? near : common;
            auto         elems = block->elements()->data();
            for (ptrdiff_t e = 0; e < block->n_elements(); ++e) {
                real_t A[3][3];
                for (int c = 0; c < 3; ++c) {
                    for (int d = 0; d < 3; ++d) A[d][c] = X[d][elems[c + 1][e]] - X[d][elems[0][e]];
                }
                const real_t volume = std::abs(A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1]) -
                                               A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0]) +
                                               A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0])) / 6;
                for (int a = 0; a < 4; ++a) {
                    for (int d = 0; d < 3; ++d) expected[elems[a][e] * 3 + d] += rho * volume / 4;
                }
            }
        }

        sfem::InertiaPotential lumped(space), consistent(space);
        for (auto *op : {&lumped, &consistent}) {
            op->set_density(common);
            op->set_density("near", near);
            op->set_consistent_mass(op == &consistent);
            SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
            op->set_alpha(3);
        }
        SFEM_TEST_ASSERT(lumped.hessian_diag(nullptr, diag.data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(consistent.apply(nullptr, ones.data(), rows.data()) == SFEM_SUCCESS);
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            SFEM_TEST_ASSERT(std::abs(diag[i] - 3 * expected[i]) <= 1e-6 * 3000);  // geom_t is single
            SFEM_TEST_ASSERT(std::abs(rows[i] - diag[i]) <= 1e-6 * 3000);
        }

        // The density for every block replaces those of single ones.
        sfem::InertiaPotential uniform(space), again(space);
        uniform.set_density(common);
        again.set_density("near", near);
        again.set_density(common);
        SFEM_TEST_ASSERT(uniform.initialize() == SFEM_SUCCESS && again.initialize() == SFEM_SUCCESS);
        for (ptrdiff_t i = 0; i < ndofs; ++i) SFEM_TEST_ASSERT(uniform.mass()->data()[i] == again.mass()->data()[i]);
    }

    // On the coarser space the body weighs the same: half the volume at each density.
    auto fine = sfem::FunctionSpace::create(
            smesh::to_semistructured(2, sfem::Mesh::create_hex8_checkerboard_cube(sfem::Communicator::self(), 2, 2, 2), true, false), 3);
    SFEM_TEST_ASSERT(fine->mesh()->n_blocks() == 2);
    sfem::InertiaPotential op(fine);
    op.set_density(10);
    op.set_density(fine->mesh()->block(1)->name(), 1000);
    SFEM_TEST_ASSERT(op.initialize() == SFEM_SUCCESS);
    auto coarse = std::dynamic_pointer_cast<sfem::InertiaPotential>(op.derefine(fine->derefine(1)));
    SFEM_TEST_ASSERT(coarse != nullptr);
    for (const auto &mass : {op.mass(), coarse->mass()}) {
        real_t total = 0;
        for (size_t i = 0; i < mass->size(); ++i) total += mass->data()[i];
        printf("  %zu dofs: mass %g\n", mass->size(), (double)(total / 3));
        SFEM_TEST_ASSERT(std::abs(total / 3 - 505) <= 1e-4 * 505);
    }
    return SFEM_TEST_SUCCESS;
}

#ifdef SFEM_ENABLE_CUDA
/// The device answers what the host answers.
///
/// Everything this operator does to a vector goes through
/// `sfem::blas<real_t>(es)`, and the one thing that cannot -- finding a row's
/// diagonal entry -- has a kernel of its own.  Neither is worth anything unless
/// the two sides agree, so this runs the same problem on both and compares.
int test_inertia_potential_device_matches_host() {
    auto mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 2);
    auto space = sfem::FunctionSpace::create(mesh, 3);

    const ptrdiff_t ndofs = space->n_dofs();
    auto            x     = sfem::create_host_buffer<real_t>(ndofs);
    auto            h     = sfem::create_host_buffer<real_t>(ndofs);
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        x->data()[i] = real_t(0.01) * ((i % 11) - 5);
        h->data()[i] = real_t(0.005) * ((i % 7) - 3);
    }

    sfem::InertiaPotential host_op(space, sfem::EXECUTION_SPACE_HOST);
    sfem::InertiaPotential device_op(space, sfem::EXECUTION_SPACE_DEVICE);
    host_op.set_density(2.5);
    device_op.set_density(2.5);
    SFEM_TEST_ASSERT(host_op.initialize() == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(device_op.initialize() == SFEM_SUCCESS);
    host_op.set_alpha(3.25);
    device_op.set_alpha(3.25);
    SFEM_TEST_ASSERT(device_op.execution_space() == sfem::EXECUTION_SPACE_DEVICE);

    auto d_x = smesh::to_device(x);
    auto d_h = smesh::to_device(h);

    // The 0-form, which is a weighted reduction on both sides.
    real_t host_value = 0, device_value = 0;
    SFEM_TEST_ASSERT(host_op.value(x->data(), &host_value) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(device_op.value(d_x->data(), &device_value) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(std::abs(host_value - device_value) <= sfem::test::tol(1e-10, 1e-6) * std::abs(host_value) + 1e-14);

    // The gradient and the action, compared component by component.
    auto host_g   = sfem::create_host_buffer<real_t>(ndofs);
    auto host_ah  = sfem::create_host_buffer<real_t>(ndofs);
    auto host_dia = sfem::create_host_buffer<real_t>(ndofs);
    SFEM_TEST_ASSERT(host_op.gradient(x->data(), host_g->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(host_op.apply(nullptr, h->data(), host_ah->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(host_op.hessian_diag(nullptr, host_dia->data()) == SFEM_SUCCESS);

    auto d_g   = sfem::create_buffer<real_t>(ndofs, sfem::EXECUTION_SPACE_DEVICE);
    auto d_ah  = sfem::create_buffer<real_t>(ndofs, sfem::EXECUTION_SPACE_DEVICE);
    auto d_dia = sfem::create_buffer<real_t>(ndofs, sfem::EXECUTION_SPACE_DEVICE);
    SFEM_TEST_ASSERT(device_op.gradient(d_x->data(), d_g->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(device_op.apply(nullptr, d_h->data(), d_ah->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(device_op.hessian_diag(nullptr, d_dia->data()) == SFEM_SUCCESS);

    auto back_g   = smesh::to_host(d_g);
    auto back_ah  = smesh::to_host(d_ah);
    auto back_dia = smesh::to_host(d_dia);
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        SFEM_TEST_ASSERT(std::abs(host_g->data()[i] - back_g->data()[i]) <= sfem::test::tol(1e-12, 3e-7));
        SFEM_TEST_ASSERT(std::abs(host_ah->data()[i] - back_ah->data()[i]) <= sfem::test::tol(1e-12, 3e-7));
        SFEM_TEST_ASSERT(std::abs(host_dia->data()[i] - back_dia->data()[i]) <= sfem::test::tol(1e-12, 3e-7));
    }

    // And the line-search 0-form, which is the reduction once per step.
    const real_t        steps[] = {real_t(0), real_t(-0.5), real_t(0.25)};
    std::vector<real_t> host_steps(3, 0), device_steps(3, 0);
    SFEM_TEST_ASSERT(host_op.value_steps(x->data(), h->data(), 3, steps, host_steps.data()) ==
                     SFEM_SUCCESS);
    SFEM_TEST_ASSERT(device_op.value_steps(d_x->data(), d_h->data(), 3, steps, device_steps.data()) ==
                     SFEM_SUCCESS);
    for (int s = 0; s < 3; ++s) {
        SFEM_TEST_ASSERT(std::abs(host_steps[s] - device_steps[s]) <=
                         sfem::test::tol(1e-10, 1e-6) * std::abs(host_steps[s]) + 1e-14);
    }
    // The two sparse assemblies, which are the only part of this operator that
    // is not a vector operation and so the only part with a kernel of its own.
    // A pattern with exactly one entry per row -- its diagonal -- exercises the
    // kernel without needing a real sparsity graph, and the answer is one the
    // test can state outright.
    {
        const int       bs      = space->block_size();
        const ptrdiff_t n_nodes = ndofs / bs;

        auto rowptr = sfem::create_host_buffer<count_t>(ndofs + 1);
        auto colidx = sfem::create_host_buffer<idx_t>(ndofs);
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            rowptr->data()[i] = (count_t)i;
            colidx->data()[i] = (idx_t)i;
        }
        rowptr->data()[ndofs] = (count_t)ndofs;

        auto host_crs = sfem::create_host_buffer<real_t>(ndofs);
        SFEM_TEST_ASSERT(host_op.hessian_crs(nullptr, rowptr->data(), colidx->data(), host_crs->data()) ==
                         SFEM_SUCCESS);

        auto d_rowptr = smesh::to_device(rowptr);
        auto d_colidx = smesh::to_device(colidx);
        auto d_crs    = sfem::create_buffer<real_t>(ndofs, sfem::EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(device_op.hessian_crs(
                                 nullptr, d_rowptr->data(), d_colidx->data(), d_crs->data()) ==
                         SFEM_SUCCESS);
        auto back_crs = smesh::to_host(d_crs);
        SFEM_TEST_ASSERT(host_crs->data()[0] != real_t(0));
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            SFEM_TEST_ASSERT(std::abs(host_crs->data()[i] - back_crs->data()[i]) <= sfem::test::tol(1e-12, 3e-7));
        }

        auto brow = sfem::create_host_buffer<count_t>(n_nodes + 1);
        auto bcol = sfem::create_host_buffer<idx_t>(n_nodes);
        for (ptrdiff_t node = 0; node < n_nodes; ++node) {
            brow->data()[node] = (count_t)node;
            bcol->data()[node] = (idx_t)node;
        }
        brow->data()[n_nodes] = (count_t)n_nodes;

        auto host_bsr = sfem::create_host_buffer<real_t>(n_nodes * bs * bs);
        SFEM_TEST_ASSERT(host_op.hessian_bsr(nullptr, brow->data(), bcol->data(), host_bsr->data()) ==
                         SFEM_SUCCESS);

        auto d_brow = smesh::to_device(brow);
        auto d_bcol = smesh::to_device(bcol);
        auto d_bsr  = sfem::create_buffer<real_t>(n_nodes * bs * bs, sfem::EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(device_op.hessian_bsr(
                                 nullptr, d_brow->data(), d_bcol->data(), d_bsr->data()) ==
                         SFEM_SUCCESS);
        auto back_bsr = smesh::to_host(d_bsr);
        SFEM_TEST_ASSERT(host_bsr->data()[0] != real_t(0));
        for (ptrdiff_t k = 0; k < n_nodes * bs * bs; ++k) {
            SFEM_TEST_ASSERT(std::abs(host_bsr->data()[k] - back_bsr->data()[k]) <= sfem::test::tol(1e-12, 3e-7));
        }
    }

    // The block-diagonal symmetric format, which is the third kernel.
    {
        const int       bs      = space->block_size();
        const ptrdiff_t n_nodes = ndofs / bs;
        const int       packed  = bs * (bs + 1) / 2;

        auto host_sym = sfem::create_host_buffer<real_t>(n_nodes * packed);
        SFEM_TEST_ASSERT(host_op.hessian_block_diag_sym(nullptr, host_sym->data()) == SFEM_SUCCESS);

        auto d_sym = sfem::create_buffer<real_t>(n_nodes * packed, sfem::EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(device_op.hessian_block_diag_sym(nullptr, d_sym->data()) == SFEM_SUCCESS);
        auto back_sym = smesh::to_host(d_sym);

        SFEM_TEST_ASSERT(host_sym->data()[0] != real_t(0));
        for (ptrdiff_t k = 0; k < n_nodes * packed; ++k) {
            SFEM_TEST_ASSERT(std::abs(host_sym->data()[k] - back_sym->data()[k]) <= sfem::test::tol(1e-12, 3e-7));
        }
    }

    return SFEM_TEST_SUCCESS;
}
#endif  // SFEM_ENABLE_CUDA

/// The stepped 0-form must be the 0-form at the stepped point.
///
/// It is now computed as a quadratic in the step -- `A + s B + s^2 C` from
/// three weighted dots taken once -- rather than by re-forming `x + s h` and
/// reducing per step, so a twelve-point line search costs what one point costs.
/// That is only worth having if it is exact, and this is where that is held:
/// the device test beside it compares host against device and would agree with
/// itself if the formula were wrong in both.
///
/// The steps deliberately include zero, a negative, and a magnitude past one,
/// because a dropped quadratic term is invisible at small `s`.
int test_inertia_potential_steps_match_the_stepped_value() {
    auto mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 1, 1, 1);
    auto space = sfem::FunctionSpace::create(mesh, 3);

    const ptrdiff_t ndofs = space->n_dofs();
    auto            mass  = sfem::create_host_buffer<real_t>(ndofs);
    auto            u_hat = sfem::create_host_buffer<real_t>(ndofs);
    auto            x     = sfem::create_host_buffer<real_t>(ndofs);
    auto            h     = sfem::create_host_buffer<real_t>(ndofs);
    auto            point = sfem::create_host_buffer<real_t>(ndofs);

    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        mass->data()[i]  = 1 + real_t(0.125) * ((i % 5) + 1);
        u_hat->data()[i] = real_t(0.01) * ((i % 7) - 3);
        x->data()[i]     = real_t(0.02) * ((i % 11) - 5);
        h->data()[i]     = real_t(0.005) * ((i % 13) - 6);
    }

    sfem::InertiaPotential op(space);
    op.set_alpha(7.25);
    op.set_mass(mass);
    op.set_u_hat(u_hat);
    SFEM_TEST_ASSERT(op.initialize() == SFEM_SUCCESS);

    const real_t        steps[] = {real_t(0), real_t(-0.5), real_t(0.25), real_t(-2), real_t(3)};
    const int           nsteps  = 5;
    std::vector<real_t> stepped(nsteps, 0);
    SFEM_TEST_ASSERT(op.value_steps(x->data(), h->data(), nsteps, steps, stepped.data()) ==
                     SFEM_SUCCESS);

    for (int s = 0; s < nsteps; ++s) {
        for (ptrdiff_t i = 0; i < ndofs; ++i) {
            point->data()[i] = x->data()[i] + steps[s] * h->data()[i];
        }
        real_t direct = 0;
        SFEM_TEST_ASSERT(op.value(point->data(), &direct) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(std::abs(stepped[s] - direct) <= sfem::test::tol(1e-12, 4e-7) * (1 + std::abs(direct)));
    }

    // And it accumulates rather than assigns, as every 0-form here does.
    std::vector<real_t> twice(stepped);
    SFEM_TEST_ASSERT(op.value_steps(x->data(), h->data(), nsteps, steps, twice.data()) ==
                     SFEM_SUCCESS);
    for (int s = 0; s < nsteps; ++s) {
        SFEM_TEST_ASSERT(std::abs(twice[s] - 2 * stepped[s]) <= 1e-12 * (1 + std::abs(stepped[s])));
    }
    return SFEM_TEST_SUCCESS;
}

/// The consistent mass in the same potential: its value differentiates to its gradient, its
/// steps are its value, its assembled matrix is its action, and its rows sum to the lumped
/// inertia's diagonal -- the lumped mass is the row-summed consistent one on HEX8.
int test_consistent_inertia_potential() {
    auto mesh  = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 3, 2, 2, 0, 0, 0, 1, real_t(0.7), real_t(0.5));
    auto space = sfem::FunctionSpace::create(mesh, 3);

    const ptrdiff_t ndofs = space->n_dofs();
    const real_t    alpha = real_t(7.25), density = real_t(2);
    auto            u_hat = sfem::create_host_buffer<real_t>(ndofs);
    std::vector<real_t> x(ndofs), h(ndofs);
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        u_hat->data()[i] = real_t(0.01) * ((i % 7) - 3);
        x[i]             = real_t(0.02) * ((i % 11) - 5);
        h[i]             = real_t(0.005) * ((i % 13) - 6);
    }

    auto                    held = std::make_shared<sfem::InertiaPotential>(space);
    sfem::InertiaPotential &consistent = *held;
    sfem::InertiaPotential  lumped(space);
    for (auto *op : {&consistent, &lumped}) {
        op->set_density(density);
        op->set_alpha(alpha);
        op->set_u_hat(u_hat);
    }
    consistent.set_consistent_mass(true);
    SFEM_TEST_ASSERT(consistent.initialize() == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(lumped.initialize() == SFEM_SUCCESS);

    // The value is quadratic: a central difference is exact up to rounding.
    std::vector<real_t> g(ndofs, 0);
    SFEM_TEST_ASSERT(consistent.gradient(x.data(), g.data()) == SFEM_SUCCESS);
    const real_t eps = sfem::by_precision<real_t>(1e-3, 1), steps[] = {eps, -eps, real_t(0), real_t(2.5)};
    std::vector<real_t> stepped(4, 0);
    SFEM_TEST_ASSERT(consistent.value_steps(x.data(), h.data(), 4, steps, stepped.data()) == SFEM_SUCCESS);
    const real_t slope = dot(ndofs, g.data(), h.data());
    SFEM_TEST_ASSERT(std::abs((stepped[0] - stepped[1]) / (2 * eps) - slope) <= sfem::test::tol(1e-8, 1e-5) * std::abs(slope));
    for (int s = 0; s < 4; ++s) {
        std::vector<real_t> point(ndofs);
        for (ptrdiff_t i = 0; i < ndofs; ++i) point[i] = x[i] + steps[s] * h[i];
        real_t direct = 0;
        SFEM_TEST_ASSERT(consistent.value(point.data(), &direct) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(std::abs(stepped[s] - direct) <= sfem::test::tol(1e-12, 3e-8) * (1 + std::abs(direct)));
    }

    // The matrix against the action, and the action of ones against the lumped diagonal.
    auto                f = sfem::Function::create(space);
    f->add_operator(held);
    auto                graph = space->element_node_graph();
    std::vector<real_t> values(graph->nnz() * 9, 0), kh(ndofs, 0), mh(ndofs, 0), ones(ndofs, 1), m1(ndofs, 0),
            diag(ndofs, 0);
    SFEM_TEST_ASSERT(consistent.hessian_bsr(nullptr, graph->rowptr()->data(), graph->colidx()->data(), values.data()) ==
                     SFEM_SUCCESS);
    SFEM_TEST_ASSERT(consistent.apply(nullptr, h.data(), mh.data()) == SFEM_SUCCESS);
    const count_t *rowptr = graph->rowptr()->data();
    const idx_t   *colidx = graph->colidx()->data();
    for (ptrdiff_t i = 0; i < ndofs / 3; ++i) {
        for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) kh[i * 3 + r] += values[(k * 3 + r) * 3 + c] * h[colidx[k] * 3 + c];
            }
        }
    }
    SFEM_TEST_ASSERT(consistent.apply(nullptr, ones.data(), m1.data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(lumped.hessian_diag(nullptr, diag.data()) == SFEM_SUCCESS);
    real_t worst = 0, mscale = 0, rows = 0, scale = 0;
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        worst  = std::max(worst, std::abs(kh[i] - mh[i]));
        mscale = std::max(mscale, std::abs(mh[i]));
        rows   = std::max(rows, std::abs(m1[i] - diag[i]));
        scale  = std::max(scale, std::abs(diag[i]));
    }
    printf("  matrix against action %.3g, row sums against the lumped diagonal %.3g\n", (double)(worst / mscale),
           (double)(rows / scale));
    SFEM_TEST_ASSERT(worst <= sfem::test::tol(1e-12, 6e-7) * mscale);
    SFEM_TEST_ASSERT(rows <= sfem::test::tol(1e-12, 4e-7) * scale);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_bdf2_inertia_potential_derivatives);
    SFEM_RUN_TEST(test_inertia_potential_steps_match_the_stepped_value);
    SFEM_RUN_TEST(test_consistent_inertia_potential);
    SFEM_RUN_TEST(test_density_per_block);
#ifdef SFEM_ENABLE_CUDA
    SFEM_RUN_TEST(test_inertia_potential_device_matches_host);
#endif
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
