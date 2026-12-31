// NewtonSolver: one step for a linear problem, quadratic convergence for a nonlinear one, and
// stopping as soon as it knows it is failing.

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <unistd.h>

#include "sfem_API.hpp"
#include "sfem_Checkpoint.hpp"
#include "sfem_NewtonSolver.hpp"
#include "sfem_UnconstrainedStep.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_elasticity_test_problem.hpp"
#include "sfem_test.hpp"

// A linear problem with an exact inner solve converges in one iteration, whose CG run is the
// one a direct CG solve of the same system makes.
int test_linear_one_iteration() {
    // Both CG runs on one thread: their dot products then sum in the same order (with threads a
    // run could take one iteration more than the other at rtol 1e-12).
    sfem::test::SerialScope serial;
    auto p = sfem::test::make_cube_problem("LinearElasticity", 4, real_t(0.1));

    sfem::LinearSolverOptions linear;
    linear.rtol = 1e-12;
    auto step   = sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST, linear);

    sfem::NewtonOptions options;
    options.rtol = 1e-10;
    sfem::NewtonSolver newton(p.f, step, options);

    auto x0     = sfem::create_host_buffer<real_t>(p.fs->n_dofs());
    std::copy(p.x->data(), p.x->data() + p.fs->n_dofs(), x0->data());

    auto report = newton.solve(sfem::StepContext(), p.x->data());
    SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::CONVERGED);
    SFEM_TEST_ASSERT(report.iterations == 1);

    // The same CG on the same system.
    const ptrdiff_t n   = p.fs->n_dofs();
    auto            op  = sfem::hessian_bsr(p.f, x0, sfem::EXECUTION_SPACE_HOST);
    auto            rhs = sfem::create_host_buffer<real_t>(n);
    auto            dx  = sfem::create_host_buffer<real_t>(n);
    auto            dg  = sfem::create_host_buffer<real_t>(n / 3 * 6);
    auto            fix = sfem::create_host_buffer<mask_t>(mask_count(n));
    p.f->gradient(x0->data(), rhs->data());
    p.f->set_value_to_constrained_dofs(0, rhs->data());
    for (ptrdiff_t i = 0; i < n; ++i) rhs->data()[i] = -rhs->data()[i];
    auto tangent = sfem::BSRTangent::create(p.f, sfem::EXECUTION_SPACE_HOST);
    tangent->assemble(x0->data());
    tangent->block_diagonal_sym(dg->data());
    p.f->constraints_mask(fix->data());
    auto blocks = sfem::create_shiftable_block_sym_jacobi(3, dg, fix, sfem::ExecutionContext(sfem::EXECUTION_SPACE_HOST));
    blocks->set_relaxation_parameter(1);
    blocks->set_diag(dg);
    auto cg     = sfem::create_cg<real_t>(op, sfem::EXECUTION_SPACE_HOST);
    cg->verbose = false;
    cg->set_rtol(1e-12);
    cg->set_atol(linear.atol);
    cg->set_max_it(linear.max_it);
    cg->set_preconditioner_op(blocks);
    SFEM_TEST_ASSERT(cg->apply(rhs->data(), dx->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(cg->iterations() == report.linear_iterations);

    for (ptrdiff_t i = 0; i < n; ++i) {
        SFEM_TEST_ASSERT(std::abs(x0->data()[i] + dx->data()[i] - p.x->data()[i]) < 1e-14);
    }
    return SFEM_TEST_SUCCESS;
}

// A tolerance below the rounding of the residual: the full steps leave the energy as it is, which the line search
// accepts, and the residual no longer falls. That is the solution as far as it can be computed, not a failure.
int test_stops_at_the_resolution() {
    auto                      p = sfem::test::make_cube_problem("NeoHookeanOgden", 4, real_t(0.3));
    sfem::LinearSolverOptions linear;
    linear.rtol = real_t(1e-3);
    sfem::NewtonOptions options;
    options.atol = 0;
    options.rtol = 0;
    sfem::NewtonSolver newton(p.f, sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST, linear), options);
    const auto         report = newton.solve(sfem::StepContext(), p.x->data());
    printf("  %s after %d iterations, |r| / |r_0| = %.1e\n",
           sfem::to_string(report.status),
           report.iterations,
           double(report.final_measure / report.reference));
    SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::CONVERGED_AT_RESOLUTION);
    SFEM_TEST_ASSERT(report.iterations <= 25);
    SFEM_TEST_ASSERT(report.final_measure < sfem::test::tol(1e-13, 1e-5) * report.reference);
    return SFEM_TEST_SUCCESS;
}

// In other units the same iterates: a merit small in itself is not below its rounding. At these stretches the line search
// has steps to shorten.
int test_independent_of_the_units() {
    const real_t small = std::ldexp(real_t(1), sizeof(real_t) == 4 ? -30 : -70);
    for (const real_t stretch : {real_t(1), real_t(1.5), real_t(5)}) {
        int iterations[2];
        for (const int k : {0, 1}) {
            auto p = sfem::test::make_cube_problem(
                    "NeoHookeanOgden", 3, stretch, sfem::EXECUTION_SPACE_HOST, false, k ? small : real_t(1));
            sfem::LinearSolverOptions linear;
            linear.rtol = real_t(1e-3);
            linear.atol = 0;
            sfem::NewtonOptions options;
            options.atol = 0;
            options.rtol = sfem::by_precision<real_t>(1e-8, 1e-4);
            sfem::NewtonSolver newton(p.f, sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST, linear), options);
            const auto         report = newton.solve(sfem::StepContext(), p.x->data());
            iterations[k]             = report.iterations;
            printf("  stretch %g, mu %.1e: %s after %d iterations, |r| / |r_0| = %.1e\n",
                   (double)stretch,
                   k ? (double)small : 1.,
                   sfem::to_string(report.status),
                   report.iterations,
                   double(report.final_measure / report.reference));
            SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::CONVERGED);
        }
        // Sums in another order can cost one or two.
        SFEM_TEST_ASSERT(std::abs(iterations[0] - iterations[1]) <= 2);
    }
    return SFEM_TEST_SUCCESS;
}

// With exact inner solves, Newton's residual contracts quadratically near the solution. Judged on
// the residual merit: at rtol 1e-12 the decrease of the energy falls below the energy's rounding.
int test_neohookean_quadratic() {
    auto p = sfem::test::make_cube_problem("NeoHookeanOgden", 4, real_t(0.3));

    sfem::LinearSolverOptions linear;
    linear.rtol = sfem::by_precision<real_t>(1e-12, 1e-6);
    auto step   = sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST, linear);

    sfem::NewtonOptions options;
    options.rtol  = sfem::by_precision<real_t>(1e-12, 1e-5);
    options.merit = "residual";
    sfem::NewtonSolver newton(p.f, step, options);
    std::vector<real_t> r;
    newton.add_monitor([&r](const sfem::NewtonIteration &it) { r.push_back(it.measure.value); });

    auto report = newton.solve(sfem::StepContext(), p.x->data());
    printf("  %s after %d iterations\n", sfem::to_string(report.status), report.iterations);
    SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::CONVERGED);
    SFEM_TEST_ASSERT(report.iterations <= 8);

    for (size_t k = 0; k + 1 < r.size(); ++k) {
        printf("  |r_%zu| / |r_0| = %.3e\n", k + 1, double(r[k + 1] / r[0]));
    }
    // Once the iterate is close (|r| below 1e-2 |r_0|), each step at least squares the error.
    int quadratic_steps = 0;
    for (size_t k = 1; k + 1 < r.size(); ++k) {
        const real_t e = r[k] / r[0], next = r[k + 1] / r[0];
        if (e < sfem::by_precision<real_t>(1e-2, 3e-2) && next > sfem::by_precision<real_t>(1e-13, 1e-6)) {
            SFEM_TEST_ASSERT(next <= 10 * e * e);
            quadratic_steps++;
        }
    }
    SFEM_TEST_ASSERT(quadratic_steps >= 1);
    return SFEM_TEST_SUCCESS;
}

// Block Jacobi reaches the solution scalar Jacobi reaches, from the BSR tangent's blocks and from
// those the operators assemble. The linear iterations are printed, not judged: on a uniform box the
// couplings within a node are small.
int test_block_jacobi() {
    struct {
        const char *material;
        const char *format;
    } const cases[] = {{"NeoHookeanOgden", sfem::op_type::BSR},
                       {"NeoHookeanOgden", sfem::op_type::MATRIX_FREE},
                       {"LinearElasticity", sfem::op_type::BSR},
                       {"LinearElasticity", sfem::op_type::MATRIX_FREE}};
    for (auto &c : cases) {
        std::vector<real_t> reference;
        for (const char *preconditioner : {"jacobi", "block_jacobi"}) {
            const bool block = std::string(preconditioner) == "block_jacobi";
            auto       p     = sfem::test::make_cube_problem(c.material, 4, real_t(0.2));

            sfem::LinearSolverOptions linear;
            linear.rtol           = sfem::by_precision<real_t>(1e-12, 1e-6);
            // Left out for the blocks: they are the default for 3 dofs per node.
            if (!block) linear.preconditioner = preconditioner;
            // The reference is the tangent every material assembles.
            linear.format = block ? c.format : sfem::op_type::BSR;
            auto step     = sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST, linear);
            SFEM_TEST_ASSERT(step != nullptr);
            SFEM_TEST_ASSERT(step->options().preconditioner == preconditioner);

            sfem::NewtonOptions options;
            options.rtol  = sfem::by_precision<real_t>(1e-10, 1e-5);
            options.merit = "residual";
            auto report   = sfem::NewtonSolver(p.f, step, options).solve(sfem::StepContext(), p.x->data());
            printf("  %s %s %s: %d iterations, %d linear\n",
                   c.material, linear.format.c_str(), preconditioner, report.iterations, (int)report.linear_iterations);
            SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::CONVERGED);
            const ptrdiff_t n = p.fs->n_dofs();
            if (!block) {
                reference.assign(p.x->data(), p.x->data() + n);
                continue;
            }
            for (ptrdiff_t i = 0; i < n; ++i) SFEM_TEST_ASSERT(std::abs(p.x->data()[i] - reference[i]) < sfem::test::tol(1e-9, 5e-6));
        }
    }
    return SFEM_TEST_SUCCESS;
}

// Algebraic multigrid reaches the solution block Jacobi reaches, in a fraction of the iterations and with the levels
// of the first linearisation.
int test_amg() {
    std::vector<sfem::ExecutionSpace> spaces = {sfem::EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(sfem::EXECUTION_SPACE_DEVICE);
#endif
    for (const auto es : spaces) {
        for (const char *format : {sfem::op_type::BSR, sfem::op_type::MATRIX_FREE, sfem::op_type::INEXACT}) {
            sfem::SharedBuffer<real_t> reference;
            ptrdiff_t                  linear_iterations = 0;
            for (const char *preconditioner : {"block_jacobi", "amg"}) {
                auto                      p = sfem::test::make_cube_problem("NeoHookeanOgden", 12, real_t(0.3), es);
                sfem::LinearSolverOptions linear;
                linear.format         = format;
                linear.preconditioner = preconditioner;
                linear.rtol           = sfem::by_precision<real_t>(1e-8, 1e-5);
                auto step             = sfem::UnconstrainedStep::create(p.f, es, linear);
                SFEM_TEST_ASSERT(step != nullptr);
                sfem::NewtonOptions options;
                options.rtol      = sfem::by_precision<real_t>(1e-10, 1e-5);
                options.merit     = "residual";
                sfem::NewtonSolver newton(p.f, step, options);
                // From rest: Newton carries the increment of the boundary.
                sfem::blas<real_t>(es)->zeros(p.fs->n_dofs(), p.x->data());
                const auto report = newton.solve(sfem::StepContext(), p.x->data());
                printf("  %s %s %s: %s after %d iterations, %d linear, levels built %d times\n",
                       es == sfem::EXECUTION_SPACE_DEVICE ? "device" : "host",
                       format,
                       preconditioner,
                       sfem::to_string(report.status),
                       report.iterations,
                       (int)report.linear_iterations,
                       step->amg_setups());
                SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::CONVERGED);
                const auto x = es == sfem::EXECUTION_SPACE_DEVICE ? smesh::to_host(p.x) : p.x;
                if (!reference) {
                    SFEM_TEST_ASSERT(step->amg_setups() == 0);
                    reference         = x;
                    linear_iterations = report.linear_iterations;
                    continue;
                }
                SFEM_TEST_ASSERT(report.iterations >= 3);
                SFEM_TEST_ASSERT(step->amg_setups() == 1);
                SFEM_TEST_ASSERT(3 * report.linear_iterations < linear_iterations);
                for (ptrdiff_t i = 0; i < p.fs->n_dofs(); ++i) {
                    SFEM_TEST_ASSERT(std::abs(x->data()[i] - reference->data()[i]) < sfem::test::tol(1e-8, 1e-5));
                }
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// After a solve that met negative curvature the default preconditioner takes over, until a solve meets none.
int test_amg_on_indefinite_tangent() {
    auto                      p = sfem::test::make_cube_problem("NeoHookeanOgden", 12, real_t(0));
    const ptrdiff_t           n = p.fs->n_dofs();
    sfem::LinearSolverOptions linear;
    linear.preconditioner = "amg";
    linear.rtol           = sfem::by_precision<real_t>(1e-6, 1e-4);
    linear.max_it         = 1000;
    auto step             = sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST, linear);
    SFEM_TEST_ASSERT(step != nullptr);

    auto rest = sfem::create_host_buffer<real_t>(n), pressed = sfem::create_host_buffer<real_t>(n);
    auto r = sfem::create_host_buffer<real_t>(n), dx = sfem::create_host_buffer<real_t>(n);
    // To a third of its length: free to buckle.
    for (ptrdiff_t i = 0; i < n / 3; ++i) pressed->data()[i * 3] = real_t(-2. / 3) * p.fs->points()->data()[0][i];
    for (ptrdiff_t i = 0; i < n; ++i) r->data()[i] = 1 + std::sin(real_t(0.01) * i) / 2;
    p.f->apply_zero_constraints(r->data());

    struct {
        const real_t *x;
        bool          negative_curvature;
        int           setups;
    } const solves[] = {{rest->data(), false, 1},
                        {pressed->data(), true, 1},   // the levels of the state at rest
                        {pressed->data(), true, 1},   // the default preconditioner
                        {rest->data(), false, 1},     // still
                        {rest->data(), false, 2},
                        {rest->data(), false, 2}};
    for (const auto &solve : solves) {
        std::fill(dx->data(), dx->data() + n, real_t(0));
        SFEM_TEST_ASSERT(step->linearize(solve.x, r->data()) == SFEM_SUCCESS);
        const int status = step->solve(solve.x, r->data(), dx->data());
        printf("  %s: %d iterations, negative curvature %d, levels built %d times\n",
               solve.x == rest->data() ? "at rest" : "pressed",
               step->iterations(),
               step->met_negative_curvature(),
               step->amg_setups());
        SFEM_TEST_ASSERT(solve.negative_curvature || status == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(step->met_negative_curvature() == solve.negative_curvature);
        SFEM_TEST_ASSERT(step->amg_setups() == solve.setups);
    }
    return SFEM_TEST_SUCCESS;
}

// The solve repeated on the projected tangent, which has no negative curvature, takes the levels again.
int test_amg_on_projected_tangent() {
    auto                      p = sfem::test::make_cube_problem("NeoHookeanOgden", 12, real_t(0));
    const ptrdiff_t           n = p.fs->n_dofs();
    sfem::LinearSolverOptions linear;
    linear.preconditioner = "amg";
    linear.rtol           = sfem::by_precision<real_t>(1e-6, 1e-4);
    linear.max_it         = 1000;
    auto step             = sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST, linear);
    SFEM_TEST_ASSERT(step != nullptr);

    auto pressed = sfem::create_host_buffer<real_t>(n), r = sfem::create_host_buffer<real_t>(n),
         dx = sfem::create_host_buffer<real_t>(n);
    for (ptrdiff_t i = 0; i < n / 3; ++i) pressed->data()[i * 3] = real_t(-2. / 3) * p.fs->points()->data()[0][i];
    for (ptrdiff_t i = 0; i < n; ++i) r->data()[i] = 1 + std::sin(real_t(0.01) * i) / 2;
    p.f->apply_zero_constraints(r->data());
    for (const bool projected : {false, true}) {
        step->set_tangent_projection(projected);
        std::fill(dx->data(), dx->data() + n, real_t(0));
        SFEM_TEST_ASSERT(step->linearize(pressed->data(), r->data()) == SFEM_SUCCESS);
        const int status = step->solve(pressed->data(), r->data(), dx->data());
        printf("  %s: %d iterations, negative curvature %d, levels built %d times\n",
               projected ? "projected" : "exact",
               step->iterations(),
               step->met_negative_curvature(),
               step->amg_setups());
        SFEM_TEST_ASSERT(step->met_negative_curvature() == !projected);
        SFEM_TEST_ASSERT(step->amg_setups() == (projected ? 2 : 1));
        SFEM_TEST_ASSERT(!projected || (status == SFEM_SUCCESS && step->iterations() < 60));
    }
    return SFEM_TEST_SUCCESS;
}

// The levels are built anew where they no longer serve: for other constrained dofs, for a tangent they are far from
// once that has cost as much as a set-up, and after a checkpoint, as a restarted run does.
int test_amg_levels_built_anew() {
    auto                      p = sfem::test::make_cube_problem("LinearElasticity", 12, real_t(0.1));
    const ptrdiff_t           n = p.fs->n_dofs();
    sfem::LinearSolverOptions linear;
    linear.preconditioner = "amg";
    linear.rtol           = sfem::by_precision<real_t>(1e-8, 1e-5);
    auto step             = sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST, linear);
    SFEM_TEST_ASSERT(step != nullptr);

    auto       r = sfem::create_host_buffer<real_t>(n), dx = sfem::create_host_buffer<real_t>(n);
    const auto iterations = [&]() {
        std::fill(r->data(), r->data() + n, real_t(0));
        p.f->gradient(p.x->data(), r->data());
        std::fill(dx->data(), dx->data() + n, real_t(0));
        if (step->linearize(p.x->data(), r->data()) != SFEM_SUCCESS) return -1;
        if (step->solve(p.x->data(), r->data(), dx->data()) != SFEM_SUCCESS) return -1;
        return step->iterations();
    };

    const int first = iterations();
    SFEM_TEST_ASSERT(first > 0 && first < 30);
    SFEM_TEST_ASSERT(iterations() == first);
    SFEM_TEST_ASSERT(step->amg_setups() == 1);

    // Less compressible of a sudden: the old levels are poorer ones for it.
    for (const auto &block : p.mesh->blocks()) p.op->set_value_in_block(block->name(), "lmbda", 20);
    int old_levels = 0, solves = 0;
    while (step->amg_setups() == 1 && ++solves < 20) {
        old_levels = std::max(old_levels, iterations());
        SFEM_TEST_ASSERT(old_levels > first);
    }
    const int new_levels = step->iterations();
    printf("  %d iterations, %d with the levels of another material, %d with its own after %d solves\n",
           first, old_levels, new_levels, solves - 1);
    SFEM_TEST_ASSERT(step->amg_setups() == 2);
    SFEM_TEST_ASSERT(new_levels < old_levels);

    auto top = sfem::Sideset::create_from_selector(
            p.mesh, [](const geom_t, const geom_t, const geom_t z) -> bool { return std::abs(z - 1) < 1e-8; });
    p.f->add_constraint(sfem::DirichletConditions::create(p.fs, {{.sidesets = {top}, .value = 0, .component = 2}}));
    SFEM_TEST_ASSERT(iterations() > 0);
    SFEM_TEST_ASSERT(step->amg_setups() == 3);
    SFEM_TEST_ASSERT(iterations() > 0);
    SFEM_TEST_ASSERT(step->amg_setups() == 3);

    const auto              folder = std::filesystem::temp_directory_path() / ("sfem_amg_levels_" + std::to_string(getpid()));
    sfem::CheckpointOptions options;
    options.path = smesh::Path(folder.string());
    SFEM_TEST_ASSERT(step->write_state(*sfem::Checkpoint::create(sfem::Communicator::world(), options, 1, 0)) == SFEM_SUCCESS);
    std::filesystem::remove_all(folder);
    SFEM_TEST_ASSERT(iterations() > 0);
    SFEM_TEST_ASSERT(step->amg_setups() == 4);
    return SFEM_TEST_SUCCESS;
}

// The finest level applies the stored tangent, which moves on while the levels stay. Where it leaves the bounds of the
// smoothers CG converges no more: the solve is given up soon, and done with new levels.
int test_amg_tangent_out_of_bounds() {
    for (const auto space : {sfem::AMGCoarseSpace::SMOOTHED_MODES, sfem::AMGCoarseSpace::AFFINE}) {
        auto                      p = sfem::test::make_cube_problem("LinearElasticity", 12, real_t(0.1));
        const ptrdiff_t           n = p.fs->n_dofs();
        sfem::LinearSolverOptions linear;
        linear.preconditioner   = "amg";
        linear.format           = sfem::op_type::INEXACT;
        linear.amg.coarse_space = space;
        linear.rtol             = sfem::by_precision<real_t>(1e-6, 1e-4);
        linear.max_it           = 5000;
        auto step               = sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST, linear);
        SFEM_TEST_ASSERT(step != nullptr);
        auto r = sfem::create_host_buffer<real_t>(n), dx = sfem::create_host_buffer<real_t>(n),
             K_dx          = sfem::create_host_buffer<real_t>(n);
        int  iterations[2] = {0, 0};
        for (const int k : {0, 1}) {
            // Nearly incompressible of a sudden.
            if (k) {
                for (const auto &block : p.mesh->blocks()) p.op->set_value_in_block(block->name(), "lmbda", 200);
            }
            std::fill(r->data(), r->data() + n, real_t(0));
            std::fill(dx->data(), dx->data() + n, real_t(0));
            p.f->gradient(p.x->data(), r->data());
            SFEM_TEST_ASSERT(step->linearize(p.x->data(), r->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(step->solve(p.x->data(), r->data(), dx->data()) == SFEM_SUCCESS);
            iterations[k] = step->iterations();
            SFEM_TEST_ASSERT(step->amg_setups() == k + 1);
            // r + K dx, and what it was.
            std::copy(r->data(), r->data() + n, K_dx->data());
            SFEM_TEST_ASSERT(p.f->apply(p.x->data(), dx->data(), K_dx->data()) == SFEM_SUCCESS);
            p.f->apply_zero_constraints(K_dx->data());
            p.f->apply_zero_constraints(r->data());
            const auto   blas = sfem::blas<real_t>(sfem::EXECUTION_SPACE_HOST);
            const double left = blas->norm2(n, K_dx->data()) / blas->norm2(n, r->data());
            printf("  %s: %d iterations, levels built %d times, %.1e of the residual left\n",
                   space == sfem::AMGCoarseSpace::AFFINE ? "affine" : "smoothed modes",
                   iterations[k],
                   step->amg_setups(),
                   left);
            SFEM_TEST_ASSERT(left < sfem::test::tol(1e-4, 1e-2));
        }
        SFEM_TEST_ASSERT(iterations[1] < 200);
    }
    return SFEM_TEST_SUCCESS;
}

// The default preconditioner follows the problem: the blocks for 3 dofs per node wherever they can be
// had, the scalar diagonal for a scalar field or an operator that has nothing else.
int test_default_preconditioner() {
    struct {
        const char *op;
        int         block_size;
        const char *format;
        const char *expected;
    } const cases[] = {{"NeoHookeanOgden", 3, sfem::op_type::BSR, "block_jacobi"},
                       {"NeoHookeanOgden", 3, sfem::op_type::MATRIX_FREE, "block_jacobi"},
                       {"LinearKelvinVoigt", 3, sfem::op_type::BSR, "block_jacobi"},
                       {"LinearKelvinVoigt", 3, sfem::op_type::INEXACT, "jacobi"},
                       {"Laplace", 1, sfem::op_type::MATRIX_FREE, "jacobi"}};
    for (auto &c : cases) {
        auto mesh = sfem::Mesh::create_hex8_cube(sfem::Communicator::world(), 2, 2, 2);
        auto fs   = sfem::FunctionSpace::create(mesh, c.block_size);
        auto f    = sfem::Function::create(fs);
        auto op   = sfem::create_op(fs, c.op, sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        f->add_operator(op);
        sfem::LinearSolverOptions linear;
        linear.format = c.format;
        auto step     = sfem::UnconstrainedStep::create(f, sfem::EXECUTION_SPACE_HOST, linear);
        SFEM_TEST_ASSERT(step != nullptr);
        printf("  %s %s: %s\n", c.op, c.format, step->options().preconditioner.c_str());
        SFEM_TEST_ASSERT(step->options().preconditioner == c.expected);
    }
    return SFEM_TEST_SUCCESS;
}

/// LinearElasticity has the diagonal blocks of HEX8, TET4 and TET10 on the host and on the device: the
/// default is block Jacobi, and the blocks are those of the operator's own apply.
int test_linear_elasticity_blocks() {
    std::vector<sfem::ExecutionSpace> spaces = {sfem::EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(sfem::EXECUTION_SPACE_DEVICE);
#endif
    for (const auto es : spaces) {
        for (const auto element : {smesh::HEX8, smesh::TET4, smesh::TET10}) {
            const bool device = es == sfem::EXECUTION_SPACE_DEVICE;
            auto       comm   = sfem::Communicator::world();
            auto       mesh   = element == smesh::HEX8 ? sfem::Mesh::create_hex8_cube(comm, 2, 2, 2, 0, 0, 0, 1, 1.5, 2)
                                                       : sfem::Mesh::create_tet4_cube(comm, 2, 2, 2, 0, 0, 0, 1, 1.5, 2);
            if (element == smesh::TET10) mesh = smesh::promote_to(element, mesh);
            auto fs = sfem::FunctionSpace::create(mesh, 3);
            auto f  = sfem::Function::create(fs);
            auto op = sfem::create_op(fs, "LinearElasticity", es);
            SFEM_TEST_ASSERT(op != nullptr);
            SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
            for (const auto &block : mesh->blocks()) {
                op->set_value_in_block(block->name(), "mu", 1.3);
                op->set_value_in_block(block->name(), "lambda", 2.1);
            }
            f->add_operator(op);
            sfem::LinearSolverOptions linear;
            linear.format = sfem::op_type::MATRIX_FREE;
            auto step     = sfem::UnconstrainedStep::create(f, es, linear);
            SFEM_TEST_ASSERT(step != nullptr);
            SFEM_TEST_ASSERT(step->options().preconditioner == "block_jacobi");
            const ptrdiff_t n = fs->n_dofs();
            auto            x = sfem::create_buffer<real_t>(n, es);
            SFEM_TEST_ASSERT(step->linearize(x->data(), x->data()) == SFEM_SUCCESS);

            const auto to_host = [&](const sfem::SharedBuffer<real_t> &b) {
#ifdef SFEM_ENABLE_CUDA
                if (device) return smesh::to_host(b);
#endif
                return b;
            };
            const auto to_space = [&](const sfem::SharedBuffer<real_t> &b) {
#ifdef SFEM_ENABLE_CUDA
                if (device) return smesh::to_device(b);
#endif
                return b;
            };
            auto diag = sfem::create_buffer<real_t>(n / 3 * 6, es);
            SFEM_TEST_ASSERT(op->hessian_block_diag_sym(x->data(), diag->data()) == SFEM_SUCCESS);
            const auto blocks = to_host(diag);
            real_t     error = 0, size = 0;
            for (ptrdiff_t node = 0; node < n / 3; ++node) {
                for (int a = 0, k = 0; a < 3; ++a) {
                    auto unit                  = sfem::create_host_buffer<real_t>(n);
                    unit->data()[node * 3 + a] = 1;
                    const auto h               = to_space(unit);
                    auto       column          = sfem::create_buffer<real_t>(n, es);
                    SFEM_TEST_ASSERT(op->apply(x->data(), h->data(), column->data()) == SFEM_SUCCESS);
                    const auto c = to_host(column);
                    for (int b = a; b < 3; ++b, ++k) {
                        error = std::max(error, std::abs(blocks->data()[node * 6 + k] - c->data()[node * 3 + b]));
                        size  = std::max(size, std::abs(c->data()[node * 3 + b]));
                    }
                }
            }
            printf("  %s %s: %s, blocks to the apply's %.1e\n",
                   device ? "device" : "host",
                   smesh::type_to_string(element),
                   step->options().preconditioner.c_str(),
                   (double)(error / size));
            SFEM_TEST_ASSERT(error < 1e-5 * size);  // geom_t is single
        }
    }
    return SFEM_TEST_SUCCESS;
}

/// The operators join after the step was created: the default is theirs at the first linearisation.
int test_default_preconditioner_of_a_late_operator() {
    struct {
        const char *op;
        const char *expected;
    } const cases[] = {{"NeoHookeanOgden", "block_jacobi"}, {"LinearKelvinVoigt", "jacobi"}};
    for (auto &c : cases) {
        auto mesh = sfem::Mesh::create_hex8_cube(sfem::Communicator::world(), 2, 2, 2);
        auto fs   = sfem::FunctionSpace::create(mesh, 3);
        auto f    = sfem::Function::create(fs);
        sfem::LinearSolverOptions linear;
        linear.format = sfem::op_type::INEXACT;
        linear.type   = "bcgs";
        auto step     = sfem::UnconstrainedStep::create(f, sfem::EXECUTION_SPACE_HOST, linear);
        SFEM_TEST_ASSERT(step != nullptr);
        auto op = sfem::create_op(fs, c.op, sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        f->add_operator(op);
        auto x = sfem::create_host_buffer<real_t>(fs->n_dofs());
        SFEM_TEST_ASSERT(step->linearize(x->data(), x->data()) == SFEM_SUCCESS);
        printf("  %s: %s\n", c.op, step->options().preconditioner.c_str());
        SFEM_TEST_ASSERT(step->options().preconditioner == c.expected);
    }
    return SFEM_TEST_SUCCESS;
}

namespace {
    // A step whose measure and correction are scripted, to drive the solver into each way of
    // stopping.
    class ScriptedStep final : public sfem::LinearizedStep {
    public:
        explicit ScriptedStep(const ptrdiff_t ndofs) : ndofs_(ndofs) {}

        const char *name() const override { return "scripted"; }

        sfem::StepMeasure measure(const real_t *const, const real_t *const r) override {
            sfem::StepMeasure m;
            m.value = m.reference = measures.empty() ? 1 : measures[std::min(calls_++, measures.size() - 1)];
            if (measures.empty()) {
                real_t s = 0;
                for (ptrdiff_t i = 0; i < ndofs_; ++i) s += r[i] * r[i];
                m.value = m.reference = std::sqrt(s);
            }
            return m;
        }

        int linearize(const real_t *const, const real_t *const) override { return SFEM_SUCCESS; }

        int solve(const real_t *const, const real_t *const r, real_t *const dx) override {
            for (ptrdiff_t i = 0; i < ndofs_; ++i) dx[i] = direction * r[i];
            carried.push_back(carries_increment);
            negative_curvature = !projected && solves_ < indefinite.size() && indefinite[solves_];
            solves_ += !projected;
            return SFEM_SUCCESS;
        }

        void set_carries_increment(const bool on) override { carries_increment = on; }

        std::shared_ptr<sfem::Merit> merit() override { return own_merit; }

        int iterations() const override { return 0; }

        bool tangent_projection_supported() const override { return true; }
        void set_tangent_projection(const bool on) override { projected = on; }
        bool met_negative_curvature() const override { return negative_curvature; }

        std::vector<real_t>          measures;
        // Whether the tangent is indefinite in each solve on the tangent itself, in order.
        std::vector<int>             indefinite;
        bool                         negative_curvature{false};
        real_t                       direction{0};
        bool                         projected{false};
        bool                         carries_increment{false};
        // Whether each solve carried the increment, in order.
        std::vector<int>             carried;
        // Null: the function's merit.
        std::shared_ptr<sfem::Merit> own_merit;

    private:
        ptrdiff_t ndofs_;
        size_t    calls_{0};
        size_t    solves_{0};
    };

    // A merit whose values are scripted: `values` at each iterate Newton measures it at, `trials`
    // at each step the line search tries, in order (the last repeated); its slope -1 along every
    // direction.
    class ScriptedMerit final : public sfem::Merit {
    public:
        const char *name() const override { return "scripted"; }

        int evaluate(const real_t *const, const real_t *const, const int nsteps, const real_t *const, real_t *const out) override {
            for (int i = 0; i < nsteps; ++i) out[i] = trials[std::min(trial_++, trials.size() - 1)];
            return SFEM_SUCCESS;
        }

        real_t at(const real_t *const, const real_t *const) override { return values[std::min(value_++, values.size() - 1)]; }

        real_t slope(const real_t *const, const real_t *const, const real_t *const, const real_t) override { return -1; }

        bool batched() const override { return false; }

        std::vector<real_t> values, trials;

    private:
        size_t value_{0};
        size_t trial_{0};
    };

    // The energy with an error below its resolution that only the longer steps have, as rounding can.
    class RoundedMerit final : public sfem::Merit {
    public:
        explicit RoundedMerit(const std::shared_ptr<sfem::Function> &f) : energy_(sfem::create_energy_merit(f)) {}

        const char *name() const override { return "rounded"; }

        int evaluate(const real_t *const x, const real_t *const h, const int nsteps, const real_t *const steps, real_t *const out) override {
            const int ret = energy_->evaluate(x, h, nsteps, steps, out);
            for (int i = 0; i < nsteps; ++i) out[i] += steps[i] > real_t(0.02) ? 32 * std::numeric_limits<real_t>::epsilon() : 0;
            return ret;
        }

        real_t at(const real_t *const x, const real_t *const r) override { return energy_->at(x, r); }

        real_t slope(const real_t *const x, const real_t *const r, const real_t *const h, const real_t m0) override {
            return energy_->slope(x, r, h, m0);
        }

        bool residual_is_gradient() const override { return true; }
        bool batched() const override { return true; }

    private:
        std::shared_ptr<sfem::Merit> energy_;
    };

    // Newton's own step, judged by that energy.
    class RoundedStep final : public sfem::LinearizedStep {
    public:
        RoundedStep(const std::shared_ptr<sfem::Function> &f, const sfem::LinearSolverOptions &linear)
            : step_(sfem::UnconstrainedStep::create(f, sfem::EXECUTION_SPACE_HOST, linear)), merit_(std::make_shared<RoundedMerit>(f)) {}

        const char       *name() const override { return "rounded"; }
        sfem::StepMeasure measure(const real_t *const x, const real_t *const r) override { return step_->measure(x, r); }
        int               linearize(const real_t *const x, const real_t *const r) override { return step_->linearize(x, r); }
        int               solve(const real_t *const x, const real_t *const r, real_t *const dx) override { return step_->solve(x, r, dx); }
        void              set_carries_increment(const bool on) override { step_->set_carries_increment(on); }
        int               iterations() const override { return step_->iterations(); }

        std::shared_ptr<sfem::Merit> merit() override { return merit_; }

    private:
        std::shared_ptr<sfem::UnconstrainedStep> step_;
        std::shared_ptr<RoundedMerit>            merit_;
    };

    sfem::NonlinearReport run(sfem::test::CubeProblem &p, const std::shared_ptr<ScriptedStep> &step, sfem::NewtonOptions options) {
        sfem::NewtonSolver newton(p.f, step, options);
        return newton.solve(sfem::StepContext(), p.x->data());
    }
}  // namespace

int test_fails_fast() {
    auto p = sfem::test::make_cube_problem("NeoHookeanOgden", 2, real_t(0.1));
    const ptrdiff_t n = p.fs->n_dofs();

    // Along +r the residual grows: no decrease, stopped after one iteration.
    {
        auto step       = std::make_shared<ScriptedStep>(n);
        step->direction = 1;
        auto report     = run(p, step, sfem::NewtonOptions());
        SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::LINE_SEARCH_FAILED);
        SFEM_TEST_ASSERT(report.iterations == 1);
    }

    sfem::NewtonOptions no_search;
    no_search.line_search.enabled = false;

    // A measure that grows past the divergence factor.
    {
        auto step      = std::make_shared<ScriptedStep>(n);
        step->measures = {1, 10, 1e5};
        auto report    = run(p, step, no_search);
        SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::DIVERGED);
        SFEM_TEST_ASSERT(report.iterations == 2);
    }

    // A measure that cannot be evaluated.
    {
        auto step      = std::make_shared<ScriptedStep>(n);
        step->measures = {1, std::numeric_limits<real_t>::quiet_NaN()};
        auto report    = run(p, step, no_search);
        SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::NON_FINITE);
        SFEM_TEST_ASSERT(report.iterations == 1);
    }

    // Stopped by the cap, and said so.
    {
        auto step      = std::make_shared<ScriptedStep>(n);
        step->measures = {1};
        no_search.max_it = 3;
        auto report      = run(p, step, no_search);
        SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::MAX_IT);
        SFEM_TEST_ASSERT(report.iterations == 3);
        SFEM_TEST_ASSERT(!report.converged());
    }

    // A correction that is not finite.
    {
        auto step       = std::make_shared<ScriptedStep>(n);
        step->direction = std::numeric_limits<real_t>::quiet_NaN();
        auto report     = run(p, step, sfem::NewtonOptions());
        SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::STEP_FAILED);
    }
    return SFEM_TEST_SUCCESS;
}

namespace {
    // |r| on the free rows of the residual r(y), or of r(x) + K(x) h by a central difference of
    // the gradient along h (its error is O(eps^2) against the tangent's).
    real_t free_norm(sfem::test::CubeProblem &p, const std::vector<real_t> &y) {
        const ptrdiff_t     n = p.fs->n_dofs();
        std::vector<real_t> g(n, 0);
        p.f->update(y.data());
        p.f->gradient(y.data(), g.data());
        p.f->set_value_to_constrained_dofs(0, g.data());
        real_t s = 0;
        for (ptrdiff_t i = 0; i < n; ++i) s += g[i] * g[i];
        return std::sqrt(s);
    }

    real_t linearized_free_norm(sfem::test::CubeProblem &p, const std::vector<real_t> &x, const std::vector<real_t> &h) {
        const ptrdiff_t     n   = p.fs->n_dofs();
        const real_t        eps = 1e-5;
        std::vector<real_t> y(n), g0(n, 0), gp(n, 0), gm(n, 0);
        auto                gradient = [&](const real_t a, std::vector<real_t> &g) {
            for (ptrdiff_t i = 0; i < n; ++i) y[i] = x[i] + a * h[i];
            p.f->update(y.data());
            p.f->gradient(y.data(), g.data());
        };
        gradient(0, g0);
        gradient(eps, gp);
        gradient(-eps, gm);
        std::vector<real_t> r(n);
        for (ptrdiff_t i = 0; i < n; ++i) r[i] = g0[i] + (gp[i] - gm[i]) / (2 * eps);
        p.f->set_value_to_constrained_dofs(0, r.data());
        real_t s = 0;
        for (ptrdiff_t i = 0; i < n; ++i) s += r[i] * r[i];
        return std::sqrt(s);
    }
}  // namespace

// A step whose prescribed values move takes its tolerance and divergence test relative to the
// residual at the state with the boundary set (the start). When moving the boundary alone inverts
// the layer of elements next to it, the start's residual is not finite; its first-order value from
// the last state, r(x) + K(x) increment on the free rows, takes its place, and the step converges
// in one attempt. It used to fall back to the residual at x, the last converged state: zero here,
// which made every iterate of the step diverge.
int test_reference_of_a_moved_boundary() {
    for (const real_t stretch : {real_t(0.05), real_t(-0.3)}) {
        // 4^3 cells of width 0.25: the right face pushed by 0.3 passes the last layer's left face.
        auto            p = sfem::test::make_cube_problem("NeoHookeanOgden", 4, stretch);
        const ptrdiff_t n = p.fs->n_dofs();

        // From the undeformed state, its residual zero: the whole stretch is the increment.
        std::vector<real_t> x(n, 0), start(n, 0), increment(n, 0);
        p.f->apply_constraints(start.data());
        for (ptrdiff_t i = 0; i < n; ++i) increment[i] = start[i] - x[i];

        const real_t at_start  = free_norm(p, start);
        const real_t estimated = linearized_free_norm(p, x, increment);
        const bool   inverted  = stretch < 0;
        printf("  stretch %g: |r(start)| = %.6e, |r(x) + K(x) increment| = %.6e\n", double(stretch), double(at_start), double(estimated));
        SFEM_TEST_ASSERT(std::isfinite(at_start) != inverted);
        SFEM_TEST_ASSERT(std::isfinite(estimated) && estimated > 0);

        sfem::LinearSolverOptions linear;
        linear.rtol = 1e-6;
        auto step   = sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST, linear);
        sfem::NewtonOptions options;
        options.atol = 0;
        sfem::NewtonSolver newton(p.f, step, options);

        std::copy(x.begin(), x.end(), p.x->data());
        auto report = newton.solve(sfem::StepContext(), p.x->data());
        printf("  stretch %g: %s after %d iterations, reference %.6e\n",
               double(stretch),
               sfem::to_string(report.status),
               report.iterations,
               double(report.reference));
        SFEM_TEST_ASSERT(report.converged());
        // The exact residual at the start where it exists, else its first-order value.
        const real_t expected = inverted ? estimated : at_start;
        SFEM_TEST_ASSERT(std::abs(report.reference - expected) <= 1e-6 * expected);
        SFEM_TEST_ASSERT(report.linearized_references == (inverted ? 1 : 0));
    }
    return SFEM_TEST_SUCCESS;
}

// CG on an indefinite matrix stops at the first direction of non-positive curvature and returns
// a direction of descent for the quadratic 1/2 x'Ax - b'x: b'x > 0 from x = 0.
int test_cg_stops_on_negative_curvature() {
    for (const bool preconditioned : {false, true}) {
        for (const std::vector<real_t> &diagonal : {std::vector<real_t>{2, 1, -1, 3}, std::vector<real_t>{-1, -2, -1, -3}}) {
            const ptrdiff_t n  = diagonal.size();
            auto            op = sfem::make_op<real_t>(
                    n,
                    n,
                    [diagonal, n](const real_t *const x, real_t *const y) {
                        for (ptrdiff_t i = 0; i < n; ++i) y[i] += diagonal[i] * x[i];
                    },
                    sfem::EXECUTION_SPACE_HOST);
            auto cg     = sfem::create_cg<real_t>(op, sfem::EXECUTION_SPACE_HOST);
            cg->verbose = false;
            cg->set_n_dofs(n);
            cg->set_max_it(100);
            cg->set_rtol(1e-12);
            cg->set_stop_on_negative_curvature(true);
            if (preconditioned) {
                cg->set_preconditioner_op(sfem::make_op<real_t>(
                        n,
                        n,
                        [n](const real_t *const x, real_t *const y) {
                            for (ptrdiff_t i = 0; i < n; ++i) y[i] += x[i];
                        },
                        sfem::EXECUTION_SPACE_HOST));
            }

            std::vector<real_t> b(n, 1), x(n, 0);
            SFEM_TEST_ASSERT(cg->apply(b.data(), x.data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(cg->negative_curvature());
            real_t descent = 0;
            for (ptrdiff_t i = 0; i < n; ++i) descent += b[i] * x[i];
            SFEM_TEST_ASSERT(descent > 0);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// tangent_projection: on_failure with project_below_alpha: a step the line search shortened below
// the fraction is not taken, and the iteration is repeated on the projected tangent; at 0 (the
// default), without on_failure, or under the damped rule (its step length compares no merits),
// it is taken. Every step here is a quarter of the direction.
int test_projects_below_alpha() {
    const sfem::TangentProjection projections[] = {sfem::TangentProjection::ON_FAILURE,
                                                   sfem::TangentProjection::ON_FAILURE,
                                                   sfem::TangentProjection::NONE,
                                                   sfem::TangentProjection::ON_FAILURE};
    const real_t below[]  = {0, real_t(0.5), real_t(0.5), real_t(0.5)};
    const bool   damped[] = {false, false, false, true};
    for (int c = 0; c < 4; ++c) {
        auto p          = sfem::test::make_cube_problem("NeoHookeanOgden", 2, real_t(0.1));
        auto step       = std::make_shared<ScriptedStep>(p.fs->n_dofs());
        step->direction = -1e-3;  // a descent direction for the residual's merit, any step length
        sfem::NewtonOptions options;
        options.tangent_projection  = projections[c];
        options.line_search.steps   = {real_t(0.25)};
        options.project_below_alpha = below[c];
        options.max_it              = 3;
        if (damped[c]) {
            options.line_search.rule    = sfem::LineSearchOptions::Rule::DAMPED;
            options.line_search.steps   = {1};
            options.line_search.damping = real_t(0.25);
        }

        sfem::NewtonSolver  newton(p.f, step, options);
        std::vector<real_t> measures, alphas;
        std::vector<int>    projected, discarded;
        newton.add_monitor([&](const sfem::NewtonIteration &it) {
            measures.push_back(it.measure.value);
            alphas.push_back(it.line_search.alpha);
            projected.push_back(it.projected);
            discarded.push_back(it.discarded);
        });
        auto report = newton.solve(sfem::StepContext(), p.x->data());
        printf("  tangent_projection %s, project_below_alpha %g, %s: %s after %d iterations, %d projections\n",
               projections[c] == sfem::TangentProjection::NONE ? "none" : "on_failure",
               double(below[c]),
               damped[c] ? "damped" : "armijo",
               sfem::to_string(report.status),
               report.iterations,
               report.projections);

        // Three linear solves, the cap; the iterate measured before each and after the last.
        SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::MAX_IT);
        SFEM_TEST_ASSERT(report.iterations == 3);
        SFEM_TEST_ASSERT(measures.size() == 4);
        SFEM_TEST_ASSERT(report.min_alpha == real_t(0.25));
        if (c == 1) {
            // Projected once, and kept (no step is taken whole). The first direction is not
            // taken: the monitor shows x where it was, the step 0, then two projected steps.
            SFEM_TEST_ASSERT(report.projections == 1);
            SFEM_TEST_ASSERT(step->projected);
            SFEM_TEST_ASSERT(measures[1] == measures[0]);
            SFEM_TEST_ASSERT(alphas[1] == 0);
            SFEM_TEST_ASSERT(discarded[1] && !discarded[2] && !discarded[3]);
            SFEM_TEST_ASSERT(!projected[1] && projected[2] && projected[3]);
            SFEM_TEST_ASSERT(alphas[2] == real_t(0.25) && alphas[3] == real_t(0.25));
            SFEM_TEST_ASSERT(measures[2] < measures[1]);
        } else {
            // Three steps taken on the tangent itself.
            SFEM_TEST_ASSERT(report.projections == 0);
            SFEM_TEST_ASSERT(!step->projected);
            for (int k = 1; k < 4; ++k) {
                SFEM_TEST_ASSERT(alphas[k] == real_t(0.25));
                SFEM_TEST_ASSERT(!projected[k] && !discarded[k]);
                SFEM_TEST_ASSERT(measures[k] < measures[k - 1]);
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// tangent_projection: on_failure takes the tangent itself back after the first full step on the projected one;
// indefinite again at 0.8, once the measure is at most 0.08. Every step is taken whole.
int test_takes_the_tangent_back() {
    auto p           = sfem::test::make_cube_problem("NeoHookeanOgden", 2, real_t(0.1));
    auto step        = std::make_shared<ScriptedStep>(p.fs->n_dofs());
    auto merit       = std::make_shared<ScriptedMerit>();
    merit->values    = {1};
    merit->trials    = {0};
    step->own_merit  = merit;
    step->direction  = -1e-3;
    step->measures   = {1, 1, real_t(0.8), real_t(0.8), real_t(0.3), real_t(0.07), 0};
    step->indefinite = {true, true, false};
    sfem::NewtonOptions options;
    options.tangent_projection = sfem::TangentProjection::ON_FAILURE;

    sfem::NewtonSolver newton(p.f, step, options);
    std::vector<int>   projected;
    newton.add_monitor([&](const sfem::NewtonIteration &it) { projected.push_back(it.projected); });
    auto report = newton.solve(sfem::StepContext(), p.x->data());
    printf("  %s after %d iterations, %d projections\n", sfem::to_string(report.status), report.iterations, report.projections);

    SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::CONVERGED);
    SFEM_TEST_ASSERT(report.projections == 2);
    SFEM_TEST_ASSERT(projected == std::vector<int>({0, 0, 1, 0, 1, 1, 0}));
    return SFEM_TEST_SUCCESS;
}

// project_below_alpha with fixed_iterations: a step shortened below the fraction on the last
// iteration is taken, no iteration being left to repeat it projected; with max_it a cap instead,
// it is discarded as on any other iteration. One iteration, a quarter of the direction.
int test_below_alpha_last_fixed_iteration() {
    for (const bool fixed : {true, false}) {
        auto p          = sfem::test::make_cube_problem("NeoHookeanOgden", 2, real_t(0.1));
        auto step       = std::make_shared<ScriptedStep>(p.fs->n_dofs());
        step->direction = -1e-3;
        sfem::NewtonOptions options;
        options.tangent_projection  = sfem::TangentProjection::ON_FAILURE;
        options.line_search.steps   = {real_t(0.25)};
        options.project_below_alpha = real_t(0.5);
        options.max_it              = 1;
        options.fixed_iterations    = fixed;

        sfem::NewtonSolver  newton(p.f, step, options);
        std::vector<real_t> measures, alphas;
        std::vector<int>    discarded;
        newton.add_monitor([&](const sfem::NewtonIteration &it) {
            measures.push_back(it.measure.value);
            alphas.push_back(it.line_search.alpha);
            discarded.push_back(it.discarded);
        });
        auto report = newton.solve(sfem::StepContext(), p.x->data());
        printf("  fixed_iterations %d: %s after %d iterations, %d projections\n",
               fixed,
               sfem::to_string(report.status),
               report.iterations,
               report.projections);

        SFEM_TEST_ASSERT(report.iterations == 1);
        SFEM_TEST_ASSERT(measures.size() == 2);
        if (fixed) {
            SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::ITERATIONS_DONE);
            SFEM_TEST_ASSERT(report.projections == 0);
            SFEM_TEST_ASSERT(!step->projected);
            SFEM_TEST_ASSERT(alphas[1] == real_t(0.25) && !discarded[1]);
            SFEM_TEST_ASSERT(measures[1] < measures[0]);
        } else {
            SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::MAX_IT);
            SFEM_TEST_ASSERT(report.projections == 1);
            SFEM_TEST_ASSERT(alphas[1] == 0 && discarded[1]);
            SFEM_TEST_ASSERT(measures[1] == measures[0]);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// As above where CG meets negative curvature, or the line search finds no decrease: nothing is left to repeat, and
// the step is taken or has failed. Reported done, the state would be the one Newton began with.
int test_fails_or_steps_on_the_last_fixed_iteration() {
    for (const bool decreases : {true, false}) {
        auto p           = sfem::test::make_cube_problem("NeoHookeanOgden", 2, real_t(0.1));
        auto step        = std::make_shared<ScriptedStep>(p.fs->n_dofs());
        auto merit       = std::make_shared<ScriptedMerit>();
        merit->values    = {1};
        merit->trials    = {decreases ? real_t(0) : real_t(2)};
        step->own_merit  = merit;
        step->direction  = -1e-3;
        step->indefinite = {decreases};
        sfem::NewtonOptions options;
        options.tangent_projection = sfem::TangentProjection::ON_FAILURE;
        options.max_it             = 1;
        options.fixed_iterations   = true;

        sfem::NewtonSolver  newton(p.f, step, options);
        std::vector<real_t> measures;
        newton.add_monitor([&](const sfem::NewtonIteration &it) { measures.push_back(it.measure.value); });
        const auto report = newton.solve(sfem::StepContext(), p.x->data());
        printf("  %s after %d iterations, %d projections\n",
               sfem::to_string(report.status),
               report.iterations,
               report.projections);
        SFEM_TEST_ASSERT(report.projections == 0);
        SFEM_TEST_ASSERT(report.status == (decreases ? sfem::NonlinearReport::Status::ITERATIONS_DONE
                                                     : sfem::NonlinearReport::Status::LINE_SEARCH_FAILED));
        SFEM_TEST_ASSERT(!decreases || (measures.size() == 2 && measures[1] < measures[0]));
    }
    return SFEM_TEST_SUCCESS;
}

// The iteration repeated after a discarded step (project_below_alpha) does not push its iterate's
// merit into the nonmonotone window again: a second copy would push out the older, larger merit
// that the repeated iteration's step needs as its reference. A scripted merit, a window of two,
// the steps 1 and 1/4:
//  - from 10, the full step to 5 is accepted;
//  - from 5, only 1/4 decreases it (to 4.9): below 1/2, discarded, the iteration repeated;
//  - from 5 again, the projected direction raises it (7 and 6), within Armijo of 10, the
//    window's largest: a nonmonotone full step. With 5 in the window twice, 10 is out of it, and
//    the line search finds no decrease.
int test_discarded_step_keeps_window() {
    auto p          = sfem::test::make_cube_problem("NeoHookeanOgden", 2, real_t(0.1));
    auto step       = std::make_shared<ScriptedStep>(p.fs->n_dofs());
    auto merit      = std::make_shared<ScriptedMerit>();
    merit->values   = {10, 5, 5};
    merit->trials   = {5, 6, real_t(4.9), 7, 6};
    step->own_merit = merit;
    sfem::NewtonOptions options;
    options.tangent_projection         = sfem::TangentProjection::ON_FAILURE;
    options.line_search.steps          = {1, real_t(0.25)};
    options.line_search.nonmonotone    = 2;
    options.project_below_alpha        = real_t(0.5);
    options.max_it                     = 3;

    sfem::NewtonSolver                          newton(p.f, step, options);
    std::vector<sfem::LineSearchResult::Status> statuses;
    std::vector<real_t>                         alphas;
    std::vector<int>                            discarded;
    newton.add_monitor([&](const sfem::NewtonIteration &it) {
        statuses.push_back(it.line_search.status);
        alphas.push_back(it.line_search.alpha);
        discarded.push_back(it.discarded);
    });
    auto report = newton.solve(sfem::StepContext(), p.x->data());
    printf("  %s after %d iterations, %d projections\n", sfem::to_string(report.status), report.iterations, report.projections);

    SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::MAX_IT);
    SFEM_TEST_ASSERT(report.iterations == 3);
    SFEM_TEST_ASSERT(report.projections == 1);
    SFEM_TEST_ASSERT(statuses.size() == 4);
    SFEM_TEST_ASSERT(statuses[1] == sfem::LineSearchResult::Status::ACCEPTED && alphas[1] == 1);
    SFEM_TEST_ASSERT(discarded[2] && alphas[2] == 0);
    SFEM_TEST_ASSERT(statuses[3] == sfem::LineSearchResult::Status::NONMONOTONE && alphas[3] == 1 && !discarded[3]);
    return SFEM_TEST_SUCCESS;
}

// A correction no larger than the rounding of x is Newton's last word, whether the merit falls by it or not: the
// residual of an x with rounded digits stays about where it is (an inertia term with a short step has one far above
// the tolerance), and a slow fall is chance. The same steps with a correction x can hold run on, or fail.
int test_correction_below_the_rounding() {
    using Status = sfem::NonlinearReport::Status;
    for (const bool decreases : {true, false}) {
        for (const bool rounding : {true, false}) {
            auto p          = sfem::test::make_cube_problem("NeoHookeanOgden", 2, real_t(0.1));
            auto step       = std::make_shared<ScriptedStep>(p.fs->n_dofs());
            auto merit      = std::make_shared<ScriptedMerit>();
            merit->values   = {10};
            merit->trials   = {real_t(decreases ? 5 : 11)};
            step->own_merit = merit;
            step->measures  = {1, real_t(0.9), real_t(0.8), real_t(0.7)};
            step->direction = rounding ? -std::numeric_limits<real_t>::epsilon() : real_t(-1e-3);
            sfem::NewtonOptions options;
            options.max_it    = 3;
            auto report = run(p, step, options);
            printf("  the merit %s, correction %s: %s after %d iterations\n", decreases ? "falls" : "rises", rounding ? "rounded off" : "resolved",
                   sfem::to_string(report.status), report.iterations);
            SFEM_TEST_ASSERT(report.status == (rounding ? Status::CONVERGED_AT_RESOLUTION : decreases ? Status::MAX_IT : Status::LINE_SEARCH_FAILED));
            SFEM_TEST_ASSERT(report.iterations == (decreases && !rounding ? 3 : 1));
            // The full steps of a solve without a line search
            options.line_search.enabled = false;
            report                      = run(p, step, options);
            SFEM_TEST_ASSERT(report.status == (rounding ? Status::CONVERGED_AT_RESOLUTION : Status::MAX_IT));
            SFEM_TEST_ASSERT(report.iterations == (rounding ? 1 : 3));
        }
    }
    return SFEM_TEST_SUCCESS;
}

// Below the energy's resolution its rounding would have the line search take steps of 1/64, up to max_it: the slope at
// the end of the full step says that it descends, and Newton goes on to the residual's own rounding.
int test_full_steps_below_the_resolution() {
    auto                      p = sfem::test::make_cube_problem("NeoHookeanOgden", 4, real_t(0.3));
    sfem::LinearSolverOptions linear;
    linear.rtol = real_t(1e-3);
    sfem::NewtonOptions options;
    options.atol = 0;
    options.rtol = 0;
    sfem::NewtonSolver newton(p.f, std::make_shared<RoundedStep>(p.f, linear), options);
    const auto         report = newton.solve(sfem::StepContext(), p.x->data());
    printf("  %s after %d iterations, |r| / |r_0| = %.1e\n",
           sfem::to_string(report.status),
           report.iterations,
           double(report.final_measure / report.reference));
    SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::CONVERGED_AT_RESOLUTION);
    SFEM_TEST_ASSERT(report.iterations <= 15);
    SFEM_TEST_ASSERT(report.final_measure < sfem::test::tol(1e-13, 1e-6) * report.reference);
    return SFEM_TEST_SUCCESS;
}

// The iteration repeated after no decrease (tangent_projection: on_failure) does not push its
// iterate's merit into the nonmonotone window again, as test_discarded_step_keeps_window for a
// discarded step. A scripted merit, a window of two, the steps 1 and 1/4:
//  - from 10, the full step to 5 is accepted;
//  - from 5, both steps raise it (11 and 12), past Armijo of 10 too: no decrease, the iteration
//    repeated on the projected tangent;
//  - from 5 again, 7 and 6, within Armijo of 10: a nonmonotone full step. With 5 in the window
//    twice the line search finds no decrease again, and fails.
int test_no_decrease_keeps_window() {
    auto p          = sfem::test::make_cube_problem("NeoHookeanOgden", 2, real_t(0.1));
    auto step       = std::make_shared<ScriptedStep>(p.fs->n_dofs());
    auto merit      = std::make_shared<ScriptedMerit>();
    merit->values   = {10, 5, 5};
    merit->trials   = {5, 11, 12, 7, 6};
    step->own_merit = merit;
    sfem::NewtonOptions options;
    options.tangent_projection      = sfem::TangentProjection::ON_FAILURE;
    options.line_search.steps       = {1, real_t(0.25)};
    options.line_search.nonmonotone = 2;
    options.max_it                  = 3;

    sfem::NewtonSolver                          newton(p.f, step, options);
    std::vector<sfem::LineSearchResult::Status> statuses;
    std::vector<real_t>                         alphas;
    newton.add_monitor([&](const sfem::NewtonIteration &it) {
        statuses.push_back(it.line_search.status);
        alphas.push_back(it.line_search.alpha);
    });
    auto report = newton.solve(sfem::StepContext(), p.x->data());
    printf("  %s after %d iterations, %d projections\n", sfem::to_string(report.status), report.iterations, report.projections);

    SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::MAX_IT);
    SFEM_TEST_ASSERT(report.iterations == 3);
    SFEM_TEST_ASSERT(report.projections == 1);
    SFEM_TEST_ASSERT(statuses.size() == 4);
    SFEM_TEST_ASSERT(statuses[1] == sfem::LineSearchResult::Status::ACCEPTED && alphas[1] == 1);
    SFEM_TEST_ASSERT(statuses[2] == sfem::LineSearchResult::Status::NO_DECREASE && alphas[2] == 0);
    SFEM_TEST_ASSERT(statuses[3] == sfem::LineSearchResult::Status::NONMONOTONE && alphas[3] == 1);
    return SFEM_TEST_SUCCESS;
}

// The correction that carries a prescribed boundary increment is solved with the step told so
// (LinearizedStep::set_carries_increment), and Newton's iterations after it without: the cube
// from rest, its stretch prescribed, two fixed iterations after the increment. From the stretched
// state there is no increment, and no solve carries one.
int test_increment_announced() {
    for (const bool from_rest : {true, false}) {
        auto p = sfem::test::make_cube_problem("NeoHookeanOgden", 2, real_t(0.1));
        if (from_rest) std::fill(p.x->data(), p.x->data() + p.fs->n_dofs(), real_t(0));
        auto step      = std::make_shared<ScriptedStep>(p.fs->n_dofs());
        step->measures = {1};
        sfem::NewtonOptions options;
        options.line_search.enabled = false;
        options.fixed_iterations    = true;
        options.max_it              = 2;
        auto report                 = run(p, step, options);
        printf("  from %s: %s, solves carrying the increment:", from_rest ? "rest" : "the stretch", sfem::to_string(report.status));
        for (const int c : step->carried) printf(" %d", c);
        printf("\n");

        SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::ITERATIONS_DONE);
        SFEM_TEST_ASSERT(!step->carries_increment);
        if (from_rest) {
            SFEM_TEST_ASSERT(step->carried.size() == 3);
            SFEM_TEST_ASSERT(step->carried[0] && !step->carried[1] && !step->carried[2]);
        } else {
            SFEM_TEST_ASSERT(step->carried.size() == 2);
            SFEM_TEST_ASSERT(!step->carried[0] && !step->carried[1]);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// stop_after_full_step: the solve ends at the first iterate the line search reached with a full
// step, FULL_STEP, at the iterate the same Newton without the rule reaches there. Stretched by 0.8
// the cube's first two steps are shortened, and the third is the first full one.
int test_stop_after_full_step() {
    sfem::test::SerialScope serial;
    std::vector<std::vector<real_t>> xs;
    std::vector<real_t>              alphas;
    sfem::NonlinearReport            report[2];
    std::vector<real_t>              last;
    for (int stop = 0; stop < 2; ++stop) {
        auto p    = sfem::test::make_cube_problem("NeoHookeanOgden", 4, real_t(0.8));
        auto step = sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST);
        sfem::NewtonOptions options;
        options.rtol                 = sfem::by_precision<real_t>(1e-12, 1e-5);
        options.stop_after_full_step = stop;
        sfem::NewtonSolver newton(p.f, step, options);
        const ptrdiff_t    n = p.fs->n_dofs();
        if (!stop) {
            newton.add_monitor([&](const sfem::NewtonIteration &it) {
                xs.emplace_back(it.x, it.x + n);
                alphas.push_back(it.line_search.alpha);
            });
        }
        report[stop] = newton.solve(sfem::StepContext(), p.x->data());
        if (stop) last.assign(p.x->data(), p.x->data() + n);
    }
    // The first iterate (after the start) that a full step reached.
    size_t k = 1;
    while (k < alphas.size() && alphas[k] != 1) ++k;
    printf("  without the rule: %s after %d; the first full step reaches iterate %zu; with it: %s after %d\n",
           sfem::to_string(report[0].status),
           report[0].iterations,
           k,
           sfem::to_string(report[1].status),
           report[1].iterations);
    SFEM_TEST_ASSERT(report[0].status == sfem::NonlinearReport::Status::CONVERGED);
    SFEM_TEST_ASSERT(k < alphas.size());
    SFEM_TEST_ASSERT(report[1].status == sfem::NonlinearReport::Status::FULL_STEP);
    SFEM_TEST_ASSERT(report[1].stopped_by_rule() && !report[1].accepted());
    SFEM_TEST_ASSERT(report[1].iterations == (int)k);
    SFEM_TEST_ASSERT(last == xs[k]);
    return SFEM_TEST_SUCCESS;
}

namespace {
    /// The unconstrained step with a trust region of its own: the largest change of a dof from the
    /// solve's start stays at most `radius`.
    class BoundedStep final : public sfem::LinearizedStep {
    public:
        BoundedStep(const std::shared_ptr<sfem::UnconstrainedStep> &inner, const ptrdiff_t n, const real_t radius)
            : inner_(inner), x0_(n), radius_(radius) {}
        const char       *name() const override { return "bounded"; }
        sfem::StepMeasure measure(const real_t *const x, const real_t *const r) override { return inner_->measure(x, r); }
        int               linearize(const real_t *const x, const real_t *const r) override {
            if (!started_) x0_.assign(x, x + x0_.size());
            started_ = true;
            return inner_->linearize(x, r);
        }
        int  solve(const real_t *const x, const real_t *const r, real_t *const dx) override { return inner_->solve(x, r, dx); }
        int  iterations() const override { return inner_->iterations(); }
        bool bound(const real_t *const dx, const real_t alpha, real_t *const x) override {
            // The largest s <= 1 with |x + s alpha dx - x0| <= radius in every entry.
            real_t s = 1;
            for (size_t i = 0; i < x0_.size(); ++i) {
                const real_t d = alpha * dx[i];
                if (d == 0) continue;
                const real_t room = (d > 0 ? radius_ : -radius_) - (x[i] - x0_[i]);
                s                 = std::min(s, std::max(real_t(0), room / d));
            }
            if (s == 1) return false;
            for (size_t i = 0; i < x0_.size(); ++i) x[i] += s * alpha * dx[i];
            return true;
        }

    private:
        std::shared_ptr<sfem::UnconstrainedStep> inner_;
        std::vector<real_t>                      x0_;
        real_t                                   radius_;
        bool                                     started_{false};
    };
}  // namespace

// LinearizedStep::bound: a step whose update leaves the step's region ends the solve on its
// boundary, BOUNDED, after the iteration that met it; the iterations before it are Newton's own.
int test_bounded_step() {
    sfem::test::SerialScope serial;
    auto            p      = sfem::test::make_cube_problem("NeoHookeanOgden", 4, real_t(0.3));
    const ptrdiff_t n      = p.fs->n_dofs();
    const real_t    radius = 0.02;
    std::vector<real_t> x0(p.x->data(), p.x->data() + n);
    auto step = std::make_shared<BoundedStep>(sfem::UnconstrainedStep::create(p.f, sfem::EXECUTION_SPACE_HOST), n, radius);
    sfem::NewtonOptions options;
    options.rtol = 1e-12;
    sfem::NewtonSolver newton(p.f, step, options);
    auto               report = newton.solve(sfem::StepContext(), p.x->data());
    real_t             moved  = 0;
    for (ptrdiff_t i = 0; i < n; ++i) moved = std::max(moved, std::abs(p.x->data()[i] - x0[i]));
    printf("  %s after %d iterations, max |x - x0| %.17g\n", sfem::to_string(report.status), report.iterations, (double)moved);
    SFEM_TEST_ASSERT(report.status == sfem::NonlinearReport::Status::BOUNDED);
    SFEM_TEST_ASSERT(report.stopped_by_rule());
    SFEM_TEST_ASSERT(std::abs(moved - radius) <= 1e-14);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_linear_one_iteration);
    SFEM_RUN_TEST(test_neohookean_quadratic);
    SFEM_RUN_TEST(test_stops_at_the_resolution);
    SFEM_RUN_TEST(test_independent_of_the_units);
    SFEM_RUN_TEST(test_block_jacobi);
    SFEM_RUN_TEST(test_amg);
    SFEM_RUN_TEST(test_amg_on_indefinite_tangent);
    SFEM_RUN_TEST(test_amg_on_projected_tangent);
    SFEM_RUN_TEST(test_amg_levels_built_anew);
    SFEM_RUN_TEST(test_amg_tangent_out_of_bounds);
    SFEM_RUN_TEST(test_default_preconditioner);
    SFEM_RUN_TEST(test_linear_elasticity_blocks);
    SFEM_RUN_TEST(test_default_preconditioner_of_a_late_operator);
    SFEM_RUN_TEST(test_fails_fast);
    SFEM_RUN_TEST(test_reference_of_a_moved_boundary);
    SFEM_RUN_TEST(test_cg_stops_on_negative_curvature);
    SFEM_RUN_TEST(test_projects_below_alpha);
    SFEM_RUN_TEST(test_takes_the_tangent_back);
    SFEM_RUN_TEST(test_below_alpha_last_fixed_iteration);
    SFEM_RUN_TEST(test_fails_or_steps_on_the_last_fixed_iteration);
    SFEM_RUN_TEST(test_discarded_step_keeps_window);
    SFEM_RUN_TEST(test_no_decrease_keeps_window);
    SFEM_RUN_TEST(test_correction_below_the_rounding);
    SFEM_RUN_TEST(test_full_steps_below_the_resolution);
    SFEM_RUN_TEST(test_increment_announced);
    SFEM_RUN_TEST(test_stop_after_full_step);
    SFEM_RUN_TEST(test_bounded_step);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
