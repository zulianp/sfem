// The solvers in one region (sfem_SolverExec.hpp): a run over a team operator against the same run
// vector by vector (the operator behind a plain one), on a linear elasticity cube with Dirichlet
// conditions -- the same iterations and, but for the order of the sums, the same solution. Each
// run's time is printed: SFEM_TEAM_SOLVE_CELLS sizes the cube for a timing on a full socket.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_Chebyshev3.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_Stationary.hpp"
#include "sfem_bcgs.hpp"
#include "sfem_cg.hpp"
#include "sfem_test.hpp"
#include "smesh_env.hpp"

namespace {
    struct Problem {
        std::shared_ptr<sfem::Function>          f;
        std::shared_ptr<sfem::Operator<real_t>>  A;
        std::shared_ptr<sfem::Buffer<real_t>>    rhs;
        ptrdiff_t                                n{0};
    };

    Problem elasticity_cube(const int cells, const char *const op_name = "LinearElasticity", const bool two_pass = false) {
        auto es   = sfem::EXECUTION_SPACE_HOST;
        auto mesh = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), cells, cells, cells, 0, 0, 0, 1, 1, 1);
        auto fs   = sfem::FunctionSpace::create(mesh, 3);
        fs->initialize_packed_mesh();
        auto f    = sfem::Function::create(fs);

        // x = 0 clamped, x = 1 pulled along x.
        const ptrdiff_t      nnodes = mesh->n_nodes();
        const geom_t *const  x      = mesh->points()->data()[0];
        std::vector<idx_t>   left, right;
        for (ptrdiff_t i = 0; i < nnodes; ++i) {
            if (x[i] < 1e-8) left.push_back((idx_t)i);
            if (x[i] > 1 - 1e-8) right.push_back((idx_t)i);
        }
        auto to_buffer = [](const std::vector<idx_t> &v) {
            auto b = sfem::create_host_buffer<idx_t>((ptrdiff_t)v.size());
            std::copy(v.begin(), v.end(), b->data());
            return b;
        };
        std::vector<sfem::DirichletConditions::Condition> conds;
        for (int c = 0; c < 3; ++c) {
            sfem::DirichletConditions::Condition clamp;
            clamp.nodeset   = to_buffer(left);
            clamp.component = c;
            conds.push_back(clamp);
        }
        sfem::DirichletConditions::Condition pull;
        pull.nodeset   = to_buffer(right);
        pull.component = 0;
        pull.value     = 0.1;
        conds.push_back(pull);
        f->add_constraint(sfem::create_dirichlet_conditions(fs, conds, es));

        auto op = sfem::create_op(fs, op_name, es);
        if (two_pass) op->set_option("PACKED_TWO_PASS", true);
        op->initialize();
        f->add_operator(op);

        Problem p;
        p.f   = f;
        p.n   = fs->n_dofs();
        p.A   = sfem::create_linear_operator(sfem::op_type::MATRIX_FREE, f, nullptr, es);
        p.rhs = sfem::create_host_buffer<real_t>(p.n);
        f->apply_constraints(p.rhs->data());
        return p;
    }

    std::shared_ptr<sfem::Operator<real_t>> plain(const std::shared_ptr<sfem::Operator<real_t>> &op) {
        return sfem::make_op<real_t>(
                op->rows(), op->cols(), [op](const real_t *const x, real_t *const y) { op->apply(x, y); }, sfem::EXECUTION_SPACE_HOST);
    }

    std::vector<real_t> solve(const Problem                                 &p,
                              const std::shared_ptr<sfem::Operator<real_t>> &A,
                              int                                           *iterations,
                              double                                        *seconds,
                              const std::shared_ptr<sfem::Operator<real_t>> &M = nullptr) {
        auto cg     = sfem::create_cg<real_t>(A, sfem::EXECUTION_SPACE_HOST);
        if (M) cg->set_preconditioner_op(M);
        cg->verbose = false;
        cg->set_rtol(sfem::by_precision<real_t>(1e-10, 1e-7));
        cg->set_atol(0);
        cg->set_max_it(5000);
        std::vector<real_t> x((size_t)p.n, 0);
        p.f->apply_constraints(x.data());
        const auto t0 = std::chrono::steady_clock::now();
        cg->apply(p.rhs->data(), x.data());
        *seconds    = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        *iterations = cg->iterations();
        return x;
    }
}  // namespace

int test_team_cg_matches_the_vector_by_vector_run() {
    const Problem p = elasticity_cube(smesh::Env::read<int>("SFEM_TEAM_SOLVE_CELLS", 8));
    SFEM_TEST_ASSERT(std::dynamic_pointer_cast<sfem::TeamOperator<real_t>>(p.A) != nullptr);

    // The same product behind a plain operator: CG takes its BLAS route.
    auto plain_A = plain(p.A);

    int        it_team = 0, it_plain = 0;
    double     t_team = 0, t_plain = 0;
    const auto x_plain = solve(p, plain_A, &it_plain, &t_plain);
    const auto x_team  = solve(p, p.A, &it_team, &t_team);
    SFEM_TEST_ASSERT(it_team > 10);
    SFEM_TEST_ASSERT(std::abs(it_team - it_plain) <= 1);

    double num = 0, den = 0;
    for (size_t i = 0; i < x_team.size(); ++i) {
        num += (x_team[i] - x_plain[i]) * (x_team[i] - x_plain[i]);
        den += x_plain[i] * x_plain[i];
    }
    printf("  %ld dofs: team CG %d iterations %.4f s (%.1f us/it), plain %d %.4f s (%.1f us/it), |x_team - x_plain| / |x_plain| = %.2e\n",
           (long)p.n, it_team, t_team, 1e6 * t_team / it_team, it_plain, t_plain, 1e6 * t_plain / it_plain, std::sqrt(num / den));
    SFEM_TEST_ASSERT(std::sqrt(num / den) < sfem::test::tol(1e-8, 5e-6));
    return SFEM_TEST_SUCCESS;
}

namespace {
    int compare(const char *what, const Problem &p, const std::shared_ptr<sfem::Operator<real_t>> &M) {
        SFEM_TEST_ASSERT(std::dynamic_pointer_cast<sfem::TeamOperator<real_t>>(M) != nullptr);
        int        it_team = 0, it_plain = 0;
        double     t_team = 0, t_plain = 0;
        const auto x_plain = solve(p, plain(p.A), &it_plain, &t_plain, plain(M));
        const auto x_team  = solve(p, p.A, &it_team, &t_team, M);
        double     num = 0, den = 0;
        for (size_t i = 0; i < x_team.size(); ++i) {
            num += (x_team[i] - x_plain[i]) * (x_team[i] - x_plain[i]);
            den += x_plain[i] * x_plain[i];
        }
        printf("  %s, %ld dofs: team PCG %d iterations %.4f s, plain %d %.4f s, |x_team - x_plain| / |x_plain| = %.2e\n",
               what, (long)p.n, it_team, t_team, it_plain, t_plain, std::sqrt(num / den));
        SFEM_TEST_ASSERT(it_team > 2);
        SFEM_TEST_ASSERT(std::abs(it_team - it_plain) <= 1);
        SFEM_TEST_ASSERT(std::sqrt(num / den) < sfem::test::tol(1e-8, 5e-6));
        return SFEM_TEST_SUCCESS;
    }
}  // namespace

// Preconditioned: Jacobi and a Chebyshev smoother as team operators in CG's region.
int test_team_preconditioned_cg() {
    const Problem p    = elasticity_cube(smesh::Env::read<int>("SFEM_TEAM_SOLVE_CELLS", 8));
    // The generated materials have no hessian_diag: the stored tangent's (exact in f64).
    auto diag = sfem::create_host_buffer<real_t>(p.n);
    auto zero = sfem::create_host_buffer<real_t>(p.n);
    p.f->set_inexact_options(sfem::InexactOptions::from_strings("points", "f64"));
    SFEM_TEST_ASSERT(p.f->inexact_update(zero->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(p.f->inexact_diag(zero->data(), diag->data()) == SFEM_SUCCESS);
    auto jacobi = sfem::h_shiftable_jacobi<real_t>(diag);
    if (compare("Jacobi", p, jacobi) != SFEM_TEST_SUCCESS) return SFEM_TEST_FAILURE;

    auto cheb = sfem::create_cheb3<real_t>(p.A, sfem::EXECUTION_SPACE_HOST);
    cheb->verbose = false;
    cheb->set_max_it(3);
    cheb->set_initial_guess_zero(true);
    cheb->init_with_ones();
    if (compare("Chebyshev(3)", p, cheb) != SFEM_TEST_SUCCESS) return SFEM_TEST_FAILURE;

    jacobi->set_relaxation_parameter(1);
    cheb->set_preconditioner_op(jacobi);
    cheb->init_with_ones();
    return compare("Chebyshev(3) with Jacobi", p, cheb);
}

// A Jacobi smoother's sweeps (StationaryIteration) in one region against the same sweeps over
// plain operators: no sums, so the same bits.  The packs' two passes: one adds with atomics, in any order.
int test_team_stationary_iteration() {
    const Problem p    = elasticity_cube(6, "LinearElasticity", true);
    auto          diag = sfem::create_host_buffer<real_t>(p.n);
    auto          zero = sfem::create_host_buffer<real_t>(p.n);
    p.f->set_inexact_options(sfem::InexactOptions::from_strings("points", "f64"));
    SFEM_TEST_ASSERT(p.f->inexact_update(zero->data()) == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(p.f->inexact_diag(zero->data(), diag->data()) == SFEM_SUCCESS);
    auto jacobi = sfem::h_shiftable_jacobi<real_t>(diag);
    jacobi->set_relaxation_parameter(real_t(2) / 3);

    std::vector<std::vector<real_t>> x(2, std::vector<real_t>((size_t)p.n, 0));
    for (int k = 0; k < 2; ++k) {
        auto smoother = sfem::create_stationary<real_t>(k ? p.A : plain(p.A), k ? jacobi : plain(jacobi), sfem::EXECUTION_SPACE_HOST);
        smoother->set_max_it(30);
        SFEM_TEST_ASSERT((std::dynamic_pointer_cast<sfem::TeamOperator<real_t>>(smoother)->team_capable()) == (k == 1));
        p.f->apply_constraints(x[k].data());
        smoother->apply(p.rhs->data(), x[k].data());
    }
    for (size_t i = 0; i < x[0].size(); ++i) SFEM_TEST_ASSERT(x[0][i] == x[1][i]);
    return SFEM_TEST_SUCCESS;
}

// BiCGStab, plain and right-preconditioned by Jacobi, in one region against vector by vector.
int test_team_bicgstab() {
    const Problem p    = elasticity_cube(6, "LinearElasticity", true);
    auto          diag = sfem::create_host_buffer<real_t>(p.n);
    auto          zero = sfem::create_host_buffer<real_t>(p.n);
    p.f->set_inexact_options(sfem::InexactOptions::from_strings("points", "f64"));
    SFEM_TEST_ASSERT(p.f->inexact_update(zero->data()) == SFEM_SUCCESS);
    // On one thread: its sums use atomics, and the iterations below follow their order.
#ifdef _OPENMP
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    const int status = p.f->inexact_diag(zero->data(), diag->data());
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    SFEM_TEST_ASSERT(status == SFEM_SUCCESS);
    auto jacobi = sfem::h_shiftable_jacobi<real_t>(diag);

    for (const bool precond : {false, true}) {
        std::vector<std::vector<real_t>> x(2, std::vector<real_t>((size_t)p.n, 0));
        int                              its[2];
        for (int k = 0; k < 2; ++k) {
            auto solver     = sfem::create_bcgs<real_t>(k ? p.A : plain(p.A), sfem::EXECUTION_SPACE_HOST);
            solver->verbose = false;
            solver->set_rtol(sfem::by_precision<real_t>(1e-10, 1e-7));
            solver->set_atol(0);
            solver->set_max_it(5000);
            if (precond) solver->set_preconditioner_op(k ? std::shared_ptr<sfem::Operator<real_t>>(jacobi) : plain(jacobi));
            p.f->apply_constraints(x[k].data());
            SFEM_TEST_ASSERT(solver->apply(p.rhs->data(), x[k].data()) == SFEM_SUCCESS);
            its[k] = solver->iterations();
        }
        double num = 0, den = 0;
        for (size_t i = 0; i < x[0].size(); ++i) {
            num += (x[1][i] - x[0][i]) * (x[1][i] - x[0][i]);
            den += x[0][i] * x[0][i];
        }
        printf("  BiCGStab%s: team %d, plain %d iterations, |x_team - x_plain| / |x_plain| = %.2e\n",
               precond ? " (Jacobi)" : "", its[1], its[0], std::sqrt(num / den));
        // BiCGStab's iteration count follows the rounding of its sums: on x86-64 the plain solver
        // alone takes 63, 65 and 66 iterations (Jacobi) at 1, 4 and 16 threads. Within 10%.
        // In float32 it takes 47 to 56 at 1 to 16 threads on Grace: within 20%.
        SFEM_TEST_ASSERT(std::abs(its[1] - its[0]) <= std::max(real_t(2), sfem::by_precision<real_t>(0.1, 0.2) * its[0]));
        SFEM_TEST_ASSERT(std::sqrt(num / den) < sfem::test::tol(1e-7, 2e-5));
    }
    return SFEM_TEST_SUCCESS;
}

// The assembled Laplacian (CRS) and the inverse diagonal as team operators: the product equals
// the matrix-free one, and PCG over them the plain run.
int test_team_crs() {
    const int cells = smesh::Env::read<int>("SFEM_TEAM_SOLVE_CELLS", 8);
    auto      es    = sfem::EXECUTION_SPACE_HOST;
    auto      mesh  = sfem::Mesh::create_tet4_cube(sfem::Communicator::self(), cells, cells, cells, 0, 0, 0, 1, 1, 1);
    auto      fs    = sfem::FunctionSpace::create(mesh, 1);
    auto      f     = sfem::Function::create(fs);

    const ptrdiff_t     nnodes = mesh->n_nodes();
    const geom_t *const x      = mesh->points()->data()[0];
    std::vector<idx_t>  left, right;
    for (ptrdiff_t i = 0; i < nnodes; ++i) {
        if (x[i] < 1e-8) left.push_back((idx_t)i);
        if (x[i] > 1 - 1e-8) right.push_back((idx_t)i);
    }
    auto to_buffer = [](const std::vector<idx_t> &v) {
        auto b = sfem::create_host_buffer<idx_t>((ptrdiff_t)v.size());
        std::copy(v.begin(), v.end(), b->data());
        return b;
    };
    sfem::DirichletConditions::Condition low, high;
    low.nodeset   = to_buffer(left);
    high.nodeset  = to_buffer(right);
    high.value    = 1;
    f->add_constraint(sfem::create_dirichlet_conditions(fs, {low, high}, es));
    auto op = sfem::create_op(fs, "Laplace", es);
    op->initialize();
    f->add_operator(op);

    Problem p;
    p.f   = f;
    p.n   = fs->n_dofs();
    p.A   = sfem::create_linear_operator(sfem::op_type::CRS, f, nullptr, es);
    p.rhs = sfem::create_host_buffer<real_t>(p.n);
    f->apply_constraints(p.rhs->data());
    SFEM_TEST_ASSERT(p.A != nullptr);
    SFEM_TEST_ASSERT(std::dynamic_pointer_cast<sfem::TeamOperator<real_t>>(p.A) != nullptr);

    auto                mf = sfem::create_linear_operator(sfem::op_type::MATRIX_FREE, f, nullptr, es);
    std::vector<real_t> u((size_t)p.n), y_mf((size_t)p.n, 0), y_crs((size_t)p.n, 0);
    for (ptrdiff_t i = 0; i < p.n; ++i) u[i] = std::sin(0.37 * (real_t)i);
    mf->apply(u.data(), y_mf.data());
    p.A->apply(u.data(), y_crs.data());
    double num = 0, den = 0;
    for (ptrdiff_t i = 0; i < p.n; ++i) {
        num += (y_crs[i] - y_mf[i]) * (y_crs[i] - y_mf[i]);
        den += y_mf[i] * y_mf[i];
    }
    printf("  %ld dofs: |A_crs u - A_mf u| / |A_mf u| = %.2e\n", (long)p.n, std::sqrt(num / den));
    SFEM_TEST_ASSERT(den > 0);
    // Two kernels over the single-precision geometry: alike to its rounding, not bitwise.
    SFEM_TEST_ASSERT(std::sqrt(num / den) < 1e-6);

    auto diag = sfem::create_host_buffer<real_t>(p.n);
    std::fill(diag->data(), diag->data() + p.n, real_t(0));
    SFEM_TEST_ASSERT(f->hessian_diag(nullptr, diag->data()) == SFEM_SUCCESS);
    return compare("CRS, inverse diagonal", p, sfem::create_inverse_diagonal_scaling(diag, es));
}

// The assembled vector tangent (BSR over the node graph, the constraints' identity rows in it) of
// linear elasticity: the product equals the matrix-free one, and PCG over it (inverse diagonal) the
// plain run.
int test_team_vector_bsr() {
    const Problem p = elasticity_cube(smesh::Env::read<int>("SFEM_TEAM_SOLVE_CELLS", 8), "LinearElasticity");
    Problem       q = p;
    q.A             = sfem::create_linear_operator(sfem::op_type::BSR, p.f, nullptr, sfem::EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(q.A != nullptr);
    SFEM_TEST_ASSERT(std::dynamic_pointer_cast<sfem::TeamOperator<real_t>>(q.A) != nullptr);

    std::vector<real_t> u((size_t)p.n), y_mf((size_t)p.n, 0), y_bsr((size_t)p.n, 0);
    for (ptrdiff_t i = 0; i < p.n; ++i) u[i] = std::sin(0.37 * (real_t)i);
    p.A->apply(u.data(), y_mf.data());
    q.A->apply(u.data(), y_bsr.data());
    double num = 0, den = 0;
    for (ptrdiff_t i = 0; i < p.n; ++i) {
        num += (y_bsr[i] - y_mf[i]) * (y_bsr[i] - y_mf[i]);
        den += y_mf[i] * y_mf[i];
    }
    printf("  %ld dofs: |A_bsr u - A_mf u| / |A_mf u| = %.2e\n", (long)p.n, std::sqrt(num / den));
    SFEM_TEST_ASSERT(den > 0);
    SFEM_TEST_ASSERT(std::sqrt(num / den) < 1e-6);

    auto diag = sfem::create_host_buffer<real_t>(p.n);
    std::fill(diag->data(), diag->data() + p.n, real_t(0));
    SFEM_TEST_ASSERT(p.f->hessian_diag(nullptr, diag->data()) == SFEM_SUCCESS);
    return compare("vector BSR, inverse diagonal", q, sfem::create_inverse_diagonal_scaling(diag, sfem::EXECUTION_SPACE_HOST));
}

// The smoothers over a matrix applied row by row, whose threads finish at different times: a thread
// that is done must not write its part of x while another still reads it. Few steps: more of them
// would converge past the error.
int test_team_smoothers_over_rows() {
    const ptrdiff_t n       = 1 << 14;
    auto            product = [n](const ptrdiff_t begin, const ptrdiff_t end, const real_t *const x, real_t *const y) {
        // 4 x_i minus a mean of others from everywhere, more of them the larger i is.
        for (ptrdiff_t i = begin; i < end; ++i) {
            const int others = 2 + int(64 * i / n);
            real_t    sum    = 0;
            for (int k = 1; k <= others; ++k) sum += x[(i * 7 + k * 2741) % n];
            y[i] += 4 * x[i] - sum / others;
        }
    };
    auto rows  = sfem::make_team_lambda_op<real_t>(
            n, n, false, [=](const sfem::Team &team, const real_t *const x, real_t *const y) { product(team.begin, team.end, x, y); });
    auto whole = sfem::make_op<real_t>(
            n, n, [=](const real_t *const x, real_t *const y) { product(0, n, x, y); }, sfem::EXECUTION_SPACE_HOST);
    auto diag = sfem::create_host_buffer<real_t>(n);
    auto b    = sfem::create_host_buffer<real_t>(n);
    for (ptrdiff_t i = 0; i < n; ++i) {
        diag->data()[i] = 4;
        b->data()[i]    = std::sin(real_t(i));
    }
    auto jacobi = sfem::h_shiftable_jacobi<real_t>(diag);
    jacobi->set_relaxation_parameter(1);

    const auto smoother = [&](const int kind, const bool team) -> std::shared_ptr<sfem::MatrixFreeLinearSolver<real_t>> {
        std::shared_ptr<sfem::Operator<real_t>> A = whole, D = plain(jacobi);
        if (team) {
            A = rows;
            D = jacobi;
        }
        if (kind == 0) {
            auto ret = sfem::create_stationary<real_t>(A, D, sfem::EXECUTION_SPACE_HOST);
            ret->set_max_it(3);
            return ret;
        }
        auto ret     = sfem::create_cheb3<real_t>(A, sfem::EXECUTION_SPACE_HOST);
        ret->verbose = false;
        if (kind == 2) ret->set_preconditioner_op(D);
        ret->set_max_it(3);
        ret->init_with_max_eigen_value(kind == 2 ? real_t(1.5) : real_t(6));
        return ret;
    };
    const char *const names[3] = {"stationary iteration", "Chebyshev", "Chebyshev with Jacobi"};
    for (int kind = 0; kind < 3; ++kind) {
        auto x = sfem::create_host_buffer<real_t>(n);
        SFEM_TEST_ASSERT(smoother(kind, false)->apply(b->data(), x->data()) == SFEM_SUCCESS);
        auto s = smoother(kind, true);
        SFEM_TEST_ASSERT(std::dynamic_pointer_cast<sfem::TeamOperator<real_t>>(s)->team_capable());
        double worst = 0;
        for (int repeat = 0; repeat < 200; ++repeat) {
            auto y = sfem::create_host_buffer<real_t>(n);
            SFEM_TEST_ASSERT(s->apply(b->data(), y->data()) == SFEM_SUCCESS);
            for (ptrdiff_t i = 0; i < n; ++i) worst = std::max(worst, std::abs(double(y->data()[i]) - double(x->data()[i])));
        }
        printf("  %s, 3 steps: a team's x is off by %.1e\n", names[kind], worst);
        SFEM_TEST_ASSERT(worst < sfem::test::tol(1e-13, 1e-5));
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_team_cg_matches_the_vector_by_vector_run);
    SFEM_RUN_TEST(test_team_preconditioned_cg);
    SFEM_RUN_TEST(test_team_stationary_iteration);
    SFEM_RUN_TEST(test_team_bicgstab);
    SFEM_RUN_TEST(test_team_smoothers_over_rows);
    SFEM_RUN_TEST(test_team_crs);
    SFEM_RUN_TEST(test_team_vector_bsr);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
