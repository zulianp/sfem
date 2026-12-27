// create_ssmg, the multigrid below a semi-structured mesh, against CG on the same problem: scalar and
// vector, with a first coarse space small enough for a direct coarsest level and with algebraic levels
// under it, as a linear solver and with a bound that is never met.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_SSMultigrid.hpp"
#include "sfem_ShiftedPenaltyMultigrid.hpp"
#include "sfem_test.hpp"
#include "smesh_env.hpp"
#include "smesh_semistructured.hpp"

namespace {
    sfem::ExecutionSpace execution_space() {
        return sfem::execution_space_from_string(smesh::Env::read_string("SFEM_EXECUTION_SPACE", "host"));
    }

    template <class MG>
    int check(const int resolution, const int block_size) {
        const auto es = execution_space();
        auto       mesh =
                sfem::Mesh::create_hex8_cube(sfem::Communicator::world(), resolution, resolution, resolution, 0, 0, 0, 1, 1, 1);
        auto left = sfem::Sideset::create_from_selector(
                mesh, [](const geom_t x, const geom_t, const geom_t) -> bool { return x < 1e-5; });
        mesh    = smesh::to_semistructured(2, mesh, true, false);
        auto fs = sfem::FunctionSpace::create(mesh, block_size);

        std::vector<sfem::DirichletConditions::Condition> conditions;
        for (int d = 0; d < block_size; ++d) conditions.push_back({.sidesets = left, .value = 0, .component = d});
        auto f  = sfem::Function::create(fs);
        auto op = sfem::create_op(fs, block_size == 1 ? "Laplacian" : "LinearElasticity", es);
        op->initialize();
        f->add_operator(op);
        f->add_constraint(sfem::create_dirichlet_conditions(fs, conditions, es));

        const ptrdiff_t n    = fs->n_dofs();
        auto            blas = sfem::blas<real_t>(es);
        auto            b    = sfem::create_buffer<real_t>(n, es);
        auto            x    = sfem::create_buffer<real_t>(n, es);
        auto            ref  = sfem::create_buffer<real_t>(n, es);
        blas->values(n, real_t(1) / n, b->data());
        f->apply_zero_constraints(b->data());

        auto cg     = sfem::create_cg<real_t>(sfem::create_linear_operator(sfem::op_type::MATRIX_FREE, f, nullptr, es), es);
        cg->verbose = false;
        cg->set_rtol(sfem::by_precision<real_t>(1e-12, 1e-7));
        cg->set_max_it(20000);
        SFEM_TEST_ASSERT(cg->apply(b->data(), ref->data()) == SFEM_SUCCESS);

        auto mg = sfem::create_ssmg<MG>(f, es);
        SFEM_TEST_ASSERT(mg != nullptr);
        mg->set_max_it(30);
        mg->set_atol(sfem::by_precision<real_t>(1e-10, 1e-6));
        if constexpr (std::is_same_v<MG, sfem::ShiftedPenaltyMultigrid<real_t>>) {
            auto bound = sfem::create_buffer<real_t>(n, es);
            blas->values(n, 1e4, bound->data());
            mg->set_upper_bound(bound);
        }
        SFEM_TEST_ASSERT(mg->apply(b->data(), x->data()) == SFEM_SUCCESS);
        const real_t norm = blas->norm2(n, ref->data());
        blas->axpby(n, -1, ref->data(), 1, x->data());
        const real_t error = blas->norm2(n, x->data()) / norm;
        printf("  %td dofs, block size %d, %d levels: |x - x_cg| / |x_cg| = %.1e\n",
               n,
               block_size,
               mg->n_levels(),
               (double)error);
        SFEM_TEST_ASSERT(error < sfem::test::tol(1e-6, 5e-4));
        return SFEM_TEST_SUCCESS;
    }
}  // namespace

int test_linear_solver() {
    for (const int block_size : {1, 3}) {
        // First coarse space: 125 and 1000 nodes (algebraic levels start above 500 dofs).
        for (const int resolution : {4, 9}) {
            SFEM_TEST_ASSERT(check<sfem::Multigrid<real_t>>(resolution, block_size) == SFEM_TEST_SUCCESS);
        }
    }
    return SFEM_TEST_SUCCESS;
}

int test_bound_constrained_solver() {
    for (const int block_size : {1, 3}) {
        for (const int resolution : {4, 9}) {
            SFEM_TEST_ASSERT(check<sfem::ShiftedPenaltyMultigrid<real_t>>(resolution, block_size) == SFEM_TEST_SUCCESS);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// The statistics file has a row per outer iteration of every solve, and is written only where asked for.
int test_statistics_file() {
    const char *const path = "ssmg_test_stats.csv";
    const auto        rows = [&]() {
        std::ifstream is(path);
        std::string   line;
        int           n = 0;
        while (std::getline(is, line)) n += !line.empty() && (line[0] >= '0' && line[0] <= '9');
        return is.eof() ? n : -1;
    };
    const auto solve = [](const int n_solves) -> int {
        const int n  = 100;
        auto      op = sfem::make_op<real_t>(
                n,
                n,
                [=](const real_t *const x, real_t *const y) {
                    for (int i = 0; i < n; ++i) y[i] += (2 + i % 3) * x[i];
                },
                sfem::EXECUTION_SPACE_HOST);
        auto cg     = sfem::create_cg<real_t>(op, sfem::EXECUTION_SPACE_HOST);
        cg->verbose = false;
        auto mg     = sfem::h_spmg<real_t>();
        mg->add_level(op, cg, nullptr, nullptr);
        mg->set_max_it(3);
        mg->set_atol(0);
        mg->set_rtol(0);
        auto b = sfem::create_host_buffer<real_t>(n), x = sfem::create_host_buffer<real_t>(n),
             u = sfem::create_host_buffer<real_t>(n);
        for (int i = 0; i < n; ++i) b->data()[i] = 1 + i, u->data()[i] = 1e4;
        mg->set_upper_bound(u);
        for (int k = 0; k < n_solves; ++k) mg->apply(b->data(), x->data());
        return SFEM_SUCCESS;
    };

    std::remove(path);
    std::remove("spmg_stats.csv");
    unsetenv("SFEM_SHIFTED_PENALTY_MULTIGRID_STATS_PATH");
    solve(1);
    SFEM_TEST_ASSERT(!std::ifstream("spmg_stats.csv").good());

    setenv("SFEM_SHIFTED_PENALTY_MULTIGRID_STATS_PATH", path, 1);
    solve(1);
    const int one = rows();
    solve(4);
    const int four = rows();
    unsetenv("SFEM_SHIFTED_PENALTY_MULTIGRID_STATS_PATH");
    printf("  rows after one solve %d, after four %d\n", one, four);
    SFEM_TEST_ASSERT(one > 0);
    SFEM_TEST_ASSERT(four == 4 * one);
    std::remove(path);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_linear_solver);
    SFEM_RUN_TEST(test_bound_constrained_solver);
    SFEM_RUN_TEST(test_statistics_file);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
