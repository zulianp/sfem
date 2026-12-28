// Algebraic multigrid over the ranks, against one rank's: a symmetric positive cycle, CG's solution, and iterations
// close to those on one rank. SFEM_EXECUTION_SPACE=device: the cycle and CG on the device,
// its messages by GPU-aware MPI, or with SFEM_TEST_NCCL=1 by NCCL.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include "../sfem_elasticity_test_problem.hpp"
#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_NewtonSolver.hpp"
#include "sfem_ParallelOperator.hpp"
#include "sfem_UnconstrainedStep.hpp"
#include "sfem_amg.hpp"
#include "sfem_amg_halo.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_cg.hpp"
#include "sfem_near_null_space.hpp"
#include "sfem_smoothed_aggregation.hpp"
#include "sfem_test.hpp"
#include "smesh_env.hpp"
#include "smesh_semistructured.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_amg_cuda.hpp"
#include "smesh_device_buffer.hpp"
#endif

using namespace sfem;

namespace {

    ExecutionSpace execution_space() {
        return execution_space_from_string(smesh::Env::read_string("SFEM_EXECUTION_SPACE", "host"));
    }

    SharedBuffer<real_t> to_space(const SharedBuffer<real_t> &host, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) return smesh::to_device(host);
#endif
        SFEM_UNUSED(es);
        return host;
    }

    SharedBuffer<real_t> on_host(const SharedBuffer<real_t> &buffer) {
#ifdef SFEM_ENABLE_CUDA
        return smesh::to_host(buffer);
#else
        return buffer;
#endif
    }

    struct Case {
        std::string     op;
        smesh::ElemType element;
        int             components;
        int             n;
        int             level{1};
    };

    struct Problem {
        std::shared_ptr<Function>         f;
        std::shared_ptr<Operator<real_t>> A;
        SharedBuffer<real_t>              b;  // zero at the constrained dofs
        SharedBuffer<real_t>              state;
        ExecutionSpace                    es;
        ptrdiff_t                         owned, n;
    };

    // A function of the place alone: on any number of ranks the same.
    real_t load(const geom_t x, const geom_t y, const geom_t z, const int d) {
        return 1 + real_t(0.5) * std::sin(7 * real_t(x) + 5 * real_t(y) * (d + 1) + 3 * real_t(z));
    }

    double dot(const Problem &p, const SharedBuffer<real_t> &x, const SharedBuffer<real_t> &y) {
        const auto h_x = on_host(x), h_y = on_host(y);
        double     sum = 0;
        for (ptrdiff_t i = 0; i < p.owned; ++i) sum += double(h_x->data()[i]) * h_y->data()[i];
        return p.f->space()->mesh()->comm()->sum(sum);
    }

    std::shared_ptr<Mesh> box(const Case &c, const std::shared_ptr<Communicator> &comm) {
        const auto generate = [&c](const std::shared_ptr<Communicator> &to, const smesh::ElemType element) {
            return Mesh::create_cube(to, element, 2 * c.n, c.n, c.n, 0, 0, 0, 2, 1, 1);
        };
        if (c.element != smesh::TET10 && c.element != smesh::HEX27) return generate(comm, c.element);
        const auto alone = smesh::promote_to(
                c.element, generate(Communicator::self(), c.element == smesh::TET10 ? smesh::TET4 : smesh::HEX8));
        if (comm->size() == 1) return alone;
        // Elements of order two are not generated over the ranks: they are read.
        const std::string dir = "sfem_parallel_amg_" + std::to_string(comm->size());
        if (comm->rank() == 0) {
            std::filesystem::remove_all(dir);
            std::filesystem::create_directories(dir);
            if (alone->write(smesh::Path(dir) / "box") != SFEM_SUCCESS) SFEM_ERROR("could not write %s\n", dir.c_str());
        }
        comm->barrier();
        const auto ret = Mesh::create_from_file(comm, smesh::Path(dir) / "box");
        comm->barrier();
        if (comm->rank() == 0) std::filesystem::remove_all(dir);
        return ret;
    }

    Problem problem(const Case &c, const std::shared_ptr<Communicator> &comm) {
        auto mesh = box(c, comm);
        if (c.level > 1) mesh = smesh::to_semistructured(c.level, mesh, true, false);
        auto fs   = FunctionSpace::create(mesh, c.components);
        auto left = Sideset::create_from_selector(mesh, [](const geom_t x, const geom_t, const geom_t) { return x < 1e-5; });

        std::vector<DirichletConditions::Condition> held;
        for (int d = 0; d < c.components; ++d) held.push_back({.sidesets = left, .value = 0, .component = d});
        Problem p;
        p.es    = execution_space();
        p.f     = Function::create(fs);
        auto op = create_op(fs, c.op, p.es);
        op->initialize();
        p.f->add_operator(op);
        p.f->add_constraint(create_dirichlet_conditions(fs, held, p.es));
        p.n     = fs->n_dofs();
        p.owned = fs->n_dofs_owned();
        p.state = create_buffer<real_t>(p.n, p.es);
        p.A = create_linear_operator(p.es == EXECUTION_SPACE_DEVICE ? op_type::BSR : op_type::MATRIX_FREE, p.f, p.state, p.es);

        auto       b      = create_host_buffer<real_t>(p.n);
        const auto points = fs->points()->data();
        for (ptrdiff_t i = 0; i < p.n; ++i) {
            const ptrdiff_t node = i / c.components;
            b->data()[i]         = load(points[0][node], points[1][node], points[2][node], int(i % c.components));
        }
        p.b = to_space(b, p.es);
        p.f->apply_zero_constraints(p.b->data());
        return p;
    }

    // CG's iterations, the solution in x; -1 where it did not converge.
    int solve(const Problem &p, const std::shared_ptr<Operator<real_t>> &preconditioner, const double rtol, real_t *const x) {
        auto cg     = create_cg<real_t>(p.A, p.es);
        cg->verbose = false;
        cg->set_max_it(3000);
        cg->set_rtol(real_t(rtol));
        cg->set_atol(0);
        if (preconditioner) cg->set_preconditioner_op(preconditioner);
        return cg->apply(p.b->data(), x) == SFEM_SUCCESS ? cg->iterations() : -1;
    }

    int check(const Case &c) {
        const auto   world = Communicator::world();
        const bool   says  = world->rank() == 0 && smesh::Env::read("SFEM_VERBOSE", false);
        const bool   f64   = sizeof(real_t) == 8;
        const double rtol  = f64 ? 1e-8 : 1e-5;

        AMGOptions options;
        options.verbose       = says;
        options.gathered_dofs = 2000;  // small problems: two distributed levels or more
        const auto p          = problem(c, world);
        const auto M          = create_amg(p.f, p.state, p.es, options);

        // Symmetric and positive: (M r, s) = (r, M s), for vectors that are not zero at the constrained dofs.
        auto h_r = create_host_buffer<real_t>(p.n), h_s = create_host_buffer<real_t>(p.n);
        for (ptrdiff_t i = 0; i < p.n; ++i) {
            h_r->data()[i] = real_t(0.5) + std::sin(real_t(i % 89));
            h_s->data()[i] = std::cos(real_t(0.1) * real_t(i % 97));
        }
        const auto r = to_space(h_r, p.es), s = to_space(h_s, p.es);
        const auto Mr = create_buffer<real_t>(p.n, p.es), Ms = create_buffer<real_t>(p.n, p.es);
        SFEM_TEST_EQ(M->apply(r->data(), Mr->data()), SFEM_SUCCESS);
        SFEM_TEST_EQ(M->apply(s->data(), Ms->data()), SFEM_SUCCESS);
        const double Mrs = dot(p, Mr, s), rMs = dot(p, r, Ms), Mrr = dot(p, Mr, r), Mss = dot(p, Ms, s);
        const double asymmetry = std::abs(Mrs - rMs) / std::sqrt(std::abs(Mrr * Mss));
        SFEM_TEST_ASSERT(Mrr > 0 && Mss > 0);

        auto      x  = create_buffer<real_t>(p.n, p.es);
        const int it = solve(p, M, rtol, x->data());

        // The solution is that of CG alone.
        auto z = create_buffer<real_t>(p.n, p.es);
        SFEM_TEST_ASSERT(solve(p, nullptr, rtol, z->data()) > it);
        const auto h_x = on_host(x), h_z = on_host(z);
        double     difference = 0, largest = 0;
        for (ptrdiff_t i = 0; i < p.owned; ++i) {
            difference = std::max(difference, double(std::abs(h_x->data()[i] - h_z->data()[i])));
            largest    = std::max(largest, double(std::abs(h_z->data()[i])));
        }
        difference = world->max(difference) / world->max(largest);

        // Of one rank.
        AMGOptions alone = options;
        alone.verbose    = false;
        const auto q     = problem(c, Communicator::self());
        auto       y     = create_buffer<real_t>(q.n, q.es);
        const int  it1   = solve(q, create_amg(q.f, q.state, q.es, alone), rtol, y->data());

        // The norms of the solutions: (x, b), the energy.
        const double e = dot(p, x, p.b), e1 = dot(q, y, q.b);
        if (says) {
            printf("%s %s level %d: %td dofs, %d iterations on %d ranks, %d on one; energy %.10g and %.10g; asymmetry %g; to CG "
                   "alone %g\n",
                   c.op.c_str(),
                   type_to_string(c.element),
                   c.level,
                   q.owned,
                   it,
                   world->size(),
                   it1,
                   e,
                   e1,
                   asymmetry,
                   difference);
        }
        SFEM_TEST_ASSERT(asymmetry < 5e-6);
        SFEM_TEST_ASSERT(it > 0 && it1 > 0);
        SFEM_TEST_ASSERT(difference < (f64 ? 1e-6 : 1e-3));
        // The last digit of a point, in single precision, depends on the ranks: the copies of a semi-structured
        // mesh's shared nodes, and the generated TET4 mesh.
        SFEM_TEST_ASSERT(std::abs(e - e1) < (f64 ? 1e-5 : 1e-3) * std::abs(e1));
        // The aggregates end at the ranks' boundaries.
        SFEM_TEST_ASSERT(it <= it1 + 2);
        return SFEM_TEST_SUCCESS;
    }

    // The rotations are about the same point everywhere, the one of one rank.
    int test_centre() {
        const auto world = Communicator::world();
        const auto cube  = [](const std::shared_ptr<Communicator> &comm) {
            return FunctionSpace::create(Mesh::create_cube(comm, smesh::HEX8, 12, 6, 6, 0, 0, 0, 2, 1, 1), 3);
        };
        const auto all  = cube(world);
        const auto halo = AMGHalo::create(*all);
        const auto here = near_null_space(3, all->mesh()->points(), nullptr, halo.get());
        const auto one  = near_null_space(3, cube(Communicator::self())->mesh()->points());
        double     off  = 0;
        for (int d = 0; d < 3; ++d) off = std::max(off, std::abs(here.center[d] - one.center[d]));
        SFEM_TEST_ASSERT(world->max(off) < 1e-6);
        return SFEM_TEST_SUCCESS;
    }

    // A ring of two nodes for each rank, coupled a hundred times more to the next rank's than to each other: the
    // largest eigenvalue of D^-1 A is 2, and 1.01 without the coupling between ranks.
    int test_eigenvalue() {
        const auto world = Communicator::world();
        const int  ranks = world->size(), next = (world->rank() + 1) % ranks, previous = (world->rank() + ranks - 1) % ranks;
        if (ranks == 1) return SFEM_TEST_SKIPPED;
        // The next rank's first: the ghosts are not in the order of their owners.
        auto owner       = create_host_buffer<int>(2);
        auto there       = create_host_buffer<idx_t>(2);
        owner->data()[0] = next, there->data()[0] = 0;
        owner->data()[1] = previous, there->data()[1] = 1;
        auto        rowptr     = create_host_buffer<count_t>(3);
        auto        colidx     = create_host_buffer<idx_t>(6);
        auto        values     = create_host_buffer<float>(6);
        const idx_t columns[6] = {0, 1, 3, 0, 1, 2};
        const float entries[6] = {101, -1, -100, -1, 101, -100};
        std::copy(columns, columns + 6, colidx->data());
        std::copy(entries, entries + 6, values->data());
        for (int i = 0; i <= 2; ++i) rowptr->data()[i] = 3 * i;
        std::shared_ptr<AMGMatrix> A;
#ifdef SFEM_ENABLE_CUDA
        if (execution_space() == EXECUTION_SPACE_DEVICE)
            A = d_amg_matrix(2, 4, 1, 1, smesh::to_device(rowptr), smesh::to_device(colidx), smesh::to_device(values));
#endif
        if (!A) A = h_bsr_spmv<count_t, idx_t, float, real_t>(2, 4, 1, 1, rowptr, colidx, values, real_t(1));
        const real_t lambda = smoothed_level(A, AMGHalo::create(world, 2, owner, there)).lambda;
        SFEM_TEST_ASSERT(lambda > 1.9 && lambda < 2.3);
        return SFEM_TEST_SUCCESS;
    }

    int test_scalar() {
        if (execution_space() == EXECUTION_SPACE_DEVICE)
            return SFEM_TEST_SKIPPED;  // a scalar has no operator there over the ranks
        for (const auto &c : {Case{"Laplace", smesh::HEX8, 1, 16}, Case{"Laplace", smesh::TET4, 1, 16}}) {
            if (check(c) != SFEM_TEST_SUCCESS) return SFEM_TEST_FAILURE;
        }
        return SFEM_TEST_SUCCESS;
    }

    int test_elasticity() {
        for (const auto &c : {Case{"LinearElasticity", smesh::HEX8, 3, 10}, Case{"LinearElasticity", smesh::TET4, 3, 10}}) {
            if (check(c) != SFEM_TEST_SUCCESS) return SFEM_TEST_FAILURE;
        }
        return SFEM_TEST_SUCCESS;
    }

    // The first step is to the corners.
    int test_order_two() {
        if (check({"LinearElasticity", smesh::TET10, 3, 6}) != SFEM_TEST_SUCCESS) return SFEM_TEST_FAILURE;
        if (check({"LinearElasticity", smesh::HEX27, 3, 5}) != SFEM_TEST_SUCCESS) return SFEM_TEST_FAILURE;
        if (execution_space() == EXECUTION_SPACE_DEVICE) return SFEM_TEST_SUCCESS;
        return check({"Laplace", smesh::TET10, 1, 8});
    }

    int test_semi_structured() { return check({"LinearElasticity", smesh::HEX8, 3, 3, 4}); }

    // Few enough dofs for the first level to be the gathered one.
    int test_newton() {
        const auto           es   = execution_space();
        const auto           comm = Communicator::world();
        SharedBuffer<real_t> reference;
        ptrdiff_t            linear_iterations = 0;
        for (const char *preconditioner : {"block_jacobi", "amg"}) {
            auto                p = test::make_cube_problem("NeoHookeanOgden", 12, real_t(0.3), es);
            LinearSolverOptions linear;
            linear.format         = op_type::BSR;
            linear.preconditioner = preconditioner;
            linear.rtol           = by_precision<real_t>(1e-8, 1e-5);
            auto step             = UnconstrainedStep::create(p.f, es, linear);
            SFEM_TEST_ASSERT(step != nullptr);
            NewtonOptions options;
            options.rtol  = by_precision<real_t>(1e-10, 1e-5);
            options.merit = "residual";
            NewtonSolver newton(p.f, step, options);
            blas<real_t>(es)->zeros(p.fs->n_dofs(), p.x->data());
            const auto report = newton.solve(StepContext(), p.x->data());
            if (comm->rank() == 0 && smesh::Env::read("SFEM_VERBOSE", false)) {
                printf("Newton, %s: %s after %d iterations, %d linear, levels built %d times\n",
                       preconditioner,
                       to_string(report.status),
                       report.iterations,
                       (int)report.linear_iterations,
                       step->amg_setups());
            }
            SFEM_TEST_ASSERT(report.status == NonlinearReport::Status::CONVERGED);
            const auto x = on_host(p.x);
            if (!reference) {
                reference         = x;
                linear_iterations = report.linear_iterations;
                continue;
            }
            SFEM_TEST_EQ(step->amg_setups(), 1);
            SFEM_TEST_ASSERT(3 * report.linear_iterations < linear_iterations);
            double difference = 0;
            for (ptrdiff_t i = 0; i < p.fs->n_dofs_owned(); ++i) {
                difference = std::max(difference, double(std::abs(x->data()[i] - reference->data()[i])));
            }
            SFEM_TEST_ASSERT(comm->max(difference) < by_precision<real_t>(1e-8, 1e-5));
        }
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
#ifdef SMESH_ENABLE_NCCL
    if (execution_space() == EXECUTION_SPACE_DEVICE && smesh::Env::read("SFEM_TEST_NCCL", false))
        Communicator::world()->enable_device();
#endif
    SFEM_RUN_TEST(test_centre);
    SFEM_RUN_TEST(test_eigenvalue);
    SFEM_RUN_TEST(test_scalar);
    SFEM_RUN_TEST(test_elasticity);
    SFEM_RUN_TEST(test_order_two);
    SFEM_RUN_TEST(test_semi_structured);
    SFEM_RUN_TEST(test_newton);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
