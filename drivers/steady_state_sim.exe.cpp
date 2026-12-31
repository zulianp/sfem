#include <iostream>

#include "sfem_Function.hpp"

#include "sfem_API.hpp"
#include "sfem_ElasticModuli.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_mask.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_Function_incore_cuda.hpp"
#include "sfem_BLAS_cuda.hpp"
#include "sfem_solver_cuda.hpp"
#endif
#include "sfem_Stationary.hpp"

#include "sfem_SSMultigrid.hpp"
#include "sfem_amg.hpp"

#include <vector>

int steady_state_sim(const std::shared_ptr<sfem::Communicator> &comm, int argc, char *argv[]) {
    if (comm->size() != 1) {
        fprintf(stderr, "Parallel execution not supported!\n");
        return EXIT_FAILURE;
    }

    if (argc != 3) {
        fprintf(stderr, "usage: %s <folder> <output>\n", argv[0]);
        return EXIT_FAILURE;
    }

#ifdef SFEM_ENABLE_CUDA
    sfem::register_device_ops();
#endif

    const double tick = smesh::time_seconds();

    // -------------------------------
    // Read inputs
    // -------------------------------

    smesh::Path folder{argv[1]};
    smesh::Path output_path{argv[2]};
    const char *SFEM_OPERATOR             = "Laplace";
    int         SFEM_BLOCK_SIZE           = 1;
    int         SFEM_ELEMENT_REFINE_LEVEL = 0;
    int         SFEM_MAX_IT               = 1000;
    bool        SFEM_USE_GPU              = true;
    int         SFEM_USE_AMG              = false;

    SFEM_READ_ENV(SFEM_OPERATOR, );
    SFEM_READ_ENV(SFEM_BLOCK_SIZE, atoi);
    SFEM_READ_ENV(SFEM_ELEMENT_REFINE_LEVEL, atoi);
    SFEM_READ_ENV(SFEM_MAX_IT, atoi);
    SFEM_READ_ENV(SFEM_USE_GPU, atoi);
    SFEM_READ_ENV(SFEM_USE_AMG, atoi);

    sfem::ExecutionSpace es = SFEM_USE_GPU ? sfem::EXECUTION_SPACE_DEVICE : sfem::EXECUTION_SPACE_HOST;

    // -------------------------------
    // Create discretization
    // -------------------------------

    auto m = sfem::Mesh::create_from_file(comm, smesh::Path(folder));

    if (SFEM_ELEMENT_REFINE_LEVEL > 0) {
        m = smesh::to_semistructured(SFEM_ELEMENT_REFINE_LEVEL, m, true, false);
    }
    auto fs = sfem::FunctionSpace::create(m, SFEM_BLOCK_SIZE);

    // -------------------------------
    // Create problem
    // -------------------------------

    auto op = sfem::create_op(fs, SFEM_OPERATOR, es);
    op->initialize();
    sfem::set_lame_from_env(*op, *fs);
    sfem::assume_affine_where_exact(*op, *fs);
    auto conds = sfem::create_dirichlet_conditions_from_env(fs, es);
    auto f     = sfem::Function::create(fs);
    f->add_constraint(conds);
    f->add_operator(op);

    auto x   = sfem::create_buffer<real_t>(fs->n_dofs(), es);
    auto rhs = sfem::create_buffer<real_t>(fs->n_dofs(), es);

    // -------------------------------
    // Create linear solver
    // -------------------------------

    std::shared_ptr<sfem::Operator<real_t>> solver;

    if (SFEM_USE_AMG == 2) {
        auto ssmg = sfem::create_ssmg<sfem::Multigrid<real_t>>(f, es);
        ssmg->set_max_it(30);
        ssmg->set_atol(1e-8);
        solver = ssmg;
    } else {
        auto linear_op = sfem::make_linear_op(f);
        auto cg        = sfem::create_cg<real_t>(linear_op, es);
        cg->verbose    = true;
        cg->set_max_it(SFEM_MAX_IT);
        cg->set_op(linear_op);
        if (SFEM_USE_AMG) cg->set_preconditioner_op(sfem::create_amg(f, x, es));
        solver = cg;
    }

    // -------------------------------
    // Solve
    // -------------------------------

    double solve_tick = smesh::time_seconds();

    sfem::blas<real_t>(es)->values(fs->n_dofs(), 1, x->data());

    f->apply_constraints(x->data());
    f->apply_constraints(rhs->data());

    solver->apply(rhs->data(), x->data());

    double solve_tock = smesh::time_seconds();

    // -------------------------------
    // Write output
    // -------------------------------

    f->set_output_dir(output_path);
    auto output = f->output();

#ifdef SFEM_ENABLE_CUDA
    auto h_x = smesh::to_host(x);
#else
    auto h_x = x;
#endif
    output->write("x", h_x->data());

    double tock = smesh::time_seconds();
    if (!comm->rank()) {
        printf("----------------------------------------\n");
        printf("#elements %ld #nodes %ld #dofs %ld\n", (long)m->n_elements(), (long)m->n_nodes(), (long)fs->n_dofs());
        printf("TTS:\t\t\t%g seconds (solve: %g)\n", tock - tick, solve_tock - solve_tick);
    }

    return 0;
}

int main(int argc, char *argv[]) {
    auto ctx = sfem::initialize(argc, argv);
    return steady_state_sim(ctx->communicator(), argc, argv);
}
