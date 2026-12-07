// A team operator whose checks fail on the last rank alone, under a Krylov solver (argv[1]: cg or
// bcgs). The other ranks' prepare takes a sum over the ranks, as the distributed operator's state
// gather does. The job must stop at once with the solver's message (the test passes on it); a rank
// that returned alone would leave its peers in that sum, and the run would hang to its timeout.

#include "sfem_API.hpp"
#include "sfem_ParallelOperator.hpp"

#include <cstdio>
#include <cstring>

int main(int argc, char *argv[]) {
    auto ctx  = sfem::initialize(argc, argv);
    auto comm = ctx->communicator();
    {
        const bool      bcgs = argc > 1 && !strcmp(argv[1], "bcgs");
        const ptrdiff_t n    = 64;
        const int       last = comm->size() - 1;

        auto op = sfem::make_team_op<real_t>(
                comm,
                n,
                n,
                n,
                n,
                true,
                [](const sfem::Team &team, const real_t *const x, real_t *const y) {
                    for (ptrdiff_t i = team.begin; i < team.end; ++i) y[i] = 2 * x[i];
                },
                [comm, last]() -> int {
                    if (comm->rank() == last) return SFEM_FAILURE;
                    return comm->sum(1) > 0 ? SFEM_SUCCESS : SFEM_FAILURE;
                });

        std::shared_ptr<sfem::MatrixFreeLinearSolver<real_t>> solver;
        if (bcgs) {
            solver = sfem::create_bcgs<real_t>(op, sfem::EXECUTION_SPACE_HOST);
        } else {
            solver = sfem::create_cg<real_t>(op, sfem::EXECUTION_SPACE_HOST);
        }
        solver->set_max_it(10);

        auto b = sfem::create_host_buffer<real_t>(n);
        auto x = sfem::create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) b->data()[i] = 1;
        solver->apply(b->data(), x->data());

        // Not reached on any rank: the job stops in the solver.
        printf("rank %d: the solver returned\n", comm->rank());
        comm->barrier();
    }
    return 1;
}
