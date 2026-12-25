// The domains of an operator go by the names of the mesh's blocks: with a name each, the energy of a stretch is the
// whole mesh's; two blocks of one name end the job instead of leaving one of them out.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <sys/wait.h>
#include <unistd.h>

#include "sfem_API.hpp"
#include "sfem_test.hpp"

namespace {
    // Energy of u = (x, 0, 0) on the unit cube, its two halves blocks "a" and `second`; `only`: the operator's blocks.
    real_t energy(const char *const second, const std::vector<std::string> &only) {
        auto                                             cube     = sfem::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 2);
        auto                                             elements = cube->elements(0)->data();
        const ptrdiff_t                                  half     = cube->n_elements(0) / 2;
        std::vector<std::shared_ptr<smesh::Mesh::Block>> blocks;
        for (int b = 0; b < 2; ++b) {
            auto rows = sfem::create_host_buffer<idx_t>(8, half);
            for (int v = 0; v < 8; ++v) {
                for (ptrdiff_t e = 0; e < half; ++e) rows->data()[v][e] = elements[v][b * half + e];
            }
            blocks.push_back(std::make_shared<smesh::Mesh::Block>(b ? second : "a", smesh::HEX8, rows));
        }
        auto space = sfem::FunctionSpace::create(std::make_shared<sfem::Mesh>(cube->comm(), blocks, cube->points()), 3);
        auto op    = sfem::create_op(space, "LinearElasticity", sfem::EXECUTION_SPACE_HOST);
        if (op->initialize(only) != SFEM_SUCCESS) return -1;
        auto u = sfem::create_host_buffer<real_t>(space->n_dofs());
        for (ptrdiff_t i = 0; i < space->n_dofs() / 3; ++i) u->data()[3 * i] = cube->points()->data()[0][i];
        real_t value = 0;
        return op->value(u->data(), &value) == SFEM_SUCCESS ? value : -1;
    }
}  // namespace

int main(int argc, char *argv[]) {
    // The library is initialised in the children only: threads and MPI do not survive a fork.
    struct Case {
        const char              *second;
        std::vector<std::string> only;
        real_t                   expected;  // negative: the job ends
    };
    // mu = lambda = 1: (2 mu + lambda) / 2 on the whole cube.
    const Case cases[] = {{"b", {}, 1.5}, {"b", {"b"}, 0.75}, {"b", {"b", "b"}, 0.75}, {"a", {}, -1}, {"a", {"a"}, -1}};
    for (const Case &c : cases) {
        std::fflush(nullptr);
        const pid_t pid = fork();
        if (pid < 0) return EXIT_FAILURE;
        if (!pid) {
            auto         context = sfem::initialize(argc, argv);
            const real_t value   = energy(c.second, c.only);
            std::printf("blocks a, %s: energy %g, expected %g\n", c.second, (double)value, (double)c.expected);
            std::fflush(nullptr);
            _exit(std::abs(value - c.expected) < 1e-6 ? EXIT_SUCCESS : 2);
        }
        int status = 0;
        waitpid(pid, &status, 0);
        const int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        if (c.expected < 0 ? code == EXIT_SUCCESS || code == 2 : code != EXIT_SUCCESS) return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
