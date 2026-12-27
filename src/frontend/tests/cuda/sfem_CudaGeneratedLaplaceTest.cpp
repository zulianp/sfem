// gpu:GeneratedLaplace against the host's: gradient, apply, energies and the assembled matrix, isoparametric and
// affine. TET4 and TRI3 always take the affine kernels, which read the cached metric component by component.

#include <algorithm>
#include <cmath>

#include "sfem_API.hpp"
#include "sfem_test.hpp"

using namespace sfem;

namespace {
    constexpr int STEPS = 3;

    // Sheared, so that no entry of the metric is zero; still affine.
    std::shared_ptr<Mesh> sheared(const std::shared_ptr<Mesh> &mesh) {
        const int       dim = mesh->spatial_dimension();
        geom_t *const *x   = mesh->points()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            x[0][i] += geom_t(0.3) * x[1][i];
            if (dim == 3) {
                x[0][i] += geom_t(0.2) * x[2][i];
                x[1][i] += geom_t(0.4) * x[2][i];
            }
        }
        return mesh;
    }

    int compare(const char *const what, const char *const element, const bool affine, const ptrdiff_t n, const real_t *const host, const real_t *const device) {
        real_t most = 0, apart = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            most  = std::max(most, std::abs(host[i]));
            apart = std::max(apart, std::abs(host[i] - device[i]));
        }
        printf("%-6s %-14s %-9s largest %.3e, apart %.3e\n", element, affine ? "affine" : "isoparametric", what, (double)most, (double)apart);
        SFEM_TEST_ASSERT(std::isfinite(most) && most > 0);
        SFEM_TEST_ASSERT(apart <= sfem::test::tol(1e-12, 3e-6) * most);
        return SFEM_TEST_SUCCESS;
    }

    int check(const std::shared_ptr<Mesh> &mesh, const char *const element, const bool affine) {
        auto            space = FunctionSpace::create(mesh, 1);
        const ptrdiff_t n     = space->n_dofs();
        auto            graph = mesh->node_to_node_graph();
        const ptrdiff_t nnz   = graph->nnz();

        std::shared_ptr<Buffer<real_t>> gradient[2], apply[2], values[2], matrix[2];
        for (int device = 0; device < 2; ++device) {
            const auto where = device ? EXECUTION_SPACE_DEVICE : EXECUTION_SPACE_HOST;
            auto       op    = create_op(space, "GeneratedLaplace", where);
            SFEM_TEST_ASSERT(op != nullptr);
            op->set_option("ASSUME_AFFINE", affine);
            SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);

            auto x = create_host_buffer<real_t>(n), h = create_host_buffer<real_t>(n);
            for (ptrdiff_t i = 0; i < n; ++i) {
                x->data()[i] = std::sin(real_t(i));
                h->data()[i] = std::cos(real_t(3 * i));
            }
            auto rowptr = graph->rowptr();
            auto colidx = graph->colidx();
            if (device) {
                x      = smesh::to_device(x);
                h      = smesh::to_device(h);
                rowptr = smesh::to_device(rowptr);
                colidx = smesh::to_device(colidx);
            }
            auto         g = create_buffer<real_t>(n, where), a = create_buffer<real_t>(n, where), m = create_buffer<real_t>(nnz, where);
            const real_t steps[STEPS] = {-0.5, 0.25, 1};
            auto         e            = create_host_buffer<real_t>(STEPS + 1);
            SFEM_TEST_ASSERT(op->gradient(x->data(), g->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(op->apply(x->data(), h->data(), a->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(op->value(x->data(), e->data()) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(op->value_steps(x->data(), h->data(), STEPS, steps, e->data() + 1) == SFEM_SUCCESS);
            SFEM_TEST_ASSERT(op->hessian_bsr(x->data(), rowptr->data(), colidx->data(), m->data()) == SFEM_SUCCESS);
            gradient[device] = smesh::to_host(g);
            apply[device]    = smesh::to_host(a);
            matrix[device]   = smesh::to_host(m);
            values[device]   = e;
        }
        SFEM_TEST_ASSERT(compare("gradient", element, affine, n, gradient[0]->data(), gradient[1]->data()) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(compare("apply", element, affine, n, apply[0]->data(), apply[1]->data()) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(compare("energies", element, affine, STEPS + 1, values[0]->data(), values[1]->data()) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(compare("matrix", element, affine, nnz, matrix[0]->data(), matrix[1]->data()) == SFEM_TEST_SUCCESS);
        return SFEM_TEST_SUCCESS;
    }

    int check_both(const std::shared_ptr<Mesh> &mesh, const char *const element) {
        sheared(mesh);
        SFEM_TEST_ASSERT(check(mesh, element, false) == SFEM_TEST_SUCCESS);
        SFEM_TEST_ASSERT(check(mesh, element, true) == SFEM_TEST_SUCCESS);
        return SFEM_TEST_SUCCESS;
    }
}  // namespace

int test_tet4() { return check_both(Mesh::create_tet4_cube(Communicator::self(), 4, 3, 2, 0, 0, 0, 1, 1, 1), "TET4"); }
int test_hex8() { return check_both(Mesh::create_hex8_cube(Communicator::self(), 4, 3, 2, 0, 0, 0, 1, 1, 1), "HEX8"); }
int test_tet10() {
    return check_both(promote_to(smesh::TET10, Mesh::create_tet4_cube(Communicator::self(), 3, 2, 2, 0, 0, 0, 1, 1, 1)), "TET10");
}
int test_tri3() { return check_both(Mesh::create_tri3_square(Communicator::self(), 5, 4, 0, 0, 1, 1), "TRI3"); }
int test_quad4() { return check_both(Mesh::create_quad4_square(Communicator::self(), 5, 4, 0, 0, 1, 1), "QUAD4"); }

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_tet4);
    SFEM_RUN_TEST(test_hex8);
    SFEM_RUN_TEST(test_tet10);
    SFEM_RUN_TEST(test_tri3);
    SFEM_RUN_TEST(test_quad4);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
