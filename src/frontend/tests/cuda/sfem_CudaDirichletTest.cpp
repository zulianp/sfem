// The device's Dirichlet conditions, several to a launch, against the host's, one after the other:
// conditions that share entries and prescribe different values there (the later one stays), values per
// node, and more conditions than one launch takes. And that a graph records their gradient.

#include <algorithm>
#include <cmath>

#include <cuda_runtime.h>

#include "sfem_API.hpp"
#include "sfem_DirichletConditions.hpp"
#include "sfem_test.hpp"

using namespace sfem;

namespace {
    constexpr int BLOCK_SIZE = 3;

    std::vector<DirichletConditions::Condition> conditions(const ptrdiff_t n_nodes, const int count, const bool shared) {
        std::vector<DirichletConditions::Condition> ret;
        for (int c = 0; c < count; ++c) {
            DirichletConditions::Condition cond;
            const ptrdiff_t                n = n_nodes / 2;
            cond.nodeset                     = create_host_buffer<idx_t>(n);
            // Shared: windows of consecutive nodes that overlap, two conditions in a row on one component.
            // Else every condition has its own component or its own parity.
            for (ptrdiff_t i = 0; i < n; ++i) {
                cond.nodeset->data()[i] = shared ? (i + c * n / 3) % n_nodes : 2 * i + (c / BLOCK_SIZE) % 2;
            }
            cond.component = shared ? (c / 2) % BLOCK_SIZE : c % BLOCK_SIZE;
            cond.value     = c + 1;
            if (c % 3 == 1) {
                cond.values = create_host_buffer<real_t>(n);
                for (ptrdiff_t i = 0; i < n; ++i) cond.values->data()[i] = 100 * (c + 1) + i;
            }
            ret.push_back(cond);
        }
        return ret;
    }

    SharedBuffer<real_t> duplicate(const SharedBuffer<real_t> &a) {
        auto ret = create_host_buffer<real_t>(a->size());
        std::copy(a->data(), a->data() + a->size(), ret->data());
        return ret;
    }

    int check(const int count, const bool shared) {
        auto            mesh   = Mesh::create_hex8_cube(Communicator::world(), 7, 7, 7, 0, 0, 0, 1, 1, 1);
        auto            space  = FunctionSpace::create(mesh, BLOCK_SIZE);
        const ptrdiff_t n      = space->n_dofs();
        auto            host   = DirichletConditions::create(space, conditions(mesh->n_nodes(), count, shared));
        auto            device = to_device(host);

        auto x = create_host_buffer<real_t>(n), g = create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) {
            x->data()[i] = 0.25 * i;
            g->data()[i] = -real_t(i);
        }
        const auto same = [&](const SharedBuffer<real_t> &a, const SharedBuffer<real_t> &b) {
            auto      from  = smesh::to_host(b);
            ptrdiff_t wrong = 0;
            for (ptrdiff_t i = 0; i < n; ++i) wrong += a->data()[i] != from->data()[i];
            if (wrong) printf("%d conditions, shared %d: %td entries differ\n", count, shared, wrong);
            return wrong == 0;
        };
        // Repeated: a race would not lose every time.
        for (int k = 0; k < 20; ++k) {
            auto hx = duplicate(x), hg = duplicate(g);
            auto dx = smesh::to_device(x), dg = smesh::to_device(g);
            host->gradient(hx->data(), hg->data());
            device->gradient(dx->data(), dg->data());
            SFEM_TEST_ASSERT(same(hg, dg));
            host->apply(hx->data());
            device->apply(dx->data());
            SFEM_TEST_ASSERT(same(hx, dx));
            host->copy_constrained_dofs(hx->data(), hg->data());
            device->copy_constrained_dofs(dx->data(), dg->data());
            SFEM_TEST_ASSERT(same(hg, dg));
            host->apply_value(7, hx->data());
            device->apply_value(7, dx->data());
            SFEM_TEST_ASSERT(same(hx, dx));
        }

        // The energy at x and along x + s g.
        const real_t steps[3] = {0, 0.4, 1};
        real_t       at[2] = {0, 0}, along[2][3] = {{0, 0, 0}, {0, 0, 0}};
        auto         dx = smesh::to_device(x), dg = smesh::to_device(g);
        SFEM_TEST_ASSERT(host->value(x->data(), &at[0]) == SFEM_SUCCESS && device->value(dx->data(), &at[1]) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(host->value_steps(x->data(), g->data(), 3, steps, along[0]) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(device->value_steps(dx->data(), dg->data(), 3, steps, along[1]) == SFEM_SUCCESS);
        printf("%d conditions: energy %g, %g on the device; along a line %g, %g\n", count, at[0], at[1], along[0][2], along[1][2]);
        SFEM_TEST_ASSERT(at[0] > 0 && std::abs(at[1] - at[0]) < sfem::test::tol(1e-12, 3e-6) * at[0] && std::abs(along[1][0] - at[0]) < sfem::test::tol(1e-12, 3e-6) * at[0]);
        for (int s = 0; s < 3; ++s) SFEM_TEST_ASSERT(std::abs(along[1][s] - along[0][s]) < sfem::test::tol(1e-12, 3e-6) * along[0][s]);
        return SFEM_TEST_SUCCESS;
    }
}  // namespace

int test_conditions_apart() { return check(3, false) == SFEM_TEST_SUCCESS ? check(6, false) : SFEM_TEST_FAILURE; }
int test_conditions_that_share_entries() { return check(6, true); }
int test_more_conditions_than_a_launch_takes() { return check(19, true); }

int test_gradient_is_recorded() {
    auto            mesh   = Mesh::create_hex8_cube(Communicator::world(), 7, 7, 7, 0, 0, 0, 1, 1, 1);
    auto            space  = FunctionSpace::create(mesh, BLOCK_SIZE);
    auto            device = to_device(DirichletConditions::create(space, conditions(mesh->n_nodes(), 19, true)));
    const ptrdiff_t n      = space->n_dofs();
    auto            x      = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE);
    auto            once = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE), again = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE);
    SFEM_TEST_ASSERT(device->gradient_recordable());
    device->gradient(x->data(), once->data());

    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;
    SFEM_TEST_ASSERT(cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeGlobal) == cudaSuccess);
    device->gradient(x->data(), again->data());
    SFEM_TEST_ASSERT(cudaStreamEndCapture(cudaStreamPerThread, &graph) == cudaSuccess);
    SFEM_TEST_ASSERT(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
    SFEM_TEST_ASSERT(cudaGraphLaunch(exec, cudaStreamPerThread) == cudaSuccess);
    SFEM_TEST_ASSERT(cudaStreamSynchronize(cudaStreamPerThread) == cudaSuccess);
    auto a = smesh::to_host(once), b = smesh::to_host(again);
    int  set = 0;
    for (ptrdiff_t i = 0; i < n; ++i) {
        SFEM_TEST_ASSERT(a->data()[i] == b->data()[i]);
        set += a->data()[i] != 0;
    }
    SFEM_TEST_ASSERT(set > 0);
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_conditions_apart);
    SFEM_RUN_TEST(test_conditions_that_share_entries);
    SFEM_RUN_TEST(test_more_conditions_than_a_launch_takes);
    SFEM_RUN_TEST(test_gradient_is_recorded);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
