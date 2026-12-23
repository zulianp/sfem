// Op::gradient_recordable, kept: where a device operator says so, its gradient is recorded into the body of
// a conditional node, as in a solver's loop (stricter than a plain graph: no allocation, not even an ordered
// one), and gives there what the call gives. A plain graph where there are no such nodes (HIP).

#include <algorithm>
#include <cmath>
#include <cstring>

#include <cuda_runtime.h>

#include "sfem_API.hpp"
#include "sfem_test.hpp"

using namespace sfem;

namespace {
    int check(const char *const name, const int block_size, const std::shared_ptr<Mesh> &mesh, const char *const element) {
        auto space = FunctionSpace::create(mesh, block_size);
        auto op    = create_op(space, name, EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(op != nullptr);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        if (!strcmp(name, "GeneratedBodyForce")) op->set_value_in_block(mesh->block(0)->name(), "g2", -9.81);
        const ptrdiff_t n = space->n_dofs();
        auto            h = create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) h->data()[i] = 1e-3 * std::sin(real_t(i));
        auto x = smesh::to_device(h), once = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE), loop = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(op->gradient(x->data(), once->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->gradient_recordable());

        const cudaStream_t stream = cudaStreamPerThread;
        cudaGraph_t        graph  = nullptr;
        cudaGraphExec_t    exec   = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        cudaGraphNode_t            node   = nullptr;
        cudaGraphConditionalHandle handle = 0;
        SFEM_TEST_ASSERT(cudaGraphCreate(&graph, 0) == cudaSuccess);
        SFEM_TEST_ASSERT(cudaGraphConditionalHandleCreate(&handle, graph, 1, cudaGraphCondAssignDefault) == cudaSuccess);
        cudaGraphNodeParams params = {};
        params.type                = cudaGraphNodeTypeConditional;
        params.conditional.handle  = handle;
        params.conditional.type    = cudaGraphCondTypeIf;
        params.conditional.size    = 1;
        SFEM_TEST_ASSERT(cudaGraphAddNode(&node, graph, nullptr, 0, &params) == cudaSuccess);
        cudaGraph_t  body    = params.conditional.phGraph_out[0];
        cudaGraph_t *written = &body;
        SFEM_TEST_ASSERT(cudaStreamBeginCaptureToGraph(stream, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
#else
        cudaGraph_t *written = &graph;
        SFEM_TEST_ASSERT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
#endif
        const int recorded = op->gradient(x->data(), loop->data());
        const bool ended = cudaStreamEndCapture(stream, written) == cudaSuccess;
        if (recorded != SFEM_SUCCESS || !ended) printf("%s on %s: not recorded\n", name, element);
        SFEM_TEST_ASSERT(recorded == SFEM_SUCCESS && ended);
        SFEM_TEST_ASSERT(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
        SFEM_TEST_ASSERT(cudaGraphLaunch(exec, stream) == cudaSuccess);
        SFEM_TEST_ASSERT(cudaStreamSynchronize(stream) == cudaSuccess);
        SFEM_TEST_ASSERT(cudaGraphExecDestroy(exec) == cudaSuccess);
        SFEM_TEST_ASSERT(cudaGraphDestroy(graph) == cudaSuccess);

        auto   a = smesh::to_host(once), b = smesh::to_host(loop);
        real_t most = 0, apart = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            most  = std::max(most, std::abs(a->data()[i]));
            apart = std::max(apart, std::abs(a->data()[i] - b->data()[i]));
        }
        printf("%-42s %-6s largest %.3e, apart %.3e\n", name, element, (double)most, (double)apart);
        SFEM_TEST_ASSERT(std::isfinite(most) && most > 0);
        SFEM_TEST_ASSERT(apart <= 1e-10 * most);
        return SFEM_TEST_SUCCESS;
    }

    int check_all(const std::shared_ptr<Mesh> &mesh, const char *const element) {
        for (const char *name : {"GeneratedBodyForce",
                                 "GeneratedLinearElasticity",
                                 "GeneratedNeoHookeanOgden",
                                 "GeneratedStableNeoHookean",
                                 "GeneratedSaintVenantKirchhoff",
                                 "GeneratedModifiedMooneyRivlin"}) {
            SFEM_TEST_ASSERT(check(name, 3, mesh, element) == SFEM_TEST_SUCCESS);
        }
        return SFEM_TEST_SUCCESS;
    }
}  // namespace

int test_tet4() { return check_all(Mesh::create_tet4_cube(Communicator::world(), 4, 4, 4, 0, 0, 0, 1, 1, 1), "TET4"); }
int test_laplace() {
    return check("GeneratedLaplace", 1, Mesh::create_hex8_cube(Communicator::world(), 4, 4, 4, 0, 0, 0, 1, 1, 1), "HEX8");
}
int test_hex8() { return check_all(Mesh::create_hex8_cube(Communicator::world(), 4, 4, 4, 0, 0, 0, 1, 1, 1), "HEX8"); }
int test_tet10() {
    return check_all(promote_to(smesh::TET10, Mesh::create_tet4_cube(Communicator::world(), 3, 3, 3, 0, 0, 0, 1, 1, 1)), "TET10");
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_laplace);
    SFEM_RUN_TEST(test_tet4);
    SFEM_RUN_TEST(test_hex8);
    SFEM_RUN_TEST(test_tet10);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
