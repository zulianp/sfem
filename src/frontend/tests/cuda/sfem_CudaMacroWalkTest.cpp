// The device's walks over macro elements (generated/cuda/macro_walk.cuh) against the host's: which one a kernel
// takes depends on the level, the element, the geometry and how many numbers a node has, so every output is
// compared at every level.  The numbers of macro elements leave warps and blocks partly filled.

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_test.hpp"

using namespace sfem;

namespace {
    constexpr int STEPS = 3;

    struct Case {
        smesh::ElemType  type;
        const char      *element;
        std::vector<int> levels;
    };

    struct Material {
        const char *op;
        int         block_size;
        bool        linear;  // the device assembles the matrices of macro elements in closed form
    };

    // Sheared, so that no entry of the geometry is zero; `curved` moves the nodes off that too.
    std::shared_ptr<Mesh> create_mesh(const smesh::ElemType type, const int level, const bool curved) {
        auto       comm = Communicator::self();
        const int  n[3] = {level > 8 ? 3 : 5, level > 8 ? 2 : 3, 2};
        const bool hex  = type == smesh::HEX8;
        auto mesh = hex ? Mesh::create_hex8_cube(comm, n[0], n[1], n[2]) : Mesh::create_tet4_cube(comm, n[0], n[1], n[2]);
        geom_t *const *const x = mesh->points()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            const double p[3] = {x[0][i], x[1][i], x[2][i]};
            const double by   = curved ? 0.02 : 0;
            x[0][i]           = geom_t(p[0] + 0.3 * p[1] + 0.2 * p[2] + by * std::sin(7. * i));
            x[1][i]           = geom_t(p[1] + 0.4 * p[2] + by * std::sin(5. * i));
            x[2][i]           = geom_t(p[2] + by * std::sin(3. * i));
        }
        return level > 1 ? smesh::to_semistructured(level, mesh, true, false) : mesh;
    }

    struct Output {
        const char         *name;
        std::vector<real_t> of[2];
    };

    // Every output of the operator in one space.
    int evaluate(const Material              &material,
                 const std::shared_ptr<Mesh> &mesh,
                 const bool                   affine,
                 const bool                   matrix,
                 const int                    device,
                 std::vector<Output>         &outputs) {
        const auto      where = device ? EXECUTION_SPACE_DEVICE : EXECUTION_SPACE_HOST;
        const int       bs    = material.block_size;
        auto            space = FunctionSpace::create(mesh, bs);
        const ptrdiff_t n = space->n_dofs(), n_blocks = n / bs;

        auto op = create_op(space, material.op, where);
        SFEM_TEST_ASSERT(op != nullptr);
        op->set_option("ASSUME_AFFINE", affine);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);

        auto x = create_host_buffer<real_t>(n), h = create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) {
            x->data()[i] = 0.002 * std::sin(real_t(i));
            h->data()[i] = 0.002 * std::cos(real_t(3 * i));
        }
        if (device) {
            x = smesh::to_device(x);
            h = smesh::to_device(h);
        }

        const real_t steps[STEPS] = {-0.5, 0.25, 1};
        const int    n_symmetric  = bs * (bs + 1) / 2;
        const auto   add          = [&](const char *const name, const ptrdiff_t size, const bool on_host, const auto &call) {
            auto out = create_buffer<real_t>(size, on_host ? EXECUTION_SPACE_HOST : where);
            if (call(out->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            if (device && !on_host) out = smesh::to_host(out);
            auto at = std::find_if(outputs.begin(), outputs.end(), [&](const Output &o) { return std::string(o.name) == name; });
            if (at == outputs.end()) at = outputs.insert(at, Output{name, {}});
            at->of[device].assign(out->data(), out->data() + size);
            return SFEM_SUCCESS;
        };
        const real_t *const u = x->data(), *const d = h->data();
        SFEM_TEST_ASSERT(op->update(u) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(add("value", 1, true, [&](real_t *const out) { return op->value(u, out); }) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(add("value_steps", STEPS, true, [&](real_t *const out) { return op->value_steps(u, d, STEPS, steps, out); }) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(add("gradient", n, false, [&](real_t *const out) { return op->gradient(u, out); }) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(add("apply", n, false, [&](real_t *const out) { return op->apply(u, d, out); }) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(add("diag", n, false, [&](real_t *const out) { return op->hessian_diag(u, out); }) == SFEM_SUCCESS);
        if (bs > 1) {
            SFEM_TEST_ASSERT(add("block_diag", n_blocks * n_symmetric, false, [&](real_t *const out) {
                                 return op->hessian_block_diag_sym(u, out);
                             }) == SFEM_SUCCESS);
        }
        if (matrix) {
            auto graph  = space->element_node_graph();
            auto rowptr = graph->rowptr();
            auto colidx = graph->colidx();
            if (device) {
                rowptr = smesh::to_device(rowptr);
                colidx = smesh::to_device(colidx);
            }
            SFEM_TEST_ASSERT(add("bsr", (ptrdiff_t)colidx->size() * bs * bs, false, [&](real_t *const out) {
                                 return op->hessian_bsr(u, rowptr->data(), colidx->data(), out);
                             }) == SFEM_SUCCESS);
        }
        return SFEM_TEST_SUCCESS;
    }

    int check(const Material &material, const Case &c, const int level, const bool affine, real_t &largest) {
        auto                mesh = create_mesh(c.type, level, !affine);
        std::vector<Output> outputs;
        for (int device = 0; device < 2; ++device) {
            SFEM_TEST_ASSERT(evaluate(material, mesh, affine, level == 1 || (affine && material.linear), device, outputs) == SFEM_TEST_SUCCESS);
        }
        int failed = 0;
        for (const auto &o : outputs) {
            SFEM_TEST_ASSERT(o.of[0].size() == o.of[1].size());
            real_t most = 0, apart = 0;
            for (size_t i = 0; i < o.of[0].size(); ++i) {
                most  = std::max(most, std::abs(o.of[0][i]));
                apart = std::max(apart, std::abs(o.of[0][i] - o.of[1][i]));
            }
            const bool ok = std::isfinite(most) && most > 0 && apart <= sfem::test::tol(1e-11, 1e-4) * most;
            largest       = std::max(largest, apart / most);
            if (!ok) {
                printf("%s %s level %d %s: %s apart by %.2e of %.2e\n", material.op, c.element, level, affine ? "affine" : "isoparametric", o.name, (double)apart, (double)most);
                ++failed;
            }
        }
        return failed;
    }

    int test_walks_agree_with_the_host() {
        const Material materials[] = {
                {"GeneratedLaplace", 1, true}, {"GeneratedLinearElasticity", 3, true}, {"GeneratedNeoHookeanOgden", 3, false}};
        const Case     cases[]     = {{smesh::HEX8, "HEX8", {1, 2, 3, 4, 5, 6, 8, 16}}, {smesh::TET4, "TET4", {1, 2, 3, 4, 5, 6, 7, 8}}};
        int            failed      = 0;
        for (const auto &material : materials) {
            for (const auto &c : cases) {
                for (const bool affine : {true, false}) {
                    if (!affine && c.type == smesh::TET4) continue;  // always affine
                    real_t largest = 0;
                    for (const int level : c.levels) failed += check(material, c, level, affine, largest);
                    printf("%-28s %-5s %-13s largest difference %.2e\n", material.op, c.element, affine ? "affine" : "isoparametric", (double)largest);
                }
            }
        }
        SFEM_TEST_ASSERT(failed == 0);
        return SFEM_TEST_SUCCESS;
    }
}  // namespace

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_walks_agree_with_the_host);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
