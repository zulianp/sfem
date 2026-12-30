// The device BSR diagonal kernel against the host one, on a tangent assembled on the host (no
// generated operator assembles a BSR tangent on the device in 3D yet).

#include <algorithm>
#include <cmath>

#include "../sfem_elasticity_test_problem.hpp"
#include "sfem_BDF2Scheme.hpp"
#include "sfem_BSRTangent.hpp"
#include "sfem_BSR_cuda.hpp"
#include "sfem_InexactOptions.hpp"
#include "sfem_node_graph_cuda.hpp"
#include "sfem_test.hpp"

using namespace sfem;

int test_device_diagonal_matches_host() {
    auto p = test::make_cube_problem("NeoHookeanOgden", 3, real_t(0.1));

    const geom_t *const *const xyz = p.mesh->points()->data();
    real_t *const              x   = p.x->data();
    for (ptrdiff_t i = 0; i < p.mesh->n_nodes(); ++i) {
        x[i * 3 + 1] += real_t(0.03) * xyz[0][i];
        x[i * 3 + 2] -= real_t(0.02) * xyz[0][i] * xyz[1][i];
    }
    p.f->apply_constraints(x);

    auto tangent = BSRTangent::create(p.f, EXECUTION_SPACE_HOST);
    SFEM_TEST_ASSERT(tangent->assemble(x) == SFEM_SUCCESS);

    const ptrdiff_t rows = tangent->block_rows();
    const int       bs   = tangent->block_size();
    const ptrdiff_t nnz  = tangent->rowptr()[rows];

    auto rowptr = create_host_buffer<count_t>(rows + 1);
    auto colidx = create_host_buffer<idx_t>(nnz);
    auto values = create_host_buffer<real_t>(nnz * bs * bs);
    std::copy(tangent->rowptr(), tangent->rowptr() + rows + 1, rowptr->data());
    std::copy(tangent->colidx(), tangent->colidx() + nnz, colidx->data());
    const real_t *const h_values = static_cast<const real_t *>(tangent->values());
    std::copy(h_values, h_values + nnz * bs * bs, values->data());

    auto h_diag = create_host_buffer<real_t>(rows * bs);
    SFEM_TEST_ASSERT(tangent->diagonal(h_diag->data()) == SFEM_SUCCESS);

    auto d_rowptr = smesh::to_device(rowptr);
    auto d_colidx = smesh::to_device(colidx);
    auto d_values = smesh::to_device(values);
    auto d_diag   = create_buffer<real_t>(rows * bs, EXECUTION_SPACE_DEVICE);
    SFEM_TEST_ASSERT(
            d_bsr_extract_diagonal(rows, bs, d_rowptr->data(), d_colidx->data(), d_values->data(), d_diag->data(), nullptr) ==
            SFEM_SUCCESS);
    auto from_device = smesh::to_host(d_diag);

    for (ptrdiff_t i = 0; i < rows * bs; ++i) {
        SFEM_TEST_ASSERT(h_diag->data()[i] != 0);
        SFEM_TEST_ASSERT(from_device->data()[i] == h_diag->data()[i]);
    }

    // The packed diagonal blocks.
    {
        const ptrdiff_t n        = rows * (bs * (bs + 1) / 2);
        auto            h_blocks = create_host_buffer<real_t>(n);
        auto            d_blocks = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(tangent->block_diagonal_sym(h_blocks->data()) == SFEM_SUCCESS);
        const int status = d_bsr_extract_block_diagonal_sym(
                rows, bs, d_rowptr->data(), d_colidx->data(), d_values->data(), d_blocks->data(), nullptr);
        SFEM_TEST_ASSERT(status == SFEM_SUCCESS);
        auto from_device = smesh::to_host(d_blocks);
        for (ptrdiff_t i = 0; i < n; ++i) SFEM_TEST_ASSERT(from_device->data()[i] == h_blocks->data()[i]);
    }

    // The product, against the host's.
    {
        const ptrdiff_t n = rows * bs;
        auto            v = create_host_buffer<real_t>(n);
        auto            y = create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) v->data()[i] = std::sin(real_t(0.3 * i));
        tangent->op()->apply(v->data(), y->data());
        auto d_v = smesh::to_device(v);
        auto d_y = create_buffer<real_t>(n, EXECUTION_SPACE_DEVICE);
        const int product_status = d_bsr_spmv_native<count_t, idx_t, real_t, real_t>(
                rows, bs, d_rowptr->data(), d_colidx->data(), d_values->data(), real_t(0), d_v->data(), d_y->data(), nullptr);
        SFEM_TEST_ASSERT(product_status == SFEM_SUCCESS);
        auto   from_device = smesh::to_host(d_y);
        real_t worst = 0, scale = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            worst = std::max(worst, std::abs(from_device->data()[i] - y->data()[i]));
            scale = std::max(scale, std::abs(y->data()[i]));
        }
        printf("  product: worst relative difference %.3g\n", (double)(worst / scale));
        SFEM_TEST_ASSERT(worst <= sfem::test::tol(1e-14, 9e-7) * scale);
    }

    // The largest absolute row sum, and the diagonal shifted by a fraction of a reference.
    const real_t h_sum = tangent->max_abs_row_sum();
    const real_t d_sum = d_bsr_max_abs_row_sum<count_t, idx_t, real_t, real_t>(
            rows, bs, d_rowptr->data(), d_colidx->data(), d_values->data(), nullptr, nullptr);
    printf("  max |row| sum: host %.17g, device %.17g\n", (double)h_sum, (double)d_sum);
    SFEM_TEST_ASSERT(h_sum > 0 && std::abs(h_sum - d_sum) <= 1e-14 * h_sum);

    SFEM_TEST_ASSERT(tangent->shift_diagonal(real_t(0.25), h_diag->data()) == SFEM_SUCCESS);
    const int shifted_status = d_bsr_shift_diagonal<count_t, idx_t, real_t, real_t>(
            rows, bs, d_rowptr->data(), d_colidx->data(), real_t(0.25), d_diag->data(), d_values->data(), nullptr);
    SFEM_TEST_ASSERT(shifted_status == SFEM_SUCCESS);
    auto shifted = smesh::to_host(d_values);
    for (ptrdiff_t i = 0; i < nnz * bs * bs; ++i) {
        SFEM_TEST_ASSERT(shifted->data()[i] == static_cast<const real_t *>(tangent->values())[i]);
    }
    return SFEM_TEST_SUCCESS;
}

// The tangent from the blocks that the function stored (Function::hessian_bsr, stored) against the assembled one, with a
// time scheme's inertia, which the store leaves out, and constraints. Points' tangents are no blocks: it is assembled.
static int from_stored_blocks(const ExecutionSpace es) {
    const auto where = es == EXECUTION_SPACE_DEVICE ? smesh::MEMORY_SPACE_DEVICE : smesh::MEMORY_SPACE_HOST;
    for (const bool tetrahedra : {true, false}) {
        auto p      = test::make_cube_problem("NeoHookeanOgden", 5, real_t(0.05), es, tetrahedra);
        auto scheme = std::make_shared<BDF2Scheme>(p.fs, es);
        scheme->set_density(1000);
        SFEM_TEST_ASSERT(scheme->initialize() == SFEM_SUCCESS);
        scheme->begin_step(0, real_t(0.1));
        const auto with_scheme = std::dynamic_pointer_cast<TimeSteppable>(p.op);
        SFEM_TEST_ASSERT(with_scheme != nullptr);
        const auto tangent = BSRTangent::create(p.f, es, sizeof(float));
        const auto values  = [&](const bool stored) {
            const auto shown = smesh::Buffer<float>::own(
                    tangent->graph()->nnz() * 9, static_cast<float *>(tangent->values()), [](void *) {}, where);
            if (tangent->assemble(p.x->data(), stored) != SFEM_SUCCESS) return SharedBuffer<float>();
            if (es == EXECUTION_SPACE_DEVICE) return smesh::to_host(shown);
            const auto copy = smesh::create_host_buffer<float>(shown->size());
            std::copy_n(shown->data(), shown->size(), copy->data());
            return copy;
        };
        const auto apart = [](const SharedBuffer<float> &a, const SharedBuffer<float> &b) {
            double most = 0, largest = 0;
            for (size_t i = 0; i < b->size(); ++i) {
                most    = std::max(most, std::abs(double(a->data()[i]) - b->data()[i]));
                largest = std::max(largest, std::abs(double(b->data()[i])));
            }
            return most / largest;
        };
        const auto material = values(false);
        with_scheme->set_time_scheme(scheme);
        const auto assembled = values(false);
        SFEM_TEST_ASSERT(material && assembled && apart(material, assembled) > 1e-2);
        for (const char *const store : {"bsr", "points"}) {
            p.f->set_inexact_options(InexactOptions::from_strings(store, "f16"));
            SFEM_TEST_ASSERT(p.f->inexact_update(p.x->data()) == SFEM_SUCCESS);
            const auto   from_stored = values(true);
            const double difference  = from_stored ? apart(from_stored, assembled) : 1;
            printf("  %s, %s, %s: %.1e from the assembled one, the inertia %.1e of it\n",
                   es == EXECUTION_SPACE_DEVICE ? "device" : "host",
                   tetrahedra ? "TET4" : "HEX8",
                   store,
                   difference,
                   apart(material, assembled));
            SFEM_TEST_ASSERT(difference < (store[0] == 'b' ? 2e-3 : 1e-6));
            SFEM_TEST_ASSERT(store[0] != 'b' || difference > 0);
        }
    }
    return SFEM_TEST_SUCCESS;
}

int test_from_stored_blocks() {
    SFEM_TEST_ASSERT(from_stored_blocks(EXECUTION_SPACE_HOST) == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(from_stored_blocks(EXECUTION_SPACE_DEVICE) == SFEM_TEST_SUCCESS);
    return SFEM_TEST_SUCCESS;
}

// The node graph built on the device against the host's: the same rows, the same columns in the same order.
static int graphs_agree(const std::shared_ptr<FunctionSpace> &fs, const char *const name) {
    const auto device = fs->element_node_graph(EXECUTION_SPACE_DEVICE);
    SFEM_TEST_ASSERT(device && device->rowptr()->mem_space() == smesh::MEMORY_SPACE_DEVICE);
    SFEM_TEST_ASSERT(fs->element_node_graph(EXECUTION_SPACE_DEVICE) == device);
    const auto host   = fs->element_node_graph();
    const auto rowptr = smesh::to_host(device->rowptr());
    const auto colidx = smesh::to_host(device->colidx());
    printf("  %s: %td nodes, %td entries\n", name, host->n_nodes(), host->nnz());
    SFEM_TEST_ASSERT(device->n_nodes() == host->n_nodes() && device->nnz() == host->nnz());
    SFEM_TEST_ASSERT(std::equal(rowptr->data(), rowptr->data() + rowptr->size(), host->rowptr()->data()));
    SFEM_TEST_ASSERT(std::equal(colidx->data(), colidx->data() + colidx->size(), host->colidx()->data()));
    return SFEM_TEST_SUCCESS;
}

int test_device_node_graph() {
    auto       comm = sfem::Communicator::world();
    const auto on   = [&](const std::shared_ptr<smesh::Mesh> &mesh, const char *const name) {
        return graphs_agree(FunctionSpace::create(mesh, 1), name);
    };
    const auto tets = smesh::Mesh::create_tet4_cube(comm, 7, 6, 5);
    SFEM_TEST_ASSERT(on(smesh::Mesh::create_hex8_cube(comm, 9, 8, 7), "HEX8") == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(on(tets, "TET4") == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(on(smesh::promote_to(smesh::TET10, tets), "TET10") == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(on(smesh::Mesh::create_square(comm, smesh::TRI3, 13, 11), "TRI3") == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(on(smesh::Mesh::create_hex8_checkerboard_cube(comm, 4, 4, 4), "two blocks") == SFEM_TEST_SUCCESS);
    SFEM_TEST_ASSERT(on(smesh::Mesh::create_hex8_tet4_cube(comm, 6, 5, 4), "HEX8 and TET4") == SFEM_TEST_SUCCESS);

    // Renumbered by the packing: the graph of the numbering before is not returned again.
    {
        auto       fs     = FunctionSpace::create(smesh::Mesh::create_hex8_cube(comm, 8, 8, 8), 3);
        const auto before = fs->element_node_graph(EXECUTION_SPACE_DEVICE);
        SFEM_TEST_ASSERT(fs->initialize_packed_mesh() == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(fs->element_node_graph(EXECUTION_SPACE_DEVICE) != before);
        SFEM_TEST_ASSERT(graphs_agree(fs, "packed") == SFEM_TEST_SUCCESS);
    }

    // Semi-structured: of the micro elements (the host's), then of whole elements of high order.
    {
        auto mesh = smesh::to_semistructured(3, smesh::Mesh::create_hex8_cube(comm, 4, 4, 4));
        SFEM_TEST_ASSERT(on(mesh, "micro elements") == SFEM_TEST_SUCCESS);
        auto fs = FunctionSpace::create(mesh, 1);
        fs->set_semi_structured_basis(FunctionSpace::SemiStructuredBasis::HIGH_ORDER);
        SFEM_TEST_ASSERT(graphs_agree(fs, "high order") == SFEM_TEST_SUCCESS);
    }
    return SFEM_TEST_SUCCESS;
}

// A node with more neighbours than fit in shared memory: no graph, not a wrong one.
int test_device_node_graph_too_wide() {
    const ptrdiff_t n        = 100000;
    auto            elements = create_host_buffer<idx_t>(2, n);
    for (ptrdiff_t e = 0; e < n; ++e) {
        elements->data()[0][e] = 0;
        elements->data()[1][e] = idx_t(e + 1);
    }
    const auto on_device = smesh::to_device(elements);
    SFEM_TEST_ASSERT(!d_node_graph(n + 1, {{2, n, on_device->data()}}, default_device_stream()));
    // Fewer, which do fit.
    const ptrdiff_t few   = 4000;
    const auto      graph = d_node_graph(few + 1, {{2, few, on_device->data()}}, default_device_stream());
    SFEM_TEST_ASSERT(graph && graph->nnz() == 3 * few + 1);
    const auto colidx = smesh::to_host(graph->colidx());
    for (ptrdiff_t i = 0; i <= few; ++i) SFEM_TEST_ASSERT(colidx->data()[i] == i);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_device_diagonal_matches_host);
    SFEM_RUN_TEST(test_from_stored_blocks);
    SFEM_RUN_TEST(test_device_node_graph);
    SFEM_RUN_TEST(test_device_node_graph_too_wide);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
