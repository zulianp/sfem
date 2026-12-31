// Laplace on semi-structured meshes, whose kernels take a macro element as a whole, against the same micro
// elements as a mesh of their own: product, diagonal, energy, assembled matrix, on hexahedra and on tetrahedra
// that have each their own shape, with a coefficient per block, by one metric per macro element
// (ASSUME_AFFINE) and without. Then the device against the host, and which meshes have affine macro elements.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_test.hpp"
#include "smesh_semistructured.hpp"

using namespace sfem;

namespace {

    // Two blocks. The boxes' tetrahedra come in a few shapes: moved nodes give each its own. An affine map
    // leaves the hexahedra parallelepipeds.
    std::shared_ptr<Mesh> macro_mesh(const smesh::ElemType type) {
        auto            mesh   = type == smesh::HEX8 ? Mesh::create_hex8_cube(Communicator::self(), 3, 2, 2, 0, 0, 0, 1.5, 1, 1)
                                                     : Mesh::create_tet4_cube(Communicator::self(), 3, 2, 2, 0, 0, 0, 1.5, 1, 1);
        const ptrdiff_t n      = mesh->n_elements() / 3;
        auto            picked = create_host_buffer<smesh::element_idx_t>(n);
        for (ptrdiff_t e = 0; e < n; ++e) picked->data()[e] = smesh::element_idx_t(3 * e);
        if (mesh->split_block(picked, "right") != SFEM_SUCCESS) return nullptr;
        auto p = mesh->points()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            const real_t x = p[0][i], y = p[1][i], z = p[2][i];
            if (type == smesh::HEX8) {
                p[0][i] = geom_t(x + 0.25 * y - 0.125 * z);
                p[1][i] = geom_t(0.5 * y + 0.25 * z);
                p[2][i] = geom_t(z + 0.125 * x);
            } else {
                p[0][i] = geom_t(x + 0.05 * std::sin(3 * y + z));
                p[1][i] = geom_t(y + 0.05 * std::sin(2 * x - z));
                p[2][i] = geom_t(z + 0.05 * x * y);
            }
        }
        return mesh;
    }

    std::shared_ptr<Op> laplacian(const std::shared_ptr<FunctionSpace> &fs,
                                  const bool                            affine,
                                  const ExecutionSpace                  es) {
        auto op = create_op(fs, "Laplace", es);
        if (!op) return nullptr;
        op->set_option("ASSUME_AFFINE", affine);
        if (op->initialize() != SFEM_SUCCESS) return nullptr;
        op->set_value_in_block("", "kappa", 0.5);
        op->set_value_in_block("right", "kappa", 3);
        return op;
    }

    SharedBuffer<real_t> field(const Mesh &mesh) {
        auto       ret = create_host_buffer<real_t>(mesh.n_nodes());
        const auto p   = mesh.points()->data();
        for (ptrdiff_t i = 0; i < mesh.n_nodes(); ++i) {
            ret->data()[i] = p[0][i] * p[0][i] + 0.25 * p[1][i] - p[1][i] * p[2][i] + 0.03125 * ((i * 17 + 3) % 29);
        }
        return ret;
    }

    SharedBuffer<real_t> on_host(const SharedBuffer<real_t> &x) {
#ifdef SFEM_ENABLE_CUDA
        return smesh::to_host(x);
#else
        return x;
#endif
    }

    /// The largest difference, relative to the largest entry of `b`.
    real_t distance(const SharedBuffer<real_t> &a, const SharedBuffer<real_t> &b) {
        real_t off = 0, size = 0;
        for (size_t i = 0; i < b->size(); ++i) {
            if (!std::isfinite(a->data()[i])) return INFINITY;
            off  = std::max(off, std::abs(a->data()[i] - b->data()[i]));
            size = std::max(size, std::abs(b->data()[i]));
        }
        return off / size;
    }

    struct Results {
        SharedBuffer<real_t> product, diagonal;
        real_t               energy{0};
    };

    int evaluate(const std::shared_ptr<Op> &op, const SharedBuffer<real_t> &x, const ExecutionSpace es, Results &r) {
        if (!op) return SFEM_FAILURE;
        auto in       = x;
        auto product  = create_buffer<real_t>(x->size(), es);
        auto diagonal = create_buffer<real_t>(x->size(), es);
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) in = smesh::to_device(x);
#endif
        r.energy = 0;
        if (op->apply(nullptr, in->data(), product->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
        if (op->hessian_diag(nullptr, diagonal->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
        if (op->value(in->data(), &r.energy) != SFEM_SUCCESS) return SFEM_FAILURE;
        r.product  = es == EXECUTION_SPACE_DEVICE ? on_host(product) : product;
        r.diagonal = es == EXECUTION_SPACE_DEVICE ? on_host(diagonal) : diagonal;
        return SFEM_SUCCESS;
    }

    SharedBuffer<real_t> assembled_product(const std::shared_ptr<FunctionSpace> &fs,
                                           const std::shared_ptr<Op>            &op,
                                           const SharedBuffer<real_t>           &x,
                                           const ExecutionSpace                  es) {
        auto graph  = fs->dof_to_dof_graph();
        auto rowptr = graph->rowptr();
        auto colidx = graph->colidx();
        auto values = create_buffer<real_t>(graph->nnz(), es);
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            rowptr = smesh::to_device(rowptr);
            colidx = smesh::to_device(colidx);
        }
#endif
        if (!op || op->hessian_crs(nullptr, rowptr->data(), colidx->data(), values->data()) != SFEM_SUCCESS) return nullptr;
        if (es == EXECUTION_SPACE_DEVICE) values = on_host(values);
        auto ret = create_host_buffer<real_t>(x->size());
        for (ptrdiff_t i = 0; i < ptrdiff_t(x->size()); ++i) {
            for (count_t k = graph->rowptr()->data()[i]; k < graph->rowptr()->data()[i + 1]; ++k) {
                ret->data()[i] += values->data()[k] * x->data()[graph->colidx()->data()[k]];
            }
        }
        return ret;
    }

}  // namespace

// The metric and the coordinates are of single precision: so far do the two agree.
int test_operator() {
    for (const auto type : {smesh::HEX8, smesh::TET4}) {
        for (const int level : {2, 3, 4, 6, 8, 16}) {
            auto mesh = smesh::to_semistructured(level, macro_mesh(type), true, false);
            auto fs   = FunctionSpace::create(mesh, 1);
            auto x    = field(*mesh);
            SFEM_TEST_ASSERT(affine_macro_elements(*mesh));
            // The matrix couples the nodes of a micro element, not those of a macro element.
            auto linear = smesh::ss_to_linear(mesh);
            for (size_t b = 0; b < mesh->n_blocks(); ++b) linear->block(b)->set_name(mesh->block(b)->name());
            SFEM_TEST_ASSERT(fs->dof_to_dof_graph()->nnz() == linear->node_to_node_graph()->nnz());

            Results micro, macro;
            SFEM_TEST_ASSERT(evaluate(laplacian(FunctionSpace::create(linear, 1), false, EXECUTION_SPACE_HOST),
                                      x,
                                      EXECUTION_SPACE_HOST,
                                      micro) == SFEM_SUCCESS);
            for (const bool affine : {false, true}) {
                auto op = laplacian(fs, affine, EXECUTION_SPACE_HOST);
                SFEM_TEST_ASSERT(evaluate(op, x, EXECUTION_SPACE_HOST, macro) == SFEM_SUCCESS);
                const real_t product = distance(macro.product, micro.product), diagonal = distance(macro.diagonal, micro.diagonal);
                const real_t energy = std::abs(macro.energy / micro.energy - 1);
                printf("%s level %2d%s: product %.1e, diagonal %.1e, energy %.1e",
                       smesh::type_to_string(type),
                       level,
                       affine ? ", affine" : "",
                       product,
                       diagonal,
                       energy);
                SFEM_TEST_ASSERT(product < 1e-5 && diagonal < 1e-5 && energy < 1e-5);

                if (level <= 8) {
                    auto assembled = assembled_product(fs, op, x, EXECUTION_SPACE_HOST);
                    SFEM_TEST_ASSERT(assembled != nullptr);
                    const real_t matrix = distance(assembled, macro.product);
                    printf(", matrix %.1e", matrix);
                    SFEM_TEST_ASSERT(matrix < 1e-5);
                }

#ifdef SFEM_ENABLE_CUDA
                Results device;
                auto    gpu = laplacian(fs, affine, EXECUTION_SPACE_DEVICE);
                SFEM_TEST_ASSERT(evaluate(gpu, x, EXECUTION_SPACE_DEVICE, device) == SFEM_SUCCESS);
                const real_t d_product  = distance(device.product, macro.product),
                             d_diagonal = distance(device.diagonal, macro.diagonal);
                const real_t d_energy   = std::abs(device.energy / macro.energy - 1);
                printf("; device %.1e, %.1e, %.1e", d_product, d_diagonal, d_energy);
                SFEM_TEST_ASSERT(d_product < sfem::test::tol(1e-6, 5e-6) && d_diagonal < sfem::test::tol(1e-6, 5e-6) && d_energy < sfem::test::tol(1e-6, 2e-5));
                if (level <= 8) {
                    auto assembled = assembled_product(fs, gpu, x, EXECUTION_SPACE_DEVICE);
                    SFEM_TEST_ASSERT(assembled != nullptr);
                    const real_t matrix = distance(assembled, macro.product);
                    printf(", matrix %.1e", matrix);
                    SFEM_TEST_ASSERT(matrix < 1e-5);
                }
#endif
                printf("\n");
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// The operator of a level is that of a space made at this level, its coefficients with it.
int test_levels() {
    std::vector<ExecutionSpace> spaces{EXECUTION_SPACE_HOST};
#ifdef SFEM_ENABLE_CUDA
    spaces.push_back(EXECUTION_SPACE_DEVICE);
#endif
    for (const auto es : spaces) {
        for (const auto type : {smesh::HEX8, smesh::TET4}) {
            auto fine = FunctionSpace::create(smesh::to_semistructured(8, macro_mesh(type), true, false), 1);
            auto op   = laplacian(fine, true, es);
            SFEM_TEST_ASSERT(op != nullptr);
            for (const int level : {4, 2, 1}) {
                auto fs = fine->derefine(level);
                auto x  = field(*fs->mesh());

                Results derefined, made;
                SFEM_TEST_ASSERT(evaluate(op->derefine(fs), x, es, derefined) == SFEM_SUCCESS);
                SFEM_TEST_ASSERT(evaluate(laplacian(fs, true, es), x, es, made) == SFEM_SUCCESS);
                SFEM_TEST_ASSERT(distance(derefined.product, made.product) < sfem::test::tol(1e-12, 3e-7));
                SFEM_TEST_ASSERT(distance(derefined.diagonal, made.diagonal) < sfem::test::tol(1e-12, 3e-7));
                auto assembled = assembled_product(fs, op->derefine(fs), x, es);
                SFEM_TEST_ASSERT(assembled && distance(assembled, made.product) < 1e-5);
            }
        }
    }
    return SFEM_TEST_SUCCESS;
}

// Hexahedra that are no parallelepipeds, and nodes moved after the refinement.
int test_affine() {
    auto hex = macro_mesh(smesh::HEX8);
    hex->points()->data()[0][0] -= geom_t(0.1);
    SFEM_TEST_ASSERT(!affine_macro_elements(*smesh::to_semistructured(4, hex, true, false)));
    // HEX8 is a macro element of level 1.
    SFEM_TEST_ASSERT(!affine_macro_elements(*hex));
    SFEM_TEST_ASSERT(affine_macro_elements(*macro_mesh(smesh::HEX8)));

    for (const auto type : {smesh::HEX8, smesh::TET4}) {
        auto mesh = smesh::to_semistructured(4, macro_mesh(type), true, false);
        SFEM_TEST_ASSERT(affine_macro_elements(*mesh));
        auto p = mesh->points()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) p[2][i] += geom_t(0.05 * p[0][i] * p[0][i]);
        SFEM_TEST_ASSERT(!affine_macro_elements(*mesh));

        // A layer of a millionth of its width: its heights are precise to theirs, not to the width.
        auto layer = smesh::to_semistructured(4, macro_mesh(type), true, false);
        auto q     = layer->points()->data();
        for (ptrdiff_t i = 0; i < layer->n_nodes(); ++i) q[2][i] *= geom_t(1e-6);
        SFEM_TEST_ASSERT(affine_macro_elements(*layer));
        for (ptrdiff_t i = 0; i < layer->n_nodes(); ++i) q[2][i] += geom_t(0.05e-6 * q[0][i] * q[0][i]);
        SFEM_TEST_ASSERT(!affine_macro_elements(*layer));
    }
    return SFEM_TEST_SUCCESS;
}

// The affine kernels are given where they compute the same: on a box, not where a node of it is moved.
int test_assume_affine_where_exact() {
    for (const int level : {1, 4}) {
        for (const bool moved : {false, true}) {
            auto mesh = macro_mesh(smesh::HEX8);
            if (moved) mesh->points()->data()[0][0] -= geom_t(0.1);
            auto            fs = FunctionSpace::create(level > 1 ? smesh::to_semistructured(level, mesh, true, false) : mesh, 1);
            const ptrdiff_t n  = fs->n_dofs();
            auto            x  = create_host_buffer<real_t>(n);
            const auto      points = fs->mesh()->points()->data();
            for (ptrdiff_t i = 0; i < n; ++i) x->data()[i] = std::sin(3 * points[0][i]) * points[1][i] + points[2][i];
            SharedBuffer<real_t> y[3];
            bool                 given = false;
            for (int k = 0; k < 3; ++k) {
                auto op = create_op(fs, "Laplace", EXECUTION_SPACE_HOST);
                SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
                if (k == 1) given = assume_affine_where_exact(*op, *fs);
                if (k == 2) op->set_option("ASSUME_AFFINE", true);
                y[k] = create_host_buffer<real_t>(n);
                SFEM_TEST_ASSERT(op->apply(nullptr, x->data(), y[k]->data()) == SFEM_SUCCESS);
            }
            SFEM_TEST_ASSERT(given == !moved);
            double apart = 0, largest = 0, affine = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                largest = std::max(largest, std::abs(double(y[0]->data()[i])));
                apart   = std::max(apart, std::abs(double(y[1]->data()[i]) - y[0]->data()[i]));
                affine  = std::max(affine, std::abs(double(y[2]->data()[i]) - y[0]->data()[i]));
            }
            printf("  level %d%s: %.1e from the isoparametric product, the affine one %.1e\n",
                   level,
                   moved ? ", a node moved" : "",
                   apart / largest,
                   affine / largest);
            SFEM_TEST_ASSERT(apart <= (moved ? 0 : 1e-5) * largest);
            if (moved) SFEM_TEST_ASSERT(affine > 1e-3 * largest);
        }
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_operator);
    SFEM_RUN_TEST(test_levels);
    SFEM_RUN_TEST(test_affine);
    SFEM_RUN_TEST(test_assume_affine_where_exact);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
