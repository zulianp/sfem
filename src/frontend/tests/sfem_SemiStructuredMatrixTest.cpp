// Semi-structured meshes of affine elements: the matrices, the diagonals and the energy of the generated operators against
// their product, level by level.  Their kernels walk a macro element's lattice, each by its own way through it.
#include "sfem_test.hpp"

#include <cmath>
#include <cstdio>
#include <memory>
#include <string>

#include "sfem_API.hpp"

using namespace sfem;

namespace {

    using Vec = SharedBuffer<real_t>;

    // Parallelepipeds: affine, and of no symmetry.
    std::shared_ptr<Mesh> sheared_box(const smesh::ElemType element, const int level) {
        auto comm = Communicator::self();
        auto mesh = element == smesh::HEX8 ? Mesh::create_hex8_cube(comm, 3, 2, 2) : Mesh::create_tet4_cube(comm, 3, 2, 2);
        auto p    = mesh->points()->data();
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            const geom_t x = p[0][i], y = p[1][i], z = p[2][i];
            p[0][i] = geom_t(1.25) * x + geom_t(0.25) * y;
            p[1][i] = y - geom_t(0.125) * z;
            p[2][i] = geom_t(0.75) * z + geom_t(0.125) * x;
        }
        return level > 1 ? smesh::to_semistructured(level, mesh, true, false) : mesh;
    }

    real_t difference(const Vec &a, const Vec &b) {
        real_t d = 0, m = 0;
        for (size_t i = 0; i < a->size(); ++i) {
            const real_t e = std::abs(a->data()[i] - b->data()[i]);
            if (!(e <= d)) d = e;  // also a NaN
            m = std::max(m, std::abs(a->data()[i]));
        }
        return d / m;
    }

    int check(const char *const name, const smesh::ElemType element, const int level, const int block_size) {
        auto space = FunctionSpace::create(sheared_box(element, level), block_size);
        auto f     = Function::create(space);
        auto op    = create_op(space, name, EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op && op->initialize() == SFEM_SUCCESS);
        op->set_option("ASSUME_AFFINE", true);
        f->add_operator(op);

        const ptrdiff_t n = space->n_dofs();
        auto            x = create_host_buffer<real_t>(n), h = create_host_buffer<real_t>(n), expected = create_host_buffer<real_t>(n),
             actual = create_host_buffer<real_t>(n);
        for (ptrdiff_t i = 0; i < n; ++i) {
            x->data()[i] = std::sin(real_t(1.7) * real_t(i));
            h->data()[i] = std::cos(real_t(3) * real_t(i) + 1);
        }
        SFEM_TEST_ASSERT(f->apply(x->data(), h->data(), expected->data()) == SFEM_SUCCESS);

        // The geometry is single precision, in every kernel the same numbers: what is left is rounding.
        const real_t tol = sfem::test::tol(1e-13, 2e-5);
        auto         A   = create_linear_operator(block_size == 1 ? "CRS" : "BSR", f, x, EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(A && A->apply(h->data(), actual->data()) == SFEM_SUCCESS);
        const real_t matrix = difference(expected, actual);

        // The diagonal, by products with unit vectors.
        auto diag = create_host_buffer<real_t>(n), unit = create_host_buffer<real_t>(n), entries = create_host_buffer<real_t>(n);
        SFEM_TEST_ASSERT(f->hessian_diag(x->data(), diag->data()) == SFEM_SUCCESS);
        for (ptrdiff_t i = 0; i < n; ++i) {
            auto column     = create_host_buffer<real_t>(n);
            unit->data()[i] = 1;
            SFEM_TEST_ASSERT(A->apply(unit->data(), column->data()) == SFEM_SUCCESS);
            entries->data()[i] = column->data()[i];
            unit->data()[i]    = 0;
        }
        const real_t diagonal = difference(entries, diag);

        // The energy of a quadratic form is half the product with its gradient.
        auto   gradient = create_host_buffer<real_t>(n);
        real_t energy = 0, half = 0;
        SFEM_TEST_ASSERT(f->gradient(x->data(), gradient->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(f->energy_merit(x->data(), &energy) == SFEM_SUCCESS);
        for (ptrdiff_t i = 0; i < n; ++i) half += x->data()[i] * gradient->data()[i] / 2;

        std::printf("%-26s %s level %d: matrix %.1e, diagonal %.1e, energy %.1e\n",
                    name,
                    type_to_string(element),
                    level,
                    double(matrix),
                    double(diagonal),
                    double(std::abs(energy - half) / half));
        SFEM_TEST_ASSERT(matrix <= tol);
        SFEM_TEST_ASSERT(diagonal <= tol);
        SFEM_TEST_ASSERT(std::abs(energy - half) <= tol * half);
        return SFEM_TEST_SUCCESS;
    }

    int check_levels(const char *const name, const smesh::ElemType element, const int block_size) {
        for (const int level : {1, 2, 3, 4, 8}) {
            // The matrix's diagonal is by unit vectors: few dofs at the highest level.
            if (level == 8 && block_size > 1) continue;
            const int ret = check(name, element, level, block_size);
            if (ret != SFEM_TEST_SUCCESS) return ret;
        }
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

int test_laplace_hex8() { return check_levels("GeneratedLaplace", smesh::HEX8, 1); }
int test_laplace_tet4() { return check_levels("GeneratedLaplace", smesh::TET4, 1); }
int test_elasticity_hex8() { return check_levels("GeneratedLinearElasticity", smesh::HEX8, 3); }
int test_elasticity_tet4() { return check_levels("GeneratedLinearElasticity", smesh::TET4, 3); }

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_laplace_hex8);
    SFEM_RUN_TEST(test_laplace_tet4);
    SFEM_RUN_TEST(test_elasticity_hex8);
    SFEM_RUN_TEST(test_elasticity_tet4);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
