// The stable Neo-Hookean operator, psi = mu/2 (F:F - 3) + lmbda/2 (J - 1 - mu/lmbda)^2 - mu^2 / (2 lmbda).
//
//   1. Under a homogeneous deformation its energy is the volume times psi(F), also flattened (J = 0) and
//      inverted (J < 0), on every element it is generated for.
//   2. The rest state is free of stress.
//   3. On a field that inverts elements the gradient is the energy's, the apply the gradient's, and the
//      assembled tangent applies like the apply.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_BSR.hpp"
#include "sfem_Function.hpp"
#include "sfem_test.hpp"

namespace {

    const real_t test_mu    = 0.7;
    const real_t test_lmbda = 2.3;

    void fill_pseudo_random(const ptrdiff_t n, const real_t scale, real_t *const x, uint64_t state = 0x9e3779b97f4a7c15ull) {
        for (ptrdiff_t i = 0; i < n; ++i) {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            x[i] = scale * (real_t)((double)(state >> 11) / (double)(1ull << 53) - 0.5);
        }
    }

    real_t relative_difference(const ptrdiff_t n, const real_t *const a, const real_t *const b) {
        real_t diff = 0, norm = 0;
        for (ptrdiff_t i = 0; i < n; i++) {
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) return 1e30;
            diff = std::max(diff, std::abs(a[i] - b[i]));
            norm = std::max(norm, std::abs(b[i]));
        }
        return norm > 0 ? diff / norm : diff;
    }

    /// The unit cube, its interior nodes moved (TET10: promoted from the distorted TET4 mesh).
    std::shared_ptr<sfem::FunctionSpace> space(const smesh::ElemType element) {
        const int n    = 3;
        auto      comm = sfem::Communicator::world();
        auto      mesh = element == smesh::HEX8 ? sfem::Mesh::create_hex8_cube(comm, n, n, n, 0, 0, 0, 1, 1, 1)
                                                : sfem::Mesh::create_tet4_cube(comm, n, n, n, 0, 0, 0, 1, 1, 1);
        auto                points = mesh->points()->data();
        std::vector<real_t> offset(mesh->n_nodes() * 3);
        fill_pseudo_random((ptrdiff_t)offset.size(), 0.15 / n, offset.data());
        for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
            bool interior = true;
            for (int d = 0; d < 3; ++d) interior = interior && points[d][i] > geom_t(1e-6) && points[d][i] < geom_t(1 - 1e-6);
            for (int d = 0; d < 3 && interior; ++d) points[d][i] += (geom_t)offset[i * 3 + d];
        }
        if (element == smesh::TET10) mesh = smesh::promote_to(element, mesh);
        return sfem::FunctionSpace::create(mesh, 3);
    }

    std::shared_ptr<sfem::Op> make_op(const std::shared_ptr<sfem::FunctionSpace> &fs) {
        // Through the factory, by the name a case file gives as `material.type`.
        auto op = sfem::create_op(fs, "GeneratedStableNeoHookean", sfem::EXECUTION_SPACE_HOST);
        if (!op || op->initialize() != SFEM_SUCCESS) return nullptr;
        for (const auto &block : fs->mesh()->blocks()) {
            op->set_value_in_block(block->name(), "mu", test_mu);
            op->set_value_in_block(block->name(), "lmbda", test_lmbda);
        }
        return op;
    }

    int energy_is_psi(const smesh::ElemType element) {
        auto fs = space(element);
        auto op = make_op(fs);
        SFEM_TEST_ASSERT(op != nullptr);
        auto       u = sfem::create_host_buffer<real_t>(fs->n_dofs());
        auto       X = fs->mesh()->points()->data();
        const real_t stretch[4][3][3] = {{{1.2, 0.1, 0}, {-0.2, 0.9, 0.3}, {0, 0.1, 1.1}},
                                         {{1, 0, 0}, {0, 0, 0}, {0, 0, 1}},           // flattened
                                         {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}},           // a point
                                         {{0.8, 0.2, 0}, {0, -1.1, 0.1}, {0, 0, 1}}};  // inverted
        for (const auto &F : stretch) {
            for (ptrdiff_t i = 0; i < fs->mesh()->n_nodes(); ++i) {
                for (int a = 0; a < 3; ++a) {
                    u->data()[i * 3 + a] = -(real_t)X[a][i];
                    for (int b = 0; b < 3; ++b) u->data()[i * 3 + a] += F[a][b] * X[b][i];
                }
            }
            real_t FF = 0;
            for (const auto &row : F) {
                for (const real_t f : row) FF += f * f;
            }
            const real_t J = F[0][0] * (F[1][1] * F[2][2] - F[1][2] * F[2][1]) - F[0][1] * (F[1][0] * F[2][2] - F[1][2] * F[2][0]) +
                             F[0][2] * (F[1][0] * F[2][1] - F[1][1] * F[2][0]);
            const real_t s   = J - 1 - test_mu / test_lmbda;
            const real_t psi = test_mu / 2 * (FF - 3) + test_lmbda / 2 * s * s - test_mu * test_mu / (2 * test_lmbda);
            real_t       e   = 0;
            SFEM_TEST_ASSERT(op->value(u->data(), &e) == SFEM_SUCCESS);
            printf("  %s J %.2f: energy %.6f, psi %.6f\n", smesh::type_to_string(element), (double)J, (double)e, (double)psi);
            SFEM_TEST_ASSERT(std::abs(e - psi) < 1e-5 * std::max(std::abs(psi), real_t(1)));  // geom_t is single
        }
        return SFEM_TEST_SUCCESS;
    }

    int derivatives_are_consistent(const smesh::ElemType element) {
        auto fs = space(element);
        auto op = make_op(fs);
        SFEM_TEST_ASSERT(op != nullptr);
        const ptrdiff_t n     = fs->n_dofs();
        auto            blas  = sfem::blas<real_t>(sfem::EXECUTION_SPACE_HOST);
        auto            u     = sfem::create_host_buffer<real_t>(n);
        auto            d     = sfem::create_host_buffer<real_t>(n);
        auto            g     = sfem::create_host_buffer<real_t>(n);
        auto            Hd    = sfem::create_host_buffer<real_t>(n);
        auto            trial = sfem::create_host_buffer<real_t>(n);
        auto            gp    = sfem::create_host_buffer<real_t>(n);
        auto            gm    = sfem::create_host_buffer<real_t>(n);

        SFEM_TEST_ASSERT(op->gradient(u->data(), g->data()) == SFEM_SUCCESS);
        const real_t rest = std::abs(*std::max_element(
                g->data(), g->data() + n, [](const real_t a, const real_t b) { return std::abs(a) < std::abs(b); }));
        SFEM_TEST_ASSERT(rest < 1e-6);  // geom_t is single

        fill_pseudo_random(n, 0.9, u->data());
        fill_pseudo_random(n, 1, d->data(), 0x2545f4914f6cdd1dull);
        blas->zeros(n, g->data());
        SFEM_TEST_ASSERT(op->gradient(u->data(), g->data()) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->apply(u->data(), d->data(), Hd->data()) == SFEM_SUCCESS);

        // The energy is a polynomial of degree 6 in u: the central differences converge as eps^2.
        const real_t slope = blas->dot(n, g->data(), d->data());
        real_t       value_error = 1e30, apply_error = 1e30;
        for (int k = sizeof(real_t) == 4 ? 2 : 3; k <= 7; ++k) {
            const real_t eps = std::pow(real_t(10), -real_t(k));
            real_t       vp = 0, vm = 0;
            blas->zeros(n, gp->data());
            blas->zeros(n, gm->data());
            blas->zaxpby(n, 1, u->data(), eps, d->data(), trial->data());
            op->value(trial->data(), &vp);
            op->gradient(trial->data(), gp->data());
            blas->zaxpby(n, 1, u->data(), -eps, d->data(), trial->data());
            op->value(trial->data(), &vm);
            op->gradient(trial->data(), gm->data());
            value_error = std::min(value_error, std::abs((vp - vm) / (2 * eps) - slope) / std::abs(slope));
            blas->zaxpby(n, 1 / (2 * eps), gp->data(), -1 / (2 * eps), gm->data(), trial->data());
            apply_error = std::min(apply_error, relative_difference(n, trial->data(), Hd->data()));
        }

        auto graph = fs->node_to_node_graph();
        auto bsr   = sfem::create_host_buffer<real_t>(graph->nnz() * 9);
        SFEM_TEST_ASSERT(op->hessian_bsr(u->data(), graph->rowptr()->data(), graph->colidx()->data(), bsr->data()) == SFEM_SUCCESS);
        blas->zeros(n, trial->data());
        sfem::bsr_spmv<count_t, idx_t, real_t>(
                n / 3, n / 3, 3, graph->rowptr()->data(), graph->colidx()->data(), bsr->data(), real_t(0), d->data(), trial->data());
        const real_t bsr_error = relative_difference(n, trial->data(), Hd->data());
        printf("  %s: |g(0)| %.1e, gradient %.1e, apply %.1e, bsr %.1e\n",
               smesh::type_to_string(element), (double)rest, (double)value_error, (double)apply_error, (double)bsr_error);
        SFEM_TEST_ASSERT(value_error < sfem::test::tol(1e-7, 1e-3));
        SFEM_TEST_ASSERT(apply_error < sfem::test::tol(1e-7, 5e-4));
        SFEM_TEST_ASSERT(bsr_error < sfem::test::tol(1e-12, 7e-6));
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

int test_energy_tet4() { return energy_is_psi(smesh::TET4); }
int test_energy_tet10() { return energy_is_psi(smesh::TET10); }
int test_energy_hex8() { return energy_is_psi(smesh::HEX8); }
int test_derivatives_tet4() { return derivatives_are_consistent(smesh::TET4); }
int test_derivatives_tet10() { return derivatives_are_consistent(smesh::TET10); }
int test_derivatives_hex8() { return derivatives_are_consistent(smesh::HEX8); }

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_energy_tet4);
    SFEM_RUN_TEST(test_energy_tet10);
    SFEM_RUN_TEST(test_energy_hex8);
    SFEM_RUN_TEST(test_derivatives_tet4);
    SFEM_RUN_TEST(test_derivatives_tet10);
    SFEM_RUN_TEST(test_derivatives_hex8);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
