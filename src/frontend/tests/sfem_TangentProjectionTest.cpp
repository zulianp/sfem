// The projection of a quadrature point's tangent to positive semidefinite, |A| = Q |Lambda| Q^T,
// against what characterises it without an eigensolver: |A| is symmetric positive semidefinite,
// commutes with A and squares to A^2; a positive definite A is its own projection.

#include "sfem_test.hpp"

#include "sfem_API.hpp"
#include "sfem_OpFactory.hpp"
#include "sfem_TangentProjection.hpp"
#include "smesh_promotions.hpp"
#include "smesh_semistructured.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace {

    constexpr int N = 9;

    void product(const double *const a, const double *const b, double *const c) {
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                double s = 0;
                for (int k = 0; k < N; ++k) s += a[i * N + k] * b[k * N + j];
                c[i * N + j] = s;
            }
        }
    }

    double max_abs(const double *const a) {
        double m = 0;
        for (int i = 0; i < N * N; ++i) m = std::max(m, std::fabs(a[i]));
        return m;
    }

    // A symmetric matrix with eigenvalues `lambda` in a random orthogonal basis (Gram-Schmidt).
    void with_eigenvalues(const double *const lambda, const unsigned seed, double *const A) {
        std::mt19937                           gen(seed);
        std::uniform_real_distribution<double> u(-1, 1);
        double                                 Q[N * N];
        for (int k = 0; k < N; ++k) {
            double *const q = &Q[k * N];
            for (int i = 0; i < N; ++i) q[i] = u(gen);
            for (int l = 0; l < k; ++l) {
                double d = 0;
                for (int i = 0; i < N; ++i) d += q[i] * Q[l * N + i];
                for (int i = 0; i < N; ++i) q[i] -= d * Q[l * N + i];
            }
            double n = 0;
            for (int i = 0; i < N; ++i) n += q[i] * q[i];
            for (int i = 0; i < N; ++i) q[i] /= std::sqrt(n);
        }
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) {
                double s = 0;
                for (int k = 0; k < N; ++k) s += Q[k * N + i] * lambda[k] * Q[k * N + j];
                A[i * N + j] = s;
            }
        }
        // Exactly symmetric, as the generated kernels mirror the tangent.
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < i; ++j) A[i * N + j] = A[j * N + i];
        }
    }

    int test_positive_definite_is_unchanged() {
        const double lambda[N] = {1e-3, 0.1, 1, 2, 5, 10, 100, 1e3, 1e4};
        double       A[N * N], P[N * N];
        with_eigenvalues(lambda, 1, A);
        std::copy(A, A + N * N, P);
        sfem::project_abs_symmetric<double, N>(P);
        double d[N * N];
        for (int i = 0; i < N * N; ++i) d[i] = P[i] - A[i];
        SFEM_TEST_ASSERT(max_abs(d) <= 1e-12 * max_abs(A));
        return SFEM_TEST_SUCCESS;
    }

    int test_indefinite_becomes_its_absolute_value() {
        // Eigenvalues of both signs and of the spread of a nearly incompressible rubber.
        const double lambda[N] = {-3e6, -2, -1e-3, 0, 0.5, 4, 1e2, 2e4, 1e7};
        double       A[N * N], P[N * N];
        with_eigenvalues(lambda, 2, A);
        std::copy(A, A + N * N, P);
        sfem::project_abs_symmetric<double, N>(P);
        const double scale = max_abs(A);

        double d[N * N];
        for (int i = 0; i < N; ++i) {
            for (int j = 0; j < N; ++j) d[i * N + j] = P[i * N + j] - P[j * N + i];
        }
        SFEM_TEST_ASSERT(max_abs(d) == 0);

        // |A| |A| = A A, and |A| A = A |A|.
        double PP[N * N], AA[N * N], PA[N * N], AP[N * N];
        product(P, P, PP);
        product(A, A, AA);
        for (int i = 0; i < N * N; ++i) d[i] = PP[i] - AA[i];
        SFEM_TEST_ASSERT(max_abs(d) <= 1e-12 * scale * scale);
        product(P, A, PA);
        product(A, P, AP);
        for (int i = 0; i < N * N; ++i) d[i] = PA[i] - AP[i];
        SFEM_TEST_ASSERT(max_abs(d) <= 1e-12 * scale * scale);

        // x^T |A| x >= 0, and along the eigenvectors of A's negative eigenvalues it is |lambda|:
        // the trace of |A| is the sum of |lambda|.
        double trace = 0, abs_sum = 0;
        for (int i = 0; i < N; ++i) trace += P[i * N + i];
        for (int k = 0; k < N; ++k) abs_sum += std::fabs(lambda[k]);
        SFEM_TEST_APPROXEQ(trace, abs_sum, 1e-12 * abs_sum);
        std::mt19937                           gen(3);
        std::uniform_real_distribution<double> u(-1, 1);
        for (int t = 0; t < 1000; ++t) {
            double x[N], q = 0;
            for (int i = 0; i < N; ++i) x[i] = u(gen);
            for (int i = 0; i < N; ++i) {
                for (int j = 0; j < N; ++j) q += x[i] * P[i * N + j] * x[j];
            }
            SFEM_TEST_ASSERT(q >= -1e-12 * scale);
        }
        return SFEM_TEST_SUCCESS;
    }

    int test_single_precision_follows_double() {
        const double lambda[N] = {-50, -1, 0.25, 1, 2, 3, 8, 20, 400};
        double       A[N * N];
        float        Af[N * N];
        with_eigenvalues(lambda, 4, A);
        for (int i = 0; i < N * N; ++i) Af[i] = (float)A[i];
        for (int i = 0; i < N * N; ++i) A[i] = Af[i];
        sfem::project_abs_symmetric<double, N>(A);
        sfem::project_abs_symmetric<float, N>(Af);
        double d[N * N];
        for (int i = 0; i < N * N; ++i) d[i] = A[i] - (double)Af[i];
        SFEM_TEST_ASSERT(max_abs(d) <= 1e-5 * max_abs(A));
        return SFEM_TEST_SUCCESS;
    }

    // The assembled tangent at u, dense.
    std::vector<real_t> dense(sfem::Op &op, const std::shared_ptr<sfem::FunctionSpace> &fs, const std::vector<real_t> &u) {
        const auto          graph  = fs->element_node_graph();
        const count_t      *rowptr = graph->rowptr()->data();
        const idx_t        *colidx = graph->colidx()->data();
        const ptrdiff_t     n      = fs->n_dofs();
        std::vector<real_t> values((size_t)graph->nnz() * 9, 0), K((size_t)(n * n), 0);
        if (op.hessian_bsr(u.data(), rowptr, colidx, values.data()) != SFEM_SUCCESS) return {};
        for (ptrdiff_t i = 0; i < graph->n_nodes(); ++i)
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k)
                for (int d = 0; d < 3; ++d)
                    for (int e = 0; e < 3; ++e) K[(i * 3 + d) * n + colidx[k] * 3 + e] = values[(size_t)k * 9 + d * 3 + e];
        return K;
    }

    real_t largest(const std::vector<real_t> &a, const std::vector<real_t> &b) {
        real_t m = 0;
        for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i] - b[i]));
        return m;
    }

    // Whether K + shift I has a Cholesky factor.
    bool is_positive(const std::vector<real_t> &K, const ptrdiff_t n, const double shift) {
        std::vector<double> L(K.begin(), K.end());
        for (ptrdiff_t j = 0; j < n; ++j) {
            double d = L[j * n + j] + shift;
            for (ptrdiff_t k = 0; k < j; ++k) d -= L[j * n + k] * L[j * n + k];
            if (!(d > 0)) return false;
            d = L[j * n + j] = std::sqrt(d);
            for (ptrdiff_t i = j + 1; i < n; ++i) {
                double s = L[i * n + j];
                for (ptrdiff_t k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
                L[i * n + j] = s / d;
            }
        }
        return true;
    }

    // Every material with a projection, on every kind of kernel: under compression the assembled tangent is indefinite
    // and the projected one is not; at rest, where the tangent is positive, the projection changes nothing.
    int test_materials() {
        const char *const relaxation  = "relaxation: {iso: {prony: [{g: 0.4, tau: 1}, {g: 0.3, tau: 10}]}}}";
        const std::string materials[] = {
                "{type: NeoHookeanOgden, mu: 1, lmbda: 20}",
                "{type: StableNeoHookean, mu: 1, lmbda: 20}",
                "{type: SaintVenantKirchhoff, mu: 1, lmbda: 20}",
                "{type: ModifiedMooneyRivlin, c1: 0.3, c2: 0.05, kappa: 20}",
                "{type: NeoHookeanKelvinVoigt, mu: 1, lmbda: 20, eta_s: 0.1, eta_b: 0.1}",
                std::string("{type: MooneyRivlinProny, C10: 0.3, C01: 0.05, K: 20, ") + relaxation,
                std::string("{type: ContinuedMooneyRivlinProny, C10: 0.3, C01: 0.05, K: 20, ") + relaxation};
        const auto self = sfem::Communicator::self();
        const auto tets = sfem::Mesh::create_tet4_cube(self, 2, 2, 2, 0, 0, 0, 1, 1, 1);
        const struct {
            const char                 *name;
            std::shared_ptr<sfem::Mesh> mesh;
        } meshes[] = {{"TET4", tets},
                      {"TET10", smesh::promote_to(smesh::TET10, tets)},
                      {"HEX8", sfem::Mesh::create_hex8_cube(self, 2, 2, 2, 0, 0, 0, 1, 1, 1)},
                      {"HEX8, level 3",
                       smesh::to_semistructured(3, sfem::Mesh::create_hex8_cube(self, 1, 1, 1, 0, 0, 0, 1, 1, 1), true, false)},
                      {"TET4, level 3",
                       smesh::to_semistructured(3, sfem::Mesh::create_tet4_cube(self, 1, 1, 1, 0, 0, 0, 1, 1, 1), true, false)}};
        for (const auto &m : meshes) {
            const auto          fs = sfem::FunctionSpace::create(m.mesh, 3);
            const ptrdiff_t     n  = fs->n_dofs();
            std::vector<real_t> rest(n, 0), pressed(n);
            for (ptrdiff_t i = 0; i < n / 3; ++i) {
                const real_t x = m.mesh->points()->data()[0][i], z = m.mesh->points()->data()[2][i];
                pressed[i * 3]     = real_t(0.05) * z * z;
                pressed[i * 3 + 1] = real_t(0.02) * x * z;
                pressed[i * 3 + 2] = -real_t(0.3) * z;
            }
            for (const auto &yaml : materials) {
                ryml::Tree tree = ryml::parse_in_arena(ryml::to_csubstr(yaml));
                const auto op   = sfem::create_op_from_yaml(fs, tree.crootref(), sfem::EXECUTION_SPACE_HOST);
                SFEM_TEST_ASSERT(op != nullptr && op->tangent_projection_supported());
                const auto exact = dense(*op, fs, pressed), at_rest = dense(*op, fs, rest);
                op->set_tangent_projection(true);
                const auto projected = dense(*op, fs, pressed), projected_at_rest = dense(*op, fs, rest);
                op->set_tangent_projection(false);
                const auto back = dense(*op, fs, pressed);
                SFEM_TEST_ASSERT(!exact.empty() && !projected.empty() && !at_rest.empty() && !projected_at_rest.empty());
                const std::vector<real_t> zero(exact.size(), 0);
                const real_t              scale = largest(projected, zero), rest_scale = largest(at_rest, zero);
                const double              shift      = sfem::test::tol(1e-10, 1e-4) * scale;
                const bool                indefinite = !is_positive(exact, n, shift), positive = is_positive(projected, n, shift);
                const real_t              change = largest(projected_at_rest, at_rest) / rest_scale;
                printf("%-13s %-28.28s indefinite %d, projected positive %d, at rest changed by %.1e\n",
                       m.name,
                       yaml.c_str() + 7,
                       indefinite,
                       positive,
                       (double)change);
                SFEM_TEST_ASSERT(indefinite && positive);
                SFEM_TEST_ASSERT(change < sfem::test::tol(1e-12, 1e-5));
                SFEM_TEST_ASSERT(largest(back, exact) <= sfem::test::tol(1e-14, 1e-6) * scale);
            }
        }
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_positive_definite_is_unchanged);
    SFEM_RUN_TEST(test_indefinite_becomes_its_absolute_value);
    SFEM_RUN_TEST(test_single_precision_follows_double);
    SFEM_RUN_TEST(test_materials);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
