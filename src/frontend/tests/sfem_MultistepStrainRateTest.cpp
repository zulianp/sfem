// The Kelvin-Voigt material's strain-rate history (set_multistep_strain_rate): kv_rate_offset holds
// sum_k c_k C(x_k) at each quadrature point. On a TET4, F is constant; on a HEX8 it varies over the
// element and is taken at the generated kernels' 2 x 2 x 2 Gauss points, in their order.

#include <cmath>
#include <cstdio>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_MultistepStrainRate.hpp"
#include "sfem_PointFields.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_test.hpp"

using namespace sfem;

namespace {

    // A multistep history of two given states, nothing else
    class TwoStates final : public TimeScheme {
    public:
        std::vector<real_t> u0, u1;
        real_t              c0{2}, c1{-0.5};

        real_t        shift() const override { return 1.5; }
        const real_t *history() const override { return nullptr; }
        real_t        weight(const char *) const override { return 0; }
        void          begin_step(real_t, real_t) override {}
        void          advance(const real_t *const) override {}
        void          start(real_t *const) const override {}
        void          reconstruct(const real_t *const, real_t *const, real_t *const) const override {}
        void          carried_state(real_t *const, real_t *const) const override {}
        int           multistep_terms() const override { return 2; }
        real_t        multistep_coefficient(const int k) const override { return k == 0 ? c0 : c1; }
        const real_t *multistep_state(const int k) const override { return k == 0 ? u0.data() : u1.data(); }
    };

    // A trilinear displacement on the unit cube (exact on one HEX8) and its gradient
    void trilinear(const real_t a, const real_t *const X, real_t *const u, real_t *const G) {
        const real_t x = X[0], y = X[1], z = X[2];
        u[0] = a * (0.3 * x + 0.2 * x * y - 0.1 * y * z + 0.4 * x * y * z);
        u[1] = a * (-0.2 * y + 0.3 * x * z + 0.1 * x * y * z);
        u[2] = a * (0.1 * z + 0.25 * x * y - 0.3 * y * z);
        if (!G) return;
        G[0] = a * (0.3 + 0.2 * y + 0.4 * y * z), G[1] = a * (0.2 * x - 0.1 * z + 0.4 * x * z), G[2] = a * (-0.1 * y + 0.4 * x * y);
        G[3] = a * (0.3 * z + 0.1 * y * z), G[4] = a * (-0.2 + 0.1 * x * z), G[5] = a * (0.3 * x + 0.1 * x * y);
        G[6] = a * (0.25 * y), G[7] = a * (0.25 * x - 0.3 * z), G[8] = a * (0.1 - 0.3 * y);
    }

    int check(const smesh::ElemType type) {
        auto mesh  = type == smesh::HEX8 ? smesh::Mesh::create_hex8_cube(Communicator::self(), 1, 1, 1, 0, 0, 0, 1, 1, 1)
                                         : smesh::Mesh::create_tet4_cube(Communicator::self(), 1, 1, 1, 0, 0, 0, 1, 1, 1);
        auto space = FunctionSpace::create(mesh, 3);
        auto op    = OpFactory::create(space, "GeneratedNeoHookeanKelvinVoigt", EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr);
        SFEM_TEST_ASSERT(has_multistep_strain_rate(*op, *mesh));

        // Two states: trilinear on the HEX8 (F varies), homogeneous on the tets (their F is constant)
        const ptrdiff_t                   nn  = mesh->n_nodes();
        const smesh::geom_t *const *const pts = mesh->points()->data();
        TwoStates                         scheme;
        scheme.u0.resize(3 * nn);
        scheme.u1.resize(3 * nn);
        const real_t A0[9] = {0.1, 0.2, 0, -0.1, 0.05, 0.3, 0.2, 0, -0.15}, A1[9] = {-0.2, 0, 0.1, 0.1, 0.3, 0, 0, -0.1, 0.2};
        for (ptrdiff_t i = 0; i < nn; ++i) {
            const real_t X[3] = {(real_t)pts[0][i], (real_t)pts[1][i], (real_t)pts[2][i]};
            for (int d = 0; d < 3; ++d) {
                scheme.u0[3 * i + d] = A0[3 * d] * X[0] + A0[3 * d + 1] * X[1] + A0[3 * d + 2] * X[2];
                scheme.u1[3 * i + d] = A1[3 * d] * X[0] + A1[3 * d + 1] * X[1] + A1[3 * d + 2] * X[2];
            }
            if (type == smesh::HEX8) {
                real_t t0[3], t1[3];
                trilinear(1, X, t0, nullptr);
                trilinear(-0.7, X, t1, nullptr);
                for (int d = 0; d < 3; ++d) {
                    scheme.u0[3 * i + d] += t0[d];
                    scheme.u1[3 * i + d] += t1[d];
                }
            }
        }
        SFEM_TEST_ASSERT(set_multistep_strain_rate(*op, scheme, *mesh) == SFEM_SUCCESS);

        auto             *fields = dynamic_cast<PointFields *>(op.get());
        PointFields::View H;
        SFEM_TEST_ASSERT(fields && fields->point_field("kv_rate_offset", mesh->block(0)->name(), H) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(H.n_components == 6);
        printf("  %s: %ld elements, %d points each\n", (type == smesh::HEX8 ? "HEX8" : "TET4"), (long)H.n_elements, H.n_qp);

        static const int SYM[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
        const real_t     g[2]      = {(1 - 1 / std::sqrt(real_t(3))) / 2, (1 + 1 / std::sqrt(real_t(3))) / 2};
        real_t           err       = 0;
        for (ptrdiff_t e = 0; e < H.n_elements; ++e) {
            for (int q = 0; q < H.n_qp; ++q) {
                // The exact F of each state at the point (the unit cube's corner 0 at the origin, axes x, y, z)
                real_t F[2][9];
                for (int k = 0; k < 2; ++k) {
                    const real_t *const Ak = k == 0 ? A0 : A1;
                    real_t              G[9];
                    if (type == smesh::HEX8) {
                        const real_t X[3] = {g[q % 2], g[(q / 2) % 2], g[q / 4]};
                        real_t       u[3];
                        trilinear(k == 0 ? 1 : -0.7, X, u, G);
                        for (int i = 0; i < 9; ++i) G[i] += Ak[i];
                    } else {
                        for (int i = 0; i < 9; ++i) G[i] = Ak[i];
                    }
                    for (int i = 0; i < 9; ++i) F[k][i] = G[i] + (i % 4 == 0);
                }
                for (int c = 0; c < 6; ++c) {
                    const int i = SYM[c][0], j = SYM[c][1];
                    real_t    h = 0;
                    for (int k = 0; k < 2; ++k) {
                        real_t a = 0;
                        for (int l = 0; l < 3; ++l) a += F[k][l * 3 + i] * F[k][l * 3 + j];
                        h += (k == 0 ? scheme.c0 : scheme.c1) * a;
                    }
                    err = std::max(err, std::abs(H.data[(c * H.n_qp + q) * H.n_elements + e] - h));
                }
            }
        }
        printf("  largest error %.2e\n", (double)err);
        SFEM_TEST_ASSERT(err < sfem::test::tol(1e-12, 1e-5));
        return SFEM_TEST_SUCCESS;
    }

}  // namespace

// Against the material's own kernels: with kv_rate_offset = -kv_shift C(u) taken from u itself, the strain
// rate vanishes at u at every quadrature point, so the viscous energy and force there are zero: energy and
// gradient are the elastic ones. A point order different from the kernels' leaves a viscous remainder (HEX8: F varies).
int check_against_kernels(const smesh::ElemType type) {
    auto mesh  = type == smesh::HEX8 ? smesh::Mesh::create_hex8_cube(Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1)
                                     : smesh::Mesh::create_tet4_cube(Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 1);
    auto space = FunctionSpace::create(mesh, 3);
    const ptrdiff_t                   nn  = mesh->n_nodes();
    const smesh::geom_t *const *const pts = mesh->points()->data();
    TwoStates                         scheme;
    scheme.u0.resize(3 * nn);
    scheme.u1.assign(3 * nn, 0);
    scheme.c0 = -scheme.shift();
    scheme.c1 = 0;
    for (ptrdiff_t i = 0; i < nn; ++i) {
        const real_t X[3] = {(real_t)pts[0][i], (real_t)pts[1][i], (real_t)pts[2][i]};
        trilinear(1, X, &scheme.u0[3 * i], nullptr);
    }

    real_t              energy[2] = {0, 0};
    std::vector<real_t> grad[2]   = {std::vector<real_t>(3 * nn, 0), std::vector<real_t>(3 * nn, 0)};
    for (int viscous = 0; viscous < 2; ++viscous) {
        auto op = OpFactory::create(space, "GeneratedNeoHookeanKelvinVoigt", EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr);
        SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
        for (const auto &block : mesh->blocks()) {
            op->set_value_in_block(block->name(), "mu", real_t(3));
            op->set_value_in_block(block->name(), "lmbda", real_t(2));
            op->set_value_in_block(block->name(), "eta_s", real_t(viscous ? 0.7 : 0));
            op->set_value_in_block(block->name(), "eta_b", real_t(viscous ? 0.4 : 0));
        }
        SFEM_TEST_ASSERT(set_multistep_strain_rate(*op, scheme, *mesh) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->value(scheme.u0.data(), &energy[viscous]) == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(op->gradient(scheme.u0.data(), grad[viscous].data()) == SFEM_SUCCESS);
    }
    real_t gerr = 0, gnorm = 0;
    for (ptrdiff_t i = 0; i < 3 * nn; ++i) {
        gerr  = std::max(gerr, std::abs(grad[1][i] - grad[0][i]));
        gnorm = std::max(gnorm, std::abs(grad[0][i]));
    }
    printf("  %s: energy %.15g with viscosity, %.15g without; gradient difference %.2e of %.2e\n", type == smesh::HEX8 ? "HEX8" : "TET4",
           (double)energy[1], (double)energy[0], (double)gerr, (double)gnorm);
    SFEM_TEST_ASSERT(energy[0] > 0);
    SFEM_TEST_ASSERT(std::abs(energy[1] - energy[0]) <= sfem::test::tol(1e-12, 1e-6) * energy[0]);
    SFEM_TEST_ASSERT(gnorm > 0 && gerr <= sfem::test::tol(1e-12, 1e-5) * gnorm);
    return SFEM_TEST_SUCCESS;
}

int test_tet4_strain_rate_history() { return check(smesh::TET4); }
int test_hex8_strain_rate_history_at_the_gauss_points() { return check(smesh::HEX8); }
int test_tet4_rate_vanishes_in_the_kernels() { return check_against_kernels(smesh::TET4); }
int test_hex8_rate_vanishes_in_the_kernels() { return check_against_kernels(smesh::HEX8); }

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_tet4_strain_rate_history);
    SFEM_RUN_TEST(test_hex8_strain_rate_history_at_the_gauss_points);
    SFEM_RUN_TEST(test_tet4_rate_vanishes_in_the_kernels);
    SFEM_RUN_TEST(test_hex8_rate_vanishes_in_the_kernels);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
