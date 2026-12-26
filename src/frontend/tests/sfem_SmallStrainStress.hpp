#ifndef SFEM_SMALL_STRAIN_STRESS_HPP
#define SFEM_SMALL_STRAIN_STRESS_HPP

// The stress of the generated hyperelastic operators under a homogeneous deformation, against closed
// forms that subtract nothing of size one (Shakeri, Ghaffari, Thompson, Brown, "Stable numerics for
// finite-strain elasticity", arXiv 2401.13196): P = F^-T T, T a polynomial of the Green-Lagrange strain E.
// An operator that forms F - F^-T as written has a relative error of eps / strain.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <memory>

#include "sfem_test.hpp"

#include "sfem_API.hpp"

namespace sfem {
    namespace small_strain {

        struct Tensor {
            real_t v[3][3]{};
        };

        inline Tensor combine(const real_t a, const Tensor &A, const real_t b, const Tensor &B) {
            Tensor C;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) C.v[i][j] = a * A.v[i][j] + b * B.v[i][j];
            return C;
        }

        /// A^T B
        inline Tensor transposed_product(const Tensor &A, const Tensor &B) {
            Tensor C;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    for (int k = 0; k < 3; ++k) C.v[i][j] += A.v[k][i] * B.v[k][j];
            return C;
        }

        inline real_t trace(const Tensor &A) { return A.v[0][0] + A.v[1][1] + A.v[2][2]; }

        inline Tensor identity() {
            Tensor I;
            for (int i = 0; i < 3; ++i) I.v[i][i] = 1;
            return I;
        }

        inline Tensor deviator(const Tensor &A) { return combine(1, A, -trace(A) / 3, identity()); }

        /// What the closed forms are written in, from the displacement gradient G
        struct Strain {
            Tensor F, cofactor, E;
            real_t j;  // det F - 1

            explicit Strain(const Tensor &G) : F(combine(1, identity(), 1, G)) {
                real_t minors = 0, det = 0;
                for (int i = 0; i < 3; ++i) {
                    for (int k = 0; k < 3; ++k) {
                        const int a = (i + 1) % 3, b = (i + 2) % 3, c = (k + 1) % 3, d = (k + 2) % 3;
                        cofactor.v[i][k] = F.v[a][c] * F.v[b][d] - F.v[a][d] * F.v[b][c];
                        const real_t g   = G.v[a][c] * G.v[b][d] - G.v[a][d] * G.v[b][c];
                        if (i == k) minors += g;
                        if (i == 0) det += G.v[0][k] * g;
                    }
                }
                j                = trace(G) + minors + det;
                const Tensor GtG = transposed_product(G, G);
                for (int i = 0; i < 3; ++i)
                    for (int k = 0; k < 3; ++k) E.v[i][k] = (G.v[i][k] + G.v[k][i] + GtG.v[i][k]) / 2;
            }

            Tensor spherical(const real_t p) const { return combine(p, identity(), 0, E); }

            /// F^-T T
            Tensor stress(const Tensor &T) const {
                Tensor P;
                for (int i = 0; i < 3; ++i)
                    for (int k = 0; k < 3; ++k)
                        for (int l = 0; l < 3; ++l) P.v[i][k] += cofactor.v[i][l] * T.v[l][k] / (1 + j);
                return P;
            }

            /// c1 (J^(-2/3) I1 - 3) + c2 (J^(-4/3) I2 - 3)
            Tensor isochoric(const real_t c1, const real_t c2) const {
                const Tensor second = combine(1 + 2 * trace(E), E, -2, transposed_product(E, E));
                const real_t root   = std::cbrt(1 + j);
                return combine(4 * c1 / (root * root), deviator(E), 4 * c2 / (root * root * root * root), deviator(second));
            }
        };

        struct Material {
            const char                           *type;
            std::function<void(Op &)>             set;
            std::function<Tensor(const Strain &)> stress;
        };

        inline int test(const ExecutionSpace space) {
            const real_t mu = 0.7, lambda = 2.3, c1 = 0.6, c2 = 0.4, bulk = 5;
            const auto   lame = [=](Op &op) {
                op.set_value_in_block("default", "mu", mu);
                op.set_value_in_block("default", "lmbda", lambda);
            };
            const auto neo_hookean = [=](const Strain &s) {
                return s.stress(combine(2 * mu, s.E, lambda * std::log1p(s.j), identity()));
            };
            const Material materials[] = {
                    {"GeneratedNeoHookeanOgden", lame, neo_hookean},
                    {"GeneratedNeoHookeanKelvinVoigt",
                     [=](Op &op) {
                         lame(op);
                         op.set_value_in_block("default", "eta_s", 0);
                         op.set_value_in_block("default", "eta_b", 0);
                     },
                     neo_hookean},
                    {"GeneratedStableNeoHookean",
                     lame,
                     [=](const Strain &s) {
                         return s.stress(combine(2 * mu, s.E, lambda * s.j * (1 + s.j) - mu * s.j, identity()));
                     }},
                    {"GeneratedSaintVenantKirchhoff",
                     lame,
                     [=](const Strain &s) {
                         const Tensor S = combine(2 * mu, s.E, lambda * trace(s.E), identity());
                         Tensor       P;
                         for (int i = 0; i < 3; ++i)
                             for (int k = 0; k < 3; ++k)
                                 for (int l = 0; l < 3; ++l) P.v[i][k] += s.F.v[i][l] * S.v[l][k];
                         return P;
                     }},
                    {"GeneratedModifiedMooneyRivlin",
                     [=](Op &op) {
                         op.set_value_in_block("default", "c1", c1);
                         op.set_value_in_block("default", "c2", c2);
                         op.set_value_in_block("default", "kappa", bulk);
                     },
                     [=](const Strain &s) {
                         return s.stress(combine(1, s.isochoric(c1, c2), bulk * std::log1p(s.j), identity()));
                     }},
                    {"GeneratedMooneyRivlinProny",
                     [=](Op &op) {
                         op.set_value_in_block("default", "C10", c1);
                         op.set_value_in_block("default", "C01", c2);
                         op.set_value_in_block("default", "K", bulk);
                     },
                     [=](const Strain &s) {
                         return s.stress(combine(1, s.isochoric(c1, c2), bulk * s.j * (1 + s.j), identity()));
                     }},
            };

            const real_t eps             = std::numeric_limits<real_t>::epsilon();
            const real_t direction[3][3] = {{0.31, -0.12, 0.23}, {0.17, 0.44, -0.36}, {-0.27, 0.15, -0.21}};
            for (const auto element : {smesh::TET4, smesh::TET10, smesh::HEX8}) {
                // Coordinates and volumes are exact in single precision: the geometry adds no error.
                auto mesh = element == smesh::HEX8 ? Mesh::create_hex8_cube(Communicator::self(), 4, 4, 4, 0, 0, 0, 1, 1, 1)
                                                   : Mesh::create_tet4_cube(Communicator::self(), 4, 4, 4, 0, 0, 0, 1, 1, 1);
                if (element == smesh::TET10) mesh = smesh::promote_to(smesh::TET10, mesh);
                auto            fs = FunctionSpace::create(mesh, 3);
                const ptrdiff_t n  = fs->n_dofs();
                auto            X  = mesh->points()->data();
                for (const auto &material : materials) {
                    auto op = create_op(fs, material.type, space);
                    SFEM_TEST_ASSERT(op != nullptr);
                    SFEM_TEST_ASSERT(op->initialize() == SFEM_SUCCESS);
                    material.set(*op);
                    for (const real_t scale : {std::sqrt(eps), real_t(1e-4), real_t(1e-1), real_t(1)}) {
                        Tensor G;
                        for (int i = 0; i < 3; ++i)
                            for (int k = 0; k < 3; ++k) G.v[i][k] = scale * direction[i][k];
                        auto u = create_host_buffer<real_t>(n);
                        for (ptrdiff_t i = 0; i < n; ++i)
                            for (int k = 0; k < 3; ++k) u->data()[i] += G.v[i % 3][k] * X[k][i / 3];

                        auto g = create_buffer<real_t>(n, space);
                        SFEM_TEST_ASSERT(op->gradient(space == EXECUTION_SPACE_DEVICE ? smesh::to_device(u)->data() : u->data(),
                                                      g->data()) == SFEM_SUCCESS);
                        if (space == EXECUTION_SPACE_DEVICE) g = smesh::to_host(g);

                        // The unit cube's P is the work of its nodal forces on linear displacements.
                        Tensor P;
                        for (ptrdiff_t i = 0; i < n; ++i)
                            for (int k = 0; k < 3; ++k) P.v[i % 3][k] += g->data()[i] * X[k][i / 3];
                        const Tensor expected = material.stress(Strain(G));
                        real_t       error = 0, size = 0;
                        for (int i = 0; i < 3; ++i)
                            for (int k = 0; k < 3; ++k) {
                                error = std::max(error, std::abs(P.v[i][k] - expected.v[i][k]));
                                size  = std::max(size, std::abs(expected.v[i][k]));
                            }
                        printf("  %-6s %-32s strain %.0e: stress %.3e, relative error %.1e\n",
                               smesh::type_to_string(element),
                               material.type,
                               (double)scale,
                               (double)size,
                               (double)(error / size));
                        SFEM_TEST_ASSERT(error < 200 * eps * size);
                    }
                }
            }
            return SFEM_TEST_SUCCESS;
        }
    }  // namespace small_strain
}  // namespace sfem

#endif  // SFEM_SMALL_STRAIN_STRESS_HPP
