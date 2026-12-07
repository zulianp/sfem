#include "sfem_ALBody.hpp"

#include "sfem_TangentProjection.hpp"
#include "sfem_al_kernels.hpp"

#include <cmath>

namespace sfem {

    /// A (9 x 9) with its negative eigenvalues set to 0: A - sum_{lambda_k < 0} lambda_k q_k q_k^T
    static void al_project_clamp_9(real_t* const A) {
        if (tangent_projection::positive_definite<real_t, 9>(A)) return;

        real_t scale = 0;
        for (int i = 0; i < 81; ++i) scale = std::max(scale, std::abs(A[i]));
        if (scale == 0) return;

        real_t V[81], d[9];
        for (int i = 0; i < 81; ++i) V[i] = A[i] / scale;
        if (!tangent_projection::symmetric_eigensystem<real_t, 9>(V, d)) {
            for (int i = 0; i < 81; ++i) A[i] = NAN;
            return;
        }

        for (int k = 0; k < 9; ++k) {
            if (!(d[k] < 0)) continue;
            const real_t w = -d[k] * scale;
            for (int i = 0; i < 9; ++i) {
                for (int j = 0; j < 9; ++j) A[i * 9 + j] += w * V[i * 9 + k] * V[j * 9 + k];
            }
        }
    }

    class ALBody::Impl {
    public:
        std::shared_ptr<Mesh> mesh;
        ptrdiff_t             n_nodes{0};
        ptrdiff_t             n_elements{0};
        real_t                mu{0}, lambda{0}, eta_s{0}, eta_b{0};
        Projection            projection{ABS};

        SharedBuffer<idx_t*> elements;  // 4 x n_elements, oriented
        SharedBuffer<real_t> X;         // 3 x n_nodes (AoS)
        SharedBuffer<real_t> volume;    // n_elements
        SharedBuffer<real_t> Dinv;      // 9 x n_elements, inverse reference edge matrices
        SharedBuffer<real_t> mass;      // n_nodes
        SharedBuffer<real_t> fext;      // 3 x n_nodes (AoS)

        /// Deformation gradient of element e at x
        void deformation_gradient(const real_t* const SFEM_RESTRICT x, const ptrdiff_t e, real_t* const SFEM_RESTRICT F) const {
            const idx_t* const* const ev = elements->data();
            const real_t* const       Di = &Dinv->data()[9 * e];

            const idx_t n0 = ev[0][e];
            real_t      Ds[9];
            for (int k = 0; k < 3; ++k) {
                const idx_t nk = ev[k + 1][e];
                for (int d = 0; d < 3; ++d) {
                    Ds[d * 3 + k] = x[3 * nk + d] - x[3 * n0 + d];
                }
            }

            for (int i = 0; i < 3; ++i) {
                for (int j = 0; j < 3; ++j) {
                    real_t s = 0;
                    for (int k = 0; k < 3; ++k) s += Ds[i * 3 + k] * Di[k * 3 + j];
                    F[i * 3 + j] = s;
                }
            }
        }
    };

    ALBody::ALBody() : impl_(std::make_unique<Impl>()) {}
    ALBody::~ALBody() = default;

    std::shared_ptr<ALBody> ALBody::create(const std::shared_ptr<Mesh>& mesh,
                                           const real_t                 youngs_modulus,
                                           const real_t                 poisson_ratio,
                                           const real_t                 eta_shear,
                                           const real_t                 eta_bulk,
                                           const real_t                 density,
                                           const real_t                 gravity) {
        SFEM_TRACE_SCOPE("ALBody::create");

        if (mesh->n_blocks() != 1 || mesh->element_type(0) != smesh::TET4 || mesh->spatial_dimension() != 3) {
            SFEM_ERROR("ALBody: a single block of TET4 elements in 3D is required\n");
        }

        auto  ret  = std::make_shared<ALBody>();
        auto& impl = *ret->impl_;

        const ptrdiff_t n_nodes    = mesh->n_nodes();
        const ptrdiff_t n_elements = mesh->n_elements();

        impl.mesh       = mesh;
        impl.n_nodes    = n_nodes;
        impl.n_elements = n_elements;
        impl.mu         = youngs_modulus / (2 * (1 + poisson_ratio));
        impl.lambda     = youngs_modulus * poisson_ratio / ((1 + poisson_ratio) * (1 - 2 * poisson_ratio));
        impl.eta_s      = eta_shear;
        impl.eta_b      = eta_bulk;

        impl.X = create_host_buffer<real_t>(3 * n_nodes);
        {
            const smesh::geom_t* const* const p = mesh->points()->data();
            real_t* const                     X = impl.X->data();
            for (ptrdiff_t i = 0; i < n_nodes; ++i) {
                for (int d = 0; d < 3; ++d) X[3 * i + d] = p[d][i];
            }
        }

        impl.elements = create_host_buffer<idx_t>(4, n_elements);
        impl.volume   = create_host_buffer<real_t>(n_elements);
        impl.Dinv     = create_host_buffer<real_t>(9 * n_elements);
        impl.mass     = create_host_buffer<real_t>(n_nodes);
        impl.fext     = create_host_buffer<real_t>(3 * n_nodes);

        const idx_t* const* const in   = mesh->elements(0)->data();
        idx_t** const             ev   = impl.elements->data();
        const real_t* const       X    = impl.X->data();
        real_t* const             vol  = impl.volume->data();
        real_t* const             Dinv = impl.Dinv->data();
        real_t* const             mass = impl.mass->data();
        real_t* const             fext = impl.fext->data();

        for (ptrdiff_t e = 0; e < n_elements; ++e) {
            idx_t c[4] = {in[0][e], in[1][e], in[2][e], in[3][e]};

            real_t     Dm[9];
            const auto edge_matrix = [&]() {
                for (int k = 0; k < 3; ++k) {
                    for (int d = 0; d < 3; ++d) {
                        Dm[d * 3 + k] = X[3 * c[k + 1] + d] - X[3 * c[0] + d];
                    }
                }
            };

            edge_matrix();
            if (al_det3(Dm) < 0) {
                const idx_t tmp = c[0];
                c[0]            = c[1];
                c[1]            = tmp;
                edge_matrix();
            }

            for (int k = 0; k < 4; ++k) ev[k][e] = c[k];
            vol[e] = std::abs(al_det3(Dm)) / 6;
            al_inv3(Dm, &Dinv[9 * e]);

            for (int k = 0; k < 4; ++k) mass[c[k]] += density * vol[e] / 4;
        }

        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            fext[3 * i + 2] = -mass[i] * gravity;
        }

        return ret;
    }

    std::shared_ptr<Mesh>       ALBody::mesh() const { return impl_->mesh; }
    ptrdiff_t                   ALBody::n_nodes() const { return impl_->n_nodes; }
    ptrdiff_t                   ALBody::n_elements() const { return impl_->n_elements; }
    const SharedBuffer<idx_t*>& ALBody::elements() const { return impl_->elements; }
    const SharedBuffer<real_t>& ALBody::reference_positions() const { return impl_->X; }
    const SharedBuffer<real_t>& ALBody::lumped_mass() const { return impl_->mass; }
    const SharedBuffer<real_t>& ALBody::external_force() const { return impl_->fext; }

    real_t ALBody::value(const real_t* const SFEM_RESTRICT x, const real_t* const SFEM_RESTRICT xn, const real_t dt) const {
        SFEM_TRACE_SCOPE("ALBody::value");

        const auto&         impl = *impl_;
        const real_t* const vol  = impl.volume->data();

        real_t total    = 0;
        int    inverted = 0;
#pragma omp parallel for reduction(+ : total) reduction(| : inverted)
        for (ptrdiff_t e = 0; e < impl.n_elements; ++e) {
            real_t F[9], Fn[9];
            impl.deformation_gradient(x, e, F);
            impl.deformation_gradient(xn, e, Fn);
            const real_t w = al_nhkv_energy(impl.mu, impl.lambda, impl.eta_s, impl.eta_b, F, Fn, dt);
            if (std::isfinite(w)) {
                total += vol[e] * w;
            } else {
                inverted |= 1;
            }
        }

        return inverted ? INFINITY : total;
    }

    int ALBody::gradient(const real_t* const SFEM_RESTRICT x,
                         const real_t* const SFEM_RESTRICT xn,
                         const real_t                      dt,
                         real_t* const SFEM_RESTRICT       out) const {
        SFEM_TRACE_SCOPE("ALBody::gradient");

        const auto&               impl = *impl_;
        const idx_t* const* const ev   = impl.elements->data();
        const real_t* const       vol  = impl.volume->data();
        const real_t* const       Dinv = impl.Dinv->data();

#pragma omp parallel for
        for (ptrdiff_t e = 0; e < impl.n_elements; ++e) {
            real_t F[9], Fn[9], P[9], gN[4][3];
            impl.deformation_gradient(x, e, F);
            impl.deformation_gradient(xn, e, Fn);
            al_nhkv_piola(impl.mu, impl.lambda, impl.eta_s, impl.eta_b, F, Fn, dt, P);
            al_tet4_gradients(&Dinv[9 * e], gN);

            for (int a = 0; a < 4; ++a) {
                const idx_t node = ev[a][e];
                for (int i = 0; i < 3; ++i) {
                    real_t s = 0;
                    for (int j = 0; j < 3; ++j) s += P[i * 3 + j] * gN[a][j];
#pragma omp atomic update
                    out[3 * node + i] += vol[e] * s;
                }
            }
        }

        return SFEM_SUCCESS;
    }

    int ALBody::element_tangents(const real_t* const SFEM_RESTRICT x,
                                 const real_t* const SFEM_RESTRICT xn,
                                 const real_t                      dt,
                                 real_t* const SFEM_RESTRICT       Ke,
                                 real_t* const SFEM_RESTRICT       Kp) const {
        SFEM_TRACE_SCOPE("ALBody::element_tangents");

        const auto&         impl = *impl_;
        const real_t* const vol  = impl.volume->data();
        const real_t* const Dinv = impl.Dinv->data();

#pragma omp parallel for
        for (ptrdiff_t e = 0; e < impl.n_elements; ++e) {
            real_t F[9], Fn[9], A[81], gN[4][3];
            impl.deformation_gradient(x, e, F);
            impl.deformation_gradient(xn, e, Fn);
            al_nhkv_dpdf(impl.mu, impl.lambda, impl.eta_s, impl.eta_b, F, Fn, dt, A);
            al_tet4_gradients(&Dinv[9 * e], gN);

            // K[(a i), (b k)] = V_e sum_{J, L} gN[a][J] A[(i J), (k L)] gN[b][L]
            const auto element_matrix = [&](const real_t* const SFEM_RESTRICT AA, real_t* const SFEM_RESTRICT K) {
                for (int a = 0; a < 4; ++a) {
                    for (int i = 0; i < 3; ++i) {
                        for (int b = 0; b < 4; ++b) {
                            for (int k = 0; k < 3; ++k) {
                                real_t s = 0;
                                for (int J = 0; J < 3; ++J) {
                                    real_t t = 0;
                                    for (int L = 0; L < 3; ++L) t += AA[(i * 3 + J) * 9 + k * 3 + L] * gN[b][L];
                                    s += gN[a][J] * t;
                                }
                                K[(3 * a + i) * 12 + 3 * b + k] = vol[e] * s;
                            }
                        }
                    }
                }
            };

            if (Ke) element_matrix(A, &Ke[144 * e]);
            if (Kp) {
                if (impl.projection == CLAMP) {
                    al_project_clamp_9(A);
                } else {
                    project_abs_symmetric<real_t, 9>(A);
                }
                element_matrix(A, &Kp[144 * e]);
            }
        }

        return SFEM_SUCCESS;
    }

    void ALBody::set_projection(const Projection projection) { impl_->projection = projection; }

    real_t ALBody::min_jacobian(const real_t* const SFEM_RESTRICT x) const {
        const auto& impl = *impl_;
        real_t      m    = INFINITY;
#pragma omp parallel for reduction(min : m)
        for (ptrdiff_t e = 0; e < impl.n_elements; ++e) {
            real_t F[9];
            impl.deformation_gradient(x, e, F);
            m = std::min(m, al_det3(F));
        }

        return m;
    }

    ptrdiff_t ALBody::count_inverted(const real_t* const SFEM_RESTRICT x) const {
        const auto& impl = *impl_;
        ptrdiff_t   n    = 0;
#pragma omp parallel for reduction(+ : n)
        for (ptrdiff_t e = 0; e < impl.n_elements; ++e) {
            real_t F[9];
            impl.deformation_gradient(x, e, F);
            n += !(al_det3(F) > 0);
        }

        return n;
    }

}  // namespace sfem
