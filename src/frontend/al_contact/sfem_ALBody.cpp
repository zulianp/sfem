#include "sfem_ALBody.hpp"

#include "sfem_FunctionSpace.hpp"
#include "sfem_Op.hpp"
#include "sfem_OpFactory.hpp"
#include "sfem_PointFields.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_al_kernels.hpp"

#include <cmath>

namespace sfem {

    class ALBody::Impl {
    public:
        std::shared_ptr<Mesh> mesh;
        ptrdiff_t             n_nodes{0};
        ptrdiff_t             n_elements{0};

        SharedBuffer<idx_t*> elements;  // 4 x n_elements
        SharedBuffer<real_t> X;         // 3 x n_nodes (AoS)
        SharedBuffer<real_t> Dinv;      // 9 x n_elements, inverse reference edge matrices
        SharedBuffer<real_t> mass;      // n_nodes
        SharedBuffer<real_t> fext;      // 3 x n_nodes (AoS)

        // The generated material (the step's energy) and its elastic part, on the displacement u = x - X
        std::shared_ptr<Op>  material;
        std::shared_ptr<Op>  elastic;
        PointFields::View    rate_offset;  // the material's H, 6 x n_qp x n_elements
        SharedBuffer<real_t> u;
        bool                 open{false};

        void check_step() const {
            if (!open) SFEM_ERROR("ALBody: no step open (begin_step)\n");
        }

        const real_t* displacement(const real_t* const SFEM_RESTRICT x) const {
            real_t* const       uu = u->data();
            const real_t* const XX = X->data();
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < 3 * n_nodes; ++i) uu[i] = x[i] - XX[i];
            return uu;
        }

        /// The value of `op` at x, +inf where it is not finite (an inverted tet: log J)
        real_t value(Op& op, const real_t* const SFEM_RESTRICT x) const {
            real_t v = 0;
            if (op.value(displacement(x), &v) != SFEM_SUCCESS) SFEM_ERROR("ALBody: material value failed\n");
            return std::isfinite(v) ? v : INFINITY;
        }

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
        impl.elements   = mesh->elements(0);

        impl.X = create_host_buffer<real_t>(3 * n_nodes);
        {
            const smesh::geom_t* const* const p = mesh->points()->data();
            real_t* const                     X = impl.X->data();
            for (ptrdiff_t i = 0; i < n_nodes; ++i) {
                for (int d = 0; d < 3; ++d) X[3 * i + d] = p[d][i];
            }
        }

        impl.Dinv = create_host_buffer<real_t>(9 * n_elements);
        impl.mass = create_host_buffer<real_t>(n_nodes);
        impl.fext = create_host_buffer<real_t>(3 * n_nodes);
        impl.u    = create_host_buffer<real_t>(3 * n_nodes);

        const idx_t* const* const ev   = impl.elements->data();
        const real_t* const       X    = impl.X->data();
        real_t* const             Dinv = impl.Dinv->data();
        real_t* const             mass = impl.mass->data();
        real_t* const             fext = impl.fext->data();

        for (ptrdiff_t e = 0; e < n_elements; ++e) {
            real_t Dm[9];
            for (int k = 0; k < 3; ++k) {
                for (int d = 0; d < 3; ++d) {
                    Dm[d * 3 + k] = X[3 * ev[k + 1][e] + d] - X[3 * ev[0][e] + d];
                }
            }

            const real_t det = al_det3(Dm);
            if (!(det > 0)) SFEM_ERROR("ALBody: element %ld is not positively oriented\n", (long)e);
            al_inv3(Dm, &Dinv[9 * e]);

            for (int k = 0; k < 4; ++k) mass[ev[k][e]] += density * det / 24;
        }

        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            fext[3 * i + 2] = -mass[i] * gravity;
        }

        // The generated material and its elastic part
        const real_t      mu     = youngs_modulus / (2 * (1 + poisson_ratio));
        const real_t      lambda = youngs_modulus * poisson_ratio / ((1 + poisson_ratio) * (1 - 2 * poisson_ratio));
        auto              space  = FunctionSpace::create(mesh, 3);
        const std::string block  = mesh->block(0)->name();

        impl.material = OpFactory::create(space, "GeneratedNeoHookeanKelvinVoigt", EXECUTION_SPACE_HOST);
        impl.elastic  = OpFactory::create(space, "GeneratedNeoHookeanOgden", EXECUTION_SPACE_HOST);
        if (!impl.material || !impl.elastic) SFEM_ERROR("ALBody: the generated materials are not available\n");

        for (auto& op : {impl.material, impl.elastic}) {
            op->set_value_in_block(block, "mu", mu);
            op->set_value_in_block(block, "lmbda", lambda);
        }
        impl.material->set_value_in_block(block, "eta_s", eta_shear);
        impl.material->set_value_in_block(block, "eta_b", eta_bulk);

        auto fields = std::dynamic_pointer_cast<PointFields>(impl.material);
        if (!fields || fields->point_field("kv_rate_offset", block, impl.rate_offset) != SFEM_SUCCESS ||
            impl.rate_offset.n_components != 6 || impl.rate_offset.n_elements != n_elements) {
            SFEM_ERROR("ALBody: the material has no integration-point field kv_rate_offset\n");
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

    void ALBody::begin_step(const TimeScheme& scheme) {
        SFEM_TRACE_SCOPE("ALBody::begin_step");

        auto&     impl  = *impl_;
        const int terms = scheme.multistep_terms();
        if (terms < 1) SFEM_ERROR("ALBody: the time scheme's history is not a multistep combination\n");

        impl.material->set_value_in_block(impl.mesh->block(0)->name(), "kv_shift", scheme.shift());

        // H = sum_k c_k C(x_k) per element, into the material's field at each of its points (F is constant on a
        // tet), as a symmetric tensor: xx, yy, zz, xy, xz, yz
        static const int    sym[6][2] = {{0, 0}, {1, 1}, {2, 2}, {0, 1}, {0, 2}, {1, 2}};
        const PointFields::View H     = impl.rate_offset;
#pragma omp parallel for
        for (ptrdiff_t e = 0; e < impl.n_elements; ++e) {
            real_t h[9] = {0};
            for (int k = 0; k < terms; ++k) {
                real_t F[9];
                impl.deformation_gradient(scheme.multistep_state(k), e, F);
                const real_t c = scheme.multistep_coefficient(k);
                for (int i = 0; i < 3; ++i) {
                    for (int j = 0; j < 3; ++j) {
                        real_t a = 0;
                        for (int l = 0; l < 3; ++l) a += F[l * 3 + i] * F[l * 3 + j];
                        h[i * 3 + j] += c * a;
                    }
                }
            }
            for (int c = 0; c < 6; ++c) {
                for (int q = 0; q < H.n_qp; ++q) H.data[(c * H.n_qp + q) * H.n_elements + e] = h[3 * sym[c][0] + sym[c][1]];
            }
        }

        impl.open = true;
    }

    real_t ALBody::value(const real_t* const SFEM_RESTRICT x) const {
        SFEM_TRACE_SCOPE("ALBody::value");
        impl_->check_step();
        return impl_->value(*impl_->material, x);
    }

    int ALBody::gradient(const real_t* const SFEM_RESTRICT x, real_t* const SFEM_RESTRICT out) const {
        SFEM_TRACE_SCOPE("ALBody::gradient");
        impl_->check_step();
        return impl_->material->gradient(impl_->displacement(x), out);
    }

    int ALBody::hessian_bsr(const real_t* const SFEM_RESTRICT  x,
                            const bool                         projected,
                            const count_t* const SFEM_RESTRICT rowptr,
                            const idx_t* const SFEM_RESTRICT   colidx,
                            real_t* const SFEM_RESTRICT        values) const {
        SFEM_TRACE_SCOPE("ALBody::hessian_bsr");
        impl_->check_step();
        auto& op = *impl_->material;
        op.set_tangent_projection(projected);
        const int err = op.hessian_bsr(impl_->displacement(x), rowptr, colidx, values);
        op.set_tangent_projection(false);
        return err;
    }

#if !SFEM_REAL_T_IS_FLOAT32
    int ALBody::hessian_bsr(const real_t* const SFEM_RESTRICT  x,
                            const bool                         projected,
                            const count_t* const SFEM_RESTRICT rowptr,
                            const idx_t* const SFEM_RESTRICT   colidx,
                            float* const SFEM_RESTRICT         values) const {
        SFEM_TRACE_SCOPE("ALBody::hessian_bsr");
        impl_->check_step();
        auto& op = *impl_->material;
        op.set_tangent_projection(projected);
        const int err = op.hessian_bsr_typed(impl_->displacement(x), rowptr, colidx, smesh::SMESH_FLOAT32, values);
        op.set_tangent_projection(false);
        return err;
    }
#endif

    int ALBody::hessian_block_diag(const real_t* const SFEM_RESTRICT x, const bool projected, real_t* const SFEM_RESTRICT D) const {
        SFEM_TRACE_SCOPE("ALBody::hessian_block_diag");
        impl_->check_step();
        auto& op = *impl_->material;
        op.set_tangent_projection(projected);
        const int err = op.hessian_block_diag_sym(impl_->displacement(x), D);
        op.set_tangent_projection(false);
        return err;
    }

    real_t ALBody::elastic_value(const real_t* const SFEM_RESTRICT x) const { return impl_->value(*impl_->elastic, x); }

    int ALBody::elastic_gradient(const real_t* const SFEM_RESTRICT x, real_t* const SFEM_RESTRICT out) const {
        return impl_->elastic->gradient(impl_->displacement(x), out);
    }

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
