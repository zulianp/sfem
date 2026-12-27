#ifndef SFEM_AL_BODY_HPP
#define SFEM_AL_BODY_HPP

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#include <memory>

namespace sfem {

    class TimeScheme;

    /// Tet4 body of the augmented-Lagrangian self-contact solver (ALSelfContact): lumped mass, gravity along
    /// -z, and its material, compressible neo-Hookean elasticity with a variational Kelvin-Voigt dissipation
    /// potential. States are positions, AoS (3 per node).
    ///
    /// The material is the generated operator `GeneratedNeoHookeanKelvinVoigt` (codegen material
    /// `neohookean_kelvin_voigt`), evaluated at the displacement x - X: per step the energy
    /// psi(F) + phi(Ed) / s with Ed = (s C + H) / 2, where s is the time scheme's shift and
    /// H = sum_k c_k C(x_k) its history applied to C (TimeScheme::multistep_*), set by begin_step into the
    /// operator's integration-point field. Its tangents are assembled by the operator, exact or projected to
    /// positive semidefinite per quadrature point (Op::set_tangent_projection). The elastic part alone, for
    /// the energy balance, is `GeneratedNeoHookeanOgden` (codegen material `neohookean_ogden`).
    class ALBody {
    public:
        ALBody();
        ~ALBody();

        /// The reference elements must be positively oriented.
        static std::shared_ptr<ALBody> create(const std::shared_ptr<Mesh>& mesh,
                                              const real_t                 youngs_modulus,
                                              const real_t                 poisson_ratio,
                                              const real_t                 eta_shear,
                                              const real_t                 eta_bulk,
                                              const real_t                 density,
                                              const real_t                 gravity);

        std::shared_ptr<Mesh> mesh() const;
        ptrdiff_t             n_nodes() const;
        ptrdiff_t             n_elements() const;

        /// Connectivity (4 x n_elements)
        const SharedBuffer<idx_t*>& elements() const;
        /// Reference positions (AoS, 3 x n_nodes)
        const SharedBuffer<real_t>& reference_positions() const;
        const SharedBuffer<real_t>& lumped_mass() const;
        /// Gravity load (AoS, 3 x n_nodes)
        const SharedBuffer<real_t>& external_force() const;

        /// Open a step of the scheme (after its begin_step): its shift, and its history applied to C per
        /// element. The scheme's history must be a multistep combination of past solutions (BDF, backward Euler).
        void begin_step(const TimeScheme& scheme);

        /// Elastic energy plus the dissipation potential phi(Ed) / s of the step opened by begin_step; +inf if
        /// a tet inverts.
        real_t value(const real_t* const SFEM_RESTRICT x) const;

        /// out += internal force (gradient of value with respect to x)
        int gradient(const real_t* const SFEM_RESTRICT x, real_t* const SFEM_RESTRICT out) const;

        /// values += the tangent at x, exact or projected, as 3 x 3 blocks on a node graph (rowptr, colidx): any
        /// sorted pattern containing the mesh's.
        int hessian_bsr(const real_t* const SFEM_RESTRICT  x,
                        const bool                         projected,
                        const count_t* const SFEM_RESTRICT rowptr,
                        const idx_t* const SFEM_RESTRICT   colidx,
                        real_t* const SFEM_RESTRICT        values) const;
#if !SFEM_REAL_T_IS_FLOAT32
        /// The same in single precision, assembled so by the generated operator (Op::hessian_bsr_typed)
        int hessian_bsr(const real_t* const SFEM_RESTRICT  x,
                        const bool                         projected,
                        const count_t* const SFEM_RESTRICT rowptr,
                        const idx_t* const SFEM_RESTRICT   colidx,
                        float* const SFEM_RESTRICT         values) const;
#endif

        /// D += the diagonal 3 x 3 blocks of the tangent at x, exact or projected, 6 per node (00, 01, 02, 11,
        /// 12, 22)
        int hessian_block_diag(const real_t* const SFEM_RESTRICT x, const bool projected, real_t* const SFEM_RESTRICT D) const;

        /// The elastic energy alone (no dissipation, no open step needed); +inf if a tet inverts.
        real_t elastic_value(const real_t* const SFEM_RESTRICT x) const;
        /// out += the elastic internal force alone
        int    elastic_gradient(const real_t* const SFEM_RESTRICT x, real_t* const SFEM_RESTRICT out) const;

        /// Smallest det F over the elements
        real_t min_jacobian(const real_t* const SFEM_RESTRICT x) const;

        /// Elements with det F <= 0
        ptrdiff_t count_inverted(const real_t* const SFEM_RESTRICT x) const;

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_AL_BODY_HPP
