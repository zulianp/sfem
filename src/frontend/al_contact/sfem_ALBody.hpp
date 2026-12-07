#ifndef SFEM_AL_BODY_HPP
#define SFEM_AL_BODY_HPP

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#include <memory>

namespace sfem {

    /// Tet4 body of the augmented-Lagrangian self-contact solver (ALSelfContact): compressible neo-Hookean
    /// elasticity with a variational Kelvin-Voigt dissipation potential (sfem_al_kernels.hpp), lumped mass
    /// and gravity along -z. States are positions, AoS (3 per node).
    ///
    /// The tangents come from one dP/dF per element: the exact K_e = V_e G_e^T A G_e and the projected
    /// K_e^+ = V_e G_e^T |A| G_e, |A| = Q |Lambda| Q^T (project_abs_symmetric, sfem_TangentProjection.hpp).
    class ALBody {
    public:
        ALBody();
        ~ALBody();

        /// Elements with a negative reference volume are reoriented (first two nodes swapped) in an internal
        /// copy of the connectivity; the mesh is not modified.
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

        /// Oriented connectivity (4 x n_elements)
        const SharedBuffer<idx_t*>& elements() const;
        /// Reference positions (AoS, 3 x n_nodes)
        const SharedBuffer<real_t>& reference_positions() const;
        const SharedBuffer<real_t>& lumped_mass() const;
        /// Gravity load (AoS, 3 x n_nodes)
        const SharedBuffer<real_t>& external_force() const;

        /// Elastic energy plus dt times the dissipation potential over the step from xn; +inf if a tet inverts.
        real_t value(const real_t* const SFEM_RESTRICT x, const real_t* const SFEM_RESTRICT xn, const real_t dt) const;

        /// out += internal force (gradient of value with respect to x)
        int gradient(const real_t* const SFEM_RESTRICT x,
                     const real_t* const SFEM_RESTRICT xn,
                     const real_t                      dt,
                     real_t* const SFEM_RESTRICT       out) const;

        /// Element tangents, 144 per element (row-major, rows 3 a + i): exact into Ke, projected into Kp
        /// (either may be null).
        int element_tangents(const real_t* const SFEM_RESTRICT x,
                             const real_t* const SFEM_RESTRICT xn,
                             const real_t                      dt,
                             real_t* const SFEM_RESTRICT       Ke,
                             real_t* const SFEM_RESTRICT       Kp) const;

        /// Smallest det F over the elements
        /// Projection of dP/dF in element_tangents' Kp: ABS (|A| = Q |L| Q^T, default) or CLAMP (negative
        /// eigenvalues set to 0)
        enum Projection : int { ABS = 0, CLAMP = 1 };
        void set_projection(const Projection projection);

        real_t min_jacobian(const real_t* const SFEM_RESTRICT x) const;

        /// Elements with det F <= 0
        ptrdiff_t count_inverted(const real_t* const SFEM_RESTRICT x) const;

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_AL_BODY_HPP
