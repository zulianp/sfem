#ifndef SFEM_AL_SELF_CONTACT_HPP
#define SFEM_AL_SELF_CONTACT_HPP

#include "sfem_ALBody.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#include <functional>
#include <memory>

namespace sfem {

    /// Parameters of ALSelfContact (defaults as prototype2/proto9.Problem9)
    struct ALSelfContactParameters {
        real_t delta{1e-3};           ///< Contact offset (absolute length)
        real_t friction{0.3};         ///< Coulomb coefficient of the self-contact pairs
        real_t C_mu{0.1};             ///< Penalty mu = C_mu max_i (K+_ii + m_i / dt^2) at the start of a step
        real_t Gamma{0.9};            ///< Decay of the weight of inactive pairs; they leave below 0.01
        real_t ccd_fraction{0.9};     ///< Fraction of the earliest time of impact the path advances
        real_t eps{1e-3};             ///< Termination: prod_{k >= kmin} (1 - alpha_k) < eps
        int    kmin{2};               ///< First outer iteration counted in the termination product
        bool   converge{true};        ///< Also require a settled step (else the paper's inexact scheme)
        real_t tol_rel{1e-2};         ///< Settled multipliers: change <= tol_rel max lambda
        int    max_outer{300};        ///< Outer (multiplier) iterations per step
        int    max_newton{30};        ///< Newton iterations per subproblem
        real_t mu_slow{0.5};          ///< Double mu when the multiplier change shrinks by less than this factor
        real_t mu_grow{32};           ///< ... up to mu_grow times its initial value
        real_t tol_len_rel{1e-2};     ///< Caught-up path and complementarity: tol_len_rel delta
        bool   exact_first{true};     ///< Exact elastic tangent first, projected on failure (else projected only)
        real_t tol{-1};               ///< Gradient tolerance; < 0: 1e-6 max(1, |f_ext|)
        int    ccd_max_depth{69};     ///< sccd narrow phase
        real_t ccd_tol{1e-8};         ///< sccd narrow phase
        int    pair_selection{0};     ///< New pairs: 0 the earliest impact of a vertex (paper), 1 every impact
        real_t ccd_lookahead{1};      ///< CCD on x -> x + s (xh - x); impacts beyond xh join as preemptive pairs
        real_t trust_radius{0};       ///< Full solves stay within trust_radius h of the path x (0: off)
        bool   trust_adaptive{true};  ///< Halve / double the radius on the next CCD (within [delta, h])
        int    anderson{0};           ///< Anderson depth on the multipliers once the path has caught up (0: off, at most 8)
        int       linear_solver{-1};     ///< Newton systems: 0 CHOLMOD, 1 PCG with 3x3 block Jacobi (of the projected tangent), -1 by size
        ptrdiff_t pcg_min_dofs{10000};   ///< linear_solver -1: PCG from this many dofs on, CHOLMOD below
        real_t linear_rtol{1e-6};     ///< PCG: relative residual tolerance
        real_t linear_atol{1e-10};    ///< PCG: absolute residual tolerance
        int    linear_bsr{1};         ///< PCG: the matrix as 3 x 3 BSR (1) or scalar CRS (0); CHOLMOD always CRS
        int    linear_max_it{1000};   ///< PCG: iterations per solve
        int    verbose{0};            ///< 1: a line per outer iteration, 2: also per Newton iteration, 3: also the PCG residual
        bool   energy_diagnostics{false};  ///< Split the work of the normal multipliers over the step (ALStepInfo::work_*)
    };

    struct ALStepInfo {
        int       outer{0};
        int       newton{0};
        int       added{0};
        int       accelerated{0};  ///< Outer iterations with an Anderson step
        int       trust_hits{0};   ///< Full solves stopped at the trust region
        long      linear_its{0};   ///< PCG iterations (0 with CHOLMOD)
        bool      converged{false};
        ptrdiff_t n_pairs{0};
        ptrdiff_t n_active{0};
        real_t    min_distance{0};
        real_t    mu{0};
        real_t    beta{1};

        /// energy_diagnostics: work of the normal multiplier forces lambda_i w_ij n_i (pair frames at the end x)
        /// over the step xn -> x, W = sum_i lambda_i (c_i(x) - c_i^lin(xn)) with c^lin linearised at x, split as
        ///   W = work_complementarity + work_offset + work_curvature:
        ///   work_complementarity = sum lambda_i c_i(x)                 (gap left at the end)
        ///   work_offset          = -sum lambda_i c_i(xn)               (pairs starting inside the offset)
        ///   work_curvature       = sum lambda_i (c_i(xn) - c_i^lin(xn)) (the true gap at xn above its linearisation at x)
        real_t    work_contact{0};
        real_t    work_complementarity{0};
        real_t    work_offset{0};
        real_t    work_curvature{0};
        ptrdiff_t n_start_inside{0};  ///< Pairs with lambda > 0 and c(xn) < 0
    };

    /// The active set: primitive pairs of the surface sorted by (kind, first, second), with their normal
    /// multiplier, friction multiplier (3D, in the tangent plane of the last linearisation) and weight.
    /// Vertex-face: first is a surface vertex, second a surface face; edge-edge: first < second are edges of
    /// ALSelfContact::surface_edges.
    struct ALPairs {
        enum Kind : int { VERTEX_FACE = 0, EDGE_EDGE = 1 };

        ptrdiff_t             size{0};
        SharedBuffer<int>     kind;
        SharedBuffer<idx_t>   first;
        SharedBuffer<idx_t>   second;
        SharedBuffer<real_t>  lambda;
        SharedBuffer<real_t*> lambda_t;  // 3 x size
        SharedBuffer<real_t>  gamma;

        static std::shared_ptr<ALPairs> create(const ptrdiff_t size);
        std::shared_ptr<ALPairs>        clone() const;
    };

    /// Penetration-free self-contact with implicit Coulomb friction by an augmented Lagrangian over
    /// CCD-detected primitive pairs (Zheng, Luo, Li, arXiv 2512.12151; C++ port of prototype2/proto9.py).
    ///
    /// One backward Euler step alternates a penetrating solver iterate xh with a penetration-free path x:
    /// - the pairs of the active set are linearised at x: c_i(xh) = d_i(x) + n_i . sum_j w_ij (xh - x)_j - delta;
    /// - Newton on the Lagrangian E(xh) + sum_i gamma_i / (2 mu) (<lambda_i - mu c_i>_+^2 - lambda_i^2) +
    ///   friction (multipliers fixed), with CHOLMOD solves: the exact elastic tangent first, the projected one
    ///   when its step fails;
    /// - multiplier updates, then CCD (sccd) on x -> xh: the path advances by alpha = min(1, 0.9 toi) and the
    ///   earliest new pairs per vertex join the active set.
    /// Positions are AoS (3 per node of the body).
    class ALSelfContact {
    public:
        /// Positions (3 per fixed node, in the order of fixed_nodes) of the fixed nodes at time t
        using Drive = std::function<void(const real_t t, real_t* const x_fixed)>;
        /// First solver iterate of a step (the fixed nodes are then put at drive(t1))
        using Guess = std::function<void(const real_t* const xn, const real_t t0, const real_t t1, real_t* const xh)>;

        ALSelfContact();
        ~ALSelfContact();

        static std::shared_ptr<ALSelfContact> create(const std::shared_ptr<ALBody>& body,
                                                     const SharedBuffer<idx_t>&     fixed_nodes,
                                                     const ALSelfContactParameters& params);

        void set_drive(const Drive& drive);
        void set_guess(const Guess& guess);

        /// One step of length dt from (xn, vn) at time t0: x, v at t0 + dt (not converged if info.converged is false)
        ALStepInfo step(const real_t* const SFEM_RESTRICT xn,
                        const real_t* const SFEM_RESTRICT vn,
                        const real_t                      dt,
                        const real_t                      t0,
                        real_t* const SFEM_RESTRICT       x,
                        real_t* const SFEM_RESTRICT       v);

        /// Exact self-intersection test: surface edge-face crossings (no shared vertex) and inverted tets
        int intersections(const real_t* const SFEM_RESTRICT x, ptrdiff_t* const n_crossings, ptrdiff_t* const n_inverted) const;

        std::shared_ptr<ALPairs> pairs() const;
        void                     set_pairs(const std::shared_ptr<ALPairs>& pairs);

        /// Skin of the body (TRI3); its node_mapping() gives the body nodes
        std::shared_ptr<Mesh> surface() const;
        /// Surface edges (2 x n_edges, surface vertices) as numbered by sccd
        SharedBuffer<idx_t*> surface_edges() const;

        real_t median_edge_length() const;
        real_t gradient_tolerance() const;
        int    linear_solver() const;  ///< The solver in use: 0 CHOLMOD, 1 PCG

        int write_checkpoint(const char* const                 path,
                             const int                         step,
                             const real_t                      t,
                             const real_t* const SFEM_RESTRICT x,
                             const real_t* const SFEM_RESTRICT v) const;

        int read_checkpoint(const char* const path, int* const step, real_t* const t, real_t* const x, real_t* const v);

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_AL_SELF_CONTACT_HPP
