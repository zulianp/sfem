#ifndef SFEM_AL_SELF_CONTACT_HPP
#define SFEM_AL_SELF_CONTACT_HPP

#include "sfem_ALBody.hpp"
#include "sfem_ALPairs.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "sfem_precision.hpp"

#include <functional>
#include <memory>

namespace sfem {

    class TimeScheme;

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
        int    mu_stall{5};           ///< A cycling outer map (damping on its floor this many iterations in a row)
                                      ///< scales mu by mu_stall_factor (0: off) ...
        real_t mu_stall_factor{2};    ///< ... > 1: stiffer, past mu_grow, up to mu_stall_max times its initial value;
                                      ///< < 1: softer, down to mu_balance_min times it, no more slow-progress doubling
        real_t mu_stall_max{1024};
        real_t pair_growth{0};        ///< Give a step up (not converged) once its pairs exceed pair_growth times
                                      ///< max(pairs at its start, 1e4) (0: off)
        real_t mu_balance{0};         ///< Residual balancing of mu, factor eta (0: off; in place of the mu_slow rule):
                                      ///< double mu when the multiplier change / mu exceeds eta times the move of the
                                      ///< subproblem's solution, halve it in the opposite case ...
        real_t mu_balance_min{0.0625};  ///< ... within [mu_balance_min, mu_grow] times its initial value (also the
                                        ///< lower bound of a softening mu_stall_factor)
        real_t tol_len_rel{1e-2};     ///< Caught-up path and complementarity: tol_len_rel delta
        bool   exact_first{true};     ///< Exact elastic tangent first, projected on failure (else projected only)
        real_t tol{-1};               ///< Gradient tolerance; < 0: 1e-6 (float32: 1e-4) max(1, |f_ext|)
        int    ccd_max_depth{69};     ///< sccd narrow phase
        real_t ccd_tol{1e-8};         ///< sccd narrow phase
        int    pair_selection{0};     ///< New pairs: 0 the earliest impact of a vertex (paper), 1 every impact
        real_t trust_radius{0};       ///< Full solves stay within trust_radius h of the path x (0: off)
        bool   trust_adaptive{true};  ///< Halve / double the radius on the next CCD (within [delta, h])
        int    anderson{0};           ///< Anderson depth on the multipliers once the path has caught up (0: off, at most 8)
        int       linear_solver{-1};     ///< Newton systems: 0 CHOLMOD, 1 PCG with 3x3 block Jacobi (of the projected tangent), -1 by size
        ptrdiff_t pcg_min_dofs{10000};   ///< linear_solver -1: PCG from this many dofs on, CHOLMOD below
        real_t linear_rtol{by_precision<real_t>(1e-6, 1e-4)};  ///< PCG: relative residual tolerance
        real_t linear_atol{1e-10};    ///< PCG: absolute residual tolerance
        int    linear_bsr{1};         ///< PCG: the matrix as 3 x 3 BSR (1) or scalar CRS (0); CHOLMOD always CRS
        int    linear_f32{0};         ///< PCG on BSR: the matrix held and applied in single precision (1), the material's
                                      ///< tangent assembled so by the generated operator; vectors and preconditioner in double
        int    linear_qbsr{0};        ///< PCG on BSR: the matrix as sfem's quantized BSR (inexact::create_bsr_store, SELL-16,
                                      ///< upper difference form) for the material's tangent alone: 16 (f16 codes), 8 (i8, a
                                      ///< scale per block), 32 (f32); 0 off. Mass and fixed-row identity in its diagonal
                                      ///< pass; the contact applied beside it in double. Takes precedence over f32
        int    linear_max_it{1000};   ///< PCG: iterations per solve
        int    linear_fused{0};       ///< PCG on BSR or quantized BSR: the iteration's vector work fused (1): two passes and the
                                      ///< product with p . Ap taken in it, instead of sfem's CG's six; the same recurrences
        int    verbose{0};            ///< 1: a line per outer iteration, 2: also per Newton iteration, 3: also the PCG residual
        bool   energy_diagnostics{false};  ///< Split the work of the normal multipliers over the step (ALStepInfo::work_*)

        /// `defaults` with the values set in the environment: AL_DELTA, AL_MU (friction), AL_EXACT_FIRST, AL_TOL,
        /// AL_ALL_PAIRS (pair_selection), AL_MU_STALL, AL_MU_STALL_FACTOR, AL_MU_STALL_MAX, AL_PAIR_GROWTH, AL_MU_BALANCE,
        /// AL_MU_BALANCE_MIN, AL_TRUST (trust_radius), AL_TRUST_ADAPTIVE, AL_ANDERSON, AL_PCG (linear_solver), AL_PCG_MIN_DOFS,
        /// AL_PCG_RTOL, AL_PCG_ATOL, AL_PCG_BSR, AL_PCG_F32, AL_PCG_QBSR, AL_PCG_FUSED, AL_PCG_MAX_IT, AL_VERBOSE,
        /// AL_ENERGY (energy_diagnostics)
        static ALSelfContactParameters create_from_env(const ALSelfContactParameters& defaults);
    };

    struct ALStepInfo {
        int       outer{0};
        int       newton{0};
        int       added{0};
        int       accelerated{0};  ///< Outer iterations with an Anderson step
        int       trust_hits{0};   ///< Full solves stopped at the trust region
        int       mu_stalls{0};    ///< Doublings of mu on a cycling outer map (mu_stall)
        int       mu_balanced{0};  ///< Changes of mu by residual balancing (mu_balance)
        long      linear_its{0};   ///< PCG iterations (0 with CHOLMOD)
        bool      converged{false};
        bool      pair_blowup{false};  ///< Given up: the pairs outgrew pair_growth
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

        /// The time integration: a TimeScheme carrying an inertia (InertiaPotential, the step's alpha m (x -
        /// u_hat)) whose history is a multistep combination of past solutions (TimeScheme::multistep_*, for the
        /// strain rate of the dissipation): BDF2Scheme, of order 1 (backward Euler) or 2. Default: BDF2Scheme of
        /// order 1, at rest in the reference configuration. The solver advances it.
        void                        set_time_scheme(const std::shared_ptr<TimeScheme>& scheme);
        std::shared_ptr<TimeScheme> time_scheme() const;

        /// One step of length dt at time t0 from xn, the solution the time scheme carries (its last advance or
        /// carried state): x at t0 + dt and the scheme's velocity there. A converged step (info.converged)
        /// advances the scheme to x; otherwise it is left as it was, for a retry (e.g. with a shorter dt).
        ALStepInfo step(const real_t* const SFEM_RESTRICT xn,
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

        /// A checkpoint (sfem_Checkpoint.hpp) in the folder `path`, the newest of the last two kept: the step,
        /// t, x, v, the pairs and their multipliers, the time scheme's state. read_checkpoint also reads a
        /// version 2 ckpt.bin file (al_twist_io.py), without the scheme's state, and then restarts the scheme
        /// from (x, v) (TimeScheme::set_carried_state: a multistep method restarts as on its first step).
        /// A version 3 ckpt.bin (al_twist before sfem_Checkpoint) also restores BDF2Scheme's state.
        /// `level` and `streak` are the caller's substepping: the halvings and the substeps since the last change;
        /// a checkpoint without them leaves them as they are.
        int write_checkpoint(const char* const                 path,
                             const int                         step,
                             const real_t                      t,
                             const real_t* const SFEM_RESTRICT x,
                             const real_t* const SFEM_RESTRICT v,
                             const int                         level  = 0,
                             const int                         streak = 0) const;

        int read_checkpoint(const char* const path,
                            int* const        step,
                            real_t* const     t,
                            real_t* const     x,
                            real_t* const     v,
                            int* const        level  = nullptr,
                            int* const        streak = nullptr);

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_AL_SELF_CONTACT_HPP
