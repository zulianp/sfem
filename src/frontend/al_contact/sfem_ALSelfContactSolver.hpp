#ifndef SFEM_AL_SELF_CONTACT_SOLVER_HPP
#define SFEM_AL_SELF_CONTACT_SOLVER_HPP

#include "sfem_ALPairs.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_NonlinearSolver.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#include <memory>

namespace sfem {

    class Function;

    /// Options of ALSelfContactSolver (contact.al_self; defaults as al_twist's)
    struct ALSelfContactOptions {
        real_t delta{-1};             ///< Contact offset (absolute length); required
        real_t tol{-1};               ///< Gradient tolerance of the subproblems (absolute); required
        real_t friction{0};           ///< Coulomb coefficient of the self-contact pairs
        real_t C_mu{0.1};             ///< Penalty mu = C_mu max_i (projected tangent's diagonal at the step's start)
        real_t Gamma{0.9};            ///< Decay of the weight of inactive pairs; they leave below 0.01
        real_t ccd_fraction{0.9};     ///< Fraction of the earliest time of impact the path advances
        real_t eps{1e-3};             ///< Termination: prod_{k >= kmin} (1 - alpha_k) < eps
        int    kmin{2};               ///< First outer iteration counted in the termination product
        bool   converge{true};        ///< Also require a settled step (else the paper's inexact scheme)
        real_t tol_rel{1e-2};         ///< Settled multipliers: change <= tol_rel max lambda
        int    max_outer{300};        ///< Outer (multiplier) iterations per step
        int    max_newton{30};        ///< Newton iterations per subproblem
        real_t mu_slow{0.5};          ///< Double mu when the multiplier change shrinks by less than this factor ...
        real_t mu_grow{32};           ///< ... up to mu_grow times its initial value
        int    mu_stall{5};           ///< A cycling outer map (damping on its floor this many iterations) scales mu (0: off) ...
        real_t mu_stall_factor{2};    ///< ... by this: > 1 stiffer, up to mu_stall_max mu0; < 1 softer, down to mu_balance_min mu0
        real_t mu_stall_max{1024};
        real_t pair_growth{0};        ///< Give a step up once its pairs exceed pair_growth max(pairs at its start, 1e4) (0: off)
        real_t mu_balance{0};         ///< Residual balancing of mu, factor eta (0: off; replaces the mu_slow rule)
        real_t mu_balance_min{0.0625};  ///< Its lower bound, times mu0 (also a softening mu_stall_factor's)
        real_t tol_len_rel{1e-2};     ///< Caught-up path and complementarity: tol_len_rel delta
        int    ccd_max_depth{69};     ///< sccd narrow phase
        real_t ccd_tol{1e-8};         ///< sccd narrow phase
        /// Quad skins (HEX8): also the face-face query, which finds the contacts vertex-face and edge-edge miss
        /// on curved quads (an edge inside a face, two faces inside both), as typed pairs, and the commit check
        /// counts intersecting faces. Off: vertex-face and edge-edge only, as on triangles (incomplete).
        bool   ccd_face_face{true};
        /// Its witness distance, times delta: two faces that come within it report that time (never later than
        /// their contact). Tangential first contacts cost the exact search ~ curvature L^2 / tol boxes; the
        /// constraint keeps the surfaces delta apart, so pairs found within a fraction of delta are pairs anyway.
        real_t ccd_witness{0.5};
        bool   all_impacts{false};    ///< New pairs: every impact (else the earliest of each vertex, the paper's)
        /// Pairs found ahead of the path (preemptive), from the CCD's times of impact measured on x -> xh:
        /// ABSOLUTE: CCD on x -> x + s (xh - x), every impact up to s (the vertex filter capped at 1, so with
        /// all_impacts false nothing beyond xh joins); RELATIVE: of the impacts up to s ETOI (ETOI: the earliest
        /// on x -> xh, 1 without one), CCD beyond xh only when s ETOI > 1, the vertex filter capped at s ETOI.
        /// s = 1, ABSOLUTE: the paper's, no look-ahead (the default: pairs found ahead of the path are harmful).
        enum class Lookahead { ABSOLUTE, RELATIVE };
        Lookahead lookahead_mode{Lookahead::ABSOLUTE};
        real_t    lookahead{1};       ///< s
        real_t trust_radius{0};       ///< Full solves stay within trust_radius h of the path x (0: off)
        bool   trust_adaptive{true};  ///< Halve / double the radius on the next CCD (within [delta, h])
        bool   check_intersections{true};  ///< Every committed step: no surface crossings, no inverted element

        /// The Newton systems
        enum class Linear { AUTO, CHOLMOD, CG };
        Linear    linear{Linear::AUTO};
        ptrdiff_t cg_min_dofs{10000};  ///< AUTO: CG from this many dofs on, CHOLMOD below
        real_t    rtol{1e-6};          ///< CG: relative residual tolerance
        real_t    atol{1e-10};         ///< CG: absolute residual tolerance
        int       max_it{1000};        ///< CG: iterations per solve
        /// CG: the tangent as 3 x 3 BSR in double (F64) or single precision (F32, assembled so), or the
        /// material's part in sfem's quantized BSR, the inertia and the contact applied beside it in double
        /// (QBSR16: f16 codes, QBSR8: i8 with a scale per block, QBSR32: f32)
        enum class Storage { F64, F32, QBSR16, QBSR8, QBSR32 };
        Storage storage{Storage::F64};
        bool    fused{false};          ///< CG on BSR: the iteration's vector work fused into two passes
        int     verbose{0};            ///< 1: a line per outer iteration, 2: per Newton iteration, 3: CG residuals
    };

    /// The last solve
    struct ALSelfContactStats {
        int       outer{0};
        int       newton{0};
        int       added{0};
        int       trust_hits{0};   ///< Full solves stopped at the trust region
        int       mu_stalls{0};    ///< Changes of mu on a cycling outer map (mu_stall)
        int       mu_balanced{0};  ///< Changes of mu by residual balancing (mu_balance)
        long      linear_its{0};   ///< CG iterations (0 with CHOLMOD)
        bool      converged{false};
        bool      pair_blowup{false};  ///< Given up: the pairs outgrew pair_growth
        ptrdiff_t n_pairs{0};
        ptrdiff_t n_active{0};
        real_t    min_distance{0};  ///< Over the pairs at the end (NaN without pairs)
        real_t    mu{0};
        real_t    beta{1};
        /// Of the last committed step (check_intersections)
        ptrdiff_t crossings{0};
        ptrdiff_t inverted{0};
    };

    /// Penetration-free self-contact with implicit Coulomb friction by an augmented Lagrangian over
    /// CCD-detected primitive pairs of the body's skin (Zheng, Luo, Li, arXiv 2512.12151; port of
    /// prototype2/proto9.py), as the nonlinear solver of a step: the Playground's contact.backend al_self.
    ///
    /// The body is the function `f`: its energy (the material, the time scheme's inertia through the
    /// material that holds the scheme, the loads), gradient and tangent (BSR, projected per quadrature point
    /// on demand), its constraints (the prescribed dofs). A step alternates a penetrating solver iterate xh
    /// with a penetration-free path x, both displacements:
    /// - the pairs of the active set are linearised at x: c_i(xh) = d_i(x) + n_i . sum_j w_ij (xh - x)_j - delta;
    /// - Newton on the Lagrangian E(xh) + sum_i gamma_i / (2 mu) (<lambda_i - mu c_i>_+^2 - lambda_i^2) +
    ///   friction (multipliers fixed): the exact tangent first, the projected one where its step fails;
    /// - multiplier updates, then CCD (sccd) on x -> xh: the path advances by alpha = min(1, ccd_fraction toi),
    ///   halved while an element inverts, and the earliest new pairs per vertex join the active set.
    /// The step's solution is the path x. Its first iterate xh is what `solve` receives (the predictor, with
    /// the step's prescribed values). A solve starts from the committed pairs, so a retried step (shorter)
    /// does not see the failed attempt's.
    ///
    /// Host, one rank, a single block of TET4 (a triangle skin) or HEX8 (a quad skin: the faces are bilinear
    /// patches, so beside vertex-quad and edge-edge pairs, sccd's face-face query finds edge-face and
    /// face-face contacts; every pair at its features' closest points, their parameters frozen in the
    /// linearisation).
    class ALSelfContactSolver final : public NonlinearSolver {
    public:
        static std::shared_ptr<ALSelfContactSolver> create(const std::shared_ptr<Function>& f, const ALSelfContactOptions& options);

        ALSelfContactSolver();
        ~ALSelfContactSolver() override;

        /// The step's start: the committed solution (the initial one at the start of a run).
        int set_start(const real_t* const u);

        NonlinearReport solve(const StepContext& context, real_t* const u) override;
        /// The path's solution and the pairs become the next step's start; with check_intersections fails on
        /// a surface crossing or an inverted element.
        int commit(const real_t* const u) override;

        /// The committed displacement and pairs (sections al_self.*).
        int write_state(Checkpoint& checkpoint) const override;
        int read_state(const Checkpoint& checkpoint) override;

        /// What it keeps between steps, for the memory probe: the system's values and structure, its
        /// vectors, the surface and the pairs (CCD's and CHOLMOD's own allocations are not seen).
        void account(MemoryLedger& ledger) const;

        const ALSelfContactStats& stats() const;
        std::shared_ptr<ALPairs>  pairs() const;
        real_t                    median_edge_length() const;

        /// Exact self-intersection test at the displacement u: surface edge-face crossings (no shared vertex;
        /// a quad face is its bilinear patch), on quad skins with ccd_face_face also pairs of faces that
        /// intersect (face_intersections), and inverted elements (HEX8: at the corners and the centre)
        int intersections(const real_t* const u, ptrdiff_t* const n_crossings, ptrdiff_t* const n_inverted) const;

        /// Pairs of surface faces sharing no node that intersect at the displacement u (quad skins with
        /// ccd_face_face; 0 otherwise), undecided ones included
        ptrdiff_t face_intersections(const real_t* const u) const;

        /// EXPERIMENT(adaptive dt): the largest change of ln det F between the displacements u_a and u_b over the
        /// elements' quadrature points (HEX8 2 x 2 x 2 Gauss, TET4 its one), +inf if either inverts an element.
        /// Host runs only (-1 on the device).
        real_t max_log_det_change(const real_t* const u_a, const real_t* const u_b) const;

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_AL_SELF_CONTACT_SOLVER_HPP
