#ifndef SFEM_NODE_OBSTACLE_STEP_HPP
#define SFEM_NODE_OBSTACLE_STEP_HPP

#include <memory>

#include "sfem_AMGOptions.hpp"
#include "sfem_LinearizedStep.hpp"
#include "sfem_Observers.hpp"
#include "sfem_ObstacleCycle.hpp"
#include "sfem_ObstacleTangent.hpp"
#include "sfem_precision.hpp"

namespace sfem {

    class Function;
    class TimeScheme;
    class NodeObstacleContact;

    enum class ObstacleQP {
        MPRGP,      ///< gradient projections and CG with the diagonal's scaling
        MULTIGRID,  ///< ObstacleMultigrid, on one rank
        /// No QP but ObstacleCycle, on one rank, and MULTIGRID for the rest of a load step where that does not get to the
        /// solution, and for a step of the boundary that would squash the elements next to it.
        CYCLE
    };

    struct NodeObstacleStepOptions {
        /// The Newton tolerances, max(atol, rtol * reference): the QP is solved to a tenth of them.
        real_t atol{by_precision<real_t>(1e-8, 1e-5)};
        real_t rtol{by_precision<real_t>(1e-9, 1e-5)};
        /// Penetration admitted, a length.
        real_t gap_tol{0};
        int    qp_max_it{20000};
        /// The forcing term of an inexact Newton step: the QP stops once its projected gradient is
        /// qp_rtol times the iterate's merit (KKT residual and penetration), at the latest at a
        /// tenth of the Newton tolerance. Relative to the QP's own start it would not do: a node
        /// a rounding error off its bound counts its whole reaction there, which the KKT residual
        /// does not, so that start stays of the size of the reactions however far Newton is.
        real_t qp_rtol{by_precision<real_t>(1e-10, 1e-6)};
        /// A QP stopped by qp_max_it is the step as it stands, not a failure to retry.
        bool qp_accept_capped{false};
        /// With Newton managing the tangent's projection (tangent_projection: on_failure), a QP on
        /// the tangent itself that qp_max_it stopped counts as negative curvature: the iteration is
        /// repeated on the projected tangent. MPRGP converges on a positive definite operator; on
        /// an indefinite one it can stall without meeting a negative curvature direction. It comes
        /// before qp_accept_capped, which then takes a capped QP on the projected tangent. Not in
        /// the step that carries the boundary's increment (LinearizedStep::set_carries_increment),
        /// which Newton takes whole: there a capped QP falls back as without this option.
        bool qp_capped_projects{false};
        ObstacleQP qp_solver{ObstacleQP::MPRGP};
        /// MULTIGRID and CYCLE: their levels.
        AMGOptions amg;
        ObstacleCycle::Options cycle;
        /// The obstacle's curvature in the tangent.
        bool curvature{true};
        /// The QP's tangent: assembled (BSR, with its storage_bytes) or applied term by term
        /// (INEXACT, MF), ObstacleTangent.
        ObstacleTangent::Options tangent;
    };

    /// Newton's step with a rigid obstacle (NodeObstacleContact): the linearised problem is the QP
    /// with n_i . dx_i <= gap_i, solved exactly by MPRGP in the contact nodes' frames, Jacobi-scaled
    /// (the variables z = D^{1/2} y, D the tangent's diagonal, its mean over a contact node's three:
    /// the bounds stay a box; 1.06 to 1.43 times faster on the valve-containment cases, at the same
    /// accuracy: MPRGP stops on the unscaled projected gradient); the tangent
    /// carries the constraints' curvature; convergence is measured on KKT (stationarity and
    /// complementarity as forces, penetration as a length).
    ///
    /// Complementarity is scaled by each dof's stiffness k: the diagonal of the tangent at the
    /// reference configuration, plus the inertia c0 M of the step's time scheme when there is one
    /// (`scheme` null: a steady or quasi-static step). When MPRGP stops (an
    /// indefinite tangent during an impact) the step is solved again with the curvature term
    /// projected, then with the tangent's diagonal shifted by a growing fraction of itself. It runs
    /// where the function does.
    class NodeObstacleStep final : public LinearizedStep {
    public:
        static std::shared_ptr<NodeObstacleStep> create(const std::shared_ptr<Function>            &f,
                                                        const std::shared_ptr<NodeObstacleContact> &contact,
                                                        const std::shared_ptr<TimeScheme>          &scheme,
                                                        const NodeObstacleStepOptions              &options);
        ~NodeObstacleStep() override;

        const char *name() const override { return "node_obstacle"; }

        int                    begin_step(const StepContext &context) override;
        /// The reference stiffness, the step length and shift it was assembled for, the power
        /// method's vector, and the contact's penetration still to release.
        int                    write_state(Checkpoint &checkpoint) const override;
        int                    read_state(const Checkpoint &checkpoint) override;
        StepMeasure            measure(const real_t *const x, const real_t *const r) override;
        int                    linearize(const real_t *const x, const real_t *const r) override;
        int                    solve(const real_t *const x, const real_t *const r, real_t *const dx) override;
        /// The solve that carries the boundary's increment keeps a failed QP's fallbacks: neither
        /// negative curvature nor qp_capped_projects hands it to the projected tangent.
        void                   set_carries_increment(const bool on) override;
        /// Bounds nothing: how much of its step Newton takes is what the next shift of the tangent goes by.
        bool                   bound(const real_t *const dx, const real_t alpha, real_t *const x) override;
        std::shared_ptr<Merit> merit() override;
        int                    iterations() const override;
        /// The material's tangent projected to positive semidefinite (NewtonOptions::tangent_projection):
        /// an assembled tangent of operators that project theirs.
        bool tangent_projection_supported() const override;
        void set_tangent_projection(const bool on) override;
        /// Of the measure, for the QP and the cycles; until then what atol and rtol make of the step's first.
        void set_tolerance(const real_t tol) override;
        /// The last solve's QP met a direction of no positive curvature.
        bool met_negative_curvature() const override;
        /// It was ObstacleCycle's.
        bool solved_nonlinear() const override;
        /// The last solve's fallbacks: the obstacle's curvature projected, the diagonal shifted.
        bool   projected_curvature() const override;
        real_t diagonal_shift() const override;
        void account(MemoryLedger &ledger) const override;
        /// The obstacle's gap is linearised: Newton measures every iterate.
        bool solves_linear_function_exactly() const override { return false; }

        /// The obstacle's reaction at the last measured state, -mu_i n_i: in the step's scaling,
        /// where the material force enters both ends of a trapezoidal step and the contact force
        /// once, the physical force is half of it.
        void reaction(real_t *const out) const;

    private:
        NodeObstacleStep();

        class Impl;
        std::unique_ptr<Impl> impl_;
    };


}  // namespace sfem

#endif  // SFEM_NODE_OBSTACLE_STEP_HPP
