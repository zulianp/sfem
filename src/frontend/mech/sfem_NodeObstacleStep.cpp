#include "sfem_NodeObstacleStep.hpp"

#include <map>

#include "sfem_Checkpoint.hpp"
#include "sfem_log.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>

#include "sfem_blas_factory.hpp"
#include "sfem_mprgp.hpp"
#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#endif
#include "sfem_BSRTangent.hpp"
#include "sfem_ContactCommon.hpp"
#include "sfem_Function.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_Merit.hpp"
#include "sfem_NodeObstacleContact.hpp"
#include "sfem_ObstacleMultigrid.hpp"
#include "sfem_ObstacleTangent.hpp"
#include "sfem_OwnedReductions.hpp"
#include "sfem_ParallelOperator.hpp"
#include "sfem_PowerMethod.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_mask.hpp"
#include "sfem_mprgp.hpp"
#include "sfem_node_obstacle_kernels.hpp"

namespace sfem {

    namespace {
        /// The buffer itself on the host, a host copy of it on the device.
        SharedBuffer<real_t> on_host(const SharedBuffer<real_t> &buffer) {
#ifdef SFEM_ENABLE_CUDA
            if (buffer->mem_space() == MEMORY_SPACE_DEVICE) return smesh::to_host(buffer);
#endif
            return buffer;
        }
    }  // namespace

    class NodeObstacleStep::Impl {
    public:
        std::shared_ptr<Function>            f;
        std::shared_ptr<NodeObstacleContact> contact;
        std::shared_ptr<TimeScheme>          scheme;
        NodeObstacleStepOptions              options;
        std::shared_ptr<BLAS<real_t>>        blas;
        ptrdiff_t                            ndofs{0};
        std::unique_ptr<OwnedReductions>     reductions;
        std::shared_ptr<ObstacleTangent>     tangent;
        std::shared_ptr<Operator<real_t>>    tangent_op;
        // tangent_op on the host, whose product the QP's runs inside its own region.
        std::shared_ptr<TeamOperator<real_t>> tangent_team;
        std::shared_ptr<MPRGP<real_t>>       qp;
        std::shared_ptr<ObstacleMultigrid>    multigrid;  // instead of qp (options.qp_solver)
        std::shared_ptr<ObstacleCycle>        cycle;      // before a QP
        // The cycle did not get to the solution of this load step; and the last solve was its.
        bool cycle_failed{false};
        bool cycled{false};
        // The QP's operator, and the power method that bounds its spectrum when the tangent has no
        // bound to offer: its vector kept from one solve to the next.
        std::shared_ptr<Operator<real_t>>    qp_op;
        std::shared_ptr<PowerMethod<real_t>> power;
        SharedBuffer<real_t>                 eigen_vector, eigen_work;
        SharedBuffer<real_t>                 k_ref, projected, upper_bound, qp_rhs, framed, lift, diag, trial_r;
        // The QP's variables are y / scale, its bounds upper_bound / scale (scaled_bound), its
        // operator scale Q^T K Q scale; qp_tmp holds the unscaled product.
        SharedBuffer<real_t>                 scale, inverse_scale, scaled_bound, qp_tmp;
        real_t                               k_max{0};
        // The step length and the scheme's shift k_ref was assembled for (0: not yet).
        real_t                               k_ref_dt{0};
        // k_ref is the checkpoint's, which does not have the nodes that were held then: they are taken for the same.
        bool                                 k_ref_restored{false};
        real_t                               held_penetration{0};  // the deepest reported (NodeObstacleContact::held_penetration)
        real_t                               k_ref_shift{0};
        real_t                               tol{0};
        // The merit of the iterate measured last: the reference of the QP's forcing term.
        real_t                               merit{0};
        bool                                 first_measure{true};
        int                                  iterations{0};
        // Newton manages the tangent's projection (set_tangent_projection was called), and
        // whether it is projected now; whether the last QP met negative curvature.
        bool                                 projection_managed{false};
        bool                                 tangent_projected{false};
        bool                                 negative_curvature{false};
        // The solve carries the boundary's increment (set_carries_increment).
        bool                                 carries_increment{false};
        // The last solve's fallbacks: solved again with the curvature projected, and the fraction of
        // its diagonal the tangent was last shifted by (0: not shifted).
        bool                                 projected_curvature{false};
        real_t                               shift{0};
        // The QP by multigrid goes on from where the last one stopped, to a stationary point, to ten times its tolerance.
        bool past_curvature{false};
        // The shift the next QP by multigrid begins with (solve_multigrid).
        real_t soft_shift{0};
        // The least shift of the next solve by multigrid, the merit the last one started from, and how much of its step
        // Newton took.
        real_t least_shift{LEAST_SHIFT}, last_merit{0}, taken{0};
        // The curvature the QP is to solve with was set on this rank (solve's fallback), and the
        // last QP stopped before its iterations on a failure every rank shares (scaling, curvature).
        bool                                 curvature_set{true};
        bool                                 qp_unset{false};
        // ... and among those, a diagonal that failed on some rank (every rank's verdict).
        bool                                 qp_unscaled{false};
        // The last QP stopped at its most iterations, or on a direction of no positive curvature.
        bool qp_capped{false};
        bool qp_curved{false};
        // The curvature (NodeObstacleCurvature) the tangent has now.
        int curvature{NODE_OBSTACLE_CURVATURE_FULL};

        real_t kkt(const real_t *const r, real_t &penetration, const bool valid = true) {
            return contact->kkt_residual(r, k_ref->data(), projected->data(), &penetration, valid);
        }

        // scale = D^{-1/2} from the tangent as it stands, D its diagonal with each contact node's
        // three entries replaced by their mean (the trace, which the frames keep); the QP's bounds.
        int update_scaling() {
            SFEM_TRACE_SCOPE("NodeObstacleStep::update_scaling");
            // In the execution space; `diag` stays the shift's reference (solve).
            if (tangent->diagonal(inverse_scale->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            contact->upper_bound(qp->infty, lift->data(), upper_bound->data());
            contact->scaling(upper_bound->data(), inverse_scale->data(), scale->data(), scaled_bound->data());
            qp->set_upper_bound(scaled_bound);
            // Converged as the unscaled QP is, on the gradient of y = S z: S^{-1} times z's.
            qp->set_norm_weight(inverse_scale);
            qp->set_atol(qp_atol());
            return SFEM_SUCCESS;
        }

        real_t qp_atol() const { return std::max(real_t(0.1) * tol, options.qp_rtol * merit); }

        // The curvature's blocks at the contact nodes (add_to_blocks), from the first use on.
        SharedBuffer<real_t> curved;

        // The largest eigenvalue of the QP's operator by the power method, started from the last
        // solve's vector (a Newton step changes the operator little), with a margin: MPRGP's step
        // 1.95 / lambda must stay within 2 / lambda_max.
        real_t estimate_max_eig() {
            if (!power) {
                power        = std::make_shared<PowerMethod<real_t>>();
                auto b       = blas;
                // Over the owned rows of every rank: each rank stops at the same iteration, as the
                // product's halo exchange needs.
                auto owned   = reductions.get();
                power->norm2 = [owned](const std::ptrdiff_t, const real_t *const v) { return owned->norm2(v); };
                power->scal  = [b](const std::ptrdiff_t n, const real_t alpha, real_t *const v) { b->scal(n, alpha, v); };
                power->zeros = [b](const std::size_t n, real_t *const v) { b->zeros(n, v); };
                eigen_work = create_buffer<real_t>(ndofs, f->execution_space());
            }
            // From ones the first time; from where the last estimate left it after (a restart reads it).
            if (!eigen_vector) {
                eigen_vector = create_buffer<real_t>(ndofs, f->execution_space());
                blas->values(ndofs, 1, eigen_vector->data());
            }
            auto         op     = qp_op;
            const real_t lambda = power->max_eigen_value(
                    [op](const real_t *const in, real_t *const out) { op->apply(in, out); }, 1000, real_t(1e-3), ndofs, eigen_vector->data(), eigen_work->data());
            return real_t(1.02) * lambda;
        }

        int solve_qp(const real_t *const x, const real_t *const r) {
            SFEM_TRACE_SCOPE("NodeObstacleStep::solve_qp");
            // A scaling failed on one rank is decided on all: in the bound's max where the tangent
            // has one, otherwise before the power method's products.
            // So is a curvature the rank could not set.
            const bool diagonal_ok = update_scaling() == SFEM_SUCCESS;
            const bool scaled      = diagonal_ok && curvature_set;
            qp_unset               = false;
            qp_unscaled            = false;
            // Stopped before the QP, on every rank; whether some rank's diagonal failed, which no
            // other curvature mends, is taken here, on this failure's path only.
            auto unset = [this, diagonal_ok]() {
                qp_unset    = true;
                qp_unscaled = !reductions->all(diagonal_ok);
                return SFEM_FAILURE;
            };
            // The QP's iterations are the contact's debug output.
            qp->verbose = log_enabled(LOG_CONTACT, LOG_DEBUG);
            // Gershgorin's bound for S K S where the tangent has its rows: the scale is one per
            // contact node, so it commutes with the node's frame, and S Q^T K Q S = Q^T (S K S) Q has
            // the same eigenvalues.
            real_t bound = 0;
            {
                SFEM_TRACE_SCOPE("NodeObstacleStep::max_eig");
                bound = tangent->max_eig(scale->data(), scaled);
            }
            if (bound <= 0) {
                SFEM_TRACE_SCOPE("NodeObstacleStep::estimate_max_eig");
                if (!reductions->all(scaled)) return unset();
                bound = estimate_max_eig();
                // A non-finite estimate left its vector so: the next estimate (the retry, the
                // next step) starts from ones again.
                if (!std::isfinite(bound)) blas->values(ndofs, 1, eigen_vector->data());
            }
            if (!std::isfinite(bound)) return unset();
            if (multigrid) return solve_multigrid(x, r, bound);
            qp->set_max_eig(bound);
            blas->zaxpby(ndofs, -1, r, 0, r, qp_rhs->data());
            // The constrained rows are the identity: their right-hand side and start are the
            // increment the step arrived with.
            f->copy_constrained_dofs(lift->data(), qp_rhs->data());
            contact->to_frame(scale->data(), qp_rhs->data(), qp_rhs->data());
            contact->to_frame(inverse_scale->data(), lift->data(), framed->data());
            // framed is the scaled step in the frames (solve() takes it back).
            const int status = qp->apply(qp_rhs->data(), framed->data());
            iterations += qp->iterations();
            qp_capped = status != SFEM_SUCCESS && qp->iterations() >= options.qp_max_it;
            // A QP whose projected gradient rose far past its least has an energy that falls without
            // end: negative curvature that no conjugate direction met.
            qp_curved = qp->met_negative_curvature() || qp->met_divergence();
            return status;
        }

        // K + next D in place of K + shift D, D the diagonal of the tangent as it was before the first.
        void shift_to(const real_t next) {
            if (shift == 0) tangent->diagonal(diag->data());
            tangent->shift_diagonal(next - shift, diag->data());
            shift = next;
        }

        // The least and the most of its diagonal the tangent is shifted by within a solve by multigrid.
        static constexpr real_t LEAST_SHIFT = real_t(1e-5);
        static constexpr real_t SMALL_SHIFT = real_t(1e-4);
        // What the least may fall to: about what a body that turns in its seat has for stiffness, of either sign.
        static constexpr real_t FALLEN_SHIFT = by_precision<real_t>(1e-9, 1e-7);

        // The least shift by what the step on the last shifted tangent did to the merit, before the next solve. Where all of
        // the step left more than half of it Newton creeps: the shift is many times the stiffness of what is left to turn.
        // Where the merit rose, or the line search shortened the step, it was too long for its linearisation. (The parameter of
        // Levenberg and Marquardt; Newton keeps its rate only with a shift that vanishes: Li, Fukushima, Qi and Yamashita,
        // "Regularized Newton methods for convex minimization problems with singular solutions", Comput. Optim. Appl. 28, 2004.)
        void adapt_least_shift() {
            // The line search halves; the damped rule takes most of every step.
            const bool whole = taken > real_t(0.5);
            if (shift > 0) {
                if (merit > last_merit || (taken > 0 && !whole)) {
                    least_shift = std::min(10 * least_shift, LEAST_SHIFT);
                } else if (whole && merit > last_merit / 2) {
                    least_shift = std::max(least_shift / 10, FALLEN_SHIFT);
                }
                if (soft_shift > 0) soft_shift = least_shift;
            }
            last_merit = merit;
            taken      = 0;
        }

        bool stored_tangent() const {
            return options.tangent.format == op_type::INEXACT || options.tangent.format == op_type::SELL;
        }

        // Adds to the diagonal blocks of the function's Hessian what else the tangent has.
        int add_to_blocks(const real_t *const x, const real_t *const r, const int curvature_now, real_t *const blocks) {
            if (options.curvature) {
                if (!curved) curved = create_buffer<real_t>(6 * contact->size(), contact->execution_space());
                contact->curvature_blocks(x, r, k_ref->data(), curvature_now, curved->data());
            }
            contact->add_to_node_blocks(curved ? curved->data() : nullptr, shift, diag->data(), blocks);
            return SFEM_SUCCESS;
        }

        // The tangent at x with the obstacle's curvature for the residual r.
        int linearize(const real_t *const x, const real_t *const r, const int curvature_now) {
            if (tangent->assemble(x) != SFEM_SUCCESS) return SFEM_FAILURE;
            // y = K x: the QP's product writes tmp whole.
            tangent_op   = tangent->op();
            tangent_team = tangent->team();
            curvature    = curvature_now;
            return options.curvature ? tangent->set_curvature(x, r, k_ref->data(), curvature) : SFEM_SUCCESS;
        }

        // For the QP at x.
        int linearize_qp(const real_t *const x, const real_t *const r) {
            // On the projected tangent the obstacle's curvature is projected too, node by node: the QP
            // is then convex, as the material's share alone would leave it.
            if (linearize(x, r, tangent_projected ? NODE_OBSTACLE_CURVATURE_PSD : NODE_OBSTACLE_CURVATURE_FULL) != SFEM_SUCCESS) {
                return SFEM_FAILURE;
            }
            return SFEM_SUCCESS;
        }

        // Whether the next solve is the cycle's, on tangents of its own.
        bool cycles() const { return cycle && !cycle_failed; }

        // x + dx to the solution of the load step, or as far as the cycle gets; `framed` is x + dx. False where that is
        // nowhere better.
        bool solve_cycle(const real_t *const x, real_t *const dx, int &status) {
            real_t *const u = framed->data();
            blas->zaxpby(ndofs, 1, x, 1, dx, u);
            bool closer = false;
            if (!(carries_increment && cycle->collapses(x, u))) {
                ObstacleCycle::Problem problem;
                problem.k     = k_ref->data();
                problem.tol   = real_t(0.9) * tol;
                problem.merit = [this](const real_t *const, const real_t *const r) {
                    real_t       penetration = 0;
                    const real_t value       = kkt(r, penetration);
                    const real_t all         = value + k_max * penetration;
                    // Newton asks for the penetration by itself.
                    return penetration > options.gap_tol ? std::max(all, tol) : all;
                };
                problem.linearize =
                        [this](const real_t *const at, const real_t *const r, const bool whole, ObstacleLevels::Tangent &to) {
                            const bool all = whole && !tangent_projected;
                            if (linearize(at, r, all ? NODE_OBSTACLE_CURVATURE_FULL : NODE_OBSTACLE_CURVATURE_PSD) !=
                                SFEM_SUCCESS) {
                                return SFEM_FAILURE;
                            }
                            to.K      = tangent_op;
                            to.team_K = tangent_team;
                            to.stored = stored_tangent();
                            return SFEM_SUCCESS;
                        };
                problem.add_to_blocks = [this](const real_t *const at, const real_t *const r, real_t *const blocks) {
                    return add_to_blocks(at, r, NODE_OBSTACLE_CURVATURE_PSD, blocks);
                };
                // The QP's levels are the cycle's, too, which makes its own.
                multigrid->reset();
                status = cycle->solve(problem, u);
                iterations += cycle->iterations();
                closer = status == SFEM_SUCCESS || cycle->last_merit() < cycle->first_merit();
                // Above the tolerance it ended at its rounding, and what is left is the QP's.
                cycle_failed = status != SFEM_SUCCESS || !(cycle->last_merit() <= problem.tol);
                if (status != SFEM_SUCCESS && log_enabled(LOG_CONTACT, LOG_VERBOSE)) {
                    log_printf(LOG_CONTACT,
                               LOG_VERBOSE,
                               LOG_EVENT,
                               "contact cycle %s after %d at the merit %g: on with the QP",
                               cycle->stalled()  ? "stalled"
                               : cycle->capped() ? "stopped"
                                                 : "failed",
                               cycle->iterations(),
                               (double)cycle->last_merit());
                }
                // From x on the QP is to find the nodes in contact itself.
                if (!closer) multigrid->reset();
            }
            if (closer) {
                blas->zaxpby(ndofs, 1, u, -1, x, dx);
                f->copy_constrained_dofs(lift->data(), dx);
            }
            f->update(x);
            contact->update(x);
            return closer;
        }

        // The step itself in `framed`.
        int solve_multigrid(const real_t *const x, const real_t *const r, const real_t max_eig) {
            ObstacleMultigrid::Problem problem;
            problem.K       = tangent_op;
            problem.team_K  = tangent_team;
            problem.stored  = stored_tangent();
            problem.state   = x;
            problem.r       = r;
            problem.start   = lift->data();
            problem.scale   = scale->data();
            problem.max_eig = max_eig;
            problem.atol    = qp_atol();
            problem.add     = [this, x, r](real_t *const blocks) { return add_to_blocks(x, r, curvature, blocks); };
            problem.inverse_scale = inverse_scale->data();

            // The coarse spaces find what MPRGP stops before: a body that nothing but the obstacle holds turns with next to no
            // stiffness, or with less than none where its place in the seat is unstable. Shifted by more than it lacks such a
            // direction is one of positive curvature and the solve goes on from where it is. The next one begins with the
            // shift, and the one after without it if that was enough: Newton converges linearly with a shift. A tangent that
            // lacks more is for the caller.
            if (soft_shift > shift) shift_to(soft_shift);
            if (past_curvature) {
                problem.stationary = true;
                problem.atol *= 10;
                problem.start = framed->data();
            }
            int status = multigrid->solve(problem, framed->data());
            iterations += multigrid->iterations();
            if (status == SFEM_SUCCESS) soft_shift = 0;
            while (status != SFEM_SUCCESS && (multigrid->met_negative_curvature() || multigrid->stalled())) {
                const real_t next = std::max({least_shift, 2 * shift, shift + 2 * multigrid->deficit()});
                if (next > SMALL_SHIFT) break;
                shift_to(next);
                soft_shift = shift;
                if (log_enabled(LOG_CONTACT, LOG_VERBOSE)) {
                    log_printf(LOG_CONTACT,
                               LOG_VERBOSE,
                               LOG_EVENT,
                               "contact QP: tangent shifted by %g of its diagonal",
                               (double)shift);
                }
                problem.start = framed->data();
                status        = multigrid->solve(problem, framed->data());
                iterations += multigrid->iterations();
            }
            qp_capped = multigrid->capped();
            // A stall is that of a body with next to no stiffness against a turn, of either sign.
            qp_curved = multigrid->met_negative_curvature() || multigrid->stalled();
            return status;
        }

        // The last QP's step.
        void get_step(real_t *const dx) {
            if (multigrid) {
                blas->copy(ndofs, framed->data(), dx);
            } else {
                contact->from_frame(scale->data(), framed->data(), dx);
            }
            // MPRGP's recurrences leave rounding in the identity rows of the constrained dofs.
            f->copy_constrained_dofs(lift->data(), dx);
        }

        /// The merit at x with residual r: the KKT residual, penetration counted as k_max of it.
        real_t merit_at(const real_t *const x, const real_t *const r, const bool valid = true) {
            contact->update(x);
            real_t       penetration = 0;
            const real_t value       = kkt(r, penetration, valid);
            return value + k_max * penetration;
        }

        /// The merit at x, its residual evaluated here; +inf where it cannot be.
        real_t merit_value(const real_t *const x) {
            f->update(x);
            blas->zeros(ndofs, trial_r->data());
            // A failure on one rank reaches every rank through the KKT residual's sum.
            const bool evaluated = f->gradient(x, trial_r->data()) == SFEM_SUCCESS;
            if (evaluated) f->set_value_to_constrained_dofs(0, trial_r->data());
            const real_t m = merit_at(x, trial_r->data(), evaluated);
            return std::isfinite(m) ? m : std::numeric_limits<real_t>::infinity();
        }
    };


    NodeObstacleStep::NodeObstacleStep() : impl_(std::make_unique<Impl>()) {}
    NodeObstacleStep::~NodeObstacleStep() = default;

    std::shared_ptr<NodeObstacleStep> NodeObstacleStep::create(const std::shared_ptr<Function>            &f,
                                                               const std::shared_ptr<NodeObstacleContact> &contact,
                                                               const std::shared_ptr<TimeScheme>          &scheme,
                                                               const NodeObstacleStepOptions              &options) {
        const ExecutionSpace es = f->execution_space();
        if (contact->execution_space() != es) {
            fprintf(stderr, "NodeObstacleStep: the contact and the function must share an execution space\n");
            return nullptr;
        }

        std::shared_ptr<NodeObstacleStep> ret(new NodeObstacleStep());
        auto                             &impl = *ret->impl_;
        impl.f                                 = f;
        impl.contact                           = contact;
        impl.scheme                            = scheme;
        impl.options                           = options;
        impl.blas                              = blas<real_t>(es);
        impl.ndofs                             = f->space()->n_dofs();
        impl.reductions                        = std::make_unique<OwnedReductions>(f->space(), es);
        auto tangent                           = options.tangent;
        tangent.inexact.few_products           = options.qp_solver != ObstacleQP::MPRGP;
        impl.tangent                           = ObstacleTangent::create(f, contact, tangent);
        if (!impl.tangent) return nullptr;
        // The tangent's product runs inside the QP's region where it has a team form (team()): the
        // assembled host tangent, and the composed one over a team material (sfem_TeamOperator.hpp).
        const bool in_region = impl.tangent->team_capable();

        for (auto *buffer : {&impl.k_ref, &impl.projected, &impl.upper_bound, &impl.qp_rhs, &impl.framed, &impl.lift, &impl.diag, &impl.trial_r, &impl.qp_tmp,
                             &impl.scale, &impl.inverse_scale, &impl.scaled_bound}) {
            *buffer = create_buffer<real_t>(impl.ndofs, es);
        }

        // The step in the contact nodes' frames, Q^T K Q dx' = -Q^T R with dx'_n <= gap_i: the
        // constraints hold exactly at every iterate.
        // The QP is the step's, so it reads the step's state through `self`. Each sweep writes its
        // output whole (the tangent's product overwrites, tangent_op), so MPRGP need not zero it:
        // out = Q^T K Q in, three sweeps.
        Impl *const self   = &impl;
        auto        framed = create_buffer<real_t>(impl.ndofs, es);
        // Under MPI the owned rows, as the tangent's product computes them.
        const ptrdiff_t                           owned = f->space()->n_dofs_owned();
        std::shared_ptr<ParallelOperator<real_t>> op;
        if (in_region) {
            // One region: each thread takes its nodes into the frames, then, once every thread's
            // are in, its rows of the product and back out of the frames. It reads `in` only at
            // its own nodes before the barrier (input_in_share).
            op = make_team_op<real_t>(f->space()->mesh()->comm(),
                                      owned,
                                      owned,
                                      impl.ndofs,
                                      impl.ndofs,
                                      true,
                                      [self, framed](const Team &team, const real_t *const in, real_t *const out) {
                                          real_t *const tmp = self->qp_tmp->data();
                                          self->contact->from_frame(team, self->scale->data(), in, framed->data());
                                          team.barrier();
                                          self->tangent_team->team_apply(team, framed->data(), tmp);
                                          self->contact->to_frame(team, self->scale->data(), tmp, out);
                                      },
                                      [self] { return self->tangent_team ? self->tangent_team->prepare() : SFEM_SUCCESS; });
        } else {
            op = make_parallel_op<real_t>(
                    f->space()->mesh()->comm(),
                    owned,
                    owned,
                    impl.ndofs,
                    impl.ndofs,
                    [self, framed](const real_t *const in, real_t *const out) {
                        // scale Q^T K Q scale: out = scale .* (Q^T K Q (scale .* in)).
                        real_t *const tmp = self->qp_tmp->data();
                        self->contact->from_frame(self->scale->data(), in, framed->data());
                        self->tangent_op->apply(framed->data(), tmp);
                        self->contact->to_frame(self->scale->data(), tmp, out);
                    },
                    es);
        }
        impl.qp_op          = op;
        impl.qp             = create_mprgp<real_t>(op, es);
        impl.qp->set_op_overwrites(true);
        impl.qp->verbose    = false;
        impl.qp->check_each = std::numeric_limits<int>::max();
        impl.qp->set_max_it(options.qp_max_it);
        // The QP's tolerance is the step's forcing term (update_scaling), not relative to its start.
        impl.qp->set_rtol(0);
        if (options.qp_solver != ObstacleQP::MPRGP) {
            ObstacleMultigrid::Options multigrid;
            multigrid.amg  = options.amg;
            impl.multigrid = ObstacleMultigrid::create(f, contact, multigrid);
            if (!impl.multigrid) return nullptr;
        }
        if (options.qp_solver == ObstacleQP::CYCLE) {
            impl.cycle = ObstacleCycle::create(f, contact, *impl.multigrid, options.cycle);
            if (!impl.cycle) return nullptr;
        }
        return ret;
    }

    int NodeObstacleStep::begin_step(const StepContext &context) {
        auto &impl = *impl_;
        if (impl.scheme && !context.scheme) {
            fprintf(stderr, "NodeObstacleStep: a dynamic step needs its scheme\n");
            return SFEM_FAILURE;
        }

        // The scale of each node's equation, what turns a reaction into a displacement: the
        // tangent's diagonal at the reference configuration, where no element is inverted, with
        // the step's inertia c0 M in it in a dynamic step (the material holds the scheme). It
        // only scales, so it is assembled again only when the step's length, the scheme's shift or the
        // held contact nodes change: a material with a history is as stiff as its relaxation over the step leaves it,
        // glassy before its first step, and the inertia follows the shift (BDF2's with the ratio
        // of the step to the last, and its backward-Euler start). A change in the last bits (a
        // length computed as a difference of times, a shift from the ratio of two such lengths)
        // leaves the scale as it is: the two are compared to a relative 1e-12.
        const real_t shift = context.scheme ? context.scheme->shift() : real_t(0);
        // On the host: once per step.
        auto constrained = create_buffer<mask_t>(mask_count(impl.ndofs), impl.f->execution_space());
        impl.f->constraints_mask(constrained->data());
#ifdef SFEM_ENABLE_CUDA
        if (constrained->mem_space() == MEMORY_SPACE_DEVICE) constrained = smesh::to_host(constrained);
#endif
        const mask_t *const mask = constrained->data();
        const bool          others  = impl.reductions->max(real_t(impl.contact->set_constrained(mask))) > 0;
        auto changed = [](const real_t a, const real_t b) {
            return std::fabs(a - b) > real_t(1e-12) * std::max(std::fabs(a), std::fabs(b));
        };
        const bool rebuild  = others && !impl.k_ref_restored;
        impl.k_ref_restored = false;
        if (rebuild || changed(context.dt, impl.k_ref_dt) || changed(shift, impl.k_ref_shift)) {
            auto       reference = create_buffer<real_t>(impl.ndofs, impl.f->execution_space());
            // A failure on one rank reaches every rank through k_max's max, as +inf.
            const bool assembled = impl.tangent->assemble(reference->data()) == SFEM_SUCCESS &&
                                   impl.tangent->diagonal(impl.k_ref->data()) == SFEM_SUCCESS;
            real_t     k_max     = std::numeric_limits<real_t>::infinity();
            if (assembled) {
                // Read on the host: once per assembly.
                auto               host     = on_host(impl.k_ref);
                real_t *const      k        = host->data();
                const idx_t *const nodes    = impl.contact->nodes()->data();
                ptrdiff_t          replaced = 0;
                k_max                       = 0;
#pragma omp parallel for reduction(max : k_max) reduction(+ : replaced)
                for (ptrdiff_t i = 0; i < impl.contact->size(); ++i) {
                    // The row of a constrained dof is the identity's, whose 1 is no stiffness: a node held in some of its dofs
                    // has that of the first of the others.
                    const ptrdiff_t at   = (ptrdiff_t)nodes[i] * 3;
                    int             free = 0;
                    while (free < 3 && mask_get(at + free, mask)) ++free;
                    if (free == 1 || free == 2) {
                        const real_t of_free = k[at + free];
                        for (int d = 0; d < 3; ++d) k[at + d] = of_free;
                        ++replaced;
                    }
                    k_max = std::max(k_max, k[at]);
                }
#ifdef SFEM_ENABLE_CUDA
                if (replaced > 0 && impl.k_ref->mem_space() == MEMORY_SPACE_DEVICE) impl.k_ref = smesh::to_device(host);
#endif
            }
            impl.k_max = impl.reductions->max(k_max);
            if (!std::isfinite(impl.k_max)) return SFEM_FAILURE;
            impl.k_ref_dt    = context.dt;
            impl.k_ref_shift = shift;
        }
        impl.first_measure = true;
        impl.soft_shift    = 0;
        impl.least_shift   = Impl::LEAST_SHIFT;
        impl.shift         = 0;
        impl.cycle_failed  = false;
        return SFEM_SUCCESS;
    }

    StepMeasure NodeObstacleStep::measure(const real_t *const x, const real_t *const r) {
        auto &impl = *impl_;
        impl.contact->update(x);

        // With contact the residual does not vanish at the solution: where the obstacle is
        // touched it is the obstacle's reaction. The step converges on what remains, relative to
        // the forces in balance: the residual's reaction part can far exceed what remains of it,
        // and sets the rounding floor.
        StepMeasure m;
        real_t      penetration = 0;
        m.value                 = impl.kkt(r, penetration);
        // A start inside the obstacle and otherwise at rest has no force to measure against: its
        // penetration, as the merit counts it, is the force that removing it takes.
        m.reference             = std::max(m.value + impl.k_max * penetration, impl.reductions->norm2(r));
        m.infeasibility         = penetration;
        impl.merit              = m.value + impl.k_max * penetration;
        m.admissible            = penetration <= impl.options.gap_tol;
        if (impl.first_measure) {
            impl.tol           = std::max(impl.options.atol, impl.options.rtol * m.reference);
            impl.first_measure = false;
            // Once, and again where it grows.
            const real_t held = impl.reductions->max(impl.contact->held_penetration());
            if (held > std::max(impl.options.gap_tol, 2 * impl.held_penetration)) {
                impl.held_penetration = held;
                if (impl.f->space()->mesh()->comm()->rank() == 0) {
                    printf("NodeObstacleStep: the constraints hold nodes up to %g inside the obstacle\n", (double)held);
                }
            }
        }
        return m;
    }

    void NodeObstacleStep::set_tolerance(const real_t tol) { impl_->tol = tol; }

    int NodeObstacleStep::linearize(const real_t *const x, const real_t *const r) {
        SFEM_TRACE_SCOPE("NodeObstacleStep::linearize");

        return impl_->cycles() ? SFEM_SUCCESS : impl_->linearize_qp(x, r);
    }

    int NodeObstacleStep::solve(const real_t *const x, const real_t *const r, real_t *const dx) {
        SFEM_TRACE_SCOPE("NodeObstacleStep::solve");

        auto &impl      = *impl_;
        auto &tangent   = *impl.tangent;
        impl.iterations       = 0;
        impl.projected_curvature = false;
        if (impl.multigrid) impl.adapt_least_shift();
        impl.shift            = 0;
        impl.past_curvature      = false;
        impl.curvature_set    = true;  // linearize's, which Newton agreed on
        impl.blas->copy(impl.ndofs, dx, impl.lift->data());

        impl.cycled = false;
        if (impl.cycles()) {
            impl.negative_curvature = false;
            int status              = SFEM_FAILURE;
            impl.cycled             = impl.solve_cycle(x, dx, status);
            if (impl.cycled) return status;
            impl.blas->copy(impl.ndofs, impl.lift->data(), dx);
            if (impl.linearize_qp(x, r) != SFEM_SUCCESS) return SFEM_FAILURE;
        }

        // A QP that stopped before its iterations (qp_unset: the scaling or the curvature failed on
        // some rank, decided on every rank) has no iterations, curvature or step of its own to
        // read: dx stays the increment the step arrived with.
        auto not_solved = [&impl, dx](const int status) {
            impl.negative_curvature = false;
            impl.blas->copy(impl.ndofs, impl.lift->data(), dx);
            if (log_enabled(LOG_CONTACT, LOG_NORMAL)) {
                log_printf(LOG_CONTACT, LOG_NORMAL, LOG_EVENT, "contact QP not solved: its scaling or curvature failed");
            }
            return status;
        };

        int status = impl.solve_qp(x, r);
        // Unset with the curvature on and every diagonal there (a bound the curvature made
        // non-finite, or a curvature not set), the projected curvature below may mend it: the QP that
        // did not run has no cap, curvature or divergence of its own, and the retry follows.
        // Otherwise no retry helps; nor on the projected tangent, whose curvature linearize
        // already set to the PSD one the retry would set again. Every flag here is every rank's.
        const bool unset = impl.qp_unset;
        if (unset && (!impl.options.curvature || impl.qp_unscaled || impl.tangent_projected)) return not_solved(status);
        const bool capped       = !unset && impl.qp_capped;
        impl.negative_curvature = !unset && impl.qp_curved;
        if (!impl.negative_curvature && capped && impl.options.qp_capped_projects && impl.projection_managed &&
            !impl.tangent_projected && !impl.carries_increment) {
            // So does one that max_it stopped on the tangent itself (qp_capped_projects), but not
            // a step that carries the boundary's increment (set_carries_increment): Newton takes
            // that one whole, with no line search to judge it and no iteration to repeat, so it
            // keeps the fallbacks below. Every rank stops the QP at the same iteration, and Newton
            // sets the flag on every rank: every rank takes the same branch.
            impl.negative_curvature = true;
        }
        if (status != SFEM_SUCCESS && impl.negative_curvature && impl.projection_managed && !impl.tangent_projected &&
            !impl.carries_increment) {
            // The material's tangent is indefinite here: Newton repeats the iteration on the
            // projected one (tangent_projection: on_failure) rather than on a shifted one. Not the
            // step that carries the boundary's increment, which Newton takes whole: it falls back.
            impl.get_step(dx);
            return status;
        }
        if (status != SFEM_SUCCESS && !(capped && impl.options.qp_accept_capped)) {
            // MPRGP stops at negative curvature. Away from the solution the residual overstates the
            // reactions and the curvature term can make the tangent indefinite: solve again with
            // that projected.
            impl.curvature = NODE_OBSTACLE_CURVATURE_PSD;
            if (log_enabled(LOG_CONTACT, LOG_VERBOSE)) {
                log_printf(LOG_CONTACT,
                           LOG_VERBOSE,
                           LOG_EVENT,
                           "contact QP failed%s: again with the curvature projected",
                           impl.negative_curvature ? " on negative curvature" : "");
            }
            // A curvature not set on this rank stops the next QP on every rank, through its bound.
            impl.curvature_set =
                    !impl.options.curvature || tangent.set_curvature(x, r, impl.k_ref->data(), impl.curvature) == SFEM_SUCCESS;
            impl.projected_curvature = impl.options.curvature;

            // The material's tangent can be indefinite too (a hyperelastic block under
            // compression, on a mesh fine enough that c0 M no longer outweighs it): shift its
            // diagonal by a growing fraction of itself until the step solves. A shifted step still
            // descends, and a stable solution needs no shift.
            while ((status = impl.solve_qp(x, r)) != SFEM_SUCCESS) {
                if (impl.qp_unset) return not_solved(status);  // on every rank: no shift helps
                // What is left by now is a few squashed elements' own, which a shift mends only where it all but stops the
                // step. MPRGP reaches its tolerance before it meets such directions; the levels find them, and go past them.
                // The nodes there need not settle: ten times the tolerance is a step, too.
                if (impl.multigrid && !impl.past_curvature && impl.shift <= Impl::SMALL_SHIFT &&
                    (impl.qp_curved || impl.qp_capped)) {
                    impl.past_curvature = true;
                    if (log_enabled(LOG_CONTACT, LOG_VERBOSE)) {
                        log_printf(LOG_CONTACT, LOG_VERBOSE, LOG_EVENT, "contact QP: past directions of negative curvature");
                    }
                    continue;
                }
                impl.past_curvature = false;
                if (impl.shift >= 100) {
                    if (log_enabled(LOG_CONTACT, LOG_NORMAL)) {
                        log_printf(LOG_CONTACT, LOG_NORMAL, LOG_EVENT, "contact QP did not reach its tolerance");
                    }
                    break;
                }
                impl.shift_to(impl.shift < real_t(1e-2) ? real_t(1e-2) : 10 * impl.shift);
                if (log_enabled(LOG_CONTACT, LOG_VERBOSE)) {
                    log_printf(LOG_CONTACT,
                               LOG_VERBOSE,
                               LOG_EVENT,
                               "contact QP: tangent shifted by %g of its diagonal",
                               (double)impl.shift);
                }
            }
        }

        impl.get_step(dx);
        return status;
    }

    std::shared_ptr<Merit> NodeObstacleStep::merit() {
        Impl *const self = impl_.get();
        return std::make_shared<KKTMerit>([self](const real_t *const x, const real_t *const r) { return self->merit_at(x, r); },
                                          [self](const real_t *const x) { return self->merit_value(x); },
                                          impl_->trial_r,
                                          impl_->projected,
                                          impl_->f->space(),
                                          impl_->f->execution_space());
    }

    int NodeObstacleStep::iterations() const { return impl_->iterations; }

    bool NodeObstacleStep::tangent_projection_supported() const {
        const auto &format = impl_->options.tangent.format;
        const bool  stored = format == op_type::INEXACT && impl_->f->inexact_stores_every_tangent();
        return (format == op_type::BSR || stored) && impl_->f->tangent_projection_supported();
    }

    void NodeObstacleStep::set_carries_increment(const bool on) { impl_->carries_increment = on; }

    bool NodeObstacleStep::bound(const real_t *const, const real_t alpha, real_t *const) {
        impl_->taken = alpha;
        return false;
    }

    void NodeObstacleStep::set_tangent_projection(const bool on) {
        impl_->projection_managed = true;
        impl_->tangent_projected  = on;
        impl_->f->set_tangent_projection(on);
    }

    int NodeObstacleStep::write_state(Checkpoint &c) const {
        auto      &impl = *impl_;
        auto       p0   = impl.contact->penetration_to_release();
        // A restarted run has no levels, and no nodes that the last QP held: no more has the one that goes on.
        if (impl.multigrid) impl.multigrid->reset();
        if (impl.cycle) impl.cycle->reset();
        const bool eig  = impl.eigen_vector != nullptr;
        if (c.put_numbers("node_obstacle",
                          {{"k_max", (double)impl.k_max},
                           {"k_ref_dt", (double)impl.k_ref_dt},
                           {"k_ref_shift", (double)impl.k_ref_shift},
                           {"eigen_vector", eig ? 1.0 : 0.0},
                           {"p0", p0 ? 1.0 : 0.0}})) {
            return SFEM_FAILURE;
        }
        if (c.put("node_obstacle.k_ref", impl.k_ref)) return SFEM_FAILURE;
        if (eig && c.put("node_obstacle.eigen_vector", impl.eigen_vector)) return SFEM_FAILURE;
        if (p0 && c.put("node_obstacle.p0", p0)) return SFEM_FAILURE;
        return SFEM_SUCCESS;
    }

    int NodeObstacleStep::read_state(const Checkpoint &c) {
        auto                         &impl = *impl_;
        std::map<std::string, double> numbers;
        double                        k_max = 0, k_ref_dt = 0, k_ref_shift = 0, eig = 0, p0 = 0;
        if (c.get_numbers("node_obstacle", numbers) || checkpoint_number(numbers, "k_max", &k_max) ||
            checkpoint_number(numbers, "k_ref_dt", &k_ref_dt) || checkpoint_number(numbers, "k_ref_shift", &k_ref_shift) ||
            checkpoint_number(numbers, "eigen_vector", &eig) || checkpoint_number(numbers, "p0", &p0) ||
            c.get("node_obstacle.k_ref", impl.k_ref)) {
            return SFEM_FAILURE;
        }
        impl.k_max       = (real_t)k_max;
        impl.k_ref_dt    = (real_t)k_ref_dt;
        impl.k_ref_shift = (real_t)k_ref_shift;
        impl.k_ref_restored = true;
        impl.eigen_vector.reset();
        if (eig != 0) {
            impl.eigen_vector = create_buffer<real_t>(impl.ndofs, impl.f->execution_space());
            if (c.get("node_obstacle.eigen_vector", impl.eigen_vector)) return SFEM_FAILURE;
        }
        SharedBuffer<real_t> release;
        if (p0 != 0) {
            release = create_buffer<real_t>(impl.contact->size(), impl.f->execution_space());
            if (c.get("node_obstacle.p0", release)) return SFEM_FAILURE;
        }
        impl.contact->set_penetration_to_release(release);
        return SFEM_SUCCESS;
    }

    void NodeObstacleStep::account(MemoryLedger &ledger) const {
        auto &impl = *impl_;
        // The tangent first: buffers it shares with the step are its.
        if (impl.tangent) impl.tangent->account(ledger);
        ledger.add(MemoryLedger::TANGENT_WORK, impl.eigen_vector);
        ledger.add(MemoryLedger::TANGENT_WORK, impl.eigen_work);
        for (auto *buffer : {&impl.k_ref, &impl.projected, &impl.upper_bound, &impl.qp_rhs, &impl.framed, &impl.lift, &impl.diag,
                             &impl.trial_r, &impl.scale, &impl.inverse_scale, &impl.scaled_bound, &impl.qp_tmp}) {
            ledger.add(MemoryLedger::STEP, *buffer);
        }
        if (impl.curved) ledger.add(MemoryLedger::STEP, impl.curved);
        if (impl.qp) {
            ledger.add(MemoryLedger::STEP,
                       impl.qp->workspace_bytes(),
                       impl.f->execution_space() == EXECUTION_SPACE_DEVICE ? smesh::MEMORY_SPACE_DEVICE : smesh::MEMORY_SPACE_HOST);
        }
        if (impl.multigrid) impl.multigrid->account(ledger);
        if (impl.cycle) impl.cycle->account(ledger);
        if (impl.contact) impl.contact->account(ledger);
    }

    bool NodeObstacleStep::met_negative_curvature() const { return impl_->negative_curvature; }

    bool NodeObstacleStep::solved_nonlinear() const { return impl_->cycled; }

    bool NodeObstacleStep::projected_curvature() const { return impl_->projected_curvature; }

    real_t NodeObstacleStep::diagonal_shift() const { return impl_->shift; }

    void NodeObstacleStep::reaction(real_t *const out) const { impl_->contact->reaction(out); }


}  // namespace sfem
