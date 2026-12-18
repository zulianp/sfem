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
#include "sfem_ObstacleTangent.hpp"
#include "sfem_PowerMethod.hpp"
#include "sfem_Function.hpp"
#include "sfem_ContactCommon.hpp"
#include "sfem_Merit.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_NodeObstacleContact.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_node_obstacle_kernels.hpp"
#include "sfem_OwnedReductions.hpp"
#include "sfem_ParallelOperator.hpp"
#include "sfem_mprgp.hpp"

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
        // The last solve's fallbacks: solved again with the curvature capped, and the fraction of
        // its diagonal the tangent was last shifted by (0: not shifted).
        bool                                 capped_curvature{false};
        real_t                               shift{0};
        // The curvature the QP is to solve with was set on this rank (solve's fallback), and the
        // last QP stopped before its iterations on a failure every rank shares (scaling, curvature).
        bool                                 curvature_set{true};
        bool                                 qp_unset{false};
        // ... and among those, a diagonal that failed on some rank (every rank's verdict).
        bool                                 qp_unscaled{false};

        real_t kkt(const real_t *const r, real_t &penetration, const bool valid = true) {
            return contact->kkt_residual(r, k_ref->data(), projected->data(), &penetration, valid);
        }

        // scale = D^{-1/2} from the tangent as it stands, D its diagonal with each contact node's
        // three entries replaced by their mean (the trace, which the frames keep); the QP's bounds.
        int update_scaling() {
            SFEM_TRACE_SCOPE("NodeObstacleStep::update_scaling");
            // In the execution space; `diag` stays the shift's reference (solve).
            if (tangent->diagonal(inverse_scale->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            contact->scaling(upper_bound->data(), inverse_scale->data(), scale->data(), scaled_bound->data());
            qp->set_upper_bound(scaled_bound);
            // Converged as the unscaled QP is, on the gradient of y = S z: S^{-1} times z's.
            qp->set_norm_weight(inverse_scale);
            qp->set_atol(std::max(real_t(0.1) * tol, options.qp_rtol * merit));
            return SFEM_SUCCESS;
        }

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

        int solve_qp(const real_t *const r) {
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
            return status;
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
        impl.tangent = ObstacleTangent::create(f, contact, options.tangent);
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
        // only scales, so it is assembled again only when the step's length or the scheme's shift
        // changes: a material with a history is as stiff as its relaxation over the step leaves it,
        // glassy before its first step, and the inertia follows the shift (BDF2's with the ratio
        // of the step to the last, and its backward-Euler start). A change in the last bits (a
        // length computed as a difference of times, a shift from the ratio of two such lengths)
        // leaves the scale as it is: the two are compared to a relative 1e-12.
        const real_t shift   = context.scheme ? context.scheme->shift() : real_t(0);
        auto         changed = [](const real_t a, const real_t b) {
            return std::fabs(a - b) > real_t(1e-12) * std::max(std::fabs(a), std::fabs(b));
        };
        if (changed(context.dt, impl.k_ref_dt) || changed(shift, impl.k_ref_shift)) {
            auto       reference = create_buffer<real_t>(impl.ndofs, impl.f->execution_space());
            // A failure on one rank reaches every rank through k_max's max, as +inf.
            const bool assembled = impl.tangent->assemble(reference->data()) == SFEM_SUCCESS &&
                                   impl.tangent->diagonal(impl.k_ref->data()) == SFEM_SUCCESS;
            real_t     k_max     = std::numeric_limits<real_t>::infinity();
            if (assembled) {
                // Read on the host: once per assembly.
                auto                host  = on_host(impl.k_ref);
                const real_t *const k     = host->data();
                const idx_t *const  nodes = impl.contact->nodes()->data();
                k_max                     = 0;
#pragma omp parallel for reduction(max : k_max)
                for (ptrdiff_t i = 0; i < impl.contact->size(); ++i) {
                    k_max = std::max(k_max, k[(ptrdiff_t)nodes[i] * 3]);
                }
            }
            impl.k_max = impl.reductions->max(k_max);
            if (!std::isfinite(impl.k_max)) return SFEM_FAILURE;
            impl.k_ref_dt    = context.dt;
            impl.k_ref_shift = shift;
        }
        impl.first_measure = true;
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
        }
        return m;
    }

    int NodeObstacleStep::linearize(const real_t *const x, const real_t *const r) {
        SFEM_TRACE_SCOPE("NodeObstacleStep::linearize");

        auto &impl = *impl_;
        if (impl.tangent->assemble(x) != SFEM_SUCCESS) return SFEM_FAILURE;
        // y = K x: the QP's product writes tmp whole.
        impl.tangent_op   = impl.tangent->op();
        impl.tangent_team = impl.tangent->team();
        // On the projected tangent the obstacle's curvature is projected too, node by node: the QP
        // is then convex, as the material's share alone would leave it.
        const int curvature = impl.tangent_projected ? NODE_OBSTACLE_CURVATURE_PSD : NODE_OBSTACLE_CURVATURE_FULL;
        if (impl.options.curvature && impl.tangent->set_curvature(x, r, impl.k_ref->data(), curvature) != SFEM_SUCCESS) return SFEM_FAILURE;
        impl.contact->upper_bound(impl.qp->infty, impl.upper_bound->data());
        return SFEM_SUCCESS;
    }

    int NodeObstacleStep::solve(const real_t *const x, const real_t *const r, real_t *const dx) {
        SFEM_TRACE_SCOPE("NodeObstacleStep::solve");

        auto &impl      = *impl_;
        auto &tangent   = *impl.tangent;
        impl.iterations       = 0;
        impl.capped_curvature = false;
        impl.shift            = 0;
        impl.curvature_set    = true;  // linearize's, which Newton agreed on
        impl.blas->copy(impl.ndofs, dx, impl.lift->data());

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

        int status = impl.solve_qp(r);
        // Unset with the curvature on and every diagonal there (a bound the curvature made
        // non-finite, or a curvature not set), the capped curvature below may mend it: the QP that
        // did not run has no cap, curvature or divergence of its own, and the retry follows.
        // Otherwise no retry helps; nor on the projected tangent, whose curvature linearize
        // already set to the PSD one the retry would set again. Every flag here is every rank's.
        const bool unset = impl.qp_unset;
        if (unset && (!impl.options.curvature || impl.qp_unscaled || impl.tangent_projected)) return not_solved(status);
        const bool capped = !unset && status != SFEM_SUCCESS && impl.qp->iterations() >= impl.options.qp_max_it;
        // A QP whose projected gradient rose far past its least has an energy that falls without
        // end: negative curvature that no conjugate direction met.
        impl.negative_curvature = !unset && (impl.qp->met_negative_curvature() || impl.qp->met_divergence());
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
            impl.contact->from_frame(impl.scale->data(), impl.framed->data(), dx);
            impl.f->copy_constrained_dofs(impl.lift->data(), dx);
            return status;
        }
        if (status != SFEM_SUCCESS && !(capped && impl.options.qp_accept_capped)) {
            // MPRGP stops at negative curvature. Away from the solution the residual overstates the
            // reactions and the curvature term can make the tangent indefinite: solve again with
            // it capped.
            const int capped = impl.tangent_projected ? NODE_OBSTACLE_CURVATURE_PSD : NODE_OBSTACLE_CURVATURE_CAPPED;
            if (log_enabled(LOG_CONTACT, LOG_VERBOSE)) {
                log_printf(LOG_CONTACT,
                           LOG_VERBOSE,
                           LOG_EVENT,
                           "contact QP failed%s: again with the curvature %s",
                           impl.negative_curvature ? " on negative curvature" : "",
                           impl.tangent_projected ? "projected" : "capped");
            }
            // A curvature not set on this rank stops the next QP on every rank, through its bound.
            impl.curvature_set    = !impl.options.curvature || tangent.set_curvature(x, r, impl.k_ref->data(), capped) == SFEM_SUCCESS;
            impl.capped_curvature = impl.options.curvature;

            // The material's tangent can be indefinite too (a hyperelastic block under
            // compression, on a mesh fine enough that c0 M no longer outweighs it): shift its
            // diagonal by a growing fraction of itself until the step solves. A shifted step still
            // descends, and a stable solution needs no shift.
            real_t shift = 0;
            while ((status = impl.solve_qp(r)) != SFEM_SUCCESS) {
                if (impl.qp_unset) return not_solved(status);  // on every rank: no shift helps
                if (shift >= 100) {
                    if (log_enabled(LOG_CONTACT, LOG_NORMAL)) {
                        log_printf(LOG_CONTACT, LOG_NORMAL, LOG_EVENT, "contact QP did not reach its tolerance");
                    }
                    break;
                }
                if (shift == 0) tangent.diagonal(impl.diag->data());
                const real_t next = shift == 0 ? real_t(1e-2) : 10 * shift;
                tangent.shift_diagonal(next - shift, impl.diag->data());
                shift      = next;
                impl.shift = shift;
                if (log_enabled(LOG_CONTACT, LOG_VERBOSE)) {
                    log_printf(LOG_CONTACT, LOG_VERBOSE, LOG_EVENT, "contact QP: tangent shifted by %g of its diagonal", (double)shift);
                }
            }
        }

        impl.contact->from_frame(impl.scale->data(), impl.framed->data(), dx);
        // MPRGP's recurrences leave rounding in the identity rows of the constrained dofs.
        impl.f->copy_constrained_dofs(impl.lift->data(), dx);
        return status;
    }

    std::shared_ptr<Merit> NodeObstacleStep::merit() {
        Impl *const self = impl_.get();
        return std::make_shared<KKTMerit>([self](const real_t *const x, const real_t *const r) { return self->merit_at(x, r); },
                                          [self](const real_t *const x) { return self->merit_value(x); },
                                          impl_->trial_r,
                                          impl_->blas,
                                          impl_->ndofs,
                                          impl_->f->execution_space());
    }

    int NodeObstacleStep::iterations() const { return impl_->iterations; }

    bool NodeObstacleStep::tangent_projection_supported() const {
        const auto &format = impl_->options.tangent.format;
        const bool  stored = format == op_type::INEXACT && impl_->f->inexact_stores_every_tangent();
        return (format == op_type::BSR || stored) && impl_->f->tangent_projection_supported();
    }

    void NodeObstacleStep::set_carries_increment(const bool on) { impl_->carries_increment = on; }

    void NodeObstacleStep::set_tangent_projection(const bool on) {
        impl_->projection_managed = true;
        impl_->tangent_projected  = on;
        impl_->f->set_tangent_projection(on);
    }

    int NodeObstacleStep::write_state(Checkpoint &c) const {
        auto      &impl = *impl_;
        auto       p0   = impl.contact->penetration_to_release();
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
        if (impl.qp) {
            ledger.add(MemoryLedger::STEP,
                       impl.qp->workspace_bytes(),
                       impl.f->execution_space() == EXECUTION_SPACE_DEVICE ? smesh::MEMORY_SPACE_DEVICE : smesh::MEMORY_SPACE_HOST);
        }
        if (impl.contact) impl.contact->account(ledger);
    }

    bool NodeObstacleStep::met_negative_curvature() const { return impl_->negative_curvature; }

    bool NodeObstacleStep::capped_curvature() const { return impl_->capped_curvature; }

    real_t NodeObstacleStep::diagonal_shift() const { return impl_->shift; }

    void NodeObstacleStep::reaction(real_t *const out) const { impl_->contact->reaction(out); }


}  // namespace sfem
