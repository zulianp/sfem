#include "sfem_ObstacleMultigrid.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_NodeObstacleContact.hpp"
#include "sfem_ParallelOperator.hpp"
#include "sfem_amg.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_log.hpp"
#include "sfem_node_bounds.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_ObstacleMultigrid_cuda.hpp"
#endif

namespace sfem {

    namespace {
        // The root mean square distance of points in 3D from their centre, at(d, i) the coordinate d of point i.
        template <class At>
        real_t radius_of(const ptrdiff_t n, const At &at_point) {
            double square = 0;
            for (int d = 0; d < 3; ++d) {
                double sum = 0, squares = 0;
#pragma omp parallel for simd schedule(static) reduction(+ : sum, squares)
                for (ptrdiff_t i = 0; i < n; ++i) {
                    // From the first, for the cancellation of a body far from the origin.
                    const double at = double(at_point(d, i)) - double(at_point(d, 0));
                    sum += at;
                    squares += at * at;
                }
                square += squares / double(n) - (sum / double(n)) * (sum / double(n));
            }
            return real_t(std::sqrt(std::max(0., square)));
        }

        // The same of a displacement: its length less that of the translation in it.
        real_t radius_of(const real_t *const s, const ptrdiff_t n, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                double sums[4], square = 0;
                d_moments(n, s, sums);
                for (int d = 0; d < 3; ++d) square += (sums[d] / double(n)) * (sums[d] / double(n));
                return real_t(std::sqrt(std::max(0., sums[3] / double(n) - square)));
            }
#endif
            return radius_of(n, [s](const int d, const ptrdiff_t i) { return s[3 * i + d]; });
        }
    }  // namespace

    class ObstacleMultigrid::Impl {
    public:
        // The iterations of CG that making the levels costs, and the share of the nodes held that may have changed since the
        // coarse matrices were made: less makes them more often (LDP24AT in two load steps takes 1.42 s with none, 0.90 with a
        // tenth), more costs iterations.
        static constexpr int    SETUP_COST = 10;
        static constexpr real_t CHANGED    = real_t(0.1);
        static constexpr real_t MOST_TURN  = real_t(0.1);

        std::shared_ptr<Function>                  f;
        std::shared_ptr<NodeObstacleContact>       contact;
        Options                                    options;
        ExecutionSpace                             es{EXECUTION_SPACE_HOST};
        ptrdiff_t                                  n{0};
        std::shared_ptr<BLAS<real_t>>              blas;
        std::shared_ptr<ConjugateGradient<real_t>> cg;
        NodeBounds                                 bounds;
        std::shared_ptr<ObstacleLevels>            levels;
        // CG's minimisations with the levels and its iterations in them, those it took for other tangents than theirs over the
        // average until then, and the nodes changed since the coarse matrices were made. The average, not the count with the
        // levels new: tangents get easier, too, and the levels' ageing would not show for it.
        int       minimisations{0}, taken{0};
        real_t    excess{0};
        ptrdiff_t changed{0};
        // The gradient K s + r and its part nothing holds; the direction, the step along it and their products with K.
        SharedBuffer<real_t>                  g, free, direction, step, K_direction, K_step;
        SharedBuffer<real_t>                  step_length;
        std::shared_ptr<Operator<real_t>>     K;
        std::shared_ptr<TeamOperator<real_t>> team_K;
        int                                   iterations{0};
        bool                                  negative_curvature{false}, stalled{false}, capped{false};
        real_t                                deficit{0};
        // The root mean square distance of the nodes from their centre.
        real_t radius{0};

        // CG holds the cycle, too.
        void drop_levels() {
            levels->drop();
            cg->set_preconditioner_op(nullptr);
        }

        // K between the parts that nothing holds. Its directions have no part in the constrained dofs, whose rows in K are
        // those of the identity.
        std::shared_ptr<Operator<real_t>> free_op() {
            if (team_K) {
                return make_team_op<real_t>(
                        f->space()->mesh()->comm(),
                        n,
                        n,
                        n,
                        n,
                        false,
                        [this](const Team &team, const real_t *const x, real_t *const y) {
                            team_K->team_apply(team, x, y);
                            bounds.remove_held(y, team.begin / 3, team.end / 3);
                        },
                        [this]() { return team_K->prepare(); });
            }
            return make_op<real_t>(
                    n,
                    n,
                    [this](const real_t *const x, real_t *const y) {
                        K->apply(x, y);
                        bounds.remove_held(y);
                    },
                    es,
                    OperatorOutput::REPLACED);
        }

        // s += t d, K_d = K d.
        void take(const real_t t, const real_t *const d, const real_t *const K_d, real_t *const s) {
            blas->axpy(n, t, d, s);
            blas->axpy(n, t, K_d, g->data());
        }

        void gradient_steps(real_t *const s) {
            for (int k = 0; k < options.gradient_steps; ++k) {
                blas->xypaz(n, step_length->data(), g->data(), 0, step->data());
                bounds.clip(s, step->data());
                K->apply(step->data(), K_step->data());
                take(1, step->data(), K_step->data(), s);
            }
        }

        // slope . t + t^2 / 2 curvature, the change of the energy along d, over 0 <= t <= most.
        struct Line {
            real_t slope{0}, curvature{0};

            real_t energy(const real_t t) const { return t * (slope + t / 2 * curvature); }
            real_t best(const real_t most) const {
                return -slope < most * curvature ? std::max(real_t(0), -slope / curvature) : most;
            }
        };

        Line line(const real_t *const d, const real_t *const K_d) const {
            const real_t *const l[2] = {g->data(), d}, *const r[2] = {d, K_d};
            real_t sums[2];
            blas->dots(2, n, l, r, sums);
            return {sums[0], sums[1]};
        }

        // The curvature along d over the diagonal's, S^-2.
        real_t relative_curvature(const real_t *const d, const real_t *const inverse_scale) {
            K->apply(d, K_direction->data());
            const real_t curvature = blas->dot(n, d, K_direction->data());
            blas->xypaz(n, inverse_scale, d, 0, K_direction->data());
            const real_t size = blas->dot(n, K_direction->data(), K_direction->data());
            return size > 0 ? curvature / size : real_t(0);
        }

        // Ends the solve at d, a direction of no positive curvature.
        int curved(const real_t *const d, const real_t *const inverse_scale) {
            deficit            = std::max(real_t(0), -relative_curvature(d, inverse_scale));
            negative_curvature = true;
            return SFEM_FAILURE;
        }

        // Whether s is a body that turns in its seat by more than a tangent is good for: by a tenth of its size, against
        // next to no stiffness. In such a direction the curvature may as well have come out negative, by the rounding of K.
        // Nor one carried along as far against no more than that rounding; against its inertia a tangent is good for any
        // length. Not a step that carries the boundary.
        bool turned(const Problem &p, const real_t *const s) {
            const bool turns = radius_of(s, n / 3, es) > MOST_TURN * radius;
            if (!turns && !(blas->norm2(n, s) > MOST_TURN * radius * std::sqrt(real_t(n / 3)))) return false;
            const real_t least = turns ? options.least_curvature : 64 * std::numeric_limits<real_t>::epsilon();
            return blas->norm2(n, p.start) == 0 && relative_curvature(s, p.inverse_scale) < least;
        }

        // From s towards s + direction, the minimiser over the free part; false on negative curvature.
        bool move(real_t *const s) {
            const real_t *const d    = direction->data();
            const real_t        room = bounds.first_bound(s, d);
            if (room >= 1) {
                bounds.unblock();
                K->apply(d, K_direction->data());
                take(1, d, K_direction->data(), s);
                return true;
            }
            blas->copy(n, d, step->data());
            bounds.clip(s, step->data());
            K->apply(step->data(), K_step->data());
            const Line back = line(step->data(), K_step->data());
            if (back.slope < 0 && !(back.curvature > 0)) return false;
            const real_t least = back.slope < 0 ? back.best(1) : 0;
            // Past the least, up to twice as far: the energy is still below where it was, and more bounds are met.
            const real_t t = least > real_t(0.5) ? 1 : least;
            // The way to the first bound may be worth more: a body still on its way to the obstacle is squashed by the clipping.
            // The slope along it tells what it is worth at most.
            if (room > 0 && room * blas->dot(n, g->data(), d) < back.energy(t)) {
                K->apply(d, K_direction->data());
                const Line   on = line(d, K_direction->data());
                const real_t to = on.best(room);
                if (on.slope < 0 && on.energy(to) < back.energy(t)) {
                    bounds.unblock();
                    take(to, d, K_direction->data(), s);
                    return true;
                }
            }
            // Where little of it is left, the nodes that leave their bounds only to be brought back to them stay there until
            // a step gets through: they would take turns. Where nothing is, so do the first in its way.
            if (t == 1) {
                bounds.unblock();
            } else {
                bounds.block(s, d, t > 0 ? 16 * std::numeric_limits<real_t>::epsilon() : 2 * room);
            }
            take(t, step->data(), K_step->data(), s);
            return true;
        }

        // The levels stay for the next tangents, until CG has taken as many iterations more with them as new ones cost. Not
        // after a solve that failed: the next is for a tangent that is shifted or projected.
        int solve(const Problem &p, real_t *const s) {
            const int status = solve_once(p, s);
            if (status != SFEM_SUCCESS) drop_levels();
            return status;
        }

        int solve_once(const Problem &p, real_t *const s) {
            K                  = p.K;
            team_K             = p.team_K;
            iterations         = 0;
            negative_curvature = stalled = capped = false;
            deficit                               = 0;
            levels->update_constraints();
            const real_t *const normals[3] = {contact->sampled_normal(0), contact->sampled_normal(1), contact->sampled_normal(2)};
            bounds.set(normals, contact->sampled_gap()->data(), levels->constrained()->data(), p.start);
            // After a step shortened the nodes in contact are off the obstacle, and the gradient tells few of them: the last
            // solve's start at their bounds, and stay there until a step gets through.
            bounds.block_held();
            cg->set_op(free_op());

            if (s != p.start) blas->copy(n, p.start, s);
            blas->zeros(n, step->data());
            bounds.clip(s, step->data());
            blas->axpy(n, 1, step->data(), s);
            K->apply(s, g->data());
            blas->axpy(n, 1, p.r, g->data());
            f->set_value_to_constrained_dofs(0, g->data());
            blas->xypaz(n, p.scale, p.scale, 0, step_length->data());
            // Within 2 / the largest eigenvalue, as MPRGP's.
            blas->scal(n, real_t(-1.95) / p.max_eig, step_length->data());
            gradient_steps(s);

            // The levels are of this tangent.
            bool   made  = false;
            real_t least = std::numeric_limits<real_t>::infinity(), before = least;
            for (int it = 0, since = 0;; ++it) {
                blas->copy(n, g->data(), free->data());
                const auto held = bounds.hold(s, g->data(), free->data());
                changed += held.changed;
                const real_t residual = std::hypot(blas->norm2(n, free->data()), held.leaving);
                if (log_enabled(LOG_CONTACT, LOG_DEBUG)) {
                    log_printf(LOG_CONTACT,
                               LOG_DEBUG,
                               LOG_PROGRESS,
                               "contact multigrid %d: |g| %g (to %g), %td nodes held, %td changed, %d cycles",
                               it,
                               double(residual),
                               double(p.atol),
                               held.count,
                               held.changed,
                               iterations);
                }
                if (!std::isfinite(residual)) return SFEM_FAILURE;
                if (residual <= p.atol) {
                    if (turned(p, s)) {
                        // What is next starts where this did.
                        blas->zeros(n, s);
                        negative_curvature = true;
                        return SFEM_FAILURE;
                    }
                    return SFEM_SUCCESS;
                }
                // The cycle leaves out nodes whose blocks are not positive definite, and CG, which measures by it, does not
                // see what is left there: the gradient steps go down in them for ever.
                if (residual > before && !p.stationary && blas->dot(n, step->data(), K_step->data()) < 0) {
                    return curved(step->data(), p.inverse_scale);
                }
                before = residual;
                if (it >= options.max_it) break;
                since = residual < real_t(0.9) * least ? 0 : since + 1;
                if (since == 0) least = residual;
                if (since > options.max_stall) {
                    stalled = true;
                    return SFEM_FAILURE;
                }

                if (!made && excess > SETUP_COST) drop_levels();
                if (!levels->get()) {
                    if (levels->make(p) != SFEM_SUCCESS) return SFEM_FAILURE;
                    made          = true;
                    changed       = 0;
                    excess        = 0;
                    minimisations = taken = 0;
                    cg->set_preconditioner_op(levels->get()->cycle());
                } else if (held.changed || it == 0) {
                    const bool coarse = changed > CHANGED * held.count;
                    levels->get()->update_normals(coarse);
                    if (coarse) changed = 0;
                }
                blas->scal(n, -1, free->data());
                blas->zeros(n, direction->data());
                const real_t usual = minimisations ? real_t(taken) / minimisations : real_t(0);
                cg->set_max_it(made ? options.cg_max_it : std::min(options.cg_max_it, int(usual) + SETUP_COST));
                cg->set_stop_on_negative_curvature(!p.stationary);
                cg->apply(free->data(), direction->data());
                iterations += cg->iterations();
                if (!made) excess = std::max(real_t(0), excess + cg->iterations() - usual);
                taken += cg->iterations();
                ++minimisations;
                // The levels work in single precision: what they leave along the held normals takes the nodes off their
                // bounds by more than the rounding `hold` allows for.
                bounds.remove_held(direction->data());
                if (cg->negative_curvature() && !p.stationary) return curved(cg->last_direction(), p.inverse_scale);
                if (!move(s)) return curved(step->data(), p.inverse_scale);
                gradient_steps(s);
            }
            capped = true;
            return SFEM_FAILURE;
        }
    };

    ObstacleMultigrid::ObstacleMultigrid() : impl_(std::make_unique<Impl>()) {}
    ObstacleMultigrid::~ObstacleMultigrid() = default;

    std::shared_ptr<ObstacleMultigrid> ObstacleMultigrid::create(const std::shared_ptr<Function>            &f,
                                                                 const std::shared_ptr<NodeObstacleContact> &contact,
                                                                 const Options                              &options) {
        const auto fs = f->space();
        const auto bounds = NodeBounds::create(contact->nodes(), fs->n_dofs() / 3, f->execution_space());
        const auto levels = ObstacleLevels::create(f, bounds.held, options.amg);
        if (!levels) return nullptr;
        std::shared_ptr<ObstacleMultigrid> ret(new ObstacleMultigrid());
        auto                              &impl = *ret->impl_;
        impl.f                                  = f;
        impl.contact                            = contact;
        impl.options                            = options;
        impl.es                                 = f->execution_space();
        impl.n                                  = fs->n_dofs();
        impl.blas                               = blas<real_t>(impl.es);
        impl.radius =
                radius_of(impl.n / 3, [points = fs->points()->data()](const int d, const ptrdiff_t i) { return points[d][i]; });
        impl.bounds                             = bounds;
        impl.levels                             = levels;
        for (auto *buffer :
             {&impl.g, &impl.free, &impl.direction, &impl.step, &impl.K_direction, &impl.K_step, &impl.step_length}) {
            *buffer = create_buffer<real_t>(impl.n, impl.es);
        }
        impl.cg          = create_cg<real_t>(impl.free_op(), impl.es);
        impl.cg->verbose = false;
        impl.cg->set_stop_on_negative_curvature(true);
        impl.cg->set_rtol(options.forcing);
        impl.cg->set_atol(0);
        return ret;
    }

    int ObstacleMultigrid::solve(const Problem &problem, real_t *const s) {
        SFEM_TRACE_SCOPE("ObstacleMultigrid::solve");
        return impl_->solve(problem, s);
    }

    void ObstacleMultigrid::reset() {
        impl_->drop_levels();
        impl_->blas->zeros(impl_->bounds.held->normal->size(), impl_->bounds.held->normal->data());
    }

    int  ObstacleMultigrid::iterations() const { return impl_->iterations; }
    bool ObstacleMultigrid::met_negative_curvature() const { return impl_->negative_curvature; }
    bool ObstacleMultigrid::stalled() const { return impl_->stalled; }
    bool ObstacleMultigrid::capped() const { return impl_->capped; }

    real_t ObstacleMultigrid::deficit() const { return impl_->deficit; }

    const std::shared_ptr<ObstacleLevels> &ObstacleMultigrid::levels() const { return impl_->levels; }
    const NodeBounds                      &ObstacleMultigrid::bounds() const { return impl_->bounds; }

    std::array<SharedBuffer<real_t>, 7> ObstacleMultigrid::vectors() const {
        return {impl_->g, impl_->free, impl_->direction, impl_->step, impl_->K_direction, impl_->K_step, impl_->step_length};
    }

    void ObstacleMultigrid::account(MemoryLedger &ledger) const {
        for (const auto &buffer : vectors()) ledger.add(MemoryLedger::STEP, buffer);
        impl_->levels->account(ledger);
    }

}  // namespace sfem
