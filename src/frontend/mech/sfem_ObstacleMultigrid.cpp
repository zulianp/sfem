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
#include "sfem_fresh_buffer.hpp"
#include "sfem_log.hpp"
#include "sfem_node_bounds.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#endif

namespace sfem {

    namespace {
        // The root mean square distance of points in 3D from their centre.
        real_t radius_of(const geom_t *const *const points, const ptrdiff_t n) {
            double square = 0;
            for (int d = 0; d < 3; ++d) {
                const geom_t *const x   = points[d];
                double              sum = 0, squares = 0;
#pragma omp parallel for simd schedule(static) reduction(+ : sum, squares)
                for (ptrdiff_t i = 0; i < n; ++i) {
                    // From the first, for the cancellation of a body far from the origin.
                    const double at = double(x[i]) - double(x[0]);
                    sum += at;
                    squares += at * at;
                }
                square += squares / double(n) - (sum / double(n)) * (sum / double(n));
            }
            return real_t(std::sqrt(std::max(0., square)));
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
        std::shared_ptr<AffineSpaces>              spaces;
        std::shared_ptr<AffineMultigrid>           levels;
        // CG's iterations in one minimisation with the levels new, those it has taken more with them for other tangents, and
        // the nodes changed since the coarse matrices were made.
        real_t    usual{0}, excess{0};
        ptrdiff_t changed{0};
        // The constrained dofs, and their copy on the host for which `spaces` is.
        SharedBuffer<mask_t> mask, spaces_mask;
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
            levels = nullptr;
            cg->set_preconditioner_op(nullptr);
        }

        // The groups are the mesh's: only other constrained dofs change them.
        void update_spaces() {
            // It gains bits only, and a constraint may have been released since.
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                d_memset(mask->data(), 0, mask->size() * sizeof(mask_t));
            } else
#endif
            {
                std::fill(mask->data(), mask->data() + mask->size(), mask_t(0));
            }
            f->constraints_mask(mask->data());
            const auto now = copy_to_host(mask);
            if (spaces && std::equal(now->data(), now->data() + now->size(), spaces_mask->data())) return;
            drop_levels();
            spaces_mask     = now == mask ? copy(now) : now;
            spaces          = create_affine_spaces(f, es, options.amg);
            spaces->normals = bounds.held;
        }

        static SharedBuffer<mask_t> copy(const SharedBuffer<mask_t> &from) {
            auto ret = create_host_buffer<mask_t>(from->size());
            std::copy(from->data(), from->data() + from->size(), ret->data());
            return ret;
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
        // Not a step that carries the boundary along.
        bool turned(const Problem &p, const real_t *const s) {
            if (!(blas->norm2(n, s) > MOST_TURN * radius * std::sqrt(real_t(n / 3)))) return false;
            return blas->norm2(n, p.start) == 0 && relative_curvature(s, p.inverse_scale) < options.least_curvature;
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

        // From the elements' tangents where the first coarse matrix can be made of them, with K on the finest level
        // (Problem::stored).
        std::shared_ptr<AffineMultigrid> make_levels(const Problem &p) const {
            if (p.stored && element_level_supported(*f, spaces->corners.get())) {
                const auto mesh = create_element_level(f, p.state, p.K, *spaces->corners, p.add);
                return mesh ? AffineMultigrid::create(spaces, *mesh, options.amg) : nullptr;
            }
            const auto matrix = amg_matrix(f, p.state, es, p.add);
            return matrix ? AffineMultigrid::create(spaces, matrix, options.amg) : nullptr;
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
            update_spaces();
            const real_t *const normals[3] = {contact->normal(0), contact->normal(1), contact->normal(2)};
            bounds.set(normals, contact->gap()->data(), mask->data(), p.start);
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

            // The levels are of this tangent, since `made_at`, when CG had taken `made_after` iterations.
            bool   made    = false;
            int    made_at = 0, made_after = 0;
            real_t least = std::numeric_limits<real_t>::infinity();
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
                    if (made) usual = real_t(iterations - made_after) / (it - made_at);
                    return SFEM_SUCCESS;
                }
                if (it >= options.max_it) break;
                since = residual < real_t(0.9) * least ? 0 : since + 1;
                if (since == 0) least = residual;
                if (since > options.max_stall) {
                    stalled = true;
                    return SFEM_FAILURE;
                }

                if (!made && excess > SETUP_COST) drop_levels();
                if (!levels) {
                    levels = make_levels(p);
                    if (!levels) return SFEM_FAILURE;
                    made       = true;
                    made_at    = it;
                    made_after = iterations;
                    changed    = 0;
                    excess     = 0;
                    cg->set_preconditioner_op(levels->cycle());
                } else if (held.changed || it == 0) {
                    const bool coarse = changed > CHANGED * held.count;
                    levels->update_normals(coarse);
                    if (coarse) changed = 0;
                }
                blas->scal(n, -1, free->data());
                blas->zeros(n, direction->data());
                cg->set_max_it(made ? options.cg_max_it : std::min(options.cg_max_it, int(usual) + SETUP_COST));
                cg->set_stop_on_negative_curvature(!p.stationary);
                cg->apply(free->data(), direction->data());
                iterations += cg->iterations();
                if (!made) excess = std::max(real_t(0), excess + cg->iterations() - usual);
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
        if (fs->mesh()->comm()->size() > 1) {
            fprintf(stderr, "ObstacleMultigrid: runs on one rank\n");
            return nullptr;
        }
        if (fs->block_size() != 3 || !f->tangent_is_symmetric()) {
            fprintf(stderr, "ObstacleMultigrid: needs a displacement in 3D and a symmetric tangent\n");
            return nullptr;
        }
        std::shared_ptr<ObstacleMultigrid> ret(new ObstacleMultigrid());
        auto                              &impl = *ret->impl_;
        impl.f                                  = f;
        impl.contact                            = contact;
        impl.options                            = options;
        impl.options.amg.coarse_space           = AMGCoarseSpace::AFFINE;
        impl.es                                 = f->execution_space();
        impl.n                                  = fs->n_dofs();
        impl.blas                               = blas<real_t>(impl.es);
        impl.radius                             = radius_of(fs->points()->data(), impl.n / 3);
        impl.bounds                             = NodeBounds::create(contact->nodes(), impl.n / 3, impl.es);
        impl.mask                               = create_buffer<mask_t>(mask_count(impl.n), impl.es);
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

    void ObstacleMultigrid::account(MemoryLedger &ledger) const {
        for (auto *buffer : {&impl_->g,
                             &impl_->free,
                             &impl_->direction,
                             &impl_->step,
                             &impl_->K_direction,
                             &impl_->K_step,
                             &impl_->step_length}) {
            ledger.add(MemoryLedger::STEP, *buffer);
        }
        if (impl_->levels) impl_->levels->account(ledger);
    }

}  // namespace sfem
