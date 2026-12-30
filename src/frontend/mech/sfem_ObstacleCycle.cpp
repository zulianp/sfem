#include "sfem_ObstacleCycle.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <utility>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_Chebyshev3.hpp"
#include "sfem_Function.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_MixedPrecisionShiftableBlockSymJacobi.hpp"
#include "sfem_NodeObstacleContact.hpp"
#include "sfem_ObstacleMultigrid.hpp"
#include "sfem_ParallelOperator.hpp"
#include "sfem_SparseBlockVector.hpp"
#include "sfem_amg.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_log.hpp"
#include "sfem_node_bounds.hpp"
#include "sfem_obstacle_cycle_kernels.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#include "sfem_ObstacleCycle_cuda.hpp"
#endif

namespace sfem {

    class ObstacleCycle::Impl {
    public:
        // Over the diagonal's inverse, the eigenvalues that the smoothing takes: a tenth of the largest and up.
        static constexpr real_t BAND = real_t(0.1);
        // The power method's steps for the largest, and the margin on it.
        static constexpr int    EIGEN_STEPS  = 25;
        static constexpr real_t EIGEN_MARGIN = real_t(1.1);
        // The energy falls along an exact correction of the coarse levels by its product with the gradient. Where it is less
        // than this share of it the tangent and the levels are not the present state's any more; once they are some cycles old.
        static constexpr real_t FITTING   = real_t(0.6);
        static constexpr int    LEAST_AGE = 4;
        static constexpr int    HALVINGS  = 20;

        // The contact nodes at a configuration.
        struct Point {
            SharedBuffer<real_t> normal, gap, force;
        };

        std::shared_ptr<Function>            f;
        std::shared_ptr<NodeObstacleContact> contact;
        std::shared_ptr<ObstacleLevels>      levels;
        NodeBounds                           bounds;
        Options                              options;
        ExecutionSpace                       es{EXECUTION_SPACE_HOST};
        ptrdiff_t                            n{0};
        std::shared_ptr<BLAS<real_t>>        blas;

        // The present displacement, the caller's, its gradient of the Lagrangian and contact; and those of a trial step.
        real_t              *u{nullptr};
        SharedBuffer<real_t> g, trial_u, trial_g;
        Point                now, trial;
        // Whether the function and the contact were last updated at u.
        bool                 at_u{false};
        SharedBuffer<real_t> multiplier;
        SharedBuffer<mask_t> state;
        // The direction, the step taken along it, a product with the tangent; the last cycle's whole step, and where it began.
        SharedBuffer<real_t>    direction, step, product, last, began;
        const Problem          *problem{nullptr};
        ObstacleLevels::Tangent tangent;

        // The springs n n^T of the nodes in contact, the tangent with them, and the smoother for that.
        std::shared_ptr<SparseBlockVector<real_t>> springs;
        SharedBuffer<real_t>                       spring_stiffness, diagonal;
        std::shared_ptr<Operator<real_t>>          add_springs, with_springs;
        // Whether with_springs runs in a region of its caller, as the tangent then does.
        bool                                                                  in_region{false};
        std::shared_ptr<MixedPrecisionShiftableBlockSymJacobi<real_t, float>> jacobi;
        std::shared_ptr<Chebyshev3<real_t>>                                   smoother;

        // The mesh's blocks whose corners tell their volumes.
        std::vector<CycleCorners> corners;
        // The merits so far, for the caller and the stall.
        real_t first{0}, merit{0};
        int    iterations{0};
        bool   stalled{false}, capped{false};
        // Whether a step was shortened in this cycle, and whether an element collapsed in the last step.
        bool shortened{false}, collapsed{false};

        bool device() const { return es == EXECUTION_SPACE_DEVICE; }

        CycleContact view(const Point &p) const {
            CycleContact ret;
            ret.size       = bounds.size();
            ret.node       = bounds.held->nodes->data();
            ret.k          = problem->k;
            ret.multiplier = multiplier->data();
            ret.state      = state->data();
            ret.normal     = p.normal->data();
            ret.gap        = p.gap->data();
            ret.force      = p.force->data();
            return ret;
        }

        // body(c, i) for every contact node of p, on the host.
        template <typename Body>
        void each(const Point &p, const Body &body) const {
            const CycleContact c = view(p);
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < c.size; ++i) body(c, i);
        }

        void add_forces(const Point &p, const real_t scale, real_t *const out) const {
#ifdef SFEM_ENABLE_CUDA
            if (device()) return d_cycle_add_forces(view(p), scale, out);
#endif
            each(p, [=](const CycleContact &c, const ptrdiff_t i) { obstacle_cycle::add_force(c, i, scale, out); });
        }

        void balance(const bool none) {
            real_t *const out = g->data();
#ifdef SFEM_ENABLE_CUDA
            if (device()) return d_cycle_balance(view(now), none, out);
#endif
            each(now, [=](const CycleContact &c, const ptrdiff_t i) { obstacle_cycle::balance(c, i, none, out); });
        }

        void clip(real_t *const by) const {
#ifdef SFEM_ENABLE_CUDA
            if (device()) return d_cycle_clip(view(now), by);
#endif
            each(now, [=](const CycleContact &c, const ptrdiff_t i) { obstacle_cycle::clip(c, i, by); });
        }

        void settle() const {
            const real_t *const at = g->data();
#ifdef SFEM_ENABLE_CUDA
            if (device()) return d_cycle_settle(view(now), at);
#endif
            each(now, [=](const CycleContact &c, const ptrdiff_t i) { obstacle_cycle::settle(c, i, at); });
        }

        void hold() const {
            real_t *const held = bounds.held->normal->data();
#ifdef SFEM_ENABLE_CUDA
            if (device()) return d_cycle_hold(view(now), held);
#endif
            each(now, [=](const CycleContact &c, const ptrdiff_t i) { obstacle_cycle::hold(c, i, held); });
        }

        void update_springs() const {
            real_t *const blocks = springs->data()->data(), *const stiffness = spring_stiffness->data();
#ifdef SFEM_ENABLE_CUDA
            if (device()) return d_cycle_springs(view(now), blocks, stiffness);
#endif
            each(now, [=](const CycleContact &c, const ptrdiff_t i) { obstacle_cycle::spring(c, i, blocks, stiffness); });
        }

        // The energy of the point the function is updated at; +inf where there is none.
        double energy(const Point &p, const real_t *const at) const {
            SFEM_TRACE_SCOPE("ObstacleCycle::energy");
            real_t of_f = 0;
            if (f->energy_merit(at, &of_f) != SFEM_SUCCESS) return std::numeric_limits<double>::infinity();
            double sum = 0;
#ifdef SFEM_ENABLE_CUDA
            if (device()) {
                sum = d_cycle_energy(view(p));
            } else
#endif
            {
                const CycleContact c = view(p);
#pragma omp parallel for schedule(static) reduction(+ : sum)
                for (ptrdiff_t i = 0; i < c.size; ++i) sum += obstacle_cycle::energy(c, i);
            }
            return double(of_f) + sum;
        }

#ifdef SFEM_ENABLE_CUDA
        void ask_collapses(const real_t *const from, const real_t *const to) const {
            const auto points = f->space()->mesh()->device_points_SoA();
            d_cycle_ask_collapses(corners.data(), int(corners.size()), points->data(), from, to);
        }
#endif

        bool collapses(const real_t *const from, const real_t *const to) const {
            SFEM_TRACE_SCOPE("ObstacleCycle::collapses");
#ifdef SFEM_ENABLE_CUDA
            if (device()) {
                ask_collapses(from, to);
                return d_cycle_collapsed(true);
            }
#endif
            const auto                 mesh   = f->space()->mesh();
            const geom_t *const *const points = mesh->points()->data();
            for (const auto &c : corners) {
                bool any = false;
#pragma omp parallel for schedule(static) reduction(|| : any)
                for (ptrdiff_t e = 0; e < c.size; ++e) any = any || obstacle_cycle::collapses(c, e, points, from, to);
                if (any) return true;
            }
            return false;
        }

        // The gradient of the Lagrangian at `at`, and the contact there.
        bool evaluate(const real_t *const at, const Point &p, real_t *const out) {
            SFEM_TRACE_SCOPE("ObstacleCycle::evaluate");
            at_u = at == u;
            f->update(at);
            contact->update(at);
            blas->zeros(n, out);
            if (f->gradient(at, out) != SFEM_SUCCESS) return false;
            f->set_value_to_constrained_dofs(0, out);
            const real_t *const gap         = contact->gap()->data();
            const real_t *const normals[3]  = {contact->normal(0), contact->normal(1), contact->normal(2)};
            const mask_t *const constrained = levels->constrained()->data();
#ifdef SFEM_ENABLE_CUDA
            if (device()) {
                d_cycle_sample(view(p), gap, normals, constrained, out);
                return true;
            }
#endif
            const real_t *const nx = normals[0], *const ny = normals[1], *const nz = normals[2];
            each(p, [=](const CycleContact &c, const ptrdiff_t i) {
                const ptrdiff_t dof       = 3 * ptrdiff_t(c.node[i]);
                const real_t    normal[3] = {nx[i], ny[i], nz[i]};
                const bool      fixed[3]  = {mask_get(dof, constrained) != 0,
                                             mask_get(dof + 1, constrained) != 0,
                                             mask_get(dof + 2, constrained) != 0};
                obstacle_cycle::sample(c, i, gap[i], normal, fixed, out);
            });
            return true;
        }

        void return_to_u() {
            if (at_u) return;
            f->update(u);
            contact->update(u);
            at_u = true;
        }

        // u += share d, brought back to the obstacle where it goes through; halved until it descends. False where none does.
        bool take(const real_t share, const real_t *const d) {
            double energy_here = std::numeric_limits<double>::quiet_NaN();
            real_t length      = share;
            // Whether the device's answer comes with the slopes, one wait less for an evaluation in vain where an element does
            // collapse: not where one did in this step or the last.
            bool with_slopes = device() && !collapsed;
            collapsed        = false;
            for (int halving = 0; halving <= HALVINGS; ++halving, length /= 2) {
                if (halving > 0) shortened = true;
                blas->zaxpby(n, length, d, 0, d, step->data());
                clip(step->data());
                blas->zaxpby(n, 1, u, 1, step->data(), trial_u->data());
                if (with_slopes) {
#ifdef SFEM_ENABLE_CUDA
                    ask_collapses(u, trial_u->data());
#endif
                } else if (collapses(u, trial_u->data())) {
                    collapsed = true;
                    continue;
                }
                if (!evaluate(trial_u->data(), trial, trial_g->data())) continue;
                const real_t *const l[2] = {g->data(), trial_g->data()}, *const r[2] = {step->data(), step->data()};
                real_t slopes[2];
                blas->dots(2, n, l, r, slopes);
#ifdef SFEM_ENABLE_CUDA
                if (with_slopes && d_cycle_collapsed(false)) {
                    collapsed   = true;
                    with_slopes = false;
                    continue;
                }
#endif
                if (!std::isfinite(slopes[1])) continue;
                // The obstacle's normal is the gradient of the gap on its surface only, and close to the solution the energy
                // is all rounding: the slopes tell, and the energy where they do not.
                bool descends = slopes[0] < 0 && slopes[1] <= std::abs(slopes[0]) / 2;
                if (!descends && f->has_energy_merit()) {
                    const double there = energy(trial, trial_u->data());
                    if (std::isnan(energy_here)) {
                        f->update(u);
                        energy_here = energy(now, u);
                        f->update(trial_u->data());
                    }
                    descends = there <= energy_here;
                }
                if (!descends) continue;
                blas->copy(n, trial_u->data(), u);
                at_u = true;
                std::swap(g, trial_g);
                std::swap(now, trial);
                settle();
                return true;
            }
            return false;
        }

        // The tangent at u and its diagonal blocks. The residual for the reactions is `step` meanwhile.
        int linearize(const bool whole) {
            SFEM_TRACE_SCOPE("ObstacleCycle::linearize");
            return_to_u();
            const real_t *const r = reactions();
            if (problem->linearize(u, r, whole, tangent) != SFEM_SUCCESS) return SFEM_FAILURE;
            blas->zeros(ptrdiff_t(diagonal->size()), diagonal->data());
            if (f->hessian_block_diag_sym(u, diagonal->data()) != SFEM_SUCCESS ||
                problem->add_to_blocks(u, r, diagonal->data()) != SFEM_SUCCESS) {
                return SFEM_FAILURE;
            }
            jacobi->set_diag(diagonal);
            if (!smoother || in_region != (tangent.team_K != nullptr)) make_smoother();
            return SFEM_SUCCESS;
        }

        const real_t *reactions() {
            blas->zeros(n, step->data());
            add_forces(now, -1, step->data());
            return step->data();
        }

        bool smooth() {
            SFEM_TRACE_SCOPE("ObstacleCycle::smooth");
            update_springs();
            jacobi->shift(springs, spring_stiffness);
            if (!(smoother->eig_max > 0)) {
                // From a vector with something of every frequency.
                const auto start = create_host_buffer<real_t>(n);
#pragma omp parallel for schedule(static)
                for (ptrdiff_t i = 0; i < n; ++i) start->data()[i] = real_t(std::sin(double(i) * 1.7) + 0.3);
                const auto v =
#ifdef SFEM_ENABLE_CUDA
                        device() ? smesh::to_device(start) :
#endif
                                 start;
                f->set_value_to_constrained_dofs(0, v->data());
                if (smoother->init(v->data()) != SFEM_SUCCESS || !(smoother->eig_max > 0)) return false;
            }
            blas->zeros(n, direction->data());
            if (smoother->apply(g->data(), direction->data()) != SFEM_SUCCESS) return false;
            return take(-1, direction->data());
        }

        // The correction of the coarse levels with the last cycle's step, `last` its own then or zero. fit: the energy that it
        // takes off the model over what an exact one would, 1 for levels that are the tangent's.
        bool correct(const bool with_last, real_t &fit) {
            SFEM_TRACE_SCOPE("ObstacleCycle::correct");
            real_t *const d = direction->data();
            blas->copy(n, g->data(), step->data());
            bounds.remove_held(step->data());
            blas->zeros(n, d);
            if (levels->get()->cycle()->correct(step->data(), d) != SFEM_SUCCESS) return false;
            // The levels work in single precision: what they leave along the held normals is not the correction's.
            bounds.remove_held(d);
            ++iterations;

            // The least of the model over -a d + b last. The trial's gradient is not in use here.
            with_springs->apply(d, product->data());
            if (with_last) with_springs->apply(last->data(), trial_g->data());
            const real_t *const l[5] = {d, d, last->data(), last->data(), last->data()};
            const real_t *const r[5] = {product->data(), g->data(), product->data(), g->data(), trial_g->data()};
            real_t              sums[5];
            blas->dots(with_last ? 5 : 2, n, l, r, sums);
            const double dKd = sums[0], dg = sums[1];
            fit      = real_t(dg / dKd);
            double a = dKd > 0 ? dg / dKd : 1, b = 0;
            if (with_last) {
                const double lKd = sums[2], lg = sums[3], lKl = sums[4];
                const double determinant = dKd * lKl - lKd * lKd;
                if (dKd > 0 && lKl > 0 && determinant > 1e-8 * dKd * lKl) {
                    a = (lKl * dg - lKd * lg) / determinant;
                    b = (lKd * dg - dKd * lg) / determinant;
                }
            }
            blas->axpby(n, real_t(b), last->data(), real_t(-a), d);
            return take(1, d);
        }

        int solve(const Problem &p, real_t *const at) {
            problem    = &p;
            u          = at;
            iterations = 0;
            stalled = capped = false;
            levels->update_constraints();
            levels->drop();
            blas->zeros(bounds.size(), multiplier->data());
            const int status = solve_from_here();
            // It may have been the smoother's largest eigenvalue.
            if (status != SFEM_SUCCESS) smoother = nullptr;
            // Theirs are the caller's normals no more.
            levels->release();
            return_to_u();
            tangent = {};
            problem = nullptr;
            u       = nullptr;
            return status;
        }

        int solve_from_here() {
            clear_state();
            collapsed = false;
            merit = first = std::numeric_limits<real_t>::infinity();
            if (!evaluate(u, now, g->data())) return SFEM_FAILURE;
            blas->zeros(n, last->data());
            real_t fit = 1, least = std::numeric_limits<real_t>::infinity();
            int    since_least = 0, age = 0;
            bool   whole = false, stuck = false, moved = true;
            for (int k = 0;; ++k) {
                // The energy's gradient, and back to the Lagrangian's with the multipliers that balance it.
                add_forces(now, -1, g->data());
                return_to_u();
                merit = problem->merit(u, g->data());
                if (k == 0) first = merit;
                if (log_enabled(LOG_CONTACT, LOG_DEBUG)) {
                    log_printf(LOG_CONTACT,
                               LOG_DEBUG,
                               LOG_PROGRESS,
                               "contact cycle %d: merit %g (to %g), the correction fits by %g",
                               k,
                               double(merit),
                               double(problem->tol),
                               double(fit));
                }
                if (!std::isfinite(merit)) return SFEM_FAILURE;
                if (merit <= problem->tol) return SFEM_SUCCESS;
                since_least = merit < real_t(0.9) * least ? 0 : since_least + 1;
                if (since_least == 0) least = merit;
                if (since_least > 0 && !stuck && at_resolution()) return SFEM_SUCCESS;
                stalled = since_least > options.max_stall;
                capped  = k >= options.max_it;
                if (stalled || capped) return SFEM_FAILURE;
                balance(k == 0);

                // Together: a tangent newer than its levels takes longer and fails more often.
                const bool aged = stuck || (age >= LEAST_AGE && fit < FITTING);
                const bool due  = k == 0 || aged || age >= options.tangent_each;
                if (due) {
                    if (linearize(whole) != SFEM_SUCCESS) return SFEM_FAILURE;
                    age = 0;
                }
                ++age;
                shortened = false;
                blas->copy(n, u, began->data());

                const bool before = smooth();
                moved             = before || moved;
                hold();
                if (due) {
                    // Of the state the tangent is of, with what the contact adds in the present one.
                    return_to_u();
                    const real_t *const r = reactions();
                    tangent.state         = began->data();
                    tangent.smoothed      = false;
                    tangent.add           = [this, r](real_t *const blocks) { return problem->add_to_blocks(u, r, blocks); };
                    if (levels->make(tangent) != SFEM_SUCCESS) return SFEM_FAILURE;
                } else if (moved) {
                    // The coarse matrices stay those of the nodes held when they were made.
                    levels->get()->update_normals(false);
                }
                update_springs();
                const bool corrected = correct(k > 0 && !stuck, fit);
                stuck                = !corrected;
                const bool after     = smooth();
                moved                = after || corrected;
                // With the tangent and the levels of this very state: the next cycle would do the same.
                if (aged && !before && !moved) return SFEM_FAILURE;
                whole = corrected && !shortened;
                blas->zaxpby(n, 1, u, -1, began->data(), last->data());
            }
        }

        // Whether the last cycle moved u by no more than its rounding.
        bool at_resolution() const {
            const real_t *const v[2] = {last->data(), u};
            real_t              squares[2];
            blas->dots(2, n, v, v, squares);
            return std::sqrt(squares[0]) <= 64 * std::numeric_limits<real_t>::epsilon() * std::sqrt(squares[1]);
        }

        void clear_state() {
#ifdef SFEM_ENABLE_CUDA
            if (device()) {
                d_memset(state->data(), 0, state->size() * sizeof(mask_t));
                return;
            }
#endif
            std::fill(state->data(), state->data() + state->size(), mask_t(0));
        }

        // y = (K + springs) x, and the smoother for it.
        void make_smoother() {
            in_region = tangent.team_K != nullptr;
            if (in_region) {
                const auto team_springs = std::dynamic_pointer_cast<TeamOperator<real_t>>(add_springs);
                with_springs            = make_team_op<real_t>(
                        f->space()->mesh()->comm(),
                        n,
                        n,
                        n,
                        n,
                        false,
                        [this, team_springs](const Team &team, const real_t *const x, real_t *const y) {
                            tangent.team_K->team_apply(team, x, y);
                            team.barrier();  // the springs' nodes are any thread's
                            team_springs->team_apply(team, x, y);
                        },
                        [this, team_springs]() {
                            const int status = tangent.team_K->prepare();
                            return team_springs->prepare() == SFEM_SUCCESS ? status : SFEM_FAILURE;
                        });
            } else {
                with_springs = make_op<real_t>(
                        n,
                        n,
                        [this](const real_t *const x, real_t *const y) {
                            tangent.K->apply(x, y);
                            add_springs->apply(x, y);
                        },
                        es,
                        OperatorOutput::REPLACED);
            }
            smoother = create_cheb3<real_t>(with_springs, es);
            smoother->set_preconditioner_op(jacobi);
            smoother->set_apply_overwrites_output(true);
            smoother->set_initial_guess_zero(true);
            smoother->set_verbose(false);
            smoother->set_max_it(options.degree);
            smoother->eigen_solver_max_it = EIGEN_STEPS;
            smoother->eigen_solver_tol    = 0;
            smoother->scale_eig_max       = EIGEN_MARGIN;
            smoother->scale_eig_min       = BAND;
        }
    };

    ObstacleCycle::ObstacleCycle() : impl_(std::make_unique<Impl>()) {}
    ObstacleCycle::~ObstacleCycle() = default;

    std::shared_ptr<ObstacleCycle> ObstacleCycle::create(const std::shared_ptr<Function>            &f,
                                                         const std::shared_ptr<NodeObstacleContact> &contact,
                                                         const ObstacleMultigrid                    &multigrid,
                                                         const Options                              &options) {
        if (!f->hessian_block_diag_sym_supported()) {
            fprintf(stderr, "ObstacleCycle: an operator has no diagonal blocks of its tangent\n");
            return nullptr;
        }
        std::shared_ptr<ObstacleCycle> ret(new ObstacleCycle());
        auto                          &impl = *ret->impl_;
        const auto                     fs   = f->space();
        impl.f                              = f;
        impl.contact                        = contact;
        impl.levels                         = multigrid.levels();
        impl.bounds                         = multigrid.bounds();
        impl.options                        = options;
        impl.es                             = f->execution_space();
        impl.n                              = fs->n_dofs();
        impl.blas                           = blas<real_t>(impl.es);

        const auto     &bounds = impl.bounds;
        const ptrdiff_t m = bounds.size(), n = impl.n;
        const auto      buffer  = [&](const ptrdiff_t size) { return create_buffer<real_t>(size, impl.es); };
        const auto      vectors = multigrid.vectors();
        impl.g                  = vectors[0];
        impl.trial_u            = vectors[1];
        impl.trial_g            = vectors[2];
        impl.direction          = vectors[3];
        impl.step               = vectors[4];
        impl.product            = vectors[5];
        impl.last               = vectors[6];
        impl.began              = buffer(n);
        for (auto *p : {&impl.now, &impl.trial}) {
            p->normal = buffer(3 * m);
            p->gap    = buffer(m);
            p->force  = buffer(m);
        }
        impl.multiplier       = buffer(m);
        impl.spring_stiffness = buffer(m);
        impl.state            = create_buffer<mask_t>(m, impl.es);
        impl.diagonal         = buffer(6 * (n / 3));
        impl.springs          = create_sparse_block_vector<real_t>(bounds.held->nodes, buffer(6 * m));
        impl.add_springs      = create_sparse_block_vector_mult<real_t>(n, impl.springs, impl.spring_stiffness);
        impl.jacobi           = create_mixed_precision_shiftable_block_sym_jacobi<real_t, float>(
                3, impl.diagonal, impl.levels->constrained(), impl.es);
        impl.jacobi->set_relaxation_parameter(1);

        const auto mesh = fs->mesh();
        for (size_t b = 0; b < mesh->n_blocks(); ++b) {
            const auto   block = mesh->block(b);
            const auto   type  = block->element_type();
            CycleCorners c;
            c.hex = type == smesh::HEX8 || type == smesh::HEX27;
            // Of other elements a gradient or an energy that is not finite tells.
            if (!c.hex && type != smesh::TET4 && type != smesh::TET10) continue;
            c.size     = block->n_elements();
            c.elements = block->elements()->data();
#ifdef SFEM_ENABLE_CUDA
            if (impl.device()) c.elements = block->device_elements_SoA()->data();
#endif
            impl.corners.push_back(c);
        }
        return ret;
    }

    bool ObstacleCycle::collapses(const real_t *const u, const real_t *const v) const { return impl_->collapses(u, v); }

    int ObstacleCycle::solve(const Problem &problem, real_t *const u) {
        SFEM_TRACE_SCOPE("ObstacleCycle::solve");
        return impl_->solve(problem, u);
    }

    void ObstacleCycle::reset() { impl_->smoother = nullptr; }

    int    ObstacleCycle::iterations() const { return impl_->iterations; }
    bool   ObstacleCycle::stalled() const { return impl_->stalled; }
    bool   ObstacleCycle::capped() const { return impl_->capped; }
    real_t ObstacleCycle::first_merit() const { return impl_->first; }
    real_t ObstacleCycle::last_merit() const { return impl_->merit; }

    void ObstacleCycle::account(MemoryLedger &ledger) const {
        const auto &impl = *impl_;
        // The other vectors are ObstacleMultigrid's.
        for (const auto *b : {&impl.began, &impl.multiplier, &impl.spring_stiffness, &impl.springs->data(), &impl.diagonal}) {
            ledger.add(MemoryLedger::STEP, *b);
        }
        if (impl.smoother) {
            ledger.add(MemoryLedger::STEP, impl.smoother->p_);
            ledger.add(MemoryLedger::STEP, impl.smoother->temp_);
        }
        for (const auto *p : {&impl.now, &impl.trial}) {
            for (const auto *b : {&p->normal, &p->gap, &p->force}) ledger.add(MemoryLedger::STEP, *b);
        }
        ledger.add(MemoryLedger::STEP, impl.state);
        ledger.add(MemoryLedger::STEP, impl.jacobi->inv_diag);
    }

}  // namespace sfem
