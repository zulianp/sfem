#include "sfem_NewmarkScheme.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <limits>

#include "sfem_Checkpoint.hpp"
#include "sfem_Function.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_cg.hpp"
#include "sfem_defs.hpp"
#include "sfem_logger.hpp"

namespace sfem {

    class NewmarkScheme::Impl {
    public:
        std::shared_ptr<FunctionSpace>   space;
        std::shared_ptr<InertiaPotential> inertia;
        ExecutionSpace                   es{EXECUTION_SPACE_HOST};
        std::shared_ptr<BLAS<real_t>>    blas;

        std::shared_ptr<Buffer<real_t>> u_n;
        std::shared_ptr<Buffer<real_t>> v_n;
        std::shared_ptr<Buffer<real_t>> a_n;
        std::shared_ptr<Buffer<real_t>> z;
        std::shared_ptr<Buffer<real_t>> u_hat;

        real_t beta{real_t(0.25)};
        real_t gamma{real_t(0.5)};
        real_t dt{0};
        real_t shift{0};
        real_t alpha_a{0};

        Impl(const std::shared_ptr<FunctionSpace> &sp, const ExecutionSpace space_of)
            : space(sp), es(space_of), blas(sfem::blas<real_t>(space_of)) {}
    };

    NewmarkScheme::NewmarkScheme(const std::shared_ptr<FunctionSpace> &space, const ExecutionSpace es)
        : impl_(std::make_unique<Impl>(space, es)) {
        impl_->inertia = std::make_shared<InertiaPotential>(space, es);
        // No step, no inertia: begin_step gives the step's coefficient.
        impl_->inertia->set_alpha(0);
    }

    NewmarkScheme::~NewmarkScheme() = default;

    void NewmarkScheme::set_beta(const real_t beta) { impl_->beta = beta; }
    void NewmarkScheme::set_gamma(const real_t gamma) { impl_->gamma = gamma; }
    void NewmarkScheme::set_density(const real_t density) { impl_->inertia->set_density(density); }
    void NewmarkScheme::set_density(const std::string &block_name, const real_t density) {
        impl_->inertia->set_density(block_name, density);
    }
    void NewmarkScheme::set_consistent_mass(const bool consistent) { impl_->inertia->set_consistent_mass(consistent); }

    int NewmarkScheme::initialize(const std::vector<std::string> &block_names) {
        SFEM_TRACE_SCOPE("NewmarkScheme::initialize");

        if (impl_->beta <= real_t(0)) {
            SFEM_ERROR("NewmarkScheme requires beta > 0; beta = %g\n", (double)impl_->beta);
            return SFEM_FAILURE;
        }

        // The state follows the execution space the caller runs in: a driver
        // that solves on the device holds device vectors and hands this one of
        // them in `advance`, so the scheme's own state has to live there too.
        const ptrdiff_t ndofs = impl_->space->n_dofs();
        impl_->u_n            = create_buffer<real_t>(ndofs, impl_->es);
        impl_->v_n            = create_buffer<real_t>(ndofs, impl_->es);
        impl_->a_n            = create_buffer<real_t>(ndofs, impl_->es);
        impl_->z              = create_buffer<real_t>(ndofs, impl_->es);
        impl_->u_hat          = create_buffer<real_t>(ndofs, impl_->es);

        // One predictor, not two: the inertia operator reads the buffer this
        // scheme writes, so the two cannot drift apart.
        impl_->inertia->set_u_hat(impl_->u_hat);
        return impl_->inertia->initialize(block_names);
    }

    real_t        NewmarkScheme::shift() const { return impl_->shift; }
    const real_t *NewmarkScheme::history() const { return impl_->z->data(); }

    real_t NewmarkScheme::weight(const char *name) const {
        if (!std::strcmp(name, "dt")) return impl_->dt;
        if (!std::strcmp(name, "beta")) return impl_->beta;
        if (!std::strcmp(name, "gamma")) return impl_->gamma;
        if (!std::strcmp(name, "shift")) return impl_->shift;
        if (!std::strcmp(name, "alpha_a")) return impl_->alpha_a;
        SFEM_ERROR("NewmarkScheme has no weight named \"%s\"\n", name);
        return 0;
    }

    void NewmarkScheme::begin_step(const real_t, const real_t dt) {
        SFEM_TRACE_SCOPE("NewmarkScheme::begin_step");

        const ptrdiff_t ndofs = impl_->space->n_dofs();
        impl_->dt             = dt;
        impl_->alpha_a        = 1 / (impl_->beta * dt * dt);
        impl_->shift          = impl_->gamma / (impl_->beta * dt);

        // Everything the solve reads is built here, from the state carried out
        // of the last step and never from the current iterate -- which is what
        // lets a line search re-assemble the residual at several trial step
        // lengths and compare merits that mean the same thing.
        //
        // Written in BLAS rather than as a loop so it runs wherever the
        // caller's vectors live.
        auto         blas    = impl_->blas;
        const real_t predict = dt * dt * (real_t(0.5) - impl_->beta);
        const real_t a_scale = dt * (1 - impl_->gamma);

        blas->zaxpby(ndofs, 1, impl_->u_n->data(), dt, impl_->v_n->data(), impl_->u_hat->data());
        blas->axpy(ndofs, predict, impl_->a_n->data(), impl_->u_hat->data());

        blas->zaxpby(ndofs, 1, impl_->v_n->data(), a_scale, impl_->a_n->data(), impl_->z->data());
        blas->axpy(ndofs, -impl_->shift, impl_->u_hat->data(), impl_->z->data());

        impl_->inertia->set_alpha(impl_->alpha_a);
    }

    int NewmarkScheme::balance_acceleration(const std::shared_ptr<Function> &f) {
        SFEM_TRACE_SCOPE("NewmarkScheme::balance_acceleration");

        auto           &impl  = *impl_;
        const ptrdiff_t ndofs = impl.space->n_dofs();
        auto            blas  = impl.blas;
        const auto      where = impl.inertia->execution_context();

        // The rate the material reads is v_n itself, and there is no inertia.
        impl.shift = 0;
        blas->copy(ndofs, impl.v_n->data(), impl.z->data());
        impl.inertia->set_alpha(0);

        // rhs = -gradient, a_n on the constrained dofs.
        auto rhs = create_buffer<real_t>(ndofs, impl.es);
        if (f->gradient(impl.u_n->data(), rhs->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
        blas->scal(ndofs, -1, rhs->data());

        auto a       = create_buffer<real_t>(ndofs, impl.es);
        auto inverse = create_buffer<real_t>(ndofs, impl.es);
        blas->copy(ndofs, impl.inertia->mass()->data(), inverse->data());
        blas->reciprocal(ndofs, 1, inverse->data());
        blas->xypaz(ndofs, inverse->data(), rhs->data(), 0, a->data());
        if (f->copy_constrained_dofs(impl.a_n->data(), a->data()) != SFEM_SUCCESS) return SFEM_FAILURE;

        if (!impl.inertia->hessian_is_diagonal()) {
            // The consistent mass: from the lumped one's acceleration, preconditioned by it.
            auto mass = Function::create(impl.space);
            mass->add_operator(impl.inertia);
            for (auto &c : f->constraints()) mass->add_constraint(c);
            if (f->copy_constrained_dofs(impl.a_n->data(), rhs->data()) != SFEM_SUCCESS) return SFEM_FAILURE;

            impl.inertia->set_alpha(1);
            auto diag = create_buffer<real_t>(ndofs, impl.es);
            blas->copy(ndofs, impl.inertia->mass()->data(), diag->data());
            f->set_value_to_constrained_dofs(1, diag->data());

            // The product with the consistent mass has no distributed form.
            const bool distributed = impl.space->mesh()->comm()->size() > 1;
            auto       op = create_linear_operator(distributed ? op_type::BSR : op_type::MATRIX_FREE, mass, nullptr, impl.es);
            if (!op) return SFEM_FAILURE;
            auto cg     = create_cg<real_t>(op, impl.es);
            cg->verbose = false;
            cg->set_n_dofs(op->rows());
            cg->set_preconditioner_op(create_shiftable_jacobi(diag, impl.es));
            cg->set_rtol(std::max(real_t(1e-12), 100 * std::numeric_limits<real_t>::epsilon()));
            cg->set_atol(0);
            cg->set_max_it(1000);
            cg->set_initial_guess_zero(false);
            const int status = cg->apply(rhs->data(), a->data());
            impl.inertia->set_alpha(0);
            if (status != SFEM_SUCCESS) {
                fprintf(stderr, "NewmarkScheme: the consistent mass could not be solved for the initial acceleration\n");
                return SFEM_FAILURE;
            }
        }

        // The ghost rows of a gradient are not complete.
        if (impl.space->synchronize(a->data(), where) != SFEM_SUCCESS) return SFEM_FAILURE;
        blas->copy(ndofs, a->data(), impl.a_n->data());
        return SFEM_SUCCESS;
    }

    void NewmarkScheme::reconstruct(const real_t *const x,
                                    real_t *const       velocity,
                                    real_t *const       acceleration) const {
        const ptrdiff_t ndofs   = impl_->space->n_dofs();
        auto            blas    = impl_->blas;
        const real_t    alpha_a = impl_->alpha_a;

        if (acceleration) blas->zaxpby(ndofs, alpha_a, x, -alpha_a, impl_->u_hat->data(), acceleration);
        blas->zaxpby(ndofs, impl_->shift, x, 1, impl_->z->data(), velocity);
    }

    int NewmarkScheme::write_state(Checkpoint &c) const {
        auto &impl = *impl_;
        return (c.put("newmark.u_n", impl.u_n) || c.put("newmark.v_n", impl.v_n) || c.put("newmark.a_n", impl.a_n)) ? SFEM_FAILURE
                                                                                                                    : SFEM_SUCCESS;
    }

    int NewmarkScheme::read_state(const Checkpoint &c) {
        auto &impl = *impl_;
        return (c.get("newmark.u_n", impl.u_n) || c.get("newmark.v_n", impl.v_n) || c.get("newmark.a_n", impl.a_n)) ? SFEM_FAILURE
                                                                                                                    : SFEM_SUCCESS;
    }

    void NewmarkScheme::advance(const real_t *const x) {
        SFEM_TRACE_SCOPE("NewmarkScheme::advance");

        // Reconstruct into the carried state and then take the state itself.
        // `u_hat` and `z` are the step's, not the iterate's, so neither is the
        // buffer being overwritten and the order of the two is free.
        reconstruct(x, impl_->v_n->data(), impl_->a_n->data());
        impl_->blas->copy(impl_->space->n_dofs(), x, impl_->u_n->data());
    }

    void NewmarkScheme::start(real_t *const x) const {
        impl_->blas->copy(impl_->space->n_dofs(), impl_->u_hat->data(), x);
    }

    void NewmarkScheme::carried_state(real_t *const velocity, real_t *const acceleration) const {
        const ptrdiff_t ndofs = impl_->space->n_dofs();
        impl_->blas->copy(ndofs, impl_->v_n->data(), velocity);
        if (acceleration) impl_->blas->copy(ndofs, impl_->a_n->data(), acceleration);
    }

    std::shared_ptr<Op> NewmarkScheme::inertia_op() const { return impl_->inertia; }

    std::shared_ptr<Buffer<real_t>> NewmarkScheme::state() const { return impl_->u_n; }
    std::shared_ptr<Buffer<real_t>> NewmarkScheme::velocity() const { return impl_->v_n; }
    std::shared_ptr<Buffer<real_t>> NewmarkScheme::acceleration() const { return impl_->a_n; }
    std::shared_ptr<Buffer<real_t>> NewmarkScheme::predictor() const { return impl_->u_hat; }
    std::shared_ptr<Buffer<real_t>> NewmarkScheme::mass() const { return impl_->inertia->mass(); }

}  // namespace sfem
