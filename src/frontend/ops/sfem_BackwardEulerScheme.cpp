#include "sfem_BackwardEulerScheme.hpp"

#include <cstring>

#include "sfem_Checkpoint.hpp"
#include "sfem_Function.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_defs.hpp"
#include "sfem_logger.hpp"

namespace sfem {

    class BackwardEulerScheme::Impl {
    public:
        std::shared_ptr<FunctionSpace>  space;
        ExecutionSpace                  es{EXECUTION_SPACE_HOST};
        std::shared_ptr<BLAS<real_t>>   blas;
        std::shared_ptr<Buffer<real_t>> u_n;
        std::shared_ptr<Buffer<real_t>> z;
        real_t                          dt{0};
        real_t                          shift{0};
        bool                            stepped{false};

        Impl(const std::shared_ptr<FunctionSpace> &sp, const ExecutionSpace space_of)
            : space(sp), es(space_of), blas(sfem::blas<real_t>(space_of)) {}
    };

    BackwardEulerScheme::BackwardEulerScheme(const std::shared_ptr<FunctionSpace> &space,
                                             const ExecutionSpace                  es)
        : impl_(std::make_unique<Impl>(space, es)) {}

    BackwardEulerScheme::~BackwardEulerScheme() = default;

    int BackwardEulerScheme::initialize() {
        SFEM_TRACE_SCOPE("BackwardEulerScheme::initialize");

        const ptrdiff_t ndofs = impl_->space->n_dofs();
        impl_->u_n            = create_buffer<real_t>(ndofs, impl_->es);
        impl_->z              = create_buffer<real_t>(ndofs, impl_->es);
        return SFEM_SUCCESS;
    }

    real_t        BackwardEulerScheme::shift() const { return impl_->shift; }
    const real_t *BackwardEulerScheme::history() const { return impl_->z->data(); }

    real_t BackwardEulerScheme::weight(const char *name) const {
        if (!std::strcmp(name, "dt")) return impl_->dt;
        if (!std::strcmp(name, "shift")) return impl_->shift;
        SFEM_ERROR("BackwardEulerScheme has no weight named \"%s\"\n", name);
        return 0;
    }

    void BackwardEulerScheme::begin_step(const real_t, const real_t dt) {
        SFEM_TRACE_SCOPE("BackwardEulerScheme::begin_step");

        const ptrdiff_t ndofs = impl_->space->n_dofs();
        impl_->dt             = dt;
        impl_->shift          = 1 / dt;

        // Built once per step from the state carried out of the last one, and
        // never from the current iterate: `Function::value_steps` re-assembles
        // the residual at every trial step length of a line search, and a merit
        // that moved under the search would not be a merit.
        // BLAS rather than a loop, so it runs wherever the caller's vectors
        // live.
        impl_->blas->copy(ndofs, impl_->u_n->data(), impl_->z->data());
        impl_->blas->scal(ndofs, -impl_->shift, impl_->z->data());
    }

    int BackwardEulerScheme::write_state(Checkpoint &c) const {
        auto &impl = *impl_;
        return (c.put_numbers("backward_euler", {{"stepped", impl.stepped ? 1.0 : 0.0}}) || c.put("backward_euler.u_n", impl.u_n))
                       ? SFEM_FAILURE
                       : SFEM_SUCCESS;
    }

    int BackwardEulerScheme::read_state(const Checkpoint &c) {
        auto                         &impl = *impl_;
        std::map<std::string, double> numbers;
        double                        stepped = 0;
        if (c.get_numbers("backward_euler", numbers) || checkpoint_number(numbers, "stepped", &stepped) ||
            c.get("backward_euler.u_n", impl.u_n)) {
            return SFEM_FAILURE;
        }
        impl.stepped = stepped != 0;
        return SFEM_SUCCESS;
    }

    void BackwardEulerScheme::advance(const real_t *const x) {
        SFEM_TRACE_SCOPE("BackwardEulerScheme::advance");

        impl_->blas->copy(impl_->space->n_dofs(), x, impl_->u_n->data());
        impl_->stepped = true;
    }

    int BackwardEulerScheme::set_carried_state(const real_t *const u, const real_t *const, const real_t *const) {
        impl_->blas->copy(impl_->space->n_dofs(), u, impl_->u_n->data());
        return SFEM_SUCCESS;
    }

    real_t        BackwardEulerScheme::multistep_coefficient(const int k) const { return k == 0 ? -impl_->shift : 0; }
    const real_t *BackwardEulerScheme::multistep_state(const int k) const { return k == 0 ? impl_->u_n->data() : nullptr; }

    void BackwardEulerScheme::start(real_t *const x) const {
        impl_->blas->copy(impl_->space->n_dofs(), impl_->u_n->data(), x);
    }

    void BackwardEulerScheme::carried_state(real_t *const velocity, real_t *const acceleration) const {
        if (acceleration) {
            SFEM_ERROR(
                    "BackwardEulerScheme is first order and defines no acceleration; "
                    "ask has_acceleration() before requesting one\n");
        }

        const ptrdiff_t ndofs = impl_->space->n_dofs();
        if (!impl_->stepped) {
            impl_->blas->zeros(ndofs, velocity);
            return;
        }
        // Not carried: the last step's velocity, from its solution, which `advance` left in u_n.
        impl_->blas->zaxpby(ndofs, impl_->shift, impl_->u_n->data(), 1, impl_->z->data(), velocity);
    }

    void BackwardEulerScheme::reconstruct(const real_t *const x,
                                          real_t *const       velocity,
                                          real_t *const       acceleration) const {
        if (acceleration) {
            SFEM_ERROR(
                    "BackwardEulerScheme is first order and defines no acceleration; "
                    "ask has_acceleration() before requesting one\n");
        }

        // The same `shift * x + z` the material's kernels read, so an exported
        // velocity cannot disagree with the derivative being solved for.
        impl_->blas->zaxpby(
                impl_->space->n_dofs(), impl_->shift, x, 1, impl_->z->data(), velocity);
    }

    std::shared_ptr<Buffer<real_t>> BackwardEulerScheme::state() const { return impl_->u_n; }

}  // namespace sfem
