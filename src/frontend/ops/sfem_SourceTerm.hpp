#ifndef SFEM_SOURCE_TERM_HPP
#define SFEM_SOURCE_TERM_HPP

#include <map>
#include <memory>
#include <string>

#include "sfem_Op.hpp"

namespace sfem {

    /// The load of a scalar problem, -div(kappa grad u) = s: the potential -(s, u), with s constant
    /// in each block. Its vector is assembled once, by GeneratedBodyForce (one component of it), so
    /// it takes the elements, the packing and the distributed meshes that operator takes.
    class SourceTerm final : public Op {
    public:
        /// `block_value` holds the blocks whose value is not `value`. Null on a failure.
        static std::shared_ptr<SourceTerm> create(const std::shared_ptr<FunctionSpace> &space,
                                                  const real_t                          value,
                                                  const std::map<std::string, real_t>  &block_value,
                                                  const ExecutionSpace                  es);

        const char *name() const override { return "SourceTerm"; }
        bool        is_linear() const override { return true; }
        bool        energy_or_potential_based() const override { return true; }
        bool        residual_depends_on_state() const override { return false; }

        int hessian_crs(const real_t *const, const count_t *const, const idx_t *const, real_t *const) override {
            return SFEM_SUCCESS;
        }
        int hessian_diag(const real_t *const, real_t *const) override { return SFEM_SUCCESS; }
        int gradient(const real_t *const x, real_t *const out) override;
        int apply(const real_t *const, const real_t *const, real_t *const) override { return SFEM_SUCCESS; }
        int value(const real_t *x, real_t *const out) override;

        /// The coarse problems of a multigrid solve for corrections: no load.
        std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &) override { return no_op(); }

        ExecutionContext execution_context() const override { return es_; }
        ptrdiff_t        n_dofs_domain() const override { return space_->n_dofs(); }
        ptrdiff_t        n_dofs_image() const override { return space_->n_dofs(); }

    private:
        SourceTerm() = default;

        std::shared_ptr<FunctionSpace> space_;
        ExecutionSpace                 es_{EXECUTION_SPACE_HOST};
        SharedBuffer<real_t>           gradient_;  // -(s, phi_i), complete on the owned rows
    };

}  // namespace sfem

#endif  // SFEM_SOURCE_TERM_HPP
