#pragma once

#include "sfem_MultiDomainOp.hpp"
#include "sfem_Op.hpp"
#include "sstet4_linear_elasticity.hpp"

#include <memory>
#include <vector>

namespace sfem {
    class SemiStructuredEMLinearElasticity : public Op {
    public:
        std::shared_ptr<FunctionSpace>                                   space;
        smesh::ElemType                                                  element_type{smesh::INVALID};
        std::shared_ptr<MultiDomainOp>                                   domains;  ///< The blocks and their `mu` and `lambda`
        std::vector<std::shared_ptr<Buffer<scalar_t>>>                   element_matrices;
        std::vector<std::shared_ptr<sstet4_linear_elasticity_stencil_t>> sstet4_stencils;
        long                                                             calls{0};
        double                                                           total_time{0};

        ~SemiStructuredEMLinearElasticity();

        static std::unique_ptr<Op> create(const std::shared_ptr<FunctionSpace> &space);

        std::shared_ptr<Op> lor(const std::shared_ptr<FunctionSpace> &space) override;
        std::shared_ptr<Op> derefine(const std::shared_ptr<FunctionSpace> &space) override;
        const char         *name() const override;
        //! the strain energy
        bool energy_or_potential_based() const override { return true; }

        inline bool      is_linear() const override { return true; }
        inline ptrdiff_t n_dofs_domain() const override { return space->n_dofs(); }
        inline ptrdiff_t n_dofs_image() const override { return space->n_dofs(); }

        int initialize(const std::vector<std::string> &block_names = {}) override;
        /// The element matrices or stencils of a block, or of every block when the name is empty.
        int assemble(const std::string &block_name);

        SemiStructuredEMLinearElasticity(const std::shared_ptr<FunctionSpace> &space);

        int  hessian_crs(const real_t *const  x,
                         const count_t *const rowptr,
                         const idx_t *const   colidx,
                         real_t *const        values) override;
        int  hessian_diag(const real_t *const x, real_t *const out) override;
        int  hessian_block_diag_sym(const real_t *const x, real_t *const values) override;
        bool hessian_block_diag_sym_supported() const override { return true; }
        int  gradient(const real_t *const x, real_t *const out) override;
        int  apply(const real_t *const x, const real_t *const h, real_t *const out) override;

        bool team_supported() const override;
        int  team_apply(const Team         &team,
                        const real_t *const x,
                        const real_t *const h,
                        real_t *const       out,
                        const ElementScope  scope) override;

        /// out += A h over every block: by the threads of the caller's region (TEAM) or opening its own.
        template <bool TEAM>
        int apply_blocks(const real_t *const h, real_t *const out);
        /// Outside any region: the blocks' connectivity and the level that apply_blocks reads.
        int                        team_prepare() override;
        std::vector<BlockElements> block_views;
        int                        level{0};
        int                        value(const real_t *x, real_t *const out) override;
        int                        report(const real_t *const x) override;

        std::shared_ptr<Op> clone() const override;

        void set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) override;
    };
}  // namespace sfem
