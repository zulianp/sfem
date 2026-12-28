#ifndef SFEM_SS_MULTIGRID_HPP
#define SFEM_SS_MULTIGRID_HPP

#include <algorithm>
#include <cassert>
#include <csignal>
#include <cstdio>
#include <type_traits>

#include "sfem_CooSym.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_Stationary.hpp"
#include "sfem_Transfer.hpp"
#include "sfem_aliases.hpp"
#include "sfem_amg.hpp"
#include "sfem_config.h"
#include "sfem_Chebyshev3.hpp"
#include "sfem_precision.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_Stationary.hpp"
#include "sfem_cg.hpp"
#include "smesh_env.hpp"


#include "sfem_Multigrid.hpp"
#include "sfem_ShiftedPenaltyMultigrid.hpp"
#include "sfem_ssgmg.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#include "sfem_ShiftedPenaltyKernels_cuda.hpp"
#else
#include "sfem_ShiftedPenaltyKernels_openmp.hpp"
#endif

namespace sfem {

    // TODO improve contact integration in SSMG
    // auto coarse_contact_conditions = contact_conds->derefine(fs_coarse, true);
    // auto coarse_contact_mask = sfem::create_buffer<mask_t>(fs_coarse->n_dofs(), es);
    // coarse_contact_conditions->mask(coarse_contact_mask->data());

    /// Multigrid below a semi-structured mesh; on the coarse mesh CG with algebraic multigrid (create_amg),
    /// with Jacobi under a contact penalty.
    /// A vector problem's Multigrid is create_ssgmg's, every level smoothed by block Jacobi.
    template <class MG>
    std::shared_ptr<MG> create_ssmg(const std::shared_ptr<Function> &f, const enum ExecutionSpace es) {
        if (!f->space()->has_semi_structured_mesh()) {
            SFEM_ERROR("[Error] create_ssmg cannot build MG without a semistructured mesh");
            return nullptr;
        }

        auto fs = f->space();
        if constexpr (std::is_same_v<MG, Multigrid<real_t>>) {
            if (fs->block_size() > 1) return create_ssgmg(f, es);
        }

        auto fs_coarse = fs->derefine();
        auto f_coarse  = f->derefine(fs_coarse, true);

        const char *SFEM_FINE_OP_TYPE = op_type::MATRIX_FREE;
        // COO_SYM has a product on the host only.
        const char *SFEM_COARSE_OP_TYPE = fs->block_size() > 1           ? op_type::BSR
                                          : es == EXECUTION_SPACE_DEVICE ? op_type::MATRIX_FREE
                                                                         : op_type::COO_SYM;

        SFEM_READ_ENV(SFEM_FINE_OP_TYPE, );
        SFEM_READ_ENV(SFEM_COARSE_OP_TYPE, );

        auto linear_op        = sfem::create_linear_operator(SFEM_FINE_OP_TYPE, f, nullptr, es);
        auto linear_op_coarse = sfem::create_linear_operator(SFEM_COARSE_OP_TYPE, f_coarse, nullptr, es);
        if (!linear_op) SFEM_ERROR("create_ssmg: no operator of format %s\n", SFEM_FINE_OP_TYPE);
        if (!linear_op_coarse) SFEM_ERROR("create_ssmg: no operator of format %s\n", SFEM_COARSE_OP_TYPE);

        // auto smoother = sfem::create_cheb3<real_t>(linear_op, es);
        // smoother->eigen_solver_tol = 1e-2;
        // smoother->init_with_ones();
        // smoother->scale_eig_max = 1.02;
        // smoother->set_max_it(5);
        // smoother->set_initial_guess_zero(false);

        // auto smoother = sfem::create_cg<real_t>(linear_op, es);
        // smoother->set_max_it(10);
        // smoother->verbose = false;

        const auto create_jacobi = [es](const std::shared_ptr<Function> &function) {
            auto d = sfem::create_buffer<real_t>(function->space()->n_dofs(), es);
            function->hessian_diag(nullptr, d->data());
            function->set_value_to_constrained_dofs(1, d->data());
            return sfem::create_shiftable_jacobi(d, es);
        };
        auto sj = create_jacobi(f);
        sj->set_relaxation_parameter(1. / fs->block_size());
        auto smoother = sfem::create_stationary<real_t>(linear_op, sj, es);
        smoother->set_max_it(3);

        // The transpose of the prolongation, the constrained dofs zero on both levels.
        auto restrict_unconstr = sfem::create_hierarchical_restriction(fs, fs_coarse, es);
        auto restriction       = sfem::make_op<real_t>(
                restrict_unconstr->rows(),
                restrict_unconstr->cols(),
                [=](const real_t *const from, real_t *const to) {
                    restrict_unconstr->apply(from, to);
                    f_coarse->apply_zero_constraints(to);
                },
                es);
        auto prolong_unconstr = sfem::create_hierarchical_prolongation(fs_coarse, fs, es);
        auto prolongation     = sfem::make_op<real_t>(
                prolong_unconstr->rows(),
                prolong_unconstr->cols(),
                [=](const real_t *const from, real_t *const to) {
                    prolong_unconstr->apply(from, to);
                    f->apply_zero_constraints(to);
                },
                es);

        auto mg = std::make_shared<MG>();

        auto spmg = std::dynamic_pointer_cast<ShiftedPenaltyMultigrid<real_t>>(mg);
        if (spmg) {
            // spmg->set_nlsmooth_steps(30);
            int SFEM_MG_NL_SMOOTH_STEPS = 10;
            SFEM_READ_ENV(SFEM_MG_NL_SMOOTH_STEPS, atoi);
            spmg->set_nlsmooth_steps(SFEM_MG_NL_SMOOTH_STEPS);

            int SFEM_MG_PROJECT_COARSE_CORRECTION = 0;
            SFEM_READ_ENV(SFEM_MG_PROJECT_COARSE_CORRECTION, atoi);
            spmg->set_project_coarse_space_correction(SFEM_MG_PROJECT_COARSE_CORRECTION);
            printf("SFEM_MG_PROJECT_COARSE_CORRECTION=%d\n", SFEM_MG_PROJECT_COARSE_CORRECTION);

            int SFEM_MG_ENABLE_LINESEARCH = 0;
            SFEM_READ_ENV(SFEM_MG_ENABLE_LINESEARCH, atoi);
            spmg->enable_line_search(SFEM_MG_ENABLE_LINESEARCH);
        }

#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            // FIXME this should not be here!
            mg->blas() = GPUBLAS<real_t>::create();

            if (spmg) {
                GPUShiftedPenaltyKernels<real_t>::build(spmg->impl());
            }

        } else
#endif
        {
            mg->default_init();
        }

        mg->add_level(linear_op, smoother, nullptr, restriction);

        auto solver_coarse = sfem::create_cg<real_t>(linear_op_coarse, es);
        solver_coarse->verbose = false;
        solver_coarse->set_rtol(by_precision<real_t>(1e-10, 1e-7));
        solver_coarse->set_atol(1e-14);
        // solver_coarse->verbose = true;

        if (spmg) {
            // The penalty shifts the coarse matrix and its preconditioner in every outer iteration.
            solver_coarse->set_preconditioner_op(create_jacobi(f_coarse));
        } else {
            solver_coarse->set_preconditioner_op(create_amg(f_coarse, nullptr, es));
        }

        mg->add_level(linear_op_coarse, solver_coarse, prolongation, nullptr);
        return mg;
    }

}  // namespace sfem

#endif  // SFEM_SS_MULTIGRID_HPP
