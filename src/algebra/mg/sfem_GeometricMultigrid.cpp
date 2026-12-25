#include "sfem_GeometricMultigrid.hpp"

#include "sfem_aliases.hpp"

#include "sfem_Chebyshev3.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_MixedPrecisionShiftableBlockSymJacobi.hpp"
#include "sfem_PowerMethod.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_SolverExec.hpp"
#include "sfem_Stationary.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_Transfer.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_cg.hpp"
#include "smesh_env.hpp"
#include "smesh_semistructured.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>

namespace sfem {

    namespace {
        /// Fixed pseudo-random signs, a vector with every frequency: the same estimates at every run.
        SharedBuffer<real_t> power_start(const ptrdiff_t n, const ptrdiff_t size, const ExecutionSpace es) {
            auto start = create_host_buffer<real_t>(size);
            for (ptrdiff_t i = 0; i < n; ++i) start->data()[i] = ((uint32_t)i * 2654435761u) >> 31 ? 1 : -1;
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) return smesh::to_device(start);
#endif
            return start;
        }

        /// Power iterations, and a tenth more for what so few leave out.
        constexpr int    POWER_ITERATIONS = 14;
        constexpr real_t POWER_MARGIN     = 1.1;

        /// The largest eigenvalue of D^-1 A.
        real_t largest_eigenvalue(Operator<real_t> &A, Operator<real_t> &D_inv, const ExecutionSpace es) {
            SFEM_TRACE_SCOPE("largest_eigenvalue");
            const auto      span = SolveSpan<real_t>::of(A);
            const ptrdiff_t n    = A.rows();
            const ptrdiff_t size = span.size(n);

            auto start = power_start(n, size, es);
            auto next  = create_buffer<real_t>(size, es);
            auto Ax    = create_buffer<real_t>(size, es);
            auto blas  = sfem::blas<real_t>(es);

            PowerMethod<real_t> power;
            power.norm2      = [&](const ptrdiff_t m, const real_t *const x) { return std::sqrt(span.sum(blas->dot(m, x, x))); };
            power.scal       = [&](const ptrdiff_t m, const real_t alpha, real_t *const x) { blas->scal(m, alpha, x); };
            power.zeros      = [&](const size_t m, real_t *const x) { blas->zeros(m, x); };
            const auto apply = [&](const real_t *const x, real_t *const y) {
                blas->zeros(size, Ax->data());
                A.apply(x, Ax->data());
                D_inv.apply(Ax->data(), y);
            };
            const real_t lambda = power.max_eigen_value(apply, POWER_ITERATIONS, 0, n, start->data(), next->data());
            if (!(lambda > 0) || !std::isfinite(lambda)) {
                SFEM_ERROR("create_gmg_default_smoothers_and_solver: the largest eigenvalue of D^-1 A is %g\n", (double)lambda);
            }
            return POWER_MARGIN * lambda;
        }

        std::shared_ptr<MatrixFreeLinearSolver<real_t>> create_chebyshev(Function                                &f,
                                                                         const std::shared_ptr<Operator<real_t>> &op,
                                                                         const std::shared_ptr<Operator<real_t>> &D_inv,
                                                                         const int                                steps,
                                                                         const ExecutionSpace                     es) {
            auto cheb                 = create_cheb3<real_t>(op, es);
            cheb->verbose             = false;
            cheb->eigen_solver_max_it = POWER_ITERATIONS;
            cheb->eigen_solver_tol    = 0;
            cheb->scale_eig_max       = POWER_MARGIN;
            cheb->set_max_it(steps);
            cheb->set_preconditioner_op(D_inv);
            // The constrained rows are the identity, whose 1 is not of the spectrum to smooth.
            auto start = power_start(op->rows(), f.space()->n_dofs(), es);
            f.set_value_to_constrained_dofs(0, start->data());
            if (cheb->init(start->data()) != SFEM_SUCCESS) SFEM_ERROR("create_gmg_default_smoothers_and_solver: no Chebyshev bounds\n");
            return cheb;
        }
    }  // namespace

    std::shared_ptr<MultigridData> create_gmg_data(const std::shared_ptr<Function> &f) {
        SFEM_TRACE_SCOPE("create_gmg_data");

        if (!f->space()->has_semi_structured_mesh()) {
            SFEM_ERROR("[Error] create_ssgmg cannot build MG without a semistructured mesh");
            return nullptr;
        }

        auto data = std::make_shared<MultigridData>();

        auto  es     = f->execution_space();
        auto &ssmesh = *f->space()->mesh();

        bool has_hex  = false;
        bool has_tet  = false;
        bool has_quad = false;
        for (size_t b = 0; b < ssmesh.n_blocks(); ++b) {
            const auto bid  = static_cast<smesh::block_idx_t>(b);
            const auto type = ssmesh.element_type(bid);
            if (!smesh::is_semistructured_type(type)) {
                SFEM_ERROR("create_gmg_data: block %zu is not semistructured (type %s)\n",
                           b,
                           smesh::type_to_string(type));
                return nullptr;
            }

            const auto block_family = smesh::ss_source_family(type);
            if (block_family != smesh::HEX8 && block_family != smesh::QUAD4 && block_family != smesh::TET4) {
                SFEM_ERROR("create_gmg_data: SS family %s is not implemented in SSGMG yet\n",
                           smesh::type_to_string(block_family));
                return nullptr;
            }

            has_hex |= block_family == smesh::HEX8;
            has_tet |= block_family == smesh::TET4;
            has_quad |= block_family == smesh::QUAD4;
        }

        if (has_quad && (has_hex || has_tet)) {
            SFEM_ERROR("create_gmg_data: mixed SS families with QUAD are not implemented\n");
            return nullptr;
        }

        std::vector<int> levels = smesh::derefinement_levels(ssmesh);
        std::reverse(levels.begin(), levels.end());
        const int nlevels = levels.size();

        data->functions.push_back(f);
        data->semistructured_levels = levels;

        for (int l = 1; l < nlevels; l++) {
            auto f_prev  = data->functions.back();
            auto fs_next = f_prev->space()->derefine(levels[l]);
            data->functions.push_back(f_prev->derefine(fs_next, true));
        }
        if (nlevels > 1 && data->functions.back()->space()->n_dofs_global() == f->space()->n_dofs_global() && ssmesh.comm()->rank() == 0) {
            fprintf(stderr,
                    "[Warning] create_gmg_data: every level has the size of the finest, whose numbering does not begin with the nodes of "
                    "the coarser ones (a mesh packed after its refinement?)\n");
        }

        auto create_r = [&](const int i) -> std::shared_ptr<Operator<real_t>> {
            auto fine   = data->functions[i];
            auto coarse = data->functions[i + 1];
            return create_constrained_transfer(
                    sfem::create_hierarchical_restriction(fine->space(), coarse->space(), es), coarse, fine->space()->n_dofs(), es);
        };

        auto create_p = [&](const int i) -> std::shared_ptr<Operator<real_t>> {
            auto coarse = data->functions[i];
            auto fine   = data->functions[i - 1];
            return create_constrained_transfer(
                    sfem::create_hierarchical_prolongation(coarse->space(), fine->space(), es), fine, coarse->space()->n_dofs(), es);
        };

        data->prolongations.push_back(nullptr);

        for (int i = 0; i < nlevels - 1; i++) {
            data->restrictions.push_back(create_r(i));
            data->prolongations.push_back(create_p(i + 1));
        }

        return data;
    }

    std::vector<std::shared_ptr<Operator<real_t>>> create_gmg_operators(const std::shared_ptr<MultigridData> &data,
                                                                        const OperatorType                    op_type,
                                                                        const OperatorType                    coarse_op_type) {
        std::vector<std::shared_ptr<Operator<real_t>>> operators;
        const int                                      n = data->functions.size();
        for (int i = 0; i < n; i++) {
            auto       f      = data->functions[i];
            const auto format = i == n - 1 && coarse_op_type ? coarse_op_type : op_type;
            auto       op     = sfem::create_linear_operator(format, f, nullptr, f->execution_space());
            if (!op) SFEM_ERROR("create_gmg_operators: no operator of format %s\n", format);
            operators.push_back(op);
        }
        return operators;
    }

    std::vector<std::shared_ptr<MatrixFreeLinearSolver<real_t>>> create_gmg_default_smoothers_and_solver(
            const std::shared_ptr<MultigridData>           &data,
            std::vector<std::shared_ptr<Operator<real_t>>> &ops,
            const int                                       smoothing_steps,
            const bool                                      enable_mixed_precision,
            const GMGSmoother                               type) {
        std::vector<std::shared_ptr<MatrixFreeLinearSolver<real_t>>> smoothers;

        if (data->functions.empty()) {
            SFEM_ERROR("[Error] create_gmg_default_smoothers_and_solver cannot build MG without a function");
            return {};
        }

        const int  block_size     = data->functions.front()->space()->block_size();
        const auto es             = data->functions.front()->execution_space();
        const int  nlevels        = data->functions.size();
        const int  sym_block_size = (block_size == 3 ? 6 : 3);

        // Damped Jacobi reduces the upper part of the spectrum of D^-1 A best with 4 / (3 lambda_max).
        // lambda_max depends on the elements: 1.5 on cubes, above 2 (where an undamped sweep amplifies)
        // once they are thinner than 2 : 1 or where hexahedra meet tetrahedra.
        const real_t given_omega = smesh::Env::read("SFEM_MG_JACOBI_RELAXATION", real_t(0));
        auto         damp        = [&](auto &jacobi, const std::shared_ptr<Operator<real_t>> &op) {
            jacobi.set_relaxation_parameter(1);
            if (type == GMGSmoother::CHEBYSHEV) return;  // it has its own bounds
            jacobi.set_relaxation_parameter(given_omega > 0 ? given_omega : 4 / (3 * largest_eigenvalue(*op, jacobi, es)));
        };

        auto create_jacobi = [&](const std::shared_ptr<Function>         &f,
                                 const std::shared_ptr<Operator<real_t>> &op) -> std::shared_ptr<Operator<real_t>> {
            if (block_size == 1) {
                auto diag = sfem::create_buffer<real_t>(f->space()->n_dofs(), es);
                f->hessian_diag(nullptr, diag->data());
                f->set_value_to_constrained_dofs(1, diag->data());

                auto jacobi = sfem::create_shiftable_jacobi(diag, es);
                damp(*jacobi, op);
                return jacobi;
            } else {
                auto fs   = f->space();
                auto diag = sfem::create_buffer<real_t>(fs->n_dofs() / fs->block_size() * sym_block_size, es);
                auto mask = sfem::create_buffer<mask_t>(mask_count(fs->n_dofs()), es);

                f->constraints_mask(mask->data());
                f->hessian_block_diag_sym(nullptr, diag->data());

                std::shared_ptr<sfem::Operator<real_t>> jacobi;
                if (enable_mixed_precision) {
                    auto temp =
                            sfem::create_mixed_precision_shiftable_block_sym_jacobi<real_t, float>(block_size, diag, mask, es);
                    damp(*temp, op);
                    jacobi = temp;
                } else {
                    auto temp = sfem::create_shiftable_block_sym_jacobi(block_size, diag, mask, es);
                    damp(*temp, op);
                    jacobi = temp;
                }

                return jacobi;
            }
        };

        for (int i = 0; i < nlevels - 1; i++) {
            auto f = data->functions[i];
            if (type == GMGSmoother::CHEBYSHEV) {
                smoothers.push_back(create_chebyshev(*f, ops[i], create_jacobi(f, ops[i]), smoothing_steps, es));
                continue;
            }
            auto smoother = sfem::create_stationary<real_t>(ops[i], create_jacobi(f, ops[i]), es);
            smoother->set_max_it(smoothing_steps);
            smoothers.push_back(smoother);
        }

        // Distributed where the coarse operator is (ConjugateGradient::set_op).
        std::shared_ptr<MatrixFreeLinearSolver<real_t>> coarse_solver;
        {
            auto cg = sfem::create_cg<real_t>(ops.back(), es);
            cg->set_max_it(10000);
            cg->verbose = false;
            cg->set_rtol(1e-10);
            cg->set_atol(1e-14);
            coarse_solver = cg;
        }

        coarse_solver->set_preconditioner_op(create_jacobi(data->functions.back(), ops.back()));
        smoothers.push_back(coarse_solver);

        return smoothers;
    }

}  // namespace sfem

