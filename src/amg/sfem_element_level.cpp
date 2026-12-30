#include "sfem_element_level.hpp"

#include "sfem_API.hpp"
#include "sfem_Function.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_amg_steps.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_fresh_buffer.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_amg_steps_cuda.hpp"
#include "sfem_element_level_cuda.hpp"
#endif

namespace sfem {

    namespace {

        template <typename T>
        SharedBuffer<T> zeros(const ptrdiff_t n, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) return d_work_zeros<T>(n);
#endif
            return create_host_buffer<T>(n);
        }

        std::shared_ptr<AMGMatrix> corner_matrix(const CornerTransfer &transfer, const ElementLevelView &view) {
            SFEM_TRACE_SCOPE("amg::corner_matrix");
            const ptrdiff_t nc     = transfer.n_corners();
            auto            values = create_fresh_buffer<float>(ptrdiff_t(transfer.col_idx->size()) * 9);
#pragma omp parallel for schedule(static)
            for (ptrdiff_t c = 0; c < nc; ++c) {
                for (int d = 0; d < 3; ++d) view.corner_row(c, d, values->data());
            }
            return h_bsr_spmv<count_t, idx_t, float, real_t>(
                    nc, transfer.local_corners, 3, 3, transfer.row_ptr, transfer.col_idx, values, real_t(1));
        }

        SharedBuffer<float> inverse_blocks(const ptrdiff_t n, const ElementLevelView &view) {
            auto ret = create_fresh_buffer<float>(n * 9);
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) view.inverse_block(i, &ret->data()[9 * i]);
            return ret;
        }

    }  // namespace

    bool element_level_supported(const Function &f, const CornerTransfer *const corners) {
        return corners && corners->tets && corners->block_size == 3 && !corners->halo && f.element_tangents_supported() &&
               f.hessian_block_diag_sym_supported();
    }

    std::shared_ptr<ElementLevel> create_element_level(const std::shared_ptr<Function>         &f,
                                                       const real_t *const                      x,
                                                       const std::shared_ptr<Operator<real_t>> &K,
                                                       const CornerTransfer                    &corners,
                                                       const AddNodeBlocks                     &add,
                                                       const bool                               smoothed) {
        SFEM_TRACE_SCOPE("create_element_level");
        const ExecutionSpace es       = f->execution_space();
        const ptrdiff_t      n        = corners.n_nodes();
        const auto           mesh     = f->space()->mesh();
        const auto           blocks   = zeros<real_t>(6 * n, es);
        const auto           diagonal = zeros<real_t>(3 * n, es);
        const auto           sums     = zeros<float>(ptrdiff_t(corners.tets->size()) / 4 * ElementLevelView::ENTRIES, es);

        inexact::ElementTangents tangents;
        tangents.diagonal = diagonal->data();
        tangents.of_block = [&](const void *const block) -> float * {
            ptrdiff_t first = 0;
            for (size_t b = 0; b < mesh->n_blocks(); ++b) {
                if (mesh->block(b).get() == block) return sums->data() + first * ElementLevelView::ENTRIES;
                first += mesh->n_elements(b);
            }
            SFEM_ERROR("create_element_level: a block that the mesh does not have\n");
            return nullptr;
        };
        if (f->element_tangents(x, tangents) != SFEM_SUCCESS) return nullptr;
        if (add && add(blocks->data()) != SFEM_SUCCESS) return nullptr;

        const ElementLevelView view(corners, sums->data(), blocks->data(), diagonal->data());
        auto                   ret = std::make_shared<ElementLevel>();
        ret->op                    = K;
#ifdef SFEM_ENABLE_CUDA
        const bool device = es == EXECUTION_SPACE_DEVICE;
        ret->corners      = device ? d_corner_matrix(corners, view) : corner_matrix(corners, view);
#else
        ret->corners = corner_matrix(corners, view);
#endif
        if (!smoothed) return ret;
        // The function's own with its inertia, beside what was added.
        if (f->hessian_block_diag_sym(x, blocks->data()) != SFEM_SUCCESS) return nullptr;
        std::unique_ptr<AMGSteps> steps;
#ifdef SFEM_ENABLE_CUDA
        ret->inverse_diagonal = device ? d_inverse_blocks(n, view) : inverse_blocks(n, view);
        steps                 = device ? create_device_steps() : create_host_steps();
#else
        ret->inverse_diagonal = inverse_blocks(n, view);
        steps                 = create_host_steps();
#endif
        ret->lambda = real_t(AMG_LAMBDA_SAFETY * steps->largest_eigenvalue(*K, ret->inverse_diagonal, nullptr, corners.held));
        return ret;
    }

}  // namespace sfem
