#include "sfem_ObstacleLevels.hpp"

#include <algorithm>
#include <cstdio>

#include "sfem_API.hpp"
#include "sfem_BSRTangent.hpp"
#include "sfem_Function.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_amg.hpp"
#include "sfem_fresh_buffer.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#include "sfem_amg_cuda.hpp"
#endif

namespace sfem {

    std::shared_ptr<ObstacleLevels> ObstacleLevels::create(const std::shared_ptr<Function>    &f,
                                                           const std::shared_ptr<HeldNormals> &held,
                                                           const AMGOptions                   &options) {
        const auto fs = f->space();
        if (fs->mesh()->comm()->size() > 1) {
            fprintf(stderr, "ObstacleLevels: contact by multigrid runs on one rank\n");
            return nullptr;
        }
        if (fs->block_size() != 3 || !f->tangent_is_symmetric()) {
            fprintf(stderr, "ObstacleLevels: contact by multigrid needs a displacement in 3D and a symmetric tangent\n");
            return nullptr;
        }
        std::shared_ptr<ObstacleLevels> ret(new ObstacleLevels());
        ret->f_                    = f;
        ret->held_                 = held;
        ret->options_              = options;
        ret->options_.coarse_space = AMGCoarseSpace::AFFINE;
        ret->mask_                 = create_buffer<mask_t>(mask_count(fs->n_dofs()), f->execution_space());
        return ret;
    }

    void ObstacleLevels::update_constraints() {
        // It gains bits only, and a constraint may have been released since.
#ifdef SFEM_ENABLE_CUDA
        if (f_->execution_space() == EXECUTION_SPACE_DEVICE) {
            d_memset(mask_->data(), 0, mask_->size() * sizeof(mask_t));
        } else
#endif
        {
            std::fill(mask_->data(), mask_->data() + mask_->size(), mask_t(0));
        }
        f_->constraints_mask(mask_->data());
        const auto now = copy_to_host(mask_);
        if (spaces_ && std::equal(now->data(), now->data() + now->size(), spaces_mask_->data())) return;
        drop();
        if (now == mask_) {
            spaces_mask_ = create_host_buffer<mask_t>(now->size());
            std::copy(now->data(), now->data() + now->size(), spaces_mask_->data());
        } else {
            spaces_mask_ = now;
        }
        spaces_          = create_affine_spaces(f_, f_->execution_space(), options_);
        spaces_->normals = held_;
    }

    // From the elements' tangents where the first coarse matrix can be made of them, with K on the finest level
    // (Tangent::stored).
    int ObstacleLevels::make(const Tangent &tangent) {
        drop();
#ifdef SFEM_ENABLE_CUDA
        if (!memory_ && f_->execution_space() == EXECUTION_SPACE_DEVICE) memory_ = d_held_work();
#endif
        if (tangent.stored && element_level_supported(*f_, spaces_->corners.get())) {
            const auto mesh =
                    create_element_level(f_, tangent.state, tangent.K, *spaces_->corners, tangent.add, tangent.smoothed);
            if (mesh) levels_ = AffineMultigrid::create(spaces_, *mesh, options_);
        } else {
            if (!tangent_) tangent_ = BSRTangent::create(f_, f_->execution_space(), sizeof(float));
            const auto matrix = amg_matrix(tangent_, tangent.state, mask_, tangent.add, tangent.stored);
            if (matrix) levels_ = AffineMultigrid::create(spaces_, matrix, options_, nullptr, tangent.smoothed);
        }
        return levels_ ? SFEM_SUCCESS : SFEM_FAILURE;
    }

    void ObstacleLevels::account(MemoryLedger &ledger) const {
        if (tangent_) tangent_->account(ledger);
        if (levels_) levels_->account(ledger);
    }

}  // namespace sfem
