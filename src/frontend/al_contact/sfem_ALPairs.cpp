#include "sfem_ALPairs.hpp"

#include "sfem_al_pair_kernels.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "cuda/sfem_ALPairOps_cuda.hpp"
#endif

#include <algorithm>
#include <cstring>

namespace sfem {

    std::shared_ptr<ALPairs> ALPairs::create(const ptrdiff_t size, const ExecutionSpace es) {
        auto            ret = std::make_shared<ALPairs>();
        const ptrdiff_t cap = std::max<ptrdiff_t>(size, 1);
        ret->size           = size;
        ret->kind           = create_buffer<int>(cap, es);
        ret->first          = create_buffer<idx_t>(cap, es);
        ret->second         = create_buffer<idx_t>(cap, es);
        ret->lambda         = create_buffer<real_t>(cap, es);
        ret->lambda_t       = create_buffer<real_t>(3, cap, es);
        ret->gamma          = create_buffer<real_t>(cap, es);
        return ret;
    }

    ExecutionSpace ALPairs::execution_space() const {
        return kind->mem_space() == smesh::MEMORY_SPACE_DEVICE ? EXECUTION_SPACE_DEVICE : EXECUTION_SPACE_HOST;
    }

    std::shared_ptr<ALPairs> ALPairs::clone(void* const stream) const {
        const ExecutionSpace es  = execution_space();
        auto                 ret = create(size, es);
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            d_al_copy_pairs(al_view(*this), al_view(*ret), stream);
            return ret;
        }
#endif
        (void)stream;
        std::memcpy(ret->kind->data(), kind->data(), size * sizeof(int));
        std::memcpy(ret->first->data(), first->data(), size * sizeof(idx_t));
        std::memcpy(ret->second->data(), second->data(), size * sizeof(idx_t));
        std::memcpy(ret->lambda->data(), lambda->data(), size * sizeof(real_t));
        for (int d = 0; d < 3; ++d) std::memcpy(ret->lambda_t->data()[d], lambda_t->data()[d], size * sizeof(real_t));
        std::memcpy(ret->gamma->data(), gamma->data(), size * sizeof(real_t));
        return ret;
    }

}  // namespace sfem
