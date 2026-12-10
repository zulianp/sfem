#include "sfem_ALPairs.hpp"

#include <algorithm>
#include <cstring>

namespace sfem {

    std::shared_ptr<ALPairs> ALPairs::create(const ptrdiff_t size) {
        auto            ret = std::make_shared<ALPairs>();
        const ptrdiff_t cap = std::max<ptrdiff_t>(size, 1);
        ret->size           = size;
        ret->kind           = create_host_buffer<int>(cap);
        ret->first          = create_host_buffer<idx_t>(cap);
        ret->second         = create_host_buffer<idx_t>(cap);
        ret->lambda         = create_host_buffer<real_t>(cap);
        ret->lambda_t       = create_host_buffer<real_t>(3, cap);
        ret->gamma          = create_host_buffer<real_t>(cap);
        return ret;
    }

    std::shared_ptr<ALPairs> ALPairs::clone() const {
        auto ret = create(size);
        std::memcpy(ret->kind->data(), kind->data(), size * sizeof(int));
        std::memcpy(ret->first->data(), first->data(), size * sizeof(idx_t));
        std::memcpy(ret->second->data(), second->data(), size * sizeof(idx_t));
        std::memcpy(ret->lambda->data(), lambda->data(), size * sizeof(real_t));
        for (int d = 0; d < 3; ++d) std::memcpy(ret->lambda_t->data()[d], lambda_t->data()[d], size * sizeof(real_t));
        std::memcpy(ret->gamma->data(), gamma->data(), size * sizeof(real_t));
        return ret;
    }

}  // namespace sfem
