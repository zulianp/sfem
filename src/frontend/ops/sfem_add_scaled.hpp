#ifndef SFEM_ADD_SCALED_HPP
#define SFEM_ADD_SCALED_HPP

#include "sfem_base.hpp"

#include <cstdlib>

namespace sfem {
    /// out += k * A, for an `assemble` that adds the n entries of A.
    template <typename Assemble>
    int add_scaled(const real_t k, const ptrdiff_t n, real_t *const out, const Assemble &assemble) {
        if (k == real_t(1)) return assemble(out);
        real_t   *tmp = (real_t *)calloc((size_t)n, sizeof(real_t));
        const int err = assemble(tmp);
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < n; ++i) {
            out[i] += k * tmp[i];
        }
        free(tmp);
        return err;
    }
}  // namespace sfem

#endif  // SFEM_ADD_SCALED_HPP
