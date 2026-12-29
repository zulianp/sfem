#ifndef SFEM_AMG_CODES_CUDA_HPP
#define SFEM_AMG_CODES_CUDA_HPP

#include "sfem_amg_codes.hpp"

namespace sfem {

    AMGCodes                          d_encode(const AMGMatrix &A, const bool with_rest, const SharedBuffer<real_t> &frame);
    std::shared_ptr<Operator<real_t>> d_product_op(const AMGCodes &A);
    std::shared_ptr<Operator<real_t>> d_transposed_op(const AMGCodes &P, const AMGTranspose &R);

}  // namespace sfem

#endif  // SFEM_AMG_CODES_CUDA_HPP
