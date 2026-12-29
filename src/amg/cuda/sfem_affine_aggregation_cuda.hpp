#ifndef SFEM_AFFINE_AGGREGATION_CUDA_HPP
#define SFEM_AFFINE_AGGREGATION_CUDA_HPP

#include "sfem_affine_aggregation.hpp"

namespace sfem {

    /// Those of sfem_affine_aggregation.hpp for arrays on the device.
    std::shared_ptr<Operator<real_t>> d_prolongation_op(const std::shared_ptr<AffineSpaces> &spaces, const int level);
    std::shared_ptr<Operator<real_t>> d_restriction_op(const std::shared_ptr<AffineSpaces> &spaces, const int level);
    std::shared_ptr<AMGMatrix>        d_galerkin(const AffineSpaces &spaces, const int level, const AMGMatrix &A);

}  // namespace sfem

#endif  // SFEM_AFFINE_AGGREGATION_CUDA_HPP
