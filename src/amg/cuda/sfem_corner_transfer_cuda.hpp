#ifndef SFEM_CORNER_TRANSFER_CUDA_HPP
#define SFEM_CORNER_TRANSFER_CUDA_HPP

#include "sfem_corner_transfer.hpp"

namespace sfem {

    std::shared_ptr<Operator<real_t>> d_prolongation_op(const std::shared_ptr<CornerTransfer> &transfer,
                                                        const std::shared_ptr<HeldNormals>    &normals);
    std::shared_ptr<Operator<real_t>> d_restriction_op(const std::shared_ptr<CornerTransfer> &transfer,
                                                       const std::shared_ptr<HeldNormals>    &normals);
    std::shared_ptr<AMGMatrix>        d_galerkin(const CornerTransfer &transfer, const AMGMatrix &A);
    void d_update_corner_normals(const CornerTransfer &transfer, const HeldNormals &normals, HeldNormals &corners);

}  // namespace sfem

#endif  // SFEM_CORNER_TRANSFER_CUDA_HPP
