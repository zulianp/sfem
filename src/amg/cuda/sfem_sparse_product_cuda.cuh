#ifndef SFEM_SPARSE_PRODUCT_CUDA_CUH
#define SFEM_SPARSE_PRODUCT_CUDA_CUH

#include <memory>

#include "sfem_smoothed_aggregation.hpp"
#include "sfem_sparse_pattern_cuda.cuh"

namespace sfem {

    /// C = A B on the device, blocks N x K and K x M (those of smoothed_aggregation), the columns of a row
    /// ascending: the host's pattern, its values up to rounding and the same in every run. Null where a row
    /// of C is too wide for the device's shared memory.
    std::shared_ptr<AMGMatrix> d_product(const std::shared_ptr<DeviceWork> &work,
                                         const AMGMatrix                   &A,
                                         const AMGMatrix                   &B,
                                         const Keep                         keep);

    AMGTranspose d_transposed(const std::shared_ptr<DeviceWork> &work, const AMGMatrix &P);

    /// P^T A P, null as above, by windows (AMGSteps::product_window).
    std::shared_ptr<AMGMatrix> d_galerkin_product(const std::shared_ptr<DeviceWork> &work,
                                                  const AMGMatrix                   &A,
                                                  const AMGMatrix                   &P,
                                                  const AMGTranspose                &R,
                                                  const size_t                       window);

}  // namespace sfem

#endif  // SFEM_SPARSE_PRODUCT_CUDA_CUH
