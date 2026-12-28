#ifndef SFEM_SPARSE_PRODUCT_CUDA_CUH
#define SFEM_SPARSE_PRODUCT_CUDA_CUH

#include <memory>

#include "sfem_amg_halo_cuda.cuh"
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

    /// The rows of P^T for the `count` columns of P from `first` on.
    AMGTranspose d_transposed(const std::shared_ptr<DeviceWork> &work,
                              const AMGMatrix                   &P,
                              const ptrdiff_t                    first,
                              const ptrdiff_t                    count);

    /// P^T A P, null as above, by windows (AMGSteps::product_window). With `ghosts` A has the rows of the owned nodes, P
    /// all, R those of the coarse nodes owned here: the ghosts' rows of A P come from their owners, all at once, and the
    /// result, in the work memory but for its row pointer, has the columns P has. Null then on every rank.
    std::shared_ptr<AMGMatrix> d_galerkin_product(const std::shared_ptr<DeviceWork> &work,
                                                  const AMGMatrix                   &A,
                                                  const AMGMatrix                   &P,
                                                  const AMGTranspose                &R,
                                                  const size_t                       window,
                                                  DeviceGhostRows *const             ghosts = nullptr);

}  // namespace sfem

#endif  // SFEM_SPARSE_PRODUCT_CUDA_CUH
