#include "sfem_RotationBlend_cuda.hpp"

#include <algorithm>

#include "sfem_cuda_base.hpp"

namespace sfem {

    namespace {

        __global__ void rotation_blend(const RotationBlendView v, const real_t* const SFEM_RESTRICT x_n, real_t* const SFEM_RESTRICT x) {
            for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < v.n_nodes; i += blockDim.x * gridDim.x) {
                rotation_blend_node(v, i, x_n, x);
            }
        }

    }  // namespace

    void cu_rotation_blend(const RotationBlendView& v, const real_t* const x_n, real_t* const x, void* const stream) {
        SFEM_DEBUG_SYNCHRONIZE(stream);
        const int       block = 256;
        const ptrdiff_t grid  = std::min(ptrdiff_t(65535), std::max(ptrdiff_t(1), (v.n_nodes + block - 1) / block));
        rotation_blend<<<grid, block, 0, (cudaStream_t)stream>>>(v, x_n, x);
        SFEM_DEBUG_SYNCHRONIZE(stream);
    }

}  // namespace sfem
