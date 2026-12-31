#include "sfem_ObstacleMultigrid_cuda.hpp"

#include "sfem_block_sums.cuh"
#include "sfem_device_work.cuh"
#include "sfem_execution_context.hpp"
#include "sfem_reduction_scratch_cuda.hpp"

namespace sfem {

    namespace {

        __global__ void moments_kernel(const ptrdiff_t n, const real_t *const x, double *const sums) {
            double acc[4] = {0, 0, 0, 0};
            for (ptrdiff_t i = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (ptrdiff_t)blockDim.x * gridDim.x) {
                for (int d = 0; d < 3; ++d) {
                    const double at = x[3 * i + d];
                    acc[d] += at;
                    acc[3] += at * at;
                }
            }
            add_block_sums(acc, sums);
        }

    }  // namespace

    void d_moments(const ptrdiff_t n, const real_t *const x, double (&sums)[4]) {
        constexpr int THREADS = 128;
        const auto    stream  = (cudaStream_t)default_device_stream();
        const auto    slot    = reduction_scratch<double>(4);
        SFEM_CUDA_CHECK(cudaMemsetAsync(slot.device, 0, sizeof(sums), stream));
        moments_kernel<<<reduction_blocks(n, THREADS), THREADS, 0, stream>>>(n, x, slot.device);
        SFEM_CHECK_LAUNCH(stream);
        SFEM_CUDA_CHECK(cudaMemcpyAsync(slot.host, slot.device, sizeof(sums), cudaMemcpyDeviceToHost, stream));
        SFEM_CUDA_CHECK(cudaStreamSynchronize(stream));
        for (int k = 0; k < 4; ++k) sums[k] = slot.host[k];
    }

}  // namespace sfem
