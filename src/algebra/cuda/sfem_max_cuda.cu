#include "sfem_max_cuda.hpp"

#include <algorithm>

#include "sfem_cuda_base.hpp"
#include "sfem_reduction_scratch_cuda.hpp"

namespace sfem {
    namespace {
        const int block_size = 256;

        __global__ void max_kernel(const ptrdiff_t n, const real_t *const x, const real_t init, real_t *const partial) {
            __shared__ real_t cache[block_size];
            real_t            m = init;
            for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += blockDim.x * gridDim.x) m = fmax(m, x[i]);
            cache[threadIdx.x] = m;
            __syncthreads();
            for (int s = blockDim.x / 2; s > 0; s /= 2) {
                if (threadIdx.x < s) cache[threadIdx.x] = fmax(cache[threadIdx.x], cache[threadIdx.x + s]);
                __syncthreads();
            }
            if (threadIdx.x == 0) partial[blockIdx.x] = cache[0];
        }
    }  // namespace

    int d_partial_max(const ptrdiff_t     n,
                      const real_t *const x,
                      const real_t        init,
                      const int           most,
                      real_t *const       partial,
                      void *const         stream) {
        if (n <= 0) return 0;
        const int n_blocks = (int)std::min<ptrdiff_t>(most, (n + block_size - 1) / block_size);
        max_kernel<<<n_blocks, block_size, 0, static_cast<cudaStream_t>(stream)>>>(n, x, init, partial);
        SFEM_CHECK_LAUNCH(stream);
        return n_blocks;
    }

    real_t d_max(const ptrdiff_t n, const real_t *const x, const real_t init, void *const stream) {
        if (n <= 0) return init;
        const int          most     = 1024;
        const auto         partial  = reduction_scratch<real_t>(most);
        const cudaStream_t s        = static_cast<cudaStream_t>(stream);
        const int          n_blocks = d_partial_max(n, x, init, most, partial.device, stream);
        SFEM_CUDA_CHECK(cudaMemcpyAsync(partial.host, partial.device, n_blocks * sizeof(real_t), cudaMemcpyDeviceToHost, s));
        SFEM_CUDA_CHECK(cudaStreamSynchronize(s));
        real_t m = init;
        for (int b = 0; b < n_blocks; ++b) m = std::max(m, partial.host[b]);
        return m;
    }
}  // namespace sfem
