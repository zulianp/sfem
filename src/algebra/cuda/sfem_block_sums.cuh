#ifndef SFEM_BLOCK_SUMS_CUH
#define SFEM_BLOCK_SUMS_CUH

namespace sfem {

    /// result[k] += the sum of acc[k] over the threads of a block of whole warps (COUNT to 1024 of them), which all call it.
    template <typename T, int COUNT>
    __device__ __forceinline__ void add_block_sums(T (&acc)[COUNT], T *const result) {
        __shared__ T warps[COUNT][32];
        const int    warp = threadIdx.x / 32, lane = threadIdx.x % 32;
#pragma unroll
        for (int k = 0; k < COUNT; ++k) {
#pragma unroll
            for (int s = 16; s > 0; s /= 2) acc[k] += __shfl_down_sync(0xffffffffu, acc[k], s, 32);
            if (lane == 0) warps[k][warp] = acc[k];
        }
        __syncthreads();
        if (int(threadIdx.x) >= COUNT) return;
        T sum = 0;
        for (int w = 0; w < int(blockDim.x) / 32; ++w) sum += warps[threadIdx.x][w];
        atomicAdd(&result[threadIdx.x], sum);
    }

}  // namespace sfem

#endif  // SFEM_BLOCK_SUMS_CUH
