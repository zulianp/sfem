#include "sfem_Multigrid_cuda.hpp"

#include <algorithm>

#include "sfem_base.hpp"
#include "sfem_cuda_base.hpp"

namespace sfem {

    namespace {
        constexpr int THREADS = 256, LANES = 32;
        constexpr int PARTS = KRYLOV_PARTS;

        template <int K, typename T>
        struct Pairs {
            const T *l[K], *r[K];
        };

        // l[k] . r[k] into sums[k PARTS ..].
        template <int K, typename T>
        __global__ void SFEM_HIP_LAUNCH_BOUNDS(THREADS)
                sums_kernel(const ptrdiff_t n, const Pairs<K, T> of, T *const SFEM_RESTRICT sums) {
            __shared__ T part[THREADS / LANES][K];
            T            sum[K];
#pragma unroll
            for (int k = 0; k < K; ++k) sum[k] = 0;
            for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += ptrdiff_t(blockDim.x) * gridDim.x) {
#pragma unroll
                for (int k = 0; k < K; ++k) sum[k] += of.l[k][i] * of.r[k][i];
            }
#pragma unroll
            for (int k = 0; k < K; ++k) {
#pragma unroll
                for (int s = LANES / 2; s > 0; s /= 2) sum[k] += __shfl_down_sync(0xffffffffu, sum[k], s, LANES);
                if (threadIdx.x % LANES == 0) part[threadIdx.x / LANES][k] = sum[k];
            }
            __syncthreads();
            if (int(threadIdx.x) >= K) return;
            T all = 0;
            for (int w = 0; w < THREADS / LANES; ++w) all += part[w][threadIdx.x];
            sums[threadIdx.x * PARTS + blockIdx.x] = all;
        }

        int blocks_of(const ptrdiff_t n) { return int(std::max(ptrdiff_t(1), (n + THREADS - 1) / THREADS)); }
        int parts_of(const ptrdiff_t n) { return std::min(PARTS, blocks_of(n)); }

        template <typename T>
        __device__ T sum_of(const int parts, const T *const sums) {
            T ret = 0;
            for (int b = 0; b < parts; ++b) ret += sums[b];
            return ret;
        }

        template <typename T>
        __global__ void SFEM_HIP_LAUNCH_BOUNDS(THREADS) first_kernel(const ptrdiff_t              n,
                                                                     const int                    parts,
                                                                     const T *const SFEM_RESTRICT sums,
                                                                     const T *const SFEM_RESTRICT Ax,
                                                                     T *const SFEM_RESTRICT       b) {
            const T xAx = sum_of(parts, sums), xb = sum_of(parts, sums + PARTS);
            if (!(xAx > 0)) return;
            const T first = xb / xAx;
            for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += ptrdiff_t(blockDim.x) * gridDim.x) {
                b[i] -= first * Ax[i];
            }
        }

        template <typename T>
        __global__ void SFEM_HIP_LAUNCH_BOUNDS(THREADS) second_kernel(const ptrdiff_t              n,
                                                                      const int                    parts,
                                                                      const T *const SFEM_RESTRICT sums,
                                                                      const T *const SFEM_RESTRICT d,
                                                                      T *const SFEM_RESTRICT       x) {
            const T xAx = sum_of(parts, sums), xb = sum_of(parts, sums + PARTS), dAx = sum_of(parts, sums + 2 * PARTS),
                    dAd = sum_of(parts, sums + 3 * PARTS), db = sum_of(parts, sums + 4 * PARTS);
            if (!(xAx > 0)) return;
            const T left   = dAd - dAx * dAx / xAx;
            const T second = left > 0 ? db / left : T(0);
            const T first  = xb / xAx - second * dAx / xAx;
            for (ptrdiff_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += ptrdiff_t(blockDim.x) * gridDim.x) {
                x[i] = second * d[i] + first * x[i];
            }
        }
    }  // namespace

    template <typename T>
    void d_krylov_first(const ptrdiff_t n, const T *const x, const T *const Ax, T *const b, T *const sums, void *const stream) {
        const auto s = static_cast<cudaStream_t>(stream);
        sums_kernel<2, T><<<parts_of(n), THREADS, 0, s>>>(n, {{x, x}, {Ax, b}}, sums);
        SFEM_CHECK_LAUNCH(s);
        first_kernel<T><<<blocks_of(n), THREADS, 0, s>>>(n, parts_of(n), sums, Ax, b);
        SFEM_CHECK_LAUNCH(s);
    }

    template <typename T>
    void d_krylov_second(const ptrdiff_t n,
                         const T *const  d,
                         const T *const  Ax,
                         const T *const  Ad,
                         const T *const  b,
                         T *const        x,
                         T *const        sums,
                         void *const     stream) {
        const auto s = static_cast<cudaStream_t>(stream);
        sums_kernel<3, T><<<parts_of(n), THREADS, 0, s>>>(n, {{d, d, d}, {Ax, Ad, b}}, sums + 2 * PARTS);
        SFEM_CHECK_LAUNCH(s);
        second_kernel<T><<<blocks_of(n), THREADS, 0, s>>>(n, parts_of(n), sums, d, x);
        SFEM_CHECK_LAUNCH(s);
    }

    template void d_krylov_first<real_t>(const ptrdiff_t,
                                         const real_t *const,
                                         const real_t *const,
                                         real_t *const,
                                         real_t *const,
                                         void *const);
    template void d_krylov_second<real_t>(const ptrdiff_t,
                                          const real_t *const,
                                          const real_t *const,
                                          const real_t *const,
                                          const real_t *const,
                                          real_t *const,
                                          real_t *const,
                                          void *const);

}  // namespace sfem
