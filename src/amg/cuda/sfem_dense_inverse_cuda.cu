#include "sfem_dense_inverse_cuda.hpp"

#include "sfem_amg_steps.hpp"
#include "sfem_execution_context.hpp"
#include "sfem_gemm_cuda.hpp"
#include "sfem_sparse_pattern_cuda.cuh"

namespace sfem {

    namespace {

        // Pivots taken together: their inverse is one block's work in its shared memory, the rest a product of matrices.
        constexpr int PIVOTS = 36;
        // Taken together where the library multiplies, a multiple of those.
        constexpr ptrdiff_t BLOCK = 8 * PIVOTS;

        // What the modes of a free body add to the entry (i, j), times 1 / scale.
        __device__ double along_free(const int           m,
                                     const idx_t *const  part,
                                     const double *const free,
                                     const ptrdiff_t     i,
                                     const ptrdiff_t     j) {
            if (part[i] != part[j]) return 0;
            double sum = 0;
            for (int q = 0; q < m; ++q) sum += free[i * m + q] * free[j * m + q];
            return sum;
        }

        // A thread per entry.
        __global__ void free_kernel(const ptrdiff_t     n,
                                    const int           m,
                                    const idx_t *const  part,
                                    const double *const free,
                                    const double        shift,
                                    double *const       L) {
            SFEM_THREAD_ITEM(e, n * n);
            L[e] = shift * along_free(m, part, free, e / n, e % n);
        }

        // Adds A to L: a thread per row and per column in its blocks.
        __global__ void expand_kernel(const ptrdiff_t      n,
                                      const int            bs,
                                      const count_t *const rowptr,
                                      const idx_t *const   colidx,
                                      const float *const   values,
                                      double *const        L,
                                      double *const        diagonal) {
            SFEM_THREAD_ITEM(t, n * bs);
            const ptrdiff_t r = t / bs, i = r / bs;
            const int       d = int(r % bs), e = int(t % bs);
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                L[r * n + ptrdiff_t(colidx[k]) * bs + e] += values[(ptrdiff_t(k) * bs + d) * bs + e];
            }
            if (e == d) diagonal[r] = L[r * n + r];
        }

        // The entries of the pivots' block that a thread holds, ACROSS columns apart.
        constexpr int HELD = 2, ACROSS = PIVOTS / HELD;

        // The inverse of `size` pivots by Gauss-Jordan, one block for all; a vanishing one leaves its row and column out. The
        // entries stay in the threads' registers. What a step tells the others goes to one of two buffers in turn: the last
        // step's may still be read.
        __global__ void pivots_kernel(const ptrdiff_t     n,
                                      const ptrdiff_t     first,
                                      const int           size,
                                      const double *const L,
                                      const double *const diagonal,
                                      double *const       inverse) {
            __shared__ double row[2][PIVOTS], column[2][PIVOTS], by[2];
            const int         i = threadIdx.x / ACROSS, j = threadIdx.x % ACROSS;
            double            a[HELD];
#pragma unroll
            for (int h = 0; h < HELD; ++h) {
                const int c = j + h * ACROSS;
                a[h]        = i < size && c < size ? L[(first + i) * n + first + c] : (i == c ? 1. : 0.);
            }
            const double least = i < size ? 1e-6 * diagonal[first + i] : 0.;
            for (int k = 0; k < PIVOTS; ++k) {
                const int now = k & 1;
#pragma unroll
                for (int h = 0; h < HELD; ++h) {
                    const int c = j + h * ACROSS;
                    if (c == k) column[now][i] = a[h];
                    if (i == k) row[now][c] = a[h];
                    if (i == k && c == k) by[now] = a[h] > least && a[h] > 0 ? 1 / a[h] : 0;
                }
                __syncthreads();
                const double inverse_pivot = by[now], left = column[now][i];
#pragma unroll
                for (int h = 0; h < HELD; ++h) {
                    const int    c     = j + h * ACROSS;
                    const double above = c == k ? 1. : row[now][c];
                    a[h]               = i == k ? above * inverse_pivot : (c == k ? 0. : a[h]) - left * (above * inverse_pivot);
                }
            }
#pragma unroll
            for (int h = 0; h < HELD; ++h) {
                const int c = j + h * ACROSS;
                if (i < size && c < size) inverse[i * size + c] = a[h];
            }
        }

        // The columns of the pivots times their inverse, zero in the pivots' rows, and a copy of their rows. Of an n x n
        // matrix L, as all that follow.
        __global__ void panels_kernel(const ptrdiff_t     n,
                                      const ptrdiff_t     first,
                                      const int           size,
                                      const double *const L,
                                      const double *const inverse,
                                      double *const       columns,
                                      double *const       rows) {
            SFEM_THREAD_ITEM(e, n * size);
            const ptrdiff_t i   = e / size;
            const int       c   = int(e % size);
            double          sum = 0;
            if (i < first || i >= first + size) {
                for (int k = 0; k < size; ++k) sum += L[i * n + first + k] * inverse[k * size + c];
            }
            columns[e]      = sum;
            rows[c * n + i] = L[(first + c) * n + i];
        }

        // L -= columns rows. A block of threads has PIVOTS x PIVOTS entries of L, a thread 3 x 3 of them: six numbers from
        // the shared memory for nine products.
        constexpr int TILE = PIVOTS / 3;

        __global__ void update_kernel(const ptrdiff_t     n,
                                      const int           size,
                                      const double *const columns,
                                      const double *const rows,
                                      double *const       L) {
            __shared__ double left[PIVOTS * PIVOTS], right[PIVOTS * PIVOTS];
            const ptrdiff_t   first_row = ptrdiff_t(blockIdx.y) * PIVOTS, first_column = ptrdiff_t(blockIdx.x) * PIVOTS;
            const int         tid = threadIdx.x, threads = TILE * TILE;
            for (int e = tid; e < PIVOTS * PIVOTS; e += threads) {
                const int i = e / PIVOTS, k = e % PIVOTS;
                left[e]  = k < size && first_row + i < n ? columns[(first_row + i) * size + k] : 0;
                right[e] = k < size && first_column + i < n ? rows[k * n + first_column + i] : 0;
            }
            __syncthreads();
            const int i0 = tid / TILE * 3, j0 = tid % TILE * 3;
            double    sum[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
            for (int k = 0; k < size; ++k) {
                double a[3], b[3];
#pragma unroll
                for (int d = 0; d < 3; ++d) {
                    a[d] = left[(i0 + d) * PIVOTS + k];
                    b[d] = right[(j0 + d) * PIVOTS + k];
                }
#pragma unroll
                for (int e = 0; e < 9; ++e) sum[e] += a[e / 3] * b[e % 3];
            }
#pragma unroll
            for (int e = 0; e < 9; ++e) {
                const ptrdiff_t i = first_row + i0 + e / 3, j = first_column + j0 + e % 3;
                if (i < n && j < n) L[i * n + j] -= sum[e];
            }
        }

        // The pivots' own rows and columns, once the others are up to date.
        __global__ void finish_kernel(const ptrdiff_t     n,
                                      const ptrdiff_t     first,
                                      const int           size,
                                      const double *const inverse,
                                      const double *const columns,
                                      const double *const rows,
                                      double *const       L) {
            SFEM_THREAD_ITEM(e, n * size);
            const ptrdiff_t i = e / size;
            const int       c = int(e % size);
            if (i >= first && i < first + size) {
                L[(first + c) * n + i] = inverse[c * size + (i - first)];
                return;
            }
            double sum = 0;
            for (int k = 0; k < size; ++k) sum += inverse[c * size + k] * rows[ptrdiff_t(k) * n + i];
            L[i * n + first + c]   = -columns[e];
            L[(first + c) * n + i] = sum;
        }

        __global__ void symmetric_kernel(const ptrdiff_t     n,
                                         const double *const L,
                                         const int           m,
                                         const idx_t *const  part,
                                         const double *const free,
                                         const double        shift,
                                         float *const        inverse) {
            SFEM_THREAD_ITEM(e, n * n);
            const ptrdiff_t i = e / n, j = e % n;
            double          value = 0.5 * (L[e] + L[j * n + i]);
            if (m > 0) value -= along_free(m, part, free, i, j) / shift;
            inverse[e] = float(value);
        }

        // G threads for each row.
        template <int G>
        __global__ void dense_kernel(const ptrdiff_t n, const float *const M, const real_t *const x, real_t *const y) {
            const ptrdiff_t t = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x, i = t / G;
            const int       lane = int(t % G);
            real_t          sum  = 0;
            if (i < n) {
                for (ptrdiff_t j = lane; j < n; j += G) sum += real_t(M[i * n + j]) * x[j];
            }
#pragma unroll
            for (int s = G / 2; s > 0; s /= 2) sum += __shfl_down_sync(0xffffffffu, sum, s, G);
            if (i < n && lane == 0) y[i] = sum;
        }

        // L^-1 in place, n x n, by blocks of PIVOTS.
        void invert(const ptrdiff_t n, const double *const diagonal, double *const L, DeviceWork &work) {
            const cudaStream_t stream  = work.stream();
            const auto         inverse = work.buffer<double>(PIVOTS * PIVOTS), columns = work.buffer<double>(n * PIVOTS),
                               rows  = work.buffer<double>(n * PIVOTS);
            const unsigned     tiles = unsigned((n + PIVOTS - 1) / PIVOTS);
            for (ptrdiff_t first = 0; first < n; first += PIVOTS) {
                const int       size  = int(std::min(ptrdiff_t(PIVOTS), n - first));
                const ptrdiff_t items = n * size;
                pivots_kernel<<<1, PIVOTS * ACROSS, 0, stream>>>(n, first, size, L, diagonal, inverse->data());
                SFEM_CHECK_LAUNCH(stream);
                SFEM_LAUNCH_ITEMS(
                        panels_kernel, items, stream, n, first, size, L, inverse->data(), columns->data(), rows->data());
                update_kernel<<<dim3(tiles, tiles), TILE * TILE, 0, stream>>>(n, size, columns->data(), rows->data(), L);
                SFEM_CHECK_LAUNCH(stream);
                SFEM_LAUNCH_ITEMS(
                        finish_kernel, items, stream, n, first, size, inverse->data(), columns->data(), rows->data(), L);
            }
        }

#ifdef SFEM_DEVICE_GEMM
        // to = by from, rows x columns, the rows of length ld_to and ld_from.
        __global__ void copy_kernel(const ptrdiff_t     rows,
                                    const ptrdiff_t     columns,
                                    const double        by,
                                    const double *const from,
                                    const ptrdiff_t     ld_from,
                                    double *const       to,
                                    const ptrdiff_t     ld_to) {
            SFEM_THREAD_ITEM(e, rows * columns);
            to[e / columns * ld_to + e % columns] = by * from[e / columns * ld_from + e % columns];
        }

        // The same by blocks of BLOCK, all but the pivots' own inverse by d_gemm: at 2,500 unknowns on a GH200 4.6 ms, where
        // the kernels above take 11.
        void invert_by_products(const ptrdiff_t n, const double *const diagonal, double *const L, DeviceWork &work) {
            const cudaStream_t stream = work.stream();
            const auto         D = work.buffer<double>(BLOCK * BLOCK), C = work.buffer<double>(n * BLOCK),
                               R    = work.buffer<double>(n * BLOCK);
            const auto         copy = [stream](const ptrdiff_t     rows,
                                               const ptrdiff_t     columns,
                                               const double        by,
                                               const double *const from,
                                               const ptrdiff_t     ld_from,
                                               double *const       to,
                                               const ptrdiff_t     ld_to) {
                SFEM_LAUNCH_ITEMS(copy_kernel, rows * columns, stream, rows, columns, by, from, ld_from, to, ld_to);
            };
            for (ptrdiff_t first = 0; first < n; first += BLOCK) {
                const ptrdiff_t m = std::min(BLOCK, n - first);
                double *const own = L + first * n + first, *const row = L + first * n, *const column = L + first;
                copy(m, m, 1, own, n, D->data(), m);
                invert(m, diagonal + first, D->data(), work);
                copy(m, n, 1, row, n, R->data(), n);
                SFEM_CUDA_CHECK(cudaMemset2DAsync(own, n * sizeof(double), 0, m * sizeof(double), m, stream));
                d_gemm(n, m, m, 1, column, n, D->data(), m, 0, C->data(), m, stream);
                d_gemm(n, n, m, -1, C->data(), m, R->data(), n, 1, L, n, stream);
                copy(n, m, -1, C->data(), m, column, n);
                d_gemm(m, n, m, 1, D->data(), m, R->data(), n, 0, row, n, stream);
                copy(m, m, 1, D->data(), m, own, n);
            }
        }
#endif

    }  // namespace

    void d_prepare_dense_inverse() {
#ifdef SFEM_DEVICE_GEMM
        d_prepare_gemm();
#endif
    }

    // A copy in the pool: no wait for the kernels before it goes. The host's may go at once, the copy has left it.
    template <typename T>
    static SharedBuffer<T> to_work(DeviceWork &work, const smesh::Buffer<T> &host) {
        auto ret = work.buffer<T>(host.size());
        SFEM_CUDA_CHECK(cudaMemcpyAsync(ret->data(), host.data(), host.nbytes(), cudaMemcpyHostToDevice, work.stream()));
        return ret;
    }

    SharedBuffer<float> d_dense_inverse(const AMGMatrix &A, const FreeModes &free) {
        SFEM_TRACE_SCOPE("amg::d_dense_inverse");
        const ptrdiff_t    n      = A.rows();
        const auto         work   = DeviceWork::create(default_device_stream());
        const cudaStream_t stream = work->stream();
        const auto         ret    = d_result<float>(n * n);
        const auto         L = work->buffer<double>(n * n), diagonal = work->buffer<double>(n);
        const auto         part = free.modes ? to_work(*work, *free.part) : nullptr;
        const auto         f    = free.modes ? to_work(*work, *free.values) : nullptr;
        if (free.modes) {
            SFEM_LAUNCH_ITEMS(free_kernel, n * n, stream, n, free.modes, part->data(), f->data(), free.shift, L->data());
        } else {
            SFEM_CUDA_CHECK(cudaMemsetAsync(L->data(), 0, n * n * sizeof(double), stream));
        }
        SFEM_LAUNCH_ITEMS(expand_kernel,
                          n * A.block_size(),
                          stream,
                          n,
                          A.block_size(),
                          A.row_ptr->data(),
                          A.col_idx->data(),
                          A.values->data(),
                          L->data(),
                          diagonal->data());
#ifdef SFEM_DEVICE_GEMM
        invert_by_products(n, diagonal->data(), L->data(), *work);
#else
        invert(n, diagonal->data(), L->data(), *work);
#endif
        SFEM_LAUNCH_ITEMS(symmetric_kernel,
                          n * n,
                          stream,
                          n,
                          L->data(),
                          free.modes,
                          part ? part->data() : nullptr,
                          f ? f->data() : nullptr,
                          free.shift,
                          ret->data());
        return ret;
    }

    std::shared_ptr<Operator<real_t>> d_dense_op(const ptrdiff_t n, const SharedBuffer<float> &M) {
        const auto stream = (cudaStream_t)default_device_stream();
        return make_op<real_t>(
                n,
                n,
                [=](const real_t *const x, real_t *const y) {
                    if (n <= 0) return;
                    const int threads = 128, group = 32;
                    dense_kernel<32><<<(n * group + threads - 1) / threads, threads, 0, stream>>>(n, M->data(), x, y);
                    SFEM_CHECK_LAUNCH(stream);
                },
                EXECUTION_SPACE_DEVICE,
                OperatorOutput::REPLACED);
    }

}  // namespace sfem
