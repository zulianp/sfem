#include "sfem_dense_inverse_cuda.hpp"

#include "sfem_amg_steps.hpp"
#include "sfem_execution_context.hpp"
#include "sfem_sparse_pattern_cuda.cuh"

namespace sfem {

    namespace {

        // Pivots taken together: their inverse is one block's work in its shared memory, the rest a product of matrices.
        constexpr int PIVOTS = 48;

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

        // Row by row of A, a thread each, into L full of zeros.
        __global__ void expand_kernel(const ptrdiff_t      n,
                                      const int            bs,
                                      const count_t *const rowptr,
                                      const idx_t *const   colidx,
                                      const float *const   values,
                                      const int            m,
                                      const idx_t *const   part,
                                      const double *const  free,
                                      const double         shift,
                                      double *const        L,
                                      double *const        diagonal) {
            SFEM_THREAD_ITEM(r, n);
            const ptrdiff_t i = r / bs;
            const int       d = int(r % bs);
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                for (int e = 0; e < bs; ++e) L[r * n + ptrdiff_t(colidx[k]) * bs + e] = values[(ptrdiff_t(k) * bs + d) * bs + e];
            }
            if (m > 0) {
                for (ptrdiff_t c = 0; c < n; ++c) L[r * n + c] += shift * along_free(m, part, free, r, c);
            }
            diagonal[r] = L[r * n + r];
        }

        // The inverse of `size` pivots by Gauss-Jordan, one block for all; a vanishing one leaves its row and column out.
        __global__ void pivots_kernel(const ptrdiff_t     n,
                                      const ptrdiff_t     first,
                                      const int           size,
                                      const double *const L,
                                      const double *const diagonal,
                                      double *const       inverse) {
            __shared__ double a[PIVOTS * PIVOTS], row[PIVOTS], column[PIVOTS];
            const int         tid = threadIdx.x, threads = blockDim.x;
            for (int e = tid; e < size * size; e += threads) a[e] = L[(first + e / size) * n + first + e % size];
            __syncthreads();
            for (int k = 0; k < size; ++k) {
                const double pivot = a[k * size + k];
                const double by    = pivot > 1e-6 * diagonal[first + k] && pivot > 0 ? 1 / pivot : 0;
                __syncthreads();
                for (int i = tid; i < size; i += threads) {
                    column[i] = a[i * size + k];
                    row[i]    = a[k * size + i] * by;
                }
                __syncthreads();
                for (int e = tid; e < size * size; e += threads) {
                    const int i = e / size, j = e % size;
                    if (i == k) {
                        a[e] = j == k ? by : row[j];
                    } else {
                        a[e] = j == k ? -column[i] * by : a[e] - column[i] * row[j];
                    }
                }
                __syncthreads();
            }
            for (int e = tid; e < size * size; e += threads) inverse[e] = a[e];
        }

        // The columns of the pivots times their inverse, zero in the pivots' rows, and a copy of their rows.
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

    }  // namespace

    SharedBuffer<float> d_dense_inverse(const AMGMatrix &A, const FreeModes &free) {
        SFEM_TRACE_SCOPE("amg::d_dense_inverse");
        const ptrdiff_t    n      = A.rows();
        const auto         work   = DeviceWork::create(default_device_stream());
        const cudaStream_t stream = work->stream();
        const auto         ret    = smesh::create_device_buffer<float>(n * n);
        const auto         L = work->buffer<double>(n * n), diagonal = work->buffer<double>(n),
                           inverse = work->buffer<double>(PIVOTS * PIVOTS), columns = work->buffer<double>(n * PIVOTS),
                           rows = work->buffer<double>(n * PIVOTS);
        const auto         part = free.modes ? smesh::to_device(free.part) : nullptr;
        const auto         f    = free.modes ? smesh::to_device(free.values) : nullptr;
        SFEM_CUDA_CHECK(cudaMemsetAsync(L->data(), 0, n * n * sizeof(double), stream));
        SFEM_LAUNCH_ITEMS(expand_kernel,
                          n,
                          stream,
                          n,
                          A.block_size(),
                          A.row_ptr->data(),
                          A.col_idx->data(),
                          A.values->data(),
                          free.modes,
                          part ? part->data() : nullptr,
                          f ? f->data() : nullptr,
                          free.shift,
                          L->data(),
                          diagonal->data());
        const unsigned tiles = unsigned((n + PIVOTS - 1) / PIVOTS);
        for (ptrdiff_t first = 0; first < n; first += PIVOTS) {
            const int       size  = int(std::min(ptrdiff_t(PIVOTS), n - first));
            const ptrdiff_t items = n * size;
            pivots_kernel<<<1, 256, 0, stream>>>(n, first, size, L->data(), diagonal->data(), inverse->data());
            SFEM_CHECK_LAUNCH(stream);
            SFEM_LAUNCH_ITEMS(
                    panels_kernel, items, stream, n, first, size, L->data(), inverse->data(), columns->data(), rows->data());
            update_kernel<<<dim3(tiles, tiles), TILE * TILE, 0, stream>>>(n, size, columns->data(), rows->data(), L->data());
            SFEM_CHECK_LAUNCH(stream);
            SFEM_LAUNCH_ITEMS(
                    finish_kernel, items, stream, n, first, size, inverse->data(), columns->data(), rows->data(), L->data());
        }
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
        // `part` and `f` are not of the pool.
        SFEM_CUDA_CHECK(cudaStreamSynchronize(stream));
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
