#include "sfem_sparse_product_cuda.cuh"

#include "sfem_amg_cuda.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sfem {

    namespace {

        using Sum = unsigned long long;  // of atomicAdd: a signed one in two's complement

        DevicePattern pattern(const AMGMatrix &A) { return {A.row_ptr->data(), A.col_idx->data()}; }

        // The largest entry of each row.
        __global__ void largest_entry_kernel(const ptrdiff_t      n,
                                             const count_t *const rowptr,
                                             const float *const   values,
                                             float *const         largest) {
            SFEM_THREAD_ITEM(i, n);
            float m = 0;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) m = fmaxf(m, fabsf(values[k]));
            largest[i] = m;
        }

        // The place of column c among the `count` ascending ones, from `at` on.
        __device__ int place_of(const int *const cols, int at, const int count, const int c) {
            int hi = count;
            while (at < hi) {
                const int mid = (at + hi) / 2;
                if (cols[mid] < c) {
                    at = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return at;
        }

        // One row of a scalar product per block, its lanes taking turns at the entries of A's row. The products
        // are summed as integers, in units of 2^-62 of a bound of the sums: each is rounded to about 2^-50 of
        // the largest, and the sums are the same in whatever order the lanes add.
        __global__ void scalar_values_kernel(const idx_t *const   rows,
                                             const DevicePattern  A,
                                             const float *const   a_values,
                                             const DevicePattern  B,
                                             const float *const   b_values,
                                             const float *const   b_largest,
                                             const count_t *const rowptr,
                                             const idx_t *const   colidx,
                                             float *const         values) {
            extern __shared__ Sum sums[];
            __shared__ Sum        largest;
            const int             lane  = threadIdx.x;
            const idx_t           row   = rows[blockIdx.x];
            const count_t         begin = A.rowptr[row], end = A.rowptr[row + 1];
            const int             count = rowptr[row + 1] - rowptr[row];
            int *const            cols  = (int *)&sums[count];
            for (int s = lane; s < count; s += blockDim.x) {
                sums[s] = 0;
                cols[s] = colidx[rowptr[row] + s];
            }
            if (lane == 0) largest = 0;
            __syncthreads();

            double bound = 0;
            for (count_t k = begin + lane; k < end; k += blockDim.x) {
                bound = fmax(bound, fabs(double(a_values[k])) * double(b_largest[A.colidx[k]]));
            }
            atomicMax(&largest, (Sum)__double_as_longlong(bound));  // ordered as the doubles are, which are not negative
            __syncthreads();
            bound = __longlong_as_double((long long)largest);
            // A sum has at most one term for each entry of A's row.
            const int    exponent = bound > 0 ? ilogb(bound) + 1 + (64 - __clzll((unsigned long long)(end - begin))) : 0;
            const double scale    = ldexp(1., 62 - exponent);
            const double unit     = ldexp(1., exponent - 62);

            for (count_t k = begin + lane; k < end; k += blockDim.x) {
                const double  a     = double(a_values[k]) * scale;
                const idx_t   j     = A.colidx[k];
                const count_t b_end = B.rowptr[j + 1];
                int           at    = 0;  // the columns of both ascend
                for (count_t l = B.rowptr[j]; l < b_end; ++l) {
                    at = place_of(cols, at, count, B.colidx[l]);
                    atomicAdd(&sums[at], (Sum)llrint(a * double(b_values[l])));
                }
            }
            __syncthreads();
            for (int s = lane; s < count; s += blockDim.x) values[rowptr[row] + s] = float(double((long long)sums[s]) * unit);
        }

        constexpr int CHUNK = 128;
        // Of 1, 3 and 6 columns the fastest for blocks of 6 (GH200).
        template <int M>
        constexpr int COLUMNS_PER_LANE = M % 3 == 0 ? 3 : 1;

        // W of the N components of one row of a product of blocks per block of threads. The entries of A's row
        // come one after the other, the lanes share the columns of B's row, C each: no two add to the same sum.
        template <int N, int K, int M, int W>
        __global__ void block_values_kernel(const idx_t *const   rows,
                                            const DevicePattern  A,
                                            const float *const   a_values,
                                            const DevicePattern  B,
                                            const float *const   b_values,
                                            const count_t *const rowptr,
                                            const idx_t *const   colidx,
                                            float *const         values) {
            extern __shared__ double block_sums[];
            __shared__ count_t       b_begin[CHUNK], b_end[CHUNK];
            const int                lane  = threadIdx.x;
            const idx_t              row   = rows[blockIdx.x / (N / W)];
            const int                first = blockIdx.x % (N / W) * W;  // component
            constexpr int            C     = COLUMNS_PER_LANE<M>;
            const count_t            end   = A.rowptr[row + 1];
            const int                count = rowptr[row + 1] - rowptr[row];
            int *const               cols  = (int *)&block_sums[count * W * M];
            for (int s = lane; s < count * W * M; s += blockDim.x) block_sums[s] = 0;
            for (int s = lane; s < count; s += blockDim.x) cols[s] = colidx[rowptr[row] + s];
            __syncthreads();

            for (count_t chunk = A.rowptr[row]; chunk < end; chunk += CHUNK) {
                // Where the rows of B begin and end, for all entries of the chunk at once: read one by one each
                // step would wait for them.
                const int n = min(int(end - chunk), CHUNK);
                for (int s = lane; s < n; s += blockDim.x) {
                    const idx_t j = A.colidx[chunk + s];
                    b_begin[s]    = B.rowptr[j];
                    b_end[s]      = B.rowptr[j + 1];
                }
                __syncthreads();
                for (int e = 0; e < n; ++e) {
                    const ptrdiff_t b     = b_begin[e];
                    const int       items = (b_end[e] - int(b)) * (M / C);
                    if (lane < items) {
                        const ptrdiff_t k = chunk + e;
                        float           a[W][K];
#pragma unroll
                        for (int r = 0; r < W; ++r)
#pragma unroll
                            for (int q = 0; q < K; ++q) a[r][q] = a_values[((k * N) + first + r) * K + q];
                        int at = 0;
                        for (int s = lane; s < items; s += blockDim.x) {
                            const ptrdiff_t    l       = b + s / (M / C);
                            const int          m       = s % (M / C) * C;
                            const float *const b_block = &b_values[l * K * M + m];
                            at                         = place_of(cols, at, count, B.colidx[l]);
                            float bv[K][C];
#pragma unroll
                            for (int q = 0; q < K; ++q)
#pragma unroll
                                for (int c = 0; c < C; ++c) bv[q][c] = b_block[q * M + c];
#pragma unroll
                            for (int r = 0; r < W; ++r) {
#pragma unroll
                                for (int c = 0; c < C; ++c) {
                                    double sum = 0;
#pragma unroll
                                    for (int q = 0; q < K; ++q) sum += double(a[r][q]) * bv[q][c];
                                    block_sums[(at * W + r) * M + m + c] += sum;
                                }
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            for (int s = lane; s < count * W * M; s += blockDim.x) {
                const int c = s / (W * M), r = s / M % W, m = s % M;
                values[((ptrdiff_t(rowptr[row]) + c) * N + first + r) * M + m] = float(block_sums[s]);
            }
        }

        constexpr size_t values_shared(const ptrdiff_t count, const int W, const int M) {
            return size_t(count) * (W * M * sizeof(double) + sizeof(int));
        }

        // The widths up to which rows are taken together, as many as fit with W components at a time.
        std::vector<count_t> widths(const int W, const int M) {
            std::vector<count_t> ret;
            const size_t         most = shared_memory();
            for (count_t width = 16; values_shared(width, W, M) <= most; width *= 2) {
                ret.push_back(width);
                if (values_shared(width / 2 * 3, W, M) <= most) ret.push_back(width / 2 * 3);
            }
            return ret;
        }

        template <int N, int K, int M>
        bool fill_values(const std::shared_ptr<DeviceWork> &work, const AMGMatrix &A, const AMGMatrix &B, const AMGMatrix &C) {
            const cudaStream_t s      = work->stream();
            const ptrdiff_t    b_rows = ptrdiff_t(B.row_ptr->size()) - 1;
            const auto         limits = widths(1, M);
            RowLists           rows(work, ptrdiff_t(C.row_ptr->size()) - 1);
            if constexpr (N * K * M == 1) {
                const auto largest = work->buffer<float>(b_rows);
                SFEM_LAUNCH_ITEMS(largest_entry_kernel, b_rows, s, b_rows, B.row_ptr->data(), B.values->data(), largest->data());
                return rows.by_width(C.row_ptr->data(), limits, [&](const idx_t *const list, const ptrdiff_t n, const size_t c) {
                    const size_t bytes = values_shared(limits[c], 1, 1);
                    allow_shared(scalar_values_kernel, bytes);
                    scalar_values_kernel<<<n, limits[c] <= 64 ? 32 : (limits[c] <= 512 ? 128 : 256), bytes, s>>>(
                            list,
                            pattern(A),
                            A.values->data(),
                            pattern(B),
                            B.values->data(),
                            largest->data(),
                            C.row_ptr->data(),
                            C.col_idx->data(),
                            C.values->data());
                    SFEM_CHECK_LAUNCH(s);
                });
            } else {
                // A lane for each column of an average row of B.
                const double columns =
                        double(B.col_idx->size()) * (M / COLUMNS_PER_LANE<M>) / double(std::max(ptrdiff_t(1), b_rows));
                int lanes = 32;
                while (lanes < 1024 && lanes < columns) lanes *= 2;
                const size_t most = shared_memory();
                return rows.by_width(C.row_ptr->data(), limits, [&](const idx_t *const list, const ptrdiff_t n, const size_t c) {
                    // B is read once for the components taken together: as many as fit.
                    const auto launch = [&](auto kernel, const int W) {
                        const size_t bytes = values_shared(limits[c], W, M);
                        allow_shared(kernel, bytes);
                        kernel<<<n *(N / W), allowed_lanes(kernel, lanes), bytes, s>>>(list,
                                                                                       pattern(A),
                                                                                       A.values->data(),
                                                                                       pattern(B),
                                                                                       B.values->data(),
                                                                                       C.row_ptr->data(),
                                                                                       C.col_idx->data(),
                                                                                       C.values->data());
                        SFEM_CHECK_LAUNCH(s);
                    };
                    if (values_shared(limits[c], N, M) <= most) {
                        launch(block_values_kernel<N, K, M, N>, N);
                    } else if (N == 6 && values_shared(limits[c], N / 2, M) <= most) {
                        launch(block_values_kernel<N, K, M, (N == 6 ? N / 2 : N)>, N / 2);
                    } else {
                        launch(block_values_kernel<N, K, M, 1>, 1);
                    }
                });
            }
        }

        __global__ void entry_rows_kernel(const ptrdiff_t      n,
                                          const count_t *const rowptr,
                                          idx_t *const         row_of,
                                          count_t *const       entry) {
            SFEM_THREAD_ITEM(i, n);
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                row_of[k] = idx_t(i);
                entry[k]  = k;
            }
        }

        __global__ void transpose_blocks_kernel(const ptrdiff_t      nnz,
                                                const int            N,
                                                const int            M,
                                                const count_t *const source,
                                                const idx_t *const   row_of,
                                                const float *const   values,
                                                idx_t *const         t_colidx,
                                                float *const         t_values) {
            SFEM_THREAD_ITEM(l, nnz);
            const ptrdiff_t k = source[l];
            t_colidx[l]       = row_of[k];
            for (int m = 0; m < M; ++m) {
                for (int b = 0; b < N; ++b) t_values[(l * M + m) * N + b] = values[(k * N + b) * M + m];
            }
        }

    }  // namespace

    std::shared_ptr<AMGMatrix> d_product(const std::shared_ptr<DeviceWork> &work,
                                         const AMGMatrix                   &A,
                                         const AMGMatrix                   &B,
                                         const Keep                         keep) {
        SFEM_TRACE_SCOPE("amg::d_product");
        const ptrdiff_t       n = ptrdiff_t(A.row_ptr->size()) - 1;
        SharedBuffer<count_t> rowptr;
        SharedBuffer<idx_t>   colidx;
        if (!d_product_pattern(work, n, pattern(A), pattern(B), keep, rowptr, colidx)) return nullptr;
        const int  N = A.row_block_size(), K = A.col_block_size(), M = B.col_block_size();
        const auto values = d_buffer<float>(work, keep, ptrdiff_t(colidx->size()) * N * M);
        auto       C      = d_amg_matrix(n, B.block_cols_, N, M, rowptr, colidx, values);
        bool       done   = false;
        switch (N * 100 + K * 10 + M) {
            case 111:
                done = fill_values<1, 1, 1>(work, A, B, *C);
                break;
            case 222:
                done = fill_values<2, 2, 2>(work, A, B, *C);
                break;
            case 223:
                done = fill_values<2, 2, 3>(work, A, B, *C);
                break;
            case 323:
                done = fill_values<3, 2, 3>(work, A, B, *C);
                break;
            case 333:
                done = fill_values<3, 3, 3>(work, A, B, *C);
                break;
            case 336:
                done = fill_values<3, 3, 6>(work, A, B, *C);
                break;
            case 636:
                done = fill_values<6, 3, 6>(work, A, B, *C);
                break;
            case 666:
                done = fill_values<6, 6, 6>(work, A, B, *C);
                break;
            default:
                SFEM_ERROR("d_product: no kernel for blocks of %d x %d and %d x %d\n", N, K, K, M);
        }
        return done ? C : nullptr;
    }

    std::shared_ptr<AMGMatrix> d_transposed(const std::shared_ptr<DeviceWork> &work, const AMGMatrix &P) {
        SFEM_TRACE_SCOPE("amg::d_transposed");
        const cudaStream_t s = work->stream();
        const ptrdiff_t    n = ptrdiff_t(P.row_ptr->size()) - 1, nc = P.block_cols_, nnz = P.col_idx->size();
        const int          N = P.row_block_size(), M = P.col_block_size();
        const auto         row_of = work->buffer<idx_t>(nnz), sorted = work->buffer<idx_t>(nnz);
        const auto         entry = work->buffer<count_t>(nnz), source = work->buffer<count_t>(nnz);
        SFEM_LAUNCH_ITEMS(entry_rows_kernel, n, s, n, P.row_ptr->data(), row_of->data(), entry->data());
        // Stable: within a column the entries, and so the rows, ascend.
        d_sort_pairs(work, nnz, nc, P.col_idx->data(), sorted->data(), entry->data(), source->data());
        const auto rowptr = smesh::create_device_buffer<count_t>(nc + 1);
        const auto colidx = smesh::create_device_buffer<idx_t>(nnz);
        const auto values = smesh::create_device_buffer<float>(nnz * N * M);
        d_first_of(work, nc, nnz, sorted->data(), rowptr->data());
        SFEM_LAUNCH_ITEMS(transpose_blocks_kernel,
                          nnz,
                          s,
                          nnz,
                          N,
                          M,
                          source->data(),
                          row_of->data(),
                          P.values->data(),
                          colidx->data(),
                          values->data());
        return d_amg_matrix(nc, n, M, N, rowptr, colidx, values);
    }

}  // namespace sfem
