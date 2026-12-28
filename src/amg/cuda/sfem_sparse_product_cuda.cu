#include "sfem_sparse_product_cuda.cuh"

#include "sfem_amg_cuda.hpp"
#include "sfem_amg_steps.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sfem {

    namespace {

        using Sum = unsigned long long;  // of atomicAdd: a signed one in two's complement

        DevicePattern pattern(const AMGMatrix &A) { return {A.row_ptr->data(), A.col_idx->data()}; }

        // The left factor of a product: the block of an entry is that of the entry itself, or the transposed one
        // of entry[k].
        struct Left {
            DevicePattern  rows;
            const float   *values;
            const count_t *entry;
        };

        // The right factor or the product: the values of row i begin at the block first[i], which is not
        // rowptr[i] where they are there for some rows only.
        struct Right {
            DevicePattern  rows;
            const count_t *first;
            const float   *values;
        };
        struct Product {
            DevicePattern  rows;
            const count_t *first;
            float         *values;
        };

        Left  left(const AMGMatrix &A) { return {pattern(A), A.values->data(), nullptr}; }
        Right right(const AMGMatrix &B) { return {pattern(B), B.row_ptr->data(), B.values->data()}; }

        // The largest entry of each row whose values are there.
        __global__ void largest_entry_kernel(const ptrdiff_t n, const Right B, float *const largest) {
            SFEM_THREAD_ITEM(i, n);
            float         m     = 0;
            const count_t count = min(B.rows.rowptr[i + 1] - B.rows.rowptr[i], B.first[i + 1] - B.first[i]);
            for (count_t k = 0; k < count; ++k) m = fmaxf(m, fabsf(B.values[B.first[i] + k]));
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
        template <bool TRANSPOSED>
        __global__ void scalar_values_kernel(const idx_t *const rows,
                                             const Left         A,
                                             const Right        B,
                                             const float *const b_largest,
                                             const Product      C) {
            extern __shared__ Sum sums[];
            __shared__ Sum        largest;
            const int             lane  = threadIdx.x;
            const idx_t           row   = rows[blockIdx.x];
            const count_t         begin = A.rows.rowptr[row], end = A.rows.rowptr[row + 1];
            const int             count = C.rows.rowptr[row + 1] - C.rows.rowptr[row];
            int *const            cols  = (int *)&sums[count];
            for (int s = lane; s < count; s += blockDim.x) {
                sums[s] = 0;
                cols[s] = C.rows.colidx[C.rows.rowptr[row] + s];
            }
            if (lane == 0) largest = 0;
            __syncthreads();

            double bound = 0;
            for (count_t k = begin + lane; k < end; k += blockDim.x) {
                bound = fmax(bound, fabs(double(A.values[TRANSPOSED ? A.entry[k] : k])) * double(b_largest[A.rows.colidx[k]]));
            }
            atomicMax(&largest, (Sum)__double_as_longlong(bound));  // ordered as the doubles are, which are not negative
            __syncthreads();
            bound = __longlong_as_double((long long)largest);
            // A sum has at most one term for each entry of A's row.
            const int    exponent = bound > 0 ? ilogb(bound) + 1 + (64 - __clzll((unsigned long long)(end - begin))) : 0;
            const double scale    = ldexp(1., 62 - exponent);
            const double unit     = ldexp(1., exponent - 62);

            for (count_t k = begin + lane; k < end; k += blockDim.x) {
                const double       a       = double(A.values[TRANSPOSED ? A.entry[k] : k]) * scale;
                const idx_t        j       = A.rows.colidx[k];
                const idx_t *const b_cols  = &B.rows.colidx[B.rows.rowptr[j]];
                const float *const b       = &B.values[B.first[j]];
                const int          b_count = B.rows.rowptr[j + 1] - B.rows.rowptr[j];
                int                at      = 0;  // the columns of both ascend
                for (int l = 0; l < b_count; ++l) {
                    at = place_of(cols, at, count, b_cols[l]);
                    atomicAdd(&sums[at], (Sum)llrint(a * double(b[l])));
                }
            }
            __syncthreads();
            for (int s = lane; s < count; s += blockDim.x) C.values[C.first[row] + s] = float(double((long long)sums[s]) * unit);
        }

        constexpr int CHUNK = 128;
        // Of 1, 3 and 6 columns the fastest for blocks of 6 (GH200).
        template <int M>
        constexpr int COLUMNS_PER_LANE = M % 3 == 0 ? 3 : 1;

        // W of the N components of one row of a product of blocks per block of threads. The entries of A's row
        // come one after the other, the lanes share the columns of B's row, L each: no two add to the same sum.
        template <int N, int K, int M, bool TRANSPOSED, int W>
        __global__ void block_values_kernel(const idx_t *const rows, const Left A, const Right B, const Product C) {
            extern __shared__ double block_sums[];
            __shared__ count_t       b_begin[CHUNK], b_first[CHUNK];
            __shared__ int           b_count[CHUNK];
            const int                lane  = threadIdx.x;
            const idx_t              row   = rows[blockIdx.x / (N / W)];
            const int                first = blockIdx.x % (N / W) * W;  // component
            constexpr int            L     = COLUMNS_PER_LANE<M>;
            const count_t            end   = A.rows.rowptr[row + 1];
            const int                count = C.rows.rowptr[row + 1] - C.rows.rowptr[row];
            int *const               cols  = (int *)&block_sums[count * W * M];
            for (int s = lane; s < count * W * M; s += blockDim.x) block_sums[s] = 0;
            for (int s = lane; s < count; s += blockDim.x) cols[s] = C.rows.colidx[C.rows.rowptr[row] + s];
            __syncthreads();

            for (count_t chunk = A.rows.rowptr[row]; chunk < end; chunk += CHUNK) {
                // Where the rows of B begin and end, for all entries of the chunk at once: read one by one each
                // step would wait for them.
                const int n = min(int(end - chunk), CHUNK);
                for (int s = lane; s < n; s += blockDim.x) {
                    const idx_t j = A.rows.colidx[chunk + s];
                    b_begin[s]    = B.rows.rowptr[j];
                    b_count[s]    = B.rows.rowptr[j + 1] - b_begin[s];
                    b_first[s]    = B.first[j];
                }
                __syncthreads();
                for (int e = 0; e < n; ++e) {
                    const int items = b_count[e] * (M / L);
                    if (lane < items) {
                        const idx_t *const b_cols   = &B.rows.colidx[b_begin[e]];
                        const float *const b_blocks = &B.values[ptrdiff_t(b_first[e]) * K * M];
                        const float *const a_block  = &A.values[ptrdiff_t(TRANSPOSED ? A.entry[chunk + e] : chunk + e) * N * K];
                        float              a[W][K];
#pragma unroll
                        for (int r = 0; r < W; ++r)
#pragma unroll
                            for (int q = 0; q < K; ++q) a[r][q] = a_block[TRANSPOSED ? q * N + first + r : (first + r) * K + q];
                        int at = 0;
                        for (int s = lane; s < items; s += blockDim.x) {
                            const int          l       = s / (M / L);
                            const int          m       = s % (M / L) * L;
                            const float *const b_block = &b_blocks[l * K * M + m];
                            at                         = place_of(cols, at, count, b_cols[l]);
                            float bv[K][L];
#pragma unroll
                            for (int q = 0; q < K; ++q)
#pragma unroll
                                for (int c = 0; c < L; ++c) bv[q][c] = b_block[q * M + c];
#pragma unroll
                            for (int r = 0; r < W; ++r) {
#pragma unroll
                                for (int c = 0; c < L; ++c) {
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
                C.values[((ptrdiff_t(C.first[row]) + c) * N + first + r) * M + m] = float(block_sums[s]);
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

        // The values of C = A B, its pattern known, in the first `n` rows of `list`.
        template <int N, int K, int M, bool TRANSPOSED>
        bool fill_values(const std::shared_ptr<DeviceWork> &work,
                         RowLists                          &rows,
                         const SharedBuffer<idx_t>         &list,
                         const ptrdiff_t                    n,
                         const Left                        &A,
                         const Right                       &B,
                         const ptrdiff_t                    b_rows,
                         const ptrdiff_t                    b_entries,
                         const Product                     &C) {
            const cudaStream_t s      = work->stream();
            const auto         limits = widths(1, M);
            if constexpr (N * K * M == 1) {
                const auto     largest = work->buffer<float>(b_rows);
                constexpr auto kernel  = scalar_values_kernel<TRANSPOSED>;
                SFEM_LAUNCH_ITEMS(largest_entry_kernel, b_rows, s, b_rows, B, largest->data());
                return rows.by_width(
                        C.rows.rowptr, limits, list, n, [&](const idx_t *const some, const ptrdiff_t count, const size_t c) {
                            const size_t bytes = values_shared(limits[c], 1, 1);
                            allow_shared(kernel, bytes);
                            kernel<<<count, limits[c] <= 64 ? 32 : (limits[c] <= 512 ? 128 : 256), bytes, s>>>(
                                    some, A, B, largest->data(), C);
                            SFEM_CHECK_LAUNCH(s);
                        });
            } else {
                // A lane for each column of an average row of B.
                const double columns = double(b_entries) * (M / COLUMNS_PER_LANE<M>) / double(std::max(ptrdiff_t(1), b_rows));
                int          lanes   = 32;
                while (lanes < 1024 && lanes < columns) lanes *= 2;
                const size_t most = shared_memory();
                return rows.by_width(
                        C.rows.rowptr, limits, list, n, [&](const idx_t *const some, const ptrdiff_t count, const size_t c) {
                            // B is read once for the components taken together: as many as fit.
                            const auto launch = [&](auto kernel, const int W) {
                                const size_t bytes = values_shared(limits[c], W, M);
                                allow_shared(kernel, bytes);
                                kernel<<<count *(N / W), allowed_lanes(kernel, lanes), bytes, s>>>(some, A, B, C);
                                SFEM_CHECK_LAUNCH(s);
                            };
                            if (values_shared(limits[c], N, M) <= most) {
                                launch(block_values_kernel<N, K, M, TRANSPOSED, N>, N);
                            } else if (N == 6 && values_shared(limits[c], N / 2, M) <= most) {
                                launch(block_values_kernel<N, K, M, TRANSPOSED, (N == 6 ? N / 2 : N)>, N / 2);
                            } else {
                                launch(block_values_kernel<N, K, M, TRANSPOSED, 1>, 1);
                            }
                        });
            }
        }

        // counts[i]: the entries of row i of the product where one of the rows [begin, end) of R has the row i,
        // else as it is.
        __global__ void window_counts_kernel(const ptrdiff_t      begin,
                                             const ptrdiff_t      end,
                                             const DevicePattern  R,
                                             const count_t *const rowptr,
                                             count_t *const       counts) {
            SFEM_THREAD_ITEM(c, end - begin);
            for (count_t k = R.rowptr[begin + c]; k < R.rowptr[begin + c + 1]; ++k) {
                const idx_t i = R.colidx[k];
                counts[i]     = rowptr[i + 1] - rowptr[i];
            }
        }

        // P^T A P for blocks of N x N and N x M.
        template <int N, int M>
        std::shared_ptr<AMGMatrix> galerkin_product(const std::shared_ptr<DeviceWork> &work,
                                                    const AMGMatrix                   &A,
                                                    const AMGMatrix                   &P,
                                                    const AMGTranspose                &R,
                                                    const size_t                       window,
                                                    DeviceGhostRows *const             ghosts) {
            const auto            all_ranks = [ghosts](const bool ok) { return ghosts ? ghosts->all_ranks(ok) : ok; };
            const Keep            keep      = ghosts ? Keep::WORK : Keep::RESULT;
            const cudaStream_t    s = work->stream();
            const ptrdiff_t       n = ptrdiff_t(A.row_ptr->size()) - 1, nc = ptrdiff_t(R.row_ptr->size()) - 1;
            const DevicePattern   r{R.row_ptr->data(), R.row->data()};
            SharedBuffer<count_t> ap_rowptr, rowptr;
            SharedBuffer<idx_t>   ap_colidx, colidx;
            if (!all_ranks(d_product_pattern(work, n, pattern(A), pattern(P), Keep::WORK, ap_rowptr, ap_colidx))) return nullptr;
            const ptrdiff_t ap_rows = ghosts ? ghosts->local() : n;
            if (ghosts) {
                ap_rowptr = ghosts->with_ghosts(ap_rowptr, Keep::WORK);
                ap_colidx = ghosts->with_ghosts(ap_colidx, 1, Keep::WORK);
            }
            const DevicePattern ap{ap_rowptr->data(), ap_colidx->data()};
            if (!all_ranks(d_product_pattern(work, nc, r, ap, keep, rowptr, colidx))) return nullptr;
            const auto    values = d_buffer<float>(work, keep, ptrdiff_t(colidx->size()) * M * M);
            const Product C{{rowptr->data(), colidx->data()}, rowptr->data(), values->data()};

            const ptrdiff_t entries = ap_colidx->size();
            const ptrdiff_t     windows = ghosts ? 1 : product_windows(size_t(entries) * N * M * sizeof(float), window, nc);
            RowLists        fine(work, n), coarse(work, nc);
            SharedBuffer<float> ap_values;
            for (ptrdiff_t w = 0; w < windows; ++w) {
                const ptrdiff_t begin = nc * w / windows, end = nc * (w + 1) / windows;
                auto            first = ap_rowptr;
                auto            list  = fine.all();
                ptrdiff_t       count = n, stored = entries;
                if (windows > 1) {
                    const auto counts = work->buffer<count_t>(n);
                    SFEM_CUDA_CHECK(cudaMemsetAsync(counts->data(), 0, n * sizeof(count_t), s));
                    SFEM_LAUNCH_ITEMS(window_counts_kernel, end - begin, s, begin, end, r, ap_rowptr->data(), counts->data());
                    first           = work->buffer<count_t>(n + 1);
                    stored          = d_row_pointers(work, n, counts->data(), first);
                    const auto some = fine.list();
                    count           = fine.pick(n, list, some, RowsWiderThan<true>{first->data(), 0});
                    list            = some;
                }
                if (!ap_values || ptrdiff_t(ap_values->size()) < stored * N * M) {
                    ap_values = nullptr;
                    // The next windows need about as much.
                    ap_values = work->buffer<float>((windows > 1 ? stored + stored / 16 : stored) * N * M);
                }
                if (!all_ranks(fill_values<N, N, M, false>(work,
                                                           fine,
                                                           list,
                                                           count,
                                                           left(A),
                                                           right(P),
                                                           ptrdiff_t(P.row_ptr->size()) - 1,
                                                           P.col_idx->size(),
                                                           {ap, first->data(), ap_values->data()}))) {
                    return nullptr;
                }
                if (ghosts) ghosts->gather(ap_values->data(), N * M);
                const auto rows = coarse.list();
                d_iota(work, end - begin, rows->data(), idx_t(begin));
                if (!all_ranks(fill_values<M, N, M, true>(work,
                                                          coarse,
                                                          rows,
                                                          end - begin,
                                                          {r, P.values->data(), R.entry->data()},
                                                          {ap, first->data(), ap_values->data()},
                                                          ap_rows,
                                                          entries,
                                                          C))) {
                    return nullptr;
                }
            }
            return d_amg_matrix(nc, P.block_cols_, M, M, rowptr, colidx, values);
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

        // The columns from `first` on as 0, 1 ... `count` - 1, the others as `count`.
        __global__ void shift_columns_kernel(const ptrdiff_t    n,
                                             const idx_t *const colidx,
                                             const ptrdiff_t    first,
                                             const ptrdiff_t    count,
                                             idx_t *const       shifted) {
            SFEM_THREAD_ITEM(k, n);
            const ptrdiff_t c = colidx[k] - first;
            shifted[k]        = idx_t(c >= 0 && c < count ? c : count);
        }

        __global__ void gather_kernel(const ptrdiff_t n, const count_t *const source, const idx_t *const from, idx_t *const to) {
            SFEM_THREAD_ITEM(i, n);
            to[i] = from[source[i]];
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
        RowLists   rows(work, n);
        const auto fill = [&](const auto values_of) {
            return values_of(work,
                             rows,
                             rows.all(),
                             n,
                             left(A),
                             right(B),
                             ptrdiff_t(B.row_ptr->size()) - 1,
                             B.col_idx->size(),
                             Product{pattern(*C), rowptr->data(), values->data()});
        };
        bool done = false;
        switch (N * 100 + K * 10 + M) {
            case 111:
                done = fill(fill_values<1, 1, 1, false>);
                break;
            case 223:
                done = fill(fill_values<2, 2, 3, false>);
                break;
            case 333:
                done = fill(fill_values<3, 3, 3, false>);
                break;
            case 336:
                done = fill(fill_values<3, 3, 6, false>);
                break;
            case 666:
                done = fill(fill_values<6, 6, 6, false>);
                break;
            default:
                SFEM_ERROR("d_product: no kernel for blocks of %d x %d and %d x %d\n", N, K, K, M);
        }
        return done ? C : nullptr;
    }

    AMGTranspose d_transposed(const std::shared_ptr<DeviceWork> &work,
                              const AMGMatrix                   &P,
                              const ptrdiff_t                    first,
                              const ptrdiff_t                    nc) {
        SFEM_TRACE_SCOPE("amg::d_transposed");
        const cudaStream_t s = work->stream();
        const ptrdiff_t    n = ptrdiff_t(P.row_ptr->size()) - 1, nnz = P.col_idx->size();
        auto               column = P.col_idx;
        if (first != 0 || nc != P.block_cols_) {
            column = work->buffer<idx_t>(nnz);
            SFEM_LAUNCH_ITEMS(shift_columns_kernel, nnz, s, nnz, P.col_idx->data(), first, nc, column->data());
        }
        const auto         row_of = work->buffer<idx_t>(nnz), sorted = work->buffer<idx_t>(nnz);
        const auto         entry = work->buffer<count_t>(nnz);
        AMGTranspose       ret{smesh::create_device_buffer<count_t>(nc + 1),
                               smesh::create_device_buffer<idx_t>(nnz),
                               smesh::create_device_buffer<count_t>(nnz)};
        SFEM_LAUNCH_ITEMS(entry_rows_kernel, n, s, n, P.row_ptr->data(), row_of->data(), entry->data());
        // Stable: within a column the entries, and so the rows, ascend.
        d_sort_pairs(work, nnz, nc, column->data(), sorted->data(), entry->data(), ret.entry->data());
        d_first_of(work, nc, nnz, sorted->data(), ret.row_ptr->data());
        SFEM_LAUNCH_ITEMS(gather_kernel, nnz, s, nnz, ret.entry->data(), row_of->data(), ret.row->data());
        return ret;
    }

    std::shared_ptr<AMGMatrix> d_galerkin_product(const std::shared_ptr<DeviceWork> &work,
                                                  const AMGMatrix                   &A,
                                                  const AMGMatrix                   &P,
                                                  const AMGTranspose                &R,
                                                  const size_t                       window,
                                                  DeviceGhostRows *const             ghosts) {
        SFEM_TRACE_SCOPE("amg::d_galerkin_product");
        switch (P.row_block_size() * 10 + P.col_block_size()) {
            case 11:
                return galerkin_product<1, 1>(work, A, P, R, window, ghosts);
            case 23:
                return galerkin_product<2, 3>(work, A, P, R, window, ghosts);
            case 33:
                return galerkin_product<3, 3>(work, A, P, R, window, ghosts);
            case 36:
                return galerkin_product<3, 6>(work, A, P, R, window, ghosts);
            case 66:
                return galerkin_product<6, 6>(work, A, P, R, window, ghosts);
            default:
                SFEM_ERROR("d_galerkin_product: no kernel for a prolongation of blocks of %d x %d\n",
                           P.row_block_size(),
                           P.col_block_size());
        }
        return nullptr;
    }

}  // namespace sfem
