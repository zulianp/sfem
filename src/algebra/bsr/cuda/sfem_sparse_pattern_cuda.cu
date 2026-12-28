#include "sfem_sparse_pattern_cuda.cuh"

#include "sfem_execution_context.hpp"

namespace sfem {

    namespace {

        __global__ void iota_kernel(const ptrdiff_t n, idx_t *const all, const idx_t first) {
            SFEM_THREAD_ITEM(i, n);
            all[i] = first + idx_t(i);
        }

        __global__ void zero_first_kernel(count_t *const rowptr) {
            if (threadIdx.x == 0) rowptr[0] = 0;
        }

        __global__ void first_of_column_kernel(const ptrdiff_t    n,
                                               const count_t      nnz,
                                               const idx_t *const sorted,
                                               count_t *const     first) {
            SFEM_THREAD_ITEM(c, n);
            count_t lo = 0, hi = nnz;
            while (lo < hi) {
                const count_t mid = lo + (hi - lo) / 2;
                if (sorted[mid] < c) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            first[c] = lo;
        }

        int bits_of(const ptrdiff_t largest) {
            int bits = 1;
            while ((ptrdiff_t(1) << bits) <= largest) ++bits;
            return bits;
        }

        // How many of a table's places a row may take: past that it goes to a larger table.
        SFEM_HOST_DEVICE constexpr int limit_of(const int capacity) { return capacity / 4 * 3; }

        // One row of the product per block, its columns gathered in a hash table (linear probing) in shared
        // memory by lanes that take turns at the entries of A's row. Without COLUMNS counts[row], -1 where the
        // table is too small; with them the columns, ascending.
        template <bool COLUMNS>
        __global__ void columns_kernel(const idx_t *const   rows,
                                       const int            capacity,
                                       const DevicePattern  A,
                                       const DevicePattern  B,
                                       count_t *const       counts,
                                       const count_t *const rowptr,
                                       idx_t *const         colidx) {
            extern __shared__ int table[];
            __shared__ int        used_, listed;
            volatile int *const   used  = &used_;
            const int             lane  = threadIdx.x;
            const int             limit = limit_of(capacity);
            const idx_t           row   = rows[blockIdx.x];
            for (int s = lane; s < capacity; s += blockDim.x) table[s] = -1;
            if (lane == 0) {
                used_  = 0;
                listed = 0;
            }
            __syncthreads();

            for (count_t k = A.rowptr[row] + lane; k < A.rowptr[row + 1] && *used <= limit; k += blockDim.x) {
                const idx_t   j   = A.colidx[k];
                const count_t end = B.rowptr[j + 1];
                for (count_t l = B.rowptr[j]; l < end && *used <= limit; ++l) {
                    const int c  = B.colidx[l];
                    int       at = int((unsigned(c) * 2654435761u) >> 7) & (capacity - 1);
                    while (true) {
                        int found = ((volatile int *)table)[at];
                        if (found == -1) {
                            found = atomicCAS(&table[at], -1, c);
                            if (found == -1) {
                                atomicAdd(&used_, 1);
                                break;
                            }
                        }
                        if (found == c) break;
                        at = (at + 1) & (capacity - 1);
                    }
                }
            }
            __syncthreads();

            if constexpr (!COLUMNS) {
                if (lane == 0) counts[row] = used_ <= limit ? used_ : -1;
            } else {
                int *const list = table + capacity;
                for (int s = lane; s < capacity; s += blockDim.x) {
                    if (table[s] != -1) list[atomicAdd(&listed, 1)] = table[s];
                }
                __syncthreads();
                const int    n   = listed;
                idx_t *const out = &colidx[rowptr[row]];
                for (int s = lane; s < n; s += blockDim.x) {
                    const int c    = list[s];
                    int       rank = 0;
                    for (int o = 0; o < n; ++o) rank += list[o] < c;
                    out[rank] = c;
                }
            }
        }

        struct Overflown {
            const count_t        *counts;
            SFEM_HOST_DEVICE bool operator()(const idx_t i) const { return counts[i] < 0; }
        };

        struct Table {
            int capacity;
            int lanes;
        };
        constexpr Table TABLES[] = {{256, 32}, {2048, 128}, {8192, 256}, {32768, 256}};

    }  // namespace

    void d_iota(const std::shared_ptr<DeviceWork> &work, const ptrdiff_t n, idx_t *const all, const idx_t first) {
        SFEM_LAUNCH_ITEMS(iota_kernel, n, work->stream(), n, all, first);
    }

    void d_sort_pairs(const std::shared_ptr<DeviceWork> &work,
                      const ptrdiff_t                    n,
                      const ptrdiff_t                    largest,
                      const idx_t *const                 keys,
                      idx_t *const                       sorted_keys,
                      const idx_t *const                 values,
                      idx_t *const                       sorted_values) {
        if (n <= 0) return;
        work->run([&](void *const storage, size_t &bytes) {
            return cub::DeviceRadixSort::SortPairs(
                    storage, bytes, keys, sorted_keys, values, sorted_values, (int)n, 0, bits_of(largest), work->stream());
        });
        SFEM_CHECK_LAUNCH(work->stream());
    }

    void d_first_of(const std::shared_ptr<DeviceWork> &work,
                    const ptrdiff_t                    n_keys,
                    const ptrdiff_t                    n,
                    const idx_t *const                 sorted,
                    count_t *const                     first) {
        SFEM_LAUNCH_ITEMS(first_of_column_kernel, n_keys + 1, work->stream(), n_keys + 1, count_t(n), sorted, first);
    }

    ptrdiff_t d_row_pointers(const std::shared_ptr<DeviceWork> &work,
                             const ptrdiff_t                    n,
                             const count_t *const               counts,
                             const SharedBuffer<count_t>       &rowptr) {
        const cudaStream_t s = work->stream();
        zero_first_kernel<<<1, 1, 0, s>>>(rowptr->data());
        SFEM_CHECK_LAUNCH(s);
        if (n <= 0) return 0;
        work->run([&](void *const storage, size_t &bytes) {
            return cub::DeviceScan::InclusiveSum(storage, bytes, counts, rowptr->data() + 1, (int)n, s);
        });
        return work->read(&rowptr->data()[n]);
    }

    bool d_product_pattern(const std::shared_ptr<DeviceWork> &work,
                           const ptrdiff_t                    n,
                           const DevicePattern               &A,
                           const DevicePattern               &B,
                           const Keep                         keep,
                           SharedBuffer<count_t>             &rowptr,
                           SharedBuffer<idx_t>               &colidx) {
        const cudaStream_t s      = work->stream();
        const size_t       most   = shared_memory();
        const auto         counts = work->buffer<count_t>(n);
        RowLists           rows(work, n);

        // Every row with the smallest table, then those it was too small for with the next.
        {
            auto      left = rows.all(), next = rows.list();
            ptrdiff_t n_left = n;
            for (const Table t : TABLES) {
                const size_t bytes = size_t(t.capacity) * sizeof(int);
                if (n_left == 0 || bytes > most) break;
                allow_shared(columns_kernel<false>, bytes);
                columns_kernel<false>
                        <<<n_left, t.lanes, bytes, s>>>(left->data(), t.capacity, A, B, counts->data(), nullptr, nullptr);
                SFEM_CHECK_LAUNCH(s);
                n_left = rows.pick(n_left, left, next, Overflown{counts->data()});
                std::swap(left, next);
            }
            if (n_left > 0) return false;
        }

        rowptr              = d_buffer<count_t>(work, keep, n + 1);
        const ptrdiff_t nnz = d_row_pointers(work, n, counts->data(), rowptr);
        colidx              = d_buffer<idx_t>(work, keep, nnz);
        {
            std::vector<count_t> limits;
            for (const Table t : TABLES) {
                if (size_t(t.capacity + limit_of(t.capacity)) * sizeof(int) <= most) limits.push_back(limit_of(t.capacity));
            }
            const bool done =
                    rows.by_width(rowptr->data(), limits, [&](const idx_t *const list, const ptrdiff_t n_list, const size_t c) {
                        const Table  t     = TABLES[c];
                        const size_t bytes = size_t(t.capacity + limit_of(t.capacity)) * sizeof(int);
                        allow_shared(columns_kernel<true>, bytes);
                        columns_kernel<true>
                                <<<n_list, t.lanes, bytes, s>>>(list, t.capacity, A, B, nullptr, rowptr->data(), colidx->data());
                        SFEM_CHECK_LAUNCH(s);
                    });
            if (!done) return false;
        }

        return true;
    }

}  // namespace sfem
