#ifndef SFEM_SPARSE_PATTERN_CUDA_CUH
#define SFEM_SPARSE_PATTERN_CUDA_CUH

#include <memory>
#include <utility>
#include <vector>

#include "sfem_device_work.cuh"

namespace sfem {

    /// Where a result goes: to the work memory, or to memory of its own that outlives it.
    enum class Keep { WORK, RESULT };

    template <typename T>
    SharedBuffer<T> d_buffer(const std::shared_ptr<DeviceWork> &work, const Keep keep, const ptrdiff_t n) {
        return keep == Keep::WORK ? work->buffer<T>(n) : smesh::create_device_buffer<T>(n);
    }

    /// The rows of a sparse matrix on the device.
    struct DevicePattern {
        const count_t *rowptr;
        const idx_t   *colidx;
    };

    /// rowptr (n + 1) of rows with these counts; returns the entries.
    ptrdiff_t d_row_pointers(const std::shared_ptr<DeviceWork> &work,
                             const ptrdiff_t                    n,
                             const count_t *const               counts,
                             const SharedBuffer<count_t>       &rowptr);

    /// Sorts pairs by their keys, from 0 to `largest`, equal ones in their order.
    void d_sort_pairs(const std::shared_ptr<DeviceWork> &work,
                      const ptrdiff_t                    n,
                      const ptrdiff_t                    largest,
                      const idx_t *const                 keys,
                      idx_t *const                       sorted_keys,
                      const idx_t *const                 values,
                      idx_t *const                       sorted_values);

    /// first[key], for key = 0 ... n_keys: the first of the n sorted keys that is not smaller.
    void d_first_of(const std::shared_ptr<DeviceWork> &work,
                    const ptrdiff_t                    n_keys,
                    const ptrdiff_t                    n,
                    const idx_t *const                 sorted,
                    count_t *const                     first);

    /// The rows of A B, A of n rows, their columns ascending. False where a row is too wide for the
    /// device's shared memory.
    bool d_product_pattern(const std::shared_ptr<DeviceWork> &work,
                           const ptrdiff_t                    n,
                           const DevicePattern               &A,
                           const DevicePattern               &B,
                           const Keep                         keep,
                           SharedBuffer<count_t>             &rowptr,
                           SharedBuffer<idx_t>               &colidx);

    /// The place of a row's diagonal entry, -1 for none: the first one, or in columns that ascend.
    static inline __device__ count_t d_diagonal_entry(const ptrdiff_t      row,
                                                      const count_t *const rowptr,
                                                      const idx_t *const   colidx) {
        count_t       lo  = rowptr[row];
        const count_t end = rowptr[row + 1];
        if (lo < end && colidx[lo] == row) return lo;
        count_t hi = end;
        while (lo < hi) {
            const count_t mid = lo + (hi - lo) / 2;
            if (colidx[mid] < row) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo < end && colidx[lo] == row ? lo : -1;
    }

    /// The largest shared memory of a block.
    inline size_t shared_memory() {
        int device = 0, fits = 0, optin = 0;
        SFEM_CUDA_CHECK(cudaGetDevice(&device));
        cudaDeviceGetAttribute(&fits, cudaDevAttrMaxSharedMemoryPerBlock, device);
        cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        return size_t(std::max(fits, optin)) - 2048;  // the kernels' own
    }

    template <class Kernel>
    void allow_shared(Kernel *const kernel, const size_t bytes) {
        if (bytes > 32 * 1024)
            SFEM_CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    }

    /// `lanes`, or as many as the kernel's registers allow in a block.
    template <class Kernel>
    int allowed_lanes(Kernel *const kernel, int lanes) {
        cudaFuncAttributes attributes;
        const int          most = cudaFuncGetAttributes(&attributes, kernel) == cudaSuccess ? attributes.maxThreadsPerBlock : 256;
        while (lanes > most) lanes /= 2;
        return lanes;
    }

    /// first, first + 1, first + 2 ...
    void d_iota(const std::shared_ptr<DeviceWork> &work, const ptrdiff_t n, idx_t *const all, const idx_t first = 0);

    template <bool MORE>
    struct RowsWiderThan {
        const count_t        *rowptr;
        count_t               limit;
        SFEM_HOST_DEVICE bool operator()(const idx_t i) const { return (rowptr[i + 1] - rowptr[i] > limit) == MORE; }
    };

    /// Lists of rows, picked from each other.
    class RowLists {
    public:
        RowLists(const std::shared_ptr<DeviceWork> &work, const ptrdiff_t n) : work_(work), n_(n), count_(work->buffer<int>(1)) {}

        SharedBuffer<idx_t> list() { return work_->buffer<idx_t>(n_); }

        SharedBuffer<idx_t> all() {
            auto ret = list();
            d_iota(work_, n_, ret->data());
            return ret;
        }

        template <class Which>
        ptrdiff_t pick(const ptrdiff_t n, const SharedBuffer<idx_t> &from, const SharedBuffer<idx_t> &to, const Which &which) {
            if (n <= 0) return 0;
            work_->run([&](void *const storage, size_t &bytes) {
                return cub::DeviceSelect::If(
                        storage, bytes, from->data(), to->data(), count_->data(), (int)n, which, work_->stream());
            });
            return work_->read(count_->data());
        }

        /// run(rows, how many, s) for the rows of at most limits[s] entries and more than limits[s - 1], of
        /// all or of the first n of `left`, which it overwrites; false where rows are left over.
        template <class Run>
        bool by_width(const count_t *const rowptr, const std::vector<count_t> &limits, Run &&run) {
            return by_width(rowptr, limits, all(), n_, run);
        }

        template <class Run>
        bool by_width(const count_t *const        rowptr,
                      const std::vector<count_t> &limits,
                      SharedBuffer<idx_t>         left,
                      ptrdiff_t                   n,
                      Run                       &&run) {
            auto other  = list();
            auto chosen = list();
            for (size_t s = 0; s < limits.size() && n > 0; ++s) {
                const ptrdiff_t wider = pick(n, left, other, RowsWiderThan<true>{rowptr, limits[s]});
                if (wider == 0) {
                    run(left->data(), n, s);
                } else if (wider < n) {
                    const ptrdiff_t chosen_n = pick(n, left, chosen, RowsWiderThan<false>{rowptr, limits[s]});
                    run(chosen->data(), chosen_n, s);
                }
                std::swap(left, other);
                n = wider;
            }
            return n == 0;
        }

    private:
        std::shared_ptr<DeviceWork> work_;
        ptrdiff_t                   n_;
        SharedBuffer<int>           count_;
    };

}  // namespace sfem

#endif  // SFEM_SPARSE_PATTERN_CUDA_CUH
