#ifndef SFEM_AMG_HALO_CUDA_CUH
#define SFEM_AMG_HALO_CUDA_CUH

#include <memory>
#include <vector>

#include "sfem_amg_halo.hpp"
#include "sfem_smoothed_aggregation.hpp"
#include "sfem_sparse_pattern_cuda.cuh"

namespace sfem {

    /// The memory of messages, kept from one to the next. Not of the work memory's pool: what a pool allocates cannot be
    /// shared with the ranks beside this one, as MPI does with a long message.
    struct DeviceMessages {
        SharedBuffer<uint8_t> out, in, lengths;
    };

    /// AMGHalo's rows of sparse matrices on the device. Coarse columns have their numbers over all ranks here, which mean
    /// the same to the sender and to the receiver, and ascend for both. Every function is collective.
    class DeviceGhostRows {
    public:
        DeviceGhostRows(const std::shared_ptr<DeviceWork> &work, const std::shared_ptr<AMGHalo> &halo, DeviceMessages &messages);

        ptrdiff_t local() const { return halo_->local(); }

        /// The row pointer of the owned nodes' rows and, behind them, the ghosts'. The functions below are for the rows
        /// of the last one.
        SharedBuffer<count_t> with_ghosts(const SharedBuffer<count_t> &rowptr, const Keep keep);

        /// `entries` of `data` for each place of the ghosts' rows, from their owners.
        template <typename T>
        void gather(T *const data, const int entries);

        /// A copy of the owned rows' with the ghosts' behind it.
        template <typename T>
        SharedBuffer<T> with_ghosts(const SharedBuffer<T> &owned, const int entries, const Keep keep) {
            auto         ret   = d_buffer<T>(work_, keep, entries_ * entries);
            const size_t bytes = size_t(owned_entries_) * entries * sizeof(T);
            SFEM_CUDA_CHECK(cudaMemcpyAsync(ret->data(), owned->data(), bytes, cudaMemcpyDeviceToDevice, work_->stream()));
            gather(ret->data(), entries);
            return ret;
        }

        /// Whether it is so on every rank.
        bool all_ranks(const bool here) const;

    private:
        std::shared_ptr<DeviceWork> work_;
        std::shared_ptr<AMGHalo>    halo_;
        DeviceMessages             &messages_;
        SharedBuffer<idx_t>         sends_, receives_;
        SharedBuffer<count_t>       rowptr_;
        ptrdiff_t                   owned_entries_{0}, entries_{0};
        // Where the rows of the lists begin in the messages, and those of each rank.
        SharedBuffer<count_t>  out_, in_;
        std::vector<ptrdiff_t> to_, from_;
    };

    /// The columns of P and of C, whose rows are those of the `offsets[rank + 1] - offsets[rank]` coarse nodes owned here,
    /// from their numbers over all ranks to those on this rank: the owned nodes, then the ghosts. Returns the coarse
    /// level's halo; C becomes a matrix in memory of its own.
    std::shared_ptr<AMGHalo> d_number_columns(const std::shared_ptr<DeviceWork>   &work,
                                              const std::shared_ptr<Communicator> &comm,
                                              const ptrdiff_t *const               offsets,
                                              AMGMatrix                           &P,
                                              std::shared_ptr<AMGMatrix>          &C);

}  // namespace sfem

#endif  // SFEM_AMG_HALO_CUDA_CUH
