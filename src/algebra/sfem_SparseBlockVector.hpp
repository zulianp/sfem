#ifndef SFEM_SPARSE_BLOCK_VECTOR_HPP
#define SFEM_SPARSE_BLOCK_VECTOR_HPP

#include "sfem_base.hpp"

#include "sfem_aliases.hpp"

#include <memory>
#include <ostream>

namespace sfem {

    template <typename T>
    class SparseBlockVector /*: public Operator<T>*/ {
    public:
        int                 block_size_{0};
        SharedBuffer<idx_t> idx_;
        SharedBuffer<T>     data_;

        inline int                 block_size() const { return block_size_; }
        const SharedBuffer<idx_t>& idx() const { return idx_; }
        const SharedBuffer<T>&     data() const { return data_; }
        ptrdiff_t                  n_blocks() const { return idx_->size(); }

        enum MemorySpace mem_space() const {
            if (data_) {
                return data_->mem_space();
            }

            return MEMORY_SPACE_INVALID;
        }

        void print(std::ostream& os) const {
            for (ptrdiff_t i = 0; i < n_blocks(); i++) {
                os << idx_->data()[i] << ") ";

                for (int d = 0; d < block_size(); d++) {
                    os << data_->data()[i * 6 + d];
                    os << " ";
                }

                os << "\n";
            }

            os << "\n";
        }

        // TODO maybe
        // int apply(const T* const x, T* const y) override {

        //     return SFEM_SUCCESS;
        // }

        // std::ptrdiff_t rows() const override { return data_->size(); }
        // std::ptrdiff_t cols() const override { return data_->size(); }
        // ExecutionSpace execution_space() const override { return data_->mem_space(); }
    };

    /// The diagonal blocks of a shiftable preconditioner that carry a shift: none, all, or those of
    /// an index set. A sparse update writes an index set's blocks only, and is a whole shift where
    /// the others carry none.
    class ShiftedBlocks {
    public:
        void none() {
            all_ = false;
            idx_.reset();
        }
        void all() {
            all_ = true;
            idx_.reset();
        }
        /// The next shift is on idx's blocks: whether every other block carries none.
        bool only(const SharedBuffer<idx_t>& idx) {
            const bool ret = !all_ && (!idx_ || idx_ == idx);
            all_           = false;
            idx_           = idx;
            return ret;
        }
        bool on(const SharedBuffer<idx_t>& idx) const { return !all_ && idx_ == idx; }

    private:
        bool                all_{false};
        SharedBuffer<idx_t> idx_;
    };

    /// The blocks `data` at the nodes `idx`, both in one memory space: a kernel reads the two
    /// together, and a vector whose indices stay on the host while its blocks are on the device is
    /// one that a device kernel reads host memory through (mem_space() names the blocks').
    template <typename T>
    std::shared_ptr<SparseBlockVector<T>> create_sparse_block_vector(const SharedBuffer<idx_t>& idx,
                                                                     const SharedBuffer<T>&     data) {
        if (idx->size() > 0 && idx->mem_space() != data->mem_space()) {
            SFEM_ERROR("create_sparse_block_vector: the indices and the blocks are in different memory spaces\n");
        }
        auto ret         = std::make_shared<SparseBlockVector<T>>();
        ret->block_size_ = idx->size() ? static_cast<int>(data->size() / idx->size()) : 0;
        ret->idx_        = idx;
        ret->data_       = data;
        return ret;
    }

}  // namespace sfem

#endif  // SFEM_SPARSE_BLOCK_VECTOR_HPP
