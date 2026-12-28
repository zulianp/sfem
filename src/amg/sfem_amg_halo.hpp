#ifndef SFEM_AMG_HALO_HPP
#define SFEM_AMG_HALO_HPP

#include <memory>
#include <vector>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

namespace smesh {
    class Exchange;
}

namespace sfem {

    class FunctionSpace;

    /// The nodes of a coarse level that this rank has met so far, ascending in the numbering over all ranks. A larger
    /// set keeps their order: the columns of a row stay ascending from one to the next.
    struct AMGNodes {
        SharedBuffer<idx_t> number;
        ptrdiff_t           first{0};  // of those owned here, which follow each other

        ptrdiff_t size() const { return ptrdiff_t(number->size()); }

        /// The `owned` ones from `first_number` on.
        static AMGNodes create(const ptrdiff_t first_number, const ptrdiff_t owned);

        /// With the nodes of `numbers`, which become places in the result; SFEM_IDX_INVALID stays.
        AMGNodes with(const ptrdiff_t n, idx_t *const numbers) const;

        /// The place of each in `larger`.
        SharedBuffer<idx_t> places_in(const AMGNodes &larger) const;
    };

    /// The first of the coarse nodes of each rank, `here` on this one, numbered from rank to rank: r = 0 ... size.
    SharedBuffer<ptrdiff_t> coarse_offsets(const Communicator &comm, const ptrdiff_t here);

    /// What a level distributed over the ranks reads of the others. Its nodes on this rank are the owned ones, then
    /// ghosts: copies of nodes that others own. The columns of its matrix are numbered so, its rows are the owned
    /// nodes. Every function is collective.
    class AMGHalo final {
    public:
        /// The ghosts by their owner and the number each has there.
        static std::shared_ptr<AMGHalo> create(const std::shared_ptr<Communicator> &comm,
                                               const ptrdiff_t                      owned,
                                               const SharedBuffer<int>             &owner,
                                               const SharedBuffer<idx_t>           &number);
        /// The nodes of a space, in its numbering; null on one rank.
        static std::shared_ptr<AMGHalo> create(const FunctionSpace &space);
        ~AMGHalo();

        const std::shared_ptr<Communicator> &comm() const;
        ptrdiff_t                            owned() const;
        /// The owned nodes and the ghosts.
        ptrdiff_t local() const;
        /// Over all ranks, the nodes numbered from rank to rank: the first one of rank r, r = 0 ... size.
        const ptrdiff_t *offsets() const;
        /// These numbers of the ghosts.
        const idx_t *ghosts() const;
        /// The rank that owns ghost g, g = 0 ... local() - owned() - 1.
        int owner(const ptrdiff_t g) const;

        /// The ghosts' entries of x, `block_size` for each node, from their owners; on the device after what the
        /// default stream has queued.
        template <typename T>
        void gather(T *const x, const int block_size, const ExecutionSpace es = EXECUTION_SPACE_HOST) const;

        /// The ghosts' rows of a sparse matrix, from their owners, behind those of the owned nodes: `entries` of `data`
        /// for each of its places. The row pointer has the ghosts' rows already (gather their lengths). In a parallel
        /// region every thread calls it.
        template <typename T>
        void gather_rows(const count_t *const rowptr, T *const data, const int entries) const;

        /// The same for the columns, places in `nodes`: they become places in the returned set, which has the ghosts'
        /// columns too.
        AMGNodes gather_columns(const count_t *const rowptr, idx_t *const colidx, const AMGNodes &nodes) const;

        /// By rank r: the ghosts it owns, the first ghost 0, from receives[from[r]] on, and the nodes owned here that are
        /// ghosts there, from sends[to[r]] on, in the same order.
        struct Lists {
            std::vector<ptrdiff_t> from, to;
            SharedBuffer<idx_t>    receives, sends;
        };
        const Lists &lists() const;

        /// One message to and from each rank there is something for: the bytes `send` + to[r] ... to[r + 1] go to rank r,
        /// `receive` + from[r] ... come from it.
        void exchange(const char *const             send,
                      const std::vector<ptrdiff_t> &to,
                      char *const                   receive,
                      const std::vector<ptrdiff_t> &from) const;

    private:
        AMGHalo();
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_AMG_HALO_HPP
