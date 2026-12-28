#ifndef SFEM_CORNER_TRANSFER_HPP
#define SFEM_CORNER_TRANSFER_HPP

#include <memory>

#include "sfem_ForwardDeclarations.hpp"
#include "sfem_aliases.hpp"
#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    /// From a mesh of elements of order two (TRI6, QUAD9, TET10, HEX27) to the linear elements on their
    /// corners, whose fields a node of the mesh interpolates as the mean of the corners it lies between: a
    /// corner itself, an edge's two, a face's or a cell's. That is all it stores. The dofs held on the mesh
    /// are zero on both sides.
    /// Over the ranks both sides have ghosts behind the owned nodes, and every rank knows all of what it reads: the
    /// elements at an owned node are there.
    struct CornerTransfer {
        int                   block_size{1};
        SharedBuffer<count_t> corners_begin;  ///< of each node, corners[corners_begin[i]] ...
        SharedBuffer<idx_t>   corners;
        SharedBuffer<count_t>    nodes_begin;  ///< of each owned corner, the nodes it is averaged in, ascending
        SharedBuffer<idx_t>   nodes;
        SharedBuffer<mask_t>  held, held_corners;  ///< a bit per dof
        ptrdiff_t                owned_nodes{0};      ///< the rows of P
        ptrdiff_t                local_corners{0};    ///< the columns of P
        std::shared_ptr<AMGHalo> halo;                ///< of the corners; null on one rank

        ptrdiff_t n_nodes() const { return ptrdiff_t(corners_begin->size()) - 1; }
        ptrdiff_t n_corners() const { return ptrdiff_t(nodes_begin->size()) - 1; }
    };

    /// On the host; `held`: a bit per dof. Null where the space has no elements of order two, or others
    /// than those and linear ones. `space` becomes that of the corners. `halo`: that of `fs`.
    std::shared_ptr<CornerTransfer> create_corner_transfer(FunctionSpace              &fs,
                                                           const SharedBuffer<mask_t> &held,
                                                           NearNullSpace              &space,
                                                           const AMGHalo *const        halo = nullptr);

    /// The same with its arrays in `es`; null stays null.
    std::shared_ptr<CornerTransfer> to_space(const std::shared_ptr<CornerTransfer> &transfer, const ExecutionSpace es);

    /// y += P x and y += P^T x, where the arrays are.
    std::shared_ptr<Operator<real_t>> prolongation_op(const std::shared_ptr<CornerTransfer> &transfer);
    std::shared_ptr<Operator<real_t>> restriction_op(const std::shared_ptr<CornerTransfer> &transfer);

    /// P^T A P, with 1 on the diagonal of the held dofs; A and the transfer in one memory space. A has the rows of the
    /// ghosts too, complete where they are of nodes next to an owned corner.
    std::shared_ptr<AMGMatrix> galerkin(const CornerTransfer &transfer, const AMGMatrix &A);

}  // namespace sfem

#endif  // SFEM_CORNER_TRANSFER_HPP
