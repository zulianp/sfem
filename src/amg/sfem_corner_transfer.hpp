#ifndef SFEM_CORNER_TRANSFER_HPP
#define SFEM_CORNER_TRANSFER_HPP

#include <cmath>
#include <memory>

#include "sfem_ForwardDeclarations.hpp"
#include "sfem_affine_aggregation.hpp"
#include "sfem_aliases.hpp"
#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    /// From a mesh of elements of order two (TRI6, QUAD9, TET10, HEX27) to the linear elements on their
    /// corners, whose fields a node of the mesh interpolates as the mean of the corners it lies between: a
    /// corner itself, an edge's two, a face's or a cell's. The dofs held on the mesh are zero on both sides, those of a
    /// corner next to a held node, too: P^T A P is then the matrix of the linear elements with A's coefficients.
    /// Over the ranks both sides have ghosts behind the owned nodes, and every rank knows all of what it reads: the
    /// elements at an owned node are there.
    struct CornerTransfer {
        int                   block_size{1};
        SharedBuffer<count_t> corners_begin;  ///< of each node, corners[corners_begin[i]] ...
        SharedBuffer<idx_t>   corners;
        SharedBuffer<count_t>    nodes_begin;  ///< of each owned corner, the nodes it is averaged in, ascending
        SharedBuffer<idx_t>   nodes;
        SharedBuffer<mask_t>  held, held_corners;  ///< a bit per dof
        SharedBuffer<count_t>    row_ptr;             ///< P^T A P: the owned corners that share an element, ascending
        SharedBuffer<idx_t>      col_idx;
        /// Of a mesh of TET10 alone, else null: [element][4] its corners, the blocks of the mesh one after the other, and of
        /// each owned corner its places there, tets_at[tets_begin[c]] ...
        SharedBuffer<idx_t>      tets;
        SharedBuffer<count_t>    tets_begin;
        SharedBuffer<idx_t>      tets_at;
        ptrdiff_t                owned_nodes{0};      ///< the rows of P
        ptrdiff_t                local_corners{0};    ///< the columns of P
        std::shared_ptr<AMGHalo> halo;                ///< of the corners; null on one rank

        ptrdiff_t n_nodes() const { return ptrdiff_t(corners_begin->size()) - 1; }
        ptrdiff_t n_corners() const { return ptrdiff_t(nodes_begin->size()) - 1; }
    };

    /// On the host, of the mesh alone, `held` and `held_corners` null. Null where the space has no elements of order two, or
    /// others than those and linear ones. FunctionSpace::corner_transfer keeps it.
    std::shared_ptr<CornerTransfer> create_corner_transfer(FunctionSpace &fs);

    /// The same with these dofs held, a bit each. `space` becomes that of the corners.
    std::shared_ptr<CornerTransfer> create_corner_transfer(FunctionSpace              &fs,
                                                           const SharedBuffer<mask_t> &held,
                                                           NearNullSpace              &space);

    /// The same with its arrays in `es`; null stays null.
    std::shared_ptr<CornerTransfer> to_space(const std::shared_ptr<CornerTransfer> &transfer, const ExecutionSpace es);

    /// y += P x and y += P^T x, where the arrays are. With `normals` what P x has along those held at the nodes of the mesh
    /// is left out, and P^T is of that.
    std::shared_ptr<Operator<real_t>> prolongation_op(const std::shared_ptr<CornerTransfer> &transfer,
                                                      const std::shared_ptr<HeldNormals>    &normals = nullptr);
    std::shared_ptr<Operator<real_t>> restriction_op(const std::shared_ptr<CornerTransfer> &transfer,
                                                     const std::shared_ptr<HeldNormals>    &normals = nullptr);

    /// The normals to hold at the corners so that what is interpolated from there has next to nothing along those held at
    /// the nodes of the mesh: a corner's own, or the mean direction of its neighbours'. None is held yet.
    std::shared_ptr<HeldNormals> create_corner_normals(const CornerTransfer &transfer, const HeldNormals &normals);
    void update_corner_normals(const CornerTransfer &transfer, const HeldNormals &normals, HeldNormals &corners);

    /// P^T A P, with 1 on the diagonal of the held dofs; A and the transfer in one memory space. A has the rows of the
    /// ghosts too, complete where they are of nodes next to an owned corner.
    std::shared_ptr<AMGMatrix> galerkin(const CornerTransfer &transfer, const AMGMatrix &A);

    /// What the loops and kernels read of a transfer.
    struct CornerView {
        const count_t *corners_begin;
        const idx_t   *corners;
        const count_t *nodes_begin;
        const idx_t   *nodes;
        const mask_t  *held, *held_corners;
        const idx_t   *place{nullptr};
        const real_t  *normal{nullptr};

        explicit CornerView(const CornerTransfer &t, const HeldNormals *const normals = nullptr)
            : corners_begin(t.corners_begin->data()),
              corners(t.corners->data()),
              nodes_begin(t.nodes_begin->data()),
              nodes(t.nodes->data()),
              held(t.held->data()),
              held_corners(t.held_corners->data()) {
            if (!normals) return;
            place  = normals->of_node->data();
            normal = normals->normal->data();
        }

        static SFEM_HOST_DEVICE bool get(const mask_t *const mask, const ptrdiff_t dof) {
            constexpr int BITS = 8 * sizeof(mask_t);
            return (mask[dof / BITS] >> (dof % BITS)) & 1;
        }

        /// The part of v at node i of the mesh that nothing holds.
        SFEM_HOST_DEVICE void free_part(const ptrdiff_t i, const int bs, real_t *const v) const {
            for (int d = 0; d < bs; ++d) {
                if (get(held, i * bs + d)) v[d] = 0;
            }
            if (!place || place[i] == SFEM_IDX_INVALID) return;
            const real_t *const n     = &normal[ptrdiff_t(place[i]) * bs];
            real_t              along = 0;
            for (int d = 0; d < bs; ++d) along += n[d] * v[d];
            for (int d = 0; d < bs; ++d) v[d] -= along * n[d];
        }

        /// y_i += P x
        SFEM_HOST_DEVICE void prolongate(const ptrdiff_t i, const int bs, const real_t *const x, real_t *const y) const {
            const count_t begin = corners_begin[i], end = corners_begin[i + 1];
            if (begin == end) return;
            real_t v[3] = {0, 0, 0};
            for (count_t k = begin; k < end; ++k) {
                for (int d = 0; d < bs; ++d) v[d] += x[ptrdiff_t(corners[k]) * bs + d];
            }
            for (int d = 0; d < bs; ++d) v[d] /= real_t(end - begin);
            free_part(i, bs, v);
            for (int d = 0; d < bs; ++d) y[i * bs + d] += v[d];
        }

        /// y_c += P^T x
        SFEM_HOST_DEVICE void restrict_to(const ptrdiff_t c, const int bs, const real_t *const x, real_t *const y) const {
            real_t sum[3] = {0, 0, 0};
            for (count_t k = nodes_begin[c]; k < nodes_begin[c + 1]; ++k) {
                const ptrdiff_t i    = nodes[k];
                const real_t    mean = 1 / real_t(corners_begin[i + 1] - corners_begin[i]);
                real_t          v[3];
                for (int d = 0; d < bs; ++d) v[d] = x[i * bs + d];
                free_part(i, bs, v);
                for (int d = 0; d < bs; ++d) sum[d] += mean * v[d];
            }
            for (int d = 0; d < bs; ++d) {
                if (!get(held_corners, c * bs + d)) y[c * bs + d] += sum[d];
            }
        }

        /// The direction held at corner c, zero for none.
        SFEM_HOST_DEVICE void corner_normal(const ptrdiff_t c, real_t (&n)[3]) const {
            real_t first[3] = {0, 0, 0};
            for (int d = 0; d < 3; ++d) n[d] = 0;
            for (count_t k = nodes_begin[c]; k < nodes_begin[c + 1]; ++k) {
                const ptrdiff_t i = nodes[k];
                if (place[i] == SFEM_IDX_INVALID) continue;
                const real_t *const at = &normal[3 * ptrdiff_t(place[i])];
                if (at[0] == 0 && at[1] == 0 && at[2] == 0) continue;
                const bool own  = corners_begin[i + 1] - corners_begin[i] == 1;
                const bool none = first[0] == 0 && first[1] == 0 && first[2] == 0;
                for (int d = 0; d < 3; ++d) {
                    if (own || none) first[d] = at[d];
                    n[d] = own ? at[d] : n[d] + at[d];
                }
                if (own) break;
            }
            // Of opposite ones the first.
            if (!unit(c, n)) {
                for (int d = 0; d < 3; ++d) n[d] = first[d];
                if (!unit(c, n)) n[0] = n[1] = n[2] = 0;
            }
        }

    private:
        SFEM_HOST_DEVICE bool unit(const ptrdiff_t c, real_t (&n)[3]) const {
            real_t square = 0;
            for (int d = 0; d < 3; ++d) {
                if (get(held_corners, 3 * c + d)) n[d] = 0;
                square += n[d] * n[d];
            }
            if (!(square > real_t(1e-6))) return false;
            const real_t scale = 1 / sqrt(square);
            for (int d = 0; d < 3; ++d) n[d] *= scale;
            return true;
        }
    };

}  // namespace sfem

#endif  // SFEM_CORNER_TRANSFER_HPP
