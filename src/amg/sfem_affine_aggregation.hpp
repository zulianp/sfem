#ifndef SFEM_AFFINE_AGGREGATION_HPP
#define SFEM_AFFINE_AGGREGATION_HPP

#include <memory>
#include <vector>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    /// Groups of nodes, or of the groups of the level before, each with the affine functions on it:
    /// xi = (1, (x - centre) / size) for every component. Those of a group are affine on its parts too, whose transfer to
    /// them follows from the two frames.
    struct AffineGroups {
        SharedBuffer<idx_t>   of_node;  ///< the group of a node, SFEM_IDX_INVALID where all its dofs are held
        SharedBuffer<count_t> first;    ///< a group's nodes: nodes[first[g]] ... nodes[first[g + 1] - 1], ascending
        SharedBuffer<idx_t>   nodes;
        SharedBuffer<real_t>  frame;    ///< [group][4]: its centre and 1 / size
        SharedBuffer<count_t> row_ptr;  ///< the matrix on the groups
        SharedBuffer<idx_t>   col_idx;

        /// The most a group has: nodes, blocks in its row of the matrix on the groups, blocks in the rows of its nodes in the
        /// matrix that this one is made of, and those of them in the upper half: a later group's node, or a later one of its own.
        struct Most {
            int nodes{0}, places{0}, entries{0}, upper{0};
        } most;

        ptrdiff_t count() const { return ptrdiff_t(first->size()) - 1; }
    };

    /// Directions in which some nodes of a mesh are held at present, beyond their held dofs: the normals of active contact
    /// constraints. A coarse correction leaves them out, so that a group with many of them on a curved face can still move
    /// (truncated multigrid, Kornhuber 1994, of the normal component alone).
    struct HeldNormals {
        SharedBuffer<idx_t>  nodes;    ///< those that may be held
        SharedBuffer<idx_t>  of_node;  ///< of each node of the mesh its place among them, SFEM_IDX_INVALID for none
        SharedBuffer<real_t> normal;   ///< [place][component]: of length one and zero in the held dofs, or all zero: not held
    };

    struct CornerTransfer;

    /// The coarse spaces of a field on a mesh. They depend on the mesh, the graph of its matrix and the held dofs, not on
    /// the matrix: a new linearisation needs only the products. Affine functions have the rotations of any deformed state
    /// among them, the rigid body modes of the mesh as it was have not.
    /// Dof (c (dim + 1) + p) of a group is the factor of xi_p in component c.
    struct AffineSpaces {
        int                          components{0}, dim{0};
        SharedBuffer<geom_t *>       points;
        SharedBuffer<mask_t>         held;     ///< a bit per dof of the mesh
        std::vector<AffineGroups>    levels;   ///< from the finest down
        std::shared_ptr<HeldNormals> normals;  ///< null for none
        /// Elements of order two: the first step is to the linear ones on their corners, whose nodes the groups are of, and
        /// points and held. Null for others.
        std::shared_ptr<CornerTransfer> corners;
        std::shared_ptr<HeldNormals>    corner_normals;  ///< those that follow from `normals` there

        int functions() const { return components * (dim + 1); }
        /// At the nodes that the groups are of.
        const std::shared_ptr<HeldNormals> &group_normals() const { return corners ? corner_normals : normals; }
    };

    /// On the host. `rowptr`, `colidx`: the graph of the matrix.
    std::shared_ptr<AffineSpaces> create_affine_spaces(const int                     components,
                                                       const int                     dim,
                                                       const SharedBuffer<geom_t *> &points,
                                                       const SharedBuffer<mask_t>   &held,
                                                       const SharedBuffer<count_t>  &rowptr,
                                                       const SharedBuffer<idx_t>    &colidx,
                                                       const AMGOptions             &options);

    std::shared_ptr<AffineSpaces> to_space(const std::shared_ptr<AffineSpaces> &spaces, const ExecutionSpace es);

    /// y += P x from the groups of `level` to its nodes, y += P^T x back, and P^T A P, where the arrays are.
    std::shared_ptr<Operator<real_t>> prolongation_op(const std::shared_ptr<AffineSpaces> &spaces, const int level);
    std::shared_ptr<Operator<real_t>> restriction_op(const std::shared_ptr<AffineSpaces> &spaces, const int level);
    std::shared_ptr<AMGMatrix>        galerkin(const AffineSpaces &spaces, const int level, const AMGMatrix &A);

    /// The rigid body modes in the functions of the groups of the last level.
    NearNullSpace rigid_modes(const AffineSpaces &spaces);

    /// What the loops and kernels read of a level.
    template <int C, int D>
    struct AffineFrames {
        static constexpr int F = D + 1, M = C * F;

        const idx_t   *of;
        const count_t *first;
        const idx_t   *nodes;
        const real_t  *frame;
        const count_t *row_ptr;
        const idx_t   *col_idx;
        // Of the first level, null on the others ...
        const geom_t *const *points;
        const mask_t        *held;
        const idx_t         *place{nullptr};
        const real_t        *normal{nullptr};
        // ... and the frames of their nodes, which are groups.
        const real_t *parts;

        AffineFrames(const AffineSpaces &s, const int level)
            : of(s.levels[level].of_node->data()),
              first(s.levels[level].first->data()),
              nodes(s.levels[level].nodes->data()),
              frame(s.levels[level].frame->data()),
              row_ptr(s.levels[level].row_ptr->data()),
              col_idx(s.levels[level].col_idx->data()),
              points(level == 0 ? s.points->data() : nullptr),
              held(level == 0 ? s.held->data() : nullptr),
              parts(level == 0 ? nullptr : s.levels[level - 1].frame->data()) {
            const HeldNormals *const normals = level == 0 ? s.group_normals().get() : nullptr;
            if (!normals) return;
            place  = normals->of_node->data();
            normal = normals->normal->data();
        }

        SFEM_HOST_DEVICE bool is_held(const ptrdiff_t dof) const {
            constexpr int BITS = 8 * sizeof(mask_t);
            return (held[dof / BITS] >> (dof % BITS)) & 1;
        }

        SFEM_HOST_DEVICE const real_t *normal_at(const ptrdiff_t i) const {
            return place && place[i] != SFEM_IDX_INVALID ? &normal[ptrdiff_t(place[i]) * C] : nullptr;
        }

        /// The part of v at node i of the mesh that nothing holds.
        template <typename T>
        SFEM_HOST_DEVICE void free_part(const ptrdiff_t i, T (&v)[C]) const {
            for (int c = 0; c < C; ++c) {
                if (is_held(i * C + c)) v[c] = 0;
            }
            if (const real_t *const n = normal_at(i)) {
                T along = 0;
                for (int c = 0; c < C; ++c) along += T(n[c]) * v[c];
                for (int c = 0; c < C; ++c) v[c] -= along * T(n[c]);
            }
        }

        /// Row c of the block A of the nodes i and j between their free parts. The rows and columns of the held dofs in A
        /// are those of the identity, whose 1 is not the matrix's own.
        template <typename T>
        SFEM_HOST_DEVICE void free_row(const ptrdiff_t i, const ptrdiff_t j, const float *const A, const int c, T (&row)[C])
                const {
            const bool held = is_held(i * C + c);
            for (int e = 0; e < C; ++e) row[e] = held ? T(0) : T(A[c * C + e]);
            if (held) return;
            if (const real_t *const n = normal_at(i)) {
                for (int b = 0; b < C; ++b) {
                    const T factor = T(n[c]) * T(n[b]);
                    for (int e = 0; factor != 0 && e < C; ++e) row[e] -= factor * T(A[b * C + e]);
                }
            }
            if (const real_t *const n = normal_at(j)) {
                T along = 0;
                for (int e = 0; e < C; ++e) along += row[e] * T(n[e]);
                for (int e = 0; e < C; ++e) row[e] -= along * T(n[e]);
            }
        }

        /// xi of group g at node i of the mesh.
        template <typename T>
        SFEM_HOST_DEVICE void at_node(const ptrdiff_t i, const ptrdiff_t g, T (&xi)[F]) const {
            const real_t *const f = &frame[4 * g];
            xi[0]                 = 1;
            for (int d = 0; d < D; ++d) xi[1 + d] = T((real_t(points[d][i]) - f[d]) * f[3]);
        }

        /// On part i of group g the group's function 1 + d is shift[d] + ratio xi_(1 + d) of the part.
        template <typename T>
        SFEM_HOST_DEVICE void on_part(const ptrdiff_t i, const ptrdiff_t g, T (&shift)[D], T &ratio) const {
            const real_t *const f = &frame[4 * g], *const part = &parts[4 * i];
            for (int d = 0; d < D; ++d) shift[d] = T((part[d] - f[d]) * f[3]);
            ratio = T(f[3] / part[3]);
        }
    };

}  // namespace sfem

#endif  // SFEM_AFFINE_AGGREGATION_HPP
