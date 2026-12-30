#ifndef SFEM_NODE_OBSTACLE_VIEW_HPP
#define SFEM_NODE_OBSTACLE_VIEW_HPP

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "sfem_execution_context.hpp"
#include "smesh_types.hpp"

namespace sfem {

    // The contact nodes of a nodal obstacle, node by node (sfem_node_obstacle_kernels.hpp), with
    // every pointer in the execution space `es`: normals[3] and curvature[6] are SoA rows, frames 9
    // per node. A member an operation does not read may be null. The loops below run where `es`
    // says, on the host or the device.
    struct NodeObstacleView {
        ExecutionSpace es{EXECUTION_SPACE_HOST};
        void          *stream{nullptr};  // on the device, what the kernels are issued on
        ptrdiff_t      size{0};
        const idx_t   *idx{nullptr};
        // Every node of the vectors (n_nodes, 3 dofs each) to its contact node, -1 if it is none.
        ptrdiff_t      n_nodes{0};
        const idx_t   *frame_of{nullptr};
        const real_t  *normals[3]{nullptr, nullptr, nullptr};
        const real_t  *curvature[6]{nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
        const real_t  *gap{nullptr};
        // The dofs that are constrained at each node (node_obstacle_hold) and the normals as sampled, 3 rows; null where no
        // node is held in some of its dofs only.
        const mask_t  *held{nullptr};
        const real_t  *sampled[3]{nullptr, nullptr, nullptr};
        real_t        *frames{nullptr};
        real_t        *mu{nullptr};
    };

    void node_obstacle_frames(const NodeObstacleView &c, const int dir);
    // node_obstacle_hold from the sampled gaps and normals (3 rows) to gap and normals, which may be those.
    void node_obstacle_hold(const ExecutionContext    &context,
                            const ptrdiff_t            size,
                            const mask_t *const        held,
                            const real_t *const        sampled_gap,
                            const real_t *const *const sampled,
                            real_t *const              gap,
                            real_t *const *const       normals);
    // node_obstacle_hold_curvature of the 6 rows.
    void node_obstacle_hold_curvature(const NodeObstacleView &c, real_t *const *const curvature);
    // Over every node, in one sweep: out <- s .* (Q in) and out <- Q^T (s .* in), Q the frame at
    // the contact nodes and the identity elsewhere; s per dof, null for none. in may be out.
    void node_obstacle_to_frame(const NodeObstacleView &c, const real_t *const s, const real_t *const in, real_t *const out);
    void node_obstacle_from_frame(const NodeObstacleView &c, const real_t *const s, const real_t *const in, real_t *const out);
    // The same over the nodes [first, end) by the calling thread alone, on the host: a thread's
    // share of a region it opened itself (Team).
    void node_obstacle_to_frame(const NodeObstacleView &c,
                                const real_t *const     s,
                                const real_t *const     in,
                                real_t *const           out,
                                const ptrdiff_t         first,
                                const ptrdiff_t         end);
    void node_obstacle_from_frame(const NodeObstacleView &c,
                                  const real_t *const     s,
                                  const real_t *const     in,
                                  real_t *const           out,
                                  const ptrdiff_t         first,
                                  const ptrdiff_t         end);
    // out_i += B_i in_i at the contact nodes among [first, end), by the calling thread alone.
    void node_obstacle_apply_blocks(const NodeObstacleView &c,
                                    const real_t *const     blocks,
                                    const real_t *const     in,
                                    real_t *const           out,
                                    const ptrdiff_t         first,
                                    const ptrdiff_t         end);
    // node_obstacle_bound on the first of each contact node's entries, `unbounded` elsewhere.
    void node_obstacle_upper_bound(const NodeObstacleView &c,
                                   const ptrdiff_t         ndofs,
                                   const real_t            unbounded,
                                   const real_t *const     lift,
                                   real_t *const           ub);
    // The QP's diagonal scaling from a diagonal d, which `inverse_scale` holds on entry: each
    // contact node's three entries replaced by their mean (node_obstacle_mean), then root = sqrt(d) (1 where d <= 0),
    // inverse_scale = root, scale = 1 / root, scaled_bound = ub root.
    void node_obstacle_scaling(const NodeObstacleView &c,
                               const ptrdiff_t         ndofs,
                               const real_t *const     ub,
                               real_t *const           inverse_scale,
                               real_t *const           scale,
                               real_t *const           scaled_bound);

    // projected (a copy of the residual) less the reaction, mu kept; complementarity into c and
    // -gap into penetration, per contact node.
    void node_obstacle_kkt(const NodeObstacleView &c,
                           const real_t *const     k,
                           real_t *const           projected,
                           real_t *const           complementarity,
                           real_t *const           penetration);

    // The curvature term (node_obstacle_curvature) added to each contact node's diagonal block of
    // a BSR matrix, its values of `values_type` (sfem_TangentValues.hpp).
    void node_obstacle_curvature_bsr(const NodeObstacleView &c,
                                     const real_t *const     r,
                                     const real_t *const     k,
                                     const int               curvature,
                                     const real_t            sign,
                                     const count_t *const    rowptr,
                                     const idx_t *const      colidx,
                                     const smesh::PrimitiveType values_type,
                                     void *const             values);

    // The curvature term per contact node, a packed symmetric block [xx, xy, xz, yy, yz, zz]
    // (6 per node, overwritten; zero where the term is).
    void node_obstacle_curvature_blocks(const NodeObstacleView &c,
                                        const real_t *const     r,
                                        const real_t *const     k,
                                        const int               curvature,
                                        real_t *const           blocks);
    // out += B_i in at each contact node, B the packed blocks of node_obstacle_curvature_blocks.
    void node_obstacle_apply_blocks(const NodeObstacleView &c, const real_t *const blocks, const real_t *const in, real_t *const out);
    // d += the diagonal of B_i at each contact node.
    void node_obstacle_blocks_diagonal(const NodeObstacleView &c, const real_t *const blocks, real_t *const d);
    // out = B_i in at each contact node (blocks null: none) plus shift reference .* in (shift 0: none),
    // over every node: the composed tangent's extra terms written where its store adds after.
    void node_obstacle_extra(const NodeObstacleView &c,
                             const real_t *const     blocks,
                             const real_t            shift,
                             const real_t *const     reference,
                             const real_t *const     in,
                             real_t *const           out);
    // The 3x3 diagonal blocks of that operator, with |reference|, added to `out`: packed as `blocks`, 6 per node, every node.
    void node_obstacle_add_to_node_blocks(const NodeObstacleView &c,
                                          const real_t *const     blocks,
                                          const real_t            shift,
                                          const real_t *const     reference,
                                          real_t *const           out);

    // out (zeroed by the caller) at the contact nodes: -mu n.
    void node_obstacle_reaction(const NodeObstacleView &c, real_t *const out);
    // out (zeroed by the caller) at the contact nodes: gap n.
    void node_obstacle_gap_field(const NodeObstacleView &c, real_t *const out);
    // v += gap n / dt where gap < 0, with the gap and normals of `c` the samples ahead.
    void node_obstacle_project_velocity(const NodeObstacleView &c, real_t *const v, const real_t dt);

    // The sampled gap and normals of `size` contact nodes (in es) to what the constraints see
    // (node_obstacle_offset_gap): gap - shift + release * p0_i (p0 may be null: zero), and past
    // `cutoff` no obstacle.
    void node_obstacle_offset_gap(const ExecutionContext &context,
                                  const ptrdiff_t         size,
                                  const real_t            shift,
                                  const real_t            cutoff,
                                  const real_t            release,
                                  const real_t *const     p0,
                                  real_t *const           gap,
                                  real_t *const *const    normals);

    // squares = |projected|^2 + |complementarity|^2 of node_obstacle_kkt's n dofs and c.size nodes, and its deepest
    // penetration, 0 for none; on the device with one wait.
    void node_obstacle_norms(const NodeObstacleView &c,
                             const ptrdiff_t         n,
                             const real_t *const     projected,
                             const real_t *const     complementarity,
                             const real_t *const     penetration,
                             real_t                 &squares,
                             real_t                 &deepest);

    // max(0, max_i x_i) over n values in es.
    real_t max_or_zero(const ExecutionContext &context, const ptrdiff_t n, const real_t *const x);

}  // namespace sfem

#endif  // SFEM_NODE_OBSTACLE_VIEW_HPP
