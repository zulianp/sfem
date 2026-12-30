#ifndef SFEM_NODE_OBSTACLE_VIEW_CUDA_HPP
#define SFEM_NODE_OBSTACLE_VIEW_CUDA_HPP

#include "sfem_NodeObstacleView.hpp"

namespace sfem {

    // The device side of the NodeObstacleView loops (sfem_NodeObstacleView.hpp): every pointer in
    // the view and every array is device memory.
    void d_node_obstacle_frames(const NodeObstacleView &c, const int dir);
    void d_node_obstacle_hold(const ptrdiff_t            size,
                              const mask_t *const        held,
                              const real_t *const        sampled_gap,
                              const real_t *const *const sampled,
                              real_t *const              gap,
                              real_t *const *const       normals,
                              void *const                stream);
    void d_node_obstacle_hold_curvature(const NodeObstacleView &c, real_t *const *const curvature);
    void d_node_obstacle_to_frame(const NodeObstacleView &c, const real_t *const s, const real_t *const in, real_t *const out);
    void d_node_obstacle_from_frame(const NodeObstacleView &c, const real_t *const s, const real_t *const in, real_t *const out);
    void d_node_obstacle_upper_bound(const NodeObstacleView &c,
                                     const ptrdiff_t         ndofs,
                                     const real_t            unbounded,
                                     const real_t *const     lift,
                                     real_t *const           ub);
    void d_node_obstacle_scaling(const NodeObstacleView &c,
                                 const ptrdiff_t         ndofs,
                                 const real_t *const     ub,
                                 real_t *const           inverse_scale,
                                 real_t *const           scale,
                                 real_t *const           scaled_bound);

    void d_node_obstacle_offset_gap(const ptrdiff_t      size,
                                    const real_t         shift,
                                    const real_t         cutoff,
                                    const real_t         release,
                                    const real_t *const  p0,
                                    real_t *const        gap,
                                    real_t *const *const normals,
                                    void *const          stream);

    // projected (a copy of the residual) less the reaction, mu kept; complementarity into c and
    // -gap into penetration, per contact node.
    void d_node_obstacle_kkt(const NodeObstacleView &c,
                             const real_t *const       k,
                             real_t *const             projected,
                             real_t *const             complementarity,
                             real_t *const             penetration);

    void d_node_obstacle_curvature_bsr(const NodeObstacleView &c,
                                   const real_t *const       r,
                                   const real_t *const       k,
                                   const int                 curvature,
                                   const real_t              sign,
                                   const count_t *const      rowptr,
                                   const idx_t *const        colidx,
                                   const smesh::PrimitiveType values_type,
                                   void *const               values);

    void d_node_obstacle_curvature_blocks(const NodeObstacleView &c,
                                          const real_t *const     r,
                                          const real_t *const     k,
                                          const int               curvature,
                                          real_t *const           blocks);
    void d_node_obstacle_apply_blocks(const NodeObstacleView &c, const real_t *const blocks, const real_t *const in, real_t *const out);
    void d_node_obstacle_blocks_diagonal(const NodeObstacleView &c, const real_t *const blocks, real_t *const d);
    void d_node_obstacle_extra(const NodeObstacleView &c,
                               const real_t *const     blocks,
                               const real_t            shift,
                               const real_t *const     reference,
                               const real_t *const     in,
                               real_t *const           out);
    void d_node_obstacle_add_to_node_blocks(const NodeObstacleView &c,
                                            const real_t *const     blocks,
                                            const real_t            shift,
                                            const real_t *const     reference,
                                            real_t *const           out);

    // out (zeroed by the caller) at the contact nodes: -mu n.
    void d_node_obstacle_reaction(const NodeObstacleView &c, real_t *const out);
    // out (zeroed by the caller) at the contact nodes: gap n.
    void d_node_obstacle_gap_field(const NodeObstacleView &c, real_t *const out);
    // v += gap n / dt where gap < 0, with the gap and normals of `c` the samples ahead.
    void d_node_obstacle_project_velocity(const NodeObstacleView &c, real_t *const v, const real_t dt);

    void d_node_obstacle_norms(const NodeObstacleView &c,
                               const ptrdiff_t         n,
                               const real_t *const     projected,
                               const real_t *const     complementarity,
                               const real_t *const     penetration,
                               real_t                 &squares,
                               real_t                 &deepest);

    // max(0, max_i x_i) over n device values.
    real_t d_max_or_zero(const ptrdiff_t n, const real_t *const x, void *const stream);

}  // namespace sfem

#endif  // SFEM_NODE_OBSTACLE_VIEW_CUDA_HPP
