#ifndef SFEM_NODE_BOUNDS_CUDA_HPP
#define SFEM_NODE_BOUNDS_CUDA_HPP

#include "sfem_node_bounds.hpp"

namespace sfem {

    /// Those of sfem_node_bounds.hpp for arrays on the device.
    void             d_node_bounds_set(NodeBounds                &b,
                                       const real_t *const *const normals,
                                       const real_t *const        gap,
                                       const mask_t *const        mask,
                                       const real_t *const        lift);
    void             d_node_bounds_clip(const NodeBounds &b, const real_t *const x, real_t *const d);
    NodeBounds::Held d_node_bounds_hold(NodeBounds &b, const real_t *const x, const real_t *const g, real_t *const free);
    void             d_node_bounds_block(NodeBounds &b, const real_t *const x, const real_t *const d, const real_t reach);
    void             d_node_bounds_block_held(NodeBounds &b);
    void             d_node_bounds_remove_held(const NodeBounds &b, real_t *const r);
    real_t           d_node_bounds_first_bound(const NodeBounds &b, const real_t *const x, const real_t *const d);
    void             d_hold_normals(const HeldNormals &held, const float *const free_blocks, float *const blocks);

}  // namespace sfem

#endif  // SFEM_NODE_BOUNDS_CUDA_HPP
