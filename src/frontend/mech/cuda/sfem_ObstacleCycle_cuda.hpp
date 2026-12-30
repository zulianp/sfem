#ifndef SFEM_OBSTACLE_CYCLE_CUDA_HPP
#define SFEM_OBSTACLE_CYCLE_CUDA_HPP

#include "sfem_obstacle_cycle_kernels.hpp"

namespace sfem {

    /// The loops of ObstacleCycle for arrays on the device, those of CycleCorners and the points with their rows, too.
    void   d_cycle_sample(const CycleContact        &c,
                          const real_t *const        gap,
                          const real_t *const *const normals,
                          const mask_t *const        constrained,
                          real_t *const              g);
    void   d_cycle_add_forces(const CycleContact &c, const real_t scale, real_t *const g);
    void   d_cycle_balance(const CycleContact &c, const bool none, real_t *const g);
    void   d_cycle_clip(const CycleContact &c, real_t *const step);
    void   d_cycle_settle(const CycleContact &c, const real_t *const g);
    void   d_cycle_hold(const CycleContact &c, real_t *const held);
    void   d_cycle_springs(const CycleContact &c, real_t *const blocks, real_t *const stiffness);
    double d_cycle_energy(const CycleContact &c);

    /// Asks whether an element of `count` sets of them collapses. The answer is there after the next wait for the default
    /// stream, the one d_cycle_collapsed is asked for or another.
    void d_cycle_ask_collapses(const CycleCorners *const  corners,
                               const int                  count,
                               const geom_t *const *const points,
                               const real_t *const        u,
                               const real_t *const        v);
    bool d_cycle_collapsed(const bool wait);

}  // namespace sfem

#endif  // SFEM_OBSTACLE_CYCLE_CUDA_HPP
