#ifndef BOUNDARY_CONDITION_INCORE_CUDA_H
#define BOUNDARY_CONDITION_INCORE_CUDA_H

#include <stddef.h>
#include <vector>

#include "boundary_condition.hpp"
#include "sfem_base.hpp"

namespace sfem {
    /// The condition with its indices and values copied to the device (d_destroy_conditions frees them).
    boundary_condition_t to_device(const boundary_condition_t &host);

    /// The device bsr_constraint_nodes_to_identity_vec (dirichlet.hpp): the rows of `component` at
    /// the nodes, of BSR values of type V, diag_value on the diagonal and zero elsewhere.
    template <typename V>
    int d_bsr_constraint_nodes_to_identity_vec(const ptrdiff_t                    n_dirichlet_nodes,
                                               const idx_t *const SFEM_RESTRICT   dirichlet_nodes,
                                               const int                          block_size,
                                               const int                          component,
                                               const real_t                       diag_value,
                                               const count_t *const SFEM_RESTRICT rowptr,
                                               const idx_t *const SFEM_RESTRICT   colidx,
                                               V *const SFEM_RESTRICT             values,
                                               void *const                        stream);

    /// The buffers of d_constraint_objective_vec_steps, owned by the caller and grown only when too
    /// small: the line search evaluates the merit every trial step, and an allocation per evaluation
    /// stalls on a GH200 node (cudaMallocAsync up to hundreds of milliseconds while the processes on
    /// the other GPUs allocate).  The device buffers are stream-ordered (a cudaFree would wait for the
    /// whole device, NCCL's kernels included).  Released by d_constraint_objective_scratch_destroy.
    struct ConstraintObjectiveScratch {
        real_t             *d_steps{nullptr};    ///< the step lengths, on the device
        real_t             *d_partial{nullptr};  ///< the blocks' sums per step, on the device
        std::vector<real_t> h_partial;           ///< their copy on the host
        int                 steps_capacity{0};
        ptrdiff_t           partial_capacity{0};
        void               *stream{nullptr};     ///< the stream the device buffers are ordered on
    };
    void d_constraint_objective_scratch_destroy(ConstraintObjectiveScratch *scratch);

    /// out[s] += 1/2 sum over the nodes of (x_i + steps[s] h_i - v_i)^2, v_i the node's entry of
    /// `values` or, when that is null, `value`; h null: x alone.  x, h, values and the nodes on the
    /// device, steps and out on the host (the host constraint_objective_nodes_to_value(s)_vec_steps).
    int d_constraint_objective_vec_steps(const ptrdiff_t                   n_dirichlet_nodes,
                                         const idx_t *const SFEM_RESTRICT  dirichlet_nodes,
                                         const int                         block_size,
                                         const int                         component,
                                         const real_t                      value,
                                         const real_t *const SFEM_RESTRICT values,
                                         const real_t *const SFEM_RESTRICT x,
                                         const real_t *const SFEM_RESTRICT h,
                                         const int                         nsteps,
                                         const real_t *const               steps,
                                         real_t *const                     out,
                                         ConstraintObjectiveScratch       *scratch,
                                         void *const                       stream);

    /// Up to `capacity` conditions' nodes and components, passed to one kernel by value.
    struct ConstraintNodesBatch {
        static constexpr int capacity = 8;
        int                  count{0};
        ptrdiff_t            offset[capacity + 1]{0};  // condition c's nodes are entries offset[c] .. offset[c + 1]
        const idx_t         *nodes[capacity]{};
        int                  component[capacity]{};
        const real_t        *values[capacity]{};  // one per node, or null: `value` at all of them
        real_t               value[capacity]{};
    };

    /// d_constraint_nodes_copy_vec for every condition of the batch, in one launch.
    void d_constraint_nodes_copy_vec_batch(const ConstraintNodesBatch &batch,
                                           const int                   block_size,
                                           const real_t               *source,
                                           real_t                     *dest,
                                           void *const                 stream);

    /// x_i = v_i at the nodes of every condition of the batch, in one launch. No entry may be in two of them
    /// with different values.
    void d_constraint_nodes_to_values_vec_batch(const ConstraintNodesBatch &batch, const int block_size, real_t *x, void *const stream);

    /// g_i = x_i - v_i at the same entries.
    void d_constraint_gradient_nodes_to_values_vec_batch(const ConstraintNodesBatch &batch,
                                                         const int                   block_size,
                                                         const real_t               *x,
                                                         real_t                     *g,
                                                         void *const                 stream);
}  // namespace sfem

#ifdef __cplusplus
extern "C" {
#endif

void d_constraint_nodes_copy_vec(const ptrdiff_t n_dirichlet_nodes,
                                 const idx_t    *dirichlet_nodes,
                                 const int       block_size,
                                 const int       component,
                                 const real_t   *source,
                                 real_t         *dest,
                                 void *const     stream);

void d_copy_at_dirichlet_nodes_vec(const int                         n_conditions,
                                   const boundary_condition_t *const cond,
                                   const int                         block_size,
                                   const real_t *const               in,
                                   real_t *const                     out,
                                   void *const                       stream);

void d_constraint_nodes_to_value_vec(const ptrdiff_t n_dirichlet_nodes,
                                     const idx_t    *dirichlet_nodes,
                                     const int       block_size,
                                     const int       component,
                                     const real_t    value,
                                     real_t         *values,
                                     void *const     stream);

void d_constraint_nodes_to_values_vec(const ptrdiff_t n_dirichlet_nodes,
                                      const idx_t    *dirichlet_nodes,
                                      const int       block_size,
                                      const int       component,
                                      const real_t   *dirichlet_values,
                                      real_t         *values,
                                      void *const     stream);

void d_apply_dirichlet_condition_vec(const int                         n_conditions,
                                     const boundary_condition_t *const cond,
                                     const int                         block_size,
                                     real_t *const                     x,
                                     void *const                       stream);

void d_constraint_gradient_nodes_to_value_vec(const ptrdiff_t                   n_dirichlet_nodes,
                                              const idx_t                      *dirichlet_nodes,
                                              const int                         block_size,
                                              const int                         component,
                                              const real_t                      value,
                                              const real_t *const SFEM_RESTRICT x,
                                              real_t *const SFEM_RESTRICT       g,
                                              void *const                       stream);

void cu_crs_constraint_nodes_to_identity_vec(const ptrdiff_t                    n_dirichlet_nodes,
                                             const idx_t *const SFEM_RESTRICT   dirichlet_nodes,
                                             const int                          block_size,
                                             const int                          component,
                                             const real_t                       diag_value,
                                             const count_t *const SFEM_RESTRICT rowptr,
                                             const idx_t *const SFEM_RESTRICT   colidx,
                                             real_t *const SFEM_RESTRICT        values,
                                             void *const                        stream);

void d_destroy_conditions(const int n_conditions, boundary_condition_t *cond);

#ifdef __cplusplus
}
#endif
#endif  // BOUNDARY_CONDITION_INCORE_CUDA_H
