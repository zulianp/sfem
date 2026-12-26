#ifndef SFEM_AL_PAIR_OPS_CUDA_HPP
#define SFEM_AL_PAIR_OPS_CUDA_HPP

// The device side of the augmented-Lagrangian self-contact's loops (sfem_ALPairOps.hpp): the same per-pair
// and per-element functions (sfem_al_pair_kernels.hpp) in kernels ordered on `stream`. Every pointer is
// device memory, the views' rows included. A function returning a value (or a count) waits for its kernels.
//
// Sums are deterministic: the blocks depend on the size alone, and their partial sums are added on the host in
// order. They are not the host loops' sums to the bit. Maxima, minima, counts, the node slots and the active
// set are the host's exactly.

#include "sfem_ALPairs.hpp"
#include "sfem_al_pair_kernels.hpp"

#include <cstddef>
#include <memory>

namespace sfem {

    /// Grow-only device scratch for the pair bookkeeping (sorts, scans, compaction), kept between calls
    class ALDeviceScratch {
    public:
        static constexpr int SLOTS = 10;

        ALDeviceScratch() = default;
        ALDeviceScratch(const ALDeviceScratch&)            = delete;
        ALDeviceScratch& operator=(const ALDeviceScratch&) = delete;
        ~ALDeviceScratch();

        /// Slot `slot`'s memory, at least `bytes` (its contents are lost when it grows)
        void*  get(const int slot, const size_t bytes);
        size_t bytes() const;

    private:
        void*  p_[SLOTS]{};
        size_t n_[SLOTS]{};
    };

    /// The node slots of a linearisation on the device (ALSlotsView's table), its buffers grown as needed
    struct ALDeviceSlots {
        ptrdiff_t             rows{0};
        ptrdiff_t             entries{0};
        SharedBuffer<idx_t>   nodes;
        SharedBuffer<count_t> ptr;
        SharedBuffer<idx_t>   slot;

        ALSlotsView view() const;
        size_t      bytes() const;
    };

    /// Waits for the work on stream
    void d_al_synchronize(void* const stream);

    /// to.* = from.* for the first from.size pairs
    void d_al_copy_pairs(const ALPairsView& from, const ALPairsView& to, void* const stream);

    void d_al_linearise(const ALPairsView&   pairs,
                        const ALSurfaceView& s,
                        const real_t* const  X,
                        const real_t* const  x,
                        const real_t         delta,
                        const ALLinView&     lin,
                        void* const          stream);

    real_t d_al_energy(const ALLinView&    lin,
                       const real_t        mu,
                       const real_t        friction,
                       const real_t* const x,
                       const real_t* const xn,
                       const real_t* const y,
                       void* const         stream);

    void d_al_pair_forces(const ALLinView&    lin,
                          const real_t        mu,
                          const real_t        friction,
                          const bool          all_pairs,
                          const real_t* const x,
                          const real_t* const xn,
                          const real_t* const y,
                          real_t* const       F,
                          real_t* const       M3,
                          void* const         stream);

    /// g += the pairs' gradient, each node its slots' w F in slot order (al_gather_forces)
    void d_al_gather_forces(const ALLinView& lin, const ALSlotsView& slots, const real_t* const F, real_t* const g, void* const stream);

    /// y += C x on the free dofs, C the pairs' Hessian (block (a, b) of pair p: w_a w_b M3_p, free dofs only):
    /// each node gathers w_a M3_p sum_b w_b x_b over its slots in slot order, in one kernel. fixed: 1 per
    /// prescribed dof. In the same launch, y_d = x_d on the n_fixed_dofs dofs of fixed_dofs (the prescribed
    /// rows the identity, d_al_fixed_dofs' list), with or without pairs.
    void d_al_pair_apply(const ALLinView&    lin,
                         const ALSlotsView&  slots,
                         const real_t* const M3,
                         const char* const   fixed,
                         const idx_t* const  fixed_dofs,
                         const ptrdiff_t     n_fixed_dofs,
                         const real_t* const x,
                         real_t* const       y,
                         void* const         stream);

    /// The fixed dofs as a list (ascending) into out, grown as needed; returns their number. Waits for stream.
    ptrdiff_t d_al_fixed_dofs(const ptrdiff_t n, const char* const fixed, ALDeviceScratch& scratch, SharedBuffer<idx_t>& out, void* const stream);

    /// D (6 per node, xx xy xz yy yz zz) += the pairs' diagonal blocks w_a^2 M3_p, in slot order; then the
    /// prescribed dofs' rows and columns the identity (every node)
    void d_al_pair_block_diag(const ALLinView&    lin,
                              const ALSlotsView&  slots,
                              const real_t* const M3,
                              const ptrdiff_t     n_nodes,
                              const char* const   fixed,
                              real_t* const       D,
                              void* const         stream);

    /// D (6 per node) = the diagonal blocks of single-precision BSR values (3 x 3 blocks, the rows of n_nodes
    /// nodes through rowptr, empty outside a window); a node without stored rows keeps its own
    void d_al_extract_block_diag(const ptrdiff_t      n_nodes,
                                 const count_t* const rowptr,
                                 const idx_t* const   colidx,
                                 const float* const   values,
                                 real_t* const        D,
                                 void* const          stream);

    /// D's diagonal entries += diag (3 per node)
    void d_al_block_diag_add_diagonal(const ptrdiff_t n_nodes, const real_t* const diag, real_t* const D, void* const stream);

    /// al_make_positive_definite of every node's block
    void d_al_make_positive_definite(const ptrdiff_t n_nodes, real_t* const D, void* const stream);

    void d_al_update_multipliers(const ALLinView&    lin,
                                 const real_t        mu,
                                 const real_t        friction,
                                 const real_t* const x,
                                 const real_t* const xn,
                                 const real_t* const y,
                                 real_t* const       dn,
                                 real_t* const       dt,
                                 int* const          active,
                                 void* const         stream);

    void d_al_store_multipliers(const ALLinView& lin, const int* const active, const real_t Gamma, const ALPairsView& pairs, void* const stream);

    void d_al_gap_stats(const ALLinView&    lin,
                        const int* const    active,
                        const real_t* const x,
                        const real_t* const xn,
                        const real_t* const y,
                        ptrdiff_t* const    n_active,
                        real_t* const       cmin,
                        void* const         stream);

    real_t d_al_min_det_jacobian_tet4(const ptrdiff_t           n_elements,
                                      const idx_t* const* const elements,
                                      const real_t* const       Dinv,
                                      const real_t* const       X,
                                      const real_t* const       x,
                                      ptrdiff_t* const          n_inverted,
                                      void* const               stream);

    real_t d_al_min_det_jacobian_hex8(const ptrdiff_t           n_elements,
                                      const idx_t* const* const elements,
                                      const real_t* const       X,
                                      const real_t* const       x,
                                      ptrdiff_t* const          n_inverted,
                                      void* const               stream);

    /// The surface's positions X + x0 and X + x1 at its vertices (to_body: their body nodes), SoA (p0, p1: 3 rows)
    void d_al_surface_positions(const ptrdiff_t      n_vertices,
                                const idx_t* const   to_body,
                                const real_t* const  X,
                                const real_t* const  x0,
                                const real_t* const  x1,
                                real_t* const* const p0,
                                real_t* const* const p1,
                                void* const          stream);

    /// The surface's edge-face crossings at X + u (ALSelfContactSolver::intersections on the device: the same
    /// sweep along the axis of the largest variance of the faces' box centres, the same exact tests, tol for
    /// triangles and qtol for quads); edges sharing a vertex with the face are left out
    ptrdiff_t d_al_count_crossings(const ALSurfaceView& s,
                                   const ptrdiff_t      n_faces,
                                   const ptrdiff_t      n_edges,
                                   const real_t* const  X,
                                   const real_t* const  u,
                                   const real_t         tol,
                                   const real_t         qtol,
                                   ALDeviceScratch&     scratch,
                                   void* const          stream);
    /// max_i |x_i|
    real_t d_al_max_abs(const ptrdiff_t n, const real_t* const x, void* const stream);

    /// max over the nodes of |z_v - x_v| (3 per node)
    real_t d_al_max_distance(const ptrdiff_t n_nodes, const real_t* const z, const real_t* const x, void* const stream);

    /// max_i |a_i - b_i|
    real_t d_al_max_abs_diff(const ptrdiff_t n, const real_t* const a, const real_t* const b, void* const stream);

    /// x_i += alpha (xh_i - x_i); returns max_i |xh_i - x_i| after the move
    real_t d_al_move_toward(const ptrdiff_t n, real_t* const x, const real_t* const xh, const real_t alpha, void* const stream);

    /// num = (d - dp) . dp, den = dp . dp
    void d_al_secant(const ptrdiff_t n, const real_t* const d, const real_t* const dp, real_t* const num, real_t* const den, void* const stream);

    /// g_i = 0 where fixed_i; returns |g|
    real_t d_al_zero_fixed_norm(const ptrdiff_t n, const char* const fixed, real_t* const g, void* const stream);

    /// y_i = x_i on the fixed dofs (the prescribed rows of an operator the identity)
    void d_al_copy_fixed(const ptrdiff_t n, const char* const fixed, const real_t* const x, real_t* const y, void* const stream);

    /// The symmetric elimination of the fixed dofs in single-precision BSR values (3 x 3 blocks, the
    /// rows of n_nodes nodes through rowptr, empty outside a window): every entry in a fixed row or
    /// column 0, a fixed dof's diagonal entry 1
    void d_al_eliminate_fixed_bsr(const ptrdiff_t      n_nodes,
                                  const count_t* const rowptr,
                                  const idx_t* const   colidx,
                                  const char* const    fixed,
                                  float* const         values,
                                  void* const          stream);

    /// fixed_i = (constrained_i != 0)
    void d_al_fixed_from_values(const ptrdiff_t n, const real_t* const constrained, char* const fixed, void* const stream);

    /// The largest diagonal entry of the nodes' symmetric blocks D (6 per node, xx xy xz yy yz zz), at least 0
    real_t d_al_max_block_diagonal(const ptrdiff_t n_nodes, const real_t* const D, void* const stream);

    /// min(init, min_i x_i)
    real_t d_al_min(const ptrdiff_t n, const real_t* const x, const real_t init, void* const stream);

    /// max(init, max_i x_i)
    real_t d_al_max(const ptrdiff_t n, const real_t* const x, const real_t init, void* const stream);

    /// The entries x_i > 0
    ptrdiff_t d_al_count_positive(const ptrdiff_t n, const real_t* const x, void* const stream);

    /// The node slots of lin (al_pair_slots): a stable radix sort of the (node, slot) entries by node, then their runs
    void d_al_pair_slots(const ALLinView& lin, const ptrdiff_t n_nodes, ALDeviceSlots& out, ALDeviceScratch& scratch, void* const stream);

    /// al_filter_impacts, in the same order; returns the count
    ptrdiff_t d_al_filter_impacts(const ALSurfaceView& s,
                                  const ptrdiff_t      n_vf,
                                  const idx_t* const   v,
                                  const idx_t* const   f,
                                  const real_t* const  vf_toi,
                                  const ptrdiff_t      n_ee,
                                  const idx_t* const   e0,
                                  const idx_t* const   e1,
                                  const real_t* const  ee_toi,
                                  int* const           kind,
                                  idx_t* const         first,
                                  idx_t* const         second,
                                  real_t* const        toi,
                                  ALDeviceScratch&     scratch,
                                  void* const          stream,
                                  const ALTypedImpacts& typed = ALTypedImpacts());

    /// al_merge_active_set on the device (old a device set; the result one too): the vertices' earliest times by
    /// atomic minima, the joining pairs sorted by their key and made unique, then merged with the kept ones by
    /// their ranks. The same set, in the same order.
    std::shared_ptr<ALPairs> d_al_merge_active_set(ALPairs&             old,
                                                   const ALSurfaceView& s,
                                                   const ptrdiff_t      n,
                                                   const int* const     kind,
                                                   const idx_t* const   first,
                                                   const idx_t* const   second,
                                                   const real_t* const  toi,
                                                   const bool           all_impacts,
                                                   const ptrdiff_t      n_vertices,
                                                   real_t* const        vertex_toi,
                                                   ptrdiff_t* const     added,
                                                   ALDeviceScratch&     scratch,
                                                   void* const          stream);

}  // namespace sfem

#endif  // SFEM_AL_PAIR_OPS_CUDA_HPP
