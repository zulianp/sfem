#ifndef SFEM_AL_PAIR_OPS_HPP
#define SFEM_AL_PAIR_OPS_HPP

// The loops of the augmented-Lagrangian self-contact over its pairs and elements (ALSelfContactSolver): each
// calls a per-pair or per-element function of sfem_al_pair_kernels.hpp. Parallel, and independent of the
// thread count: sums over pairs go in fixed chunks, the gradient's sums over a node's pairs in slot order.

#include "sfem_al_pair_kernels.hpp"

#include <memory>
#include <utility>
#include <vector>

namespace sfem {

    /// Linearises the pairs at the path's displacement x (positions X + x) into lin (sized to pairs.size, its
    /// node slots s.nodes_per_pair()), al_linearise_pair
    void al_linearise(const ALPairs&                    pairs,
                      const ALSurfaceView&              s,
                      const real_t* const SFEM_RESTRICT X,
                      const real_t* const SFEM_RESTRICT x,
                      const real_t                      delta,
                      ALLinearised&                     lin);

    /// The Lagrangian's contact terms at y, multipliers fixed (al_energy_pair summed)
    real_t al_energy(const ALLinearised&               lin,
                     const real_t                      mu,
                     const real_t                      friction,
                     const real_t* const SFEM_RESTRICT x,
                     const real_t* const SFEM_RESTRICT xn,
                     const real_t* const SFEM_RESTRICT y);

    /// The pairs' forces F (3 per pair) and, if M3 is not null, Hessian kernels (9 per pair) at y
    /// (al_force_pair)
    void al_pair_forces(const ALLinearised&               lin,
                        const real_t                      mu,
                        const real_t                      friction,
                        const bool                        all_pairs,
                        const real_t* const SFEM_RESTRICT x,
                        const real_t* const SFEM_RESTRICT xn,
                        const real_t* const SFEM_RESTRICT y,
                        real_t* const SFEM_RESTRICT       F,
                        real_t* const SFEM_RESTRICT       M3);

    /// g += the pairs' gradient: on each node of the slots, w F of its pairs, added in slot order (pairs
    /// ascending: the same sums as adding the pairs one after the other)
    void al_gather_forces(const ALLinearised& lin, const ALSlotsView& slots, const real_t* const SFEM_RESTRICT F, real_t* const SFEM_RESTRICT g);

    /// g += the contact terms' gradient at y, M3 (if not null) the pairs' Hessian kernels: al_pair_forces
    /// added pair after pair (the reference of al_gather_forces)
    void al_gradient_and_kernels(const ALLinearised&               lin,
                                 const real_t                      mu,
                                 const real_t                      friction,
                                 const bool                        all_pairs,
                                 const real_t* const SFEM_RESTRICT x,
                                 const real_t* const SFEM_RESTRICT xn,
                                 const real_t* const SFEM_RESTRICT y,
                                 real_t* const SFEM_RESTRICT       g,
                                 real_t* const SFEM_RESTRICT       M3);

    /// Multiplier updates at y (al_update_multipliers_pair); the largest changes (normal dn, friction dt) and
    /// the active mask
    void al_update_multipliers(ALLinearised&                     lin,
                               const real_t                      mu,
                               const real_t                      friction,
                               const real_t* const SFEM_RESTRICT x,
                               const real_t* const SFEM_RESTRICT xn,
                               const real_t* const SFEM_RESTRICT y,
                               real_t* const                     dn,
                               real_t* const                     dt,
                               int* const SFEM_RESTRICT          active);

    /// Writes the multipliers back to the active set and updates the weights (al_store_multipliers_pair)
    void al_store_multipliers(const ALLinearised& lin, const int* const SFEM_RESTRICT active, const real_t Gamma, ALPairs& pairs);

    /// The active pairs' count and the smallest gap (at most 0) at y
    void al_gap_stats(const ALLinearised&               lin,
                      const int* const SFEM_RESTRICT    active,
                      const real_t* const SFEM_RESTRICT x,
                      const real_t* const SFEM_RESTRICT xn,
                      const real_t* const SFEM_RESTRICT y,
                      ptrdiff_t* const                  n_active,
                      real_t* const                     cmin);

    /// The smallest det F of the TET4 elements at the displacement x, and the count of those not positive
    real_t al_min_det_jacobian_tet4(const ptrdiff_t                   n_elements,
                                    const idx_t* const* const         elements,
                                    const real_t* const SFEM_RESTRICT Dinv,
                                    const real_t* const SFEM_RESTRICT X,
                                    const real_t* const SFEM_RESTRICT x,
                                    ptrdiff_t* const                  n_inverted);

    /// The smallest det F of the HEX8 elements at the displacement x (corners and centre), and the count of
    /// those with one not positive
    real_t al_min_det_jacobian_hex8(const ptrdiff_t                   n_elements,
                                    const idx_t* const* const         elements,
                                    const real_t* const SFEM_RESTRICT X,
                                    const real_t* const SFEM_RESTRICT x,
                                    ptrdiff_t* const                  n_inverted);

    /// The pairs' node slots by node of lin (ALSlotsView's table): the (node, slot) entries sorted, then per
    /// node in nodes its slots slot[ptr[k]] .. slot[ptr[k + 1]] - 1, ascending. A slot repeating its pair's
    /// first node is left out.
    void al_pair_slots(const ALLinearised&                    lin,
                       std::vector<std::pair<idx_t, idx_t>>& entries,
                       std::vector<idx_t>&                   nodes,
                       std::vector<count_t>&                 ptr,
                       std::vector<idx_t>&                   slot);

    /// The impacts of a CCD query worth a pair, in the query's order: vertex-face ones (v, f, vf_toi), edge-
    /// edge ones (e0, e1, ee_toi), then the typed ones, with toi < 1, less those of a vertex on its own face
    /// and of features sharing a vertex; an edge-edge pair is (min, max). Into kind, first, second, toi (room
    /// for n_vf + n_ee + typed.n); returns their count. A contact several queries see comes out once per
    /// query, with the same key: the active set's merge keeps one.
    ptrdiff_t al_filter_impacts(const ALSurfaceView&              s,
                                const ptrdiff_t                   n_vf,
                                const idx_t* const SFEM_RESTRICT  v,
                                const idx_t* const SFEM_RESTRICT  f,
                                const real_t* const SFEM_RESTRICT vf_toi,
                                const ptrdiff_t                   n_ee,
                                const idx_t* const SFEM_RESTRICT  e0,
                                const idx_t* const SFEM_RESTRICT  e1,
                                const real_t* const SFEM_RESTRICT ee_toi,
                                int* const SFEM_RESTRICT          kind,
                                idx_t* const SFEM_RESTRICT        first,
                                idx_t* const SFEM_RESTRICT        second,
                                real_t* const SFEM_RESTRICT       toi,
                                const ALTypedImpacts&             typed = ALTypedImpacts());

    /// Algorithm 3 of the paper: of the n impacts (kind, first, second, toi) not in old, those that are the
    /// earliest impact of one of their vertices (each vertex's time capped at vertex_cap; all_impacts: all
    /// of them) join the active set, then the pairs of old with weight below 0.01 leave it. Returns the new
    /// set, sorted by key, and in *added the count joined. vertex_toi: room for the surface's vertices.
    /// The pairs of old among the impacts regain weight 1 (in old), so they stay.
    std::shared_ptr<ALPairs> al_merge_active_set(ALPairs&                          old,
                                                 const ALSurfaceView&              s,
                                                 const ptrdiff_t                   n,
                                                 const int* const SFEM_RESTRICT    kind,
                                                 const idx_t* const SFEM_RESTRICT  first,
                                                 const idx_t* const SFEM_RESTRICT  second,
                                                 const real_t* const SFEM_RESTRICT toi,
                                                 const real_t                      vertex_cap,
                                                 const bool                        all_impacts,
                                                 const ptrdiff_t                   n_vertices,
                                                 real_t* const SFEM_RESTRICT       vertex_toi,
                                                 ptrdiff_t* const                  added);

}  // namespace sfem

#endif  // SFEM_AL_PAIR_OPS_HPP
