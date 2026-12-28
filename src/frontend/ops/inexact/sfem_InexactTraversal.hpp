#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "element_share.hpp"
#include "macro_lattice.hpp"
#include "packed_thread_scratch.hpp"
#include "sfem_InexactElement.hpp"
#include "sfem_InexactInterface.hpp"
#include "sfem_base.hpp"

// The traversals are the threads of a region (sfem_TeamOperator.hpp): each takes its share and
// waits where the next phase reads what the others wrote; on return its share of the rows is
// complete.

namespace sfem {
    namespace inexact {

        /// out[node] += value for a node's components, in one piece where another thread may add to it too.
        template <int D>
        static SFEM_INLINE void add_to_node(const bool shared, const real_t *const RSTR value, const int stride, real_t *const RSTR out) {
            if (shared) {
                for (int c = 0; c < D; ++c) {
#pragma omp atomic update
                    out[c] += value[c * stride];
                }
            } else {
                for (int c = 0; c < D; ++c) out[c] += value[c * stride];
            }
        }

        /// Traversal by elements: `out += A h` over the elements [element_begin, element_end) of one block.
        /// The threads take their shares of them (codegen::ElementShare) and add to the nodes they share
        /// with atomic additions. A share is walked by store blocks (VS elements each), a block it cuts in the
        /// part inside it. The threads write anywhere, so it ends on a barrier.
        template <class Store, typename tau>
        void team_apply_elements(const Team               &team,
                                 const Store              &st,
                                 const ptrdiff_t           element_begin,
                                 const ptrdiff_t           element_end,
                                 const idx_t *const *const elements,
                                 const SharedNodes        &shared,
                                 const ptrdiff_t           stride,
                                 const real_t *const RSTR  h,
                                 real_t *const RSTR        out) {
            using El                = typename Store::Element;
            static constexpr int VS = Store::VS;
            static constexpr int N  = El::N;
            static constexpr int D  = El::DIM;

            const codegen::ElementShare share(element_begin, element_end, shared.threads, shared.marks);
            for (ptrdiff_t evb = share.begin; evb < share.end; evb = (evb / VS + 1) * VS) {
                const int ne = (int)(std::min<ptrdiff_t>((evb / VS + 1) * VS, share.end) - evb);
                real_t    bh[D][N][VS];
                for (int s = 0; s < N; ++s) {
                    const idx_t *const RSTR nodes = elements[ElementTables<El>::shape_node(s)] + evb;
#pragma omp simd
                    for (int lane = 0; lane < ne; ++lane) {
                        const ptrdiff_t at = (ptrdiff_t)nodes[lane] * stride;
                        for (int c = 0; c < D; ++c) bh[c][s][lane] = h[at + c];
                    }
                }
                real_t bout[D][N][VS];
                st.template block<tau>(evb, ne, bh, bout);
                for (int s = 0; s < N; ++s) {
                    const idx_t *const RSTR nodes = elements[ElementTables<El>::shape_node(s)] + evb;
                    for (int lane = 0; lane < ne; ++lane) {
                        const ptrdiff_t node = nodes[lane];
                        add_to_node<D>(share.shares(node), &bout[0][s][lane], N * VS, out + node * stride);
                    }
                }
            }
            team.barrier();
        }

        /// The same over the macro elements of a semi-structured block of `level`: the values of the lattice's
        /// nodes are gathered once per macro element, and added once.  `stores` are the micro elements', in the
        /// order each_shape visits them.
        template <class Store, typename tau>
        void team_apply_macro_elements(const Team                         &team,
                                       const std::unique_ptr<Store> *const stores,
                                       const int                           level,
                                       const ptrdiff_t                     element_begin,
                                       const ptrdiff_t                     element_end,
                                       const idx_t *const *const           elements,
                                       const SharedNodes                  &shared,
                                       const ptrdiff_t                     stride,
                                       const real_t *const RSTR            h,
                                       real_t *const RSTR                  out) {
            using El                = typename Store::Element;
            using Lattice           = typename LatticeOf<El>::type;
            static constexpr int VS = Store::VS;
            static constexpr int N  = El::N;
            static constexpr int D  = El::DIM;

            const int          n_nodes = Lattice::n_nodes(level);
            real_t *const RSTR ph      = codegen::thread_scratch<real_t>(0, (size_t)n_nodes * D * VS);
            real_t *const RSTR po      = codegen::thread_scratch<real_t>(1, (size_t)n_nodes * D * VS);

            const codegen::ElementShare share(element_begin, element_end, shared.threads, shared.marks);
            for (ptrdiff_t evb = share.begin; evb < share.end; evb = (evb / VS + 1) * VS) {
                const int ne = (int)(std::min<ptrdiff_t>((evb / VS + 1) * VS, share.end) - evb);
                idx_t     repeated[VS];
                for (int k = 0; k < n_nodes; ++k) {
                    const idx_t *const RSTR nodes = codegen::whole_block<VS>(elements[k] + evb, ne, repeated);
                    real_t *const RSTR      to    = ph + (size_t)k * D * VS;
                    for (int lane = 0; lane < VS; ++lane) {
                        const ptrdiff_t at = (ptrdiff_t)nodes[lane] * stride;
                        for (int c = 0; c < D; ++c) to[c * VS + lane] = h[at + c];
                    }
                }
                for (size_t i = 0; i < (size_t)n_nodes * D * VS; ++i) po[i] = 0;

                int micro = 0;
                each_shape<El>(level, [&](const auto, const auto &micro_elements) {
                    micro_elements([&](const auto &at) {
                        real_t bh[D][N][VS], bout[D][N][VS];
                        for (int s = 0; s < N; ++s)
                            for (int c = 0; c < D; ++c)
#pragma omp simd
                                for (int lane = 0; lane < VS; ++lane) bh[c][s][lane] = ph[((size_t)at[s] * D + c) * VS + lane];
                        stores[micro++]->template block<tau>(evb, ne, bh, bout);
                        for (int s = 0; s < N; ++s)
                            for (int c = 0; c < D; ++c)
#pragma omp simd
                                for (int lane = 0; lane < ne; ++lane) po[((size_t)at[s] * D + c) * VS + lane] += bout[c][s][lane];
                    });
                });

                Lattice::nodes(level, [&](const int k, const bool inside) {
                    for (int lane = 0; lane < ne; ++lane) {
                        const ptrdiff_t node = elements[k][evb + lane];
                        add_to_node<D>(!inside && share.shares(node), po + (size_t)k * D * VS + lane, VS, out + node * stride);
                    }
                });
            }
            team.barrier();
        }

        /// One pack of the two-pass traversal: gathered into the thread's scratch (ph, po),
        /// accumulated there, its owned nodes written, its ghost contributions parked.
        template <class Store, typename tau>
        SFEM_INLINE void packed_pack(const Store             &st,
                                     const PackedView        &pk,
                                     const ptrdiff_t          nelements,
                                     const ptrdiff_t          stride,
                                     const real_t *const RSTR h,
                                     real_t *const RSTR       out,
                                     real_t *const RSTR       ph,
                                     real_t *const RSTR       po,
                                     const ptrdiff_t          pack) {
            using El                = typename Store::Element;
            static constexpr int VS = Store::VS;
            static constexpr int N  = El::N;
            static constexpr int D  = El::DIM;
            const ptrdiff_t      G  = pk.n_ghost_entries;
            const ptrdiff_t e_start = pack * pk.n_elements_per_pack;
            const ptrdiff_t e_end   = std::min(nelements, (pack + 1) * pk.n_elements_per_pack);
            const ptrdiff_t own0    = pk.owned_nodes_ptr[pack];
            const ptrdiff_t n_own   = pk.owned_nodes_ptr[pack + 1] - own0;
            const ptrdiff_t g0      = pk.ghost_ptr[pack];
            const ptrdiff_t n_ghost = pk.ghost_ptr[pack + 1] - g0;
            for (ptrdiff_t k = 0; k < D * (n_own + n_ghost); ++k) po[k] = 0;
            for (ptrdiff_t k = 0; k < n_own; ++k)
                for (int c = 0; c < D; ++c) ph[D * k + c] = h[(own0 + k) * stride + c];
            for (ptrdiff_t k = 0; k < n_ghost; ++k) {
                const ptrdiff_t g = (ptrdiff_t)pk.ghost_idx[g0 + k] * stride;
                for (int c = 0; c < D; ++c) ph[D * (n_own + k) + c] = h[g + c];
            }
            // Packs need not start on a store block: blocks are cut at multiples of VS so
            // that none straddles two store blocks.
            for (ptrdiff_t evb = e_start; evb < e_end;) {
                const ptrdiff_t room = (ptrdiff_t)VS - evb % VS;
                const int       ne   = (int)std::min(e_end - evb, room);
                uint16_t        bev[N][VS];
                real_t          bh[D][N][VS];
                for (int s = 0; s < N; ++s) {
                    const uint16_t *const RSTR nodes = pk.elements[ElementTables<El>::shape_node(s)];
#pragma omp simd
                    for (int lane = 0; lane < ne; ++lane) {
                        const uint16_t v = nodes[evb + lane];
                        bev[s][lane]     = v;
                        // The node's offset once, in ptrdiff_t: the components are then
                        // constant offsets from it.  `D * v + c` in int has gcc build a
                        // sign-extended index vector per component and move every lane
                        // out of it (TET4 f16 points on Grace: the traversal 9% slower).
                        const ptrdiff_t at = D * (ptrdiff_t)v;
                        for (int c = 0; c < D; ++c) bh[c][s][lane] = ph[at + c];
                    }
                }
                real_t bout[D][N][VS];
                st.template block<tau>(evb, ne, bh, bout);
                for (int s = 0; s < N; ++s)
                    for (int lane = 0; lane < ne; ++lane) {
                        const ptrdiff_t at = D * (ptrdiff_t)bev[s][lane];
                        for (int c = 0; c < D; ++c) po[at + c] += bout[c][s][lane];
                    }
                evb += ne;
            }
            for (int c = 0; c < D; ++c) {
                for (ptrdiff_t k = 0; k < n_own; ++k) out[(own0 + k) * stride + c] += po[D * k + c];
                for (ptrdiff_t k = 0; k < n_ghost; ++k) pk.ghost_buf[c * G + g0 + k] = po[D * (n_own + k) + c];
            }
        }

        /// The packed layout's two-pass traversal: each pack gathers its owned and ghost nodes
        /// into the thread's scratch, accumulates there without atomics, writes its owned nodes,
        /// and parks its ghost contributions; after a barrier a second pass reduces the ghosts,
        /// each destination's in the order the reduce rows fix.  Deterministic.  The scratch is
        /// node-major -- a node's components in one cache line for the gather and the scatter --
        /// and kept per thread across calls (measured against component-major scratch allocated
        /// per call: 5-15% faster on Grace).  The team's rows are the mesh's nodes times `stride`.
        ///
        /// The packs go to the threads one at a time: they carry uneven work, and on Grace (72
        /// threads, 2.7M dofs) that is 5-17% faster than a static share for every point and
        /// element-matrix encoding on TET4, TET10 and HEX8; it also lets a thread that starts late
        /// (under MPI the one that sends) take fewer.  Each thread then reduces the ghosts of its
        /// own rows -- the reduce rows are sorted by destination, so its nodes are one run -- and
        /// needs no barrier after: as fast as a static share of the reduce rows with a barrier
        /// after it (the CVFEM spike's), and 2-5% faster on TET10 points.
        template <class Store, typename tau>
        void team_apply_packed(const Team              &team,
                               const Store             &st,
                               const PackedView        &pk,
                               const ptrdiff_t          nelements,
                               const ptrdiff_t          stride,
                               const real_t *const RSTR h,
                               real_t *const RSTR       out) {
            using El                   = typename Store::Element;
            static constexpr int D     = El::DIM;
            const ptrdiff_t      M     = pk.max_nodes_per_pack;
            const ptrdiff_t      G     = pk.n_ghost_entries;

            {
                real_t *const RSTR ph = codegen::thread_scratch<real_t>(0, (size_t)D * M);
                real_t *const RSTR po = codegen::thread_scratch<real_t>(1, (size_t)D * M);
#pragma omp for schedule(dynamic, 1) nowait
                for (ptrdiff_t pack = 0; pack < pk.n_packs; ++pack)
                    packed_pack<Store, tau>(st, pk, nelements, stride, h, out, ph, po, pack);
            }
            team.barrier();

            // The reduce rows are sorted by destination: the calling thread's nodes are one run.
            const idx_t *const dests = pk.ghost_reduce_dest;
            const ptrdiff_t    first = std::lower_bound(dests, dests + pk.n_ghost_reduce_rows, (idx_t)(team.begin / stride)) - dests;
            const ptrdiff_t    last  = std::lower_bound(dests, dests + pk.n_ghost_reduce_rows, (idx_t)(team.end / stride)) - dests;
            for (ptrdiff_t row = first; row < last; ++row) {
                const ptrdiff_t dest = pk.ghost_reduce_dest[row];
                for (int c = 0; c < D; ++c) {
                    real_t sum = 0;
                    for (ptrdiff_t j = pk.ghost_reduce_ptr[row]; j < pk.ghost_reduce_ptr[row + 1]; ++j)
                        sum += pk.ghost_buf[c * G + pk.ghost_reduce_idx[j]];
                    out[dest * stride + c] += sum;
                }
            }
        }

    }  // namespace inexact
}  // namespace sfem
