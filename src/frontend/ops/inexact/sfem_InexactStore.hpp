#pragma once

#include <algorithm>
#include <cstddef>
#include <map>
#include <memory>
#include <string>
#include <type_traits>

#include "sfem_InexactInterface.hpp"
#include "sfem_InexactOptions.hpp"
#include "sfem_InexactSetup.hpp"
#include "sfem_QuantBSRStore.hpp"
#include "sfem_aliases.hpp"
#include "sfem_blas_factory.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_cuda_QuantBSRStore.hpp"
#endif

namespace sfem {

    namespace inexact {

        /// The host lane width: a block of elements is one store block (16 for int8 to vectorise;
        /// 8 cripples it, RESULTS_QP.md).
        static constexpr int HOST_VS = 16;

        /// Evaluates a material's tangent from the state into a store of its layout.
        template <class Layout>
        using TangentSetup = void (*)(TangentSink<Layout, HOST_VS> &store, const SetupInput &input);

        /// The host store the options ask for, on `nelements` elements, the macro elements of a semi-structured
        /// block where `level` is above 0.  Defined in
        /// sfem_InexactTangentStore.hpp and compiled once per layout, for all the materials, by the
        /// generated reference/inexact_<element>_<packing>_store.cpp.
        template <class Layout>
        std::unique_ptr<InexactStore> create_tangent_store(const ptrdiff_t            nelements,
                                                           const int                  level,
                                                           const InexactOptions      &options,
                                                           const TangentSetup<Layout> setup);

        /// The same for a generated unit `M`.
        template <class M>
        std::unique_ptr<InexactStore> create_store(const ptrdiff_t nelements, const int level, const InexactOptions &options) {
            return create_tangent_store<LayoutOf<M>>(nelements, level, options, &setup<M, HOST_VS>);
        }

        /// What a generated operator holds for its stored tangent: the options, one store per
        /// domain, the state the stores were built at, and the packed traversal's ghost buffers.
        struct OpState {
            /// Where the operator runs: a device operator's stores are the device's, on its stream.
            ExecutionSpace                                             space{EXECUTION_SPACE_HOST};
            void                                                      *stream{nullptr};
            InexactOptions                                             options;
            std::map<const void *, std::unique_ptr<InexactStore>>      stores;
            /// Those of Op::element_tangents, which hold the element's tables alone.
            std::map<const void *, std::unique_ptr<InexactStore>>      sums;
            std::map<int, SharedBuffer<real_t>>                        ghost;
            std::unique_ptr<BsrStore>                                  bsr;
            const real_t                                              *state{nullptr};
            /// apply_bsr's extra diagonal blocks and whether it overwrites (Op::set_inexact_extra);
            /// null: the plain y += A x.
            const inexact::DiagonalExtra                              *extra{nullptr};
            bool                                                       overwrite{false};
            /// The time scheme's inertia beside the `bsr` store, when it is diagonal and fused: its
            /// diagonal, which the store adds in its pass (BsrStore::set_diagonal).
            SharedBuffer<real_t>                                       inertia_diagonal;
            bool                                                       inertia_fused{false};
            /// Whether the operator's BSR assembly visits only the rows of a window's graph (owner computes on
            /// the host, set by the generated inexact_update): the host's `bsr` store then assembles by windows.
            bool                                                       assembles_window_rows{false};

            std::size_t bytes() const {
                std::size_t ret = bsr ? bsr->bytes() : 0;
                if (inertia_fused && inertia_diagonal) ret += inertia_diagonal->size() * sizeof(real_t);
                for (const auto &entry : stores) ret += entry.second ? entry.second->bytes() : 0;
                return ret;
            }

            /// What Op::element_tangents makes its stores with.
            static InexactOptions sum_options() {
                InexactOptions ret;
                ret.store = InexactOptions::Store::ELEMENT_SUM;
                return ret;
            }

            bool assembled() const { return options.store == InexactOptions::Store::BSR; }

            /// What update_bsr is told of the time scheme's inertia: whether it is its diagonal (a lumped
            /// mass, Op::hessian_is_diagonal) and how to add that diagonal to a vector; empty: none.
            struct Inertia {
                bool                              diagonal{false};
                std::function<int(real_t *const)> add_diagonal;
            };

            /// The `bsr` store: the operator's tangent on the space's node graph without its inertia
            /// (`assemble` leaves it out, InertiaLeftOut): the material's, whose rows sum to zero, so
            /// its difference form is exact. A diagonal inertia goes into the store's pass (inertia
            /// auto or fused; inertia_fused); any other the caller applies beside the store.
            int update_bsr(const std::shared_ptr<CRSGraph> &graph, const bool symmetric, const AssembleBSR &assemble) {
                return update_bsr(graph, symmetric, assemble, Inertia{});
            }

            int update_bsr(const std::shared_ptr<CRSGraph> &graph, const bool symmetric, const AssembleBSR &assemble,
                           const Inertia &inertia) {
                SFEM_TRACE_SCOPE("inexact::update_bsr");
                if (!bsr) {
                    SFEM_TRACE_SCOPE("inexact::make_bsr");
                    bsr = make_bsr(graph, symmetric);
                }
                if (bsr->update(assemble) != SFEM_SUCCESS) return SFEM_FAILURE;
                inertia_fused = inertia.add_diagonal && inertia.diagonal && options.inertia != InexactOptions::Inertia::SEPARATE;
                if (!inertia_fused) {
                    bsr->set_diagonal(nullptr);
                    return SFEM_SUCCESS;
                }
                const ptrdiff_t n = graph->n_nodes() * 3;
                if (!inertia_diagonal || (ptrdiff_t)inertia_diagonal->size() != n) inertia_diagonal = create_buffer<real_t>(n, space);
                sfem::blas<real_t>(space)->zeros(n, inertia_diagonal->data());
                if (inertia.add_diagonal(inertia_diagonal->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
                bsr->set_diagonal(inertia_diagonal->data());
                return SFEM_SUCCESS;
            }

            /// From this many block rows `auto` takes SELL-C-sigma on the device. SELL runs a thread per
            /// block row and the rows layout 4-8, so below it SELL does not fill an H100: on the cubes and
            /// the valve meshes (locality order) the rows layout is up to 5x faster under 4e5 dof, SELL
            /// 3-36% faster on the cubes from 3e6 dof, and the two within 4% on the valves at 4e6-7e6 dof
            /// (bench_inexact, 2026-11-18).
            static constexpr ptrdiff_t sell_min_block_rows = ptrdiff_t(1) << 20;

            /// The layout: SELL-C-sigma on the host; on the device the node graph's rows (rows), SELL-C-sigma
            /// (sell), or by the number of block rows (auto, sell_min_block_rows).
            std::unique_ptr<BsrStore> make_bsr(const std::shared_ptr<CRSGraph> &graph, const bool symmetric) const {
                if (space == EXECUTION_SPACE_DEVICE) {
#ifdef SFEM_ENABLE_CUDA
                    const bool sell = options.layout == InexactOptions::Layout::SELL ||
                                      (options.layout == InexactOptions::Layout::AUTO && graph->n_nodes() >= sell_min_block_rows);
                    return cuda::create_bsr_store(graph, options.encoding, symmetric, stream, sell);
#else
                    SFEM_ERROR("inexact: a device bsr store in a build without CUDA\n");
#endif
                }
                if (options.layout == InexactOptions::Layout::ROWS) {
                    SFEM_ERROR("inexact: the host's bsr store is SELL-C-sigma only (layout auto or sell)\n");
                }
                return create_bsr_store(graph, options.encoding, symmetric, assembles_window_rows);
            }

            int diagonal_bsr(real_t *const diag) const {
                if (!bsr) {
                    SFEM_ERROR("inexact: the bsr store's diagonal is asked for before inexact_update\n");
                    return SFEM_FAILURE;
                }
                bsr->add_diagonal(diag);
                return SFEM_SUCCESS;
            }

            /// Op::inexact_bsr's of the store, without the inertia.
            bool add_blocks(const count_t *const       rowptr,
                            const idx_t *const         colidx,
                            const smesh::PrimitiveType type,
                            void *const                values) const {
                return bsr && type == smesh::SMESH_FLOAT32 && bsr->add_blocks(rowptr, colidx, static_cast<float *>(values));
            }

            int apply_bsr(const real_t *const h, real_t *const out) const {
                if (!bsr) {
                    SFEM_ERROR("inexact: the bsr store is applied before inexact_update\n");
                    return SFEM_FAILURE;
                }
                if (extra) {
                    bsr->apply(h, out, *extra, overwrite);
                } else {
                    bsr->apply(h, out);
                }
                return SFEM_SUCCESS;
            }

            /// The extra diagonal blocks of apply_bsr, taken only by the assembled store.
            bool set_extra(const inexact::DiagonalExtra *const e, const bool overwrite_output) {
                if (!assembled()) return false;
                extra     = e;
                overwrite = overwrite_output;
                return true;
            }

            /// apply_bsr by the threads of a region (BsrStore::team_apply); inexact_update first.
            void team_apply_bsr(const Team &team, const real_t *const h, real_t *const out) const { bsr->team_apply(team, h, out); }

            /// One packed block as the traversal reads it, with this state's ghost buffer.
            template <class PackedMesh>
            PackedView packed_view(const PackedMesh &mesh, const int block, const int components) {
                PackedView view;
                view.n_packs             = mesh.n_packs(block);
                view.n_elements_per_pack = mesh.n_elements_per_pack(block);
                view.max_nodes_per_pack  = mesh.max_nodes_per_pack();
                view.elements            = mesh.elements(block)->data();
                view.owned_nodes_ptr     = mesh.owned_nodes_ptr(block)->data();
                view.n_ghost_entries     = mesh.n_ghost_entries(block);
                view.ghost_ptr           = mesh.ghost_ptr(block)->data();
                view.ghost_idx           = mesh.ghost_idx(block)->data();
                view.n_ghost_reduce_rows = mesh.n_ghost_reduce_rows(block);
                view.ghost_reduce_ptr    = mesh.ghost_reduce_ptr(block)->data();
                view.ghost_reduce_idx    = mesh.ghost_reduce_idx(block)->data();
                view.ghost_reduce_dest   = mesh.ghost_reduce_dest(block)->data();
                view.n_nodes             = mesh.mesh()->n_nodes();
                const std::size_t slots  = (std::size_t)components * std::max<ptrdiff_t>(1, view.n_ghost_entries);
                auto             &buffer = ghost[block];
                if (!buffer || buffer->size() < slots) buffer = create_host_buffer<real_t>(slots);
                view.ghost_buf = buffer->data();
                return view;
            }
        };

    }  // namespace inexact
}  // namespace sfem
