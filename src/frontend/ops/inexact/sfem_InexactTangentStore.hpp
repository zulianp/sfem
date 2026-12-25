#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>

#include "sfem_ElementMatrixStore.hpp"
#include "sfem_InexactStore.hpp"
#include "sfem_InexactTraversal.hpp"
#include "sfem_PointStore.hpp"

namespace sfem {

    namespace inexact {

        template <class Store, typename tau>
        class StoreImpl final : public InexactStore, private TangentSink<typename Store::Layout, Store::VS> {
        public:
            using Layout  = typename Store::Layout;
            using Element = typename Store::Element;

            StoreImpl(const ptrdiff_t nelements, const InexactOptions &options, const TangentSetup<Layout> setup, std::string name)
                : store_(nelements), options_(options), setup_(setup), name_(std::move(name)) {}

            void update(const SetupInput &input) override {
                if (input.nelements != store_.nelements()) {
                    SFEM_ERROR("inexact: the store holds %ld elements, the set-up has %ld\n",
                               (long)store_.nelements(),
                               (long)input.nelements);
                }
                setup_(*this, input);
            }

            void apply(const ptrdiff_t           nelements,
                       const idx_t *const *const elements,
                       const PackedView *const   packed,
                       const ptrdiff_t           stride,
                       const real_t *const       h,
                       real_t *const             out) const override {
                if (!packed && options_.traversal == InexactOptions::Traversal::PACKED) {
                    SFEM_ERROR("inexact: traversal packed asked for, but the space has no packed mesh\n");
                }
                const ptrdiff_t rows = packed ? packed->n_nodes * stride : 0;
#pragma omp parallel
                team_apply(Team::current(rows), nelements, 0, nelements, elements, packed, stride, h, out);
            }

            void team_apply(const Team               &team,
                            const ptrdiff_t           nelements,
                            const ptrdiff_t           element_begin,
                            const ptrdiff_t           element_end,
                            const idx_t *const *const elements,
                            const PackedView *const   packed,
                            const ptrdiff_t           stride,
                            const real_t *const       h,
                            real_t *const             out) const override {
                const bool whole = element_begin == 0 && element_end == nelements;
                if (whole && packed && options_.traversal != InexactOptions::Traversal::ATOMIC) {
                    team_apply_packed<Store, tau>(team, store_, *packed, nelements, stride, h, out);
                } else {
                    team_apply_atomic<Store, tau>(team, store_, element_begin, element_end, elements, stride, h, out);
                }
            }

            void diagonal(const ptrdiff_t           nelements,
                          const idx_t *const *const elements,
                          const ptrdiff_t           stride,
                          real_t *const             diag) const override {
                using El                = typename Store::Element;
                static constexpr int VS = Store::VS;
                static constexpr int N  = El::N;
                static constexpr int D  = El::DIM;
#pragma omp parallel for schedule(static)
                for (ptrdiff_t evb = 0; evb < nelements; evb += VS) {
                    const int ne = (int)std::min<ptrdiff_t>(VS, nelements - evb);
                    real_t    d[D][N][VS];
                    store_.diagonal_block(evb, ne, d);
                    for (int s = 0; s < N; ++s) {
                        const idx_t *const RSTR nodes = elements[ElementTables<El>::shape_node(s)];
                        for (int lane = 0; lane < ne; ++lane)
                            for (int c = 0; c < D; ++c) {
#pragma omp atomic update
                                diag[(ptrdiff_t)nodes[evb + lane] * stride + c] += d[c][s][lane];
                            }
                    }
                }
            }

            std::size_t bytes() const override { return store_.bytes(); }
            std::string describe() const override { return name_; }

        private:
            void encode_block(const ptrdiff_t evb,
                              const int       ne,
                              const real_t    bT[Element::NV][Layout::NC][Store::VS]) override {
                store_.encode_block(evb, ne, bT);
            }

            Store                store_;
            InexactOptions       options_;
            TangentSetup<Layout> setup_;
            std::string          name_;
        };

        template <class Store, typename tau>
        std::unique_ptr<InexactStore> make(const ptrdiff_t                            nelements,
                                           const InexactOptions                      &options,
                                           const TangentSetup<typename Store::Layout> setup,
                                           const char *const                          what) {
            return std::make_unique<StoreImpl<Store, tau>>(
                    nelements, options, setup, std::string(what) + " " + Store::Element::name);
        }

        template <class M, bool FOLD>
        std::unique_ptr<InexactStore> make_points(const ptrdiff_t nelements, const InexactOptions &options, const TangentSetup<M> setup) {
            using E = InexactOptions::Encoding;
            switch (options.encoding) {
                case E::F64:
                    return make<PointStore<M, double, Scheme::Plain, HOST_VS, FOLD>, double>(nelements, options, setup, "points f64");
                case E::F32:
                    return make<PointStore<M, float, Scheme::Plain, HOST_VS, FOLD>, float>(nelements, options, setup, "points f32");
                case E::F16:
                    return make<PointStore<M, half_t, Scheme::Plain, HOST_VS, FOLD>, float>(nelements, options, setup, "points f16");
                case E::I8_MEAN_DEVIATION:
                    return make<PointStore<M, int8_t, Scheme::MeanDeviation, HOST_VS, FOLD>, float>(
                            nelements, options, setup, "points i8md");
                default:
                    break;
            }
            SFEM_ERROR("inexact: the point store has no encoding %s\n", options.describe().c_str());
            return nullptr;
        }

        template <class M>
        std::unique_ptr<InexactStore> make_element_matrices(const ptrdiff_t       nelements,
                                                            const InexactOptions &options,
                                                            const TangentSetup<M> setup) {
            using E = InexactOptions::Encoding;
            switch (options.encoding) {
                case E::F64:
                    return make<ElementMatrixStore<M, double, false, HOST_VS>, double>(nelements, options, setup, "element matrices f64");
                case E::F32:
                    return make<ElementMatrixStore<M, float, false, HOST_VS>, float>(nelements, options, setup, "element matrices f32");
                case E::F16:
                    return make<ElementMatrixStore<M, half_t, false, HOST_VS>, float>(nelements, options, setup, "element matrices f16");
                case E::I8_PAIR_SCALE:
                    return make<ElementMatrixStore<M, int8_t, true, HOST_VS>, float>(
                            nelements, options, setup, "element matrices i8pair");
                default:
                    break;
            }
            SFEM_ERROR("inexact: the element-matrix store has no encoding %s\n", options.describe().c_str());
            return nullptr;
        }

        template <class M>
        std::unique_ptr<InexactStore> create_tangent_store(const ptrdiff_t       nelements,
                                                           const InexactOptions &options,
                                                           const TangentSetup<M> setup) {
            options.validate();
            if (options.store == InexactOptions::Store::BSR) {
                SFEM_ERROR("inexact: the bsr store is the operator's, not a domain's (OpState::update_bsr)\n");
                return nullptr;
            }
            if (options.store == InexactOptions::Store::ELEMENT_MATRIX) {
                return make_element_matrices<M>(nelements, options, setup);
            }
            if constexpr (M::element::foldable) {
                // The fold is exact and measured faster for every encoding on Grace, so `auto` folds.
                if (options.fold != InexactOptions::Switch::OFF) return make_points<M, true>(nelements, options, setup);
            } else {
                if (options.fold == InexactOptions::Switch::ON) {
                    SFEM_ERROR("inexact: fold asked for on %s, which is not a tensor-product element\n",
                               M::element::name);
                }
            }
            return make_points<M, false>(nelements, options, setup);
        }

    }  // namespace inexact
}  // namespace sfem
