#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sfem_ElementMatrixStore.hpp"
#include "sfem_InexactStore.hpp"
#include "sfem_InexactTraversal.hpp"
#include "sfem_PointStore.hpp"

namespace sfem {

    namespace inexact {

        /// The host's store of one domain: `Store` for its elements, or, on a semi-structured block (`level`
        /// above 0), one for every micro element of its macro elements.
        template <class Store, typename tau>
        class StoreImpl final : public InexactStore, private TangentSink<typename Store::Layout, Store::VS> {
        public:
            using Layout  = typename Store::Layout;
            using Element = typename Store::Element;

            StoreImpl(const ptrdiff_t            nelements,
                      const int                  level,
                      const InexactOptions      &options,
                      const TangentSetup<Layout> setup,
                      std::string                name)
                : options_(options), setup_(setup), name_(std::move(name)) {
                this->level = level;
                each_shape<Element>(level, [&](const auto, const auto &micro_elements) {
                    micro_elements([&](const auto &) { stores_.push_back(std::make_unique<Store>(nelements)); });
                });
                if (stores_.empty()) SFEM_ERROR("inexact: %s has no semi-structured mesh\n", Element::name);
            }

            void update(const SetupInput &input) override {
                if (input.nelements != stores_[0]->nelements()) {
                    SFEM_ERROR("inexact: the store holds %ld elements, the set-up has %ld\n",
                               (long)stores_[0]->nelements(),
                               (long)input.nelements);
                }
                setup_(*this, input);
            }

            void apply(const ptrdiff_t           nelements,
                       const idx_t *const *const elements,
                       const PackedView *const   packed,
                       const SharedNodes        &shared,
                       const ptrdiff_t           stride,
                       const real_t *const       h,
                       real_t *const             out) const override {
                if (!packed && options_.traversal == InexactOptions::Traversal::PACKED) {
                    SFEM_ERROR("inexact: traversal packed asked for, but the space has no packed mesh\n");
                }
                const ptrdiff_t rows = packed ? packed->n_nodes * stride : 0;
#pragma omp parallel
                team_apply(Team::current(rows), nelements, 0, nelements, elements, packed, shared, stride, h, out);
            }

            void team_apply(const Team               &team,
                            const ptrdiff_t           nelements,
                            const ptrdiff_t           element_begin,
                            const ptrdiff_t           element_end,
                            const idx_t *const *const elements,
                            const PackedView *const   packed,
                            const SharedNodes        &shared,
                            const ptrdiff_t           stride,
                            const real_t *const       h,
                            real_t *const             out) const override {
                const bool whole = element_begin == 0 && element_end == nelements;
                if constexpr (LatticeOf<Element>::exists) {
                    if (this->level > 0) {
                        return team_apply_macro_elements<Store, tau>(
                                team, stores_.data(), this->level, element_begin, element_end, elements, shared, stride, h, out);
                    }
                }
                if (whole && packed && options_.traversal != InexactOptions::Traversal::ATOMIC) {
                    team_apply_packed<Store, tau>(team, *stores_[0], *packed, nelements, stride, h, out);
                } else {
                    team_apply_elements<Store, tau>(team, *stores_[0], element_begin, element_end, elements, shared, stride, h, out);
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
                    int       part = 0;
                    each_shape<El>(this->level, [&](const auto, const auto &micro_elements) {
                        micro_elements([&](const auto &at) {
                            stores_[part++]->diagonal_block(evb, ne, d);
                            for (int s = 0; s < N; ++s) {
                                const idx_t *const RSTR nodes = elements[at[s]];
                                for (int lane = 0; lane < ne; ++lane)
                                    add_to_node<D>(true, &d[0][s][lane], N * VS, diag + (ptrdiff_t)nodes[evb + lane] * stride);
                            }
                        });
                    });
                }
            }

            std::size_t bytes() const override {
                std::size_t ret = 0;
                for (const auto &store : stores_) ret += store->bytes();
                return ret;
            }
            std::string describe() const override { return name_; }

        private:
            void encode_block(const int       part,
                              const ptrdiff_t evb,
                              const int       ne,
                              real_t          bT[Element::NV][Layout::NC][Store::VS]) override {
                stores_[part]->encode_block(evb, ne, bT);
            }

            std::vector<std::unique_ptr<Store>> stores_;
            InexactOptions       options_;
            TangentSetup<Layout> setup_;
            std::string          name_;
        };

        /// ELEMENT_SUM: `update` adds to SetupInput::sums, and nothing is kept.
        template <class M>
        class ElementSum final : public InexactStore, private TangentSink<M, HOST_VS> {
        public:
            explicit ElementSum(const TangentSetup<M> setup) : setup_(setup) {}

            void update(const SetupInput &input) override {
                to_ = input.sums;
                setup_(*this, input);
            }

            void apply(const ptrdiff_t,
                       const idx_t *const *const,
                       const PackedView *const,
                       const SharedNodes &,
                       const ptrdiff_t,
                       const real_t *const,
                       real_t *const) const override {
                SFEM_ERROR("inexact: element sums are not an operator\n");
            }
            void diagonal(const ptrdiff_t, const idx_t *const *const, const ptrdiff_t, real_t *const) const override {
                SFEM_ERROR("inexact: element sums are not an operator\n");
            }
            std::size_t bytes() const override { return 0; }
            std::string describe() const override { return std::string("element sums ") + M::element::name; }

        private:
            void encode_block(const int, const ptrdiff_t evb, const int ne, real_t bT[M::element::NV][M::NC][HOST_VS]) override {
                using Tables = ElementTables<typename M::element>;
                for (int c = 0; c < M::NC; ++c) {
                    real_t sum[HOST_VS] = {0};
                    for (int j = 0; j < M::element::NV; ++j) {
                        const real_t times = real_t(Tables::mult(j));
#pragma omp simd
                        for (int lane = 0; lane < HOST_VS; ++lane) sum[lane] += times * bT[j][c][lane];
                    }
                    for (int lane = 0; lane < ne; ++lane) to_[(evb + lane) * M::NC + c] += float(sum[lane]);
                }
            }

            TangentSetup<M> setup_;
            float          *to_{nullptr};
        };

        template <class Store, typename tau>
        std::unique_ptr<InexactStore> make(const ptrdiff_t                            nelements,
                                           const int                                  level,
                                           const InexactOptions                      &options,
                                           const TangentSetup<typename Store::Layout> setup,
                                           const char *const                          what) {
            return std::make_unique<StoreImpl<Store, tau>>(
                    nelements, level, options, setup, std::string(what) + " " + Store::Element::name);
        }

        template <class M, bool FOLD>
        std::unique_ptr<InexactStore> make_points(const ptrdiff_t nelements, const int level, const InexactOptions &options, const TangentSetup<M> setup) {
            using E = InexactOptions::Encoding;
            switch (options.encoding) {
                case E::F64:
                    return make<PointStore<M, double, Scheme::Plain, HOST_VS, FOLD>, double>(nelements, level, options, setup, "points f64");
                case E::F32:
                    return make<PointStore<M, float, Scheme::Plain, HOST_VS, FOLD>, float>(nelements, level, options, setup, "points f32");
                case E::F16:
                    return make<PointStore<M, half_t, Scheme::Plain, HOST_VS, FOLD>, float>(nelements, level, options, setup, "points f16");
                case E::I8_MEAN_DEVIATION:
                    return make<PointStore<M, int8_t, Scheme::MeanDeviation, HOST_VS, FOLD>, float>(
                            nelements, level, options, setup, "points i8md");
                default:
                    break;
            }
            SFEM_ERROR("inexact: the point store has no encoding %s\n", options.describe().c_str());
            return nullptr;
        }

        template <class M>
        std::unique_ptr<InexactStore> make_element_matrices(const ptrdiff_t       nelements,
                                                            const int             level,
                                                            const InexactOptions &options,
                                                            const TangentSetup<M> setup) {
            using E = InexactOptions::Encoding;
            switch (options.encoding) {
                case E::F64:
                    return make<ElementMatrixStore<M, double, false, HOST_VS>, double>(nelements, level, options, setup, "element matrices f64");
                case E::F32:
                    return make<ElementMatrixStore<M, float, false, HOST_VS>, float>(nelements, level, options, setup, "element matrices f32");
                case E::F16:
                    return make<ElementMatrixStore<M, half_t, false, HOST_VS>, float>(nelements, level, options, setup, "element matrices f16");
                case E::I8_PAIR_SCALE:
                    return make<ElementMatrixStore<M, int8_t, true, HOST_VS>, float>(
                            nelements, level, options, setup, "element matrices i8pair");
                default:
                    break;
            }
            SFEM_ERROR("inexact: the element-matrix store has no encoding %s\n", options.describe().c_str());
            return nullptr;
        }

        template <class M>
        std::unique_ptr<InexactStore> create_tangent_store(const ptrdiff_t       nelements,
                                                           const int             level,
                                                           const InexactOptions &options,
                                                           const TangentSetup<M> setup) {
            options.validate();
            if (options.store == InexactOptions::Store::BSR) {
                SFEM_ERROR("inexact: the bsr store is the operator's, not a domain's (OpState::update_bsr)\n");
                return nullptr;
            }
            if (options.store == InexactOptions::Store::ELEMENT_SUM) {
                if constexpr (sums_elements<M>()) {
                    if (level == 0) return std::make_unique<ElementSum<M>>(setup);
                }
                SFEM_ERROR("inexact: element sums are of tetrahedra with a symmetric tangent, not of %s at level %d\n",
                           M::element::name,
                           level);
            }
            if (options.store == InexactOptions::Store::ELEMENT_MATRIX) {
                return make_element_matrices<M>(nelements, level, options, setup);
            }
            if constexpr (M::element::foldable) {
                // The fold is exact and measured faster for every encoding on Grace, so `auto` folds.
                if (options.fold != InexactOptions::Switch::OFF) return make_points<M, true>(nelements, level, options, setup);
            } else {
                if (options.fold == InexactOptions::Switch::ON) {
                    SFEM_ERROR("inexact: fold asked for on %s, which is not a tensor-product element\n",
                               M::element::name);
                }
            }
            return make_points<M, false>(nelements, level, options, setup);
        }

    }  // namespace inexact
}  // namespace sfem
