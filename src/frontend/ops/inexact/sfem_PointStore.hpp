#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include "sfem_InexactCodecs.hpp"
#include "sfem_InexactElement.hpp"
#include "sfem_aliases.hpp"

namespace sfem {
    namespace inexact {

        /// The point store: the weighted, pulled-back tangent at every point of the rule (its P2
        /// moments on TET10), encoded (xsesfsi_papers/quantized_ops, "Compression").
        ///
        /// `M` is a `TangentLayout`: its `element` gives the stages
        /// and tables, its `contraction` the packing of one tangent (45 numbers, or 81 without the
        /// major symmetry).  The layout is blocked, `[block][tensor][component][lane]`, so a block
        /// of `VS` elements reads one contiguous run.  With `FOLD` a point of a tensor-product
        /// element stores only the components its mask keeps (exact; `element::fold_*`).
        /// Stored numbers per element: the fold's, or every component of every tensor.
        template <bool FOLD, class Fold>
        constexpr int stored_numbers(const int unfolded) {
            if constexpr (FOLD) {
                return Fold::NS;
            } else {
                return unfolded;
            }
        }

        template <class M, typename code_t, Scheme SCH, int VS_, bool FOLD>
        class PointStore {
        public:
            using Layout      = M;
            using Element     = typename M::element;
            using Contraction = typename M::contraction;
            using Fold        = typename FoldOf<M>::type;
            using Tables      = ElementTables<Element>;
            using code_type   = code_t;

            static constexpr int  VS              = VS_;
            static constexpr int  NV              = Element::NV;
            static constexpr int  NC              = M::NC;
            static constexpr int  DIM             = Element::DIM;
            static constexpr int  ORDER           = DIM * DIM;
            static constexpr bool scaled          = CodeTraits<code_t>::scaled;
            static constexpr bool scale_on_output = scaled && SCH == Scheme::Plain;
            static constexpr bool has_mean        = SCH == Scheme::MeanDeviation;
            static constexpr bool folded          = FOLD;
            static constexpr int  NSE             = stored_numbers<FOLD, Fold>(NV * NC);

            static_assert(SCH == Scheme::Plain || scaled, "the deviation scheme needs a scaled code");
            static_assert(!FOLD || Element::foldable, "the folded store is a tensor-product element's");
            static_assert(NC == Fold::NC, "the fold's packing is the tangent's");

            explicit PointStore(const ptrdiff_t nelements) : nelements_(nelements) {
                nblocks_ = (nelements + VS - 1) / VS;
                codes_   = create_host_buffer<code_t>((size_t)NSE * nblocks_ * VS);
                if (scaled) scales_ = create_host_buffer<float>((size_t)nblocks_ * VS);
                if (has_mean) means_ = create_host_buffer<float>((size_t)NC * nblocks_ * VS);
                codes_p_  = codes_->data();
                scales_p_ = scales_ ? scales_->data() : nullptr;
                means_p_  = means_ ? means_->data() : nullptr;
            }

            ptrdiff_t nelements() const { return nelements_; }

            std::size_t bytes() const {
                std::size_t ret = codes_->size() * sizeof(code_t);
                if (scales_) ret += scales_->size() * sizeof(float);
                if (means_) ret += means_->size() * sizeof(float);
                return ret;
            }

            // ---------------------------------------------------------------- set-up side

            /// The block's tensors, which are overwritten on their way.
            template <typename s_t>
            void encode_block(const ptrdiff_t evb, const int ne, s_t bT[NV][NC][VS]) {
                code_t *const RSTR codes = codes_p_;

                if constexpr (has_mean) {
                    for (int c = 0; c < NC; ++c) {
                        s_t acc[VS] = {0};
                        for (int j = 0; j < NV; ++j) {
                            const s_t weight = s_t(Tables::mult(j) / Element::KVOL);
#pragma omp simd
                            for (int lane = 0; lane < ne; ++lane) acc[lane] += weight * bT[j][c][lane];
                        }
                        float *const RSTR means = means_p_ + mean_index(evb, 0, c);
#pragma omp simd
                        for (int lane = 0; lane < ne; ++lane) means[lane] = (float)acc[lane];
                        for (int j = 0; j < NV; ++j) {
                            const s_t share = s_t(Element::X[j]);
#pragma omp simd
                            for (int lane = 0; lane < ne; ++lane) bT[j][c][lane] -= share * (s_t)means[lane];
                        }
                    }
                }
                if constexpr (FOLD) fold(ne, bT);

                s_t inv[VS];
#pragma omp simd
                for (int lane = 0; lane < VS; ++lane) inv[lane] = 1;
                if constexpr (scaled) {
                    s_t top[VS] = {0};
                    each_number([&](const int j, const int c, const int) {
#pragma omp simd
                        for (int lane = 0; lane < ne; ++lane) top[lane] = std::max(top[lane], std::abs(bT[j][c][lane]));
                    });
                    for (int lane = 0; lane < ne; ++lane) {
                        const float s                = (float)CodeTraits<code_t>::scale_for(top[lane]);
                        scales_p_[(size_t)evb + lane] = s;
                        inv[lane]                    = s_t(1.0 / (double)s);
                    }
                }
                each_number([&](const int j, const int c, const int k) {
                    code_t *const RSTR to = codes + number_index(evb, j, c, k);
#pragma omp simd
                    for (int lane = 0; lane < ne; ++lane) to[lane] = CodeTraits<code_t>::encode(bT[j][c][lane], inv[lane]);
                });
            }

            /// f(j, c, k) for the stored components c of every tensor j, the k-th of those it keeps.
            template <class F>
            static SFEM_INLINE void each_number(const F &f) {
                for (int j = 0; j < NV; ++j) {
                    if constexpr (FOLD) {
                        const int mask = Fold::mask(j);
                        for (int k = 0; k < Fold::NKEEP[mask]; ++k) f(j, Fold::KEEP[mask][k], k);
                    } else {
                        for (int c = 0; c < NC; ++c) f(j, c, c);
                    }
                }
            }

            /// The fold: along each line in direction d, the dropped point's m = n = d components
            /// move to the line's kept points.  Linear, so it commutes with removing the mean.
            template <typename s_t>
            static void fold(const int ne, s_t bT[NV][NC][VS]) {
                for (int j = 0; j < NV; ++j)
                    for (int c = 0; c < NC; ++c) {
                        const int d = Fold::DIR[c];
                        if (d < 0 || ((Fold::mask(j) >> d) & 1)) continue;
                        const s_t          part = s_t(Fold::coefficient(j, d));
                        const s_t *const   from = bT[Fold::source(j, d)][c];
#pragma omp simd
                        for (int lane = 0; lane < ne; ++lane) bT[j][c][lane] += part * from[lane];
                    }
            }

            // ------------------------------------------------------------ application side

            /// Stored tensor j of element e as the contraction reads it: decoded, the mean added
            /// back, the components a folded point does not store left at zero.  Unscaled when the
            /// scale goes on the outputs.
            void decode(const ptrdiff_t e, const int j, double S[NC]) const {
                const code_t *const RSTR codes = codes_p_;
                const double             mean_scale = has_mean ? (double)scales_p_[(size_t)e] : 1.0;
                for (int c = 0; c < NC; ++c) S[c] = 0;
                auto value = [&](const int c, const double code, const double x) {
                    return has_mean ? x * (double)means_p_[mean_index(e, 0, c)] + mean_scale * code : code;
                };
                if constexpr (FOLD) {
                    const int mask = Fold::mask(j);
                    for (int k = 0; k < Fold::NKEEP[mask]; ++k) {
                        const int c = Fold::KEEP[mask][k];
                        S[c]        = value(c, (double)codes[fold_index(e, 0, j, k)], Fold::XC[j][c]);
                    }
                } else {
                    for (int c = 0; c < NC; ++c) S[c] = value(c, (double)codes[code_index(e, 0, j, c)], Element::X[j]);
                }
            }

            /// The element matrix's diagonal, out[i][p] for elements evb .. evb + ne, computed from
            /// the stored tensors: sum_n sum_m dphi_p/dxi_n S[(i,n),(i,m)] dphi_p/dxi_m over the
            /// tensors and their gradient points.
            void diagonal_block(const ptrdiff_t evb, const int ne, real_t out[DIM][Element::N][VS]) const {
                for (int lane = 0; lane < ne; ++lane) {
                    const ptrdiff_t e = evb + lane;
                    double          d[DIM][Element::N] = {{0}};
                    for (int j = 0; j < NV; ++j) {
                        double S[NC];
                        decode(e, j, S);
                        const int a = Tables::pa(j), b = Tables::pb(j);
                        for (int pass = 0; pass < (a == b ? 1 : 2); ++pass) {
                            const int ga = pass == 0 ? a : b, gb = pass == 0 ? b : a;
                            for (int i = 0; i < DIM; ++i)
                                for (int p = 0; p < Element::N; ++p) {
                                    double acc = 0;
                                    for (int n = 0; n < DIM; ++n)
                                        for (int m = 0; m < DIM; ++m)
                                            acc += Element::DT[gb][n][p] * S[Contraction::slot(i * DIM + n, i * DIM + m)] *
                                                   Element::DT[ga][m][p];
                                    d[i][p] += acc;
                                }
                        }
                    }
                    const double s = scale_on_output ? (double)scales_p_[(size_t)e] : 1.0;
                    for (int i = 0; i < DIM; ++i)
                        for (int p = 0; p < Element::N; ++p) out[i][p][lane] = (real_t)(s * d[i][p]);
                }
            }

            /// The element block: gathered increment in, element outputs out, for elements
            /// evb .. evb + ne, which lie inside one store block.  `tau` is the contraction's
            /// arithmetic; the stages and the outputs are in double.
            template <typename tau>
            SFEM_INLINE void block(const ptrdiff_t   evb,
                                   const int         ne,
                                   const real_t      bh[DIM][Element::N][VS],
                                   real_t            out[DIM][Element::N][VS]) const {
                const code_t *const RSTR codes = codes_p_;

                tau P[Element::R][ORDER][VS];
                Element::template stage_in<real_t, tau, VS>(ne, bh, P);

                tau Y[Element::R][ORDER][VS];
                for (int r = 0; r < Element::R; ++r)
                    for (int c = 0; c < ORDER; ++c)
#pragma omp simd
                        for (int lane = 0; lane < VS; ++lane) Y[r][c][lane] = tau(0);

                // What decoding needs besides the codes, read once per block: the mean and the
                // element scale.  The plain scaled codecs leave their scale to the outputs.
                tau A[has_mean ? NC : 1][VS];
                tau sc[VS];
                if constexpr (has_mean) {
                    const float *const RSTR means  = means_p_;
                    const float *const RSTR scales = scales_p_;
                    for (int c = 0; c < NC; ++c)
#pragma omp simd
                        for (int lane = 0; lane < ne; ++lane) A[c][lane] = tau(means[mean_index(evb, lane, c)]);
#pragma omp simd
                    for (int lane = 0; lane < ne; ++lane) sc[lane] = tau(scales[(size_t)evb + lane]);
                }

                for (int j = 0; j < NV; ++j) {
                    const int a = Tables::pa(j), b = Tables::pb(j);
                    if constexpr (FOLD) {
                        // A folded point stores only the numbers its mask keeps: decode them into
                        // their slots and contract without the terms it does not store.
                        const int                mask = Fold::mask(j);
                        const code_t *const RSTR cf =
                                codes + ((size_t)(evb / VS) * NSE + Fold::OFF[j]) * VS + (size_t)(evb % VS);
                        tau S[NC][VS];
                        for (int k = 0; k < Fold::NKEEP[mask]; ++k) {
                            const int                c  = Fold::KEEP[mask][k];
                            const code_t *const RSTR ck = cf + (size_t)k * VS;
                            const tau                xc = tau(Fold::XC[j][c]);
#pragma omp simd
                            for (int lane = 0; lane < ne; ++lane) {
                                const tau v = tau(ck[lane]);
                                if constexpr (has_mean) {
                                    S[c][lane] = xc * A[c][lane] + sc[lane] * v;
                                } else {
                                    S[c][lane] = v;
                                }
                            }
                        }
                        Contraction::template contract_lanes_masked<tau, VS>(mask, ne, S, P[a], Y[b]);
                        continue;
                    }
                    const tau                xj = tau(Element::X[j]);
                    const code_t *const RSTR cj = codes + ((size_t)(evb / VS) * NV + j) * NC * VS + (size_t)(evb % VS);
                    // Lane loop innermost, one statement per loop: the shape every compiler vectorises.
                    tau S[NC][VS];
                    for (int c = 0; c < NC; ++c) {
                        const code_t *const RSTR cjc = cj + c * VS;
#pragma omp simd
                        for (int lane = 0; lane < ne; ++lane) {
                            const tau v = tau(cjc[lane]);
                            if constexpr (has_mean) {
                                S[c][lane] = xj * A[c][lane] + sc[lane] * v;
                            } else {
                                S[c][lane] = v;
                            }
                        }
                    }
                    Contraction::template contract_lanes<tau, VS>(ne, S, P[a], Y[b]);
                    if (a != b) Contraction::template contract_lanes<tau, VS>(ne, S, P[b], Y[a]);
                }

                Element::template stage_out<tau, real_t, VS>(ne, Y, out);

                if constexpr (scale_on_output) {
                    const float *const RSTR scales = scales_p_;
                    for (int i = 0; i < DIM; ++i)
                        for (int p = 0; p < Element::N; ++p)
#pragma omp simd
                            for (int lane = 0; lane < ne; ++lane) out[i][p][lane] *= scales[(size_t)evb + lane];
                }
            }

        private:
            ptrdiff_t           nelements_{0}, nblocks_{0};
            SharedBuffer<code_t> codes_;
            SharedBuffer<float>  scales_;  // per element
            SharedBuffer<float>  means_;   // per (element, component), blocked
            // The buffers' storage, resolved once: Buffer::data() is an out-of-line call into
            // smesh, and the blocks run per VS elements.
            code_t *codes_p_{nullptr};
            float  *scales_p_{nullptr}, *means_p_{nullptr};

            SFEM_INLINE std::size_t code_index(const ptrdiff_t e0, const int lane, const int j, const int c) const {
                const ptrdiff_t e = e0 + lane;
                return ((size_t)(e / VS) * NV + j) * NC * VS + (size_t)c * VS + (size_t)(e % VS);
            }
            SFEM_INLINE std::size_t fold_index(const ptrdiff_t e0, const int lane, const int j, const int k) const {
                const ptrdiff_t e = e0 + lane;
                return ((size_t)(e / VS) * NSE + Fold::OFF[j] + k) * VS + (size_t)(e % VS);
            }
            /// The place of each_number's number for the block's first element.
            SFEM_INLINE std::size_t number_index(const ptrdiff_t evb, const int j, const int c, const int k) const {
                if constexpr (FOLD) {
                    return fold_index(evb, 0, j, k);
                } else {
                    return code_index(evb, 0, j, c);
                }
            }

            SFEM_INLINE std::size_t mean_index(const ptrdiff_t e0, const int lane, const int c) const {
                const ptrdiff_t e = e0 + lane;
                return ((size_t)(e / VS) * NC + c) * VS + (size_t)(e % VS);
            }
        };

    }  // namespace inexact
}  // namespace sfem
