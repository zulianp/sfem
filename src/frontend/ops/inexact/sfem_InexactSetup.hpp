#pragma once

#include <algorithm>
#include <cstddef>

#include "packed_thread_scratch.hpp"
#include "sfem_InexactElement.hpp"
#include "sfem_InexactInterface.hpp"
#include "sfem_TangentProjection.hpp"
#include "sfem_base.hpp"

namespace sfem {
    namespace inexact {

        namespace detail {
            /// adj = det * J^{-1} for J[a][m] = dx_a/dxi_m, so that du_c/dx_a = sum_m du_c/dxi_m adj[m][a] / det.
            /// The entries of J and adj are S apart.
            template <typename s_t, int S = 1>
            static SFEM_INLINE SFEM_HOST_DEVICE void adjugate_and_determinant(const s_t *const J, s_t *const adj, s_t &det) {
                adj[0 * S] = J[4 * S] * J[8 * S] - J[5 * S] * J[7 * S];
                adj[1 * S] = J[2 * S] * J[7 * S] - J[1 * S] * J[8 * S];
                adj[2 * S] = J[1 * S] * J[5 * S] - J[2 * S] * J[4 * S];
                adj[3 * S] = J[5 * S] * J[6 * S] - J[3 * S] * J[8 * S];
                adj[4 * S] = J[0 * S] * J[8 * S] - J[2 * S] * J[6 * S];
                adj[5 * S] = J[2 * S] * J[3 * S] - J[0 * S] * J[5 * S];
                adj[6 * S] = J[3 * S] * J[7 * S] - J[4 * S] * J[6 * S];
                adj[7 * S] = J[1 * S] * J[6 * S] - J[0 * S] * J[7 * S];
                adj[8 * S] = J[0 * S] * J[4 * S] - J[1 * S] * J[3 * S];
                det        = J[0 * S] * adj[0 * S] + J[1 * S] * adj[3 * S] + J[2 * S] * adj[6 * S];
            }

            /// Row i, column j of a packed symmetric 9 x 9: the upper triangle by rows.
            static SFEM_INLINE SFEM_HOST_DEVICE int packed_slot(const int i, const int j) {
                const int r = i < j ? i : j, c = i < j ? j : i;
                return r * 9 - r * (r - 1) / 2 + c - r;
            }

            /// The symmetric point tangent T (packed_slot, r = component * 3 + reference direction)
            /// projected to positive semidefinite where the assembled tangent is: on dP/dF.
            /// T = (1/det) P^T D P with P = I (x) adj, so D_(c,a)(d,b) = (1/det) sum_mn J_am T_(c,m)(d,n) J_bn,
            /// J = adjugate(adj) / det; D is projected (project_abs_symmetric) and pulled back.
            ///
            /// On the device it is a call: inlined into the set-up kernel after the generated point
            /// tangent, nvcc 12.6 at -O3 returned a wrong projection of a correct tangent (with and
            /// without fast math, at every ptxas level; right at -G and as a call; 2026-11-08).
#if defined(__CUDACC__) || defined(__HIPCC__)
            template <typename s_t>
            static __host__ __device__ __noinline__ void project_point_tangent(s_t *const T, const s_t adj[9], const s_t det) {
#else
            template <typename s_t>
            static SFEM_INLINE void project_point_tangent(s_t *const T, const s_t adj[9], const s_t det) {
#endif
                s_t J[9], det2;
                adjugate_and_determinant(adj, J, det2);
                const s_t inv_det = s_t(1) / det;
                for (int k = 0; k < 9; ++k) J[k] *= inv_det;

                // W_(c,a)(d,n) = sum_m J_am T_(c,m)(d,n), then D_(c,a)(d,b) = (1/det) sum_n W_(c,a)(d,n) J_bn.
                s_t W[81], D[81];
                for (int c = 0; c < 3; ++c)
                    for (int a = 0; a < 3; ++a)
                        for (int col = 0; col < 9; ++col) {
                            s_t acc = 0;
                            for (int m = 0; m < 3; ++m) acc += J[a * 3 + m] * T[packed_slot(c * 3 + m, col)];
                            W[(c * 3 + a) * 9 + col] = acc;
                        }
                for (int row = 0; row < 9; ++row)
                    for (int d = 0; d < 3; ++d)
                        for (int b = 0; b < 3; ++b) {
                            s_t acc = 0;
                            for (int n = 0; n < 3; ++n) acc += W[row * 9 + d * 3 + n] * J[b * 3 + n];
                            D[row * 9 + d * 3 + b] = acc * inv_det;
                        }
                sfem::project_abs_symmetric<s_t, 9>(D);

                // T_(c,m)(d,n) = (1/det) sum_ab adj_ma D_(c,a)(d,b) adj_nb, the upper triangle.
                for (int c = 0; c < 3; ++c)
                    for (int m = 0; m < 3; ++m)
                        for (int col = 0; col < 9; ++col) {
                            s_t acc = 0;
                            for (int a = 0; a < 3; ++a) acc += adj[m * 3 + a] * D[(c * 3 + a) * 9 + col];
                            W[(c * 3 + m) * 9 + col] = acc;
                        }
                for (int row = 0; row < 9; ++row)
                    for (int d = 0; d < 3; ++d)
                        for (int n = 0; n < 3; ++n) {
                            if (d * 3 + n < row) continue;
                            s_t acc = 0;
                            for (int b = 0; b < 3; ++b) acc += W[row * 9 + d * 3 + b] * adj[n * 3 + b];
                            T[packed_slot(row, d * 3 + n)] = acc * inv_det;
                        }
            }
        }  // namespace detail

        /// A store as its set-up fills it, `VS` elements' tensors at a time.  A block of macro elements is
        /// handed over by its `part`: a micro element, in the order each_shape visits them.
        template <class Layout, int VS>
        class TangentSink {
        public:
            /// The block's tensors, which the store may overwrite.
            virtual void encode_block(const int       part,
                                      const ptrdiff_t evb,
                                      const int       ne,
                                      real_t          bT[Layout::element::NV][Layout::NC][VS]) = 0;

            int level{0};  ///< The level of a semi-structured block, 0 for a block of the element itself.

        protected:
            ~TangentSink() = default;
        };

        /// The lanes of a block's tangents projected one by one: `g` their adjugates, then their determinants.
        template <int NC, int VS>
        static void project_lanes(const real_t (*const g)[VS], real_t (*const T)[VS]) {
            for (int lane = 0; lane < VS; ++lane) {
                real_t of_lane[NC], adj[9];
                for (int c = 0; c < NC; ++c) of_lane[c] = T[c][lane];
                for (int c = 0; c < 9; ++c) adj[c] = g[c][lane];
                detail::project_point_tangent(of_lane, adj, g[9][lane]);
                for (int c = 0; c < NC; ++c) T[c][lane] = of_lane[c];
            }
        }

        /// to += factor * from, a block's tensor.
        template <int NC, int VS>
        static SFEM_INLINE void add_tensor(const real_t factor, const real_t from[NC][VS], real_t to[NC][VS]) {
            for (int c = 0; c < NC; ++c)
#pragma omp simd
                for (int lane = 0; lane < VS; ++lane) to[c][lane] += factor * from[c][lane];
        }

        template <int NC, int VS>
        static SFEM_INLINE void clear_tensor(real_t T[NC][VS]) {
            for (int c = 0; c < NC; ++c)
#pragma omp simd
                for (int lane = 0; lane < VS; ++lane) T[c][lane] = 0;
        }

        /// The set-up: every point's weighted tangent, block by block, handed to the store.
        ///
        /// For a block of `VS` elements: gather the state in the element's staging order, form
        /// its reference gradient at the set-up's points (`setup_in`, the element's own sweeps),
        /// pull it through the geometry and evaluate the material there (`M::point`, generated),
        /// weight it, and accumulate it into the block's stored tensors; then the store encodes
        /// the block.  Scratch comes from the thread's arena: a HEX27 block of tensors is 0.4 MB.
        /// PROJECT: each point's tangent projected first (detail::project_point_tangent).
        template <class M, int VS, bool PROJECT>
        void setup_points(TangentSink<LayoutOf<M>, VS> &store, const SetupInput &in) {
            using El               = typename M::element;
            static constexpr int N  = El::N;
            static constexpr int NQ = El::NQ;
            static constexpr int NV = El::NV;
            static constexpr int NC = M::NC;
            static constexpr int D  = El::DIM;
            static constexpr int D2 = D * D;
            static_assert(D == 3, "the stored tangent is three-dimensional");

            const bool affine = in.adjugate != nullptr;
            if (!affine && !in.points) {
                SFEM_ERROR("inexact::setup: neither the affine geometry nor the coordinates were given\n");
            }
            static constexpr int NF = M::n_quadrature_fields;
            static constexpr int MC = M::max_quadrature_components;
            if (NF > 0 && !in.quadrature) {
                SFEM_ERROR("inexact::setup: the tangent reads integration-point fields that were not given\n");
            }

#pragma omp parallel
            {
                real_t *const scratch = codegen::thread_scratch<real_t>(
                        3, (size_t)((NV + 1) * NC + 3 * NQ * D2 + 3 * D * N) * VS);
                real_t(*const bT)[NC][VS] = reinterpret_cast<real_t(*)[NC][VS]>(scratch);
                real_t(*const Tq)[VS]     = bT[NV];
                real_t(*const G)[D2][VS]  = reinterpret_cast<real_t(*)[D2][VS]>(scratch + (size_t)(NV + 1) * NC * VS);
                real_t(*const GZ)[D2][VS] = G + NQ;
                real_t(*const GX)[D2][VS] = GZ + NQ;
                real_t(*const bu)[N][VS]  = reinterpret_cast<real_t(*)[N][VS]>(scratch + (size_t)((NV + 1) * NC + 3 * NQ * D2) * VS);
                real_t(*const bz)[N][VS]  = bu + D;
                real_t(*const bx)[N][VS]  = bz + D;

#pragma omp for schedule(static)
                for (ptrdiff_t evb = 0; evb < in.nelements; evb += VS) {
                    const int ne = (int)std::min<ptrdiff_t>(VS, in.nelements - evb);
                    // The lanes past the last element repeat it.
                    const auto gather = [&](const auto &at, const auto *const *const components, const ptrdiff_t stride, real_t(*const to)[N][VS]) {
                        for (int s = 0; s < N; ++s) {
                            const idx_t *const RSTR nodes = in.elements[at[s]] + evb;
                            for (int c = 0; c < D; ++c)
                                for (int lane = 0; lane < VS; ++lane) to[c][s][lane] = (real_t)components[c][(ptrdiff_t)nodes[std::min(lane, ne - 1)] * stride];
                        }
                    };

                    // The affine geometry of the block's first shape: the adjugate by rows, then the determinant.
                    real_t first[D2 + 1][VS], of_shape[D2 + 1][VS];
                    for (int c = 0; affine && c < D2 + 1; ++c) {
                        const geom_t *const RSTR from = c < D2 ? in.adjugate[c] : in.determinant;
                        for (int lane = 0; lane < VS; ++lane) first[c][lane] = (real_t)from[evb + std::min(lane, ne - 1)];
                    }

                    int part = 0;
                    each_shape<El>(store.level, [&](const auto shape, const auto &elements) {
                        const real_t(*geometry)[VS] = first;
                        if constexpr (LatticeOf<El>::exists) {
                            if (affine && store.level > 0) geometry = LatticeOf<El>::type::geometry(shape, first, of_shape);
                        }

                        elements([&](const auto &at) {
                            if constexpr (El::moments) {
                                for (int j = 0; j < NV; ++j) clear_tensor<NC, VS>(bT[j]);
                            }
                            if constexpr (M::reads_state) {
                                const real_t *const u[D] = {in.u, in.u + 1, in.u + 2};
                                gather(at, u, in.u_stride, bu);
                                El::template setup_in<real_t, real_t, VS>(VS, bu, G);
                            }
                            if constexpr (M::reads_previous) {
                                const real_t *const z[D] = {in.z, in.z + 1, in.z + 2};
                                gather(at, z, in.u_stride, bz);
                                El::template setup_in<real_t, real_t, VS>(VS, bz, GZ);
                            }
                            if (!affine) {
                                gather(at, in.points, 1, bx);
                                El::template setup_in<real_t, real_t, VS>(VS, bx, GX);
                            }

                            for (int q = 0; q < NQ; ++q) {
                                const real_t w           = real_t(El::QW[q]);
                                real_t(*const RSTR to)[VS] = El::moments ? Tq : bT[q];

                                real_t        at_point[D2 + 1][VS];
                                const real_t(*g)[VS] = geometry;
                                if (!affine) {
                                    g = at_point;
#pragma omp simd
                                    for (int lane = 0; lane < VS; ++lane) {
                                        detail::adjugate_and_determinant<real_t, VS>(&GX[q][0][lane], &at_point[0][lane], at_point[D2][lane]);
                                    }
                                }
                                // The integration-point fields at this point, component by component.
                                real_t        qf[NF > 0 ? NF : 1][MC][VS];
                                if constexpr (NF > 0) {
                                    for (int f = 0; f < NF; ++f)
                                        for (int c = 0; c < M::quadrature_components[f]; ++c)
                                            for (int lane = 0; lane < VS; ++lane)
                                                qf[f][c][lane] = in.quadrature[f][((ptrdiff_t)c * NQ + q) * in.quadrature_stride + evb + std::min(lane, ne - 1)];
                                }
#pragma omp simd
                                for (int lane = 0; lane < VS; ++lane) {
                                    const real_t *qp[NF > 0 ? NF : 1];
                                    for (int f = 0; f < NF; ++f) qp[f] = &qf[f][0][lane];
                                    M::template point<real_t, VS>(
                                            in.parameters, &G[q][0][lane], &GZ[q][0][lane], &g[0][lane], g[D2][lane], qp, &to[0][lane]);
                                }
                                if constexpr (PROJECT) project_lanes<NC, VS>(g, to);
                                for (int c = 0; c < NC; ++c)
#pragma omp simd
                                    for (int lane = 0; lane < VS; ++lane) to[c][lane] *= w;
                                if constexpr (El::moments) {
                                    for (int j = 0; j < NV; ++j) add_tensor<NC, VS>(real_t(El::FACTOR[q][j]), Tq, bT[j]);
                                }
                            }
                            store.encode_block(part++, evb, ne, bT);
                        });
                    });
                }
            }
        }

        template <class M, int VS>
        void setup(TangentSink<LayoutOf<M>, VS> &store, const SetupInput &in) {
            if (!in.project) return setup_points<M, VS, false>(store, in);
            if constexpr (M::symmetric && M::NC == 45) {
                setup_points<M, VS, true>(store, in);
            } else {
                SFEM_ERROR("inexact::setup: only a symmetric tangent is projected\n");
            }
        }

    }  // namespace inexact
}  // namespace sfem
