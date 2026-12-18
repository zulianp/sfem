#ifndef SFEM_AL_PAIR_KERNELS_HPP
#define SFEM_AL_PAIR_KERNELS_HPP

// The augmented-Lagrangian self-contact's pair kernels (ALSelfContactSolver): the active set linearised at
// the penetration-free path x, and the Lagrangian's contact terms over it. Plain functions on structure-of-
// arrays data; per-pair work in SFEM_INLINE functions. The unknowns are displacements u (AoS, 3 per node):
// the gaps and slips of the linearisation read differences of displacements only, the closest points the
// positions X + u.
//
// A pair has 4 node slots on a triangle skin (TET4: vertex-triangle, edge-edge) and 5 on a quad skin (HEX8:
// vertex-quad; edge-edge pairs leave the fifth slot at their first node with weight 0, so it adds nothing).
// The per-pair loops are templated on that count (the _n kernels), and dispatched on it.

#include "sfem_ALPairs.hpp"
#include "sfem_al_kernels.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#include <algorithm>
#include <cmath>

namespace sfem {

    /// The most node slots of a pair (vertex-quad)
    static constexpr int AL_MAX_PAIR_NODES = 5;

    /// The pairs of the active set linearised at the path x (proto9.Lin): per pair `nodes_per_pair` body
    /// nodes with weights w (the closest-point combination: the gap's gradient is n sum_j w_j e_j), the
    /// contact frame (normal, t1, t2), c0 = d(x) - delta, the multipliers in that frame and the weight gamma.
    /// SoA, `size` pairs.
    struct ALLinearised {
        ptrdiff_t             size{0};
        int                   nodes_per_pair{4};  // 4: triangle skin, 5: quad skin
        SharedBuffer<idx_t*>  nodes;     // nodes_per_pair x size
        SharedBuffer<real_t*> w;         // nodes_per_pair x size
        SharedBuffer<real_t*> frame;     // 9 x size: normal, t1, t2
        SharedBuffer<real_t>  c0;        // size
        SharedBuffer<real_t>  lambda;    // size
        SharedBuffer<real_t*> lambda_t;  // 2 x size, in (t1, t2)
        SharedBuffer<real_t>  gamma;     // size

        static ALLinearised create(const ptrdiff_t n, const int nodes_per_pair = 4) {
            ALLinearised    l;
            const ptrdiff_t cap = std::max<ptrdiff_t>(n, 1);
            l.size              = n;
            l.nodes_per_pair    = nodes_per_pair;
            l.nodes             = create_host_buffer<idx_t>(nodes_per_pair, cap);
            l.w                 = create_host_buffer<real_t>(nodes_per_pair, cap);
            l.frame             = create_host_buffer<real_t>(9, cap);
            l.c0                = create_host_buffer<real_t>(cap);
            l.lambda            = create_host_buffer<real_t>(cap);
            l.lambda_t          = create_host_buffer<real_t>(2, cap);
            l.gamma             = create_host_buffer<real_t>(cap);
            return l;
        }
    };

    /// The surface the pairs live on: its vertices' body nodes, its faces (face_nodes surface vertices each:
    /// 3, triangles, or 4, quads wound around) and edges (2 each, as sccd numbers them).
    struct ALSurfaceView {
        const idx_t*        to_body{nullptr};
        const idx_t* const* faces{nullptr};
        const idx_t* const* edges{nullptr};
        int                 face_nodes{3};

        /// Node slots of a pair on this surface
        int nodes_per_pair() const { return face_nodes + 1; }
    };

    /// The surface vertices of a pair, s.nodes_per_pair() of them (an edge-edge pair's fifth slot repeats its
    /// first vertex)
    SFEM_INLINE void al_pair_vertices(const ALSurfaceView& s, const int kind, const idx_t first, const idx_t second, idx_t* const v) {
        if (kind == ALPairs::VERTEX_FACE) {
            v[0] = first;
            for (int k = 0; k < s.face_nodes; ++k) v[1 + k] = s.faces[k][second];
        } else {
            v[0] = s.edges[0][first];
            v[1] = s.edges[1][first];
            v[2] = s.edges[0][second];
            v[3] = s.edges[1][second];
            if (s.face_nodes == 4) v[4] = v[0];
        }
    }

    /// The body nodes of a pair (al_pair_vertices)
    SFEM_INLINE void al_pair_nodes(const ALSurfaceView& s, const int kind, const idx_t first, const idx_t second, idx_t* const v) {
        al_pair_vertices(s, kind, first, second, v);
        for (int k = 0; k < s.nodes_per_pair(); ++k) v[k] = s.to_body[v[k]];
    }

    /// Linearises the pairs at the path's displacement x (positions X + x) into lin (sized to pairs.size, its
    /// node slots s.nodes_per_pair()): closest points (vertex-triangle, vertex-quad with its parameters frozen,
    /// edge-edge), frame, c0 = distance - delta, and the multipliers, the friction one projected on the new
    /// tangent plane.
    inline void al_linearise(const ALPairs&                    pairs,
                             const ALSurfaceView&              s,
                             const real_t* const SFEM_RESTRICT X,
                             const real_t* const SFEM_RESTRICT x,
                             const real_t                      delta,
                             ALLinearised&                     lin) {
        const ptrdiff_t K   = pairs.size;
        const int       npp = s.nodes_per_pair();
        idx_t** const   nd  = lin.nodes->data();
        real_t** const  ww  = lin.w->data();
        real_t** const  fr  = lin.frame->data();

#pragma omp parallel for
        for (ptrdiff_t i = 0; i < K; ++i) {
            idx_t bn[AL_MAX_PAIR_NODES];
            al_pair_nodes(s, pairs.kind->data()[i], pairs.first->data()[i], pairs.second->data()[i], bn);

            real_t p[AL_MAX_PAIR_NODES][3];
            for (int j = 0; j < npp; ++j)
                for (int d = 0; d < 3; ++d) p[j][d] = X[3 * bn[j] + d] + x[3 * bn[j] + d];

            real_t r[3], wj[AL_MAX_PAIR_NODES] = {0, 0, 0, 0, 0};
            if (pairs.kind->data()[i] == ALPairs::VERTEX_FACE && npp == 5) {
                real_t ps, pt, S[3];
                al_point_quad_parameters(p[0], p[1], p[2], p[3], p[4], &ps, &pt);
                al_bilinear_point(p[1], p[2], p[3], p[4], ps, pt, S);
                for (int d = 0; d < 3; ++d) r[d] = p[0][d] - S[d];
                wj[0] = 1;
                wj[1] = -(1 - ps) * (1 - pt);
                wj[2] = -ps * (1 - pt);
                wj[3] = -ps * pt;
                wj[4] = -(1 - ps) * pt;
            } else if (pairs.kind->data()[i] == ALPairs::VERTEX_FACE) {
                real_t bc[3];
                al_point_triangle_barycentric(p[0], p[1], p[2], p[3], bc);
                for (int d = 0; d < 3; ++d) r[d] = p[0][d] - (bc[0] * p[1][d] + bc[1] * p[2][d] + bc[2] * p[3][d]);
                wj[0] = 1;
                wj[1] = -bc[0];
                wj[2] = -bc[1];
                wj[3] = -bc[2];
            } else {
                real_t sa, tb;
                al_edge_edge_parameters(p[0], p[1], p[2], p[3], &sa, &tb);
                for (int d = 0; d < 3; ++d) r[d] = (p[0][d] + sa * (p[1][d] - p[0][d])) - (p[2][d] + tb * (p[3][d] - p[2][d]));
                wj[0] = 1 - sa;
                wj[1] = sa;
                wj[2] = -(1 - tb);
                wj[3] = -tb;
            }

            for (int j = 0; j < npp; ++j) {
                nd[j][i] = bn[j];
                ww[j][i] = wj[j];
            }

            const real_t dist = std::sqrt(al_dot3(r, r));
            real_t       n[3], t1[3], t2[3];
            for (int d = 0; d < 3; ++d) n[d] = r[d] / std::max(dist, real_t(1e-300));
            al_tangent_basis(n, t1, t2);
            for (int d = 0; d < 3; ++d) {
                fr[d][i]     = n[d];
                fr[3 + d][i] = t1[d];
                fr[6 + d][i] = t2[d];
            }

            lin.c0->data()[i]     = dist - delta;
            lin.lambda->data()[i] = pairs.lambda->data()[i];
            lin.gamma->data()[i]  = pairs.gamma->data()[i];

            const real_t l3[3]         = {pairs.lambda_t->data()[0][i], pairs.lambda_t->data()[1][i], pairs.lambda_t->data()[2][i]};
            lin.lambda_t->data()[0][i] = al_dot3(t1, l3);
            lin.lambda_t->data()[1][i] = al_dot3(t2, l3);
        }
    }

    /// Gap c and slip (s1, s2) of pair i at y, linearised at x, the slip since the step's start xn; NPP the
    /// pairs' node slots
    template <int NPP>
    SFEM_INLINE void al_gap_and_slip_n(const ALLinearised&               lin,
                                     const ptrdiff_t                   i,
                                     const real_t* const SFEM_RESTRICT x,
                                     const real_t* const SFEM_RESTRICT xn,
                                     const real_t* const SFEM_RESTRICT y,
                                     real_t* const                     c,
                                     real_t* const                     s1,
                                     real_t* const                     s2) {
        const idx_t* const* const  nd = lin.nodes->data();
        const real_t* const* const ww = lin.w->data();
        const real_t* const* const fr = lin.frame->data();

        real_t dc[3] = {0, 0, 0}, ds[3] = {0, 0, 0};
        for (int j = 0; j < NPP; ++j) {
            const idx_t  v  = nd[j][i];
            const real_t wj = ww[j][i];
            for (int d = 0; d < 3; ++d) {
                dc[d] += wj * (y[3 * v + d] - x[3 * v + d]);
                ds[d] += wj * (y[3 * v + d] - xn[3 * v + d]);
            }
        }

        *c  = lin.c0->data()[i] + fr[0][i] * dc[0] + fr[1][i] * dc[1] + fr[2][i] * dc[2];
        *s1 = fr[3][i] * ds[0] + fr[4][i] * ds[1] + fr[5][i] * ds[2];
        *s2 = fr[6][i] * ds[0] + fr[7][i] * ds[1] + fr[8][i] * ds[2];
    }

    /// al_gap_and_slip_n for lin's node slots
    SFEM_INLINE void al_gap_and_slip(const ALLinearised&               lin,
                                     const ptrdiff_t                   i,
                                     const real_t* const SFEM_RESTRICT x,
                                     const real_t* const SFEM_RESTRICT xn,
                                     const real_t* const SFEM_RESTRICT y,
                                     real_t* const                     c,
                                     real_t* const                     s1,
                                     real_t* const                     s2) {
        if (lin.nodes_per_pair == 5) {
            al_gap_and_slip_n<5>(lin, i, x, xn, y, c, s1, s2);
        } else {
            al_gap_and_slip_n<4>(lin, i, x, xn, y, c, s1, s2);
        }
    }

    /// The Lagrangian's contact terms at y, multipliers fixed: sum_i gamma_i ((<lambda_i - mu c_i>_+^2 -
    /// lambda_i^2) / (2 mu) + friction_i / mu)
    template <int NPP>
    inline real_t al_energy_n(const ALLinearised&               lin,
                            const real_t                      mu,
                            const real_t                      friction,
                            const real_t* const SFEM_RESTRICT x,
                            const real_t* const SFEM_RESTRICT xn,
                            const real_t* const SFEM_RESTRICT y) {
        const real_t* const        lam = lin.lambda->data();
        const real_t* const* const lt  = lin.lambda_t->data();
        const real_t* const        gam = lin.gamma->data();

        real_t e = 0;
        for (ptrdiff_t i = 0; i < lin.size; ++i) {
            real_t c, s1, s2;
            al_gap_and_slip_n<NPP>(lin, i, x, xn, y, &c, &s1, &s2);

            const real_t pn = std::max(lam[i] - mu * c, real_t(0));
            e += gam[i] * (pn * pn - lam[i] * lam[i]) / (2 * mu);

            const real_t R  = friction * lam[i];
            const real_t z1 = lt[0][i] - mu * s1, z2 = lt[1][i] - mu * s2;
            const real_t nz = std::sqrt(z1 * z1 + z2 * z2);
            const real_t l2 = lt[0][i] * lt[0][i] + lt[1][i] * lt[1][i];
            const real_t et = nz <= R ? nz * nz / 2 - l2 / 2 : R * nz - R * R / 2 - l2 / 2;
            e += gam[i] * et / mu;
        }

        return e;
    }

    /// al_energy_n for lin's node slots
    inline real_t al_energy(const ALLinearised&               lin,
                            const real_t                      mu,
                            const real_t                      friction,
                            const real_t* const SFEM_RESTRICT x,
                            const real_t* const SFEM_RESTRICT xn,
                            const real_t* const SFEM_RESTRICT y) {
        return lin.nodes_per_pair == 5 ? al_energy_n<5>(lin, mu, friction, x, xn, y) : al_energy_n<4>(lin, mu, friction, x, xn, y);
    }

    /// g += the contact terms' gradient at y; M3 (9 x size, if not null): the 3 x 3 kernel of each pair's
    /// Hessian, block (j, k) = w_j w_k M3. all_pairs: the normal term on every pair (the damping while the path
    /// lags), else only where lambda - mu c > 0. Serial: the pairs scatter into shared nodes in a fixed order.
    template <int NPP>
    inline void al_gradient_and_kernels_n(const ALLinearised&               lin,
                                        const real_t                      mu,
                                        const real_t                      friction,
                                        const bool                        all_pairs,
                                        const real_t* const SFEM_RESTRICT x,
                                        const real_t* const SFEM_RESTRICT xn,
                                        const real_t* const SFEM_RESTRICT y,
                                        real_t* const SFEM_RESTRICT       g,
                                        real_t* const SFEM_RESTRICT       M3) {
        const idx_t* const* const  nd  = lin.nodes->data();
        const real_t* const* const ww  = lin.w->data();
        const real_t* const* const fr  = lin.frame->data();
        const real_t* const        lam = lin.lambda->data();
        const real_t* const* const lt  = lin.lambda_t->data();
        const real_t* const        gam = lin.gamma->data();

        for (ptrdiff_t i = 0; i < lin.size; ++i) {
            real_t c, s1, s2;
            al_gap_and_slip_n<NPP>(lin, i, x, xn, y, &c, &s1, &s2);

            const real_t pn    = std::max(lam[i] - mu * c, real_t(0));
            const real_t R     = friction * lam[i];
            const real_t z1    = lt[0][i] - mu * s1, z2 = lt[1][i] - mu * s2;
            const real_t nz    = std::sqrt(z1 * z1 + z2 * z2);
            const bool   stick = nz <= R;
            const real_t zh[2] = {z1 / std::max(nz, real_t(1e-300)), z2 / std::max(nz, real_t(1e-300))};

            const real_t gn  = -gam[i] * pn;
            const real_t gs1 = -(stick ? z1 : R * zh[0]) * gam[i];
            const real_t gs2 = -(stick ? z2 : R * zh[1]) * gam[i];

            const real_t n[3]  = {fr[0][i], fr[1][i], fr[2][i]};
            const real_t t1[3] = {fr[3][i], fr[4][i], fr[5][i]};
            const real_t t2[3] = {fr[6][i], fr[7][i], fr[8][i]};

            real_t gv[3];
            for (int d = 0; d < 3; ++d) gv[d] = gn * n[d] + gs1 * t1[d] + gs2 * t2[d];
            for (int j = 0; j < NPP; ++j) {
                const idx_t v = nd[j][i];
                for (int d = 0; d < 3; ++d) g[3 * v + d] += ww[j][i] * gv[d];
            }

            if (!M3) continue;

            const real_t hn  = mu * gam[i] * (all_pairs || pn > 0 ? 1 : 0);
            const real_t fac = stick ? 1 : R / std::max(nz, real_t(1e-300));

            real_t Hs[2][2];
            for (int a = 0; a < 2; ++a)
                for (int b = 0; b < 2; ++b) Hs[a][b] = mu * gam[i] * fac * ((a == b ? 1 : 0) - (stick ? 0 : zh[a] * zh[b]));

            const real_t* const T[2] = {t1, t2};
            real_t* const       m    = &M3[9 * i];
            for (int p = 0; p < 3; ++p) {
                for (int q = 0; q < 3; ++q) {
                    real_t v = hn * n[p] * n[q];
                    for (int a = 0; a < 2; ++a)
                        for (int b = 0; b < 2; ++b) v += T[a][p] * Hs[a][b] * T[b][q];
                    m[3 * p + q] = v;
                }
            }
        }
    }

    /// al_gradient_and_kernels_n for lin's node slots
    inline void al_gradient_and_kernels(const ALLinearised&               lin,
                                        const real_t                      mu,
                                        const real_t                      friction,
                                        const bool                        all_pairs,
                                        const real_t* const SFEM_RESTRICT x,
                                        const real_t* const SFEM_RESTRICT xn,
                                        const real_t* const SFEM_RESTRICT y,
                                        real_t* const SFEM_RESTRICT       g,
                                        real_t* const SFEM_RESTRICT       M3) {
        if (lin.nodes_per_pair == 5) {
            al_gradient_and_kernels_n<5>(lin, mu, friction, all_pairs, x, xn, y, g, M3);
        } else {
            al_gradient_and_kernels_n<4>(lin, mu, friction, all_pairs, x, xn, y, g, M3);
        }
    }

    /// Multiplier updates lambda <- <lambda - mu c>_+, lambda_t <- P_B(friction lambda)(lambda_t - mu s) at y;
    /// the largest changes (normal dn, friction dt) and the active mask
    inline void al_update_multipliers(ALLinearised&                     lin,
                                      const real_t                      mu,
                                      const real_t                      friction,
                                      const real_t* const SFEM_RESTRICT x,
                                      const real_t* const SFEM_RESTRICT xn,
                                      const real_t* const SFEM_RESTRICT y,
                                      real_t* const                     dn,
                                      real_t* const                     dt,
                                      int* const SFEM_RESTRICT          active) {
        real_t* const        lam = lin.lambda->data();
        real_t* const* const lt  = lin.lambda_t->data();

        *dn = 0;
        *dt = 0;
        for (ptrdiff_t i = 0; i < lin.size; ++i) {
            real_t c, s1, s2;
            al_gap_and_slip(lin, i, x, xn, y, &c, &s1, &s2);

            active[i]       = c - lam[i] / mu <= 0;
            const real_t l  = active[i] ? lam[i] - mu * c : 0;
            const real_t R  = friction * l;
            const real_t z1 = lt[0][i] - mu * s1, z2 = lt[1][i] - mu * s2;
            const real_t nz = std::sqrt(z1 * z1 + z2 * z2);

            real_t n1 = z1, n2 = z2;
            if (!(nz <= R)) {
                n1 = R / std::max(nz, real_t(1e-300)) * z1;
                n2 = R / std::max(nz, real_t(1e-300)) * z2;
            }
            if (!active[i]) n1 = n2 = 0;

            *dn      = std::max(*dn, std::abs(l - lam[i]));
            *dt      = std::max(*dt, std::hypot(n1 - lt[0][i], n2 - lt[1][i]));
            lam[i]   = l;
            lt[0][i] = n1;
            lt[1][i] = n2;
        }
    }

    /// Writes the multipliers back to the active set (same order; the friction one in 3D) and updates the
    /// weights: 1 on the active pairs, decayed by Gamma on the others
    inline void al_store_multipliers(const ALLinearised& lin, const int* const SFEM_RESTRICT active, const real_t Gamma, ALPairs& pairs) {
        const real_t* const* const fr = lin.frame->data();
        const real_t* const* const lt = lin.lambda_t->data();
        real_t* const* const       pt = pairs.lambda_t->data();

        for (ptrdiff_t i = 0; i < lin.size; ++i) {
            for (int d = 0; d < 3; ++d) pt[d][i] = lt[0][i] * fr[3 + d][i] + lt[1][i] * fr[6 + d][i];
            pairs.gamma->data()[i]  = active[i] ? 1 : pairs.gamma->data()[i] * Gamma;
            pairs.lambda->data()[i] = lin.lambda->data()[i];
        }
    }

    /// The smallest det F of the TET4 elements at the displacement x (Dinv: the inverse reference edge
    /// matrices, 9 per element)
    inline real_t al_min_det_jacobian_tet4(const ptrdiff_t                   n_elements,
                                           const idx_t* const* const         elements,
                                           const real_t* const SFEM_RESTRICT Dinv,
                                           const real_t* const SFEM_RESTRICT X,
                                           const real_t* const SFEM_RESTRICT x,
                                           ptrdiff_t* const                  n_inverted) {
        real_t    m   = INFINITY;
        ptrdiff_t inv = 0;
#pragma omp parallel for reduction(min : m) reduction(+ : inv)
        for (ptrdiff_t e = 0; e < n_elements; ++e) {
            const idx_t n0 = elements[0][e];
            real_t      Ds[9];
            for (int k = 0; k < 3; ++k) {
                const idx_t nk = elements[k + 1][e];
                for (int d = 0; d < 3; ++d) Ds[d * 3 + k] = (X[3 * nk + d] + x[3 * nk + d]) - (X[3 * n0 + d] + x[3 * n0 + d]);
            }
            const real_t* const Di = &Dinv[9 * e];
            real_t              F[9];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) {
                    real_t s = 0;
                    for (int k = 0; k < 3; ++k) s += Ds[i * 3 + k] * Di[k * 3 + j];
                    F[i * 3 + j] = s;
                }
            const real_t J = al_det3(F);
            m              = std::min(m, J);
            inv += !(J > 0);
        }
        if (n_inverted) *n_inverted = inv;
        return m;
    }

    /// The smallest det F of the HEX8 elements at the displacement x: the ratio of the Jacobians of the
    /// trilinear map at x and at the reference X, at the 8 corners and the centre (al_hex8_det_jacobian) and at
    /// the material's Gauss points (al_hex8_det_jacobian_gauss); n_inverted: the elements with a non-positive one
    inline real_t al_min_det_jacobian_hex8(const ptrdiff_t                   n_elements,
                                           const idx_t* const* const         elements,
                                           const real_t* const SFEM_RESTRICT X,
                                           const real_t* const SFEM_RESTRICT x,
                                           ptrdiff_t* const                  n_inverted) {
        real_t    m   = INFINITY;
        ptrdiff_t inv = 0;
#pragma omp parallel for reduction(min : m) reduction(+ : inv)
        for (ptrdiff_t e = 0; e < n_elements; ++e) {
            real_t ref[8][3], cur[8][3];
            for (int k = 0; k < 8; ++k) {
                const idx_t nk = elements[k][e];
                for (int d = 0; d < 3; ++d) {
                    ref[k][d] = X[3 * nk + d];
                    cur[k][d] = X[3 * nk + d] + x[3 * nk + d];
                }
            }
            bool bad = false;
            for (int at = 0; at < 9; ++at) {
                const real_t J = al_hex8_det_jacobian(cur, at) / al_hex8_det_jacobian(ref, at);
                m              = std::min(m, J);
                bad            = bad || !(J > 0);
            }
            real_t gc[8], gr[8];
            al_hex8_det_jacobian_gauss(cur, gc);
            al_hex8_det_jacobian_gauss(ref, gr);
            for (int q = 0; q < 8; ++q) {
                const real_t J = gc[q] / gr[q];
                m              = std::min(m, J);
                bad            = bad || !(J > 0);
            }
            inv += bad;
        }
        if (n_inverted) *n_inverted = inv;
        return m;
    }

}  // namespace sfem

#endif  // SFEM_AL_PAIR_KERNELS_HPP
