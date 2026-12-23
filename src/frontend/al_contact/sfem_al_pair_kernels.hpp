#ifndef SFEM_AL_PAIR_KERNELS_HPP
#define SFEM_AL_PAIR_KERNELS_HPP

// The augmented-Lagrangian self-contact's pair kernels (ALSelfContactSolver): the active set linearised at
// the penetration-free path x, and the Lagrangian's contact terms over it. The data are structure-of-arrays
// buffers (ALPairs, ALLinearised); their views (raw pointers, by value) go to the per-pair and per-element
// functions here, SFEM_HOST_DEVICE: the host loops (sfem_ALPairOps.hpp) and the device kernels call the
// same code. The unknowns are displacements u (AoS, 3 per node): the gaps and slips of the linearisation read
// differences of displacements only, the closest points the positions X + u.
//
// A pair has 4 node slots on a triangle skin (TET4: vertex-triangle, edge-edge) and 8 on a quad skin (HEX8:
// face-face; vertex-quad, edge-edge and edge-face pairs fill 5, 4 and 6 of them and leave the rest at their
// first node with weight 0, so they add nothing). The per-pair loops are templated on that count (the _n
// kernels), and dispatched on it (AL_DISPATCH_NPP).

#include "sfem_ALPairs.hpp"
#include "sfem_al_kernels.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace sfem {

    /// The most node slots of a pair (face-face on a quad skin)
    static constexpr int AL_MAX_PAIR_NODES = 8;

/// Calls BODY with the compile-time constant NPP_ (4 or 8) equal to npp; anything else is an error (ERR)
#define AL_DISPATCH_NPP(npp, ERR, BODY) \
    do {                                \
        if ((npp) == 8) {               \
            constexpr int NPP_ = 8;     \
            BODY;                       \
        } else if ((npp) == 4) {        \
            constexpr int NPP_ = 4;     \
            BODY;                       \
        } else {                        \
            ERR;                        \
        }                               \
    } while (0)

    /// The pairs of the active set linearised at the path x (proto9.Lin): per pair `nodes_per_pair` body
    /// nodes with weights w (the closest-point combination: the gap's gradient is n sum_j w_j e_j), the
    /// contact frame (normal, t1, t2), c0 = d(x) - delta, the multipliers in that frame and the weight gamma.
    /// SoA, `size` pairs.
    struct ALLinearised {
        ptrdiff_t             size{0};
        int                   nodes_per_pair{4};  // 4: triangle skin, 8: quad skin
        SharedBuffer<idx_t*>  nodes;     // nodes_per_pair x size
        SharedBuffer<real_t*> w;         // nodes_per_pair x size
        SharedBuffer<real_t*> frame;     // 9 x size: normal, t1, t2
        SharedBuffer<real_t>  c0;        // size
        SharedBuffer<real_t>  lambda;    // size
        SharedBuffer<real_t*> lambda_t;  // 2 x size, in (t1, t2)
        SharedBuffer<real_t>  gamma;     // size

        /// n pairs of nodes_per_pair slots, in the memory of es
        static ALLinearised create(const ptrdiff_t n, const int nodes_per_pair = 4, const ExecutionSpace es = EXECUTION_SPACE_HOST) {
            ALLinearised    l;
            const ptrdiff_t cap = std::max<ptrdiff_t>(n, 1);
            l.size              = n;
            l.nodes_per_pair    = nodes_per_pair;
            l.nodes             = create_buffer<idx_t>(nodes_per_pair, cap, es);
            l.w                 = create_buffer<real_t>(nodes_per_pair, cap, es);
            l.frame             = create_buffer<real_t>(9, cap, es);
            l.c0                = create_buffer<real_t>(cap, es);
            l.lambda            = create_buffer<real_t>(cap, es);
            l.lambda_t          = create_buffer<real_t>(2, cap, es);
            l.gamma             = create_buffer<real_t>(cap, es);
            return l;
        }
    };

    /// ALLinearised's arrays, by value: the buffers' data() as they are, so the 2D ones' row pointers are in
    /// the buffers' memory space too (smesh keeps a device buffer's on the device)
    struct ALLinView {
        ptrdiff_t      size{0};
        int            npp{4};
        idx_t* const*  nodes{nullptr};     // npp rows
        real_t* const* w{nullptr};         // npp rows
        real_t* const* frame{nullptr};     // 9 rows: normal, t1, t2
        real_t*        c0{nullptr};
        real_t*        lambda{nullptr};
        real_t* const* lambda_t{nullptr};  // 2 rows
        real_t*        gamma{nullptr};
    };

    inline ALLinView al_view(const ALLinearised& l) {
        ALLinView v;
        v.size     = l.size;
        v.npp      = l.nodes_per_pair;
        v.nodes    = l.nodes->data();
        v.w        = l.w->data();
        v.frame    = l.frame->data();
        v.c0       = l.c0->data();
        v.lambda   = l.lambda->data();
        v.lambda_t = l.lambda_t->data();
        v.gamma    = l.gamma->data();
        return v;
    }

    /// ALPairs' arrays, by value (as ALLinView)
    struct ALPairsView {
        ptrdiff_t      size{0};
        int*           kind{nullptr};
        idx_t*         first{nullptr};
        idx_t*         second{nullptr};
        real_t*        lambda{nullptr};
        real_t* const* lambda_t{nullptr};  // 3 rows
        real_t*        gamma{nullptr};
    };

    inline ALPairsView al_view(const ALPairs& p) {
        ALPairsView v;
        v.size     = p.size;
        v.kind     = p.kind->data();
        v.first    = p.first->data();
        v.second   = p.second->data();
        v.lambda   = p.lambda->data();
        v.lambda_t = p.lambda_t->data();
        v.gamma    = p.gamma->data();
        return v;
    }

    /// The surface the pairs live on: its vertices' body nodes, its faces (face_nodes surface vertices each:
    /// 3, triangles, or 4, quads wound around) and edges (2 each, as sccd numbers them). By value; every
    /// pointer, the rows' included, in one memory space.
    struct ALSurfaceView {
        const idx_t*        to_body{nullptr};
        const idx_t* const* faces{nullptr};  // face_nodes rows
        const idx_t* const* edges{nullptr};  // 2 rows
        int                 face_nodes{3};

        /// Node slots of a pair on this surface: 4 on triangles, 8 on quads (face-face)
        SFEM_HOST_DEVICE int nodes_per_pair() const { return face_nodes == 4 ? 8 : 4; }
    };

    /// The view of a surface: body nodes of its vertices, its faces (face_nodes rows) and edges (2 rows)
    inline ALSurfaceView al_surface_view(const idx_t* const to_body, const idx_t* const* const faces, const idx_t* const* const edges, const int face_nodes) {
        ALSurfaceView v;
        v.to_body    = to_body;
        v.faces      = faces;
        v.edges      = edges;
        v.face_nodes = face_nodes;
        return v;
    }

    /// The pairs' node slots by node (the node -> pair-slot CSR of a linearisation): row k is node nodes[k],
    /// its slots slot[ptr[k]] .. slot[ptr[k + 1]] - 1, each npp * pair + slot, ascending. A slot repeating its
    /// pair's first node (the padding of a pair with fewer nodes than slots, weight 0) is not listed.
    struct ALSlotsView {
        ptrdiff_t      rows{0};
        const idx_t*   nodes{nullptr};
        const count_t* ptr{nullptr};
        const idx_t*   slot{nullptr};
    };

    /// The surface vertices of a pair, s.nodes_per_pair() of them: its first feature's, then its second's,
    /// the slots left over repeating the first vertex. The first feature holds *n_first of them.
    SFEM_HOST_DEVICE SFEM_INLINE int al_pair_vertices(const ALSurfaceView& s, const int kind, const idx_t first, const idx_t second, idx_t* const v) {
        int n = 0, n_first = 0;
        switch (kind) {
            case ALPairs::VERTEX_FACE:
                v[n++]  = first;
                n_first = n;
                for (int k = 0; k < s.face_nodes; ++k) v[n++] = s.faces[k][second];
                break;
            case ALPairs::EDGE_EDGE:
                v[n++]  = s.edges[0][first];
                v[n++]  = s.edges[1][first];
                n_first = n;
                v[n++]  = s.edges[0][second];
                v[n++]  = s.edges[1][second];
                break;
            case ALPairs::EDGE_FACE:
                v[n++]  = s.edges[0][first];
                v[n++]  = s.edges[1][first];
                n_first = n;
                for (int k = 0; k < s.face_nodes; ++k) v[n++] = s.faces[k][second];
                break;
            default:  // FACE_FACE
                for (int k = 0; k < s.face_nodes; ++k) v[n++] = s.faces[k][first];
                n_first = n;
                for (int k = 0; k < s.face_nodes; ++k) v[n++] = s.faces[k][second];
                break;
        }
        for (; n < s.nodes_per_pair(); ++n) v[n] = v[0];
        return n_first;
    }

    /// The body nodes of a pair (al_pair_vertices)
    SFEM_HOST_DEVICE SFEM_INLINE void al_pair_nodes(const ALSurfaceView& s, const int kind, const idx_t first, const idx_t second, idx_t* const v) {
        al_pair_vertices(s, kind, first, second, v);
        for (int k = 0; k < s.nodes_per_pair(); ++k) v[k] = s.to_body[v[k]];
    }

    /// Whether the pairs (sorted by key) hold the pair (kind, first, second): binary search
    SFEM_HOST_DEVICE SFEM_INLINE bool al_pairs_contain(const ALPairsView& p, const int kind, const idx_t first, const idx_t second) {
        ptrdiff_t lo = 0, hi = p.size;
        while (lo < hi) {
            const ptrdiff_t mid = (lo + hi) / 2;
            if (al_key_less(p.kind[mid], p.first[mid], p.second[mid], kind, first, second)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo < p.size && p.kind[lo] == kind && p.first[lo] == first && p.second[lo] == second;
    }

    /// Whether a vertex-face impact at time t is worth a pair: t < 1, and v not a corner of face f
    SFEM_HOST_DEVICE SFEM_INLINE bool al_vertex_face_impact(const ALSurfaceView& s, const idx_t v, const idx_t f, const real_t t) {
        if (!(t < 1)) return false;
        bool on = false;
        for (int j = 0; j < s.face_nodes; ++j) on = on || v == s.faces[j][f];
        return !on;
    }

    /// Whether an edge-edge impact at time t is worth a pair: t < 1, and the edges a and b share no vertex
    SFEM_HOST_DEVICE SFEM_INLINE bool al_edge_edge_impact(const ALSurfaceView& s, const idx_t a, const idx_t b, const real_t t) {
        if (!(t < 1)) return false;
        const idx_t* const* const ev = s.edges;
        return !(ev[0][a] == ev[0][b] || ev[0][a] == ev[1][b] || ev[1][a] == ev[0][b] || ev[1][a] == ev[1][b]);
    }

    /// Typed impacts, as the face-face query of a quad skin gives them (sccd CCD::find_face_face_impacts): per
    /// candidate a kind (ALPairs::Kind, -1 for none), the pair's (first, second) and its time. The arrays are
    /// in the memory of the filter they go to.
    struct ALTypedImpacts {
        ptrdiff_t           n{0};
        const int8_t*       kind{nullptr};
        const idx_t*        first{nullptr};
        const idx_t*        second{nullptr};
        const real_t*       toi{nullptr};
    };

    /// Whether an impact of the face-face query (sccd CCD::find_face_face_impacts: kind -1 for none) at time
    /// t is worth a pair: a kind, t < 1, and its two features sharing no vertex
    SFEM_HOST_DEVICE SFEM_INLINE bool al_typed_impact(const ALSurfaceView& s, const int kind, const idx_t first, const idx_t second, const real_t t) {
        if (kind < 0 || kind > ALPairs::FACE_FACE || !(t < 1)) return false;
        if (s.face_nodes != 4 && kind >= ALPairs::EDGE_FACE) return false;  // triangles are flat
        idx_t     v[AL_MAX_PAIR_NODES];
        const int n1 = al_pair_vertices(s, kind, first, second, v);
        const int n  = kind == ALPairs::VERTEX_FACE ? 1 + s.face_nodes : kind == ALPairs::EDGE_EDGE ? 4 : kind == ALPairs::EDGE_FACE ? 2 + s.face_nodes : 2 * s.face_nodes;
        for (int i = 0; i < n1; ++i)
            for (int j = n1; j < n; ++j)
                if (v[i] == v[j]) return false;
        return true;
    }

    /// Linearises pair i at the path's displacement x (positions X + x) into lin: closest points (vertex-
    /// triangle, edge-edge; on quads vertex-quad, segment-quad and quad-quad, their parameters frozen), frame, c0 = distance - delta, and the
    /// multipliers, the friction one projected on the new tangent plane
    SFEM_HOST_DEVICE SFEM_INLINE void al_linearise_pair(const ALPairsView&                pairs,
                                                        const ALSurfaceView&              s,
                                                        const real_t* const SFEM_RESTRICT X,
                                                        const real_t* const SFEM_RESTRICT x,
                                                        const real_t                      delta,
                                                        const ALLinView&                  lin,
                                                        const ptrdiff_t                   i) {
        const int npp  = s.nodes_per_pair();
        const int kind = pairs.kind[i];
        idx_t     bn[AL_MAX_PAIR_NODES];
        al_pair_nodes(s, kind, pairs.first[i], pairs.second[i], bn);

        real_t p[AL_MAX_PAIR_NODES][3];
        for (int j = 0; j < npp; ++j)
            for (int d = 0; d < 3; ++d) p[j][d] = X[3 * bn[j] + d] + x[3 * bn[j] + d];

        real_t    r[3], wj[AL_MAX_PAIR_NODES] = {0, 0, 0, 0, 0, 0, 0, 0};
        const bool quad = s.face_nodes == 4;
        if (kind == ALPairs::VERTEX_FACE && quad) {
            real_t ps, pt, S[3];
            al_point_quad_parameters(p[0], p[1], p[2], p[3], p[4], &ps, &pt);
            al_bilinear_point(p[1], p[2], p[3], p[4], ps, pt, S);
            for (int d = 0; d < 3; ++d) r[d] = p[0][d] - S[d];
            wj[0] = 1;
            wj[1] = -(1 - ps) * (1 - pt);
            wj[2] = -ps * (1 - pt);
            wj[3] = -ps * pt;
            wj[4] = -(1 - ps) * pt;
        } else if (kind == ALPairs::VERTEX_FACE) {
            real_t bc[3];
            al_point_triangle_barycentric(p[0], p[1], p[2], p[3], bc);
            for (int d = 0; d < 3; ++d) r[d] = p[0][d] - (bc[0] * p[1][d] + bc[1] * p[2][d] + bc[2] * p[3][d]);
            wj[0] = 1;
            wj[1] = -bc[0];
            wj[2] = -bc[1];
            wj[3] = -bc[2];
        } else if (kind == ALPairs::EDGE_EDGE) {
            real_t sa, tb;
            al_edge_edge_parameters(p[0], p[1], p[2], p[3], &sa, &tb);
            for (int d = 0; d < 3; ++d) r[d] = (p[0][d] + sa * (p[1][d] - p[0][d])) - (p[2][d] + tb * (p[3][d] - p[2][d]));
            wj[0] = 1 - sa;
            wj[1] = sa;
            wj[2] = -(1 - tb);
            wj[3] = -tb;
        } else if (kind == ALPairs::EDGE_FACE) {
            real_t a, ps, pt, S[3];
            al_segment_quad_parameters(p[0], p[1], &p[2], &a, &ps, &pt);
            al_bilinear_point(p[2], p[3], p[4], p[5], ps, pt, S);
            for (int d = 0; d < 3; ++d) r[d] = (p[0][d] + a * (p[1][d] - p[0][d])) - S[d];
            wj[0] = 1 - a;
            wj[1] = a;
            wj[2] = -(1 - ps) * (1 - pt);
            wj[3] = -ps * (1 - pt);
            wj[4] = -ps * pt;
            wj[5] = -(1 - ps) * pt;
        } else {  // FACE_FACE
            real_t y[4], A[3], B[3];
            al_quad_quad_parameters(&p[0], &p[4], y);
            al_bilinear_point(p[0], p[1], p[2], p[3], y[0], y[1], A);
            al_bilinear_point(p[4], p[5], p[6], p[7], y[2], y[3], B);
            for (int d = 0; d < 3; ++d) r[d] = A[d] - B[d];
            wj[0] = (1 - y[0]) * (1 - y[1]);
            wj[1] = y[0] * (1 - y[1]);
            wj[2] = y[0] * y[1];
            wj[3] = (1 - y[0]) * y[1];
            wj[4] = -(1 - y[2]) * (1 - y[3]);
            wj[5] = -y[2] * (1 - y[3]);
            wj[6] = -y[2] * y[3];
            wj[7] = -(1 - y[2]) * y[3];
        }

        for (int j = 0; j < npp; ++j) {
            lin.nodes[j][i] = bn[j];
            lin.w[j][i]     = wj[j];
        }

        const real_t dist = sqrt(al_dot3(r, r));
        real_t       n[3], t1[3], t2[3];
        for (int d = 0; d < 3; ++d) n[d] = r[d] / fmax(dist, real_t(1e-300));
        al_tangent_basis(n, t1, t2);
        for (int d = 0; d < 3; ++d) {
            lin.frame[d][i]     = n[d];
            lin.frame[3 + d][i] = t1[d];
            lin.frame[6 + d][i] = t2[d];
        }

        lin.c0[i]     = dist - delta;
        lin.lambda[i] = pairs.lambda[i];
        lin.gamma[i]  = pairs.gamma[i];

        const real_t l3[3]   = {pairs.lambda_t[0][i], pairs.lambda_t[1][i], pairs.lambda_t[2][i]};
        lin.lambda_t[0][i] = al_dot3(t1, l3);
        lin.lambda_t[1][i] = al_dot3(t2, l3);
    }

    /// Gap c and slip (s1, s2) of pair i at y, linearised at x, the slip since the step's start xn; NPP the
    /// pairs' node slots
    template <int NPP>
    SFEM_HOST_DEVICE SFEM_INLINE void al_gap_and_slip_n(const ALLinView&                  lin,
                                                        const ptrdiff_t                   i,
                                                        const real_t* const SFEM_RESTRICT x,
                                                        const real_t* const SFEM_RESTRICT xn,
                                                        const real_t* const SFEM_RESTRICT y,
                                                        real_t* const                     c,
                                                        real_t* const                     s1,
                                                        real_t* const                     s2) {
        real_t dc[3] = {0, 0, 0}, ds[3] = {0, 0, 0};
        for (int j = 0; j < NPP; ++j) {
            const idx_t  v  = lin.nodes[j][i];
            const real_t wj = lin.w[j][i];
            for (int d = 0; d < 3; ++d) {
                dc[d] += wj * (y[3 * v + d] - x[3 * v + d]);
                ds[d] += wj * (y[3 * v + d] - xn[3 * v + d]);
            }
        }

        real_t* const* const fr = lin.frame;
        *c                      = lin.c0[i] + fr[0][i] * dc[0] + fr[1][i] * dc[1] + fr[2][i] * dc[2];
        *s1                     = fr[3][i] * ds[0] + fr[4][i] * ds[1] + fr[5][i] * ds[2];
        *s2                     = fr[6][i] * ds[0] + fr[7][i] * ds[1] + fr[8][i] * ds[2];
    }

    /// al_gap_and_slip_n for lin's node slots
    SFEM_HOST_DEVICE SFEM_INLINE void al_gap_and_slip(const ALLinView&                  lin,
                                                      const ptrdiff_t                   i,
                                                      const real_t* const SFEM_RESTRICT x,
                                                      const real_t* const SFEM_RESTRICT xn,
                                                      const real_t* const SFEM_RESTRICT y,
                                                      real_t* const                     c,
                                                      real_t* const                     s1,
                                                      real_t* const                     s2) {
        if (lin.npp == 8) {
            al_gap_and_slip_n<8>(lin, i, x, xn, y, c, s1, s2);
        } else {
            al_gap_and_slip_n<4>(lin, i, x, xn, y, c, s1, s2);
        }
    }

    /// Adds pair i's contact terms at y, multipliers fixed, to *e: gamma_i (<lambda_i - mu c_i>_+^2 - lambda_i^2)
    /// / (2 mu), then gamma_i friction_i / mu (two additions, in that order)
    template <int NPP>
    SFEM_HOST_DEVICE SFEM_INLINE void al_energy_add(const ALLinView&                  lin,
                                                    const ptrdiff_t                   i,
                                                    const real_t                      mu,
                                                    const real_t                      friction,
                                                    const real_t* const SFEM_RESTRICT x,
                                                    const real_t* const SFEM_RESTRICT xn,
                                                    const real_t* const SFEM_RESTRICT y,
                                                    real_t* const                     e) {
        const real_t* const  lam = lin.lambda;
        const real_t* const  gam = lin.gamma;
        real_t* const* const lt  = lin.lambda_t;

        real_t c, s1, s2;
        al_gap_and_slip_n<NPP>(lin, i, x, xn, y, &c, &s1, &s2);

        const real_t pn = fmax(lam[i] - mu * c, real_t(0));
        *e += gam[i] * (pn * pn - lam[i] * lam[i]) / (2 * mu);

        const real_t R  = friction * lam[i];
        const real_t z1 = lt[0][i] - mu * s1, z2 = lt[1][i] - mu * s2;
        const real_t nz = sqrt(z1 * z1 + z2 * z2);
        const real_t l2 = lt[0][i] * lt[0][i] + lt[1][i] * lt[1][i];
        const real_t et = nz <= R ? nz * nz / 2 - l2 / 2 : R * nz - R * R / 2 - l2 / 2;
        *e += gam[i] * et / mu;
    }

    /// Pair i's force at y: the contact terms' gradient is w_j F on its node slots j (F: 3 values). M3 (if not
    /// null, 9 values): the 3 x 3 kernel of its Hessian, block (j, k) = w_j w_k M3. all_pairs: the normal term
    /// on every pair (the damping while the path lags), else only where lambda - mu c > 0.
    template <int NPP>
    SFEM_HOST_DEVICE SFEM_INLINE void al_force_pair(const ALLinView&                  lin,
                                                    const ptrdiff_t                   i,
                                                    const real_t                      mu,
                                                    const real_t                      friction,
                                                    const bool                        all_pairs,
                                                    const real_t* const SFEM_RESTRICT x,
                                                    const real_t* const SFEM_RESTRICT xn,
                                                    const real_t* const SFEM_RESTRICT y,
                                                    real_t* const SFEM_RESTRICT       F,
                                                    real_t* const SFEM_RESTRICT       M3) {
        real_t* const* const fr  = lin.frame;
        const real_t* const  lam = lin.lambda;
        real_t* const* const lt  = lin.lambda_t;
        const real_t* const  gam = lin.gamma;

        real_t c, s1, s2;
        al_gap_and_slip_n<NPP>(lin, i, x, xn, y, &c, &s1, &s2);

        const real_t pn    = fmax(lam[i] - mu * c, real_t(0));
        const real_t R     = friction * lam[i];
        const real_t z1    = lt[0][i] - mu * s1, z2 = lt[1][i] - mu * s2;
        const real_t nz    = sqrt(z1 * z1 + z2 * z2);
        const bool   stick = nz <= R;
        const real_t zh[2] = {z1 / fmax(nz, real_t(1e-300)), z2 / fmax(nz, real_t(1e-300))};

        const real_t gn  = -gam[i] * pn;
        const real_t gs1 = -(stick ? z1 : R * zh[0]) * gam[i];
        const real_t gs2 = -(stick ? z2 : R * zh[1]) * gam[i];

        const real_t n[3]  = {fr[0][i], fr[1][i], fr[2][i]};
        const real_t t1[3] = {fr[3][i], fr[4][i], fr[5][i]};
        const real_t t2[3] = {fr[6][i], fr[7][i], fr[8][i]};

        for (int d = 0; d < 3; ++d) F[d] = gn * n[d] + gs1 * t1[d] + gs2 * t2[d];

        if (!M3) return;

        const real_t hn  = mu * gam[i] * (all_pairs || pn > 0 ? 1 : 0);
        const real_t fac = stick ? 1 : R / fmax(nz, real_t(1e-300));

        real_t Hs[2][2];
        for (int a = 0; a < 2; ++a)
            for (int b = 0; b < 2; ++b) Hs[a][b] = mu * gam[i] * fac * ((a == b ? 1 : 0) - (stick ? 0 : zh[a] * zh[b]));

        const real_t* const T[2] = {t1, t2};
        for (int p = 0; p < 3; ++p) {
            for (int q = 0; q < 3; ++q) {
                real_t v = hn * n[p] * n[q];
                for (int a = 0; a < 2; ++a)
                    for (int b = 0; b < 2; ++b) v += T[a][p] * Hs[a][b] * T[b][q];
                M3[3 * p + q] = v;
            }
        }
    }

    /// Multiplier update of pair i at y: lambda <- <lambda - mu c>_+, lambda_t <- P_B(friction lambda)(lambda_t
    /// - mu s); returns whether it is active, its changes in dn (normal) and dt (friction)
    SFEM_HOST_DEVICE SFEM_INLINE int al_update_multipliers_pair(const ALLinView&                  lin,
                                                                const ptrdiff_t                   i,
                                                                const real_t                      mu,
                                                                const real_t                      friction,
                                                                const real_t* const SFEM_RESTRICT x,
                                                                const real_t* const SFEM_RESTRICT xn,
                                                                const real_t* const SFEM_RESTRICT y,
                                                                real_t* const                     dn,
                                                                real_t* const                     dt) {
        real_t* const        lam = lin.lambda;
        real_t* const* const lt  = lin.lambda_t;

        real_t c, s1, s2;
        al_gap_and_slip(lin, i, x, xn, y, &c, &s1, &s2);

        const int    active = c - lam[i] / mu <= 0;
        const real_t l      = active ? lam[i] - mu * c : 0;
        const real_t R      = friction * l;
        const real_t z1 = lt[0][i] - mu * s1, z2 = lt[1][i] - mu * s2;
        const real_t nz = sqrt(z1 * z1 + z2 * z2);

        real_t n1 = z1, n2 = z2;
        if (!(nz <= R)) {
            n1 = R / fmax(nz, real_t(1e-300)) * z1;
            n2 = R / fmax(nz, real_t(1e-300)) * z2;
        }
        if (!active) n1 = n2 = 0;

        *dn      = fabs(l - lam[i]);
        *dt      = hypot(n1 - lt[0][i], n2 - lt[1][i]);
        lam[i]   = l;
        lt[0][i] = n1;
        lt[1][i] = n2;
        return active;
    }

    /// Writes pair i's multipliers back to the active set (the friction one in 3D) and updates its weight: 1
    /// if active, else decayed by Gamma
    SFEM_HOST_DEVICE SFEM_INLINE void al_store_multipliers_pair(const ALLinView& lin, const ptrdiff_t i, const int active, const real_t Gamma, const ALPairsView& pairs) {
        for (int d = 0; d < 3; ++d) pairs.lambda_t[d][i] = lin.lambda_t[0][i] * lin.frame[3 + d][i] + lin.lambda_t[1][i] * lin.frame[6 + d][i];
        pairs.gamma[i]  = active ? 1 : pairs.gamma[i] * Gamma;
        pairs.lambda[i] = lin.lambda[i];
    }

    /// det F of TET4 element e at the displacement x (Dinv: the inverse reference edge matrices, 9 per element)
    SFEM_HOST_DEVICE SFEM_INLINE real_t al_det_tet4(const ptrdiff_t                   e,
                                                    const idx_t* const* const         elements,
                                                    const real_t* const SFEM_RESTRICT Dinv,
                                                    const real_t* const SFEM_RESTRICT X,
                                                    const real_t* const SFEM_RESTRICT x) {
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
        return al_det3(F);
    }

    /// The smallest det F of HEX8 element e at the displacement x: the ratio of the Jacobians of the trilinear
    /// map at x and at the reference X, at the 8 corners and the centre (al_hex8_det_jacobian); a non-positive
    /// one anywhere returns it (the element inverted)
    SFEM_HOST_DEVICE SFEM_INLINE real_t al_det_hex8(const ptrdiff_t                   e,
                                                    const idx_t* const* const         elements,
                                                    const real_t* const SFEM_RESTRICT X,
                                                    const real_t* const SFEM_RESTRICT x) {
        real_t ref[8][3], cur[8][3];
        for (int k = 0; k < 8; ++k) {
            const idx_t nk = elements[k][e];
            for (int d = 0; d < 3; ++d) {
                ref[k][d] = X[3 * nk + d];
                cur[k][d] = X[3 * nk + d] + x[3 * nk + d];
            }
        }
        real_t m   = INFINITY;
        bool   bad = false;
        for (int at = 0; at < 9; ++at) {
            const real_t J = al_hex8_det_jacobian(cur, at) / al_hex8_det_jacobian(ref, at);
            m              = fmin(m, J);
            bad            = bad || !(J > 0);
        }
        return bad ? fmin(m, real_t(0)) : m;
    }

    // DEBUG(hexfine): det F at the Gauss points, for the corner-vs-Gauss study
    /// Jacobian determinant of the trilinear map of the corners x (lattice order of al_hex8_det_jacobian) at the
    /// point p of the unit cube
    SFEM_HOST_DEVICE SFEM_INLINE real_t al_hex8_det_jacobian_at(const real_t (*const SFEM_RESTRICT x)[3], const real_t p[3]) {
        const int lat[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
        real_t    J[9]      = {0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < 8; ++k) {
            real_t dN[3];
            for (int a = 0; a < 3; ++a) {
                real_t v = lat[k][a] ? real_t(1) : real_t(-1);
                for (int b = 0; b < 3; ++b)
                    if (b != a) v *= lat[k][b] ? p[b] : real_t(1) - p[b];
                dN[a] = v;
            }
            for (int d = 0; d < 3; ++d)
                for (int a = 0; a < 3; ++a) J[d * 3 + a] += x[k][d] * dN[a];
        }
        return al_det3(J);
    }

    /// The smallest det F of HEX8 element e at the displacement x, at the 2 x 2 x 2 Gauss points: where the
    /// material's energy sees it (its quadrature), so the admissible set of the path matches the energy's. A
    /// non-positive one returns it (the element inverted)
    SFEM_HOST_DEVICE SFEM_INLINE real_t al_det_hex8_gauss(const ptrdiff_t                   e,
                                                    const idx_t* const* const         elements,
                                                    const real_t* const SFEM_RESTRICT X,
                                                    const real_t* const SFEM_RESTRICT x) {
        real_t ref[8][3], cur[8][3];
        for (int k = 0; k < 8; ++k) {
            const idx_t nk = elements[k][e];
            for (int d = 0; d < 3; ++d) {
                ref[k][d] = X[3 * nk + d];
                cur[k][d] = X[3 * nk + d] + x[3 * nk + d];
            }
        }
        const real_t g[2] = {real_t(0.21132486540518713), real_t(0.78867513459481287)};
        real_t       m    = INFINITY;
        bool         bad  = false;
        for (int q = 0; q < 8; ++q) {
            const real_t p[3] = {g[q & 1], g[(q >> 1) & 1], g[(q >> 2) & 1]};
            const real_t J    = al_hex8_det_jacobian_at(cur, p) / al_hex8_det_jacobian_at(ref, p);
            m                 = fmin(m, J);
            bad               = bad || !(J > 0);
        }
        return bad ? fmin(m, real_t(0)) : m;
    }

    /// EXPERIMENT(adaptive dt): the largest |ln det F(xb) - ln det F(xa)| of HEX8 element e at its 2 x 2 x 2
    /// Gauss points (the material's quadrature); +inf if either state inverts it
    SFEM_HOST_DEVICE SFEM_INLINE real_t al_log_det_change_hex8(const ptrdiff_t                   e,
                                                         const idx_t* const* const         elements,
                                                         const real_t* const SFEM_RESTRICT X,
                                                         const real_t* const SFEM_RESTRICT xa,
                                                         const real_t* const SFEM_RESTRICT xb) {
        real_t a[8][3], b[8][3];
        for (int k = 0; k < 8; ++k) {
            const idx_t nk = elements[k][e];
            for (int d = 0; d < 3; ++d) {
                a[k][d] = X[3 * nk + d] + xa[3 * nk + d];
                b[k][d] = X[3 * nk + d] + xb[3 * nk + d];
            }
        }
        const real_t g[2] = {real_t(0.21132486540518713), real_t(0.78867513459481287)};
        real_t       m    = 0;
        for (int q = 0; q < 8; ++q) {
            const real_t p[3] = {g[q & 1], g[(q >> 1) & 1], g[(q >> 2) & 1]};
            const real_t Ja = al_hex8_det_jacobian_at(a, p), Jb = al_hex8_det_jacobian_at(b, p);
            if (!(Ja > 0) || !(Jb > 0)) return INFINITY;
            m = fmax(m, fabs(log(Jb / Ja)));
        }
        return m;
    }

    /// EXPERIMENT(adaptive dt): |ln det F(xb) - ln det F(xa)| of TET4 element e; +inf if either state inverts it
    SFEM_HOST_DEVICE SFEM_INLINE real_t al_log_det_change_tet4(const ptrdiff_t                   e,
                                                         const idx_t* const* const         elements,
                                                         const real_t* const SFEM_RESTRICT Dinv,
                                                         const real_t* const SFEM_RESTRICT X,
                                                         const real_t* const SFEM_RESTRICT xa,
                                                         const real_t* const SFEM_RESTRICT xb) {
        const real_t Ja = al_det_tet4(e, elements, Dinv, X, xa), Jb = al_det_tet4(e, elements, Dinv, X, xb);
        if (!(Ja > 0) || !(Jb > 0)) return INFINITY;
        return fabs(log(Jb / Ja));
    }

}  // namespace sfem

#endif  // SFEM_AL_PAIR_KERNELS_HPP
