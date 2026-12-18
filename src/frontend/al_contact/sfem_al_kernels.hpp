#ifndef SFEM_AL_KERNELS_HPP
#define SFEM_AL_KERNELS_HPP

// Point kernels of the augmented-Lagrangian self-contact solver (sfem_ALSelfContact.hpp): 3 x 3 determinant
// and inverse, the vertex-triangle, vertex-quad and edge-edge closest points, the tangent frame of a contact
// normal, the exact segment-triangle and segment-quad crossing tests and the HEX8 Jacobian. The body's
// material is the generated operator GeneratedNeoHookeanKelvinVoigt (sfem_ALBody.hpp).

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "line_p1_q2.cuh"
#else
#include "line_p1_q2.hpp"
#endif
#include "sfem_base.hpp"

#include <algorithm>
#include <cmath>

namespace sfem {

    /// x clamped to [0, 1]
    static SFEM_HOST_DEVICE SFEM_INLINE real_t al_clamp01(const real_t x) { return x < 0 ? real_t(0) : (x > 1 ? real_t(1) : x); }

    static SFEM_HOST_DEVICE SFEM_INLINE real_t al_dot3(const real_t* const SFEM_RESTRICT a, const real_t* const SFEM_RESTRICT b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    static SFEM_HOST_DEVICE SFEM_INLINE void al_cross3(const real_t* const SFEM_RESTRICT a,
                                      const real_t* const SFEM_RESTRICT b,
                                      real_t* const SFEM_RESTRICT       c) {
        c[0] = a[1] * b[2] - a[2] * b[1];
        c[1] = a[2] * b[0] - a[0] * b[2];
        c[2] = a[0] * b[1] - a[1] * b[0];
    }

    static SFEM_HOST_DEVICE SFEM_INLINE real_t al_det3(const real_t* const SFEM_RESTRICT A) {
        return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
    }

    static SFEM_HOST_DEVICE SFEM_INLINE void al_inv3(const real_t* const SFEM_RESTRICT A, real_t* const SFEM_RESTRICT B) {
        const real_t id = 1 / al_det3(A);
        B[0]            = (A[4] * A[8] - A[5] * A[7]) * id;
        B[1]            = (A[2] * A[7] - A[1] * A[8]) * id;
        B[2]            = (A[1] * A[5] - A[2] * A[4]) * id;
        B[3]            = (A[5] * A[6] - A[3] * A[8]) * id;
        B[4]            = (A[0] * A[8] - A[2] * A[6]) * id;
        B[5]            = (A[2] * A[3] - A[0] * A[5]) * id;
        B[6]            = (A[3] * A[7] - A[4] * A[6]) * id;
        B[7]            = (A[1] * A[6] - A[0] * A[7]) * id;
        B[8]            = (A[0] * A[4] - A[1] * A[3]) * id;
    }

    /// Barycentric coordinates of the point of triangle ABC closest to P (Ericson, Real-Time Collision
    /// Detection 5.1.5). The cases are tested in the order of prototype2/ipc_distance.closest_bary (later ones
    /// win), so both give the same weights on the boundaries between regions.
    static SFEM_HOST_DEVICE SFEM_INLINE void al_point_triangle_barycentric(const real_t* const SFEM_RESTRICT P,
                                                          const real_t* const SFEM_RESTRICT A,
                                                          const real_t* const SFEM_RESTRICT B,
                                                          const real_t* const SFEM_RESTRICT C,
                                                          real_t* const SFEM_RESTRICT       bc) {
        real_t ab[3], ac[3], ap[3], bp[3], cp[3];
        for (int d = 0; d < 3; ++d) {
            ab[d] = B[d] - A[d];
            ac[d] = C[d] - A[d];
            ap[d] = P[d] - A[d];
            bp[d] = P[d] - B[d];
            cp[d] = P[d] - C[d];
        }

        const real_t d1 = al_dot3(ab, ap), d2 = al_dot3(ac, ap);
        const real_t d3 = al_dot3(ab, bp), d4 = al_dot3(ac, bp);
        const real_t d5 = al_dot3(ab, cp), d6 = al_dot3(ac, cp);
        const real_t vc = d1 * d4 - d3 * d2, vb = d5 * d2 - d1 * d6, va = d3 * d6 - d5 * d4;

        const auto safe = [](const real_t x) -> real_t { return fabs(x) < 1e-300 ? 1e-300 : x; };

        const real_t den = safe(va + vb + vc);
        bc[1]            = vb / den;
        bc[2]            = vc / den;
        bc[0]            = 1 - bc[1] - bc[2];

        real_t t = (d4 - d3) / safe((d4 - d3) + (d5 - d6));
        if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0) {
            bc[0] = 0;
            bc[1] = 1 - t;
            bc[2] = t;
        }

        t = d2 / safe(d2 - d6);
        if (vb <= 0 && d2 >= 0 && d6 <= 0) {
            bc[0] = 1 - t;
            bc[1] = 0;
            bc[2] = t;
        }

        if (d6 >= 0 && d5 <= d6) {
            bc[0] = 0;
            bc[1] = 0;
            bc[2] = 1;
        }

        t = d1 / safe(d1 - d3);
        if (vc <= 0 && d1 >= 0 && d3 <= 0) {
            bc[0] = 1 - t;
            bc[1] = t;
            bc[2] = 0;
        }

        if (d3 >= 0 && d4 <= d3) {
            bc[0] = 0;
            bc[1] = 1;
            bc[2] = 0;
        }

        if (d1 <= 0 && d2 <= 0) {
            bc[0] = 1;
            bc[1] = 0;
            bc[2] = 0;
        }
    }

    /// Closest-point parameters s on a0-a1 and t on b0-b1, clamped to [0, 1]; nearly parallel segments take
    /// s = 0 (prototype2/ipc_distance.ee_type).
    static SFEM_HOST_DEVICE SFEM_INLINE void al_edge_edge_parameters(const real_t* const SFEM_RESTRICT a0,
                                                    const real_t* const SFEM_RESTRICT a1,
                                                    const real_t* const SFEM_RESTRICT b0,
                                                    const real_t* const SFEM_RESTRICT b1,
                                                    real_t* const SFEM_RESTRICT       s,
                                                    real_t* const SFEM_RESTRICT       t) {
        real_t ea[3], eb[3], r[3];
        for (int d = 0; d < 3; ++d) {
            ea[d] = a1[d] - a0[d];
            eb[d] = b1[d] - b0[d];
            r[d]  = a0[d] - b0[d];
        }

        const real_t A = al_dot3(ea, ea), B = al_dot3(ea, eb), C = al_dot3(eb, eb);
        const real_t D = al_dot3(ea, r), E = al_dot3(eb, r);
        const real_t den      = A * C - B * B;
        const bool   parallel = den <= 1e-10 * A * C;

        real_t ss = parallel ? 0 : al_clamp01((B * E - C * D) / den);
        real_t tt = (B * ss + E) / C;

        const real_t tc = al_clamp01(tt);
        if (tt != tc) ss = al_clamp01((B * tc - D) / A);

        *s = ss;
        *t = tc;
    }

    /// Orthonormal tangents t1, t2 of the unit normal n (prototype2/proto2.tangent_basis).
    static SFEM_HOST_DEVICE SFEM_INLINE void al_tangent_basis(const real_t* const SFEM_RESTRICT n,
                                             real_t* const SFEM_RESTRICT       t1,
                                             real_t* const SFEM_RESTRICT       t2) {
        real_t e[3]                             = {0, 0, 0};
        e[fabs(n[0]) < real_t(0.9) ? 0 : 1] = 1;

        const real_t en = al_dot3(e, n);
        for (int d = 0; d < 3; ++d) t1[d] = e[d] - en * n[d];

        const real_t l = sqrt(al_dot3(t1, t1));
        for (int d = 0; d < 3; ++d) t1[d] /= l;

        al_cross3(n, t1, t2);
    }

    /// (b - a) . ((c - a) x (d - a))
    static SFEM_HOST_DEVICE SFEM_INLINE real_t al_signed_volume(const real_t* const SFEM_RESTRICT a,
                                               const real_t* const SFEM_RESTRICT b,
                                               const real_t* const SFEM_RESTRICT c,
                                               const real_t* const SFEM_RESTRICT d) {
        real_t ba[3], ca[3], da[3], cr[3];
        for (int k = 0; k < 3; ++k) {
            ba[k] = b[k] - a[k];
            ca[k] = c[k] - a[k];
            da[k] = d[k] - a[k];
        }

        al_cross3(ca, da, cr);
        return al_dot3(ba, cr);
    }

    /// Whether segment PQ crosses triangle ABC: P and Q on opposite sides of its plane, one of them clearly off
    /// it (|volume| > tol), and the line PQ through the triangle (prototype2/proto9.intersections).
    static SFEM_HOST_DEVICE SFEM_INLINE bool al_segment_crosses_triangle(const real_t* const SFEM_RESTRICT P,
                                                        const real_t* const SFEM_RESTRICT Q,
                                                        const real_t* const SFEM_RESTRICT A,
                                                        const real_t* const SFEM_RESTRICT B,
                                                        const real_t* const SFEM_RESTRICT C,
                                                        const real_t                      tol) {
        const real_t sp = al_signed_volume(A, B, C, P);
        const real_t sq = al_signed_volume(A, B, C, Q);
        if (!(sp * sq <= 0) || !(fmax(fabs(sp), fabs(sq)) > tol)) return false;

        const real_t s1 = al_signed_volume(P, Q, A, B);
        const real_t s2 = al_signed_volume(P, Q, B, C);
        const real_t s3 = al_signed_volume(P, Q, C, A);
        return (s1 >= 0 && s2 >= 0 && s3 >= 0) || (s1 <= 0 && s2 <= 0 && s3 <= 0);
    }

    /// The point of the bilinear quad S(s, t) = (1-s)(1-t) A + s(1-t) B + s t C + (1-s) t D (corners wound
    /// around it, as smesh stores a quad) at parameter (s, t)
    static SFEM_HOST_DEVICE SFEM_INLINE void al_bilinear_point(const real_t* const SFEM_RESTRICT A,
                                              const real_t* const SFEM_RESTRICT B,
                                              const real_t* const SFEM_RESTRICT C,
                                              const real_t* const SFEM_RESTRICT D,
                                              const real_t                      s,
                                              const real_t                      t,
                                              real_t* const SFEM_RESTRICT       S) {
        const real_t wa = (1 - s) * (1 - t), wb = s * (1 - t), wc = s * t, wd = (1 - s) * t;
        for (int d = 0; d < 3; ++d) S[d] = wa * A[d] + wb * B[d] + wc * C[d] + wd * D[d];
    }

    /// Parameters (s, t) of the point of the bilinear quad ABCD (al_bilinear_point) closest to P: projected
    /// Newton on [0, 1]^2 (Gauss-Newton where the Hessian is not positive definite, a backtracking step), at
    /// most 8 iterations from the closer of the split triangles ABC, ACD; then the closest points of the four
    /// edges, the closest of all candidates winning. Exact for a planar quad.
    static SFEM_HOST_DEVICE SFEM_INLINE void al_point_quad_parameters(const real_t* const SFEM_RESTRICT P,
                                                     const real_t* const SFEM_RESTRICT A,
                                                     const real_t* const SFEM_RESTRICT B,
                                                     const real_t* const SFEM_RESTRICT C,
                                                     const real_t* const SFEM_RESTRICT D,
                                                     real_t* const SFEM_RESTRICT       s_out,
                                                     real_t* const SFEM_RESTRICT       t_out) {
        const auto dist2 = [&](const real_t s, const real_t t) {
            real_t S[3];
            al_bilinear_point(A, B, C, D, s, t, S);
            real_t r = 0;
            for (int d = 0; d < 3; ++d) r += (S[d] - P[d]) * (S[d] - P[d]);
            return r;
        };

        // Start: the closer split triangle's closest point in (s, t); ABC is (0,0) (1,0) (1,1), ACD (0,0) (1,1) (0,1)
        real_t s, t, f;
        {
            real_t b1[3], b2[3];
            al_point_triangle_barycentric(P, A, B, C, b1);
            al_point_triangle_barycentric(P, A, C, D, b2);
            const real_t s1 = b1[1] + b1[2], t1 = b1[2];
            const real_t s2 = b2[1], t2 = b2[1] + b2[2];
            const real_t f1 = dist2(s1, t1), f2 = dist2(s2, t2);
            const bool   first = f1 <= f2;
            s                  = first ? s1 : s2;
            t                  = first ? t1 : t2;
            f                  = first ? f1 : f2;
        }

        real_t q[3];
        for (int d = 0; d < 3; ++d) q[d] = A[d] - B[d] + C[d] - D[d];

        for (int it = 0; it < 8; ++it) {
            real_t S[3], Ss[3], St[3], r[3];
            al_bilinear_point(A, B, C, D, s, t, S);
            for (int d = 0; d < 3; ++d) {
                Ss[d] = (1 - t) * (B[d] - A[d]) + t * (C[d] - D[d]);
                St[d] = (1 - s) * (D[d] - A[d]) + s * (C[d] - B[d]);
                r[d]  = S[d] - P[d];
            }
            const real_t gs = al_dot3(r, Ss), gt = al_dot3(r, St);
            const real_t hss = al_dot3(Ss, Ss), htt = al_dot3(St, St), hgn = al_dot3(Ss, St);
            real_t       hst = hgn + al_dot3(r, q);
            if (!(hss * htt - hst * hst > 0)) hst = hgn;  // Gauss-Newton
            const real_t det = hss * htt - hst * hst;
            if (!(det > 0)) break;

            // A variable on its bound with the gradient pushing outwards stays there
            const bool fs = (s <= 0 && gs > 0) || (s >= 1 && gs < 0);
            const bool ft = (t <= 0 && gt > 0) || (t >= 1 && gt < 0);
            if (fs && ft) break;
            real_t ds = 0, dt = 0;
            if (fs) {
                dt = -gt / htt;
            } else if (ft) {
                ds = -gs / hss;
            } else {
                ds = -(htt * gs - hst * gt) / det;
                dt = -(hss * gt - hst * gs) / det;
            }

            real_t lambda = 1, sn = s, tn = t, fn = f;
            for (int ls = 0; ls < 20; ++ls) {
                sn = al_clamp01(s + lambda * ds);
                tn = al_clamp01(t + lambda * dt);
                fn = dist2(sn, tn);
                if (fn <= f) break;
                lambda /= 2;
            }
            if (!(fn <= f)) break;
            const real_t step = fmax(fabs(sn - s), fabs(tn - t));
            s                 = sn;
            t                 = tn;
            f                 = fn;
            if (step <= real_t(1e-14)) break;
        }

        // The edges t = 0, s = 1, t = 1, s = 0
        const real_t* const E[4][2] = {{A, B}, {B, C}, {D, C}, {A, D}};
        for (int e = 0; e < 4; ++e) {
            real_t ab[3], ap[3];
            for (int d = 0; d < 3; ++d) {
                ab[d] = E[e][1][d] - E[e][0][d];
                ap[d] = P[d] - E[e][0][d];
            }
            const real_t len2 = al_dot3(ab, ab);
            const real_t u    = len2 > 0 ? al_clamp01(al_dot3(ab, ap) / len2) : real_t(0);
            const real_t se   = e == 1 ? real_t(1) : e == 3 ? real_t(0) : u;
            const real_t te   = e == 0 ? real_t(0) : e == 2 ? real_t(1) : u;
            const real_t fe   = dist2(se, te);
            if (fe < f) {
                s = se;
                t = te;
                f = fe;
            }
        }

        *s_out = s;
        *t_out = t;
    }

    /// Whether segment PQ crosses the bilinear quad ABCD (al_bilinear_point): the line through P and Q meets
    /// it at parameters in [0, 1]^2 (projected along PQ, the quad is a planar bilinear map, inverted at the
    /// line's trace by a quadratic), within the segment. Segments shorter than tol are not tested.
    static SFEM_HOST_DEVICE SFEM_INLINE bool al_segment_crosses_quad(const real_t* const SFEM_RESTRICT P,
                                                    const real_t* const SFEM_RESTRICT Q,
                                                    const real_t* const SFEM_RESTRICT A,
                                                    const real_t* const SFEM_RESTRICT B,
                                                    const real_t* const SFEM_RESTRICT C,
                                                    const real_t* const SFEM_RESTRICT D,
                                                    const real_t                      tol) {
        real_t dir[3];
        for (int k = 0; k < 3; ++k) dir[k] = Q[k] - P[k];
        const real_t len2 = al_dot3(dir, dir);
        if (!(len2 > tol * tol)) return false;

        // Two directions orthogonal to the segment: in their plane the line is the origin
        real_t n[3], a[3], b[3];
        for (int k = 0; k < 3; ++k) n[k] = dir[k] / sqrt(len2);
        al_tangent_basis(n, a, b);

        const real_t* const X[4] = {A, B, C, D};
        real_t              p[4][2];
        for (int c = 0; c < 4; ++c) {
            real_t v[3];
            for (int k = 0; k < 3; ++k) v[k] = X[c][k] - P[k];
            p[c][0] = al_dot3(a, v);
            p[c][1] = al_dot3(b, v);
        }

        // p0 + s e + t f + s t g = 0, so cross(h - t f, e + t g) = 0 with h = -p0: k2 t^2 + k1 t + k0 = 0
        const auto   cr   = [](const real_t* const u, const real_t* const v) { return u[0] * v[1] - u[1] * v[0]; };
        const real_t e[2] = {p[1][0] - p[0][0], p[1][1] - p[0][1]};
        const real_t f[2] = {p[3][0] - p[0][0], p[3][1] - p[0][1]};
        const real_t g[2] = {p[0][0] - p[1][0] + p[2][0] - p[3][0], p[0][1] - p[1][1] + p[2][1] - p[3][1]};
        const real_t h[2] = {-p[0][0], -p[0][1]};
        const real_t k2 = cr(g, f), k1 = cr(e, f) + cr(h, g), k0 = cr(h, e);

        real_t       roots[2];
        int          nr    = 0;
        const real_t scale = fmax(fmax(fabs(k2), fabs(k1)), fabs(k0));
        if (!(scale > 0)) return false;
        if (fabs(k2) <= real_t(1e-12) * scale) {
            if (fabs(k1) > 0) roots[nr++] = -k0 / k1;
        } else {
            const real_t disc = k1 * k1 - 4 * k2 * k0;
            if (disc < 0) return false;
            const real_t sq = sqrt(disc);
            const real_t qq = -real_t(0.5) * (k1 + (k1 >= 0 ? sq : -sq));
            roots[nr++]     = qq / k2;
            if (qq != 0) roots[nr++] = k0 / qq;
        }

        for (int i = 0; i < nr; ++i) {
            const real_t t = roots[i];
            if (!(t >= 0 && t <= 1)) continue;
            const real_t den[2] = {e[0] + t * g[0], e[1] + t * g[1]};
            const int    c      = fabs(den[0]) >= fabs(den[1]) ? 0 : 1;
            if (!(fabs(den[c]) > 0)) continue;
            const real_t s = (h[c] - t * f[c]) / den[c];
            if (!(s >= 0 && s <= 1)) continue;
            real_t S[3], v[3];
            al_bilinear_point(A, B, C, D, s, t, S);
            for (int k = 0; k < 3; ++k) v[k] = S[k] - P[k];
            const real_t tau = al_dot3(v, dir) / len2;
            if (tau >= 0 && tau <= 1) return true;
        }
        return false;
    }

    /// det of the Jacobian of the trilinear HEX8 map through the corners x (smesh's order: 0-3 the bottom face
    /// wound around, 4-7 above them) at corner `at` (0-7) or at the centre (8)
    static SFEM_HOST_DEVICE SFEM_INLINE real_t al_hex8_det_jacobian(const real_t (*const SFEM_RESTRICT x)[3], const int at) {
        // Corner k is the lattice point (i, j, l) of the unit cube; idx[i][j][l] the corner at (i, j, l)
        const int lat[8][3]    = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
        const int idx[2][2][2] = {{{0, 4}, {3, 7}}, {{1, 5}, {2, 6}}};
        real_t           J[9];
        if (at < 8) {
            const int i = lat[at][0], j = lat[at][1], l = lat[at][2];
            for (int d = 0; d < 3; ++d) {
                J[d * 3 + 0] = x[idx[1][j][l]][d] - x[idx[0][j][l]][d];
                J[d * 3 + 1] = x[idx[i][1][l]][d] - x[idx[i][0][l]][d];
                J[d * 3 + 2] = x[idx[i][j][1]][d] - x[idx[i][j][0]][d];
            }
        } else {
            for (int d = 0; d < 3; ++d) {
                real_t g0 = 0, g1 = 0, g2 = 0;
                for (int u = 0; u < 2; ++u)
                    for (int v = 0; v < 2; ++v) {
                        g0 += x[idx[1][u][v]][d] - x[idx[0][u][v]][d];
                        g1 += x[idx[u][1][v]][d] - x[idx[u][0][v]][d];
                        g2 += x[idx[u][v][1]][d] - x[idx[u][v][0]][d];
                    }
                J[d * 3 + 0] = g0 / 4;
                J[d * 3 + 1] = g1 / 4;
                J[d * 3 + 2] = g2 / 4;
            }
        }
        return al_det3(J);
    }

    /// det of the Jacobian of the trilinear HEX8 map through the corners x (as al_hex8_det_jacobian) at the HEX8
    /// materials' 2 x 2 x 2 Gauss points (ref_line_p1_q2, shape a at point p: N[2 p + a]): det[qx + 2 qy + 4 qz]
    static SFEM_HOST_DEVICE SFEM_INLINE void al_hex8_det_jacobian_gauss(const real_t (*const SFEM_RESTRICT x)[3], real_t* const SFEM_RESTRICT det) {
        const int           idx[2][2][2] = {{{0, 4}, {3, 7}}, {{1, 5}, {2, 6}}};
        const real_t* const N            = codegen::ref_line_p1_q2<real_t>::shape_1d();
        // dx/dxi_a is constant along xi_a: g[a][s][t] at the points s, t of the other two axes (in order)
        real_t g[3][2][2][3];
        for (int d = 0; d < 3; ++d) {
            real_t e[3][2][2];
            for (int u = 0; u < 2; ++u)
                for (int v = 0; v < 2; ++v) {
                    e[0][u][v] = x[idx[1][u][v]][d] - x[idx[0][u][v]][d];
                    e[1][u][v] = x[idx[u][1][v]][d] - x[idx[u][0][v]][d];
                    e[2][u][v] = x[idx[u][v][1]][d] - x[idx[u][v][0]][d];
                }
            for (int a = 0; a < 3; ++a)
                for (int s = 0; s < 2; ++s)
                    for (int t = 0; t < 2; ++t) {
                        real_t acc = 0;
                        for (int u = 0; u < 2; ++u)
                            for (int v = 0; v < 2; ++v) acc += N[2 * s + u] * N[2 * t + v] * e[a][u][v];
                        g[a][s][t][d] = acc;
                    }
        }
        for (int q = 0; q < 8; ++q) {
            const int px = q % 2, py = (q / 2) % 2, pz = q / 4;
            real_t    J[9];
            for (int d = 0; d < 3; ++d) {
                J[d * 3 + 0] = g[0][py][pz][d];
                J[d * 3 + 1] = g[1][px][pz][d];
                J[d * 3 + 2] = g[2][px][py][d];
            }
            det[q] = al_det3(J);
        }
    }

}  // namespace sfem

#endif  // SFEM_AL_KERNELS_HPP
