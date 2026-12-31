#ifndef SFEM_AL_KERNELS_HPP
#define SFEM_AL_KERNELS_HPP

// Point kernels of the augmented-Lagrangian self-contact solver (sfem_ALSelfContact.hpp): 3 x 3 determinant
// and inverse, the vertex-triangle, vertex-quad and edge-edge closest points, the tangent frame of a contact
// normal, the exact segment-triangle and segment-quad crossing tests and the HEX8 Jacobian. The body's
// material is the generated operator NeoHookeanKelvinVoigt (sfem_ALBody.hpp).

#if defined(__CUDACC__) || defined(__HIPCC__)
#include "line_p1_q2.cuh"
#else
#include "line_p1_q2.hpp"
#endif
#include "sfem_base.hpp"
#include "sfem_precision.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace sfem {

    /// Where these kernels stop telling numbers apart, by the precision of real_t: added to or put in place of a divisor
    /// that can be zero, what is small against a sum of products, and a step of Newton's method on parameters in [0, 1].
    static constexpr real_t AL_TINY     = by_precision<real_t>(1e-300, 1e-30);
    static constexpr real_t AL_PARALLEL = by_precision<real_t>(1e-10, 1e-6);
    static constexpr real_t AL_SMALL    = by_precision<real_t>(1e-12, 1e-6);
    static constexpr real_t AL_STEP     = by_precision<real_t>(1e-14, 1e-7);
    static constexpr real_t AL_EPS      = std::numeric_limits<real_t>::epsilon();

    /// Whether a line search takes the step r along a direction the energy falls by `slope` along: from E0 to E1 it falls
    /// enough, or changes by less than its rounding, told by `scale`, the largest energy or slope of the solve so far (an
    /// absolute number would take any step of a problem in units that make its energies small).
    static SFEM_INLINE bool al_takes_step(const real_t E0,
                                          const real_t E1,
                                          const real_t r,
                                          const real_t slope,
                                          const real_t scale) {
        return E1 <= E0 + real_t(1e-4) * r * slope || (std::isfinite(E1) && std::abs(E1 - E0) <= AL_SMALL * scale);
    }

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

        const auto safe = [](const real_t x) -> real_t { return fabs(x) < AL_TINY ? AL_TINY : x; };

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
        const bool   parallel = den <= AL_PARALLEL * A * C;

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

    /// The rounding of a squared distance f2 between points near S: a Newton step changing f2 by less is as good
    /// as its gradient says, whichever way f2 went.
    static SFEM_HOST_DEVICE SFEM_INLINE real_t al_distance2_noise(const real_t f2, const real_t* const SFEM_RESTRICT S) {
        const real_t d = 4 * AL_EPS * fmax(fmax(fabs(S[0]), fabs(S[1])), fabs(S[2]));
        return (2 * sqrt(f2) + d) * d;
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
            const real_t noise = al_distance2_noise(f, S);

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
                if (fn <= f + noise) break;
                lambda /= 2;
            }
            if (!(fn <= f + noise)) break;
            const real_t step = fmax(fabs(sn - s), fabs(tn - t));
            s                 = sn;
            t                 = tn;
            f                 = fn;
            if (step <= AL_STEP) break;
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

    // ------------------------------------------------------------------------------------ closest points of patches
    //
    // Edge-face and face-face pairs (quad skins) need the closest points of a segment and a bilinear quad, and
    // of two bilinear quads. Both are one problem: minimise f = |Sa(x0, x1) - Sb(x2, x3)|^2 / 2 over [0, 1]^4,
    // Sa and Sb wound quads (al_bilinear_point), a segment P0 P1 being the quad P0 P1 P1 P0 with its second
    // parameter held at 0. f is not convex on curved quads; its minimum over the closed box is the least of
    // the minima of its faces, so the routines below take the best of the lower-dimensional problems (vertex-
    // quad, edge-edge: exact or nearly) and refine it, and the box centre, by projected Newton, which moves
    // into an edge-face or face-face interior where the gradient points there.

    /// Point S and tangents Ss, St of the wound quad q (al_bilinear_point) at (s, t)
    static SFEM_HOST_DEVICE SFEM_INLINE void al_quad_frame(const real_t (*const SFEM_RESTRICT q)[3],
                                                           const real_t                       s,
                                                           const real_t                       t,
                                                           real_t* const SFEM_RESTRICT        S,
                                                           real_t* const SFEM_RESTRICT        Ss,
                                                           real_t* const SFEM_RESTRICT        St) {
        al_bilinear_point(q[0], q[1], q[2], q[3], s, t, S);
        for (int d = 0; d < 3; ++d) {
            Ss[d] = (1 - t) * (q[1][d] - q[0][d]) + t * (q[2][d] - q[3][d]);
            St[d] = (1 - s) * (q[3][d] - q[0][d]) + s * (q[2][d] - q[1][d]);
        }
    }

    /// |Sa(x0, x1) - Sb(x2, x3)|^2 / 2
    static SFEM_HOST_DEVICE SFEM_INLINE real_t al_patch_pair_value(const real_t (*const SFEM_RESTRICT qa)[3],
                                                                   const real_t (*const SFEM_RESTRICT qb)[3],
                                                                   const real_t* const SFEM_RESTRICT  x) {
        real_t A[3], B[3];
        al_bilinear_point(qa[0], qa[1], qa[2], qa[3], x[0], x[1], A);
        al_bilinear_point(qb[0], qb[1], qb[2], qb[3], x[2], x[3], B);
        real_t f = 0;
        for (int d = 0; d < 3; ++d) f += (A[d] - B[d]) * (A[d] - B[d]);
        return f / 2;
    }

    /// Projected Newton on f = |Sa(x0, x1) - Sb(x2, x3)|^2 / 2 over [0, 1]^4 from x (in place): variables
    /// whose bit is set in `held` stay put, and so does a variable on a bound the gradient pushes against.
    /// The exact Hessian where it is positive definite on the free variables, else Gauss-Newton; a
    /// backtracking step; at most 12 iterations. Returns f at x.
    static SFEM_HOST_DEVICE SFEM_INLINE real_t al_patch_pair_newton(const real_t (*const SFEM_RESTRICT qa)[3],
                                                                    const real_t (*const SFEM_RESTRICT qb)[3],
                                                                    const int                          held,
                                                                    real_t* const SFEM_RESTRICT        x) {
        real_t ka[3], kb[3];  // the twists: d2 S / ds dt
        for (int d = 0; d < 3; ++d) {
            ka[d] = qa[0][d] - qa[1][d] + qa[2][d] - qa[3][d];
            kb[d] = qb[0][d] - qb[1][d] + qb[2][d] - qb[3][d];
        }
        real_t f = al_patch_pair_value(qa, qb, x);
        for (int it = 0; it < 12; ++it) {
            real_t A[3], As[3], At[3], B[3], Bs[3], Bt[3], r[3];
            al_quad_frame(qa, x[0], x[1], A, As, At);
            al_quad_frame(qb, x[2], x[3], B, Bs, Bt);
            for (int d = 0; d < 3; ++d) {
                r[d] = A[d] - B[d];
                Bs[d] = -Bs[d];
                Bt[d] = -Bt[d];
            }
            const real_t* const c[4] = {As, At, Bs, Bt};
            real_t              g[4], H[4][4], trace = 0;
            bool                fr[4];
            int                 n_free = 0;
            for (int i = 0; i < 4; ++i) {
                g[i] = al_dot3(c[i], r);
                for (int j = 0; j < 4; ++j) H[i][j] = al_dot3(c[i], c[j]);
                trace += H[i][i];
                fr[i] = !((held >> i) & 1) && !((x[i] <= 0 && g[i] > 0) || (x[i] >= 1 && g[i] < 0));
                n_free += fr[i];
            }
            if (!n_free) break;

            // Exact Hessian (the twists), else Gauss-Newton; on the free variables, regularised
            real_t       dx[4] = {0, 0, 0, 0};
            const real_t reg   = AL_SMALL * trace + AL_TINY;
            bool         ok    = false;
            for (int pass = 0; pass < 2 && !ok; ++pass) {
                real_t L[4][4], y[4];
                for (int i = 0; i < 4; ++i) {
                    for (int j = 0; j < 4; ++j) L[i][j] = (fr[i] && fr[j]) ? H[i][j] : (i == j ? real_t(1) : real_t(0));
                    if (fr[i]) L[i][i] += reg;
                    y[i] = fr[i] ? -g[i] : real_t(0);
                }
                if (pass == 0) {
                    const real_t ta = al_dot3(r, ka), tb = -al_dot3(r, kb);
                    if (fr[0] && fr[1]) L[0][1] = L[1][0] = L[0][1] + ta;
                    if (fr[2] && fr[3]) L[2][3] = L[3][2] = L[2][3] + tb;
                }
                // Cholesky; a non-positive pivot: not positive definite
                ok = true;
                for (int k = 0; k < 4 && ok; ++k) {
                    real_t dk = L[k][k];
                    for (int m = 0; m < k; ++m) dk -= L[k][m] * L[k][m];
                    if (!(dk > 0)) {
                        ok = false;
                        break;
                    }
                    L[k][k] = sqrt(dk);
                    for (int i = k + 1; i < 4; ++i) {
                        real_t v = L[i][k];
                        for (int m = 0; m < k; ++m) v -= L[i][m] * L[k][m];
                        L[i][k] = v / L[k][k];
                    }
                }
                if (!ok) continue;
                for (int i = 0; i < 4; ++i) {
                    real_t v = y[i];
                    for (int m = 0; m < i; ++m) v -= L[i][m] * y[m];
                    y[i] = v / L[i][i];
                }
                for (int i = 3; i >= 0; --i) {
                    real_t v = y[i];
                    for (int m = i + 1; m < 4; ++m) v -= L[m][i] * dx[m];
                    dx[i] = v / L[i][i];
                }
            }
            if (!ok) break;

            const real_t noise = al_distance2_noise(2 * f, A) / 2;
            real_t       lambda = 1, xn[4], fn = f;
            for (int ls = 0; ls < 20; ++ls) {
                for (int i = 0; i < 4; ++i) xn[i] = fr[i] ? al_clamp01(x[i] + lambda * dx[i]) : x[i];
                fn = al_patch_pair_value(qa, qb, xn);
                if (fn <= f + noise) break;
                lambda /= 2;
            }
            if (!(fn <= f + noise)) break;
            real_t step = 0;
            for (int i = 0; i < 4; ++i) {
                step = fmax(step, fabs(xn[i] - x[i]));
                x[i] = xn[i];
            }
            f = fn;
            if (step <= AL_STEP) break;
        }
        return f;
    }

    /// The candidate y replaces x if it is closer
    static SFEM_HOST_DEVICE SFEM_INLINE void al_patch_pair_keep(const real_t (*const SFEM_RESTRICT qa)[3],
                                                                const real_t (*const SFEM_RESTRICT qb)[3],
                                                                const real_t* const SFEM_RESTRICT  y,
                                                                real_t* const SFEM_RESTRICT        x,
                                                                real_t* const SFEM_RESTRICT        f) {
        const real_t fy = al_patch_pair_value(qa, qb, y);
        if (fy < *f) {
            for (int i = 0; i < 4; ++i) x[i] = y[i];
            *f = fy;
        }
    }

    /// The sides of a wound quad: t = 0 (A B), s = 1 (B C), t = 1 (D C), s = 0 (A D); (corner of u = 0, of u = 1)
    static SFEM_HOST_DEVICE SFEM_INLINE void al_quad_side(const int e, int* const c0, int* const c1) {
        const int k[4][2] = {{0, 1}, {1, 2}, {3, 2}, {0, 3}};
        *c0               = k[e][0];
        *c1               = k[e][1];
    }

    /// Parameters (s, t) of side e of a wound quad at u along it (al_quad_side)
    static SFEM_HOST_DEVICE SFEM_INLINE void al_quad_side_point(const int e, const real_t u, real_t* const s, real_t* const t) {
        *s = e == 1 ? real_t(1) : e == 3 ? real_t(0) : u;
        *t = e == 0 ? real_t(0) : e == 2 ? real_t(1) : u;
    }

    /// Parameters of the closest points of segment P0 P1 (a) and the wound bilinear quad q (s, t): the best of
    /// the endpoints against the quad and the segment against the quad's sides, then projected Newton from it
    /// and from the centre (al_patch_pair_newton)
    static SFEM_HOST_DEVICE SFEM_INLINE void al_segment_quad_parameters(const real_t* const SFEM_RESTRICT  P0,
                                                                        const real_t* const SFEM_RESTRICT  P1,
                                                                        const real_t (*const SFEM_RESTRICT q)[3],
                                                                        real_t* const SFEM_RESTRICT        a,
                                                                        real_t* const SFEM_RESTRICT        s,
                                                                        real_t* const SFEM_RESTRICT        t) {
        real_t seg[4][3];
        for (int d = 0; d < 3; ++d) {
            seg[0][d] = seg[3][d] = P0[d];
            seg[1][d] = seg[2][d] = P1[d];
        }
        real_t x[4] = {0, 0, 0, 0}, f;
        al_point_quad_parameters(P0, q[0], q[1], q[2], q[3], &x[2], &x[3]);
        f = al_patch_pair_value(seg, q, x);
        {
            real_t y[4] = {1, 0, 0, 0};
            al_point_quad_parameters(P1, q[0], q[1], q[2], q[3], &y[2], &y[3]);
            al_patch_pair_keep(seg, q, y, x, &f);
        }
        for (int e = 0; e < 4; ++e) {
            int c0, c1;
            al_quad_side(e, &c0, &c1);
            real_t y[4] = {0, 0, 0, 0}, u;
            al_edge_edge_parameters(P0, P1, q[c0], q[c1], &y[0], &u);
            al_quad_side_point(e, u, &y[2], &y[3]);
            al_patch_pair_keep(seg, q, y, x, &f);
        }
        const int held = 2;  // the segment's second parameter
        real_t    c[4] = {real_t(0.5), 0, real_t(0.5), real_t(0.5)};
        f              = al_patch_pair_newton(seg, q, held, x);
        if (al_patch_pair_newton(seg, q, held, c) < f) {
            for (int i = 0; i < 4; ++i) x[i] = c[i];
        }
        *a = x[0];
        *s = x[2];
        *t = x[3];
    }

    /// Parameters x = (s1, t1, s2, t2) of the closest points of the wound bilinear quads qa and qb: the best of
    /// each one's corners against the other and of their sides pairwise, then projected Newton from it and
    /// from the centre (al_patch_pair_newton)
    static SFEM_HOST_DEVICE SFEM_INLINE void al_quad_quad_parameters(const real_t (*const SFEM_RESTRICT qa)[3],
                                                                     const real_t (*const SFEM_RESTRICT qb)[3],
                                                                     real_t* const SFEM_RESTRICT        x) {
        const real_t cs[4] = {0, 1, 1, 0}, ct[4] = {0, 0, 1, 1};  // the wound corners' parameters
        real_t       f     = INFINITY;
        for (int k = 0; k < 4; ++k) {
            real_t y[4] = {cs[k], ct[k], 0, 0};
            al_point_quad_parameters(qa[k], qb[0], qb[1], qb[2], qb[3], &y[2], &y[3]);
            al_patch_pair_keep(qa, qb, y, x, &f);
            real_t z[4] = {0, 0, cs[k], ct[k]};
            al_point_quad_parameters(qb[k], qa[0], qa[1], qa[2], qa[3], &z[0], &z[1]);
            al_patch_pair_keep(qa, qb, z, x, &f);
        }
        for (int ea = 0; ea < 4; ++ea) {
            int a0, a1;
            al_quad_side(ea, &a0, &a1);
            for (int eb = 0; eb < 4; ++eb) {
                int b0, b1;
                al_quad_side(eb, &b0, &b1);
                real_t ua, ub, y[4];
                al_edge_edge_parameters(qa[a0], qa[a1], qb[b0], qb[b1], &ua, &ub);
                al_quad_side_point(ea, ua, &y[0], &y[1]);
                al_quad_side_point(eb, ub, &y[2], &y[3]);
                al_patch_pair_keep(qa, qb, y, x, &f);
            }
        }
        real_t c[4] = {real_t(0.5), real_t(0.5), real_t(0.5), real_t(0.5)};
        f           = al_patch_pair_newton(qa, qb, 0, x);
        if (al_patch_pair_newton(qa, qb, 0, c) < f) {
            for (int i = 0; i < 4; ++i) x[i] = c[i];
        }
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
        if (fabs(k2) <= AL_SMALL * scale) {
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
