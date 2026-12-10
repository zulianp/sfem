#ifndef SFEM_AL_KERNELS_HPP
#define SFEM_AL_KERNELS_HPP

// Point kernels of the augmented-Lagrangian self-contact solver (sfem_ALSelfContact.hpp): 3 x 3 determinant
// and inverse, the vertex-triangle and edge-edge closest points, the tangent frame of a contact normal and the
// exact segment-triangle crossing test. The body's material is the generated operator
// GeneratedNeoHookeanKelvinVoigt (sfem_ALBody.hpp).

#include "sfem_base.hpp"

#include <algorithm>
#include <cmath>

namespace sfem {

    static SFEM_INLINE real_t al_dot3(const real_t* const SFEM_RESTRICT a, const real_t* const SFEM_RESTRICT b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    static SFEM_INLINE void al_cross3(const real_t* const SFEM_RESTRICT a,
                                      const real_t* const SFEM_RESTRICT b,
                                      real_t* const SFEM_RESTRICT       c) {
        c[0] = a[1] * b[2] - a[2] * b[1];
        c[1] = a[2] * b[0] - a[0] * b[2];
        c[2] = a[0] * b[1] - a[1] * b[0];
    }

    static SFEM_INLINE real_t al_det3(const real_t* const SFEM_RESTRICT A) {
        return A[0] * (A[4] * A[8] - A[5] * A[7]) - A[1] * (A[3] * A[8] - A[5] * A[6]) + A[2] * (A[3] * A[7] - A[4] * A[6]);
    }

    static SFEM_INLINE void al_inv3(const real_t* const SFEM_RESTRICT A, real_t* const SFEM_RESTRICT B) {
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
    static SFEM_INLINE void al_point_triangle_barycentric(const real_t* const SFEM_RESTRICT P,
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

        const auto safe = [](const real_t x) -> real_t { return std::abs(x) < 1e-300 ? 1e-300 : x; };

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
    static SFEM_INLINE void al_edge_edge_parameters(const real_t* const SFEM_RESTRICT a0,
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

        real_t ss = parallel ? 0 : std::clamp((B * E - C * D) / den, real_t(0), real_t(1));
        real_t tt = (B * ss + E) / C;

        const real_t tc = std::clamp(tt, real_t(0), real_t(1));
        if (tt != tc) ss = std::clamp((B * tc - D) / A, real_t(0), real_t(1));

        *s = ss;
        *t = tc;
    }

    /// Orthonormal tangents t1, t2 of the unit normal n (prototype2/proto2.tangent_basis).
    static SFEM_INLINE void al_tangent_basis(const real_t* const SFEM_RESTRICT n,
                                             real_t* const SFEM_RESTRICT       t1,
                                             real_t* const SFEM_RESTRICT       t2) {
        real_t e[3]                             = {0, 0, 0};
        e[std::abs(n[0]) < real_t(0.9) ? 0 : 1] = 1;

        const real_t en = al_dot3(e, n);
        for (int d = 0; d < 3; ++d) t1[d] = e[d] - en * n[d];

        const real_t l = std::sqrt(al_dot3(t1, t1));
        for (int d = 0; d < 3; ++d) t1[d] /= l;

        al_cross3(n, t1, t2);
    }

    /// (b - a) . ((c - a) x (d - a))
    static SFEM_INLINE real_t al_signed_volume(const real_t* const SFEM_RESTRICT a,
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
    static SFEM_INLINE bool al_segment_crosses_triangle(const real_t* const SFEM_RESTRICT P,
                                                        const real_t* const SFEM_RESTRICT Q,
                                                        const real_t* const SFEM_RESTRICT A,
                                                        const real_t* const SFEM_RESTRICT B,
                                                        const real_t* const SFEM_RESTRICT C,
                                                        const real_t                      tol) {
        const real_t sp = al_signed_volume(A, B, C, P);
        const real_t sq = al_signed_volume(A, B, C, Q);
        if (!(sp * sq <= 0) || !(std::max(std::abs(sp), std::abs(sq)) > tol)) return false;

        const real_t s1 = al_signed_volume(P, Q, A, B);
        const real_t s2 = al_signed_volume(P, Q, B, C);
        const real_t s3 = al_signed_volume(P, Q, C, A);
        return (s1 >= 0 && s2 >= 0 && s3 >= 0) || (s1 <= 0 && s2 <= 0 && s3 <= 0);
    }

}  // namespace sfem

#endif  // SFEM_AL_KERNELS_HPP
