#ifndef SFEM_AL_KERNELS_HPP
#define SFEM_AL_KERNELS_HPP

// Point kernels of the augmented-Lagrangian self-contact solver (sfem_ALSelfContact.hpp):
// - the tet4 element: compressible neo-Hookean plus a variational Kelvin-Voigt dissipation potential,
//   with its first Piola stress and dP/dF (row-major F, A[(i J), (k L)] = dP_iJ / dF_kL);
// - the vertex-triangle and edge-edge closest points, the tangent frame of a contact normal and the
//   exact segment-triangle crossing test.
// The element energy density per unit reference volume is
//   psi(F) + dt phi(Ed),  psi = mu / 2 (I_C - 3) - mu log J + lambda / 2 log^2 J,
//   phi = eta_s |Ed|^2 + (eta_b - 2 eta_s / 3) / 2 tr(Ed)^2,  Ed = (F^T F - Fn^T Fn) / (2 dt).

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

    /// Shape-function gradients of a tet4 from the inverse reference edge matrix (row k of Dinv for node k + 1).
    static SFEM_INLINE void al_tet4_gradients(const real_t* const SFEM_RESTRICT Dinv, real_t gN[4][3]) {
        for (int j = 0; j < 3; ++j) {
            gN[1][j] = Dinv[0 * 3 + j];
            gN[2][j] = Dinv[1 * 3 + j];
            gN[3][j] = Dinv[2 * 3 + j];
            gN[0][j] = -(gN[1][j] + gN[2][j] + gN[3][j]);
        }
    }

    /// Strain rate Ed = (F^T F - Fn^T Fn) / (2 dt) and viscous stress Sv = 2 eta_s Ed + (eta_b - 2 eta_s / 3) tr(Ed) I.
    static SFEM_INLINE void al_kv_strain_rate(const real_t                      eta_s,
                                              const real_t                      eta_b,
                                              const real_t* const SFEM_RESTRICT F,
                                              const real_t* const SFEM_RESTRICT Fn,
                                              const real_t                      dt,
                                              real_t* const SFEM_RESTRICT       Ed,
                                              real_t* const SFEM_RESTRICT       Sv) {
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                real_t a = 0, b = 0;
                for (int k = 0; k < 3; ++k) {
                    a += F[k * 3 + i] * F[k * 3 + j];
                    b += Fn[k * 3 + i] * Fn[k * 3 + j];
                }
                Ed[i * 3 + j] = (a - b) / (2 * dt);
            }
        }

        const real_t c  = eta_b - 2 * eta_s / 3;
        const real_t tr = Ed[0] + Ed[4] + Ed[8];
        for (int i = 0; i < 9; ++i) Sv[i] = 2 * eta_s * Ed[i];
        Sv[0] += c * tr;
        Sv[4] += c * tr;
        Sv[8] += c * tr;
    }

    /// Energy density psi(F) + dt phi(Ed); +inf if J <= 0.
    static SFEM_INLINE real_t al_nhkv_energy(const real_t                      mu,
                                             const real_t                      lambda,
                                             const real_t                      eta_s,
                                             const real_t                      eta_b,
                                             const real_t* const SFEM_RESTRICT F,
                                             const real_t* const SFEM_RESTRICT Fn,
                                             const real_t                      dt) {
        const real_t J = al_det3(F);
        if (!(J > 0)) return INFINITY;

        const real_t logJ = std::log(J);
        real_t       IC   = 0;
        for (int i = 0; i < 9; ++i) IC += F[i] * F[i];

        real_t Ed[9], Sv[9];
        al_kv_strain_rate(eta_s, eta_b, F, Fn, dt, Ed, Sv);
        real_t EE = 0;
        for (int i = 0; i < 9; ++i) EE += Ed[i] * Ed[i];
        const real_t tr = Ed[0] + Ed[4] + Ed[8];

        const real_t psi = mu / 2 * (IC - 3) - mu * logJ + lambda / 2 * logJ * logJ;
        const real_t phi = eta_s * EE + (eta_b - 2 * eta_s / 3) / 2 * tr * tr;
        return psi + dt * phi;
    }

    /// First Piola stress P = mu (F - F^-T) + lambda log J F^-T + F Sv.
    static SFEM_INLINE void al_nhkv_piola(const real_t                      mu,
                                          const real_t                      lambda,
                                          const real_t                      eta_s,
                                          const real_t                      eta_b,
                                          const real_t* const SFEM_RESTRICT F,
                                          const real_t* const SFEM_RESTRICT Fn,
                                          const real_t                      dt,
                                          real_t* const SFEM_RESTRICT       P) {
        real_t Fi[9], Ed[9], Sv[9];
        al_inv3(F, Fi);
        const real_t logJ = std::log(al_det3(F));
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                const real_t FiT = Fi[j * 3 + i];
                P[i * 3 + j]     = mu * (F[i * 3 + j] - FiT) + lambda * logJ * FiT;
            }
        }

        al_kv_strain_rate(eta_s, eta_b, F, Fn, dt, Ed, Sv);
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < 3; ++j) {
                real_t s = 0;
                for (int k = 0; k < 3; ++k) s += F[i * 3 + k] * Sv[k * 3 + j];
                P[i * 3 + j] += s;
            }
        }
    }

    /// A[(i J), (k L)] = dP_iJ / dF_kL (9 x 9, symmetric: P derives from an energy).
    static SFEM_INLINE void al_nhkv_dpdf(const real_t                      mu,
                                         const real_t                      lambda,
                                         const real_t                      eta_s,
                                         const real_t                      eta_b,
                                         const real_t* const SFEM_RESTRICT F,
                                         const real_t* const SFEM_RESTRICT Fn,
                                         const real_t                      dt,
                                         real_t* const SFEM_RESTRICT       A) {
        real_t Fi[9], Ed[9], Sv[9];
        al_inv3(F, Fi);
        const real_t logJ = std::log(al_det3(F));
        al_kv_strain_rate(eta_s, eta_b, F, Fn, dt, Ed, Sv);

        const real_t c = eta_b - 2 * eta_s / 3;
        const real_t a = mu - lambda * logJ;
        for (int i = 0; i < 3; ++i) {
            for (int J = 0; J < 3; ++J) {
                for (int k = 0; k < 3; ++k) {
                    for (int L = 0; L < 3; ++L) {
                        real_t v = 0;
                        if (i == k && J == L) v += mu;
                        v += a * Fi[J * 3 + k] * Fi[L * 3 + i];       // F^-T dF^T F^-T
                        v += lambda * Fi[J * 3 + i] * Fi[L * 3 + k];  // tr(F^-1 dF) F^-T
                        if (i == k) v += Sv[L * 3 + J];               // dF Sv

                        // F dSv: dEd_MJ / dF_kL = (d_ML F_kJ + F_kM d_JL) / (2 dt), dtr(Ed) / dF_kL = F_kL / dt
                        for (int M = 0; M < 3; ++M) {
                            const real_t dE = ((M == L ? F[k * 3 + J] : 0) + (J == L ? F[k * 3 + M] : 0)) / (2 * dt);
                            const real_t dS = 2 * eta_s * dE + (M == J ? c * F[k * 3 + L] / dt : 0);
                            v += F[i * 3 + M] * dS;
                        }

                        A[(i * 3 + J) * 9 + k * 3 + L] = v;
                    }
                }
            }
        }

        // Symmetric part (A is symmetric up to roundoff)
        for (int i = 0; i < 9; ++i) {
            for (int j = 0; j < i; ++j) {
                const real_t s = (A[i * 9 + j] + A[j * 9 + i]) / 2;
                A[i * 9 + j]   = s;
                A[j * 9 + i]   = s;
            }
        }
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
