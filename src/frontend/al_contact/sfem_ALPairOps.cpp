#include "sfem_ALPairOps.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

namespace sfem {

    namespace {

        // Sums over pairs go chunk by chunk, each in order, then the chunks' sums in order: the same bits for
        // every thread count
        constexpr ptrdiff_t CHUNK = 4096;

        template <int NPP>
        real_t energy_n(const ALLinView& v, const real_t mu, const real_t friction, const real_t* const x, const real_t* const xn, const real_t* const y) {
            const ptrdiff_t     nc = (v.size + CHUNK - 1) / CHUNK;
            std::vector<real_t> part(nc, 0);
#pragma omp parallel for schedule(static)
            for (ptrdiff_t c = 0; c < nc; ++c) {
                real_t          e   = 0;
                const ptrdiff_t end = std::min(v.size, (c + 1) * CHUNK);
                for (ptrdiff_t i = c * CHUNK; i < end; ++i) al_energy_add<NPP>(v, i, mu, friction, x, xn, y, &e);
                part[c] = e;
            }
            // One chunk: the sum of adding the terms one after the other
            real_t e = nc ? part[0] : 0;
            for (ptrdiff_t c = 1; c < nc; ++c) e += part[c];
            return e;
        }

        template <int NPP>
        void forces_n(const ALLinView& v,
                      const real_t     mu,
                      const real_t     friction,
                      const bool       all_pairs,
                      const real_t* const x,
                      const real_t* const xn,
                      const real_t* const y,
                      real_t* const       F,
                      real_t* const       M3) {
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < v.size; ++i) al_force_pair<NPP>(v, i, mu, friction, all_pairs, x, xn, y, &F[3 * i], M3 ? &M3[9 * i] : nullptr);
        }

    }  // namespace

    void al_linearise(const ALPairs&                    pairs,
                      const ALSurfaceView&              s,
                      const real_t* const SFEM_RESTRICT X,
                      const real_t* const SFEM_RESTRICT x,
                      const real_t                      delta,
                      ALLinearised&                     lin) {
        const ALPairsView pv = al_view(pairs);
        const ALLinView   lv = al_view(lin);
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < pairs.size; ++i) al_linearise_pair(pv, s, X, x, delta, lv, i);
    }

    real_t al_energy(const ALLinearised&               lin,
                     const real_t                      mu,
                     const real_t                      friction,
                     const real_t* const SFEM_RESTRICT x,
                     const real_t* const SFEM_RESTRICT xn,
                     const real_t* const SFEM_RESTRICT y) {
        const ALLinView v = al_view(lin);
        return v.npp == 5 ? energy_n<5>(v, mu, friction, x, xn, y) : energy_n<4>(v, mu, friction, x, xn, y);
    }

    void al_pair_forces(const ALLinearised&               lin,
                        const real_t                      mu,
                        const real_t                      friction,
                        const bool                        all_pairs,
                        const real_t* const SFEM_RESTRICT x,
                        const real_t* const SFEM_RESTRICT xn,
                        const real_t* const SFEM_RESTRICT y,
                        real_t* const SFEM_RESTRICT       F,
                        real_t* const SFEM_RESTRICT       M3) {
        const ALLinView v = al_view(lin);
        if (v.npp == 5) {
            forces_n<5>(v, mu, friction, all_pairs, x, xn, y, F, M3);
        } else {
            forces_n<4>(v, mu, friction, all_pairs, x, xn, y, F, M3);
        }
    }

    void al_gather_forces(const ALLinearised& lin, const ALSlotsView& slots, const real_t* const SFEM_RESTRICT F, real_t* const SFEM_RESTRICT g) {
        const ALLinView v   = al_view(lin);
        const int       npp = v.npp;
#pragma omp parallel for
        for (ptrdiff_t k = 0; k < slots.rows; ++k) {
            const idx_t i = slots.nodes[k];
            for (count_t q = slots.ptr[k]; q < slots.ptr[k + 1]; ++q) {
                const idx_t  pp = slots.slot[q] / npp, a = slots.slot[q] % npp;
                const real_t w  = v.w[a][pp];
                for (int d = 0; d < 3; ++d) g[3 * i + d] += w * F[3 * pp + d];
            }
        }
    }

    void al_gradient_and_kernels(const ALLinearised&               lin,
                                 const real_t                      mu,
                                 const real_t                      friction,
                                 const bool                        all_pairs,
                                 const real_t* const SFEM_RESTRICT x,
                                 const real_t* const SFEM_RESTRICT xn,
                                 const real_t* const SFEM_RESTRICT y,
                                 real_t* const SFEM_RESTRICT       g,
                                 real_t* const SFEM_RESTRICT       M3) {
        std::vector<real_t> F(3 * std::max<ptrdiff_t>(lin.size, 1));
        al_pair_forces(lin, mu, friction, all_pairs, x, xn, y, F.data(), M3);
        const ALLinView v = al_view(lin);
        for (ptrdiff_t i = 0; i < v.size; ++i)
            for (int j = 0; j < v.npp; ++j) {
                const idx_t n = v.nodes[j][i];
                for (int d = 0; d < 3; ++d) g[3 * n + d] += v.w[j][i] * F[3 * i + d];
            }
    }

    void al_update_multipliers(ALLinearised&                     lin,
                               const real_t                      mu,
                               const real_t                      friction,
                               const real_t* const SFEM_RESTRICT x,
                               const real_t* const SFEM_RESTRICT xn,
                               const real_t* const SFEM_RESTRICT y,
                               real_t* const                     dn,
                               real_t* const                     dt,
                               int* const SFEM_RESTRICT          active) {
        const ALLinView v  = al_view(lin);
        real_t          mn = 0, mt = 0;
#pragma omp parallel for reduction(max : mn, mt)
        for (ptrdiff_t i = 0; i < v.size; ++i) {
            real_t a, b;
            active[i] = al_update_multipliers_pair(v, i, mu, friction, x, xn, y, &a, &b);
            mn        = std::max(mn, a);
            mt        = std::max(mt, b);
        }
        *dn = mn;
        *dt = mt;
    }

    void al_store_multipliers(const ALLinearised& lin, const int* const SFEM_RESTRICT active, const real_t Gamma, ALPairs& pairs) {
        const ALLinView   v  = al_view(lin);
        const ALPairsView pv = al_view(pairs);
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < v.size; ++i) al_store_multipliers_pair(v, i, active[i], Gamma, pv);
    }

    void al_gap_stats(const ALLinearised&               lin,
                      const int* const SFEM_RESTRICT    active,
                      const real_t* const SFEM_RESTRICT x,
                      const real_t* const SFEM_RESTRICT xn,
                      const real_t* const SFEM_RESTRICT y,
                      ptrdiff_t* const                  n_active,
                      real_t* const                     cmin) {
        const ALLinView v  = al_view(lin);
        ptrdiff_t       na = 0;
        real_t          m  = 0;
#pragma omp parallel for reduction(+ : na) reduction(min : m)
        for (ptrdiff_t i = 0; i < v.size; ++i) {
            na += active[i];
            real_t c, s1, s2;
            al_gap_and_slip(v, i, x, xn, y, &c, &s1, &s2);
            m = std::min(m, c);
        }
        *n_active = na;
        *cmin     = m;
    }

    real_t al_min_det_jacobian_tet4(const ptrdiff_t                   n_elements,
                                    const idx_t* const* const         elements,
                                    const real_t* const SFEM_RESTRICT Dinv,
                                    const real_t* const SFEM_RESTRICT X,
                                    const real_t* const SFEM_RESTRICT x,
                                    ptrdiff_t* const                  n_inverted) {
        real_t    m   = INFINITY;
        ptrdiff_t inv = 0;
#pragma omp parallel for reduction(min : m) reduction(+ : inv)
        for (ptrdiff_t e = 0; e < n_elements; ++e) {
            const real_t J = al_det_tet4(e, elements, Dinv, X, x);
            m              = std::min(m, J);
            inv += !(J > 0);
        }
        if (n_inverted) *n_inverted = inv;
        return m;
    }

    real_t al_min_det_jacobian_hex8(const ptrdiff_t                   n_elements,
                                    const idx_t* const* const         elements,
                                    const real_t* const SFEM_RESTRICT X,
                                    const real_t* const SFEM_RESTRICT x,
                                    ptrdiff_t* const                  n_inverted) {
        real_t    m   = INFINITY;
        ptrdiff_t inv = 0;
#pragma omp parallel for reduction(min : m) reduction(+ : inv)
        for (ptrdiff_t e = 0; e < n_elements; ++e) {
            const real_t J = al_det_hex8(e, elements, X, x);
            m              = std::min(m, J);
            inv += !(J > 0);
        }
        if (n_inverted) *n_inverted = inv;
        return m;
    }

}  // namespace sfem
