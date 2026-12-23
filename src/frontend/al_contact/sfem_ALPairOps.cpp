#include <string>
#include <cstdlib>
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
        AL_DISPATCH_NPP(v.npp, SFEM_ERROR("al_energy: %d node slots\n", v.npp), return energy_n<NPP_>(v, mu, friction, x, xn, y));
        return 0;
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
        AL_DISPATCH_NPP(v.npp, SFEM_ERROR("al_pair_forces: %d node slots\n", v.npp), forces_n<NPP_>(v, mu, friction, all_pairs, x, xn, y, F, M3));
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
        static const bool gauss = [] { const char* v = std::getenv("SFEM_AL_DETJ"); return v && std::string(v) == "gauss"; }();  // DEBUG(hexfine)
#pragma omp parallel for reduction(min : m) reduction(+ : inv)
        for (ptrdiff_t e = 0; e < n_elements; ++e) {
            const real_t J = gauss ? al_det_hex8_gauss(e, elements, X, x) : al_det_hex8(e, elements, X, x);
            m              = std::min(m, J);
            inv += !(J > 0);
        }
        if (n_inverted) *n_inverted = inv;
        return m;
    }

    void al_pair_slots(const ALLinearised&                    lin,
                       std::vector<std::pair<idx_t, idx_t>>& entries,
                       std::vector<idx_t>&                   nodes,
                       std::vector<count_t>&                 ptr,
                       std::vector<idx_t>&                   slot) {
        const ALLinView v   = al_view(lin);
        const int       npp = v.npp;
        entries.clear();
        entries.reserve(npp * v.size);
        for (ptrdiff_t q = 0; q < v.size; ++q)
            for (int a = 0; a < npp; ++a)
                if (a == 0 || v.nodes[a][q] != v.nodes[0][q]) entries.emplace_back(v.nodes[a][q], (idx_t)(npp * q + a));
        std::sort(entries.begin(), entries.end());

        nodes.clear();
        ptr.assign(1, 0);
        slot.resize(entries.size());
        for (size_t k = 0; k < entries.size(); ++k) {
            if (k == 0 || entries[k].first != entries[k - 1].first) {
                if (k) ptr.push_back((count_t)k);
                nodes.push_back(entries[k].first);
            }
            slot[k] = entries[k].second;
        }
        if (!entries.empty()) ptr.push_back((count_t)entries.size());
    }

    ptrdiff_t al_filter_impacts(const ALSurfaceView&              s,
                                const ptrdiff_t                   n_vf,
                                const idx_t* const SFEM_RESTRICT  v,
                                const idx_t* const SFEM_RESTRICT  f,
                                const real_t* const SFEM_RESTRICT vf_toi,
                                const ptrdiff_t                   n_ee,
                                const idx_t* const SFEM_RESTRICT  e0,
                                const idx_t* const SFEM_RESTRICT  e1,
                                const real_t* const SFEM_RESTRICT ee_toi,
                                int* const SFEM_RESTRICT          kind,
                                idx_t* const SFEM_RESTRICT        first,
                                idx_t* const SFEM_RESTRICT        second,
                                real_t* const SFEM_RESTRICT       toi,
                                const ALTypedImpacts&             typed) {
        ptrdiff_t n = 0;
        for (ptrdiff_t i = 0; i < n_vf; ++i) {
            if (!al_vertex_face_impact(s, v[i], f[i], vf_toi[i])) continue;
            kind[n]   = ALPairs::VERTEX_FACE;
            first[n]  = v[i];
            second[n] = f[i];
            toi[n]    = vf_toi[i];
            n++;
        }
        for (ptrdiff_t i = 0; i < n_ee; ++i) {
            if (!al_edge_edge_impact(s, e0[i], e1[i], ee_toi[i])) continue;
            kind[n]   = ALPairs::EDGE_EDGE;
            first[n]  = std::min(e0[i], e1[i]);
            second[n] = std::max(e0[i], e1[i]);
            toi[n]    = ee_toi[i];
            n++;
        }
        for (ptrdiff_t i = 0; i < typed.n; ++i) {
            if (!al_typed_impact(s, typed.kind[i], typed.first[i], typed.second[i], typed.toi[i])) continue;
            kind[n]   = typed.kind[i];
            first[n]  = typed.first[i];
            second[n] = typed.second[i];
            toi[n]    = typed.toi[i];
            n++;
        }
        return n;
    }

    std::shared_ptr<ALPairs> al_merge_active_set(const ALPairs&                    old,
                                                 const ALSurfaceView&              s,
                                                 const ptrdiff_t                   n,
                                                 const int* const SFEM_RESTRICT    kind,
                                                 const idx_t* const SFEM_RESTRICT  first,
                                                 const idx_t* const SFEM_RESTRICT  second,
                                                 const real_t* const SFEM_RESTRICT toi,
                                                 const real_t                      vertex_cap,
                                                 const bool                        all_impacts,
                                                 const ptrdiff_t                   n_vertices,
                                                 real_t* const SFEM_RESTRICT       vertex_toi,
                                                 ptrdiff_t* const                  added) {
        const ALPairsView ov  = al_view(old);
        const int         npp = s.nodes_per_pair();
        real_t* const     vt  = vertex_toi;
        std::fill(vt, vt + n_vertices, vertex_cap);

        std::vector<char> fresh(std::max<ptrdiff_t>(n, 1));
        for (ptrdiff_t c = 0; c < n; ++c) {
            fresh[c] = !al_pairs_contain(ov, kind[c], first[c], second[c]);
            if (!fresh[c]) continue;
            idx_t v[AL_MAX_PAIR_NODES];
            al_pair_vertices(s, kind[c], first[c], second[c], v);
            for (int j = 0; j < npp; ++j) vt[v[j]] = std::min(vt[v[j]], toi[c]);
        }

        std::vector<idx_t> taken;
        taken.reserve(n);
        for (ptrdiff_t c = 0; c < n; ++c) {
            if (!fresh[c]) continue;
            idx_t v[AL_MAX_PAIR_NODES];
            al_pair_vertices(s, kind[c], first[c], second[c], v);
            bool earliest = all_impacts;
            for (int j = 0; j < npp; ++j) earliest = earliest || toi[c] <= vt[v[j]];
            if (earliest) taken.push_back((idx_t)c);
        }

        std::sort(taken.begin(), taken.end(), [&](const idx_t a, const idx_t b) { return al_key_less(kind[a], first[a], second[a], kind[b], first[b], second[b]); });
        const ptrdiff_t n_taken =
                std::unique(taken.begin(), taken.end(), [&](const idx_t a, const idx_t b) { return kind[a] == kind[b] && first[a] == first[b] && second[a] == second[b]; }) -
                taken.begin();

        ptrdiff_t kept = 0;
        for (ptrdiff_t i = 0; i < ov.size; ++i) kept += ov.gamma[i] >= real_t(0.01);

        auto              merged = ALPairs::create(kept + n_taken);
        const ALPairsView mv     = al_view(*merged);
        ptrdiff_t         i = 0, j = 0, m = 0;
        while (i < ov.size || j < n_taken) {
            if (i < ov.size && !(ov.gamma[i] >= real_t(0.01))) {
                i++;
                continue;
            }
            const bool take_old = j >= n_taken || (i < ov.size && al_key_less(ov.kind[i], ov.first[i], ov.second[i], kind[taken[j]], first[taken[j]], second[taken[j]]));
            if (take_old) {
                mv.kind[m]   = ov.kind[i];
                mv.first[m]  = ov.first[i];
                mv.second[m] = ov.second[i];
                mv.lambda[m] = ov.lambda[i];
                for (int d = 0; d < 3; ++d) mv.lambda_t[d][m] = ov.lambda_t[d][i];
                mv.gamma[m] = ov.gamma[i];
                i++;
            } else {
                const idx_t c = taken[j];
                mv.kind[m]    = kind[c];
                mv.first[m]   = first[c];
                mv.second[m]  = second[c];
                mv.lambda[m]  = 0;
                for (int d = 0; d < 3; ++d) mv.lambda_t[d][m] = 0;
                mv.gamma[m] = 1;
                j++;
            }
            m++;
        }
        *added = n_taken;
        return merged;
    }

}  // namespace sfem
