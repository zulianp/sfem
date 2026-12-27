// The augmented-Lagrangian self-contact's device loops (sfem_ALPairOps_cuda.hpp) against the host's
// (sfem_ALPairOps.hpp) on the same inputs: a cube's skin (triangles of TET4, quads of HEX8), pairs on it
// at random, random displacements. Sums and kernels agree to round-off (nvcc contracts into FMAs, the
// host's sums go in another order); the node slots, the filtered impacts, the merged active set and the
// vertices' earliest times are the host's to the bit.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <set>
#include <tuple>
#include <vector>

#include <cuda_runtime.h>

#include "sfem_API.hpp"
#include "sfem_ALPairOps.hpp"
#include "cuda/sfem_ALPairOps_cuda.hpp"
#include "sfem_test.hpp"

#include "integrations/smesh/sccd_smesh_ccd.hpp"

using namespace sfem;

namespace {

    struct Rng {
        unsigned r{12345};
        unsigned next() {
            r = r * 1103515245u + 12345u;
            return (r >> 8) & 0xffffff;
        }
        real_t uniform() { return real_t(next()) / real_t(0x1000000); }
        idx_t  below(const ptrdiff_t n) { return (idx_t)(next() % (unsigned)n); }
    };

    template <typename T>
    std::vector<T> host_of(const T *const d, const ptrdiff_t n) {
        std::vector<T> h(std::max<ptrdiff_t>(n, 0));
        if (n > 0) cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
        return h;
    }

    template <typename T>
    SharedBuffer<T> device_of(const std::vector<T> &h) {
        auto d = create_buffer<T>(std::max<size_t>(h.size(), 1), EXECUTION_SPACE_DEVICE);
        if (!h.empty()) cudaMemcpy(d->data(), h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
        return d;
    }

    bool close(const real_t a, const real_t b, const real_t scale) { return std::abs(a - b) <= sfem::test::tol(1e-12, 5e-6) * std::max(scale, real_t(1)); }

    bool all_close(const std::vector<real_t> &a, const std::vector<real_t> &b) {
        if (a.size() != b.size()) return false;
        real_t scale = 0;
        for (const real_t v : a) scale = std::max(scale, std::abs(v));
        for (size_t i = 0; i < a.size(); ++i)
            if (!close(a[i], b[i], scale)) {
                fprintf(stderr, "  entry %zu: host %.17g device %.17g\n", i, (double)a[i], (double)b[i]);
                return false;
            }
        return true;
    }

    /// all_close per pair over \p rows rows of K pairs. On a quad skin every pair but edge-edge to 1e-9:
    /// a closest point on a bilinear face comes from an iteration whose last step a line search takes or
    /// not on values that tie to rounding, so host and device agree on it to about 1e-10, not to the bit.
    bool pairs_close(const std::vector<real_t> &a, const std::vector<real_t> &b, const int rows, const ptrdiff_t K,
                     const std::vector<int> &kind, const bool quad) {
        if (a.size() != b.size() || a.size() != (size_t)rows * K) return false;
        real_t scale = 1;
        for (const real_t v : a) scale = std::max(scale, std::abs(v));
        for (int r = 0; r < rows; ++r)
            for (ptrdiff_t i = 0; i < K; ++i) {
                const size_t j   = (size_t)r * K + i;
                const real_t tol = quad && kind[i] != ALPairs::EDGE_EDGE ? sfem::test::tol(1e-9, 5e-5) : sfem::test::tol(1e-12, 5e-6);
                if (!(std::abs(a[j] - b[j]) <= tol * scale)) {
                    fprintf(stderr, "  row %d pair %td (kind %d): host %.17g device %.17g\n", r, i, kind[i], (double)a[j], (double)b[j]);
                    return false;
                }
            }
        return true;
    }

    std::vector<real_t> rows_of(const SharedBuffer<real_t *> &b, const int rows, const ptrdiff_t n) {
        auto           h = smesh::to_host(b);
        std::vector<real_t> out;
        for (int r = 0; r < rows; ++r) out.insert(out.end(), h->data()[r], h->data()[r] + n);
        return out;
    }

    template <typename T>
    std::vector<T> vec_of(const SharedBuffer<T> &b, const ptrdiff_t n) {
        auto h = smesh::to_host(b);
        return std::vector<T>(h->data(), h->data() + n);
    }

    /// A cube's skin, its sccd edges, and the same on the device
    struct Skin {
        std::shared_ptr<smesh::Mesh> body, surface;
        SharedBuffer<idx_t>          to_body, d_to_body;
        SharedBuffer<idx_t *>        faces, edges, d_faces, d_edges;
        ALSurfaceView                sv, d_sv;
        ptrdiff_t                    nn{0}, ns{0}, n_faces{0}, n_edges{0};
        std::vector<real_t>          X;

        explicit Skin(const bool hex) {
            body    = hex ? smesh::Mesh::create_hex8_cube(sfem::Communicator::self(), 4, 4, 4, 0, 0, 0, 1, 1, 1)
                          : smesh::Mesh::create_tet4_cube(sfem::Communicator::self(), 4, 4, 4, 0, 0, 0, 1, 1, 1);
            surface = smesh::skin(body);
            auto ccd = sccd::CCD<real_t>::create(surface);
            ccd->initialize();
            to_body = surface->node_mapping();
            faces   = surface->elements(0);
            edges   = ccd->edges();
            nn      = body->n_nodes();
            ns      = surface->n_nodes();
            n_faces = faces->extent(1);
            n_edges = edges->extent(1);
            sv      = al_surface_view(to_body->data(), faces->data(), edges->data(), (int)faces->extent(0));

            d_to_body = smesh::to_device(to_body);
            d_faces   = smesh::to_device(faces);
            d_edges   = smesh::to_device(edges);
            d_sv      = al_surface_view(d_to_body->data(), d_faces->data(), d_edges->data(), sv.face_nodes);

            X.resize(3 * nn);
            const auto *const *const p = body->points()->data();
            for (ptrdiff_t i = 0; i < nn; ++i)
                for (int d = 0; d < 3; ++d) X[3 * i + d] = p[d][i];
        }

        bool on_face(const idx_t v, const idx_t f) const {
            for (int j = 0; j < sv.face_nodes; ++j)
                if (faces->data()[j][f] == v) return true;
            return false;
        }

        bool share(const idx_t a, const idx_t b) const {
            const idx_t *const *const e = edges->data();
            return e[0][a] == e[0][b] || e[0][a] == e[1][b] || e[1][a] == e[0][b] || e[1][a] == e[1][b];
        }

        /// Whether edge e has a vertex on face f
        bool edge_on_face(const idx_t e, const idx_t f) const { return on_face(edges->data()[0][e], f) || on_face(edges->data()[1][e], f); }

        /// Whether faces a and b share a vertex
        bool faces_share(const idx_t a, const idx_t b) const {
            for (int j = 0; j < sv.face_nodes; ++j)
                if (on_face(faces->data()[j][a], b)) return true;
            return false;
        }
    };

    /// K pairs on the skin at random (vertex-face and edge-edge, on a quad skin also edge-face and face-face,
    /// as many of each kind, none degenerate), sorted by key, with random multipliers and weights (some below
    /// 0.01)
    std::shared_ptr<ALPairs> random_pairs(const Skin &s, const ptrdiff_t K, Rng &rng) {
        std::set<std::tuple<int, idx_t, idx_t>> keys;
        const int                               kinds = s.sv.face_nodes == 4 ? 4 : 2;
        while ((ptrdiff_t)keys.size() < K) {
            const int kind = (int)(rng.next() % kinds);
            if (kind == ALPairs::VERTEX_FACE) {
                const idx_t v = rng.below(s.ns), f = rng.below(s.n_faces);
                if (!s.on_face(v, f)) keys.emplace(ALPairs::VERTEX_FACE, v, f);
            } else if (kind == ALPairs::EDGE_EDGE) {
                const idx_t a = rng.below(s.n_edges), b = rng.below(s.n_edges);
                if (a != b && !s.share(a, b)) keys.emplace(ALPairs::EDGE_EDGE, std::min(a, b), std::max(a, b));
            } else if (kind == ALPairs::EDGE_FACE) {
                const idx_t e = rng.below(s.n_edges), f = rng.below(s.n_faces);
                if (!s.edge_on_face(e, f)) keys.emplace(ALPairs::EDGE_FACE, e, f);
            } else {
                const idx_t a = rng.below(s.n_faces), b = rng.below(s.n_faces);
                if (a != b && !s.faces_share(a, b)) keys.emplace(ALPairs::FACE_FACE, std::min(a, b), std::max(a, b));
            }
        }
        auto      p = ALPairs::create(K);
        ptrdiff_t i = 0;
        for (const auto &k : keys) {
            p->kind->data()[i]   = std::get<0>(k);
            p->first->data()[i]  = std::get<1>(k);
            p->second->data()[i] = std::get<2>(k);
            p->lambda->data()[i] = rng.next() % 3 ? rng.uniform() : 0;
            for (int d = 0; d < 3; ++d) p->lambda_t->data()[d][i] = (rng.uniform() - real_t(0.5)) / 4;
            p->gamma->data()[i] = rng.next() % 5 ? 1 : real_t(0.005) * (1 + (rng.next() % 3));
            i++;
        }
        return p;
    }

    std::shared_ptr<ALPairs> to_device(const ALPairs &h) {
        auto d      = std::make_shared<ALPairs>();
        d->size     = h.size;
        d->kind     = smesh::to_device(h.kind);
        d->first    = smesh::to_device(h.first);
        d->second   = smesh::to_device(h.second);
        d->lambda   = smesh::to_device(h.lambda);
        d->lambda_t = smesh::to_device(h.lambda_t);
        d->gamma    = smesh::to_device(h.gamma);
        return d;
    }

    /// The same pairs, keys and multipliers to the bit
    bool same_pairs(const ALPairs &h, const ALPairs &d) {
        if (h.size != d.size) {
            fprintf(stderr, "  pairs: host %ld, device %ld\n", (long)h.size, (long)d.size);
            return false;
        }
        const ptrdiff_t n = h.size;
        return vec_of(h.kind, n) == vec_of(d.kind, n) && vec_of(h.first, n) == vec_of(d.first, n) && vec_of(h.second, n) == vec_of(d.second, n) &&
               vec_of(h.lambda, n) == vec_of(d.lambda, n) && rows_of(h.lambda_t, 3, n) == rows_of(d.lambda_t, 3, n) &&
               vec_of(h.gamma, n) == vec_of(d.gamma, n);
    }

    /// The pairs of old (a host set) among the n impacts are in set with weight 1 and old's multipliers;
    /// *decayed: how many of them had weight below 0.01 in old
    bool keeps_pairs_colliding_again(const ALPairs &old, const ALPairs &set, const ptrdiff_t n, const int *const kind, const idx_t *const first,
                                     const idx_t *const second, ptrdiff_t *const decayed) {
        const ptrdiff_t m = set.size;
        auto            k = vec_of(set.kind, m);
        auto            f = vec_of(set.first, m), sc = vec_of(set.second, m);
        const auto      lambda = vec_of(set.lambda, m), lambda_t = rows_of(set.lambda_t, 3, m), gamma = vec_of(set.gamma, m);
        ALPairsView     sv;
        sv.size              = m;
        sv.kind              = k.data();
        sv.first             = f.data();
        sv.second            = sc.data();
        const ALPairsView ov = al_view(old);
        *decayed             = 0;
        for (ptrdiff_t c = 0; c < n; ++c) {
            const ptrdiff_t i = al_pairs_find(ov, kind[c], first[c], second[c]);
            if (i < 0) continue;
            const ptrdiff_t j = al_pairs_find(sv, kind[c], first[c], second[c]);
            if (j < 0 || gamma[j] != 1 || lambda[j] != ov.lambda[i]) return false;
            for (int d = 0; d < 3; ++d)
                if (lambda_t[d * m + j] != ov.lambda_t[d][i]) return false;
            *decayed += !(ov.gamma[i] >= real_t(0.01));
        }
        return true;
    }

    std::vector<real_t> random_field(const ptrdiff_t n, const real_t amplitude, Rng &rng) {
        std::vector<real_t> x(n);
        for (auto &v : x) v = (rng.uniform() - real_t(0.5)) * 2 * amplitude;
        return x;
    }

}  // namespace

// The pair loops: linearisation, energy, forces and kernels, the gathered gradient, the pair operator,
// its block diagonal, the multiplier updates and the gap statistics
int test_pair_loops_match_the_host() {
    for (const bool hex : {false, true}) {
        Skin            s(hex);
        Rng             rng;
        const ptrdiff_t K = 1500, n = 3 * s.nn;
        auto            pairs  = random_pairs(s, K, rng);
        auto            dpairs = to_device(*pairs);
        const int       npp    = s.sv.nodes_per_pair();
        void *const     stream = nullptr;

        const auto x = random_field(n, 0.02, rng), xn = random_field(n, 0.02, rng), y = random_field(n, 0.02, rng);
        auto       dX = device_of(s.X), dx = device_of(x), dxn = device_of(xn), dy = device_of(y);
        // delta: pairs of the skin within it are active, about half of them
        const real_t delta = 0.3, mu = 10, friction = 0.3;

        auto lin = ALLinearised::create(K, npp);
        al_linearise(*pairs, s.sv, s.X.data(), x.data(), delta, lin);
        auto dlin = ALLinearised::create(K, npp, EXECUTION_SPACE_DEVICE);
        d_al_linearise(al_view(*dpairs), s.d_sv, dX->data(), dx->data(), delta, al_view(dlin), stream);
        cudaDeviceSynchronize();

        {
            auto hn = smesh::to_host(lin.nodes), dn = smesh::to_host(dlin.nodes);
            for (int j = 0; j < npp; ++j) SFEM_TEST_ASSERT(std::memcmp(hn->data()[j], dn->data()[j], K * sizeof(idx_t)) == 0);
        }
        // The gap is a minimum, so first-order insensitive to where the closest points are: to the bit
        // of the tolerance; the weights, frame and tangential multipliers per pairs_close
        const std::vector<int> kinds = vec_of(pairs->kind, K);
        SFEM_TEST_ASSERT(pairs_close(rows_of(lin.w, npp, K), rows_of(dlin.w, npp, K), npp, K, kinds, hex));
        SFEM_TEST_ASSERT(pairs_close(rows_of(lin.frame, 9, K), rows_of(dlin.frame, 9, K), 9, K, kinds, hex));
        SFEM_TEST_ASSERT(all_close(vec_of(lin.c0, K), vec_of(dlin.c0, K)));
        SFEM_TEST_ASSERT(pairs_close(rows_of(lin.lambda_t, 2, K), rows_of(dlin.lambda_t, 2, K), 2, K, kinds, hex));

        // The rest from the host's linearisation, so each loop is compared on its own
        auto dl = ALLinearised::create(K, npp, EXECUTION_SPACE_DEVICE);
        dl.nodes    = smesh::to_device(lin.nodes);
        dl.w        = smesh::to_device(lin.w);
        dl.frame    = smesh::to_device(lin.frame);
        dl.c0       = smesh::to_device(lin.c0);
        dl.lambda   = smesh::to_device(lin.lambda);
        dl.lambda_t = smesh::to_device(lin.lambda_t);
        dl.gamma    = smesh::to_device(lin.gamma);
        const ALLinView dv = al_view(dl);

        const real_t e  = al_energy(lin, mu, friction, x.data(), xn.data(), y.data());
        const real_t de = d_al_energy(dv, mu, friction, dx->data(), dxn->data(), dy->data(), stream);
        SFEM_TEST_ASSERT(std::abs(e - de) <= sfem::test::tol(1e-12, 8e-6) * std::abs(e));

        std::vector<real_t> F(3 * K), M3(9 * K);
        al_pair_forces(lin, mu, friction, false, x.data(), xn.data(), y.data(), F.data(), M3.data());
        auto dF = device_of(std::vector<real_t>(3 * K)), dM3 = device_of(std::vector<real_t>(9 * K));
        d_al_pair_forces(dv, mu, friction, false, dx->data(), dxn->data(), dy->data(), dF->data(), dM3->data(), stream);
        cudaDeviceSynchronize();
        SFEM_TEST_ASSERT(all_close(F, host_of(dF->data(), 3 * K)));
        SFEM_TEST_ASSERT(all_close(M3, host_of(dM3->data(), 9 * K)));

        // The node slots: the host's table to the bit
        std::vector<std::pair<idx_t, idx_t>> entries;
        std::vector<idx_t>                   nodes, slot;
        std::vector<count_t>                 ptr;
        al_pair_slots(lin, entries, nodes, ptr, slot);
        ALDeviceScratch scratch;
        ALDeviceSlots   dslots;
        d_al_pair_slots(dv, s.nn, dslots, scratch, stream);
        SFEM_TEST_ASSERT(dslots.rows == (ptrdiff_t)nodes.size());
        SFEM_TEST_ASSERT(dslots.entries == (ptrdiff_t)slot.size());
        SFEM_TEST_ASSERT(host_of(dslots.nodes->data(), dslots.rows) == nodes);
        SFEM_TEST_ASSERT(host_of(dslots.ptr->data(), dslots.rows + 1) == ptr);
        SFEM_TEST_ASSERT(host_of(dslots.slot->data(), dslots.entries) == slot);
        const ALSlotsView hsv{(ptrdiff_t)nodes.size(), nodes.data(), ptr.data(), slot.data()};
        const ALSlotsView dsv = dslots.view();

        // Gradient
        std::vector<real_t> g(n);
        for (ptrdiff_t i = 0; i < n; ++i) g[i] = real_t(i % 7) / 3;
        auto dg = device_of(g);
        al_gather_forces(lin, hsv, F.data(), g.data());
        d_al_gather_forces(dv, dsv, dF->data(), dg->data(), stream);
        cudaDeviceSynchronize();
        SFEM_TEST_ASSERT(all_close(g, host_of(dg->data(), n)));

        // The pair operator and its block diagonal, some dofs prescribed (the reference: the blocks
        // w_a w_b M3 on the free dofs)
        std::vector<char> fixed(n);
        for (ptrdiff_t i = 0; i < n; ++i) fixed[i] = rng.next() % 9 == 0;
        auto                dfixed = device_of(fixed);
        const auto          p      = random_field(n, 1, rng);
        std::vector<real_t> Ap(n, real_t(0.5)), D(6 * s.nn);
        for (ptrdiff_t i = 0; i < 6 * s.nn; ++i) D[i] = (i % 6 == 0 || i % 6 == 3 || i % 6 == 5) ? 2 : real_t(0.1);
        auto dAp = device_of(Ap), dD = device_of(D), dp = device_of(p);
        for (ptrdiff_t q = 0; q < K; ++q) {
            for (int a = 0; a < npp; ++a) {
                const idx_t na = lin.nodes->data()[a][q];
                if (a > 0 && na == lin.nodes->data()[0][q]) continue;
                for (int b = 0; b < npp; ++b) {
                    const idx_t nb = lin.nodes->data()[b][q];
                    if (b > 0 && nb == lin.nodes->data()[0][q]) continue;
                    const real_t ww = lin.w->data()[a][q] * lin.w->data()[b][q];
                    for (int i = 0; i < 3; ++i)
                        for (int k = 0; k < 3; ++k)
                            if (!fixed[3 * na + i] && !fixed[3 * nb + k]) Ap[3 * na + i] += ww * M3[9 * q + 3 * i + k] * p[3 * nb + k];
                }
                const real_t ww = lin.w->data()[a][q] * lin.w->data()[a][q];
                const int    S[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
                for (int t = 0; t < 6; ++t) D[6 * na + t] += ww * M3[9 * q + 3 * S[t][0] + S[t][1]];
            }
        }
        for (ptrdiff_t a = 0; a < s.nn; ++a) {
            const int S[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
            for (int t = 0; t < 6; ++t)
                if (fixed[3 * a + S[t][0]] || fixed[3 * a + S[t][1]]) D[6 * a + t] = S[t][0] == S[t][1] ? 1 : 0;
        }
        // The fixed dofs listed, and the product's identity rows in the same launch: y_d = x_d there
        std::vector<idx_t> fixed_list;
        for (ptrdiff_t i = 0; i < n; ++i)
            if (fixed[i]) fixed_list.push_back((idx_t)i);
        SharedBuffer<idx_t> dfixed_dofs;
        const ptrdiff_t     n_fixed = d_al_fixed_dofs(n, dfixed->data(), scratch, dfixed_dofs, stream);
        SFEM_TEST_ASSERT(n_fixed == (ptrdiff_t)fixed_list.size() && n_fixed > 0);
        SFEM_TEST_ASSERT(host_of(dfixed_dofs->data(), n_fixed) == fixed_list);
        std::vector<real_t> Ap_rows_only(n, real_t(0.5));
        for (ptrdiff_t i = 0; i < n; ++i)
            if (fixed[i]) Ap[i] = Ap_rows_only[i] = p[i];
        auto dAp_rows_only = device_of(std::vector<real_t>(n, real_t(0.5)));
        d_al_pair_apply(dv, dsv, dM3->data(), dfixed->data(), dfixed_dofs->data(), n_fixed, dp->data(), dAp->data(), stream);
        d_al_pair_apply(ALLinView{}, dsv, nullptr, dfixed->data(), dfixed_dofs->data(), n_fixed, dp->data(), dAp_rows_only->data(), stream);
        d_al_pair_block_diag(dv, dsv, dM3->data(), s.nn, dfixed->data(), dD->data(), stream);
        cudaDeviceSynchronize();
        SFEM_TEST_ASSERT(all_close(Ap, host_of(dAp->data(), n)));
        SFEM_TEST_ASSERT(host_of(dAp_rows_only->data(), n) == Ap_rows_only);
        SFEM_TEST_ASSERT(all_close(D, host_of(dD->data(), 6 * s.nn)));

        // A diagonal added to the blocks, some of which it makes indefinite, and their repair
        std::vector<real_t> diag(n);
        for (ptrdiff_t i = 0; i < n; ++i) diag[i] = i % 7 == 0 ? -100 : real_t(0.5);
        auto ddiag = device_of(diag);
        d_al_block_diag_add_diagonal(s.nn, ddiag->data(), dD->data(), stream);
        d_al_make_positive_definite(s.nn, dD->data(), stream);
        cudaDeviceSynchronize();
        for (ptrdiff_t a = 0; a < s.nn; ++a) {
            D[6 * a] += diag[3 * a], D[6 * a + 3] += diag[3 * a + 1], D[6 * a + 5] += diag[3 * a + 2];
            al_make_positive_definite(&D[6 * a]);
        }
        SFEM_TEST_ASSERT(all_close(D, host_of(dD->data(), 6 * s.nn)));

        // Multipliers, their write-back and the gap statistics
        std::vector<int> active(K);
        auto             dactive = device_of(std::vector<int>(K));
        real_t           dn, dt, ddn, ddt;
        al_update_multipliers(lin, mu, friction, x.data(), xn.data(), y.data(), &dn, &dt, active.data());
        d_al_update_multipliers(dv, mu, friction, dx->data(), dxn->data(), dy->data(), &ddn, &ddt, dactive->data(), stream);
        SFEM_TEST_ASSERT(host_of(dactive->data(), K) == active);
        SFEM_TEST_ASSERT(close(dn, ddn, dn) && close(dt, ddt, dt));
        SFEM_TEST_ASSERT(all_close(vec_of(lin.lambda, K), vec_of(dl.lambda, K)));
        SFEM_TEST_ASSERT(all_close(rows_of(lin.lambda_t, 2, K), rows_of(dl.lambda_t, 2, K)));

        ptrdiff_t na, dna;
        real_t    cmin, dcmin;
        al_gap_stats(lin, active.data(), x.data(), xn.data(), y.data(), &na, &cmin);
        d_al_gap_stats(dv, dactive->data(), dx->data(), dxn->data(), dy->data(), &dna, &dcmin, stream);
        SFEM_TEST_ASSERT(na == dna && na > 0 && na < K);
        SFEM_TEST_ASSERT(close(cmin, dcmin, std::abs(cmin)));

        al_store_multipliers(lin, active.data(), real_t(0.5), *pairs);
        d_al_store_multipliers(dv, dactive->data(), real_t(0.5), al_view(*dpairs), stream);
        cudaDeviceSynchronize();
        SFEM_TEST_ASSERT(vec_of(pairs->gamma, K) == vec_of(dpairs->gamma, K));
        SFEM_TEST_ASSERT(all_close(rows_of(pairs->lambda_t, 3, K), rows_of(dpairs->lambda_t, 3, K)));

        // A copy on the device is the device's pairs
        auto copy = dpairs->clone(stream);
        cudaDeviceSynchronize();
        SFEM_TEST_ASSERT(copy->execution_space() == EXECUTION_SPACE_DEVICE && same_pairs(*dpairs, *copy));

        printf("  %s: %ld pairs, %ld nodes in pairs, %ld active, energy %.6e\n", hex ? "HEX8" : "TET4", (long)K, (long)nodes.size(), (long)na, (double)e);
    }
    return SFEM_TEST_SUCCESS;
}

// The smallest det F and the inverted elements, the vector maxima and the surface positions
int test_element_and_vector_loops_match_the_host() {
    for (const bool hex : {false, true}) {
        Skin            s(hex);
        Rng             rng;
        const ptrdiff_t ne = s.body->n_elements(), n = 3 * s.nn;
        auto            u  = random_field(n, 0.08, rng);  // a few elements inverted
        auto            du = device_of(u), dX = device_of(s.X);
        auto            elements = s.body->elements(0), delements = smesh::to_device(elements);

        ptrdiff_t inv = 0, dinv = 0;
        real_t    m = 0, dm = 0;
        if (hex) {
            m  = al_min_det_jacobian_hex8(ne, elements->data(), s.X.data(), u.data(), &inv);
            dm = d_al_min_det_jacobian_hex8(ne, delements->data(), dX->data(), du->data(), &dinv, nullptr);
        } else {
            std::vector<real_t> Dinv(9 * ne);
            for (ptrdiff_t e = 0; e < ne; ++e) {
                real_t Dm[9];
                for (int k = 0; k < 3; ++k)
                    for (int d = 0; d < 3; ++d) Dm[d * 3 + k] = s.X[3 * elements->data()[k + 1][e] + d] - s.X[3 * elements->data()[0][e] + d];
                al_inv3(Dm, &Dinv[9 * e]);
            }
            auto dDinv = device_of(Dinv);
            m          = al_min_det_jacobian_tet4(ne, elements->data(), Dinv.data(), s.X.data(), u.data(), &inv);
            dm         = d_al_min_det_jacobian_tet4(ne, delements->data(), dDinv->data(), dX->data(), du->data(), &dinv, nullptr);
        }
        SFEM_TEST_ASSERT(inv == dinv);
        SFEM_TEST_ASSERT(close(m, dm, std::abs(m)));

        real_t ma = 0, md = 0;
        for (ptrdiff_t i = 0; i < n; ++i) ma = std::max(ma, std::abs(u[i]));
        for (ptrdiff_t v = 0; v < s.nn; ++v) md = std::max(md, std::sqrt(u[3 * v] * u[3 * v] + u[3 * v + 1] * u[3 * v + 1] + u[3 * v + 2] * u[3 * v + 2]));
        auto dz = device_of(std::vector<real_t>(n));
        SFEM_TEST_ASSERT(d_al_max_abs(n, du->data(), nullptr) == ma);
        SFEM_TEST_ASSERT(close(d_al_max_distance(s.nn, du->data(), dz->data(), nullptr), md, md));

        // The solver's vector work
        {
            const auto xh = random_field(n, 1, rng);
            auto       x  = u;
            auto       dxh = device_of(xh), dxm = device_of(x);
            real_t     caught = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                x[i] += real_t(0.375) * (xh[i] - x[i]);
                caught = std::max(caught, std::abs(xh[i] - x[i]));
            }
            SFEM_TEST_ASSERT(d_al_max_abs_diff(n, du->data(), dz->data(), nullptr) == ma);
            SFEM_TEST_ASSERT(close(d_al_move_toward(n, dxm->data(), dxh->data(), real_t(0.375), nullptr), caught, caught));
            SFEM_TEST_ASSERT(all_close(x, host_of(dxm->data(), n)));

            real_t num = 0, den = 0, dnum, dden;
            for (ptrdiff_t i = 0; i < n; ++i) {
                num += (xh[i] - u[i]) * u[i];
                den += u[i] * u[i];
            }
            d_al_secant(n, dxh->data(), du->data(), &dnum, &dden, nullptr);
            SFEM_TEST_ASSERT(close(num, dnum, std::abs(num) + den) && close(den, dden, den));

            std::vector<char>   fixed(n);
            std::vector<real_t> constrained(n), g = xh;
            real_t              g2 = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                fixed[i]       = rng.next() % 5 == 0;
                constrained[i] = fixed[i] ? 1 : 0;
                if (fixed[i]) g[i] = 0;
                g2 += g[i] * g[i];
            }
            auto dconstrained = device_of(constrained);
            auto dfixed       = device_of(std::vector<char>(n));
            d_al_fixed_from_values(n, dconstrained->data(), dfixed->data(), nullptr);
            SFEM_TEST_ASSERT(host_of(dfixed->data(), n) == fixed);
            SFEM_TEST_ASSERT(close(d_al_zero_fixed_norm(n, dfixed->data(), dxh->data(), nullptr), std::sqrt(g2), std::sqrt(g2)));
            SFEM_TEST_ASSERT(host_of(dxh->data(), n) == g);

            real_t    lo = 0, hi = -1;
            ptrdiff_t pos = 0;
            for (ptrdiff_t i = 0; i < n; ++i) lo = std::min(lo, xh[i]), hi = std::max(hi, xh[i]), pos += xh[i] > 0;
            const ptrdiff_t nb = n / 6;  // xh as 6 per node
            auto            dD = device_of(std::vector<real_t>(xh.begin(), xh.begin() + 6 * nb));
            real_t          bmax = 0;
            for (ptrdiff_t a = 0; a < nb; ++a) bmax = std::max({bmax, xh[6 * a], xh[6 * a + 3], xh[6 * a + 5]});
            SFEM_TEST_ASSERT(d_al_max_block_diagonal(nb, dD->data(), nullptr) == bmax);
            auto dxh2 = device_of(xh);
            SFEM_TEST_ASSERT(d_al_min(n, dxh2->data(), 0, nullptr) == lo && d_al_max(n, dxh2->data(), -1, nullptr) == hi);
            SFEM_TEST_ASSERT(d_al_count_positive(n, dxh2->data(), nullptr) == pos);
        }

        auto p0 = create_buffer<real_t>(3, s.ns, EXECUTION_SPACE_DEVICE), p1 = create_buffer<real_t>(3, s.ns, EXECUTION_SPACE_DEVICE);
        d_al_surface_positions(s.ns, s.d_to_body->data(), dX->data(), dz->data(), du->data(), p0->data(), p1->data(), nullptr);
        cudaDeviceSynchronize();
        auto h0 = smesh::to_host(p0), h1 = smesh::to_host(p1);
        for (ptrdiff_t i = 0; i < s.ns; ++i)
            for (int d = 0; d < 3; ++d) {
                const idx_t b = s.to_body->data()[i];
                SFEM_TEST_ASSERT(h0->data()[d][i] == s.X[3 * b + d] && h1->data()[d][i] == s.X[3 * b + d] + u[3 * b + d]);
            }
        printf("  %s: %ld elements, %ld inverted, min det %.4f\n", hex ? "HEX8" : "TET4", (long)ne, (long)inv, (double)m);
    }
    return SFEM_TEST_SUCCESS;
}

// A CCD query's impacts filtered, then merged into the active set: on-face and shared-vertex impacts,
// times at and past 1, repeats, pairs already in the set and weights below 0.01. The device's set, its
// order, multipliers and the count joined are the host's; so are the vertices' earliest times.
// Pairs of the set among the impacts stay with weight 1, decayed ones too.
int test_impacts_and_active_set_match_the_host() {
    for (const bool hex : {false, true}) {
        for (const int variant : {0, 1}) {  // earliest, all impacts
            Skin            s(hex);
            Rng             rng;
            rng.r     = 777 + variant;
            auto old  = random_pairs(s, 400, rng);
            // Pairs the impacts below hit again with a decayed weight and a multiplier
            for (ptrdiff_t c = 0; c < 900; c += 30) old->gamma->data()[c % old->size] = real_t(0.005), old->lambda->data()[c % old->size] = real_t(0.5);
            auto dold = to_device(*old);

            // Raw impacts: some from the old set's keys, some repeated, some degenerate
            std::vector<idx_t>  v, f, e0, e1;
            std::vector<real_t> vt, et;
            const auto          time = [&]() { return rng.next() % 6 == 0 ? real_t(1) + rng.uniform() : real_t(0.125) * (rng.next() % 9); };
            for (int c = 0; c < 900; ++c) {
                idx_t a = rng.below(s.ns), b = rng.below(s.n_faces);
                if (c % 10 == 0 && old->kind->data()[c % old->size] == ALPairs::VERTEX_FACE) {
                    a = old->first->data()[c % old->size];
                    b = old->second->data()[c % old->size];
                }
                if (c % 13 == 0) b = 0, a = s.faces->data()[1][0];  // on its face
                v.push_back(a), f.push_back(b), vt.push_back(time());
                if (c % 7 == 0) v.push_back(a), f.push_back(b), vt.push_back(time());  // repeated
            }
            for (int c = 0; c < 900; ++c) {
                idx_t a = rng.below(s.n_edges), b = rng.below(s.n_edges);
                if (c % 10 == 0 && old->kind->data()[c % old->size] == ALPairs::EDGE_EDGE) {
                    a = old->second->data()[c % old->size];
                    b = old->first->data()[c % old->size];
                }
                e0.push_back(a), e1.push_back(b), et.push_back(time());
                if (c % 7 == 0) e0.push_back(b), e1.push_back(a), et.push_back(time());
            }
            // Typed impacts (quad skins: the face-face query's): every kind and none, the vertex-face and
            // edge-edge ones above again, features sharing a vertex
            std::vector<int8_t> tk;
            std::vector<idx_t>  ta, tb;
            std::vector<real_t> tt;
            if (hex) {
                for (int c = 0; c < 900; ++c) {
                    const int k = (int)(rng.next() % 5) - 1;
                    idx_t     a = 0, b = 0;
                    if (k == ALPairs::VERTEX_FACE) {
                        a = v[c % v.size()], b = f[c % v.size()];
                    } else if (k == ALPairs::EDGE_EDGE) {
                        a = std::min(e0[c % e0.size()], e1[c % e0.size()]), b = std::max(e0[c % e0.size()], e1[c % e0.size()]);
                    } else if (k == ALPairs::EDGE_FACE) {
                        a = rng.below(s.n_edges), b = rng.below(s.n_faces);
                    } else if (k == ALPairs::FACE_FACE) {
                        a = rng.below(s.n_faces), b = rng.below(s.n_faces);
                        if (c % 11 == 0) b = a;
                        if (a > b) std::swap(a, b);
                    }
                    tk.push_back((int8_t)k), ta.push_back(a), tb.push_back(b), tt.push_back(time());
                }
            }
            ALTypedImpacts typed;
            typed.n      = (ptrdiff_t)tk.size();
            typed.kind   = tk.data();
            typed.first  = ta.data();
            typed.second = tb.data();
            typed.toi    = tt.data();

            const ptrdiff_t n_vf = (ptrdiff_t)v.size(), n_ee = (ptrdiff_t)e0.size(), N = n_vf + n_ee + typed.n;

            std::vector<int>    kind(N);
            std::vector<idx_t>  first(N), second(N);
            std::vector<real_t> toi(N);
            const ptrdiff_t     n = al_filter_impacts(s.sv, n_vf, v.data(), f.data(), vt.data(), n_ee, e0.data(), e1.data(), et.data(), kind.data(), first.data(),
                                                  second.data(), toi.data(), typed);

            ALDeviceScratch scratch;
            auto            dv = device_of(v), df = device_of(f), de0 = device_of(e0), de1 = device_of(e1);
            auto            dvt = device_of(vt), det = device_of(et);
            auto            dkind = device_of(std::vector<int>(N)), dfirst = device_of(std::vector<idx_t>(N)), dsecond = device_of(std::vector<idx_t>(N));
            auto            dtoi = device_of(std::vector<real_t>(N));
            auto            dtk = device_of(tk);
            auto            dta = device_of(ta), dtb = device_of(tb);
            auto            dtt = device_of(tt);
            ALTypedImpacts  dtyped;
            dtyped.n        = typed.n;
            dtyped.kind     = dtk->data();
            dtyped.first    = dta->data();
            dtyped.second   = dtb->data();
            dtyped.toi      = dtt->data();
            const ptrdiff_t dn   = d_al_filter_impacts(s.d_sv, n_vf, dv->data(), df->data(), dvt->data(), n_ee, de0->data(), de1->data(), det->data(), dkind->data(),
                                                     dfirst->data(), dsecond->data(), dtoi->data(), scratch, nullptr, dtyped);
            SFEM_TEST_ASSERT(n == dn && n > 0 && n < N);
            kind.resize(n), first.resize(n), second.resize(n), toi.resize(n);
            SFEM_TEST_ASSERT(host_of(dkind->data(), n) == kind && host_of(dfirst->data(), n) == first && host_of(dsecond->data(), n) == second &&
                             host_of(dtoi->data(), n) == toi);

            const bool          all = variant == 1;
            std::vector<real_t> vtoi(s.ns);
            auto                dvtoi = device_of(std::vector<real_t>(s.ns));
            ptrdiff_t           added = -1, dadded = -1;
            const auto          before = old->clone();
            auto merged  = al_merge_active_set(*old, s.sv, n, kind.data(), first.data(), second.data(), toi.data(), all, s.ns, vtoi.data(), &added);
            auto dmerged = d_al_merge_active_set(*dold, s.d_sv, n, dkind->data(), dfirst->data(), dsecond->data(), dtoi->data(), all, s.ns, dvtoi->data(),
                                                 &dadded, scratch, nullptr);
            cudaDeviceSynchronize();
            SFEM_TEST_ASSERT(added == dadded && added > 0);
            SFEM_TEST_ASSERT(dmerged->execution_space() == EXECUTION_SPACE_DEVICE);
            SFEM_TEST_ASSERT(same_pairs(*merged, *dmerged));
            SFEM_TEST_ASSERT(host_of(dvtoi->data(), s.ns) == vtoi);
            // The old pairs colliding again stay, weight 1, multipliers kept: some had decayed below 0.01
            ptrdiff_t decayed = 0, ddecayed = 0;
            SFEM_TEST_ASSERT(keeps_pairs_colliding_again(*before, *merged, n, kind.data(), first.data(), second.data(), &decayed));
            SFEM_TEST_ASSERT(keeps_pairs_colliding_again(*before, *dmerged, n, kind.data(), first.data(), second.data(), &ddecayed));
            SFEM_TEST_ASSERT(decayed > 0 && ddecayed == decayed);
            printf("  %s variant %d: %ld impacts, %ld worth a pair, %ld joined, %ld colliding again below 0.01, %ld -> %ld pairs\n", hex ? "HEX8" : "TET4",
                   variant, (long)N, (long)n, (long)added, (long)decayed, (long)old->size, (long)merged->size);
        }
    }
    return SFEM_TEST_SUCCESS;
}

// The skin's edge-face crossings at random displacements (none at rest, many at twice the spacing): the
// device's sweep counts what every edge against every face (no shared vertex) counts on the host.
int test_crossings_match_brute_force() {
    for (const bool hex : {false, true}) {
        Skin            s(hex);
        ALDeviceScratch scratch;
        auto            dX = device_of(s.X);
        const real_t    h = 0.25, tol = real_t(1e-9) * h * h * h, qtol = real_t(1e-12) * h;
        for (const real_t amplitude : {real_t(0), real_t(0.1), real_t(0.8), real_t(2)}) {
            Rng rng;
            rng.r = 4242;
            std::vector<real_t> u(3 * s.nn);
            for (auto &v : u) v = amplitude * h * (2 * rng.uniform() - 1);
            auto du = device_of(u);

            const idx_t *const *const fv = s.faces->data();
            const idx_t *const *const ev = s.edges->data();
            const idx_t *const        map = s.to_body->data();
            const int                 nf  = s.sv.face_nodes;
            const auto                pos = [&](const idx_t a, real_t *const x) {
                for (int d = 0; d < 3; ++d) x[d] = s.X[3 * a + d] + u[3 * a + d];
            };
            ptrdiff_t count = 0;
            for (ptrdiff_t e = 0; e < s.n_edges; ++e) {
                const idx_t a = map[ev[0][e]], b = map[ev[1][e]];
                real_t      P[3], Q[3];
                pos(a, P), pos(b, Q);
                for (ptrdiff_t f = 0; f < s.n_faces; ++f) {
                    idx_t  fn[4];
                    bool   shared = false;
                    real_t F[4][3];
                    for (int j = 0; j < nf; ++j) {
                        fn[j]  = map[fv[j][f]];
                        shared = shared || fn[j] == a || fn[j] == b;
                        pos(fn[j], F[j]);
                    }
                    if (shared) continue;
                    count += nf == 4 ? al_segment_crosses_quad(P, Q, F[0], F[1], F[2], F[3], qtol) : al_segment_crosses_triangle(P, Q, F[0], F[1], F[2], tol);
                }
            }
            const ptrdiff_t dcount = d_al_count_crossings(s.d_sv, s.n_faces, s.n_edges, dX->data(), du->data(), tol, qtol, scratch, nullptr);
            printf("  %s amplitude %g: %ld crossings (host), %ld (device)\n", hex ? "HEX8" : "TET4", (double)amplitude, (long)count, (long)dcount);
            SFEM_TEST_ASSERT(dcount == count);
            if (amplitude == 0) SFEM_TEST_ASSERT(count == 0);
            if (amplitude > 1) SFEM_TEST_ASSERT(count > 0);
        }
    }
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_pair_loops_match_the_host);
    SFEM_RUN_TEST(test_element_and_vector_loops_match_the_host);
    SFEM_RUN_TEST(test_impacts_and_active_set_match_the_host);
    SFEM_RUN_TEST(test_crossings_match_brute_force);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
