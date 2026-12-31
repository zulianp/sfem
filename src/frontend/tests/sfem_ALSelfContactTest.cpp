// The augmented-Lagrangian self-contact (contact.backend: al_self): its pair kernels against finite
// differences, and the playground's twisting sheet, which folds onto itself without crossing and
// restarts from a checkpoint as it would have gone on.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "sfem_ALPairOps.hpp"
#include "sfem_ALSelfContactSolver.hpp"
#include "sfem_API.hpp"
#include "sfem_Checkpoint.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Playground.hpp"
#include "sfem_playground_test_history.hpp"
#include "sfem_test.hpp"
#include "sfem_unprojected_test_material.hpp"

using namespace sfem;

namespace {

    struct OneThread {
#ifdef _OPENMP
        int threads{omp_get_max_threads()};
        OneThread() { omp_set_num_threads(1); }
        ~OneThread() { omp_set_num_threads(threads); }
#endif
    };

    std::string temp_dir(const char *name) {
        const auto dir = (std::filesystem::temp_directory_path() /
                          (std::string(name) + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())))
                                 .string();
        std::filesystem::create_directories(dir);
        return dir;
    }

    // Two pairs: node 0 at 0.05 above the triangle (1, 2, 3), and the edge (4, 5) across the edge
    // (6, 7), 0.1 below it. With `quad`, the pairs of a quad skin (8 node slots each): node 0 above the
    // quad (1, 2, 3, 4), wound around it, its corner 3 raised by `warp`, and the edges (5, 6), (7, 8); then
    // edge 0 against the saddle quad (9, 10, 11, 12) below it (edge-face), and the first quad against the
    // saddle (face-face).
    struct TwoPairs {
        std::vector<real_t>   X;
        SharedBuffer<idx_t>   to_body;
        SharedBuffer<idx_t *> faces, edges;
        ALSurfaceView         sv;
        std::shared_ptr<ALPairs> pairs;

        ptrdiff_t n_dofs() const { return (ptrdiff_t)X.size(); }
        ptrdiff_t size() const { return pairs->size; }

        explicit TwoPairs(const bool quad = false, const real_t warp = 0) {
            if (quad) {
                X = {0.2, 0.25, 0.05,   // 0
                     0,   0,    0,      // 1
                     1,   0,    0,      // 2
                     1,   1,    warp,   // 3
                     0,   1,    0,      // 4
                     0.5, -0.5, 2,      // 5
                     0.5, 1.5,  2,      // 6
                     -0.5, 0.4, 1.9,    // 7
                     1.5, 0.4,  1.9,    // 8
                     -0.2, -0.1, 1.6,   // 9   the saddle: corners up, down, up, down
                     1.1, -0.2, 1.3,    // 10
                     1.2, 1.1,  1.65,   // 11
                     -0.1, 1.2, 1.25};  // 12
            } else {
                X = {0.2, 0.25, 0.05,   // 0
                     0,   0,    0,      // 1
                     1,   0,    0,      // 2
                     0,   1,    0,      // 3
                     0.5, -0.5, 2,      // 4
                     0.5, 1.5,  2,      // 5
                     -0.5, 0.4, 1.9,    // 6
                     1.5, 0.4,  1.9};   // 7
            }
            const int nv = (int)X.size() / 3, nf = quad ? 4 : 3;
            to_body      = sfem::create_host_buffer<idx_t>(nv);
            for (int i = 0; i < nv; ++i) to_body->data()[i] = i;
            faces = sfem::create_host_buffer<idx_t>(nf, quad ? 2 : 1);
            for (int k = 0; k < nf; ++k) faces->data()[k][0] = 1 + k;
            if (quad)
                for (int k = 0; k < 4; ++k) faces->data()[k][1] = 9 + k;
            edges = sfem::create_host_buffer<idx_t>(2, 2);
            edges->data()[0][0] = nf + 1;
            edges->data()[1][0] = nf + 2;
            edges->data()[0][1] = nf + 3;
            edges->data()[1][1] = nf + 4;
            sv    = al_surface_view(to_body->data(), faces->data(), edges->data(), nf);
            pairs = ALPairs::create(quad ? 4 : 2);
            pairs->kind->data()[0]   = ALPairs::VERTEX_FACE;
            pairs->first->data()[0]  = 0;
            pairs->second->data()[0] = 0;
            pairs->kind->data()[1]   = ALPairs::EDGE_EDGE;
            pairs->first->data()[1]  = 0;
            pairs->second->data()[1] = 1;
            if (quad) {
                pairs->kind->data()[2]   = ALPairs::EDGE_FACE;
                pairs->first->data()[2]  = 0;
                pairs->second->data()[2] = 1;
                pairs->kind->data()[3]   = ALPairs::FACE_FACE;
                pairs->first->data()[3]  = 0;
                pairs->second->data()[3] = 1;
            }
        }
    };

    /// The least of f over [0, 1]^2: a 100 x 100 grid, then three finer ones around its best point
    template <typename F>
    real_t sampled_min(const F &f) {
        real_t fmin = INFINITY, bs = 0.5, bt = 0.5, h = 1;
        for (int level = 0; level < 4; ++level) {
            const int    m  = 100;
            const real_t s0 = level ? bs - h : 0, t0 = level ? bt - h : 0, w = level ? 2 * h : 1;
            for (int i = 0; i <= m; ++i)
                for (int j = 0; j <= m; ++j) {
                    const real_t si = std::clamp(s0 + w * i / m, real_t(0), real_t(1));
                    const real_t tj = std::clamp(t0 + w * j / m, real_t(0), real_t(1));
                    const real_t g  = f(si, tj);
                    if (g < fmin) {
                        fmin = g;
                        bs   = si;
                        bt   = tj;
                    }
                }
            h = w / m;
        }
        return fmin;
    }

    real_t dist(const real_t *a, const real_t *b) { return std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])); }

    /// The distance of P to the wound quad q (al_point_quad_parameters, itself checked against sampling)
    real_t point_quad_distance(const real_t *P, const real_t (*q)[3]) {
        real_t s, t, S[3];
        al_point_quad_parameters(P, q[0], q[1], q[2], q[3], &s, &t);
        al_bilinear_point(q[0], q[1], q[2], q[3], s, t, S);
        return dist(P, S);
    }

}  // namespace

// The linearisation: c0 is the distance less delta, the weights move the gap's two sides (sum 0),
// the frame is orthonormal with the normal from the second side to the first.
int test_linearisation_is_the_closest_points() {
  for (const bool quad : {false, true}) {
    TwoPairs            t(quad);
    std::vector<real_t> x(t.n_dofs(), 0);
    const real_t        delta = 0.01;
    auto                lin   = ALLinearised::create(t.size(), t.sv.nodes_per_pair());
    al_linearise(*t.pairs, t.sv, t.X.data(), x.data(), delta, lin);

    SFEM_TEST_ASSERT(std::abs(lin.c0->data()[0] - (0.05 - delta)) < sfem::test::tol(1e-14, 5e-7));
    SFEM_TEST_ASSERT(std::abs(lin.frame->data()[2][0] - 1) < sfem::test::tol(1e-14, 5e-7));  // the normal is +z
    // The two edges cross over (0.5, 0.4) at a distance 0.1, the normal again +z.
    SFEM_TEST_ASSERT(std::abs(lin.c0->data()[1] - (0.1 - delta)) < sfem::test::tol(1e-14, 5e-7));
    SFEM_TEST_ASSERT(std::abs(lin.frame->data()[2][1] - 1) < sfem::test::tol(1e-14, 5e-7));
    // On the quad, the bilinear weights of the closest point (0.2, 0.25)
    if (quad) {
        const real_t expect[5] = {1, -0.8 * 0.75, -0.2 * 0.75, -0.2 * 0.25, -0.8 * 0.25};
        for (int j = 0; j < 5; ++j) SFEM_TEST_ASSERT(std::abs(lin.w->data()[j][0] - expect[j]) < sfem::test::tol(1e-14, 5e-7));
        // The padding: an edge-edge pair's last 4 slots, an edge-face pair's last 2, at the first node, weight 0
        for (int j = 4; j < 8; ++j) SFEM_TEST_ASSERT(lin.w->data()[j][1] == 0 && lin.nodes->data()[j][1] == lin.nodes->data()[0][1]);
        for (int j = 6; j < 8; ++j) SFEM_TEST_ASSERT(lin.w->data()[j][2] == 0 && lin.nodes->data()[j][2] == lin.nodes->data()[0][2]);
        // Edge-face and face-face: the gap is the distance (by sampling) less delta, and the weights put the
        // two closest points r apart along the normal
        const real_t(*P)[3] = (const real_t(*)[3])t.X.data();
        const real_t qa[4][3] = {{P[1][0], P[1][1], P[1][2]}, {P[2][0], P[2][1], P[2][2]}, {P[3][0], P[3][1], P[3][2]}, {P[4][0], P[4][1], P[4][2]}};
        const real_t qb[4][3] = {{P[9][0], P[9][1], P[9][2]}, {P[10][0], P[10][1], P[10][2]}, {P[11][0], P[11][1], P[11][2]}, {P[12][0], P[12][1], P[12][2]}};
        const real_t d_ef = sampled_min([&](const real_t a, const real_t) {
            real_t Q[3];
            for (int d = 0; d < 3; ++d) Q[d] = P[5][d] + a * (P[6][d] - P[5][d]);
            return point_quad_distance(Q, qb);
        });
        const real_t d_ff = sampled_min([&](const real_t s1, const real_t t1) {
            real_t Q[3];
            al_bilinear_point(qa[0], qa[1], qa[2], qa[3], s1, t1, Q);
            return point_quad_distance(Q, qb);
        });
        printf("  edge-face gap %.12f (sampled %.12f), face-face %.12f (sampled %.12f)\n", (double)(lin.c0->data()[2] + delta), (double)d_ef,
               (double)(lin.c0->data()[3] + delta), (double)d_ff);
        SFEM_TEST_ASSERT(std::abs(lin.c0->data()[2] + delta - d_ef) < sfem::test::tol(1e-9, 5e-7));
        SFEM_TEST_ASSERT(std::abs(lin.c0->data()[3] + delta - d_ff) < sfem::test::tol(1e-9, 5e-7));
        for (int i = 2; i < 4; ++i) {
            real_t r[3] = {0, 0, 0};
            for (int j = 0; j < 8; ++j)
                for (int d = 0; d < 3; ++d) r[d] += lin.w->data()[j][i] * P[lin.nodes->data()[j][i]][d];
            for (int d = 0; d < 3; ++d) SFEM_TEST_ASSERT(std::abs(r[d] - (lin.c0->data()[i] + delta) * lin.frame->data()[d][i]) < sfem::test::tol(1e-12, 5e-7));
        }
    }
    for (int i = 0; i < t.size(); ++i) {
        real_t sum = 0;
        for (int j = 0; j < lin.nodes_per_pair; ++j) sum += lin.w->data()[j][i];
        SFEM_TEST_ASSERT(std::abs(sum) < sfem::test::tol(1e-14, 5e-7));
        const real_t *const *f = lin.frame->data();
        for (int a = 0; a < 3; ++a)
            for (int b = 0; b < 3; ++b) {
                real_t d = 0;
                for (int k = 0; k < 3; ++k) d += f[3 * a + k][i] * f[3 * b + k][i];
                SFEM_TEST_ASSERT(std::abs(d - (a == b)) < sfem::test::tol(1e-14, 5e-7));
            }
    }
  }
    return SFEM_TEST_SUCCESS;
}

// The contact terms' gradient and Hessian kernels against central differences of the energy and of
// the gradient, in both pairs' frames, with the normal term on and off and the friction sticking and
// sliding.
int test_contact_terms_match_finite_differences() {
  for (const bool quad : {false, true}) {
    TwoPairs            t(quad, 0.3);
    const ptrdiff_t     n = t.n_dofs();
    std::vector<real_t> x(n), xn(n), y(n);
    for (ptrdiff_t i = 0; i < n; ++i) {
        x[i]  = 1e-3 * std::sin(1.3 * i);
        xn[i] = x[i] - 2e-3 * std::cos(0.7 * i);
    }
    const int K   = (int)t.size();
    auto      lin = ALLinearised::create(K, t.sv.nodes_per_pair());
    al_linearise(*t.pairs, t.sv, t.X.data(), x.data(), 0.01, lin);
    const int npp = lin.nodes_per_pair;
    lin.lambda->data()[0] = 50 * lin.c0->data()[0] + 1;  // lambda - mu c0 = 1: the normal term on
    lin.lambda->data()[1] = 0.5;  // -4: off
    if (K == 4) {
        lin.lambda->data()[2] = 50 * lin.c0->data()[2] + 2;  // on
        lin.lambda->data()[3] = 50 * lin.c0->data()[3] + 0.5;  // on
    }
    for (int i = 0; i < K; ++i) {
        lin.gamma->data()[i]       = 1 - 0.3 * i;
        lin.lambda_t->data()[0][i] = 0.3;
        lin.lambda_t->data()[1][i] = -0.2;
    }

    const real_t mu = 50;
    int          checked = 0;
    for (const real_t friction : {0.0, 0.05, 5.0}) {  // sliding, sliding, sticking
        for (const real_t scale : {0.0, 1e-3}) {       // at y = x, and away from it
            for (ptrdiff_t i = 0; i < n; ++i) y[i] = x[i] + scale * std::cos(2.1 * i + 0.4);

            std::vector<real_t> g(n, 0), M3(9 * K);
            al_gradient_and_kernels(lin, mu, friction, false, x.data(), xn.data(), y.data(), g.data(), M3.data());

            const real_t h = sfem::by_precision<real_t>(1e-6, 1e-4);
            real_t       err_g = 0, norm_g = 0;
            for (ptrdiff_t k = 0; k < n; ++k) {
                auto yp = y, ym = y;
                yp[k] += h;
                ym[k] -= h;
                const real_t fd = (al_energy(lin, mu, friction, x.data(), xn.data(), yp.data()) -
                                   al_energy(lin, mu, friction, x.data(), xn.data(), ym.data())) /
                                  (2 * h);
                err_g  = std::max(err_g, std::abs(fd - g[k]));
                norm_g = std::max(norm_g, std::abs(g[k]));
            }

            // H v with H = sum_i w_j w_k M3_i, against the gradient's difference along v
            std::vector<real_t> v(n), Hv(n, 0), gp(n, 0), gm(n, 0);
            for (ptrdiff_t i = 0; i < n; ++i) v[i] = std::sin(0.9 * i + 0.2);
            for (int i = 0; i < K; ++i) {
                real_t s[3] = {0, 0, 0};
                for (int j = 0; j < npp; ++j)
                    for (int d = 0; d < 3; ++d) s[d] += lin.w->data()[j][i] * v[3 * lin.nodes->data()[j][i] + d];
                real_t ms[3];
                for (int p = 0; p < 3; ++p) ms[p] = M3[9 * i + 3 * p] * s[0] + M3[9 * i + 3 * p + 1] * s[1] + M3[9 * i + 3 * p + 2] * s[2];
                for (int j = 0; j < npp; ++j)
                    for (int d = 0; d < 3; ++d) Hv[3 * lin.nodes->data()[j][i] + d] += lin.w->data()[j][i] * ms[d];
            }
            auto yp = y, ym = y;
            for (ptrdiff_t i = 0; i < n; ++i) {
                yp[i] += h * v[i];
                ym[i] -= h * v[i];
            }
            al_gradient_and_kernels(lin, mu, friction, false, x.data(), xn.data(), yp.data(), gp.data(), nullptr);
            al_gradient_and_kernels(lin, mu, friction, false, x.data(), xn.data(), ym.data(), gm.data(), nullptr);
            real_t err_h = 0, norm_h = 0;
            for (ptrdiff_t k = 0; k < n; ++k) {
                err_h  = std::max(err_h, std::abs((gp[k] - gm[k]) / (2 * h) - Hv[k]));
                norm_h = std::max(norm_h, std::abs(Hv[k]));
            }
            printf("  %s, friction %g, |y - x| %g: gradient error %.2e of %.2e, Hessian error %.2e of %.2e\n", quad ? "quad" : "triangle",
                   (double)friction, (double)scale, (double)err_g, (double)norm_g, (double)err_h, (double)norm_h);
            SFEM_TEST_ASSERT(norm_g > 0 && err_g <= sfem::test::tol(1e-7, 1e-2) * (1 + norm_g));
            SFEM_TEST_ASSERT(norm_h > 0 && err_h <= sfem::test::tol(1e-6, 3e-4) * (1 + norm_h));
            checked++;
        }
    }
    SFEM_TEST_ASSERT(checked == 6);
  }
    return SFEM_TEST_SUCCESS;
}

// The multiplier update keeps lambda >= 0, zero off the active set, and the friction multiplier in
// its disk.
int test_multiplier_update_projects() {
    TwoPairs            t;
    std::vector<real_t> x(24, 0), xn(24, 0), y(24, 0);
    for (int d = 0; d < 3; ++d) xn[3 * 0 + d] = -0.01 * (d + 1);  // node 0 slid since the step's start
    y[2] = -0.06;                                                // node 0 pushed through the triangle
    auto lin = ALLinearised::create(2);
    al_linearise(*t.pairs, t.sv, t.X.data(), x.data(), 0.01, lin);
    for (int i = 0; i < 2; ++i) {
        lin.lambda->data()[i]      = 0.1;
        lin.gamma->data()[i]       = 1;
        lin.lambda_t->data()[0][i] = 0;
        lin.lambda_t->data()[1][i] = 0;
    }
    real_t dn, dt;
    int    active[2];
    al_update_multipliers(lin, 100, 0.3, x.data(), xn.data(), y.data(), &dn, &dt, active);
    SFEM_TEST_ASSERT(active[0] == 1 && active[1] == 0);
    SFEM_TEST_ASSERT(lin.lambda->data()[0] > 0.1 && lin.lambda->data()[1] == 0);
    const real_t l = std::hypot(lin.lambda_t->data()[0][0], lin.lambda_t->data()[1][0]);
    SFEM_TEST_ASSERT(l > 0 && l <= 0.3 * lin.lambda->data()[0] * (1 + sfem::test::tol(1e-14, 5e-7)));
    SFEM_TEST_ASSERT(lin.lambda_t->data()[0][1] == 0 && lin.lambda_t->data()[1][1] == 0);
    return SFEM_TEST_SUCCESS;
}

// The block Jacobi's blocks: a positive definite one stays, whatever the scales of its rows; any other becomes
// its absolute row sums.
int test_blocks_are_made_positive_definite() {
    real_t good[6] = {100, 0.5, 0, 1, 0.1, 1e-3 + 0.02}, kept[6];
    std::copy(good, good + 6, kept);
    al_make_positive_definite(good);
    SFEM_TEST_ASSERT(std::equal(good, good + 6, kept));
    // I + c n n^T, a penalty along the diagonal of the cube
    const real_t c = sizeof(real_t) == 8 ? 1e6 : 1e2, c3 = c / 3;
    real_t       stiff[6] = {1 + c3, c3, c3, 1 + c3, c3, 1 + c3};
    std::copy(stiff, stiff + 6, kept);
    al_make_positive_definite(stiff);
    SFEM_TEST_ASSERT(std::equal(stiff, stiff + 6, kept));
    real_t indefinite[6] = {1, 2, -3, 1, 0, 5};
    al_make_positive_definite(indefinite);
    const real_t sums[6] = {6, 0, 0, 3, 0, 8};
    SFEM_TEST_ASSERT(std::equal(indefinite, indefinite + 6, sums));
    real_t singular[6] = {1, 1, 1, 1, 1, 1};
    al_make_positive_definite(singular);
    SFEM_TEST_ASSERT(singular[0] == 3 && singular[1] == 0 && singular[5] == 3);
    return SFEM_TEST_SUCCESS;
}

// The gradient gathers the pairs' forces node by node, through the node -> pair-slot table, in slot order: the
// same bits as adding the pairs one after the other (al_gradient_and_kernels), and the same bits on every
// thread count. Many pairs on few nodes, both slot counts (on a quad skin the slots a pair does not fill
// repeat its first node with weight 0 and are not in the table).
int test_gathered_gradient_is_the_scatter() {
    for (const int npp : {4, 8}) {
        const ptrdiff_t K = 3000, nn = 200;
        auto            lin = ALLinearised::create(K, npp);
        unsigned        r   = 12345;
        const auto      rnd = [&]() {
            r = r * 1103515245u + 12345u;
            return (r >> 8) & 0xffff;
        };
        // Weights and forces with few enough digits for exact products, whether or not a sum fuses them
        const real_t steps  = sfem::by_precision<real_t>(65536, 256);
        const auto   number = [&]() { return std::floor(real_t(rnd()) / 65536 * steps) / steps - real_t(0.5); };
        for (ptrdiff_t i = 0; i < K; ++i) {
            for (int j = 0; j < npp; ++j) {  // distinct nodes, as the solver's pairs
                idx_t v;
                bool  taken;
                do {
                    v     = (idx_t)(rnd() % nn);
                    taken = false;
                    for (int k = 0; k < j; ++k) taken = taken || lin.nodes->data()[k][i] == v;
                } while (taken);
                lin.nodes->data()[j][i] = v;
                lin.w->data()[j][i]     = number() * 3;
            }
            if (npp == 8) {  // on a quad skin: face-face, vertex-face, edge-edge, edge-face
                const int used = i % 4 == 0 ? 8 : i % 4 == 1 ? 5 : i % 4 == 2 ? 4 : 6;
                for (int j = used; j < 8; ++j) {
                    lin.nodes->data()[j][i] = lin.nodes->data()[0][i];
                    lin.w->data()[j][i]     = 0;
                }
            }
        }
        std::vector<real_t> F(3 * K), g0(3 * nn), g1(3 * nn);
        for (auto &v : F) v = number();
        for (ptrdiff_t k = 0; k < 3 * nn; ++k) g0[k] = g1[k] = real_t(k % 7) / 3;

        // The table, as the solver builds it
        std::vector<std::pair<idx_t, idx_t>> e;
        for (ptrdiff_t q = 0; q < K; ++q)
            for (int a = 0; a < npp; ++a)
                if (a == 0 || lin.nodes->data()[a][q] != lin.nodes->data()[0][q]) e.emplace_back(lin.nodes->data()[a][q], (idx_t)(npp * q + a));
        std::sort(e.begin(), e.end());
        std::vector<idx_t>   nodes, slot;
        std::vector<count_t> ptr(1, 0);
        for (size_t k = 0; k < e.size(); ++k) {
            if (k == 0 || e[k].first != e[k - 1].first) {
                if (k) ptr.push_back((count_t)k);
                nodes.push_back(e[k].first);
            }
            slot.push_back(e[k].second);
        }
        ptr.push_back((count_t)e.size());
        ALSlotsView sv{(ptrdiff_t)nodes.size(), nodes.data(), ptr.data(), slot.data()};

        // Reference: pair after pair
        for (ptrdiff_t i = 0; i < K; ++i)
            for (int j = 0; j < npp; ++j)
                for (int d = 0; d < 3; ++d) g0[3 * lin.nodes->data()[j][i] + d] += lin.w->data()[j][i] * F[3 * i + d];
        al_gather_forces(lin, sv, F.data(), g1.data());
        SFEM_TEST_ASSERT(std::memcmp(g0.data(), g1.data(), g0.size() * sizeof(real_t)) == 0);
    }
    return SFEM_TEST_SUCCESS;
}

// The closest point of a bilinear quad: never farther than the best of a dense sampling of the
// parameter square, and within its resolution of it, for warped quads and points above, beside and
// beyond them; exact on a planar one.
int test_quad_closest_point_matches_sampling() {
    const real_t A[3] = {0, 0, 0}, B[3] = {1, 0.1, 0}, D[3] = {-0.1, 1, 0.05};
    int          cases = 0;
    for (const real_t warp : {0.0, 0.25, -0.6}) {
        const real_t C[3] = {1.2, 0.9, warp};
        for (const real_t px : {-0.4, 0.3, 0.7, 1.5})
            for (const real_t py : {-0.3, 0.5, 1.4})
                for (const real_t pz : {-0.2, 0.15, 0.8}) {
                    const real_t P[3] = {px, py, pz};
                    real_t       s, t, S[3];
                    al_point_quad_parameters(P, A, B, C, D, &s, &t);
                    SFEM_TEST_ASSERT(s >= 0 && s <= 1 && t >= 0 && t <= 1);
                    al_bilinear_point(A, B, C, D, s, t, S);
                    const real_t f = (S[0] - P[0]) * (S[0] - P[0]) + (S[1] - P[1]) * (S[1] - P[1]) + (S[2] - P[2]) * (S[2] - P[2]);
                    // A 200 x 200 grid, then three finer ones around its best point (each 2 cells of the last wide)
                    real_t fmin = INFINITY, bs = 0.5, bt = 0.5, h = 1;
                    for (int level = 0; level < 4; ++level) {
                        const int    m  = 200;
                        const real_t s0 = level ? bs - h : 0, t0 = level ? bt - h : 0, w = level ? 2 * h : 1;
                        for (int i = 0; i <= m; ++i)
                            for (int j = 0; j <= m; ++j) {
                                const real_t si = std::clamp(s0 + w * i / m, real_t(0), real_t(1));
                                const real_t tj = std::clamp(t0 + w * j / m, real_t(0), real_t(1));
                                real_t       Q[3];
                                al_bilinear_point(A, B, C, D, si, tj, Q);
                                const real_t g = (Q[0] - P[0]) * (Q[0] - P[0]) + (Q[1] - P[1]) * (Q[1] - P[1]) + (Q[2] - P[2]) * (Q[2] - P[2]);
                                if (g < fmin) {
                                    fmin = g;
                                    bs   = si;
                                    bt   = tj;
                                }
                            }
                        h = w / m;
                    }
                    SFEM_TEST_ASSERT(std::sqrt(f) <= std::sqrt(fmin) + sfem::test::tol(1e-12, 5e-7));
                    SFEM_TEST_ASSERT(std::sqrt(fmin) - std::sqrt(f) <= sfem::test::tol(1e-9, 5e-7));
                    cases++;
                }
    }
    // Planar: the foot of the perpendicular
    const real_t Ap[3] = {0, 0, 0}, Bp[3] = {2, 0, 0}, Cp[3] = {2, 1, 0}, Dp[3] = {0, 1, 0}, P[3] = {0.5, 0.25, 0.3};
    real_t       s, t;
    al_point_quad_parameters(P, Ap, Bp, Cp, Dp, &s, &t);
    SFEM_TEST_ASSERT(std::abs(s - 0.25) < sfem::test::tol(1e-14, 5e-7) && std::abs(t - 0.25) < sfem::test::tol(1e-14, 5e-7));
    printf("  %d points against warped quads\n", cases);
    return SFEM_TEST_SUCCESS;
}

// Closest points of a segment and a bilinear quad, and of two bilinear quads (edge-face and face-face
// pairs): never farther apart than the best of a dense sampling, for flat, warped and saddle quads above,
// across, through and beside each other. (The sampling, refined around its best grid point, can come out
// above the true minimum -- at a crossing, where the distance has a kink, or in another basin -- but the
// points found are real points, so nothing can come out below it.)
int test_patch_closest_points_match_sampling() {
    int    cases = 0;
    real_t worst = 0;
    for (const real_t wa : {0.0, 0.25, -0.6})
        for (const real_t wb : {0.0, 0.4, -0.5})
            for (const real_t lift : {-0.3, 0.1, 0.6})
                for (const real_t shift : {-0.7, 0.2, 1.3}) {
                    // qa wound around the unit square, corner 2 raised by wa; qb a tilted saddle (corners 0 and 2
                    // by +wb, 1 and 3 by -wb) over it
                    const real_t qa[4][3] = {{0, 0, 0}, {1, 0.1, 0}, {1.2, 0.9, wa}, {-0.1, 1, 0.05}};
                    const real_t qb[4][3] = {{shift - 0.2, 0.1, lift + wb}, {shift + 0.9, -0.1, lift - wb + 0.1}, {shift + 1.0, 1.1, lift + wb + 0.2}, {shift - 0.1, 0.9, lift - wb}};

                    // Face-face
                    real_t y[4], A[3], B[3];
                    al_quad_quad_parameters(qa, qb, y);
                    for (int i = 0; i < 4; ++i) SFEM_TEST_ASSERT(y[i] >= 0 && y[i] <= 1);
                    al_bilinear_point(qa[0], qa[1], qa[2], qa[3], y[0], y[1], A);
                    al_bilinear_point(qb[0], qb[1], qb[2], qb[3], y[2], y[3], B);
                    const real_t d  = dist(A, B);
                    const real_t ds = sampled_min([&](const real_t s1, const real_t t1) {
                        real_t Q[3];
                        al_bilinear_point(qa[0], qa[1], qa[2], qa[3], s1, t1, Q);
                        return point_quad_distance(Q, qb);
                    });
                    if (!(d <= ds + sfem::test::tol(1e-12, 5e-7))) {
                        printf("  face-face: warps %g %g lift %g shift %g: %.12f at (%g, %g, %g, %g), sampled %.12f\n", (double)wa, (double)wb,
                               (double)lift, (double)shift, (double)d, (double)y[0], (double)y[1], (double)y[2], (double)y[3], (double)ds);
                    }
                    SFEM_TEST_ASSERT(d <= ds + sfem::test::tol(1e-12, 5e-7));
                    SFEM_TEST_ASSERT(ds - d <= 1e-4);
                    worst = std::max(worst, ds - d);

                    // Edge-face: qb's diagonal-ish segment against qa
                    const real_t P0[3] = {qb[0][0], qb[0][1], qb[0][2] - 0.2}, P1[3] = {qb[2][0], qb[2][1] - 0.3, qb[2][2] - 0.4};
                    real_t       a, ps, pt, S[3], Q[3];
                    al_segment_quad_parameters(P0, P1, qa, &a, &ps, &pt);
                    SFEM_TEST_ASSERT(a >= 0 && a <= 1 && ps >= 0 && ps <= 1 && pt >= 0 && pt <= 1);
                    al_bilinear_point(qa[0], qa[1], qa[2], qa[3], ps, pt, S);
                    for (int dd = 0; dd < 3; ++dd) Q[dd] = P0[dd] + a * (P1[dd] - P0[dd]);
                    const real_t e  = dist(Q, S);
                    const real_t es = sampled_min([&](const real_t u, const real_t) {
                        real_t R[3];
                        for (int dd = 0; dd < 3; ++dd) R[dd] = P0[dd] + u * (P1[dd] - P0[dd]);
                        return point_quad_distance(R, qa);
                    });
                    if (!(e <= es + sfem::test::tol(1e-12, 5e-7))) {
                        printf("  edge-face: warps %g %g lift %g shift %g: %.12f at (%g, %g, %g), sampled %.12f\n", (double)wa, (double)wb,
                               (double)lift, (double)shift, (double)e, (double)a, (double)ps, (double)pt, (double)es);
                    }
                    SFEM_TEST_ASSERT(e <= es + sfem::test::tol(1e-12, 5e-7));
                    SFEM_TEST_ASSERT(es - e <= 1e-4);  // the reference is one
                    worst = std::max(worst, es - e);
                    cases++;
                }
    printf("  %d face-face and edge-face configurations, sampling at most %.2e farther\n", cases, (double)worst);
    return SFEM_TEST_SUCCESS;
}

// The typed impacts of the face-face query: a kind, before the end of the step, features sharing no vertex
int test_typed_impacts_filter() {
    TwoPairs t(true);
    SFEM_TEST_ASSERT(al_typed_impact(t.sv, ALPairs::FACE_FACE, 0, 1, 0.5));
    SFEM_TEST_ASSERT(al_typed_impact(t.sv, ALPairs::EDGE_FACE, 0, 1, 0.0));
    SFEM_TEST_ASSERT(!al_typed_impact(t.sv, ALPairs::FACE_FACE, 0, 1, 1.0));
    SFEM_TEST_ASSERT(!al_typed_impact(t.sv, -1, 0, 1, 0.5));
    SFEM_TEST_ASSERT(!al_typed_impact(t.sv, ALPairs::FACE_FACE, 0, 0, 0.5));  // a face against itself
    SFEM_TEST_ASSERT(!al_typed_impact(t.sv, ALPairs::VERTEX_FACE, 1, 0, 0.5));  // a vertex of the face
    TwoPairs tri;
    SFEM_TEST_ASSERT(!al_typed_impact(tri.sv, ALPairs::EDGE_FACE, 0, 0, 0.5));  // triangles: none
    SFEM_TEST_ASSERT(al_typed_impact(tri.sv, ALPairs::VERTEX_FACE, 0, 0, 0.5));
    return SFEM_TEST_SUCCESS;
}

// Segment against bilinear quad: through its middle, through a point of a warped quad off the plane
// of its corners, beside it, short of it, and along one of its edges' lines outside it.
int test_segment_crosses_quad() {
    const real_t A[3] = {0, 0, 0}, B[3] = {1, 0, 0}, C[3] = {1, 1, 0.6}, D[3] = {0, 1, 0};
    const auto   cross = [&](const real_t px, const real_t py, const real_t pz, const real_t qx, const real_t qy, const real_t qz) {
        const real_t P[3] = {px, py, pz}, Q[3] = {qx, qy, qz};
        return al_segment_crosses_quad(P, Q, A, B, C, D, 1e-12);
    };
    // The patch at (s, t) = (0.8, 0.8) is at height 0.384: a vertical segment through it, above and below
    SFEM_TEST_ASSERT(cross(0.5, 0.5, -1, 0.5, 0.5, 1));
    SFEM_TEST_ASSERT(cross(0.8, 0.8, 0.3, 0.8, 0.8, 0.45));
    SFEM_TEST_ASSERT(!cross(0.8, 0.8, 0.40, 0.8, 0.8, 0.6));    // entirely above the patch there
    SFEM_TEST_ASSERT(!cross(0.8, 0.8, 0.2, 0.8, 0.8, 0.37));    // short of it
    SFEM_TEST_ASSERT(!cross(1.2, 0.5, -1, 1.2, 0.5, 1));        // beside it
    SFEM_TEST_ASSERT(!cross(-1, 1.5, 0, 2, 1.5, 0));            // parallel, outside
    // Oblique, through the interior
    SFEM_TEST_ASSERT(cross(0.1, 0.2, 1, 0.6, 0.5, -1));
    return SFEM_TEST_SUCCESS;
}

// The closest point of a curved quad to a point close above it, on the normal at a known (s, t): the pair's
// direction is that normal to the rounding of the positions, not to that of the squared distance.
int test_quad_closest_point_is_the_foot_of_the_normal() {
    const double h = 0.1, distance = 4e-3;
    double       worst = 0;
    unsigned     seed  = 1;
    const auto   rnd   = [&seed]() { return 2 * (rand_r(&seed) / (double)RAND_MAX) - 1; };
    for (int k = 0; k < 20000; ++k) {
        const double corner[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}}, origin[3] = {rnd() / 2, rnd() / 2, rnd() / 2};
        real_t       q[4][3], P[3];
        for (int i = 0; i < 4; ++i) {
            for (int d = 0; d < 2; ++d) q[i][d] = origin[d] + h * (corner[i][d] + 0.1 * rnd());
            q[i][2] = origin[2] + 0.3 * h * rnd();
        }
        const double s = 0.5 + 0.4 * rnd(), t = 0.5 + 0.4 * rnd();
        double       S[3], Ss[3], St[3];
        const auto   point = [&](const double a, const double b, double *const out) {
            for (int d = 0; d < 3; ++d) out[d] = (1 - a) * (1 - b) * q[0][d] + a * (1 - b) * q[1][d] + a * b * q[2][d] + (1 - a) * b * q[3][d];
        };
        point(s, t, S);
        for (int d = 0; d < 3; ++d) {
            Ss[d] = (1 - t) * ((double)q[1][d] - q[0][d]) + t * ((double)q[2][d] - q[3][d]);
            St[d] = (1 - s) * ((double)q[3][d] - q[0][d]) + s * ((double)q[2][d] - q[1][d]);
        }
        const double n[3] = {Ss[1] * St[2] - Ss[2] * St[1], Ss[2] * St[0] - Ss[0] * St[2], Ss[0] * St[1] - Ss[1] * St[0]};
        const double l    = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
        for (int d = 0; d < 3; ++d) P[d] = S[d] + distance * n[d] / l;
        real_t a, b;
        al_point_quad_parameters(P, q[0], q[1], q[2], q[3], &a, &b);
        double at[3], off = 0;
        point(a, b, at);
        for (int d = 0; d < 3; ++d) off += (at[d] - S[d]) * (at[d] - S[d]);
        worst = std::max(worst, std::sqrt(off) / distance);
    }
    printf("  the normal of a point %g above a quad of size %g: off by at most %.2g rad\n", distance, h, worst);
    SFEM_TEST_ASSERT(worst < sfem::test::tol(1e-12, 2e-4));
    return SFEM_TEST_SUCCESS;
}

// A flat sheet moved rigidly crosses nothing: its coplanar faces and edges are zero volumes that rounding
// gives a sign.
int test_flat_sheet_has_no_crossings() {
    for (const bool hex : {false, true}) {
        const auto comm = sfem::Communicator::self();
        auto       mesh = hex ? smesh::Mesh::create_hex8_cube(comm, 1, 20, 20, -0.008, -0.5, -0.5, 0.008, 0.5, 0.5)
                              : smesh::Mesh::create_tet4_cube(comm, 1, 20, 20, -0.008, -0.5, -0.5, 0.008, 0.5, 0.5);
        auto       fs   = sfem::FunctionSpace::create(mesh, 3);
        auto       f    = sfem::Function::create(fs);
        auto       op   = sfem::create_op(fs, "NeoHookeanOgden", sfem::EXECUTION_SPACE_HOST);
        SFEM_TEST_ASSERT(op != nullptr && op->initialize() == SFEM_SUCCESS);
        f->add_operator(op);
        ALSelfContactOptions options;
        options.delta = 4e-3;
        options.tol   = 1;
        auto solver   = ALSelfContactSolver::create(f, options);
        SFEM_TEST_ASSERT(solver != nullptr);

        const geom_t *const *X = mesh->points()->data();
        std::vector<real_t>  u(fs->n_dofs());
        ptrdiff_t            crossings = 0, inverted = 0;
        for (int k = 0; k < 20; ++k) {
            const double a = 0.3 * k, b = 0.17 * k;
            for (ptrdiff_t i = 0; i < mesh->n_nodes(); ++i) {
                const double p[3] = {X[0][i], std::cos(a) * X[1][i] - std::sin(a) * X[2][i], std::sin(a) * X[1][i] + std::cos(a) * X[2][i]};
                const double q[3] = {std::cos(b) * p[0] - std::sin(b) * p[1], std::sin(b) * p[0] + std::cos(b) * p[1], p[2]};
                for (int d = 0; d < 3; ++d) u[3 * i + d] = q[d] - X[d][i];
            }
            ptrdiff_t c = 0, inv = 0;
            SFEM_TEST_ASSERT(solver->intersections(u.data(), &c, &inv) == SFEM_SUCCESS);
            crossings += c;
            inverted += inv;
        }
        printf("  %s: %ld crossings, %ld inverted elements in 20 rotations\n", hex ? "HEX8" : "TET4", (long)crossings, (long)inverted);
        SFEM_TEST_ASSERT(crossings == 0 && inverted == 0);
    }
    return SFEM_TEST_SUCCESS;
}

// The HEX8 element check: a sheared hexahedron is valid (smallest det F at its corners), one with a
// corner pushed through the opposite face is inverted.
int test_hex8_min_det_jacobian() {
    // Two unit cubes side by side: nodes on x in {0, 1, 2}, y and z in {0, 1}
    std::vector<real_t> X;
    for (int k = 0; k < 2; ++k)
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 3; ++i) X.insert(X.end(), {real_t(i), real_t(j), real_t(k)});
    const auto id = [](const int i, const int j, const int k) { return (idx_t)(i + 3 * j + 6 * k); };
    auto       el = sfem::create_host_buffer<idx_t>(8, 2);
    for (int e = 0; e < 2; ++e) {
        const idx_t v[8] = {id(e, 0, 0), id(e + 1, 0, 0), id(e + 1, 1, 0), id(e, 1, 0), id(e, 0, 1), id(e + 1, 0, 1), id(e + 1, 1, 1), id(e, 1, 1)};
        for (int k = 0; k < 8; ++k) el->data()[k][e] = v[k];
    }
    std::vector<real_t> u(X.size(), 0);
    ptrdiff_t           inv = -1;
    SFEM_TEST_ASSERT(std::abs(al_min_det_jacobian_hex8(2, el->data(), X.data(), u.data(), &inv) - 1) < sfem::test::tol(1e-14, 5e-6) && inv == 0);

    // Shear: x += 0.5 z everywhere, det F = 1
    for (size_t a = 0; a < X.size() / 3; ++a) u[3 * a] = 0.5 * X[3 * a + 2];
    SFEM_TEST_ASSERT(std::abs(al_min_det_jacobian_hex8(2, el->data(), X.data(), u.data(), &inv) - 1) < sfem::test::tol(1e-14, 5e-6) && inv == 0);

    // The second cube's top corner (2, 1, 1) pushed below its bottom face: that element inverts at the corner
    std::fill(u.begin(), u.end(), 0);
    u[3 * id(2, 1, 1) + 2] = -1.5;
    const real_t m         = al_min_det_jacobian_hex8(2, el->data(), X.data(), u.data(), &inv);
    SFEM_TEST_ASSERT(m < 0 && inv == 1);
    return SFEM_TEST_SUCCESS;
}

// A unit cube with corner 4 lifted to z = 8 and corner 2 pulled to y = 8: det J >= 1 at the corners and 4.5 at the
// centre, but -2.236 at the Gauss points q = 6, 7 where the material is evaluated. The element check finds it inverted.
int test_hex8_inverted_at_gauss_points() {
    std::vector<real_t> X = {0, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1};
    auto                el = sfem::create_host_buffer<idx_t>(8, 1);
    for (int k = 0; k < 8; ++k) el->data()[k][0] = k;
    std::vector<real_t> u(X.size(), 0);
    u[3 * 4 + 2] = 7;
    u[3 * 2 + 1] = 7;

    real_t x[8][3];
    for (int k = 0; k < 8; ++k)
        for (int d = 0; d < 3; ++d) x[k][d] = X[3 * k + d] + u[3 * k + d];
    for (int at = 0; at < 9; ++at) SFEM_TEST_ASSERT(al_hex8_det_jacobian(x, at) >= 1 - sfem::test::tol(1e-12, 5e-6));

    // Against det J of the trilinear map at (g[qx], g[qy], g[qz]), g = 1/2 -+ 1/(2 sqrt 3), computed independently
    const real_t expected[8] = {11.23575314054563, 11.235753140545635, 10 / real_t(3), 17 / real_t(3),
                                17 / real_t(3),    10 / real_t(3),      -2.2357531405456337, -2.2357531405456337};
    real_t       gq[8];
    al_hex8_det_jacobian_gauss(x, gq);
    for (int q = 0; q < 8; ++q) SFEM_TEST_ASSERT(std::abs(gq[q] - expected[q]) < sfem::test::tol(1e-12, 5e-6));

    ptrdiff_t    inv = -1;
    const real_t m   = al_min_det_jacobian_hex8(1, el->data(), X.data(), u.data(), &inv);
    SFEM_TEST_ASSERT(std::abs(m - expected[6]) < sfem::test::tol(1e-12, 5e-6) && inv == 1);
    return SFEM_TEST_SUCCESS;
}

namespace {

    // A thin TET4 sheet, its edges y = -1/2 and y = +1/2 turned about y in opposite senses: it folds
    // onto itself from a total twist of about 3 rad.
    const char *const TWIST = R"(
material: {type: NeoHookeanKelvinVoigt, mu: 38461.53846153846, lmbda: 57692.30769230769, eta_s: 1, eta_b: 1.6666666666666667}
constraints:
  - {type: rotation, sideset: pos, axis: y, center: [0, 0, 0], angle: -2.2, hold_axial: true, profile: {type: linear_ramp, start_time: 0, end_time: 0.6}}
  - {type: rotation, sideset: neg, axis: y, center: [0, 0, 0], angle: 2.2, hold_axial: true, profile: {type: linear_ramp, start_time: 0, end_time: 0.6}}
regime: dynamic
dynamics: {scheme: bdf2, max_order: 1, density: 20}
time: {dt: 0.02, t_end: 0.72, grow_after: 8, max_cutbacks: 4, predictor: constraint_blend}
contact:
  backend: al_self
  al_self: {delta: 4e-3, tol: 1e-3, linear: {type: cholmod}}
output:
  probes: [{type: contact}]
)";

    std::string write_sheet(const std::string &dir, const bool hex = false) {
        auto m = hex ? smesh::Mesh::create_hex8_cube(sfem::Communicator::self(), 1, 10, 10, -0.008, -0.5, -0.5, 0.008, 0.5, 0.5)
                     : smesh::Mesh::create_tet4_cube(sfem::Communicator::self(), 1, 10, 10, -0.008, -0.5, -0.5, 0.008, 0.5, 0.5);
        const std::string path = dir + (hex ? "/hex_sheet" : "/sheet");
        if (!m || m->write(smesh::Path(path)) != SFEM_SUCCESS) return "";
        return path;
    }

    std::unique_ptr<sfem::Playground> assemble_twist(const std::string &mesh, std::vector<std::string> overrides) {
        overrides.insert(overrides.begin(),
                         "mesh={path: " + mesh +
                                 ", sidesets: [{name: neg, plane: {axis: y, at: min}}, {name: pos, plane: {axis: y, at: max}}]}");
        // The gradient's rounding in float32 is 1e-2, 3e-5 of the first one.
        if (sizeof(real_t) == 4) overrides.insert(overrides.begin(), "contact.al_self.tol=5e-2");
        auto config = sfem::ElasticityCase::parse(TWIST, "", overrides);
        if (!config) return nullptr;
        return sfem::Playground::create(sfem::Communicator::world(), *config);
    }

}  // namespace

// The sheet folds onto itself: pairs appear, every step converges, and no committed step has a
// surface crossing or an inverted element (check_intersections, on by default, fails the step).
int test_twisting_sheet_folds_without_crossing() {
    const auto dir  = temp_dir("sfem_al_self_");
    const auto mesh = write_sheet(dir);
    SFEM_TEST_ASSERT(!mesh.empty());
    const std::string csv = dir + "/history.csv";
    auto              pg  = assemble_twist(mesh, {"output.history_csv=" + csv, "output.probes=[{type: contact}, {type: memory}]"});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    auto rows = sfem::test::read_history(csv);
    // The memory probe sees the solver's system, vectors and pairs
    SFEM_TEST_ASSERT(!rows.empty());
    SFEM_TEST_ASSERT(rows.back()["bytes_tangent_values"] > 0 && rows.back()["bytes_tangent_structure"] > 0);
    SFEM_TEST_ASSERT(rows.back()["bytes_step"] > 0 && rows.back()["bytes_contact"] > 0);

    double max_pairs  = 0, max_active = 0, crossings = 0, inverted = 0, dmin = 1;
    int    steps = 0;
    for (auto &row : rows) {
        if (row["step"] < 1) continue;
        SFEM_TEST_ASSERT(row["status"] >= 0);
        steps++;
        max_pairs  = std::max(max_pairs, row["al_pairs"]);
        max_active = std::max(max_active, row["al_active"]);
        crossings += row["al_crossings"];
        inverted += row["al_inverted"];
        if (row["al_pairs"] > 0) dmin = std::min(dmin, row["al_min_distance"]);
    }
    printf("  %d steps, up to %g pairs (%g active), smallest distance %g\n", steps, max_pairs, max_active, dmin);
    SFEM_TEST_ASSERT(steps >= 36);
    SFEM_TEST_ASSERT(max_active > 0);
    SFEM_TEST_ASSERT(crossings == 0 && inverted == 0);
    SFEM_TEST_ASSERT(dmin > 0);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// The same sheet in other units: moduli, density and tolerance times 2^-40 (2^-20 in float32) change no digit but the
// exponents, so the steps and their Newton iterations stay the same. Twisted to 3 rad, for line searches that end by what
// is rounding of the energy. On one thread: the sums' order is then the same too.
int test_twisting_sheet_in_other_units() {
#ifdef _OPENMP
    const int threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    const auto dir  = temp_dir("sfem_al_self_units_");
    const auto mesh = write_sheet(dir);
    SFEM_TEST_ASSERT(!mesh.empty());
    std::vector<double> newton[2];
    for (int scaled = 0; scaled < 2; ++scaled) {
        const double      f     = scaled ? std::ldexp(1.0, sizeof(real_t) == 4 ? -20 : -40) : 1;
        const std::string csv   = dir + "/history.csv";
        const auto        twist = [](const std::string &side, const int angle) {
            return "{type: rotation, sideset: " + side + ", axis: y, center: [0, 0, 0], angle: " + std::to_string(angle) +
                   ", hold_axial: true, profile: {type: linear_ramp, start_time: 0, end_time: 0.6}}";
        };
        const auto in = [&](const char *const key, const double value) {
            char text[128];
            std::snprintf(text, sizeof(text), "%s=%.17g", key, value * f);
            return std::string(text);
        };
        auto pg = assemble_twist(mesh,
                                 {in("material.mu", 38461.53846153846),
                                  in("material.lmbda", 57692.30769230769),
                                  in("material.eta_s", 1),
                                  in("material.eta_b", 1.6666666666666667),
                                  in("dynamics.density", 20),
                                  in("contact.al_self.tol", sizeof(real_t) == 4 ? 5e-2 : 1e-3),
                                  "time.dt=0.04",
                                  "constraints=[" + twist("pos", -3) + ", " + twist("neg", 3) + "]",
                                  "output.history_csv=" + csv});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        double sum = 0;
        for (auto &row : sfem::test::read_history(csv)) {
            newton[scaled].push_back(row["newton"]);
            sum += row["newton"];
        }
        printf("  times %g: %zu rows, %g Newton iterations\n", f, newton[scaled].size(), sum);
    }
#ifdef _OPENMP
    omp_set_num_threads(threads);
#endif
    SFEM_TEST_ASSERT(newton[0] == newton[1]);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// The HEX8 sheet folds the same way: vertex-quad and edge-edge pairs on its quad skin, every step
// converges, no edge crosses a bilinear face and no element inverts (at its corners and centre). One
// layer of trilinear hexes is stiffer in bending than the tets (it locks), so it is twisted further
// (3.2 rad at each end, not 2.2) to fold onto itself. Not further: past about 3.4 rad it buckles, and
// whether the step where it does is cut back once or fails depends on the bits of the material gradient,
// which the generated operators sum with atomics, a different order each call.
int test_hex8_sheet_folds_without_crossing() {
    const auto dir  = temp_dir("sfem_al_self_hex8_");
    const auto mesh = write_sheet(dir, true);
    SFEM_TEST_ASSERT(!mesh.empty());
    const std::string csv = dir + "/history.csv";
    const std::string twist =
            "constraints=["
            "{type: rotation, sideset: pos, axis: y, center: [0, 0, 0], angle: -3.2, hold_axial: true, profile: {type: linear_ramp, start_time: 0, end_time: 0.6}}, "
            "{type: rotation, sideset: neg, axis: y, center: [0, 0, 0], angle: 3.2, hold_axial: true, profile: {type: linear_ramp, start_time: 0, end_time: 0.6}}]";
    std::vector<std::string> overrides{"output.history_csv=" + csv, twist};
    // In float32 its rounding alone makes this sheet buckle: a more viscous one, which does not.
    if (sizeof(real_t) == 4) overrides.insert(overrides.end(), {"material.eta_s=1000", "material.eta_b=1667"});
    auto pg = assemble_twist(mesh, overrides);
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    auto   rows      = sfem::test::read_history(csv);
    double max_pairs = 0, max_active = 0, crossings = 0, inverted = 0, dmin = 1;
    int    steps = 0;
    for (auto &row : rows) {
        if (row["step"] < 1) continue;
        SFEM_TEST_ASSERT(row["status"] >= 0);
        steps++;
        max_pairs  = std::max(max_pairs, row["al_pairs"]);
        max_active = std::max(max_active, row["al_active"]);
        crossings += row["al_crossings"];
        inverted += row["al_inverted"];
        if (row["al_pairs"] > 0) dmin = std::min(dmin, row["al_min_distance"]);
    }
    printf("  %d steps, up to %g pairs (%g active), smallest distance %g\n", steps, max_pairs, max_active, dmin);
    SFEM_TEST_ASSERT(steps >= 36);
    SFEM_TEST_ASSERT(max_active > 0);
    SFEM_TEST_ASSERT(crossings == 0 && inverted == 0);
    SFEM_TEST_ASSERT(dmin > 0);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

namespace {

    // Two HEX8 blocks of 2 x 2 x 2 elements in one mesh block, the upper one shifted by a quarter in x and
    // y and `gap` above the lower one, and its initial velocity -v along z (components v0, v1, v2 in dir)
    std::string write_two_blocks(const std::string &dir, const geom_t gap, const double v) {
        auto lo = smesh::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 2, 0, 0, 0, 1, 1, 0.5);
        auto hi = smesh::Mesh::create_hex8_cube(sfem::Communicator::self(), 2, 2, 2, 0.25, 0.25, 0.5 + gap, 1.25, 1.25, 1 + gap);
        if (!lo || !hi) return "";
        const ptrdiff_t nn = lo->n_nodes(), ne = lo->n_elements();
        auto            points   = sfem::create_host_buffer<geom_t>(3, 2 * nn);
        auto            elements = sfem::create_host_buffer<idx_t>(8, 2 * ne);
        for (int d = 0; d < 3; ++d)
            for (ptrdiff_t i = 0; i < nn; ++i) {
                points->data()[d][i]      = lo->points()->data()[d][i];
                points->data()[d][nn + i] = hi->points()->data()[d][i];
            }
        for (int k = 0; k < 8; ++k)
            for (ptrdiff_t e = 0; e < ne; ++e) {
                elements->data()[k][e]      = lo->elements(0)->data()[k][e];
                elements->data()[k][ne + e] = hi->elements(0)->data()[k][e] + (idx_t)nn;
            }
        auto              m    = std::make_shared<smesh::Mesh>(sfem::Communicator::self(), smesh::HEX8, elements, points);
        const std::string path = dir + "/two_blocks";
        if (m->write(smesh::Path(path)) != SFEM_SUCCESS) return "";
        for (int d = 0; d < 3; ++d) {
            std::ofstream file(dir + "/v" + std::to_string(d) + ".float64", std::ios::binary);
            for (ptrdiff_t i = 0; i < 2 * nn; ++i) {
                const double vi = d == 2 && i >= nn ? -v : 0;
                file.write(reinterpret_cast<const char *>(&vi), sizeof(vi));
            }
        }
        return path;
    }

}  // namespace

// Quad faces that start within the face-face witness distance (ccd_witness delta) and move into each
// other: the upper block falls onto the fixed lower one. The witness is relative to the start distance
// (sccd reports when the gap halves, not 0), so the path advances, the faces become pairs, every step
// converges without a cut-back and nothing crosses.
int test_faces_starting_within_the_witness_do_not_stall() {
    const auto   dir  = temp_dir("sfem_al_self_close_faces_");
    const real_t gap  = 1.5e-3;  // below 0.5 delta
    const auto   mesh = write_two_blocks(dir, gap, 0.225);  // 3 gap a step
    SFEM_TEST_ASSERT(!mesh.empty());
    const std::string csv  = dir + "/history.csv";
    const std::string yaml = R"(
material: {type: NeoHookeanKelvinVoigt, mu: 38461.53846153846, lmbda: 57692.30769230769, eta_s: 1, eta_b: 1.6666666666666667}
dirichlet_conditions:
  - {type: sideset, format: name, name: bottom, component: [0, 1, 2], value: [0, 0, 0]}
regime: dynamic
dynamics: {scheme: bdf2, max_order: 1, density: 20}
time: {dt: 0.02, t_end: 0.06}
contact:
  backend: al_self
  al_self: {delta: 4e-3, tol: 1e-3, linear: {type: cholmod}}
output:
  probes: [{type: contact}]
)";
    auto config = sfem::ElasticityCase::parse(yaml,
                                              "",
                                              {sizeof(real_t) == 4 ? "contact.al_self.tol=5e-2" : "contact.al_self.tol=1e-3",
                                               "mesh={path: " + mesh +
                                                       ", sidesets: [{name: bottom, plane: {axis: z, at: min}}]}",
                                               "initial_conditions={velocity: {components: [" + dir + "/v0.float64, " + dir + "/v1.float64, " + dir +
                                                       "/v2.float64]}}",
                                               "output.history_csv=" + csv});
    SFEM_TEST_ASSERT(config != nullptr);
    auto pg = sfem::Playground::create(sfem::Communicator::world(), *config);
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);

    double max_pairs = 0, max_outer = 0, crossings = 0, dmin = 1;
    int    steps = 0;
    for (auto &row : sfem::test::read_history(csv)) {
        if (row["step"] < 1) continue;
        SFEM_TEST_ASSERT(row["status"] >= 0 && row["attempts"] == 1);
        steps++;
        max_pairs = std::max(max_pairs, row["al_pairs"]);
        max_outer = std::max(max_outer, row["al_outer"]);
        crossings += row["al_crossings"] + row["al_inverted"];
        if (row["al_pairs"] > 0) dmin = std::min(dmin, row["al_min_distance"]);
    }
    printf("  %d steps, up to %g pairs, %g outer iterations, smallest distance %g\n", steps, max_pairs, max_outer, dmin);
    SFEM_TEST_ASSERT(steps == 3);
    SFEM_TEST_ASSERT(max_pairs > 0 && max_outer < ALSelfContactOptions().max_outer);
    SFEM_TEST_ASSERT(crossings == 0 && dmin > 0);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// Without a projected tangent a step whose tangent has no Cholesky factor fails and is halved.
// It used to end the process.
int test_material_without_projection_cuts_the_step() {
    const auto dir  = temp_dir("sfem_al_self_unprojected_");
    const auto mesh = write_sheet(dir);
    SFEM_TEST_ASSERT(!mesh.empty());
    const std::string csv = dir + "/history.csv";
    OpFactory::register_op("Unprojected", sfem::test::Unprojected::create);
    auto pg = assemble_twist(mesh, {"material={type: Unprojected, mu: 38461.5, lmbda: 57692.3}", "output.history_csv=" + csv});
    SFEM_TEST_ASSERT(pg != nullptr);
    const int run  = pg->run();
    double    cuts = 0, steps = 0;
    for (auto &row : sfem::test::read_history(csv)) cuts += row["step"] > 0 ? row["attempts"] - 1 : 0, steps = row["step"];
    printf("  run %d, %g steps, %g cut-backs\n", run, steps, cuts);
    SFEM_TEST_ASSERT(steps >= 29 && (cuts > 0 || run != SFEM_SUCCESS));
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// The report counts the CG solves that max_it stopped.
int test_capped_linear_solves_are_reported() {
    const auto dir  = temp_dir("sfem_al_self_capped_");
    const auto mesh = write_sheet(dir);
    SFEM_TEST_ASSERT(!mesh.empty());
    for (const bool fused : {false, true}) {
        const std::string csv = dir + (fused ? "/fused.csv" : "/history.csv");
        const std::string cg  = std::string("contact.al_self.linear={type: cg, max_it: 5, fused: ") + (fused ? "true}" : "false}");
        auto              pg  = assemble_twist(mesh, {cg, "time.t_end=0.04", "output.history_csv=" + csv});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        double capped = 0;
        for (auto &row : sfem::test::read_history(csv)) capped += row["capped"];
        printf("  fused %d: %g capped solves\n", fused, capped);
        SFEM_TEST_ASSERT(capped > 0);
    }
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A follower pressure on the sheet: it adds nothing to the block diagonal, which the material gives.
int test_follower_pressure_on_the_sheet() {
    const auto dir  = temp_dir("sfem_al_self_pressure_");
    const auto mesh = write_sheet(dir);
    SFEM_TEST_ASSERT(!mesh.empty());
    for (const std::string linear : {"cholmod", "cg"}) {
        const std::string csv = dir + "/" + linear + ".csv";
        auto              pg  = assemble_twist(mesh,
                                 {"loads={neumann: [{type: pressure, format: name, name: top, value: 5}]}",
                                  "mesh.sidesets=[{name: neg, plane: {axis: y, at: min}}, {name: pos, plane: {axis: y, at: max}}, "
                                                "{name: top, plane: {axis: x, at: max}}]",
                                  "contact.al_self.linear={type: " + linear + "}",
                                  "time.t_end=0.04",
                                  "output.history_csv=" + csv});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        SFEM_TEST_ASSERT(sfem::test::read_history(csv).size() >= 2);
    }
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// Every impact as a new pair (new_pairs all, not each vertex's earliest) folds the sheet without crossing too.
int test_all_new_pairs_fold_without_crossing() {
    const auto dir  = temp_dir("sfem_al_self_all_pairs_");
    const auto mesh = write_sheet(dir);
    SFEM_TEST_ASSERT(!mesh.empty());
    const std::string csv = dir + "/history.csv";
    auto              pg  = assemble_twist(mesh, {"contact.al_self.new_pairs=all", "output.history_csv=" + csv});
    SFEM_TEST_ASSERT(pg != nullptr);
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    double max_pairs = 0, max_active = 0, crossings = 0, newton = 0;
    for (auto &row : sfem::test::read_history(csv)) {
        if (row["step"] < 1) continue;
        max_pairs  = std::max(max_pairs, row["al_pairs"]);
        max_active = std::max(max_active, row["al_active"]);
        crossings += row["al_crossings"] + row["al_inverted"];
        newton += row["al_newton"];
    }
    printf("  up to %g pairs (%g active), %g Newton iterations\n", max_pairs, max_active, newton);
    SFEM_TEST_ASSERT(max_active > 0 && crossings == 0);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A restart from a checkpoint taken in contact (the pairs and their multipliers carried) goes on as
// the straight run, to the bit.
int test_restart_in_contact_matches_straight_run() {
    OneThread  one;
    const auto dir  = temp_dir("sfem_al_self_restart_");
    const auto mesh = write_sheet(dir);
    SFEM_TEST_ASSERT(!mesh.empty());

    auto straight = assemble_twist(mesh, {});
    SFEM_TEST_ASSERT(straight != nullptr);
    SFEM_TEST_ASSERT(straight->run() == SFEM_SUCCESS);

    const std::string csv   = dir + "/first.csv";
    const std::string probes = "output.probes=[{type: contact}, {type: timing}]";
    auto              first  = assemble_twist(mesh, {"time.t_end=0.6", "output.history_csv=" + csv, probes});
    SFEM_TEST_ASSERT(first != nullptr);
    SFEM_TEST_ASSERT(first->run() == SFEM_SUCCESS);
    auto rows = sfem::test::read_history(csv);
    printf("  checkpoint at step %g with %g pairs, %g active\n", rows.back()["step"], rows.back()["al_pairs"], rows.back()["al_active"]);
    SFEM_TEST_ASSERT(rows.back()["al_active"] > 0);
    SFEM_TEST_ASSERT(first->write_checkpoint(smesh::Path(dir + "/state")) == SFEM_SUCCESS);

    // The restarted run appends to its parent's history
    const std::string csv2 = dir + "/second.csv";
    std::filesystem::copy_file(csv, csv2);
    auto second = assemble_twist(mesh, {"restart=" + dir + "/state", "output.history_csv=" + csv2, probes});
    SFEM_TEST_ASSERT(second != nullptr);
    SFEM_TEST_ASSERT(second->run() == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(second->stepper().step() == straight->stepper().step());

    // The timing probe: 0 at step 0 and on the first row after the restart (its interval holds
    // the setup), the solve's seconds on every other row
    const double at   = rows.back()["step"];
    auto         all  = sfem::test::read_history(csv2);
    int          seen = 0;
    for (auto &row : all) {
        const bool first_row = row["step"] == 0 || row["step"] == at + 1;
        SFEM_TEST_ASSERT(first_row ? row["seconds"] == 0 : row["seconds"] > 0);
        seen += row["step"] > at + 1;
    }
    SFEM_TEST_ASSERT(seen > 0);

    const ptrdiff_t n    = straight->function()->space()->n_dofs();
    const real_t   *a    = straight->solution()->data();
    const real_t   *b    = second->solution()->data();
    real_t          diff = 0, scale = 0;
    for (ptrdiff_t i = 0; i < n; ++i) {
        diff  = std::max(diff, std::abs(a[i] - b[i]));
        scale = std::max(scale, std::abs(a[i]));
    }
    printf("  max |restarted - straight| %g of max |x| %g\n", (double)diff, (double)scale);
    SFEM_TEST_ASSERT(scale > 0 && diff == 0);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A start that inverts an element (a predictor's, right after an impact) is not solved from: the
// solve reports it, and the step is solved again from the last state with the step's prescribed
// values, as with time.predictor last.
int test_inverting_start_retries_from_the_last_state() {
    OneThread  one;
    const auto dir  = temp_dir("sfem_al_self_invert_");
    const auto mesh = write_sheet(dir);
    SFEM_TEST_ASSERT(!mesh.empty());

    auto last = assemble_twist(mesh, {"time.t_end=0.1", "time.predictor=last"});
    SFEM_TEST_ASSERT(last != nullptr);
    SFEM_TEST_ASSERT(last->run() == SFEM_SUCCESS);

    auto pg = assemble_twist(mesh, {"time.t_end=0.1"});
    SFEM_TEST_ASSERT(pg != nullptr);
    auto            m   = pg->function()->space()->mesh();
    auto            el  = m->elements(0)->data();
    auto            xyz = m->points()->data();
    const ptrdiff_t ne  = m->n_elements();
    // The element nearest the centre (away from the prescribed faces); its first node is reflected
    // through the plane of the other three
    ptrdiff_t e = 0;
    real_t    best = INFINITY;
    for (ptrdiff_t k = 0; k < ne; ++k) {
        real_t c[3] = {0, 0, 0};
        for (int a = 0; a < 4; ++a)
            for (int d = 0; d < 3; ++d) c[d] += xyz[d][el[a][k]] / 4;
        const real_t r = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
        if (r < best) best = r, e = k;
    }
    idx_t v[4];
    for (int a = 0; a < 4; ++a) v[a] = el[a][e];
    const ptrdiff_t ndofs    = pg->function()->space()->n_dofs();
    int             inverted = 0;
    pg->stepper().set_predictor([&, v](const StepContext &, const real_t *const x_n, real_t *const x) {
        std::copy(x_n, x_n + ndofs, x);
        real_t q[4][3];
        for (int a = 0; a < 4; ++a)
            for (int d = 0; d < 3; ++d) q[a][d] = xyz[d][v[a]] + x_n[3 * v[a] + d];
        real_t e1[3], e2[3];
        for (int d = 0; d < 3; ++d) e1[d] = q[2][d] - q[1][d], e2[d] = q[3][d] - q[1][d];
        real_t nrm[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]};
        const real_t l = std::sqrt(nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]);
        real_t       s = 0;
        for (int d = 0; d < 3; ++d) s += (q[0][d] - q[1][d]) * nrm[d] / l;
        for (int d = 0; d < 3; ++d) x[3 * v[0] + d] -= 2 * s * nrm[d] / l;
        inverted++;
        return SFEM_SUCCESS;
    });
    SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
    SFEM_TEST_ASSERT(inverted > 0);

    const real_t *a = last->solution()->data();
    const real_t *b = pg->solution()->data();
    std::vector<real_t> held(b, b + ndofs);
    SFEM_TEST_ASSERT(pg->function()->apply_constraints(held.data()) == SFEM_SUCCESS);
    real_t diff = 0, moved = 0, off = 0;
    for (ptrdiff_t i = 0; i < ndofs; ++i) {
        diff  = std::max(diff, std::abs(a[i] - b[i]));
        moved = std::max(moved, std::abs(b[i]));
        off   = std::max(off, std::abs(held[i] - b[i]));
    }
    printf("  %d inverting starts, max |x - x_last| %g, max |x| %g, off the prescribed values %g\n", inverted, (double)diff, (double)moved, (double)off);
    SFEM_TEST_ASSERT(moved > 0 && off == 0 && diff == 0);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// The quantized tangent's CG preconditioned as the double one's, the inertia in its block Jacobi:
// on a soft sheet, where the inertia dominates the diagonal, the f32 store takes the iterations the
// f64 system does.
int test_quantized_cg_preconditions_as_double() {
    const auto dir  = temp_dir("sfem_al_self_qbsr_");
    const auto mesh = write_sheet(dir);
    SFEM_TEST_ASSERT(!mesh.empty());
    const std::string soft = "material={type: NeoHookeanKelvinVoigt, mu: 0.0384615, lmbda: 0.0576923, eta_s: 1e-6, eta_b: 1.6e-6}";
    double            linear[2];
    const char *const storage[2] = {"f64", "qbsr32"};
    for (int k = 0; k < 2; ++k) {
        const std::string csv = dir + "/history_" + storage[k] + ".csv";
        auto pg = assemble_twist(mesh, {soft, std::string("contact.al_self.linear={type: cg, storage: ") + storage[k] + "}", "time.t_end=0.2",
                                        "contact.al_self.tol=1e-6",  // the case's is large for this sheet's forces: in float32 the two cut other steps
                                        "output.history_csv=" + csv});
        SFEM_TEST_ASSERT(pg != nullptr);
        SFEM_TEST_ASSERT(pg->run() == SFEM_SUCCESS);
        linear[k] = 0;
        for (auto &row : sfem::test::read_history(csv)) linear[k] += row["linear"];
    }
    printf("  CG iterations: f64 %g, qbsr32 %g\n", linear[0], linear[1]);
    SFEM_TEST_ASSERT(linear[0] > 0 && linear[1] <= 1.2 * linear[0]);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

// A pair whose weight decayed below 0.01 leaves the active set, unless the CCD finds it colliding again: then it
// stays with weight 1 and its multiplier. Both pairs decayed, the vertex-face one among the impacts.
int test_pair_colliding_again_stays_in_the_active_set() {
    TwoPairs   t;
    const auto old = t.pairs->clone();
    SFEM_TEST_ASSERT(old->size == 2 && old->kind->data()[0] == ALPairs::VERTEX_FACE);
    for (int i = 0; i < 2; ++i) old->gamma->data()[i] = real_t(0.005), old->lambda->data()[i] = real_t(0.5);

    const int           kind   = ALPairs::VERTEX_FACE;
    const idx_t         first  = old->first->data()[0], second = old->second->data()[0];
    const real_t        toi    = 0.5;
    const ptrdiff_t     n      = (ptrdiff_t)t.X.size() / 3;
    std::vector<real_t> vertex_toi(n);
    ptrdiff_t           added = -1;
    const auto          now   = al_merge_active_set(*old, t.sv, 1, &kind, &first, &second, &toi, false, n, vertex_toi.data(), &added);
    SFEM_TEST_ASSERT(added == 0 && now->size == 1);
    SFEM_TEST_ASSERT(now->kind->data()[0] == kind && now->first->data()[0] == first && now->second->data()[0] == second);
    SFEM_TEST_ASSERT(now->gamma->data()[0] == 1 && now->lambda->data()[0] == real_t(0.5));
    return SFEM_TEST_SUCCESS;
}

// What al_self refuses: Newmark, a consistent mass, and an obstacle.
int test_refuses_what_it_does_not_support() {
    const auto dir  = temp_dir("sfem_al_self_refuse_");
    const auto mesh = write_sheet(dir);
    SFEM_TEST_ASSERT(!mesh.empty());
    SFEM_TEST_ASSERT(assemble_twist(mesh, {"dynamics={scheme: newmark, density: 20}"}) == nullptr);
    SFEM_TEST_ASSERT(assemble_twist(mesh, {"dynamics={scheme: bdf2, density: 20, mass: consistent}"}) == nullptr);
    SFEM_TEST_ASSERT(assemble_twist(mesh, {"contact.al_self={tol: 1e-3}"}) == nullptr);
    SFEM_TEST_ASSERT(assemble_twist(mesh, {"contact.node_sdf={cutoff: 1}"}) == nullptr);
    std::filesystem::remove_all(dir);
    return SFEM_TEST_SUCCESS;
}

int main(int argc, char *argv[]) {
    SFEM_UNIT_TEST_INIT(argc, argv);
    SFEM_RUN_TEST(test_linearisation_is_the_closest_points);
    SFEM_RUN_TEST(test_contact_terms_match_finite_differences);
    SFEM_RUN_TEST(test_multiplier_update_projects);
    SFEM_RUN_TEST(test_blocks_are_made_positive_definite);
    SFEM_RUN_TEST(test_gathered_gradient_is_the_scatter);
    SFEM_RUN_TEST(test_quad_closest_point_matches_sampling);
    SFEM_RUN_TEST(test_patch_closest_points_match_sampling);
    SFEM_RUN_TEST(test_typed_impacts_filter);
    SFEM_RUN_TEST(test_segment_crosses_quad);
    SFEM_RUN_TEST(test_quad_closest_point_is_the_foot_of_the_normal);
    SFEM_RUN_TEST(test_flat_sheet_has_no_crossings);
    SFEM_RUN_TEST(test_hex8_min_det_jacobian);
    SFEM_RUN_TEST(test_hex8_inverted_at_gauss_points);
    SFEM_RUN_TEST(test_twisting_sheet_folds_without_crossing);
    SFEM_RUN_TEST(test_twisting_sheet_in_other_units);
    SFEM_RUN_TEST(test_hex8_sheet_folds_without_crossing);
    SFEM_RUN_TEST(test_faces_starting_within_the_witness_do_not_stall);
    SFEM_RUN_TEST(test_material_without_projection_cuts_the_step);
    SFEM_RUN_TEST(test_capped_linear_solves_are_reported);
    SFEM_RUN_TEST(test_follower_pressure_on_the_sheet);
    SFEM_RUN_TEST(test_all_new_pairs_fold_without_crossing);
    SFEM_RUN_TEST(test_restart_in_contact_matches_straight_run);
    SFEM_RUN_TEST(test_inverting_start_retries_from_the_last_state);
    SFEM_RUN_TEST(test_pair_colliding_again_stays_in_the_active_set);
    SFEM_RUN_TEST(test_quantized_cg_preconditions_as_double);
    SFEM_RUN_TEST(test_refuses_what_it_does_not_support);
    SFEM_UNIT_TEST_FINALIZE();
    return SFEM_UNIT_TEST_ERR();
}
