#include "sfem_ALSelfContact.hpp"

#include "sfem_CholmodSolver.hpp"
#include "sfem_al_kernels.hpp"
#include "sfem_cg.hpp"

#include "integrations/smesh/sccd_smesh_ccd.hpp"
#include "smesh_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace sfem {

    namespace {

        /// Lexicographic order of pair keys (kind, first, second)
        SFEM_INLINE bool al_key_less(const int ka, const idx_t fa, const idx_t sa, const int kb, const idx_t fb, const idx_t sb) {
            if (ka != kb) return ka < kb;
            if (fa != fb) return fa < fb;
            return sa < sb;
        }

        real_t al_max_abs(const ptrdiff_t n, const real_t* const SFEM_RESTRICT x) {
            real_t m = 0;
            for (ptrdiff_t i = 0; i < n; ++i) m = std::max(m, std::abs(x[i]));
            return m;
        }

        real_t al_dot(const ptrdiff_t n, const real_t* const SFEM_RESTRICT a, const real_t* const SFEM_RESTRICT b) {
            real_t s = 0;
            for (ptrdiff_t i = 0; i < n; ++i) s += a[i] * b[i];
            return s;
        }

        /// The pairs of the active set linearised at the penetration-free x (proto9.Lin): per pair 4 body nodes
        /// with weights w (closest-point combination), normal and tangent frame, c0 = d(x) - delta, and the
        /// multipliers in that frame.
        class ALLinearisation {
        public:
            ptrdiff_t             size{0};
            SharedBuffer<idx_t*>  nodes;     // 4 x size
            SharedBuffer<real_t*> w;         // 4 x size
            SharedBuffer<real_t*> frame;     // 9 x size: normal, t1, t2
            SharedBuffer<real_t>  c0;        // size
            SharedBuffer<real_t>  lambda;    // size
            SharedBuffer<real_t*> lambda_t;  // 2 x size
            SharedBuffer<real_t>  gamma;     // size
            real_t                friction{0};
            const real_t*         x{nullptr};
            const real_t*         xn{nullptr};

            explicit ALLinearisation(const ptrdiff_t n) : size(n) {
                const ptrdiff_t cap = std::max<ptrdiff_t>(n, 1);
                nodes               = create_host_buffer<idx_t>(4, cap);
                w                   = create_host_buffer<real_t>(4, cap);
                frame               = create_host_buffer<real_t>(9, cap);
                c0                  = create_host_buffer<real_t>(cap);
                lambda              = create_host_buffer<real_t>(cap);
                lambda_t            = create_host_buffer<real_t>(2, cap);
                gamma               = create_host_buffer<real_t>(cap);
            }

            /// Gap c and slip (s1, s2) of pair i at xh
            void gap_and_slip(const ptrdiff_t                   i,
                              const real_t* const SFEM_RESTRICT xh,
                              real_t* const                     c,
                              real_t* const                     s1,
                              real_t* const                     s2) const {
                const idx_t* const* const  nd = nodes->data();
                const real_t* const* const ww = w->data();
                const real_t* const* const fr = frame->data();

                real_t dc[3] = {0, 0, 0}, ds[3] = {0, 0, 0};
                for (int j = 0; j < 4; ++j) {
                    const idx_t  v  = nd[j][i];
                    const real_t wj = ww[j][i];
                    for (int d = 0; d < 3; ++d) {
                        dc[d] += wj * (xh[3 * v + d] - x[3 * v + d]);
                        ds[d] += wj * (xh[3 * v + d] - xn[3 * v + d]);
                    }
                }

                *c  = c0->data()[i] + fr[0][i] * dc[0] + fr[1][i] * dc[1] + fr[2][i] * dc[2];
                *s1 = fr[3][i] * ds[0] + fr[4][i] * ds[1] + fr[5][i] * ds[2];
                *s2 = fr[6][i] * ds[0] + fr[7][i] * ds[1] + fr[8][i] * ds[2];
            }

            /// Normal and friction terms of the Lagrangian, multipliers fixed
            real_t energy(const real_t* const SFEM_RESTRICT xh, const real_t mu) const {
                const real_t* const        lam = lambda->data();
                const real_t* const* const lt  = lambda_t->data();
                const real_t* const        gam = gamma->data();

                real_t e = 0;
                for (ptrdiff_t i = 0; i < size; ++i) {
                    real_t c, s1, s2;
                    gap_and_slip(i, xh, &c, &s1, &s2);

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

            /// g += gradient; M3 (9 x size, if not null): the 3 x 3 kernel of each pair's Hessian, block (j, k) =
            /// w_j w_k M3. all_pairs: the normal term on every pair (the paper's damping while the path lags),
            /// else only where lambda - mu c > 0.
            void gradient_and_kernels(const real_t* const SFEM_RESTRICT xh,
                                      const real_t                      mu,
                                      const bool                        all_pairs,
                                      real_t* const SFEM_RESTRICT       g,
                                      real_t* const SFEM_RESTRICT       M3) const {
                const idx_t* const* const  nd  = nodes->data();
                const real_t* const* const ww  = w->data();
                const real_t* const* const fr  = frame->data();
                const real_t* const        lam = lambda->data();
                const real_t* const* const lt  = lambda_t->data();
                const real_t* const        gam = gamma->data();

                for (ptrdiff_t i = 0; i < size; ++i) {
                    real_t c, s1, s2;
                    gap_and_slip(i, xh, &c, &s1, &s2);

                    const real_t pn = std::max(lam[i] - mu * c, real_t(0));
                    const real_t R  = friction * lam[i];
                    const real_t z1 = lt[0][i] - mu * s1, z2 = lt[1][i] - mu * s2;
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
                    for (int j = 0; j < 4; ++j) {
                        const idx_t v = nd[j][i];
                        for (int d = 0; d < 3; ++d) g[3 * v + d] += ww[j][i] * gv[d];
                    }

                    if (!M3) continue;

                    const real_t hn  = mu * gam[i] * (all_pairs || pn > 0 ? 1 : 0);
                    const real_t fac = stick ? 1 : R / std::max(nz, real_t(1e-300));

                    real_t Hs[2][2];
                    for (int a = 0; a < 2; ++a) {
                        for (int b = 0; b < 2; ++b) {
                            Hs[a][b] = mu * gam[i] * fac * ((a == b ? 1 : 0) - (stick ? 0 : zh[a] * zh[b]));
                        }
                    }

                    const real_t* const T[2] = {t1, t2};
                    real_t* const       m    = &M3[9 * i];
                    for (int p = 0; p < 3; ++p) {
                        for (int q = 0; q < 3; ++q) {
                            real_t v = hn * n[p] * n[q];
                            for (int a = 0; a < 2; ++a) {
                                for (int b = 0; b < 2; ++b) v += T[a][p] * Hs[a][b] * T[b][q];
                            }
                            m[3 * p + q] = v;
                        }
                    }
                }
            }

            /// Multiplier updates lambda <- <lambda - mu c>_+, lambda_t <- P_B(R)(lambda_t - mu s); the largest
            /// changes (normal, friction) and the active mask
            void update(const real_t* const SFEM_RESTRICT xh,
                        const real_t                      mu,
                        real_t* const                     dn,
                        real_t* const                     dt,
                        int* const SFEM_RESTRICT          active) {
                real_t* const        lam = lambda->data();
                real_t* const* const lt  = lambda_t->data();

                *dn = 0;
                *dt = 0;
                for (ptrdiff_t i = 0; i < size; ++i) {
                    real_t c, s1, s2;
                    gap_and_slip(i, xh, &c, &s1, &s2);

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

            /// Writes the multipliers back to the active set (same order) and updates the weights
            void store(ALPairs& pairs, const int* const SFEM_RESTRICT active, const real_t Gamma) const {
                const real_t* const* const fr = frame->data();
                const real_t* const* const lt = lambda_t->data();
                real_t* const* const       pt = pairs.lambda_t->data();

                for (ptrdiff_t i = 0; i < size; ++i) {
                    for (int d = 0; d < 3; ++d) pt[d][i] = lt[0][i] * fr[3 + d][i] + lt[1][i] * fr[6 + d][i];
                    pairs.gamma->data()[i]  = active[i] ? 1 : pairs.gamma->data()[i] * Gamma;
                    pairs.lambda->data()[i] = lambda->data()[i];
                }
            }
        };

        /// Anderson acceleration (type II, depth m) of a fixed-point map y -> G(y): with f = G(y) - y and the
        /// differences dF, dG of the last m residuals and images, the next iterate is G(y) - dG gamma, gamma =
        /// argmin |f - dF gamma|. The history restarts on a new length and when |f| grows by more than safeguard.
        class ALAnderson {
        public:
            int                  m{0};
            ptrdiff_t            len{-1};
            int                  count{0};
            int                  head{0};
            bool                 have_prev{false};
            real_t               f_norm_prev{0};
            real_t               safeguard{2};
            SharedBuffer<real_t> dF, dG;             // m x len, column-major
            SharedBuffer<real_t> f, f_prev, g_prev;  // len

            explicit ALAnderson(const int depth) : m(std::min(depth, 8)) {}

            void reset() {
                count     = 0;
                head      = 0;
                have_prev = false;
            }

            /// g: G(y) on input, the accelerated iterate on output (if true is returned)
            bool apply(const ptrdiff_t n, const real_t* const SFEM_RESTRICT y, real_t* const SFEM_RESTRICT g) {
                if (m <= 0) return false;

                if (n != len) {
                    const ptrdiff_t cap = std::max<ptrdiff_t>(n, 1);
                    len                 = n;
                    dF                  = create_host_buffer<real_t>(m * cap);
                    dG                  = create_host_buffer<real_t>(m * cap);
                    f                   = create_host_buffer<real_t>(cap);
                    f_prev              = create_host_buffer<real_t>(cap);
                    g_prev              = create_host_buffer<real_t>(cap);
                    reset();
                }

                real_t* const fc = f->data();
                real_t* const fp = f_prev->data();
                real_t* const gp = g_prev->data();

                real_t f_norm = 0;
                for (ptrdiff_t i = 0; i < n; ++i) {
                    fc[i] = g[i] - y[i];
                    f_norm += fc[i] * fc[i];
                }
                f_norm = std::sqrt(f_norm);

                if (have_prev && f_norm > safeguard * f_norm_prev) reset();

                if (have_prev) {
                    real_t* const cf = &dF->data()[head * n];
                    real_t* const cg = &dG->data()[head * n];
                    for (ptrdiff_t i = 0; i < n; ++i) {
                        cf[i] = fc[i] - fp[i];
                        cg[i] = g[i] - gp[i];
                    }
                    head  = (head + 1) % m;
                    count = std::min(count + 1, m);
                }

                std::memcpy(fp, fc, n * sizeof(real_t));
                std::memcpy(gp, g, n * sizeof(real_t));
                f_norm_prev = f_norm;
                have_prev   = true;

                if (count == 0 || f_norm == 0) return false;

                // Normal equations (dF^T dF + reg I) gamma = dF^T f, at most 8 x 8
                real_t              A[8][9];
                const int           q  = std::min(count, 8);
                const real_t* const F  = dF->data();
                real_t              tr = 0;
                for (int a = 0; a < q; ++a) {
                    for (int b = 0; b <= a; ++b) {
                        real_t s = 0;
                        for (ptrdiff_t i = 0; i < n; ++i) s += F[a * n + i] * F[b * n + i];
                        A[a][b] = A[b][a] = s;
                    }
                    real_t s = 0;
                    for (ptrdiff_t i = 0; i < n; ++i) s += F[a * n + i] * fc[i];
                    A[a][q] = s;
                    tr += A[a][a];
                }
                for (int a = 0; a < q; ++a) A[a][a] += 1e-10 * tr / q + 1e-300;

                // Gaussian elimination with partial pivoting
                for (int c = 0; c < q; ++c) {
                    int p = c;
                    for (int r = c + 1; r < q; ++r) {
                        if (std::abs(A[r][c]) > std::abs(A[p][c])) p = r;
                    }
                    for (int k = 0; k <= q; ++k) std::swap(A[c][k], A[p][k]);
                    for (int r = c + 1; r < q; ++r) {
                        const real_t l = A[r][c] / A[c][c];
                        for (int k = c; k <= q; ++k) A[r][k] -= l * A[c][k];
                    }
                }

                real_t gamma[8];
                for (int c = q - 1; c >= 0; --c) {
                    real_t s = A[c][q];
                    for (int k = c + 1; k < q; ++k) s -= A[c][k] * gamma[k];
                    gamma[c] = s / A[c][c];
                    if (!std::isfinite(gamma[c])) {
                        reset();
                        return false;
                    }
                }

                const real_t* const G = dG->data();
                for (int a = 0; a < q; ++a) {
                    for (ptrdiff_t i = 0; i < n; ++i) g[i] -= gamma[a] * G[a * n + i];
                }

                return true;
            }
        };

    }  // namespace

    // ---------------------------------------------------------------------------------------- ALPairs

    std::shared_ptr<ALPairs> ALPairs::create(const ptrdiff_t size) {
        auto            ret = std::make_shared<ALPairs>();
        const ptrdiff_t cap = std::max<ptrdiff_t>(size, 1);
        ret->size           = size;
        ret->kind           = create_host_buffer<int>(cap);
        ret->first          = create_host_buffer<idx_t>(cap);
        ret->second         = create_host_buffer<idx_t>(cap);
        ret->lambda         = create_host_buffer<real_t>(cap);
        ret->lambda_t       = create_host_buffer<real_t>(3, cap);
        ret->gamma          = create_host_buffer<real_t>(cap);
        return ret;
    }

    std::shared_ptr<ALPairs> ALPairs::clone() const {
        auto ret = create(size);
        std::memcpy(ret->kind->data(), kind->data(), size * sizeof(int));
        std::memcpy(ret->first->data(), first->data(), size * sizeof(idx_t));
        std::memcpy(ret->second->data(), second->data(), size * sizeof(idx_t));
        std::memcpy(ret->lambda->data(), lambda->data(), size * sizeof(real_t));
        for (int d = 0; d < 3; ++d) std::memcpy(ret->lambda_t->data()[d], lambda_t->data()[d], size * sizeof(real_t));
        std::memcpy(ret->gamma->data(), gamma->data(), size * sizeof(real_t));
        return ret;
    }

    // ---------------------------------------------------------------------------------------- Impl

    class ALSelfContact::Impl {
    public:
        std::shared_ptr<ALBody> body;
        ALSelfContactParameters params;
        SharedBuffer<idx_t>     fixed_nodes;
        SharedBuffer<int>       is_fixed;  // per body node
        Drive                   drive;
        Guess                   guess;

        // Surface and CCD
        std::shared_ptr<Mesh>              surface;
        SharedBuffer<idx_t>                surface_to_body;  // per surface vertex
        SharedBuffer<idx_t*>               faces;            // 3 x n_faces (surface vertices)
        SharedBuffer<idx_t*>               edges;            // 2 x n_edges (surface vertices)
        std::shared_ptr<sccd::CCD<real_t>> ccd;
        SharedBuffer<real_t*>              p0, p1;      // 3 x n_surface
        SharedBuffer<real_t>               vertex_toi;  // per surface vertex

        real_t h{0};           // median surface edge length (reference)
        real_t newton_cap{0};  // largest exact-tangent Newton step (max norm)
        real_t tol_len{0};
        real_t tol{0};

        std::shared_ptr<ALPairs> pairs;

        // Linear system over all dofs (fixed dofs: identity rows and columns)
        SharedBuffer<count_t>          node_rowptr;
        SharedBuffer<idx_t>            node_colidx;
        SharedBuffer<count_t>          rowptr;
        SharedBuffer<idx_t>            colidx;
        SharedBuffer<real_t>           values;
        SharedBuffer<count_t>          element_map;  // 16 x n_elements: node-level entries
        SharedBuffer<count_t>          pair_map;     // 16 x n_pairs
        SharedBuffer<count_t>          diag_map;     // n_nodes
        std::shared_ptr<CholmodSolver> cholmod;

        // PCG (linear_solver 1): CG on values, 3 x 3 block Jacobi of the projected tangent
        std::shared_ptr<ConjugateGradient<real_t>> cg;
        SharedBuffer<real_t>                       inv_blocks;  // 9 x n_nodes
        long                                       linear_its{0};

        // Work vectors (3 x n_nodes unless stated)
        SharedBuffer<real_t> Ke, Kp;  // 144 x n_elements
        SharedBuffer<real_t> M3;      // 9 x n_pairs
        SharedBuffer<real_t> g, p, rhs, xtrial, diag, xt, xh, xa, d, d_prev;
        SharedBuffer<int>    active;

        ptrdiff_t n_nodes() const { return body->n_nodes(); }
        ptrdiff_t n_dofs() const { return 3 * body->n_nodes(); }

        // ------------------------------------------------------------------------------------ pairs

        /// Body nodes of pair i (surface vertices through surface_to_body)
        void pair_vertices(const int kind, const idx_t first, const idx_t second, idx_t v[4]) const {
            if (kind == ALPairs::VERTEX_FACE) {
                v[0] = first;
                v[1] = faces->data()[0][second];
                v[2] = faces->data()[1][second];
                v[3] = faces->data()[2][second];
            } else {
                v[0] = edges->data()[0][first];
                v[1] = edges->data()[1][first];
                v[2] = edges->data()[0][second];
                v[3] = edges->data()[1][second];
            }
        }

        bool contains(const int kind, const idx_t first, const idx_t second) const {
            const int* const   k  = pairs->kind->data();
            const idx_t* const f  = pairs->first->data();
            const idx_t* const s  = pairs->second->data();
            ptrdiff_t          lo = 0, hi = pairs->size;
            while (lo < hi) {
                const ptrdiff_t mid = (lo + hi) / 2;
                if (al_key_less(k[mid], f[mid], s[mid], kind, first, second)) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }

            return lo < pairs->size && k[lo] == kind && f[lo] == first && s[lo] == second;
        }

        std::shared_ptr<ALLinearisation> linearise(const real_t* const x, const real_t* const xn) const {
            SFEM_TRACE_SCOPE("ALSelfContact::linearise");

            const ptrdiff_t K   = pairs->size;
            auto            lin = std::make_shared<ALLinearisation>(K);
            lin->x              = x;
            lin->xn             = xn;
            lin->friction       = params.friction;

            const idx_t* const map = surface_to_body->data();
            idx_t** const      nd  = lin->nodes->data();
            real_t** const     ww  = lin->w->data();
            real_t** const     fr  = lin->frame->data();

            for (ptrdiff_t i = 0; i < K; ++i) {
                const int   kind   = pairs->kind->data()[i];
                const idx_t first  = pairs->first->data()[i];
                const idx_t second = pairs->second->data()[i];

                idx_t sv[4];
                pair_vertices(kind, first, second, sv);

                idx_t bn[4];
                for (int j = 0; j < 4; ++j) bn[j] = map[sv[j]];

                real_t r[3], wj[4];
                if (kind == ALPairs::VERTEX_FACE) {
                    real_t bc[3];
                    al_point_triangle_barycentric(&x[3 * bn[0]], &x[3 * bn[1]], &x[3 * bn[2]], &x[3 * bn[3]], bc);
                    for (int d = 0; d < 3; ++d) {
                        r[d] = x[3 * bn[0] + d] -
                               (bc[0] * x[3 * bn[1] + d] + bc[1] * x[3 * bn[2] + d] + bc[2] * x[3 * bn[3] + d]);
                    }

                    wj[0] = 1;
                    wj[1] = -bc[0];
                    wj[2] = -bc[1];
                    wj[3] = -bc[2];
                } else {
                    real_t s, t;
                    al_edge_edge_parameters(&x[3 * bn[0]], &x[3 * bn[1]], &x[3 * bn[2]], &x[3 * bn[3]], &s, &t);
                    for (int d = 0; d < 3; ++d) {
                        r[d] = (x[3 * bn[0] + d] + s * (x[3 * bn[1] + d] - x[3 * bn[0] + d])) -
                               (x[3 * bn[2] + d] + t * (x[3 * bn[3] + d] - x[3 * bn[2] + d]));
                    }

                    wj[0] = 1 - s;
                    wj[1] = s;
                    wj[2] = -(1 - t);
                    wj[3] = -t;
                }

                for (int j = 0; j < 4; ++j) {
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

                lin->c0->data()[i]     = dist - params.delta;
                lin->lambda->data()[i] = pairs->lambda->data()[i];
                lin->gamma->data()[i]  = pairs->gamma->data()[i];

                const real_t* const* const pt    = pairs->lambda_t->data();
                const real_t               l3[3] = {pt[0][i], pt[1][i], pt[2][i]};
                lin->lambda_t->data()[0][i]      = al_dot3(t1, l3);
                lin->lambda_t->data()[1][i]      = al_dot3(t2, l3);
            }

            return lin;
        }

        /// Pairs colliding on the straight motion x0 -> x1 (toi < 1), from sccd; vertex-face pairs with the
        /// vertex on the face and edge-edge pairs sharing a vertex are skipped.
        ptrdiff_t impacts(const real_t* const SFEM_RESTRICT x0,
                          const real_t* const SFEM_RESTRICT x1,
                          SharedBuffer<int>&                kind,
                          SharedBuffer<idx_t>&              first,
                          SharedBuffer<idx_t>&              second,
                          SharedBuffer<real_t>&             toi) {
            SFEM_TRACE_SCOPE("ALSelfContact::impacts");

            const ptrdiff_t    ns  = surface->n_nodes();
            const idx_t* const map = surface_to_body->data();
            real_t** const     q0  = p0->data();
            real_t** const     q1  = p1->data();

#pragma omp parallel for
            for (ptrdiff_t i = 0; i < ns; ++i) {
                for (int d = 0; d < 3; ++d) {
                    q0[d][i] = x0[3 * map[i] + d];
                    q1[d][i] = x1[3 * map[i] + d];
                }
            }

            SharedBuffer<idx_t>  v_overlap, f_overlap, e0_overlap, e1_overlap;
            SharedBuffer<real_t> vf_tois, ee_tois;
            ccd->find_impact_times(
                    p0, p1, v_overlap, f_overlap, vf_tois, e0_overlap, e1_overlap, ee_tois, params.ccd_max_depth, params.ccd_tol);

            const ptrdiff_t n_vf = v_overlap ? (ptrdiff_t)v_overlap->size() : 0;
            const ptrdiff_t n_ee = e0_overlap ? (ptrdiff_t)e0_overlap->size() : 0;
            const ptrdiff_t cap  = std::max<ptrdiff_t>(n_vf + n_ee, 1);

            kind   = create_host_buffer<int>(cap);
            first  = create_host_buffer<idx_t>(cap);
            second = create_host_buffer<idx_t>(cap);
            toi    = create_host_buffer<real_t>(cap);

            const idx_t* const* const fv = faces->data();
            const idx_t* const* const ev = edges->data();

            ptrdiff_t n = 0;
            for (ptrdiff_t i = 0; i < n_vf; ++i) {
                const real_t t = vf_tois->data()[i];
                if (!(t < 1)) continue;

                const idx_t v = v_overlap->data()[i];
                const idx_t f = f_overlap->data()[i];
                if (v == fv[0][f] || v == fv[1][f] || v == fv[2][f]) continue;

                kind->data()[n]   = ALPairs::VERTEX_FACE;
                first->data()[n]  = v;
                second->data()[n] = f;
                toi->data()[n]    = t;
                n++;
            }

            for (ptrdiff_t i = 0; i < n_ee; ++i) {
                const real_t t = ee_tois->data()[i];
                if (!(t < 1)) continue;

                const idx_t a = e0_overlap->data()[i];
                const idx_t b = e1_overlap->data()[i];
                if (ev[0][a] == ev[0][b] || ev[0][a] == ev[1][b] || ev[1][a] == ev[0][b] || ev[1][a] == ev[1][b]) continue;

                kind->data()[n]   = ALPairs::EDGE_EDGE;
                first->data()[n]  = std::min(a, b);
                second->data()[n] = std::max(a, b);
                toi->data()[n]    = t;
                n++;
            }

            return n;
        }

        /// Algorithm 3 of the paper: of the new colliding pairs, those that are the earliest impact of one of
        /// their vertices join the active set (pair_selection 1: all of them); then pairs with weight below 0.01
        /// leave it. Returns the added.
        int update_active_set(const ptrdiff_t             n,
                              const SharedBuffer<int>&    kind,
                              const SharedBuffer<idx_t>&  first,
                              const SharedBuffer<idx_t>&  second,
                              const SharedBuffer<real_t>& toi) {
            SFEM_TRACE_SCOPE("ALSelfContact::update_active_set");

            real_t* const vt = vertex_toi->data();
            std::fill(vt, vt + surface->n_nodes(), real_t(1));

            const ptrdiff_t cap   = std::max<ptrdiff_t>(n, 1);
            auto            fresh = create_host_buffer<int>(cap);
            for (ptrdiff_t c = 0; c < n; ++c) {
                fresh->data()[c] = !contains(kind->data()[c], first->data()[c], second->data()[c]);
                if (!fresh->data()[c]) continue;

                idx_t v[4];
                pair_vertices(kind->data()[c], first->data()[c], second->data()[c], v);
                for (int j = 0; j < 4; ++j) vt[v[j]] = std::min(vt[v[j]], toi->data()[c]);
            }

            // The selected new pairs, sorted by key and unique
            auto      taken   = create_host_buffer<idx_t>(cap);
            ptrdiff_t n_taken = 0;
            for (ptrdiff_t c = 0; c < n; ++c) {
                if (!fresh->data()[c]) continue;

                idx_t v[4];
                pair_vertices(kind->data()[c], first->data()[c], second->data()[c], v);
                bool earliest = params.pair_selection == 1;  // 1: every new colliding pair
                for (int j = 0; j < 4; ++j) earliest = earliest || toi->data()[c] <= vt[v[j]];
                if (earliest) taken->data()[n_taken++] = (idx_t)c;
            }

            const int* const   ck = kind->data();
            const idx_t* const cf = first->data();
            const idx_t* const cs = second->data();
            idx_t* const       tk = taken->data();
            std::sort(tk, tk + n_taken, [&](const idx_t a, const idx_t b) {
                return al_key_less(ck[a], cf[a], cs[a], ck[b], cf[b], cs[b]);
            });

            n_taken = std::unique(
                              tk,
                              tk + n_taken,
                              [&](const idx_t a, const idx_t b) { return ck[a] == ck[b] && cf[a] == cf[b] && cs[a] == cs[b]; }) -
                      tk;

            // Merge with the pairs that stay
            const ALPairs& old  = *pairs;
            ptrdiff_t      kept = 0;
            for (ptrdiff_t i = 0; i < old.size; ++i) kept += old.gamma->data()[i] >= real_t(0.01);

            auto      merged = ALPairs::create(kept + n_taken);
            ptrdiff_t i = 0, j = 0, m = 0;
            while (i < old.size || j < n_taken) {
                if (i < old.size && !(old.gamma->data()[i] >= real_t(0.01))) {
                    i++;
                    continue;
                }

                const bool take_old = j >= n_taken || (i < old.size && al_key_less(old.kind->data()[i],
                                                                                   old.first->data()[i],
                                                                                   old.second->data()[i],
                                                                                   ck[tk[j]],
                                                                                   cf[tk[j]],
                                                                                   cs[tk[j]]));
                if (take_old) {
                    merged->kind->data()[m]   = old.kind->data()[i];
                    merged->first->data()[m]  = old.first->data()[i];
                    merged->second->data()[m] = old.second->data()[i];
                    merged->lambda->data()[m] = old.lambda->data()[i];
                    for (int d = 0; d < 3; ++d) merged->lambda_t->data()[d][m] = old.lambda_t->data()[d][i];
                    merged->gamma->data()[m] = old.gamma->data()[i];
                    i++;
                } else {
                    const idx_t c             = tk[j];
                    merged->kind->data()[m]   = ck[c];
                    merged->first->data()[m]  = cf[c];
                    merged->second->data()[m] = cs[c];
                    merged->lambda->data()[m] = 0;
                    for (int d = 0; d < 3; ++d) merged->lambda_t->data()[d][m] = 0;
                    merged->gamma->data()[m] = 1;
                    j++;
                }

                m++;
            }

            pairs = merged;
            return (int)n_taken;
        }

        // ------------------------------------------------------------------------------------ linear system

        count_t find_entry(const idx_t row, const idx_t col) const {
            const count_t* const rp    = node_rowptr->data();
            const idx_t* const   ci    = node_colidx->data();
            const idx_t* const   begin = &ci[rp[row]];
            const idx_t* const   end   = &ci[rp[row + 1]];
            const idx_t* const   it    = std::lower_bound(begin, end, col);
            return (it != end && *it == col) ? (count_t)(it - ci) : -1;
        }

        /// Node graph of the mesh plus the couplings of the pairs of lin (free nodes); a new pattern is ordered
        /// by CHOLMOD, an unchanged one is kept.
        void build_pattern(const ALLinearisation& lin) {
            SFEM_TRACE_SCOPE("ALSelfContact::build_pattern");

            const ptrdiff_t           n     = n_nodes();
            auto                      graph = body->mesh()->node_to_node_graph();
            const count_t* const      brp   = graph->rowptr()->data();
            const idx_t* const        bci   = graph->colidx()->data();
            const int* const          fixed = is_fixed->data();
            const idx_t* const* const ln    = lin.nodes->data();

            // Rows: mesh graph + self + pair couplings, then sorted and unique
            auto           count = create_host_buffer<count_t>(n + 1);
            count_t* const cp    = count->data();
            cp[0]                = 0;
            for (ptrdiff_t a = 0; a < n; ++a) cp[a + 1] = brp[a + 1] - brp[a] + 1;
            for (ptrdiff_t i = 0; i < lin.size; ++i) {
                for (int j = 0; j < 4; ++j) {
                    const idx_t a = ln[j][i];
                    if (fixed[a]) continue;
                    for (int k = 0; k < 4; ++k) cp[a + 1] += !fixed[ln[k][i]];
                }
            }

            for (ptrdiff_t a = 0; a < n; ++a) cp[a + 1] += cp[a];

            auto           cols   = create_host_buffer<idx_t>(std::max<count_t>(cp[n], 1));
            auto           cursor = create_host_buffer<count_t>(n);
            idx_t* const   cc     = cols->data();
            count_t* const cur    = cursor->data();
            for (ptrdiff_t a = 0; a < n; ++a) {
                cur[a] = cp[a];
                for (count_t q = brp[a]; q < brp[a + 1]; ++q) cc[cur[a]++] = bci[q];
                cc[cur[a]++] = (idx_t)a;
            }

            for (ptrdiff_t i = 0; i < lin.size; ++i) {
                for (int j = 0; j < 4; ++j) {
                    const idx_t a = ln[j][i];
                    if (fixed[a]) continue;
                    for (int k = 0; k < 4; ++k) {
                        const idx_t b = ln[k][i];
                        if (!fixed[b]) cc[cur[a]++] = b;
                    }
                }
            }

            auto           new_rowptr = create_host_buffer<count_t>(n + 1);
            count_t* const nrp        = new_rowptr->data();
            nrp[0]                    = 0;
            for (ptrdiff_t a = 0; a < n; ++a) {
                std::sort(&cc[cp[a]], &cc[cp[a + 1]]);
                nrp[a + 1] = nrp[a] + (count_t)(std::unique(&cc[cp[a]], &cc[cp[a + 1]]) - &cc[cp[a]]);
            }

            auto         new_colidx = create_host_buffer<idx_t>(std::max<count_t>(nrp[n], 1));
            idx_t* const nci        = new_colidx->data();
            for (ptrdiff_t a = 0; a < n; ++a) {
                std::copy(&cc[cp[a]], &cc[cp[a]] + (nrp[a + 1] - nrp[a]), &nci[nrp[a]]);
            }

            const bool same = node_rowptr && std::memcmp(node_rowptr->data(), nrp, (n + 1) * sizeof(count_t)) == 0 &&
                              std::memcmp(node_colidx->data(), nci, nrp[n] * sizeof(idx_t)) == 0;

            if (!same) {
                node_rowptr = new_rowptr;
                node_colidx = new_colidx;

                // Scalar CRS (3 x 3 blocks expanded)
                const count_t nnz = nrp[n];
                rowptr            = create_host_buffer<count_t>(3 * n + 1);
                colidx            = create_host_buffer<idx_t>(9 * nnz);
                values            = create_host_buffer<real_t>(9 * nnz);

                count_t* const rp = rowptr->data();
                idx_t* const   ci = colidx->data();
                rp[0]             = 0;
                for (ptrdiff_t a = 0; a < n; ++a) {
                    for (int i = 0; i < 3; ++i) {
                        count_t pos = rp[3 * a + i];
                        for (count_t q = nrp[a]; q < nrp[a + 1]; ++q) {
                            for (int k = 0; k < 3; ++k) ci[pos++] = 3 * nci[q] + k;
                        }
                        rp[3 * a + i + 1] = pos;
                    }
                }

                const ptrdiff_t           ne = body->n_elements();
                const idx_t* const* const ev = body->elements()->data();
                element_map                  = create_host_buffer<count_t>(16 * ne);
                count_t* const em            = element_map->data();
#pragma omp parallel for
                for (ptrdiff_t e = 0; e < ne; ++e) {
                    for (int a = 0; a < 4; ++a) {
                        for (int b = 0; b < 4; ++b) {
                            em[16 * e + 4 * a + b] = find_entry(ev[a][e], ev[b][e]);
                        }
                    }
                }

                diag_map = create_host_buffer<count_t>(n);
                for (ptrdiff_t a = 0; a < n; ++a) diag_map->data()[a] = find_entry((idx_t)a, (idx_t)a);

                if (cholmod) cholmod->analyse(3 * n, rowptr, colidx);
            }

            pair_map          = create_host_buffer<count_t>(16 * std::max<ptrdiff_t>(lin.size, 1));
            count_t* const pm = pair_map->data();
            for (ptrdiff_t i = 0; i < lin.size; ++i) {
                for (int a = 0; a < 4; ++a) {
                    for (int b = 0; b < 4; ++b) {
                        const idx_t na = ln[a][i], nb = ln[b][i];
                        pm[16 * i + 4 * a + b] = (fixed[na] || fixed[nb]) ? -1 : find_entry(na, nb);
                    }
                }
            }
        }

        /// Position of the scalar entry (i, k) of the node-level entry q of row a
        count_t entry(const idx_t a, const count_t q, const int i, const int k) const {
            return rowptr->data()[3 * a + i] + 3 * (q - node_rowptr->data()[a]) + k;
        }

        /// values = M / dt^2 + sum_e K_e + contact, identity on the fixed dofs
        void assemble(const real_t* const SFEM_RESTRICT Kel, const ALLinearisation& lin, const real_t dt) {
            SFEM_TRACE_SCOPE("ALSelfContact::assemble");

            const ptrdiff_t           n     = n_nodes();
            const ptrdiff_t           ne    = body->n_elements();
            const idx_t* const* const ev    = body->elements()->data();
            const real_t* const       mass  = body->lumped_mass()->data();
            const int* const          fixed = is_fixed->data();
            const count_t* const      em    = element_map->data();
            const count_t* const      pm    = pair_map->data();
            const count_t* const      dm    = diag_map->data();
            real_t* const             val   = values->data();
            const real_t* const       m3    = M3->data();

            std::fill(val, val + rowptr->data()[3 * n], real_t(0));

            for (ptrdiff_t a = 0; a < n; ++a) {
                for (int i = 0; i < 3; ++i) {
                    val[entry(a, dm[a], i, i)] = fixed[a] ? 1 : mass[a] / (dt * dt);
                }
            }

            for (ptrdiff_t e = 0; e < ne; ++e) {
                const real_t* const K = &Kel[144 * e];
                for (int a = 0; a < 4; ++a) {
                    const idx_t na = ev[a][e];
                    if (fixed[na]) continue;
                    for (int b = 0; b < 4; ++b) {
                        if (fixed[ev[b][e]]) continue;
                        const count_t q = em[16 * e + 4 * a + b];
                        for (int i = 0; i < 3; ++i) {
                            for (int k = 0; k < 3; ++k) {
                                val[entry(na, q, i, k)] += K[(3 * a + i) * 12 + 3 * b + k];
                            }
                        }
                    }
                }
            }

            const idx_t* const* const  ln = lin.nodes->data();
            const real_t* const* const lw = lin.w->data();
            for (ptrdiff_t p = 0; p < lin.size; ++p) {
                for (int a = 0; a < 4; ++a) {
                    for (int b = 0; b < 4; ++b) {
                        const count_t q = pm[16 * p + 4 * a + b];
                        if (q < 0) continue;
                        const real_t ww = lw[a][p] * lw[b][p];
                        for (int i = 0; i < 3; ++i) {
                            for (int k = 0; k < 3; ++k) {
                                val[entry(ln[a][p], q, i, k)] += ww * m3[9 * p + 3 * i + k];
                            }
                        }
                    }
                }
            }
        }

        /// inv_blocks = inverses of the 3 x 3 diagonal blocks of M / dt^2 + sum_e Kp_e + contact (Kp: the projected
        /// element tangents, so the blocks are positive definite whichever tangent the system uses); identity on the
        /// fixed nodes
        void block_jacobi(const real_t* const SFEM_RESTRICT Kel, const ALLinearisation& lin, const real_t dt) {
            SFEM_TRACE_SCOPE("ALSelfContact::block_jacobi");

            const ptrdiff_t           n     = n_nodes();
            const ptrdiff_t           ne    = body->n_elements();
            const idx_t* const* const ev    = body->elements()->data();
            const real_t* const       mass  = body->lumped_mass()->data();
            const int* const          fixed = is_fixed->data();
            const real_t* const       m3    = M3->data();

            if (!inv_blocks || (ptrdiff_t)inv_blocks->size() != 9 * n) inv_blocks = create_host_buffer<real_t>(9 * n);
            real_t* const B = inv_blocks->data();

#pragma omp parallel for
            for (ptrdiff_t a = 0; a < n; ++a) {
                for (int i = 0; i < 9; ++i) B[9 * a + i] = 0;
                for (int i = 0; i < 3; ++i) B[9 * a + 4 * i] = fixed[a] ? 1 : mass[a] / (dt * dt);
            }

            for (ptrdiff_t e = 0; e < ne; ++e) {
                const real_t* const K = &Kel[144 * e];
                for (int a = 0; a < 4; ++a) {
                    const idx_t na = ev[a][e];
                    if (fixed[na]) continue;
                    for (int i = 0; i < 3; ++i) {
                        for (int k = 0; k < 3; ++k) B[9 * na + 3 * i + k] += K[(3 * a + i) * 12 + 3 * a + k];
                    }
                }
            }

            const idx_t* const* const  ln = lin.nodes->data();
            const real_t* const* const lw = lin.w->data();
            for (ptrdiff_t q = 0; q < lin.size; ++q) {
                for (int a = 0; a < 4; ++a) {
                    const idx_t na = ln[a][q];
                    if (fixed[na]) continue;
                    const real_t ww = lw[a][q] * lw[a][q];
                    for (int i = 0; i < 9; ++i) B[9 * na + i] += ww * m3[9 * q + i];
                }
            }

#pragma omp parallel for
            for (ptrdiff_t a = 0; a < n; ++a) {
                real_t* const b = &B[9 * a];
                const real_t  c00 = b[4] * b[8] - b[5] * b[7], c01 = b[2] * b[7] - b[1] * b[8], c02 = b[1] * b[5] - b[2] * b[4];
                const real_t  c10 = b[5] * b[6] - b[3] * b[8], c11 = b[0] * b[8] - b[2] * b[6], c12 = b[2] * b[3] - b[0] * b[5];
                const real_t  c20 = b[3] * b[7] - b[4] * b[6], c21 = b[1] * b[6] - b[0] * b[7], c22 = b[0] * b[4] - b[1] * b[3];
                const real_t  det = b[0] * c00 + b[1] * c10 + b[2] * c20;
                if (det > 0 && std::isfinite(det)) {
                    const real_t r = 1 / det;
                    b[0] = r * c00, b[1] = r * c01, b[2] = r * c02;
                    b[3] = r * c10, b[4] = r * c11, b[5] = r * c12;
                    b[6] = r * c20, b[7] = r * c21, b[8] = r * c22;
                } else {
                    const real_t d0 = b[0], d1 = b[4], d2 = b[8];
                    for (int i = 0; i < 9; ++i) b[i] = 0;
                    b[0] = d0 > 0 ? 1 / d0 : 1, b[4] = d1 > 0 ? 1 / d1 : 1, b[8] = d2 > 0 ? 1 / d2 : 1;
                }
            }
        }

        /// y = A z on the assembled values
        void multiply(const real_t* const SFEM_RESTRICT z, real_t* const SFEM_RESTRICT y) const {
            const ptrdiff_t      n  = n_dofs();
            const count_t* const rp = rowptr->data();
            const idx_t* const   ci = colidx->data();
            const real_t* const  va = values->data();

#pragma omp parallel for
            for (ptrdiff_t r = 0; r < n; ++r) {
                real_t t = 0;
                for (count_t q = rp[r]; q < rp[r + 1]; ++q) t += va[q] * z[ci[q]];
                y[r] = t;
            }
        }

        void create_pcg() {
            const ptrdiff_t n  = n_dofs();
            auto            op = make_op<real_t>(
                    n, n, [this](const real_t* const z, real_t* const y) { multiply(z, y); }, EXECUTION_SPACE_HOST);
            auto prec = make_op<real_t>(
                    n,
                    n,
                    [this](const real_t* const z, real_t* const y) {
                        const real_t* const B = inv_blocks->data();
#pragma omp parallel for
                        for (ptrdiff_t a = 0; a < n_nodes(); ++a) {
                            const real_t* const b = &B[9 * a];
                            const real_t* const v = &z[3 * a];
                            for (int i = 0; i < 3; ++i) y[3 * a + i] = b[3 * i] * v[0] + b[3 * i + 1] * v[1] + b[3 * i + 2] * v[2];
                        }
                    },
                    EXECUTION_SPACE_HOST);

            cg = create_cg<real_t>(op, EXECUTION_SPACE_HOST);
            cg->set_preconditioner_op(prec);
            cg->set_n_dofs(n);
            cg->set_apply_overwrites_output(true);
            cg->set_verbose(params.verbose > 2);
            cg->check_each = 25;
            cg->set_atol(params.linear_atol);
            cg->set_rtol(params.linear_rtol);
            cg->set_max_it(params.linear_max_it);
            cg->set_stop_on_negative_curvature(true);
        }

        /// Newton direction by PCG from p = 0, stopped at the first direction of non-positive curvature (the iterate
        /// so far, a descent direction). Returns 1, or 2 if it stopped on negative curvature (an indefinite system).
        int pcg_direction() {
            SFEM_TRACE_SCOPE("ALSelfContact::pcg");

            const ptrdiff_t n = n_dofs();
            for (ptrdiff_t i = 0; i < n; ++i) {
                rhs->data()[i] = -g->data()[i];
                p->data()[i]   = 0;
            }

            cg->apply(rhs->data(), p->data());
            linear_its += cg->iterations();
            return cg->negative_curvature() ? 2 : 1;
        }

        /// Newton direction p = -A^-1 g on the assembled values: Cholesky; if that fails and indefinite is
        /// allowed, LDL^T. Returns 0 (failed), 1 (positive definite) or 2 (indefinite). With PCG see pcg_direction.
        int direction(const bool indefinite) {
            if (cg) return pcg_direction();

            int kind = 1;
            if (!cholmod->factorise_cholesky(values->data())) {
                if (!indefinite || !cholmod->factorise_ldlt(values->data())) return 0;
                kind = 2;
            }

            const ptrdiff_t n = n_dofs();
            for (ptrdiff_t i = 0; i < n; ++i) rhs->data()[i] = -g->data()[i];
            cholmod->solve(rhs->data(), p->data());
            return kind;
        }

        /// p^T A p on the assembled values
        real_t curvature() const {
            const ptrdiff_t      n  = n_dofs();
            const count_t* const rp = rowptr->data();
            const idx_t* const   ci = colidx->data();
            const real_t* const  va = values->data();
            const real_t* const  pp = p->data();

            real_t s = 0;
#pragma omp parallel for reduction(+ : s)
            for (ptrdiff_t r = 0; r < n; ++r) {
                real_t t = 0;
                for (count_t q = rp[r]; q < rp[r + 1]; ++q) t += va[q] * pp[ci[q]];
                s += pp[r] * t;
            }

            return s;
        }

        // ------------------------------------------------------------------------------------ Lagrangian

        real_t bulk_value(const real_t* const SFEM_RESTRICT y, const real_t* const SFEM_RESTRICT xn, const real_t dt) const {
            const real_t e = body->value(y, xn, dt);
            if (!std::isfinite(e)) return INFINITY;

            const real_t* const mass = body->lumped_mass()->data();
            const real_t* const fext = body->external_force()->data();
            const real_t* const xtt  = xt->data();

            real_t s = 0, f = 0;
            for (ptrdiff_t a = 0; a < n_nodes(); ++a) {
                for (int d = 0; d < 3; ++d) {
                    const real_t r = y[3 * a + d] - xtt[3 * a + d];
                    s += mass[a] / (dt * dt) * r * r;
                    f += fext[3 * a + d] * y[3 * a + d];
                }
            }

            return e + s / 2 - f;
        }

        /// g = gradient of the Lagrangian at xh (zero on the fixed dofs), contact kernels into M3 if asked;
        /// returns |g|
        real_t gradient(const ALLinearisation&            lin,
                        const real_t* const SFEM_RESTRICT y,
                        const real_t* const SFEM_RESTRICT xn,
                        const real_t                      dt,
                        const real_t                      mu,
                        const bool                        all_pairs,
                        const bool                        kernels) {
            const ptrdiff_t     n    = n_nodes();
            const real_t* const mass = body->lumped_mass()->data();
            const real_t* const fext = body->external_force()->data();
            const real_t* const xtt  = xt->data();
            real_t* const       gg   = g->data();

            for (ptrdiff_t a = 0; a < n; ++a) {
                for (int d = 0; d < 3; ++d) {
                    const ptrdiff_t i = 3 * a + d;
                    gg[i]             = mass[a] / (dt * dt) * (y[i] - xtt[i]) - fext[i];
                }
            }

            body->gradient(y, xn, dt, gg);

            if (kernels) M3 = create_host_buffer<real_t>(9 * std::max<ptrdiff_t>(lin.size, 1));
            lin.gradient_and_kernels(y, mu, all_pairs, gg, kernels ? M3->data() : nullptr);

            const int* const fixed = is_fixed->data();
            real_t           s     = 0;
            for (ptrdiff_t a = 0; a < n; ++a) {
                for (int d = 0; d < 3; ++d) {
                    if (fixed[a]) gg[3 * a + d] = 0;
                    s += gg[3 * a + d] * gg[3 * a + d];
                }
            }

            return std::sqrt(s);
        }

        /// proto9.solve_subproblem: Newton on the Lagrangian (multipliers fixed) from xh, until the first full
        /// step (the paper) or, with exact, until the gradient is below tol. The exact elastic tangent is used
        /// until its step fails (not positive definite and no positive curvature along an LDL^T step, no
        /// descent, longer than newton_cap, or a line search below 1/64); then the projected one, taken back
        /// once after a full projected step (sfem's TangentProjection::ON_FAILURE).
        int subproblem(const ALLinearisation&            lin,
                       real_t* const SFEM_RESTRICT       y,
                       const real_t* const SFEM_RESTRICT xn,
                       const real_t                      dt,
                       const real_t                      mu,
                       const bool                        exact,
                       const real_t                      radius,
                       bool* const                       hit,
                       real_t* const                     gnorm) {
            SFEM_TRACE_SCOPE("ALSelfContact::subproblem");

            // Largest nodal distance of z from the linearisation point (the trust region of the contact model)
            const real_t* const x0       = lin.x;
            const auto          distance = [&](const real_t* const SFEM_RESTRICT z) {
                real_t m = 0;
                for (ptrdiff_t v = 0; v < n_dofs() / 3; ++v) {
                    const real_t a = z[3 * v] - x0[3 * v], b = z[3 * v + 1] - x0[3 * v + 1], c = z[3 * v + 2] - x0[3 * v + 2];
                    m = std::max(m, a * a + b * b + c * c);
                }
                return std::sqrt(m);
            };
            *hit = false;

            const ptrdiff_t n  = n_dofs();
            real_t* const   pp = p->data();
            real_t* const   xs = xtrial->data();

            const auto L = [&](const real_t* const z) { return bulk_value(z, xn, dt) + lin.energy(z, mu); };

            real_t E0 = L(y);
            *gnorm    = INFINITY;

            const bool switching  = params.exact_first;
            bool       projected  = !params.exact_first;
            bool       taken_back = false;

            for (int it = 0; it < params.max_newton; ++it) {
                *gnorm = gradient(lin, y, xn, dt, mu, !exact, true);
                if (*gnorm <= tol) return it;

                body->element_tangents(y, xn, dt, projected ? nullptr : Ke->data(), Kp->data());
                if (cg) block_jacobi(Kp->data(), lin, dt);

                bool   ok    = false;
                real_t slope = INFINITY;
                if (!projected) {
                    assemble(Ke->data(), lin, dt);
                    const int kind = direction(true);
                    if (kind) {
                        slope = al_dot(n, g->data(), pp);
                        // Only a local, descending step with positive curvature along it: an indefinite Hessian
                        // can descend far through parts of the sheet outside the active set (proto9, twist step 152)
                        ok = std::isfinite(slope) && slope < 0 && al_max_abs(n, pp) <= newton_cap;
                        if (ok && kind == 2) ok = curvature() > 0;
                    }

                    if (!ok && switching) projected = true;
                }

                if (!ok) {
                    assemble(Kp->data(), lin, dt);
                    if (!direction(false)) {
                        SFEM_ERROR("ALSelfContact: projected Hessian not positive definite\n");
                    }

                    slope = al_dot(n, g->data(), pp);
                }

                real_t r = 1, E1 = INFINITY;
                for (int ls = 0; ls < 40; ++ls) {
                    for (ptrdiff_t i = 0; i < n; ++i) xs[i] = y[i] + r * pp[i];
                    E1 = L(xs);
                    if (E1 <= E0 + real_t(1e-4) * r * slope ||
                        (std::isfinite(E1) && std::abs(E1 - E0) <= real_t(1e-12) * std::max(real_t(1), std::abs(E0)))) {
                        break;
                    }
                    r /= 2;
                }

                if (params.verbose > 1) {
                    printf("    newton %2d E0 %.10e |g| %.6e %s slope %.6e max|p| %.3e r %.4g E1 %.10e\n",
                           it,
                           E0,
                           *gnorm,
                           ok ? "exact" : "proj ",
                           slope,
                           al_max_abs(n, pp),
                           r,
                           E1);
                }

                if (switching && !projected && r < real_t(1) / 64) {
                    projected = true;  // the line search failed on the exact tangent: again from y
                    continue;
                }

                // A full solve stays within radius of x: the last update is cut back to the boundary (bisection on
                // its length; radially if y was outside already) and the solve ends
                if (exact && radius > 0) {
                    for (ptrdiff_t i = 0; i < n; ++i) xs[i] = y[i] + r * pp[i];
                    if (distance(xs) > radius) {
                        if (distance(y) >= radius) {
                            const real_t s = radius / distance(y);
                            for (ptrdiff_t i = 0; i < n; ++i) y[i] = x0[i] + s * (y[i] - x0[i]);
                        } else {
                            real_t lo = 0, hi = r;
                            for (int b = 0; b < 30; ++b) {
                                const real_t mid = (lo + hi) / 2;
                                for (ptrdiff_t i = 0; i < n; ++i) xs[i] = y[i] + mid * pp[i];
                                if (distance(xs) <= radius) {
                                    lo = mid;
                                } else {
                                    hi = mid;
                                }
                            }
                            for (ptrdiff_t i = 0; i < n; ++i) y[i] += lo * pp[i];
                        }

                        *hit = true;
                        return it + 1;
                    }
                }

                for (ptrdiff_t i = 0; i < n; ++i) y[i] += r * pp[i];
                E0 = E1;

                if (switching && projected && r == 1 && !taken_back) {
                    projected  = false;
                    taken_back = true;
                }

                if (r == 1 && !exact) {
                    if (params.converge) *gnorm = gradient(lin, y, xn, dt, mu, true, false);
                    return it + 1;
                }
            }

            return params.max_newton;
        }
    };

    // ---------------------------------------------------------------------------------------- ALSelfContact

    ALSelfContact::ALSelfContact() : impl_(std::make_unique<Impl>()) {}
    ALSelfContact::~ALSelfContact() = default;

    std::shared_ptr<ALSelfContact> ALSelfContact::create(const std::shared_ptr<ALBody>& body,
                                                         const SharedBuffer<idx_t>&     fixed_nodes,
                                                         const ALSelfContactParameters& params) {
        SFEM_TRACE_SCOPE("ALSelfContact::create");

        auto  ret  = std::make_shared<ALSelfContact>();
        auto& impl = *ret->impl_;

        impl.body        = body;
        impl.params      = params;
        impl.fixed_nodes = fixed_nodes;
        impl.pairs       = ALPairs::create(0);

        const ptrdiff_t n = body->n_nodes();
        impl.is_fixed     = create_host_buffer<int>(n);
        for (size_t i = 0; i < fixed_nodes->size(); ++i) impl.is_fixed->data()[fixed_nodes->data()[i]] = 1;

        // Surface (skin) and sccd
        impl.surface         = smesh::skin(body->mesh());
        impl.surface_to_body = impl.surface->node_mapping();
        impl.faces           = impl.surface->elements(0);
        impl.ccd             = sccd::CCD<real_t>::create(impl.surface);
        impl.ccd->initialize();
        impl.edges = impl.ccd->edges();

        const ptrdiff_t ns = impl.surface->n_nodes();
        impl.p0            = create_host_buffer<real_t>(3, ns);
        impl.p1            = create_host_buffer<real_t>(3, ns);
        impl.vertex_toi    = create_host_buffer<real_t>(ns);

        // Median reference edge length (numpy convention for an even count)
        {
            const ptrdiff_t           n_edges = impl.edges->extent(1);
            const idx_t* const* const ev      = impl.edges->data();
            const idx_t* const        map     = impl.surface_to_body->data();
            const real_t* const       X       = body->reference_positions()->data();
            auto                      len     = create_host_buffer<real_t>(n_edges);
            for (ptrdiff_t e = 0; e < n_edges; ++e) {
                real_t s = 0;
                for (int d = 0; d < 3; ++d) {
                    const real_t t = X[3 * map[ev[1][e]] + d] - X[3 * map[ev[0][e]] + d];
                    s += t * t;
                }
                len->data()[e] = std::sqrt(s);
            }

            real_t* const l = len->data();
            std::sort(l, l + n_edges);
            impl.h = n_edges % 2 ? l[n_edges / 2] : (l[n_edges / 2 - 1] + l[n_edges / 2]) / 2;
        }

        impl.newton_cap = impl.h / 4;
        impl.tol_len    = params.tol_len_rel * params.delta;
        {
            const real_t* const fext = body->external_force()->data();
            real_t              s    = 0;
            for (ptrdiff_t i = 0; i < 3 * n; ++i) s += fext[i] * fext[i];
            impl.tol = params.tol > 0 ? params.tol : real_t(1e-6) * std::max(real_t(1), std::sqrt(s));
        }

        const ptrdiff_t ne = body->n_elements();
        impl.Ke            = create_host_buffer<real_t>(144 * ne);
        impl.Kp            = create_host_buffer<real_t>(144 * ne);
        impl.g             = create_host_buffer<real_t>(3 * n);
        impl.p             = create_host_buffer<real_t>(3 * n);
        impl.rhs           = create_host_buffer<real_t>(3 * n);
        impl.xtrial        = create_host_buffer<real_t>(3 * n);
        impl.diag          = create_host_buffer<real_t>(3 * n);
        impl.xt            = create_host_buffer<real_t>(3 * n);
        impl.xh            = create_host_buffer<real_t>(3 * n);
        impl.xa            = create_host_buffer<real_t>(3 * n);
        impl.d             = create_host_buffer<real_t>(3 * n);
        impl.d_prev        = create_host_buffer<real_t>(3 * n);
        // Direct solves on small systems, PCG on large ones (sparse Cholesky fill grows faster than the dofs)
        if (impl.params.linear_solver < 0) impl.params.linear_solver = 3 * n >= params.pcg_min_dofs ? 1 : 0;
        if (impl.params.linear_solver == 1) {
            impl.create_pcg();
        } else {
            impl.cholmod = CholmodSolver::create();
        }
        return ret;
    }

    void ALSelfContact::set_drive(const Drive& drive) { impl_->drive = drive; }
    void ALSelfContact::set_guess(const Guess& guess) { impl_->guess = guess; }

    std::shared_ptr<ALPairs> ALSelfContact::pairs() const { return impl_->pairs; }
    void                     ALSelfContact::set_pairs(const std::shared_ptr<ALPairs>& pairs) { impl_->pairs = pairs; }
    std::shared_ptr<Mesh>    ALSelfContact::surface() const { return impl_->surface; }
    SharedBuffer<idx_t*>     ALSelfContact::surface_edges() const { return impl_->edges; }
    real_t                   ALSelfContact::median_edge_length() const { return impl_->h; }
    real_t                   ALSelfContact::gradient_tolerance() const { return impl_->tol; }
    int                      ALSelfContact::linear_solver() const { return impl_->params.linear_solver; }

    ALStepInfo ALSelfContact::step(const real_t* const SFEM_RESTRICT xn,
                                   const real_t* const SFEM_RESTRICT vn,
                                   const real_t                      dt,
                                   const real_t                      t0,
                                   real_t* const SFEM_RESTRICT       x,
                                   real_t* const SFEM_RESTRICT       v) {
        SFEM_TRACE_SCOPE("ALSelfContact::step");

        auto&                          impl   = *impl_;
        const ALSelfContactParameters& params = impl.params;
        const ptrdiff_t                n      = impl.n_dofs();
        const real_t                   t1     = t0 + dt;

        real_t* const xt = impl.xt->data();
        real_t* const xh = impl.xh->data();
        real_t* const xa = impl.xa->data();
        real_t* const d  = impl.d->data();
        real_t* const dp = impl.d_prev->data();

        for (ptrdiff_t i = 0; i < n; ++i) xt[i] = xn[i] + dt * vn[i];

        // Penalty from the conditioning: C_mu max diag of the projected bulk Hessian at xn
        real_t mu = 0;
        {
            impl.body->element_tangents(xn, xn, dt, nullptr, impl.Kp->data());

            const ptrdiff_t           ne   = impl.body->n_elements();
            const idx_t* const* const ev   = impl.body->elements()->data();
            const real_t* const       Kp   = impl.Kp->data();
            const real_t* const       mass = impl.body->lumped_mass()->data();
            real_t* const             diag = impl.diag->data();

            std::fill(diag, diag + n, real_t(0));
            for (ptrdiff_t e = 0; e < ne; ++e) {
                for (int a = 0; a < 4; ++a) {
                    for (int i = 0; i < 3; ++i) diag[3 * ev[a][e] + i] += Kp[144 * e + (3 * a + i) * 13];
                }
            }

            real_t dmax = 0;
            for (ptrdiff_t i = 0; i < n; ++i) dmax = std::max(dmax, diag[i] + mass[i / 3] / (dt * dt));
            mu = params.C_mu * dmax;
        }

        std::memcpy(x, xn, n * sizeof(real_t));
        std::memcpy(xh, xn, n * sizeof(real_t));
        if (impl.drive) {
            if (impl.guess) impl.guess(xn, t0, t1, xh);

            const ptrdiff_t    nf    = impl.fixed_nodes->size();
            const idx_t* const fixed = impl.fixed_nodes->data();
            auto               xf    = create_host_buffer<real_t>(3 * std::max<ptrdiff_t>(nf, 1));
            impl.drive(t1, xf->data());
            for (ptrdiff_t j = 0; j < nf; ++j) {
                for (int k = 0; k < 3; ++k) xh[3 * fixed[j] + k] = xf->data()[3 * j + k];
            }
        }

        ALStepInfo info;
        const long linear_its0 = impl.linear_its;
        real_t     beta = 1, alpha = 0, prev = INFINITY, mu0 = mu, alpha_prev = 0;
        bool       free = false, have_prev = false;

        // Trust region of the full solves about x: halved when the path is then cut or pairs join, doubled when
        // a solve reached it and the path advanced fully with nothing added, within [delta, h]
        const real_t radius_min = params.delta, radius_max = impl.h;
        real_t       radius = params.trust_radius > 0 ? params.trust_radius * impl.h : 0;

        // Anderson acceleration of the multipliers (lambda, lambda_t) of all pairs, 4 per pair, while the outer
        // iteration is a fixed-point map: path caught up (exact), same pairs and same mu as the last iteration
        ALAnderson           anderson(params.anderson);
        SharedBuffer<real_t> y_in, y_out;
        bool                 same_map = false;
        real_t               mu_last  = mu;

        const auto pack = [&](real_t* const SFEM_RESTRICT y) {
            const ALPairs& p = *impl.pairs;
            for (ptrdiff_t i = 0; i < p.size; ++i) {
                y[4 * i] = p.lambda->data()[i];
                for (int d = 0; d < 3; ++d) y[4 * i + 1 + d] = p.lambda_t->data()[d][i];
            }
        };

        // lambda >= 0, |lambda_t| <= friction lambda
        const auto unpack = [&](const real_t* const SFEM_RESTRICT y) {
            ALPairs& p = *impl.pairs;
            for (ptrdiff_t i = 0; i < p.size; ++i) {
                const real_t l = std::max(y[4 * i], real_t(0));
                const real_t R = params.friction * l;
                real_t       t[3], nt = 0;
                for (int d = 0; d < 3; ++d) {
                    t[d] = y[4 * i + 1 + d];
                    nt += t[d] * t[d];
                }
                nt                  = std::sqrt(nt);
                const real_t s      = nt > R ? R / std::max(nt, real_t(1e-300)) : 1;
                p.lambda->data()[i] = l;
                for (int d = 0; d < 3; ++d) p.lambda_t->data()[d][i] = s * t[d];
            }
        };

        for (int k = 0; k < params.max_outer; ++k) {
            auto lin = impl.linearise(x, xn);
            impl.build_pattern(*lin);

            const bool exact = params.converge && free;
            real_t     gn;
            bool       hit = false;
            const int  nit = impl.subproblem(*lin, xh, xn, dt, mu, exact, radius, &hit, &gn);

            const ptrdiff_t n_y = 4 * impl.pairs->size;
            if (params.anderson > 0) {
                y_in  = create_host_buffer<real_t>(std::max<ptrdiff_t>(n_y, 1));
                y_out = create_host_buffer<real_t>(std::max<ptrdiff_t>(n_y, 1));
                pack(y_in->data());
            }

            impl.active = create_host_buffer<int>(std::max<ptrdiff_t>(lin->size, 1));
            real_t dn, dtn;
            lin->update(xh, mu, &dn, &dtn, impl.active->data());
            lin->store(*impl.pairs, impl.active->data(), params.Gamma);

            int accelerated = 0;
            if (params.anderson > 0) {
                if (!(exact && same_map && mu == mu_last)) anderson.reset();
                pack(y_out->data());
                if (anderson.apply(n_y, y_in->data(), y_out->data())) {
                    unpack(y_out->data());
                    accelerated = 1;
                }
            }
            mu_last = mu;

            // Active pairs and the smallest gap of the subproblem's solution (lin refers to x, which moves below)
            int    n_active = 0;
            real_t cmin     = 0;
            for (ptrdiff_t i = 0; i < lin->size; ++i) {
                n_active += impl.active->data()[i];
                real_t c, s1, s2;
                lin->gap_and_slip(i, xh, &c, &s1, &s2);
                cmin = std::min(cmin, c);
            }

            // CCD on x -> xh, then halving on inversion
            SharedBuffer<int>    c_kind;
            SharedBuffer<idx_t>  c_first, c_second;
            SharedBuffer<real_t> c_toi;
            // With look-ahead s > 1 the CCD runs on x -> x + s (xh - x) and its times are rescaled to the path
            // x -> xh: impacts beyond xh (time > 1) only join the active set (preemptive pairs, lambda = 0)
            const real_t s_ahead = std::max(params.ccd_lookahead, real_t(1));
            ptrdiff_t    n_impacts;
            if (s_ahead > 1) {
                real_t* const xe = impl.xtrial->data();
                for (ptrdiff_t i = 0; i < n; ++i) xe[i] = x[i] + s_ahead * (xh[i] - x[i]);
                n_impacts = impl.impacts(x, xe, c_kind, c_first, c_second, c_toi);
                for (ptrdiff_t c = 0; c < n_impacts; ++c) c_toi->data()[c] *= s_ahead;
            } else {
                n_impacts = impl.impacts(x, xh, c_kind, c_first, c_second, c_toi);
            }

            alpha = 1;
            for (ptrdiff_t c = 0; c < n_impacts; ++c) {
                if (c_toi->data()[c] <= 1) alpha = std::min(alpha, params.ccd_fraction * c_toi->data()[c]);
            }
            while (alpha > 0) {
                for (ptrdiff_t i = 0; i < n; ++i) xa[i] = x[i] + alpha * (xh[i] - x[i]);
                if (impl.body->min_jacobian(xa) > 0) break;
                alpha /= 2;
            }

            const ptrdiff_t n_before = impl.pairs->size;
            const int       added    = impl.update_active_set(n_impacts, c_kind, c_first, c_second, c_toi);
            free                     = alpha == 1;
            same_map                 = added == 0 && impl.pairs->size == n_before;

            if (hit) {
                info.trust_hits++;
                if (params.trust_adaptive) {
                    if (!free || added > 0) {
                        radius = std::max(radius / 2, radius_min);
                    } else {
                        radius = std::min(radius * 2, radius_max);
                    }
                }
            }

            for (ptrdiff_t i = 0; i < n; ++i) d[i] = xh[i] - x[i];

            // Once caught up, x is a fixed point of x -> xh(x): secant slope sl ~ lambda - 1 along d,
            // alpha = -1 / sl when the map oscillates (a 2-cycle: 1/2)
            real_t omega = 1;
            if (exact && free && have_prev) {
                real_t num = 0, den = 0;
                for (ptrdiff_t i = 0; i < n; ++i) {
                    num += (d[i] - dp[i]) * dp[i];
                    den += dp[i] * dp[i];
                }

                const real_t sl = num / (alpha_prev * den + real_t(1e-300));
                if (sl < -1) omega = std::max(real_t(0.05), -1 / sl);
            }

            if (exact && free) {
                alpha = omega;
                std::memcpy(dp, d, n * sizeof(real_t));
                alpha_prev = alpha;
                have_prev  = true;
            } else {
                have_prev = false;
            }

            real_t caught = 0;
            for (ptrdiff_t i = 0; i < n; ++i) {
                x[i] += alpha * (xh[i] - x[i]);
                caught = std::max(caught, std::abs(xh[i] - x[i]));
            }

            if (k + 1 >= params.kmin) beta *= 1 - alpha;

            real_t ref = 0;
            for (ptrdiff_t i = 0; i < lin->size; ++i) ref = std::max(ref, lin->lambda->data()[i]);
            ref = std::max(ref, real_t(1e-300));

            info.outer = k + 1;
            info.newton += nit;
            info.added += added;
            info.accelerated += accelerated;

            const real_t change              = std::max(dn, dtn);
            const bool   settled_multipliers = change <= params.tol_rel * ref || change / mu <= impl.tol_len;
            const bool   settled = (free && caught <= impl.tol_len && added == 0 && gn <= 10 * impl.tol && settled_multipliers) ||
                                   (lin->size == 0 && free && caught <= impl.tol_len && gn <= 10 * impl.tol);

            if (params.verbose) {
                printf("  k %3d Newton %2d |g| %.1e pairs %4ld active %4d added %3d alpha %.3f beta %.1e dlam/lam %.1e "
                       "dlt/lam %.1e min c %.1e mu %.2e |xh-x| %.1e%s%s\n",
                       k + 1,
                       nit,
                       gn,
                       (long)lin->size,
                       n_active,
                       added,
                       alpha,
                       beta,
                       dn / ref,
                       dtn / ref,
                       cmin,
                       mu,
                       caught,
                       accelerated ? " AA" : "",
                       hit ? " TR" : "");
                if (hit) printf("  trust radius %.2e\n", radius);
                fflush(stdout);
            }

            if (beta < params.eps && (!params.converge || settled)) {
                info.converged = true;
                break;
            }

            // Exact multiplier steps contract like 1 / (1 + mu sigma) on the soft modes: raise mu when slow
            const real_t cur = change / ref;
            if (exact && cur > params.mu_slow * prev && mu < params.mu_grow * mu0) mu *= 2;
            prev = exact ? cur : INFINITY;
        }

        info.n_pairs  = impl.pairs->size;
        info.n_active = 0;
        for (ptrdiff_t i = 0; i < impl.pairs->size; ++i) info.n_active += impl.pairs->lambda->data()[i] > 0;

        if (impl.pairs->size) {
            auto   lin = impl.linearise(x, x);
            real_t m   = INFINITY;
            for (ptrdiff_t i = 0; i < lin->size; ++i) m = std::min(m, lin->c0->data()[i] + params.delta);
            info.min_distance = m;
        } else {
            info.min_distance = NAN;
        }

        info.mu         = mu;
        info.beta       = beta;
        info.linear_its = impl.linear_its - linear_its0;
        for (ptrdiff_t i = 0; i < n; ++i) v[i] = (x[i] - xn[i]) / dt;
        return info;
    }

    int ALSelfContact::intersections(const real_t* const SFEM_RESTRICT x,
                                     ptrdiff_t* const                  n_crossings,
                                     ptrdiff_t* const                  n_inverted) const {
        SFEM_TRACE_SCOPE("ALSelfContact::intersections");

        const auto&               impl    = *impl_;
        const ptrdiff_t           n_faces = impl.faces->extent(1);
        const ptrdiff_t           n_edges = impl.edges->extent(1);
        const idx_t* const* const fv      = impl.faces->data();
        const idx_t* const* const ev      = impl.edges->data();
        const idx_t* const        map     = impl.surface_to_body->data();

        // Faces sorted by their smallest x; an edge meets the faces whose box starts within
        // [edge min - widest face, edge max]
        auto          fmin  = create_host_buffer<real_t>(n_faces);
        auto          order = create_host_buffer<idx_t>(n_faces);
        real_t* const fm    = fmin->data();
        idx_t* const  ord   = order->data();
        real_t        width = 0;
        for (ptrdiff_t f = 0; f < n_faces; ++f) {
            real_t lo = INFINITY, hi = -INFINITY;
            for (int j = 0; j < 3; ++j) {
                lo = std::min(lo, x[3 * map[fv[j][f]]]);
                hi = std::max(hi, x[3 * map[fv[j][f]]]);
            }
            fm[f]  = lo;
            ord[f] = (idx_t)f;
            width  = std::max(width, hi - lo);
        }

        std::sort(ord, ord + n_faces, [&](const idx_t a, const idx_t b) { return fm[a] < fm[b]; });

        auto          sorted_min = create_host_buffer<real_t>(n_faces);
        real_t* const sm         = sorted_min->data();
        for (ptrdiff_t i = 0; i < n_faces; ++i) sm[i] = fm[ord[i]];

        const real_t tol   = real_t(1e-9) * impl.h * impl.h * impl.h;
        ptrdiff_t    count = 0;

#pragma omp parallel for reduction(+ : count)
        for (ptrdiff_t e = 0; e < n_edges; ++e) {
            const idx_t         a = map[ev[0][e]], b = map[ev[1][e]];
            const real_t* const P = &x[3 * a];
            const real_t* const Q = &x[3 * b];

            real_t elo[3], ehi[3];
            for (int d = 0; d < 3; ++d) {
                elo[d] = std::min(P[d], Q[d]);
                ehi[d] = std::max(P[d], Q[d]);
            }

            const ptrdiff_t begin = std::lower_bound(sm, sm + n_faces, elo[0] - width) - sm;
            for (ptrdiff_t i = begin; i < n_faces && sm[i] <= ehi[0]; ++i) {
                const idx_t f  = ord[i];
                const idx_t fa = map[fv[0][f]], fb = map[fv[1][f]], fc = map[fv[2][f]];
                if (fa == a || fa == b || fb == a || fb == b || fc == a || fc == b) continue;

                bool overlap = true;
                for (int d = 0; d < 3 && overlap; ++d) {
                    const real_t lo = std::min({x[3 * fa + d], x[3 * fb + d], x[3 * fc + d]});
                    const real_t hi = std::max({x[3 * fa + d], x[3 * fb + d], x[3 * fc + d]});
                    overlap         = !(hi < elo[d] || lo > ehi[d]);
                }

                if (overlap && al_segment_crosses_triangle(P, Q, &x[3 * fa], &x[3 * fb], &x[3 * fc], tol)) count++;
            }
        }

        *n_crossings = count;
        *n_inverted  = impl.body->count_inverted(x);
        return SFEM_SUCCESS;
    }

    // ---------------------------------------------------------------------------------------- checkpoints

    // Binary layout (version 2): int version, int step, real_t t, int n_dofs, x[n_dofs], v[n_dofs], int K,
    // kind[K], first[K], second[K] (int32), lambda[K], lambda_t[3][K], gamma[K] (real_t)

    int ALSelfContact::write_checkpoint(const char* const                 path,
                                        const int                         step,
                                        const real_t                      t,
                                        const real_t* const SFEM_RESTRICT x,
                                        const real_t* const SFEM_RESTRICT v) const {
        const auto&    impl = *impl_;
        const ALPairs& P    = *impl.pairs;

        char tmp[4096];
        snprintf(tmp, sizeof(tmp), "%s.tmp", path);
        FILE* f = fopen(tmp, "wb");
        if (!f) {
            SFEM_ERROR("ALSelfContact: cannot write %s\n", tmp);
        }

        const int version = 2, n = (int)impl.n_dofs(), K = (int)P.size;
        fwrite(&version, sizeof(int), 1, f);
        fwrite(&step, sizeof(int), 1, f);
        fwrite(&t, sizeof(real_t), 1, f);
        fwrite(&n, sizeof(int), 1, f);
        fwrite(x, sizeof(real_t), n, f);
        fwrite(v, sizeof(real_t), n, f);
        fwrite(&K, sizeof(int), 1, f);
        fwrite(P.kind->data(), sizeof(int), K, f);
        fwrite(P.first->data(), sizeof(idx_t), K, f);
        fwrite(P.second->data(), sizeof(idx_t), K, f);
        fwrite(P.lambda->data(), sizeof(real_t), K, f);
        for (int d = 0; d < 3; ++d) fwrite(P.lambda_t->data()[d], sizeof(real_t), K, f);
        fwrite(P.gamma->data(), sizeof(real_t), K, f);
        fclose(f);

        return rename(tmp, path) == 0 ? SFEM_SUCCESS : SFEM_FAILURE;
    }

    int ALSelfContact::read_checkpoint(const char* const path,
                                       int* const        step,
                                       real_t* const     t,
                                       real_t* const     x,
                                       real_t* const     v) {
        auto& impl = *impl_;

        FILE* f = fopen(path, "rb");
        if (!f) {
            SFEM_ERROR("ALSelfContact: cannot read %s\n", path);
        }

        int  version = 0, n = 0, K = 0;
        bool ok = fread(&version, sizeof(int), 1, f) == 1 && version == 2;
        ok      = ok && fread(step, sizeof(int), 1, f) == 1 && fread(t, sizeof(real_t), 1, f) == 1;
        ok      = ok && fread(&n, sizeof(int), 1, f) == 1 && n == (int)impl.n_dofs();
        ok      = ok && fread(x, sizeof(real_t), n, f) == (size_t)n && fread(v, sizeof(real_t), n, f) == (size_t)n;
        ok      = ok && fread(&K, sizeof(int), 1, f) == 1;
        if (!ok) {
            fclose(f);
            SFEM_ERROR("ALSelfContact: %s is not a version 2 checkpoint of this mesh\n", path);
        }

        auto P = ALPairs::create(K);
        ok     = fread(P->kind->data(), sizeof(int), K, f) == (size_t)K;
        ok     = ok && fread(P->first->data(), sizeof(idx_t), K, f) == (size_t)K;
        ok     = ok && fread(P->second->data(), sizeof(idx_t), K, f) == (size_t)K;
        ok     = ok && fread(P->lambda->data(), sizeof(real_t), K, f) == (size_t)K;
        for (int d = 0; d < 3; ++d) ok = ok && fread(P->lambda_t->data()[d], sizeof(real_t), K, f) == (size_t)K;
        ok = ok && fread(P->gamma->data(), sizeof(real_t), K, f) == (size_t)K;
        fclose(f);

        if (!ok) {
            SFEM_ERROR("ALSelfContact: truncated checkpoint %s\n", path);
        }

        // The writer keeps the pairs sorted; a converted checkpoint may not
        auto order = create_host_buffer<idx_t>(std::max(K, 1));
        for (int i = 0; i < K; ++i) order->data()[i] = i;
        const int* const   pk = P->kind->data();
        const idx_t* const pf = P->first->data();
        const idx_t* const ps = P->second->data();
        std::sort(order->data(), order->data() + K, [&](const idx_t a, const idx_t b) {
            return al_key_less(pk[a], pf[a], ps[a], pk[b], pf[b], ps[b]);
        });

        auto sorted = ALPairs::create(K);
        for (int i = 0; i < K; ++i) {
            const idx_t j             = order->data()[i];
            sorted->kind->data()[i]   = pk[j];
            sorted->first->data()[i]  = pf[j];
            sorted->second->data()[i] = ps[j];
            sorted->lambda->data()[i] = P->lambda->data()[j];
            for (int d = 0; d < 3; ++d) sorted->lambda_t->data()[d][i] = P->lambda_t->data()[d][j];
            sorted->gamma->data()[i] = P->gamma->data()[j];
        }

        impl.pairs = sorted;
        return SFEM_SUCCESS;
    }

}  // namespace sfem
