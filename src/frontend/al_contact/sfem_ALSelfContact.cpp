#include "sfem_ALSelfContact.hpp"

#include "sfem_BDF2Scheme.hpp"
#include "sfem_Checkpoint.hpp"
#include "sfem_CholmodSolver.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_InertiaPotential.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_al_kernels.hpp"
#include "sfem_BSR.hpp"
#include "sfem_CRS.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_ShiftableJacobi.hpp"
#include "sfem_QuantBSRStore.hpp"
#include "sfem_cg.hpp"
#include "sfem_TeamReduction.hpp"
#include "sfem_mask.hpp"
#include "ops/generated/owner_computes.hpp"
#include "smesh_graph.hpp"
#include "tet4_inline_cpu.hpp"

#include "integrations/smesh/sccd_smesh_ccd.hpp"
#include "smesh_mesh.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <type_traits>
#include <cstdint>
#include <vector>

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
                SFEM_TRACE_SCOPE("ALLinearisation::energy");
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
        std::shared_ptr<CholmodSolver> cholmod;

        // Cells of the system: the tets, then the contact pairs (4 nodes each), SoA; their node-to-cell map (smesh,
        // sorted) for owner-computes assembly
        struct Free {
            void operator()(void* const q) const { SMESH_FREE(q); }
        };
        std::vector<idx_t>                         cell_nodes;
        idx_t*                                     cells[4]{};
        ptrdiff_t                                  n_cells{0};
        std::unique_ptr<count_t[], Free>           n2c_ptr;
        std::unique_ptr<element_idx_t[], Free>     n2c_idx;

        // PCG (linear_solver 1): sfem CG (team path) on the sfem CRS operator, preconditioned by sfem's 3 x 3 block
        // Jacobi of the projected tangent
        bool                                                  use_pcg{false};
        std::shared_ptr<ConjugateGradient<real_t>>            cg;
        bool                                                  bsr{false};  // 3 x 3 BSR (PCG only) instead of scalar CRS
        bool                                                  f32{false};  // the BSR applied from values32 (PCG only)
        SharedBuffer<float>                                   values32;    // the system in single precision (f32), instead of values
        // Quantized BSR (linear_qbsr): the material's tangent alone in sfem's quantized store, on the mesh's node graph
        // (built once), alpha m and the fixed dofs' identity in its diagonal pass; the contact applied beside it in
        // double from the pairs' kernels (M3, weights), so its stiffness neither sets the store's scales nor carries
        // its rounding
        int                                                   qbits{0};    // 16, 8 or 32; 0 off
        std::shared_ptr<inexact::BsrStore>                    qstore;
        SharedBuffer<real_t>                                  qdiag;       // 3 x n_nodes
        const ALLinearisation*                                qlin{nullptr};  // the pairs of the assembled system
        std::vector<idx_t>                                    qc_nodes;    // the free nodes of the pairs
        std::vector<count_t>                                  qc_ptr;      // their (pair, slot) entries, 4 pair + slot
        std::vector<idx_t>                                    qc_slot;
        std::vector<real_t>                                   qc_u;        // 3 x pairs: M3_p sum_b w_b x_b

        // Fused PCG (linear_fused, BSR or quantized BSR): the block Jacobi's inverse blocks (6 per node, symmetric),
        // the iteration's vectors, the team's sums and the threads' partial curvatures
        bool                 fused{false};
        SharedBuffer<real_t> jinv;
        SharedBuffer<real_t> f_r, f_z, f_p, f_Ap;
        std::vector<real_t>  f_sums;
        std::vector<real_t>  f_parts;  // 8 per thread (a cache line each)
        std::shared_ptr<Operator<real_t>>                     A;           // y += A x on values (team operator)
        std::shared_ptr<ShiftableBlockSymJacobi<real_t>>      jacobi;
        SharedBuffer<real_t>                                  block_diag;  // 6 x n_nodes (symmetric blocks)
        SharedBuffer<mask_t>                                  no_mask;
        SharedBuffer<real_t>                                  Ap;
        long                                                  linear_its{0};

        // Work vectors (3 x n_nodes unless stated)
        SharedBuffer<real_t> Kmat;  // the material's tangent on the node graph (3 x 3 blocks), for the CRS system
        SharedBuffer<real_t> M3;      // 9 x n_pairs
        SharedBuffer<real_t> g, p, rhs, xtrial, diag, xh, xa, d, d_prev;

        // Time integration: the scheme, its inertia alpha m (x - u_hat) (InertiaPotential) and, of the open
        // step, alpha and the predictor u_hat
        std::shared_ptr<TimeScheme>       scheme;
        std::shared_ptr<InertiaPotential> inertia;
        real_t                            alpha{0};
        const real_t*                     u_hat{nullptr};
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

        /// Index of the pair in the active set, -1 if absent
        ptrdiff_t find(const int kind, const idx_t first, const idx_t second) const {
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

            return lo < pairs->size && k[lo] == kind && f[lo] == first && s[lo] == second ? lo : -1;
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
                const ptrdiff_t at = find(kind->data()[c], first->data()[c], second->data()[c]);
                fresh->data()[c]   = at < 0;
                if (!fresh->data()[c]) {
                    // Colliding again: full weight, so that the merge keeps it (lambda kept)
                    pairs->gamma->data()[at] = 1;
                    continue;
                }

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

        /// Cells (tets, then pairs), their node-to-cell map, the node graph and its 3 x 3 expansion (smesh). The
        /// pattern and the operators are rebuilt only if the graph changed.
        void build_pattern(const ALLinearisation& lin) {
            SFEM_TRACE_SCOPE("ALSelfContact::build_pattern");

            const ptrdiff_t           n  = n_nodes();
            const ptrdiff_t           ne = body->n_elements();
            const idx_t* const* const ev = body->elements()->data();
            const idx_t* const* const ln = lin.nodes->data();

            n_cells = ne + lin.size;
            cell_nodes.resize(4 * n_cells);
            for (int a = 0; a < 4; ++a) {
                cells[a] = &cell_nodes[a * n_cells];
                std::copy(ev[a], ev[a] + ne, cells[a]);
                std::copy(ln[a], ln[a] + lin.size, cells[a] + ne);
            }

            count_t*       n2p = nullptr;
            element_idx_t* n2i = nullptr;
            smesh::create_n2e<idx_t, count_t, element_idx_t>(n_cells, n, 4, cells, &n2p, &n2i);
            smesh::sort_n2e<count_t, element_idx_t>(n, n2p, n2i);
            {
                // A node in very many cells (tets and pairs): reported, it once overran smesh's fixed n2n buffer
                ptrdiff_t maxdeg = 0, at = -1;
                for (ptrdiff_t i = 0; i < n; ++i) {
                    if (n2p[i + 1] - n2p[i] > maxdeg) {
                        maxdeg = n2p[i + 1] - n2p[i];
                        at     = i;
                    }
                }
                if (maxdeg > 1024) {
                    fprintf(stderr, "ALSelfContact: node %ld in %ld cells (%ld pairs)\n", (long)at, (long)maxdeg, (long)lin.size);
                }
            }
            n2c_ptr.reset(n2p);
            n2c_idx.reset(n2i);

            if (qbits) {
                quantized_pattern(lin);
                return;
            }

            count_t* nrp = nullptr;
            idx_t*   nci = nullptr;
            smesh::create_n2n_from_n2e<idx_t, count_t, element_idx_t>(n_cells, n, 4, cells, n2p, n2i, &nrp, &nci);
            std::unique_ptr<count_t[], Free> nrp_owner(nrp);
            std::unique_ptr<idx_t[], Free>   nci_owner(nci);

            const bool same = node_rowptr && std::memcmp(node_rowptr->data(), nrp, (n + 1) * sizeof(count_t)) == 0 &&
                              std::memcmp(node_colidx->data(), nci, nrp[n] * sizeof(idx_t)) == 0;
            if (same) return;

            const count_t nnz = nrp[n];
            node_rowptr       = create_host_buffer<count_t>(n + 1);
            node_colidx       = create_host_buffer<idx_t>(std::max<count_t>(nnz, 1));
            std::copy(nrp, nrp + n + 1, node_rowptr->data());
            std::copy(nci, nci + nnz, node_colidx->data());

            // With f32 the system is held in single precision only (values32, below)
            values = f32 ? nullptr : create_host_buffer<real_t>(9 * std::max<count_t>(nnz, 1));
            if (bsr) {
                // 3 x 3 blocks on the node graph; sfem's BSR rows kernel as a team operator, y += A x
                rowptr = node_rowptr;
                colidx = node_colidx;
                auto rp = rowptr;
                auto ci = colidx;
                auto va = values;
                if (f32) {
                    // Single-precision values, double vectors: half the bytes of the product, which is bound by
                    // memory once the matrix leaves the cache
                    values32 = create_host_buffer<float>(9 * std::max<count_t>(nnz, 1));
                    auto v32 = values32;
                    A = make_team_lambda_op<real_t>(3 * n, 3 * n, false, [rp, ci, v32](const Team& team, const real_t* const x, real_t* const y) {
                        assert(team.begin % 3 == 0 && team.end % 3 == 0);
                        const count_t* const r = rp->data();
                        bsr_spmv_rows<count_t, idx_t, float, real_t>(team.begin / 3, team.end / 3, 3, 3, r, r + 1, ci->data(), v32->data(), real_t(1), x, y);
                    });
                } else {
                    A = make_team_lambda_op<real_t>(3 * n, 3 * n, false, [rp, ci, va](const Team& team, const real_t* const x, real_t* const y) {
                        assert(team.begin % 3 == 0 && team.end % 3 == 0);
                        const count_t* const r = rp->data();
                        bsr_spmv_rows(team.begin / 3, team.end / 3, 3, 3, r, r + 1, ci->data(), va->data(), real_t(1), x, y);
                    });
                }
            } else {
                rowptr = create_host_buffer<count_t>(3 * n + 1);
                colidx = create_host_buffer<idx_t>(9 * std::max<count_t>(nnz, 1));
                smesh::crs_graph_block_to_scalar<idx_t, count_t>(n, 3, nrp, nci, rowptr->data(), colidx->data());
                // sfem CRS operator, y += A x
                A = h_crs_spmv<count_t, idx_t, real_t, real_t>(3 * n, 3 * n, rowptr, colidx, values, real_t(1));
                if (cholmod) cholmod->analyse(3 * n, rowptr, colidx);
            }

            if (use_pcg) {
                if (cg) {
                    cg->set_op(A);
                } else {
                    create_pcg();
                }
            }
        }

        /// The quantized path's pattern: the store on the tets' node graph, once; the pairs' free nodes and their
        /// (pair, slot) entries, per linearisation, for the contact's product
        void quantized_pattern(const ALLinearisation& lin) {
            const ptrdiff_t n     = n_nodes();
            const ptrdiff_t ne    = body->n_elements();
            const int*      fixed = is_fixed->data();

            std::vector<std::pair<idx_t, idx_t>> e;
            e.reserve(4 * lin.size);
            const idx_t* const* const ln = lin.nodes->data();
            for (ptrdiff_t p = 0; p < lin.size; ++p)
                for (int a = 0; a < 4; ++a)
                    if (!fixed[ln[a][p]]) e.emplace_back(ln[a][p], (idx_t)(4 * p + a));
            std::sort(e.begin(), e.end());
            qc_nodes.clear();
            qc_ptr.assign(1, 0);
            qc_slot.resize(e.size());
            for (size_t k = 0; k < e.size(); ++k) {
                if (k == 0 || e[k].first != e[k - 1].first) {
                    if (k) qc_ptr.push_back((count_t)k);
                    qc_nodes.push_back(e[k].first);
                }
                qc_slot[k] = e[k].second;
            }
            if (!e.empty()) qc_ptr.push_back((count_t)e.size());
            qc_u.resize(3 * std::max<ptrdiff_t>(lin.size, 1));

            if (qstore) return;

            // The tets' node graph (the material's pattern; smesh), fixed for the run
            count_t*       tp = nullptr;
            element_idx_t* ti = nullptr;
            smesh::create_n2e<idx_t, count_t, element_idx_t>(ne, n, 4, cells, &tp, &ti);
            count_t* nrp = nullptr;
            idx_t*   nci = nullptr;
            smesh::create_n2n_from_n2e<idx_t, count_t, element_idx_t>(ne, n, 4, cells, tp, ti, &nrp, &nci);
            SMESH_FREE(tp);
            SMESH_FREE(ti);
            node_rowptr = create_host_buffer<count_t>(n + 1);
            node_colidx = create_host_buffer<idx_t>(std::max<count_t>(nrp[n], 1));
            std::copy(nrp, nrp + n + 1, node_rowptr->data());
            std::copy(nci, nci + nrp[n], node_colidx->data());
            SMESH_FREE(nrp);
            SMESH_FREE(nci);
            rowptr = node_rowptr;
            colidx = node_colidx;

            const auto enc = qbits == 8    ? InexactOptions::Encoding::I8_BLOCK
                             : qbits == 32 ? InexactOptions::Encoding::F32
                                           : InexactOptions::Encoding::F16;
            qstore = inexact::create_bsr_store(std::make_shared<CRSGraph>(node_rowptr, node_colidx), enc, true, false);
            qdiag  = create_host_buffer<real_t>(3 * n);
            qstore->set_diagonal(qdiag->data());
            // y += (K + alpha m) x by the store (it ends on a barrier), then y += C x
            A = make_team_lambda_op<real_t>(3 * n, 3 * n, false, [this](const Team& team, const real_t* const x, real_t* const y) {
                qstore->team_apply(team, x, y);
                contact_team_apply(team, x, y);
            });
            if (cg) {
                cg->set_op(A);
            } else {
                create_pcg();
            }
        }

        /// y += C x, C the pairs' Hessian (block (a, b) of pair p: w_a w_b M3_p, free nodes only), in two passes
        /// of the team: u_p = M3_p sum_b w_b x_b per pair, then y_i += sum w_a u_p over node i's entries. No
        /// atomics, a fixed order; ends on a barrier.
        /// With `dot`, the thread's share of x . C x (sum of s_p . u_p, s_p = sum_b w_b x_b) added to *dot.
        void contact_team_apply(const Team& team, const real_t* const SFEM_RESTRICT x, real_t* const SFEM_RESTRICT y,
                                real_t* const dot = nullptr) {
            const ptrdiff_t np = qlin ? qlin->size : 0;
            if (np == 0) return;
            const idx_t* const* const  ln    = qlin->nodes->data();
            const real_t* const* const lw    = qlin->w->data();
            const real_t* const        m3    = M3->data();
            const int* const           fixed = is_fixed->data();
            real_t* const              u     = qc_u.data();

            ptrdiff_t first, last;
            team.share(np, 1, &first, &last);
            for (ptrdiff_t p = first; p < last; ++p) {
                real_t s[3] = {0, 0, 0};
                for (int b = 0; b < 4; ++b) {
                    const idx_t j = ln[b][p];
                    if (fixed[j]) continue;
                    for (int d = 0; d < 3; ++d) s[d] += lw[b][p] * x[3 * j + d];
                }
                const real_t* const m = &m3[9 * p];
                for (int i = 0; i < 3; ++i) u[3 * p + i] = m[3 * i] * s[0] + m[3 * i + 1] * s[1] + m[3 * i + 2] * s[2];
                if (dot) *dot += s[0] * u[3 * p] + s[1] * u[3 * p + 1] + s[2] * u[3 * p + 2];
            }
            team.barrier();
            const ptrdiff_t nc = (ptrdiff_t)qc_nodes.size();
            team.share(nc, 1, &first, &last);
            for (ptrdiff_t k = first; k < last; ++k) {
                real_t acc[3] = {0, 0, 0};
                for (count_t q = qc_ptr[k]; q < qc_ptr[k + 1]; ++q) {
                    const idx_t  p = qc_slot[q] / 4, a = qc_slot[q] % 4;
                    const real_t w = lw[a][p];
                    for (int d = 0; d < 3; ++d) acc[d] += w * u[3 * p + d];
                }
                const idx_t i = qc_nodes[k];
                for (int d = 0; d < 3; ++d) y[3 * i + d] += acc[d];
            }
            team.barrier();
        }

        /// Position of the scalar entry (i, k) of the node-level entry q of row a
        /// Position of node-level entry q of node a's row, component (i, k), in the scalar CRS (3 x 3 expansion)
        count_t entry(const idx_t a, const count_t q, const int i, const int k) const {
            if (bsr) return 9 * q + 3 * i + k;
            return rowptr->data()[3 * a + i] + 3 * (q - node_rowptr->data()[a]) + k;
        }

        /// values = M alpha + K(x) + contact, identity on the fixed dofs; K the material's tangent at x, exact or
        /// projected (ALBody::hessian_bsr). Owner computes (sfem): each thread adds the cells' blocks into its own
        /// rows only, so no atomics and a fixed summation order. With f32 all of it in values32, the material's
        /// tangent assembled in single precision by the generated operator; values (double) is then not allocated.
        /// With `material_diagonal`, also the diagonal 3 x 3 blocks of the material's tangent alone (6 per node, as
        /// ALBody::hessian_block_diag), taken from the assembled tangent before the rest is added: block Jacobi on the
        /// projected tangent then needs no pass of its own over the elements.
        void assemble(const real_t* const SFEM_RESTRICT x,
                      const bool                        projected,
                      const ALLinearisation&            lin,
                      real_t* const SFEM_RESTRICT       material_diagonal = nullptr) {
            SFEM_TRACE_SCOPE("ALSelfContact::assemble");
            if (qstore) {
                // The store's own diagonal pass: alpha m, the identity on the fixed nodes
                const real_t* const mass  = body->lumped_mass()->data();
                const int* const    fixed = is_fixed->data();
                real_t* const       qd    = qdiag->data();
#pragma omp parallel for
                for (ptrdiff_t a = 0; a < n_nodes(); ++a)
                    for (int d = 0; d < 3; ++d) qd[3 * a + d] = fixed[a] ? 1 : mass[a] * alpha;
                // The material's tangent assembled in single precision into the store's buffer (zeroed), then
                // encoded; the contact's kernels (M3) stay with the linearisation, for contact_team_apply
                qlin = &lin;
                const int err = qstore->update([&](const count_t* const rp, const idx_t* const ci, const smesh::PrimitiveType type, void* const v) {
                    if (type != smesh::SMESH_FLOAT32 || rp[n_nodes()] != node_rowptr->data()[n_nodes()] || ci != node_colidx->data()) {
                        return SFEM_FAILURE;  // one window on the node graph
                    }
                    assemble_into((float*)v, x, projected, lin, material_diagonal, false);
                    return SFEM_SUCCESS;
                });
                if (err != SFEM_SUCCESS) SFEM_ERROR("ALSelfContact: quantized BSR update failed\n");
            } else if (f32) {
                assemble_into(values32->data(), x, projected, lin, material_diagonal);
            } else {
                assemble_into(values->data(), x, projected, lin, material_diagonal);
            }
        }

        template <typename T>
        void assemble_into(T* const SFEM_RESTRICT            val,
                           const real_t* const SFEM_RESTRICT x,
                           const bool                        projected,
                           const ALLinearisation&            lin,
                           real_t* const SFEM_RESTRICT       material_diagonal,
                           const bool                        with_diagonal = true) {
                // without with_diagonal: the material's tangent alone (the quantized store), no mass, no contact

            const ptrdiff_t      n     = n_nodes();
            const ptrdiff_t      ne    = body->n_elements();
            const real_t* const  mass  = body->lumped_mass()->data();
            const int* const     fixed = is_fixed->data();
            const count_t* const nrp   = node_rowptr->data();
            const idx_t* const   nci   = node_colidx->data();
            const real_t* const  m3    = M3->data();
            const real_t* const* lw    = lin.w->data();
            idx_t** const        cell  = cells;

            // The material's blocks, in place on BSR; through a node-graph buffer into the scalar CRS (double only)
            const ptrdiff_t nnzb = 9 * (ptrdiff_t)nrp[n];
            T*              K    = val;
            if constexpr (std::is_same_v<T, real_t>) {
                if (!bsr) {
                    if (!Kmat || (ptrdiff_t)Kmat->size() < nnzb) Kmat = create_host_buffer<real_t>(std::max<ptrdiff_t>(nnzb, 1));
                    K = Kmat->data();
                }
            }
            if (with_diagonal) {  // otherwise the quantized store's buffer, zeroed by the store
#pragma omp parallel for
                for (ptrdiff_t q = 0; q < nnzb; ++q) K[q] = 0;
            }
            if (body->hessian_bsr(x, projected, nrp, nci, K) != SFEM_SUCCESS) {
                SFEM_ERROR("ALSelfContact: material tangent assembly failed\n");
            }

            if (material_diagonal) {
                static const int sym[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
#pragma omp parallel for
                for (ptrdiff_t a = 0; a < n; ++a) {
                    const count_t q = (count_t)(std::lower_bound(nci + nrp[a], nci + nrp[a + 1], (idx_t)a) - nci);
                    for (int s = 0; s < 6; ++s) material_diagonal[6 * a + s] = K[9 * q + 3 * sym[s][0] + sym[s][1]];
                }
            }

            // Fixed rows and columns dropped, M alpha on the diagonal (identity on the fixed nodes; both in the
            // quantized store's diagonal pass instead, without with_diagonal)
#pragma omp parallel for
            for (ptrdiff_t a = 0; a < n; ++a) {
                for (count_t q = nrp[a]; q < nrp[a + 1]; ++q) {
                    const idx_t b    = nci[q];
                    const bool  drop = fixed[a] || fixed[b];
                    for (int i = 0; i < 3; ++i) {
                        for (int k = 0; k < 3; ++k) {
                            real_t v = drop ? 0 : K[9 * q + 3 * i + k];
                            if (with_diagonal && b == (idx_t)a && i == k) v += fixed[a] ? 1 : mass[a] * alpha;
                            val[entry((idx_t)a, q, i, k)] = (T)v;
                        }
                    }
                }
            }

            // Contact pairs
            if (!with_diagonal) return;
            codegen::owner_computes<4>(n, cell, nrp, n2c_ptr.get(), n2c_idx.get(), [&](const ptrdiff_t c, const uint64_t owned) {
                if (c < ne) return;

                idx_t nodes[4];
                for (int a = 0; a < 4; ++a) nodes[a] = cell[a][c];

                const ptrdiff_t pc = c - ne;
                for (int a = 0; a < 4; ++a) {
                    if (!((owned >> a) & 1) || fixed[nodes[a]]) continue;

                    const idx_t na  = nodes[a];
                    const int   len = (int)(nrp[na + 1] - nrp[na]);
                    idx_t       ks[4];
                    tet4_find_cols(nodes, &nci[nrp[na]], len, ks);

                    for (int b = 0; b < 4; ++b) {
                        if (fixed[nodes[b]]) continue;
                        const real_t ww = lw[a][pc] * lw[b][pc];
                        for (int i = 0; i < 3; ++i) {
                            for (int k = 0; k < 3; ++k) {
                                val[entry(na, nrp[na] + ks[b], i, k)] += (T)(ww * m3[9 * pc + 3 * i + k]);
                            }
                        }
                    }
                }
            });
        }

        /// Diagonal 3 x 3 blocks of M alpha + K_p(x) + contact, K_p the material's tangent projected to positive
        /// semidefinite (ALBody::hessian_block_diag), so the blocks are positive definite whichever tangent the
        /// system uses; identity on the fixed nodes. The contact's gathered per node over its cells (n2c). Into
        /// sfem's block Jacobi, which inverts them.
        /// `x` null: the material's blocks are in block_diag already (assemble's material_diagonal, projected).
        void block_jacobi(const real_t* const SFEM_RESTRICT x, const ALLinearisation& lin) {
            SFEM_TRACE_SCOPE("ALSelfContact::block_jacobi");

            const ptrdiff_t      n     = n_nodes();
            const ptrdiff_t      ne    = body->n_elements();
            const real_t* const  mass  = body->lumped_mass()->data();
            const int* const     fixed = is_fixed->data();
            const real_t* const  m3    = M3->data();
            const real_t* const* lw    = lin.w->data();
            const count_t* const n2p   = n2c_ptr.get();
            const element_idx_t* n2i   = n2c_idx.get();

            real_t* const D = block_diagonal_buffer();
            if (x) {
#pragma omp parallel for
                for (ptrdiff_t i = 0; i < 6 * n; ++i) D[i] = 0;
                if (body->hessian_block_diag(x, true, D) != SFEM_SUCCESS) SFEM_ERROR("ALSelfContact: material block diagonal failed\n");
            }

            static const int sym[6][2] = {{0, 0}, {0, 1}, {0, 2}, {1, 1}, {1, 2}, {2, 2}};
#pragma omp parallel for
            for (ptrdiff_t a = 0; a < n; ++a) {
                real_t B[9] = {0};
                if (fixed[a]) {
                    B[0] = B[4] = B[8] = 1;
                } else {
                    for (int s = 0; s < 6; ++s) B[3 * sym[s][0] + sym[s][1]] = B[3 * sym[s][1] + sym[s][0]] = D[6 * a + s];
                    for (int i = 0; i < 3; ++i) B[4 * i] += mass[a] * alpha;
                    for (count_t q = n2p[a]; q < n2p[a + 1]; ++q) {
                        const ptrdiff_t c = n2i[q];
                        if (c < ne) continue;
                        for (int l = 0; l < 4; ++l) {
                            if (cells[l][c] != (idx_t)a) continue;
                            const ptrdiff_t pc = c - ne;
                            const real_t    ww = lw[l][pc] * lw[l][pc];
                            for (int i = 0; i < 9; ++i) B[i] += ww * m3[9 * pc + i];
                        }
                    }
                }
                for (int s = 0; s < 6; ++s) D[6 * a + s] = B[3 * sym[s][0] + sym[s][1]];
            }

            if (!jacobi) {
                no_mask = create_host_buffer<mask_t>(mask_count(3 * n));
                std::fill(no_mask->data(), no_mask->data() + no_mask->size(), mask_t(0));
                jacobi = h_shiftable_block_sym_jacobi<real_t>(block_diag, no_mask);
                jacobi->set_relaxation_parameter(1);
                cg->set_preconditioner_op(jacobi);
            } else {
                jacobi->set_diag(block_diag);
            }
            if (fused) invert_block_diagonal();
        }

        /// jinv = the inverse of each node's symmetric 3 x 3 block of block_diag (cofactors; 6 per node), as sfem's
        /// block Jacobi inverts them, for the fused PCG
        void invert_block_diagonal() {
            const ptrdiff_t n = n_nodes();
            if (!jinv || (ptrdiff_t)jinv->size() != 6 * n) jinv = create_host_buffer<real_t>(6 * n);
            const real_t* const D  = block_diag->data();
            real_t* const       Di = jinv->data();
#pragma omp parallel for
            for (ptrdiff_t a = 0; a < n; ++a) {
                const real_t* const d = &D[6 * a];  // 00 01 02 11 12 22
                const real_t c00 = d[3] * d[5] - d[4] * d[4], c01 = d[2] * d[4] - d[1] * d[5], c02 = d[1] * d[4] - d[2] * d[3];
                const real_t c11 = d[0] * d[5] - d[2] * d[2], c12 = d[1] * d[2] - d[0] * d[4], c22 = d[0] * d[3] - d[1] * d[1];
                const real_t det = d[0] * c00 + d[1] * c01 + d[2] * c02;
                const real_t s   = 1 / det;
                real_t* const o  = &Di[6 * a];
                o[0] = c00 * s, o[1] = c01 * s, o[2] = c02 * s, o[3] = c11 * s, o[4] = c12 * s, o[5] = c22 * s;
            }
        }

        /// The thread's rows of y = A x (overwritten) and the team's x . A x: the quantized store and the contact,
        /// their partials joined in thread order; BSR by the team's chunks (TeamReduction). The input complete
        /// (a barrier before); on return y complete on the thread's team rows and the sum the same in every thread.
        real_t fused_apply_dot(const Team& team, TeamReduction<real_t, 1>& sums, const real_t* const SFEM_RESTRICT x,
                               real_t* const SFEM_RESTRICT y) {
            if (qstore) {
                real_t part = 0;
                qstore->team_apply(team, x, y, true, &part);  // ends on a barrier
                contact_team_apply(team, x, y, &part);         // ends on a barrier if there are pairs
                f_parts[8 * (size_t)team.tid] = part;
                team.barrier();
                real_t sum = 0;
                for (int t = 0; t < team.threads; ++t) sum += f_parts[8 * (size_t)t];
                return sum;
            }
            const count_t* const rp = rowptr->data();
            const idx_t* const   ci = colidx->data();
            real_t               out[1];
            sums.sum(team, {real_t(0)}, false, [&](const ptrdiff_t b, const ptrdiff_t e, real_t (&v)[1]) {
                for (ptrdiff_t k = b; k < e; ++k) y[k] = 0;
                if (f32) {
                    bsr_spmv_rows<count_t, idx_t, float, real_t>(b / 3, e / 3, 3, 3, rp, rp + 1, ci, values32->data(), real_t(1), x, y);
                } else {
                    bsr_spmv_rows(b / 3, e / 3, 3, 3, rp, rp + 1, ci, values->data(), real_t(1), x, y);
                }
                real_t acc = v[0];
                for (ptrdiff_t k = b; k < e; ++k) acc += x[k] * y[k];
                v[0] = acc;
            }, out);
            return out[0];
        }

        /// PCG with block Jacobi as sfem's ConjugateGradient runs it (the same recurrences, stopping test and
        /// negative-curvature stop, from x = 0), its vector work fused into two passes per iteration: (1) r -= alpha
        /// Ap, z = D^-1 r and r . z; (2) x += alpha p, p = z + beta p; and the product overwriting Ap with p . Ap
        /// taken in it. Returns the iterations; *negative whether it stopped on non-positive curvature.
        int fused_pcg(const real_t* const SFEM_RESTRICT b, real_t* const SFEM_RESTRICT x, bool* const negative) {
            SFEM_TRACE_SCOPE("ALSelfContact::fused_pcg");
            const ptrdiff_t n = n_dofs();
            if (!f_r || (ptrdiff_t)f_r->size() != n) {
                f_r  = create_host_buffer<real_t>(n);
                f_z  = create_host_buffer<real_t>(n);
                f_p  = create_host_buffer<real_t>(n);
                f_Ap = create_host_buffer<real_t>(n);
            }
            team_reduction_buffer(f_sums, n);
            int nt = 1;
#ifdef _OPENMP
            nt = omp_get_max_threads();
#endif
            f_parts.assign(8 * (size_t)nt, 0);

            real_t* const SFEM_RESTRICT       r    = f_r->data();
            real_t* const SFEM_RESTRICT       z    = f_z->data();
            real_t* const SFEM_RESTRICT       pp   = f_p->data();
            real_t* const SFEM_RESTRICT       q    = f_Ap->data();
            const real_t* const SFEM_RESTRICT Di   = jinv->data();
            const real_t                      atol = params.linear_atol, rtol = params.linear_rtol;
            const int                         max_it = params.linear_max_it;
            int                               iterations = 0;
            bool                              neg        = false;

#pragma omp parallel
            {
                const Team               team = Team::current(n);
                TeamReduction<real_t, 1> sums(f_sums.data(), team_chunk_count(n), nullptr);
                assert(team.begin % 3 == 0 && team.end % 3 == 0);

                // z = D^-1 r on the nodes of [b, e), and r . z
                const auto precondition = [&](const ptrdiff_t b, const ptrdiff_t e) {
                    real_t acc = 0;
                    for (ptrdiff_t i = b; i < e; i += 3) {
                        const real_t* const d  = &Di[2 * i];  // 6 per node = 2 per dof
                        const real_t        r0 = r[i], r1 = r[i + 1], r2 = r[i + 2];
                        z[i]     = d[0] * r0 + d[1] * r1 + d[2] * r2;
                        z[i + 1] = d[1] * r0 + d[3] * r1 + d[4] * r2;
                        z[i + 2] = d[2] * r0 + d[4] * r1 + d[5] * r2;
                        acc += r0 * z[i] + r1 * z[i + 1] + r2 * z[i + 2];
                    }
                    return acc;
                };

                // r = b (x = 0), z = D^-1 r, rtz
                real_t out[1];
                for (ptrdiff_t i = team.begin; i < team.end; ++i) x[i] = 0, r[i] = b[i];
                sums.sum(team, {real_t(0)}, false, [&](const ptrdiff_t bb, const ptrdiff_t ee, real_t (&v)[1]) { v[0] += precondition(bb, ee); }, out);
                const real_t rtz0 = out[0];
                real_t       rtz  = rtz0;
                int          it   = 0;
                bool         stop = rtz0 == 0, pending = false, mine_neg = false;
                real_t       alpha = 0;

                if (!stop) {
                    for (ptrdiff_t i = team.begin; i < team.end; ++i) pp[i] = z[i];
                    team.barrier();
                    const real_t ptAp = fused_apply_dot(team, sums, pp, q);
                    if (!(ptAp > 0)) {
                        // The first direction of non-positive curvature, scaled by |curvature| (as sfem's CG)
                        const real_t s = rtz / std::abs(ptAp);
                        for (ptrdiff_t i = team.begin; i < team.end; ++i) x[i] = s * pp[i];
                        mine_neg = true;
                        stop     = true;
                    } else {
                        alpha   = rtz / ptAp;
                        pending = true;
                    }
                }

                for (; !stop && it < max_it; ++it) {
                    // (1) r -= alpha Ap, z = D^-1 r, r . z
                    sums.sum(team, {real_t(0)}, false, [&](const ptrdiff_t bb, const ptrdiff_t ee, real_t (&v)[1]) {
                        for (ptrdiff_t i = bb; i < ee; ++i) r[i] -= alpha * q[i];
                        v[0] += precondition(bb, ee);
                    }, out);
                    const real_t beta = out[0] / rtz;
                    rtz               = out[0];

                    // (2) x += alpha p, p = z + beta p
                    for (ptrdiff_t i = team.begin; i < team.end; ++i) {
                        x[i] += alpha * pp[i];
                        pp[i] = z[i] + beta * pp[i];
                    }
                    pending = false;
                    team.barrier();

                    const real_t ptAp = fused_apply_dot(team, sums, pp, q);
                    if (!(ptAp > 0)) {
                        mine_neg = true;
                        break;
                    }
                    alpha   = rtz / ptAp;
                    pending = true;

                    const real_t anorm = std::sqrt(rtz);
                    if (anorm < atol || anorm / std::sqrt(rtz0) < rtol) break;
                }

                if (pending)
                    for (ptrdiff_t i = team.begin; i < team.end; ++i) x[i] += alpha * pp[i];
                if (team.leader()) {
                    iterations = it;
                    neg        = mine_neg;
                }
            }
            *negative = neg;
            return iterations;
        }

        real_t* block_diagonal_buffer() {
            const ptrdiff_t n = n_nodes();
            if (!block_diag || (ptrdiff_t)block_diag->size() != 6 * n) block_diag = create_host_buffer<real_t>(6 * n);
            return block_diag->data();
        }

        /// sfem CG on the CRS operator (created with the pattern); the block Jacobi joins on the first Newton iteration.
        /// Both are team operators, so the whole solve runs in one parallel region.
        void create_pcg() {
            cg = create_cg<real_t>(A, EXECUTION_SPACE_HOST);
            cg->set_n_dofs(n_dofs());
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

            if (fused && jinv) {
                bool negative = false;
                linear_its += fused_pcg(rhs->data(), p->data(), &negative);
                return negative ? 2 : 1;
            }
            cg->apply(rhs->data(), p->data());
            linear_its += cg->iterations();
            return cg->negative_curvature() ? 2 : 1;
        }

        /// Newton direction p = -A^-1 g on the assembled values: Cholesky; if that fails and indefinite is
        /// allowed, LDL^T. Returns 0 (failed), 1 (positive definite) or 2 (indefinite). With PCG see pcg_direction.
        int direction(const bool indefinite) {
            if (use_pcg) return pcg_direction();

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
            const ptrdiff_t n = n_dofs();
            real_t* const   q = Ap->data();
            std::fill(q, q + n, real_t(0));
            A->apply(p->data(), q);
            return al_dot(n, p->data(), q);
        }

        // ------------------------------------------------------------------------------------ Lagrangian

        real_t bulk_value(const real_t* const SFEM_RESTRICT y) const {
            const real_t e = body->value(y);
            if (!std::isfinite(e)) return INFINITY;

            const real_t* const mass = body->lumped_mass()->data();
            const real_t* const fext = body->external_force()->data();
            const real_t* const xtt  = u_hat;

            real_t s = 0, f = 0;
            for (ptrdiff_t a = 0; a < n_nodes(); ++a) {
                for (int d = 0; d < 3; ++d) {
                    const real_t r = y[3 * a + d] - xtt[3 * a + d];
                    s += mass[a] * alpha * r * r;
                    f += fext[3 * a + d] * y[3 * a + d];
                }
            }

            return e + s / 2 - f;
        }

        /// g = gradient of the Lagrangian at xh (zero on the fixed dofs), contact kernels into M3 if asked;
        /// returns |g|
        real_t gradient(const ALLinearisation&            lin,
                        const real_t* const SFEM_RESTRICT y,
                        const real_t                      mu,
                        const bool                        all_pairs,
                        const bool                        kernels) {
            SFEM_TRACE_SCOPE("ALSelfContact::gradient");
            const ptrdiff_t     n    = n_nodes();
            const real_t* const mass = body->lumped_mass()->data();
            const real_t* const fext = body->external_force()->data();
            const real_t* const xtt  = u_hat;
            real_t* const       gg   = g->data();

            for (ptrdiff_t a = 0; a < n; ++a) {
                for (int d = 0; d < 3; ++d) {
                    const ptrdiff_t i = 3 * a + d;
                    gg[i]             = mass[a] * alpha * (y[i] - xtt[i]) - fext[i];
                }
            }

            body->gradient(y, gg);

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

            const auto L = [&](const real_t* const z) { return bulk_value(z) + lin.energy(z, mu); };

            real_t E0 = L(y);
            *gnorm    = INFINITY;

            const bool switching  = params.exact_first;
            bool       projected  = !params.exact_first;
            bool       taken_back = false;

            for (int it = 0; it < params.max_newton; ++it) {
                *gnorm = gradient(lin, y, mu, !exact, true);
                if (*gnorm <= tol) return it;

                // On the exact tangent block Jacobi takes the projected material diagonal from a pass of its own; on
                // the projected one, from the tangent's assembly
                bool jacobi_ready = false;
                if (use_pcg && !projected) {
                    block_jacobi(y, lin);
                    jacobi_ready = true;
                }

                bool   ok    = false;
                real_t slope = INFINITY;
                if (!projected) {
                    assemble(y, false, lin);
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
                    if (use_pcg && !jacobi_ready) {
                        assemble(y, true, lin, block_diagonal_buffer());
                        block_jacobi(nullptr, lin);
                    } else {
                        assemble(y, true, lin);
                    }
                    if (!direction(false)) {
                        SFEM_ERROR("ALSelfContact: projected Hessian not positive definite\n");
                    }

                    slope = al_dot(n, g->data(), pp);
                }

                real_t r = 1, E1 = INFINITY;
                SFEM_TRACE_SCOPE("ALSelfContact::line_search");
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
                    if (params.converge) *gnorm = gradient(lin, y, mu, true, false);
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

        impl.g             = create_host_buffer<real_t>(3 * n);
        impl.p             = create_host_buffer<real_t>(3 * n);
        impl.rhs           = create_host_buffer<real_t>(3 * n);
        impl.xtrial        = create_host_buffer<real_t>(3 * n);
        impl.diag          = create_host_buffer<real_t>(3 * n);
        impl.xh            = create_host_buffer<real_t>(3 * n);
        impl.xa            = create_host_buffer<real_t>(3 * n);
        impl.d             = create_host_buffer<real_t>(3 * n);
        impl.d_prev        = create_host_buffer<real_t>(3 * n);
        impl.Ap            = create_host_buffer<real_t>(3 * n);
        // Default time integration: backward Euler on the second-order system (BDF2Scheme of order 1), from
        // the reference configuration at rest
        {
            auto scheme = std::make_shared<BDF2Scheme>(FunctionSpace::create(body->mesh(), 3));
            scheme->set_max_order(1);
            scheme->initialize();
            scheme->set_carried_state(body->reference_positions()->data(), nullptr, nullptr);
            ret->set_time_scheme(scheme);
        }

        // Direct solves on small systems, PCG on large ones (sparse Cholesky fill grows faster than the dofs)
        if (impl.params.linear_solver < 0) impl.params.linear_solver = 3 * n >= params.pcg_min_dofs ? 1 : 0;
        if (impl.params.linear_solver == 1) {
            impl.use_pcg = true;  // the CG is created with the first pattern
            impl.bsr     = impl.params.linear_bsr != 0;
            impl.qbits   = impl.bsr ? impl.params.linear_qbsr : 0;
            impl.f32     = impl.bsr && !impl.qbits && impl.params.linear_f32 != 0;
            impl.fused   = impl.bsr && impl.params.linear_fused != 0;
        } else {
            impl.cholmod = CholmodSolver::create();
        }
        return ret;
    }

    void ALSelfContact::set_time_scheme(const std::shared_ptr<TimeScheme>& scheme) {
        auto inertia = std::dynamic_pointer_cast<InertiaPotential>(scheme->inertia_op());
        if (!inertia) {
            SFEM_ERROR("ALSelfContact: the time scheme must carry an inertia (InertiaPotential: BDF2Scheme, NewmarkScheme)\n");
        }
        if (impl_->scheme) impl_->scheme->release(this);
        scheme->claim(this);
        impl_->scheme  = scheme;
        impl_->inertia = inertia;
    }

    std::shared_ptr<TimeScheme> ALSelfContact::time_scheme() const { return impl_->scheme; }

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
                                   const real_t                      dt,
                                   const real_t                      t0,
                                   real_t* const SFEM_RESTRICT       x,
                                   real_t* const SFEM_RESTRICT       v) {
        SFEM_TRACE_SCOPE("ALSelfContact::step");

        auto&                          impl   = *impl_;
        const ALSelfContactParameters& params = impl.params;
        const ptrdiff_t                n      = impl.n_dofs();
        const real_t                   t1     = t0 + dt;

        real_t* const xh = impl.xh->data();
        real_t* const xa = impl.xa->data();
        real_t* const d  = impl.d->data();
        real_t* const dp = impl.d_prev->data();

        // The step of the time scheme: its inertia alpha m (x - u_hat) and the dissipation's strain rate
        impl.scheme->begin_step(t0, dt);
        impl.body->begin_step(*impl.scheme);
        impl.alpha = impl.inertia->alpha();
        impl.u_hat = impl.inertia->u_hat()->data();

        // Penalty from the conditioning: C_mu max diag of the projected bulk Hessian at xn
        real_t mu = 0;
        {
            const ptrdiff_t     nn   = impl.body->n_nodes();
            const real_t* const mass = impl.body->lumped_mass()->data();
            real_t* const       diag = impl.diag->data();

            std::vector<real_t> D(6 * nn, 0);
            if (impl.body->hessian_block_diag(xn, true, D.data()) != SFEM_SUCCESS) {
                SFEM_ERROR("ALSelfContact: material block diagonal failed\n");
            }
            for (ptrdiff_t a = 0; a < nn; ++a) {
                diag[3 * a]     = D[6 * a];
                diag[3 * a + 1] = D[6 * a + 3];
                diag[3 * a + 2] = D[6 * a + 5];
            }

            real_t dmax = 0;
            for (ptrdiff_t i = 0; i < n; ++i) dmax = std::max(dmax, diag[i] + mass[i / 3] * impl.alpha);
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
        int        floored = 0;  // outer iterations in a row with the damping on its floor
        bool       softened = false;  // mu lowered on a cycling map: no slow-progress doubling after it
        std::vector<real_t> xh_prev;  // the previous subproblem solution (residual balancing)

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

        // A pair set that keeps growing (the path cut again and again, CCD adding the blocking pairs each time) makes
        // every outer iteration costlier and rarely terminates: give the step up early (the caller halves it)
        const ptrdiff_t pairs_cap = params.pair_growth > 0
                                        ? ptrdiff_t(params.pair_growth * std::max<ptrdiff_t>(impl.pairs->size, 10000))
                                        : PTRDIFF_MAX;

        for (int k = 0; k < params.max_outer; ++k) {
            auto lin = impl.linearise(x, xn);
            impl.build_pattern(*lin);

            const bool exact = params.converge && free;
            real_t     gn;
            bool       hit = false;
            const int  nit = impl.subproblem(*lin, xh, mu, exact, radius, &hit, &gn);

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
            const real_t omega_min = 0.05;
            real_t       omega     = 1;
            bool         clipped   = false;
            if (exact && free && have_prev) {
                real_t num = 0, den = 0;
                for (ptrdiff_t i = 0; i < n; ++i) {
                    num += (d[i] - dp[i]) * dp[i];
                    den += dp[i] * dp[i];
                }

                const real_t sl = num / (alpha_prev * den + real_t(1e-300));
                if (sl < -1) {
                    clipped = -1 / sl < omega_min;
                    omega   = std::max(omega_min, -1 / sl);
                }
            }
            floored = clipped ? floored + 1 : 0;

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

            if (impl.pairs->size > pairs_cap) {
                if (params.verbose) printf("  pairs %ld > %ld: giving the step up\n", (long)impl.pairs->size, (long)pairs_cap);
                info.pair_blowup = true;
                break;
            }

            // Exact multiplier steps contract like 1 / (1 + mu sigma) on the soft modes: raise mu when slow
            const real_t cur = change / ref;
            if (params.mu_balance > 0) {
                // Residual balancing (Boyd et al. 2011, as in ADMM contact solvers), both as lengths: the primal
                // residual, the multiplier change / mu (= the constraint residual of the multiplier update), against
                // the dual one, how far the subproblem's solution moved since the last outer iteration. Stiffen
                // when the constraints lag, soften when the solution swings (a cycling map)
                const bool have = !xh_prev.empty();
                if (!have) xh_prev.resize(n);
                real_t moved = 0;
                for (ptrdiff_t i = 0; have && i < n; ++i) moved = std::max(moved, std::abs(xh[i] - xh_prev[i]));
                std::memcpy(xh_prev.data(), xh, n * sizeof(real_t));

                const real_t primal = change / mu, eta = params.mu_balance;
                real_t       mu_new = mu;
                if (have && primal > eta * moved && mu < params.mu_grow * mu0) mu_new = 2 * mu;
                if (have && moved > eta * primal && mu > params.mu_balance_min * mu0) mu_new = mu / 2;
                if (params.verbose) {
                    printf("  balance: primal %.1e dual %.1e mu %.2e -> %.2e\n", primal, moved, mu, exact ? mu_new : mu);
                }
                if (exact && mu_new != mu) {
                    mu        = mu_new;
                    have_prev = false;
                    info.mu_balanced++;
                }
            } else if (exact && !softened && cur > params.mu_slow * prev && mu < params.mu_grow * mu0) {
                mu *= 2;
            }
            // A map that keeps cycling (a few contacts switching between iterates: the damping stays on its floor)
            // has no fixed point at this mu: scale it by mu_stall_factor (> 1: stiffer, up to mu_stall_max mu0;
            // < 1: softer, down to mu_balance_min mu0, and no slow-progress doubling for the rest of the step) and
            // restart the secant estimate
            if (params.mu_stall > 0 && floored >= params.mu_stall) {
                const real_t f      = params.mu_stall_factor;
                const real_t mu_new = f > 1 ? std::min(f * mu, params.mu_stall_max * mu0)
                                            : std::max(f * mu, params.mu_balance_min * mu0);
                floored = 0;
                if (mu_new != mu) {
                    mu        = mu_new;
                    have_prev = false;
                    softened  = softened || f < 1;
                    info.mu_stalls++;
                    if (params.verbose) printf("  stalled: mu -> %.2e\n", mu);
                }
            }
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

        if (params.energy_diagnostics && impl.pairs->size) {
            const auto                 l1  = impl.linearise(x, x);
            const auto                 l0  = impl.linearise(xn, xn);
            const real_t* const        lam = impl.pairs->lambda->data();
            const idx_t* const* const  nd  = l1->nodes->data();
            const real_t* const* const ww  = l1->w->data();
            const real_t* const* const fr  = l1->frame->data();

            real_t wc = 0, wo = 0, wk = 0;
            ptrdiff_t inside = 0;
            for (ptrdiff_t i = 0; i < impl.pairs->size; ++i) {
                if (!(lam[i] > 0)) continue;
                real_t dc = 0;
                for (int j = 0; j < 4; ++j) {
                    const idx_t vj = nd[j][i];
                    for (int dd = 0; dd < 3; ++dd) dc += ww[j][i] * fr[dd][i] * (xn[3 * vj + dd] - x[3 * vj + dd]);
                }
                const real_t c1 = l1->c0->data()[i], c0_lin = c1 + dc, c0 = l0->c0->data()[i];
                wc += lam[i] * c1;
                wo -= lam[i] * c0;
                wk += lam[i] * (c0 - c0_lin);
                inside += c0 < 0;
            }

            info.work_complementarity = wc;
            info.work_offset          = wo;
            info.work_curvature       = wk;
            info.work_contact         = wc + wo + wk;
            info.n_start_inside       = inside;
        }

        info.mu         = mu;
        info.beta       = beta;
        info.linear_its = impl.linear_its - linear_its0;
        // The velocity the scheme implies at x; a converged step closes the scheme's step there
        impl.scheme->reconstruct(x, v, nullptr);
        if (info.converged) impl.scheme->advance(x);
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

        // The faces' boxes (sccd's table: minima, then maxima), swept along the axis sccd's broad phase would
        // choose (the largest variance of the centres; a flat sheet's thickness direction would put every face in
        // every edge's range); an edge meets the faces whose box starts within [edge min - widest face, edge max]
        auto           boxes = create_host_buffer<real_t>(6 * n_faces);
        real_t*        bx[6];
        for (int r = 0; r < 6; ++r) bx[r] = boxes->data() + r * n_faces;
#pragma omp parallel for
        for (ptrdiff_t f = 0; f < n_faces; ++f) {
            for (int d = 0; d < 3; ++d) {
                real_t lo = INFINITY, hi = -INFINITY;
                for (int j = 0; j < 3; ++j) {
                    lo = std::min(lo, x[3 * map[fv[j][f]] + d]);
                    hi = std::max(hi, x[3 * map[fv[j][f]] + d]);
                }
                bx[d][f]     = lo;
                bx[3 + d][f] = hi;
            }
        }
        const int axis = sccd::choose_axis<real_t>(n_faces, bx);

        auto          order = create_host_buffer<idx_t>(n_faces);
        idx_t* const  ord   = order->data();
        real_t        width = 0;
        for (ptrdiff_t f = 0; f < n_faces; ++f) {
            ord[f] = (idx_t)f;
            width  = std::max(width, bx[3 + axis][f] - bx[axis][f]);
        }

        const real_t* const fm = bx[axis];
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

            const ptrdiff_t begin = std::lower_bound(sm, sm + n_faces, elo[axis] - width) - sm;
            for (ptrdiff_t i = begin; i < n_faces && sm[i] <= ehi[axis]; ++i) {
                const idx_t f  = ord[i];
                const idx_t fa = map[fv[0][f]], fb = map[fv[1][f]], fc = map[fv[2][f]];
                if (fa == a || fa == b || fb == a || fb == b || fc == a || fc == b) continue;

                bool overlap = true;
                for (int d = 0; d < 3 && overlap; ++d) overlap = !(bx[3 + d][f] < elo[d] || bx[d][f] > ehi[d]);

                if (overlap && al_segment_crosses_triangle(P, Q, &x[3 * fa], &x[3 * fb], &x[3 * fc], tol)) count++;
            }
        }

        *n_crossings = count;
        *n_inverted  = impl.body->count_inverted(x);
        return SFEM_SUCCESS;
    }

    // ---------------------------------------------------------------------------------------- checkpoints

    // Version 2 ckpt.bin (al_twist_io.py), little endian: int version, int step, real_t t, int n_dofs, x[n_dofs],
    // v[n_dofs], int K, kind[K], first[K], second[K] (int32), lambda[K], lambda_t[3][K], gamma[K] (real_t)

    int ALSelfContact::write_checkpoint(const char* const                 path,
                                        const int                         step,
                                        const real_t                      t,
                                        const real_t* const SFEM_RESTRICT x,
                                        const real_t* const SFEM_RESTRICT v) const {
        const auto&    impl = *impl_;
        const ALPairs& P    = *impl.pairs;
        const size_t   n    = (size_t)impl.n_dofs(), K = (size_t)P.size;

        CheckpointOptions o;
        o.path  = smesh::Path(path);
        o.keep  = 2;
        o.async = false;
        auto c  = Checkpoint::create(Communicator::self(), o, step, t);
        if (!c) return SFEM_FAILURE;
        const auto host = MEMORY_SPACE_HOST;
        int        err  = c->put_numbers("al", {{"n_dofs", (double)n}, {"n_pairs", (double)K}});
        err             = err || c->put_bytes("x", x, n * sizeof(real_t), host) || c->put_bytes("v", v, n * sizeof(real_t), host);
        err             = err || c->put_bytes("al.kind", P.kind->data(), K * sizeof(int), host);
        err             = err || c->put_bytes("al.first", P.first->data(), K * sizeof(idx_t), host);
        err             = err || c->put_bytes("al.second", P.second->data(), K * sizeof(idx_t), host);
        err             = err || c->put_bytes("al.lambda", P.lambda->data(), K * sizeof(real_t), host);
        for (int d = 0; d < 3; ++d) {
            err = err || c->put_bytes("al.lambda_t" + std::to_string(d), P.lambda_t->data()[d], K * sizeof(real_t), host);
        }
        err = err || c->put_bytes("al.gamma", P.gamma->data(), K * sizeof(real_t), host);
        // The scheme's state (older solutions and velocities of a multistep method), if it saves one
        const bool scheme = !err && impl.scheme->write_state(*c) == SFEM_SUCCESS;
        if (!scheme && !err) fprintf(stderr, "ALSelfContact: the time scheme saves no state; a restart restarts it from (x, v)\n");
        if (err || c->write() != SFEM_SUCCESS) return SFEM_FAILURE;
        return c->finish();
    }

    int ALSelfContact::read_checkpoint(const char* const path,
                                       int* const        step,
                                       real_t* const     t,
                                       real_t* const     x,
                                       real_t* const     v) {
        auto&     impl = *impl_;
        const int n    = (int)impl.n_dofs();
        int       K    = 0;
        std::shared_ptr<ALPairs> P;
        bool                     restored = false;

        FILE* legacy = smesh::Path(path).is_dir() ? nullptr : fopen(path, "rb");
        int   version = 0;
        if (legacy && (fread(&version, sizeof(int), 1, legacy) != 1 || (version != 2 && version != 3))) {
            fclose(legacy);
            legacy = nullptr;
        }
        if (legacy) {
            // Version 2: without the scheme's state
            auto get = [legacy](void* const data, const size_t bytes) { return bytes == 0 || fread(data, 1, bytes, legacy) == bytes; };
            int  nn  = 0;
            bool ok  = get(step, sizeof(int)) && get(t, sizeof(real_t)) && get(&nn, sizeof(int)) && nn == n;
            ok       = ok && get(x, n * sizeof(real_t)) && get(v, n * sizeof(real_t)) && get(&K, sizeof(int));
            if (ok) {
                P  = ALPairs::create(K);
                ok = get(P->kind->data(), K * sizeof(int)) && get(P->first->data(), K * sizeof(idx_t)) &&
                     get(P->second->data(), K * sizeof(idx_t)) && get(P->lambda->data(), K * sizeof(real_t));
                for (int d = 0; d < 3; ++d) ok = ok && get(P->lambda_t->data()[d], K * sizeof(real_t));
                ok = ok && get(P->gamma->data(), K * sizeof(real_t));
            }
            // Version 3 (al_twist before sfem_Checkpoint): then int scheme and, if 1, BDF2Scheme's state as its
            // stream writer put it: named numbers (uint64 count; uint64 length, name, double each), then u_n,
            // u_nm1, v_n, v_nm1 (uint64 bytes, the bytes each)
            static const char* const bdf2_names[4] = {"bdf2.u_n", "bdf2.u_nm1", "bdf2.v_n", "bdf2.v_nm1"};
            int                      scheme        = 0;
            std::map<std::string, double> bdf2_numbers;
            SharedBuffer<real_t>          bdf2[4];
            ok = ok && (version == 2 || get(&scheme, sizeof(int)));
            if (ok && scheme) {
                uint64_t count = 0;
                ok             = get(&count, sizeof(count)) && count <= 64;
                for (uint64_t i = 0; ok && i < count; ++i) {
                    uint64_t length = 0;
                    double   value  = 0;
                    ok              = get(&length, sizeof(length)) && length <= 4096;
                    std::string name(ok ? length : 0, '\0');
                    ok = ok && get(name.data(), length) && get(&value, sizeof(value));
                    if (ok) bdf2_numbers[name] = value;
                }
                ok = ok && bdf2_numbers.count("real_bytes") && bdf2_numbers["real_bytes"] == (double)sizeof(real_t);
                for (int i = 0; ok && i < 4; ++i) {
                    uint64_t bytes = 0;
                    bdf2[i]        = create_host_buffer<real_t>(n);
                    ok             = get(&bytes, sizeof(bytes)) && bytes == n * sizeof(real_t) && get(bdf2[i]->data(), bytes);
                }
            }
            fclose(legacy);
            if (!ok) SFEM_ERROR("ALSelfContact: %s is not a version 2 or 3 checkpoint of this mesh\n", path);
            if (scheme) {
                // Into a checkpoint of its own beside the file, which the scheme reads as any other
                CheckpointOptions o;
                o.path  = smesh::Path(std::string(path) + ".bdf2");
                o.keep  = 1;
                o.async = false;
                auto w  = Checkpoint::create(Communicator::self(), o, *step, *t);
                int  err = !w;
                if (w) {
                    double dt_n = 0, started = 0;
                    err = checkpoint_number(bdf2_numbers, "dt_n", &dt_n) || checkpoint_number(bdf2_numbers, "started", &started);
                    err = err || w->put_numbers("bdf2", {{"dt_n", dt_n}, {"started", started}});
                    for (int i = 0; i < 4; ++i) err = err || w->put(bdf2_names[i], bdf2[i]);
                    err = err || w->write() || w->finish();
                }
                auto r = err ? nullptr : Checkpoint::open(Communicator::self(), o.path);
                if (!r || impl.scheme->read_state(*r) != SFEM_SUCCESS) {
                    SFEM_ERROR("ALSelfContact: the time scheme's state in %s does not fit this run\n", path);
                }
                r->file().remove();
                (o.path / "latest").remove();
                o.path.remove();
                restored = true;
            }
        } else {
            auto c = Checkpoint::open(Communicator::self(), smesh::Path(path));
            if (!c) SFEM_ERROR("ALSelfContact: no checkpoint in %s\n", path);
            std::map<std::string, double> numbers;
            double                        nd = 0, np = 0;
            if (c->get_numbers("al", numbers) || checkpoint_number(numbers, "n_dofs", &nd) || checkpoint_number(numbers, "n_pairs", &np) ||
                (int)nd != n) {
                SFEM_ERROR("ALSelfContact: %s is not a checkpoint of this mesh\n", c->file().c_str());
            }
            K               = (int)np;
            P               = ALPairs::create(K);
            const auto host = MEMORY_SPACE_HOST;
            int        err  = c->get_bytes("x", x, n * sizeof(real_t), host) || c->get_bytes("v", v, n * sizeof(real_t), host);
            err             = err || c->get_bytes("al.kind", P->kind->data(), K * sizeof(int), host);
            err             = err || c->get_bytes("al.first", P->first->data(), K * sizeof(idx_t), host);
            err             = err || c->get_bytes("al.second", P->second->data(), K * sizeof(idx_t), host);
            err             = err || c->get_bytes("al.lambda", P->lambda->data(), K * sizeof(real_t), host);
            for (int d = 0; d < 3; ++d) {
                err = err || c->get_bytes("al.lambda_t" + std::to_string(d), P->lambda_t->data()[d], K * sizeof(real_t), host);
            }
            err = err || c->get_bytes("al.gamma", P->gamma->data(), K * sizeof(real_t), host);
            if (err) SFEM_ERROR("ALSelfContact: cannot read %s\n", c->file().c_str());
            if (c->has("bdf2") || c->has("newmark.u_n") || c->has("backward_euler")) {
                if (impl.scheme->read_state(*c) != SFEM_SUCCESS) {
                    SFEM_ERROR("ALSelfContact: the time scheme's state in %s does not fit this run\n", c->file().c_str());
                }
                restored = true;
            }
            *step = (int)c->step();
            *t    = c->t();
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

        if (!restored && impl.scheme->set_carried_state(x, v, nullptr) != SFEM_SUCCESS) {
            SFEM_ERROR("ALSelfContact: the time scheme cannot be restarted from %s\n", path);
        }
        return SFEM_SUCCESS;
    }

}  // namespace sfem
