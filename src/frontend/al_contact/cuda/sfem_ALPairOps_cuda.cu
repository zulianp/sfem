// CUB's own NVTX ranges are NVTX 3, which cannot share a translation unit with the older NVTX
// SFEM's trace scopes include: they are turned off for CUB alone.
#define NVTX_DISABLE
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_run_length_encode.cuh>
#include <cub/device/device_scan.cuh>
#include <cub/device/device_select.cuh>
#undef NVTX_DISABLE

#include "sfem_ALPairOps_cuda.hpp"

#include "sfem_cuda_base.hpp"
#include "sfem_reduction_scratch_cuda.hpp"

#include <algorithm>
#include <climits>
#include <limits>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace sfem {

    namespace {

        constexpr int BLOCK = 256;

        // Kernels that write per item: enough blocks for one item per thread
        int grid_for(const ptrdiff_t n) { return (int)std::max<ptrdiff_t>(1, std::min<ptrdiff_t>((n + BLOCK - 1) / BLOCK, INT_MAX)); }

        // Reductions: the blocks depend on n alone, so the partial sums, and their sum, are the same every run
        int reduction_grid(const ptrdiff_t n) { return (int)std::max<ptrdiff_t>(1, std::min<ptrdiff_t>(1024, (n + BLOCK - 1) / BLOCK)); }

#define SFEM_AL_LOOP(i, n) for (ptrdiff_t i = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x; i < (n); i += (ptrdiff_t)blockDim.x * gridDim.x)

        struct Sum {
            static SFEM_HOST_DEVICE real_t op(const real_t a, const real_t b) { return a + b; }
        };
        struct Max {
            static SFEM_HOST_DEVICE real_t op(const real_t a, const real_t b) { return fmax(a, b); }
        };
        struct Min {
            static SFEM_HOST_DEVICE real_t op(const real_t a, const real_t b) { return fmin(a, b); }
        };

        /// The block's two values reduced (O0 on a, O1 on b) into partial[2 block], partial[2 block + 1]
        template <class O0, class O1>
        __device__ void block_reduce2(real_t a, real_t b, real_t* const partial) {
            __shared__ real_t c0[BLOCK], c1[BLOCK];
            const int         t = threadIdx.x;
            c0[t]               = a;
            c1[t]               = b;
            __syncthreads();
            for (int s = BLOCK / 2; s > 0; s /= 2) {
                if (t < s) {
                    c0[t] = O0::op(c0[t], c0[t + s]);
                    c1[t] = O1::op(c1[t], c1[t + s]);
                }
                __syncthreads();
            }
            if (t == 0) {
                partial[2 * blockIdx.x]     = c0[0];
                partial[2 * blockIdx.x + 1] = c1[0];
            }
        }

        /// Waits for the reduction's blocks (partials on the device) and finishes it on the host, in block order
        template <class O0, class O1>
        void finish2(const int blocks, const ReductionScratch<real_t>& scratch, const cudaStream_t s, real_t* const a, real_t* const b) {
            SFEM_CUDA_CHECK(cudaMemcpyAsync(scratch.host, scratch.device, 2 * blocks * sizeof(real_t), cudaMemcpyDeviceToHost, s));
            SFEM_CUDA_CHECK(cudaStreamSynchronize(s));
            real_t ra = scratch.host[0], rb = scratch.host[1];
            for (int k = 1; k < blocks; ++k) {
                ra = O0::op(ra, scratch.host[2 * k]);
                rb = O1::op(rb, scratch.host[2 * k + 1]);
            }
            *a = ra;
            *b = rb;
        }

        // ---------------------------------------------------------------------------------------- pairs

        __global__ void copy_pairs_kernel(const ALPairsView from, const ALPairsView to) {
            SFEM_AL_LOOP(i, from.size) {
                to.kind[i]   = from.kind[i];
                to.first[i]  = from.first[i];
                to.second[i] = from.second[i];
                to.lambda[i] = from.lambda[i];
                for (int d = 0; d < 3; ++d) to.lambda_t[d][i] = from.lambda_t[d][i];
                to.gamma[i] = from.gamma[i];
            }
        }

        __global__ void linearise_kernel(const ALPairsView pairs, const ALSurfaceView s, const real_t* const X, const real_t* const x, const real_t delta, const ALLinView lin) {
            SFEM_AL_LOOP(i, pairs.size) { al_linearise_pair(pairs, s, X, x, delta, lin, i); }
        }

        template <int NPP>
        __global__ void energy_kernel(const ALLinView     lin,
                                      const real_t        mu,
                                      const real_t        friction,
                                      const real_t* const x,
                                      const real_t* const xn,
                                      const real_t* const y,
                                      real_t* const       partial) {
            real_t e = 0;
            SFEM_AL_LOOP(i, lin.size) { al_energy_add<NPP>(lin, i, mu, friction, x, xn, y, &e); }
            block_reduce2<Sum, Sum>(e, 0, partial);
        }

        template <int NPP>
        __global__ void forces_kernel(const ALLinView     lin,
                                      const real_t        mu,
                                      const real_t        friction,
                                      const bool          all_pairs,
                                      const real_t* const x,
                                      const real_t* const xn,
                                      const real_t* const y,
                                      real_t* const       F,
                                      real_t* const       M3) {
            SFEM_AL_LOOP(i, lin.size) { al_force_pair<NPP>(lin, i, mu, friction, all_pairs, x, xn, y, &F[3 * i], M3 ? &M3[9 * i] : nullptr); }
        }

        __global__ void gather_forces_kernel(const ALLinView lin, const ALSlotsView slots, const real_t* const F, real_t* const g) {
            const int npp = lin.npp;
            SFEM_AL_LOOP(k, slots.rows) {
                const idx_t i      = slots.nodes[k];
                real_t      acc[3] = {g[3 * i], g[3 * i + 1], g[3 * i + 2]};
                for (count_t q = slots.ptr[k]; q < slots.ptr[k + 1]; ++q) {
                    const idx_t  pp = slots.slot[q] / npp, a = slots.slot[q] % npp;
                    const real_t w  = lin.w[a][pp];
                    for (int d = 0; d < 3; ++d) acc[d] += w * F[3 * pp + d];
                }
                for (int d = 0; d < 3; ++d) g[3 * i + d] = acc[d];
            }
        }

        // y_i += sum over node i's slots (pair p, slot a) of w_a M3_p sum_b w_b x_b, the free dofs only. Each
        // slot forms its pair's M3_p sum_b w_b x_b itself (npp times a pair's 9 flops and npp loads, against a
        // second kernel and the pairs' u through memory): the same operations, in the same order, as the
        // pair's product formed once, so the same bits.
        // The first pair_blocks blocks take the slot rows; the rest copy x into y on the listed fixed dofs, which
        // the slot rows never write (they add on free dofs only), so one launch does both.
        template <int NPP>
        __global__ void pair_apply_kernel(const ALLinView     lin,
                                          const ALSlotsView   slots,
                                          const real_t* const M3,
                                          const char* const   fixed,
                                          const idx_t* const  fixed_dofs,
                                          const ptrdiff_t     n_fixed_dofs,
                                          const int           pair_blocks,
                                          const real_t* const x,
                                          real_t* const       y) {
            if ((int)blockIdx.x >= pair_blocks) {
                const ptrdiff_t stride = (ptrdiff_t)blockDim.x * (gridDim.x - pair_blocks);
                for (ptrdiff_t i = (ptrdiff_t)(blockIdx.x - pair_blocks) * blockDim.x + threadIdx.x; i < n_fixed_dofs; i += stride) {
                    const idx_t d = fixed_dofs[i];
                    y[d]          = x[d];
                }
                return;
            }
            for (ptrdiff_t k = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x; k < slots.rows; k += (ptrdiff_t)blockDim.x * pair_blocks) {
                real_t acc[3] = {0, 0, 0};
                for (count_t q = slots.ptr[k]; q < slots.ptr[k + 1]; ++q) {
                    const idx_t pp = slots.slot[q] / NPP, a = slots.slot[q] % NPP;
                    real_t      s[3] = {0, 0, 0};
                    for (int b = 0; b < NPP; ++b) {
                        const idx_t  j = lin.nodes[b][pp];
                        const real_t w = lin.w[b][pp];
                        for (int d = 0; d < 3; ++d)
                            if (!fixed[3 * j + d]) s[d] += w * x[3 * j + d];
                    }
                    const real_t* const m = &M3[9 * pp];
                    const real_t        w = lin.w[a][pp];
                    for (int d = 0; d < 3; ++d) acc[d] += w * (m[3 * d] * s[0] + m[3 * d + 1] * s[1] + m[3 * d + 2] * s[2]);
                }
                const idx_t i = slots.nodes[k];
                for (int d = 0; d < 3; ++d)
                    if (!fixed[3 * i + d]) y[3 * i + d] += acc[d];
            }
        }

        // The symmetric 3 x 3 block's entries (xx xy xz yy yz zz) in the full matrix
        __device__ const int SYM_ROW[6] = {0, 0, 0, 1, 1, 2};
        __device__ const int SYM_COL[6] = {0, 1, 2, 1, 2, 2};

        __global__ void block_diag_pairs_kernel(const ALLinView lin, const ALSlotsView slots, const real_t* const M3, real_t* const D) {
            const int npp = lin.npp;
            SFEM_AL_LOOP(k, slots.rows) {
                const idx_t a    = slots.nodes[k];
                real_t      B[9] = {0};
                for (int s = 0; s < 6; ++s) B[3 * SYM_ROW[s] + SYM_COL[s]] = B[3 * SYM_COL[s] + SYM_ROW[s]] = D[6 * a + s];
                for (count_t e = slots.ptr[k]; e < slots.ptr[k + 1]; ++e) {
                    const idx_t  pc = slots.slot[e] / npp, l = slots.slot[e] % npp;
                    const real_t ww = lin.w[l][pc] * lin.w[l][pc];
                    for (int i = 0; i < 9; ++i) B[i] += ww * M3[9 * pc + i];
                }
                for (int s = 0; s < 6; ++s) D[6 * a + s] = B[3 * SYM_ROW[s] + SYM_COL[s]];
            }
        }

        __global__ void block_diag_positive_kernel(const ptrdiff_t n_nodes, real_t* const D) {
            SFEM_AL_LOOP(a, n_nodes) al_make_positive_definite(&D[6 * a]);
        }

        __global__ void block_diag_extract_kernel(const ptrdiff_t      n_nodes,
                                                  const count_t* const rowptr,
                                                  const idx_t* const   colidx,
                                                  const float* const   values,
                                                  real_t* const        D) {
            SFEM_AL_LOOP(a, n_nodes) {
                for (count_t q = rowptr[a]; q < rowptr[a + 1]; ++q) {
                    if (colidx[q] != (idx_t)a) continue;
                    for (int s = 0; s < 6; ++s) D[6 * a + s] = values[9 * (ptrdiff_t)q + 3 * SYM_ROW[s] + SYM_COL[s]];
                    break;
                }
            }
        }

        __global__ void block_diag_add_diagonal_kernel(const ptrdiff_t n_nodes, const real_t* const diag, real_t* const D) {
            SFEM_AL_LOOP(a, n_nodes) {
                D[6 * a] += diag[3 * a];
                D[6 * a + 3] += diag[3 * a + 1];
                D[6 * a + 5] += diag[3 * a + 2];
            }
        }

        __global__ void block_diag_fixed_kernel(const ptrdiff_t n_nodes, const char* const fixed, real_t* const D) {
            SFEM_AL_LOOP(a, n_nodes) {
                if (!(fixed[3 * a] || fixed[3 * a + 1] || fixed[3 * a + 2])) continue;
                real_t B[9];
                for (int s = 0; s < 6; ++s) B[3 * SYM_ROW[s] + SYM_COL[s]] = B[3 * SYM_COL[s] + SYM_ROW[s]] = D[6 * a + s];
                for (int i = 0; i < 3; ++i) {
                    if (!fixed[3 * a + i]) continue;
                    for (int k = 0; k < 3; ++k) B[3 * i + k] = B[3 * k + i] = 0;
                    B[4 * i] = 1;
                }
                for (int s = 0; s < 6; ++s) D[6 * a + s] = B[3 * SYM_ROW[s] + SYM_COL[s]];
            }
        }

        __global__ void update_multipliers_kernel(const ALLinView     lin,
                                                  const real_t        mu,
                                                  const real_t        friction,
                                                  const real_t* const x,
                                                  const real_t* const xn,
                                                  const real_t* const y,
                                                  int* const          active,
                                                  real_t* const       partial) {
            real_t mn = 0, mt = 0;
            SFEM_AL_LOOP(i, lin.size) {
                real_t a, b;
                active[i] = al_update_multipliers_pair(lin, i, mu, friction, x, xn, y, &a, &b);
                mn        = fmax(mn, a);
                mt        = fmax(mt, b);
            }
            block_reduce2<Max, Max>(mn, mt, partial);
        }

        __global__ void store_multipliers_kernel(const ALLinView lin, const int* const active, const real_t Gamma, const ALPairsView pairs) {
            SFEM_AL_LOOP(i, lin.size) { al_store_multipliers_pair(lin, i, active[i], Gamma, pairs); }
        }

        __global__ void gap_stats_kernel(const ALLinView     lin,
                                         const int* const    active,
                                         const real_t* const x,
                                         const real_t* const xn,
                                         const real_t* const y,
                                         real_t* const       partial) {
            real_t na = 0, m = 0;
            SFEM_AL_LOOP(i, lin.size) {
                na += active[i];
                real_t c, s1, s2;
                al_gap_and_slip(lin, i, x, xn, y, &c, &s1, &s2);
                m = fmin(m, c);
            }
            block_reduce2<Sum, Min>(na, m, partial);
        }

        template <int HEX8>
        __global__ void det_kernel(const ptrdiff_t           n_elements,
                                   const idx_t* const* const elements,
                                   const real_t* const       Dinv,
                                   const real_t* const       X,
                                   const real_t* const       x,
                                   real_t* const             partial) {
            real_t m = INFINITY, inv = 0;
            SFEM_AL_LOOP(e, n_elements) {
                const real_t J = HEX8 ? al_det_hex8(e, elements, X, x) : al_det_tet4(e, elements, Dinv, X, x);
                m              = fmin(m, J);
                inv += !(J > 0);
            }
            block_reduce2<Min, Sum>(m, inv, partial);
        }

        __global__ void surface_positions_kernel(const ptrdiff_t      n,
                                                 const idx_t* const   map,
                                                 const real_t* const  X,
                                                 const real_t* const  x0,
                                                 const real_t* const  x1,
                                                 real_t* const* const p0,
                                                 real_t* const* const p1) {
            SFEM_AL_LOOP(i, n) {
                const idx_t b = map[i];
                for (int d = 0; d < 3; ++d) {
                    p0[d][i] = X[3 * b + d] + x0[3 * b + d];
                    p1[d][i] = X[3 * b + d] + x1[3 * b + d];
                }
            }
        }

        __global__ void max_abs_kernel(const ptrdiff_t n, const real_t* const x, real_t* const partial) {
            real_t m = 0;
            SFEM_AL_LOOP(i, n) { m = fmax(m, fabs(x[i])); }
            block_reduce2<Max, Max>(m, 0, partial);
        }

        __global__ void max_distance_kernel(const ptrdiff_t n, const real_t* const z, const real_t* const x, real_t* const partial) {
            real_t m = 0;
            SFEM_AL_LOOP(v, n) {
                const real_t a = z[3 * v] - x[3 * v], b = z[3 * v + 1] - x[3 * v + 1], c = z[3 * v + 2] - x[3 * v + 2];
                m              = fmax(m, a * a + b * b + c * c);
            }
            block_reduce2<Max, Max>(m, 0, partial);
        }

        __global__ void max_abs_diff_kernel(const ptrdiff_t n, const real_t* const a, const real_t* const b, real_t* const partial) {
            real_t m = 0;
            SFEM_AL_LOOP(i, n) { m = fmax(m, fabs(a[i] - b[i])); }
            block_reduce2<Max, Max>(m, 0, partial);
        }

        __global__ void move_toward_kernel(const ptrdiff_t n, real_t* const x, const real_t* const xh, const real_t alpha, real_t* const partial) {
            real_t m = 0;
            SFEM_AL_LOOP(i, n) {
                x[i] += alpha * (xh[i] - x[i]);
                m = fmax(m, fabs(xh[i] - x[i]));
            }
            block_reduce2<Max, Max>(m, 0, partial);
        }

        __global__ void secant_kernel(const ptrdiff_t n, const real_t* const d, const real_t* const dp, real_t* const partial) {
            real_t num = 0, den = 0;
            SFEM_AL_LOOP(i, n) {
                num += (d[i] - dp[i]) * dp[i];
                den += dp[i] * dp[i];
            }
            block_reduce2<Sum, Sum>(num, den, partial);
        }

        __global__ void zero_fixed_norm_kernel(const ptrdiff_t n, const char* const fixed, real_t* const g, real_t* const partial) {
            real_t s = 0;
            SFEM_AL_LOOP(i, n) {
                if (fixed[i]) g[i] = 0;
                s += g[i] * g[i];
            }
            block_reduce2<Sum, Sum>(s, 0, partial);
        }

        __global__ void copy_fixed_kernel(const ptrdiff_t n, const char* const fixed, const real_t* const x, real_t* const y) {
            SFEM_AL_LOOP(i, n) {
                if (fixed[i]) y[i] = x[i];
            }
        }

        __global__ void eliminate_fixed_bsr_kernel(const ptrdiff_t      n_nodes,
                                                   const count_t* const rowptr,
                                                   const idx_t* const   colidx,
                                                   const char* const    fixed,
                                                   float* const         values) {
            SFEM_AL_LOOP(a, n_nodes) {
                const char fa[3] = {fixed[3 * a], fixed[3 * a + 1], fixed[3 * a + 2]};
                for (count_t k = rowptr[a]; k < rowptr[a + 1]; ++k) {
                    const idx_t b     = colidx[k];
                    const char  fb[3] = {fixed[3 * b], fixed[3 * b + 1], fixed[3 * b + 2]};
                    if (!(fa[0] | fa[1] | fa[2] | fb[0] | fb[1] | fb[2])) continue;
                    float* const v = &values[9 * k];
                    for (int d1 = 0; d1 < 3; ++d1)
                        for (int d2 = 0; d2 < 3; ++d2)
                            if (fa[d1] || fb[d2]) v[3 * d1 + d2] = (a == b && d1 == d2) ? 1.f : 0.f;
                }
            }
        }

        __global__ void fixed_from_values_kernel(const ptrdiff_t n, const real_t* const constrained, char* const fixed) {
            SFEM_AL_LOOP(i, n) { fixed[i] = constrained[i] != 0; }
        }

        __global__ void max_block_diagonal_kernel(const ptrdiff_t n, const real_t* const D, real_t* const partial) {
            real_t m = 0;
            SFEM_AL_LOOP(a, n) { m = fmax(m, fmax(D[6 * a], fmax(D[6 * a + 3], D[6 * a + 5]))); }
            block_reduce2<Max, Max>(m, 0, partial);
        }

        __global__ void min_max_kernel(const ptrdiff_t n, const real_t* const x, const real_t lo, const real_t hi, real_t* const partial) {
            real_t a = lo, b = hi;
            SFEM_AL_LOOP(i, n) {
                a = fmin(a, x[i]);
                b = fmax(b, x[i]);
            }
            block_reduce2<Min, Max>(a, b, partial);
        }

        __global__ void count_positive_kernel(const ptrdiff_t n, const real_t* const x, real_t* const partial) {
            real_t c = 0;
            SFEM_AL_LOOP(i, n) { c += x[i] > 0; }
            block_reduce2<Sum, Sum>(c, 0, partial);
        }

        // ---------------------------------------------------------------------------------------- node slots

        using ukey_t = std::make_unsigned_t<idx_t>;
        static_assert(sizeof(ukey_t) == sizeof(idx_t), "the slots' sort keys are the nodes' bits");

        /// Entry e = npp q + a: key its node (n_nodes, past every node, where the slot repeats the pair's
        /// first node), value the slot e
        __global__ void slot_entries_kernel(const ALLinView lin, const ukey_t sentinel, ukey_t* const keys, idx_t* const vals) {
            const int       npp = lin.npp;
            const ptrdiff_t E   = npp * lin.size;
            SFEM_AL_LOOP(e, E) {
                const ptrdiff_t q = e / npp;
                const int       a = (int)(e % npp);
                const idx_t     v = lin.nodes[a][q];
                keys[e]           = a > 0 && v == lin.nodes[0][q] ? sentinel : (ukey_t)v;
                vals[e]           = (idx_t)e;
            }
        }

        /// info: the runs (less the sentinel's) and the entries in them
        __global__ void slot_runs_kernel(const ptrdiff_t E, const ukey_t sentinel, const ukey_t* const unique, const int* const counts, const int* const n_runs, long long* const info) {
            if (blockIdx.x || threadIdx.x) return;
            const int  runs = *n_runs;
            const bool tail = runs > 0 && unique[runs - 1] == sentinel;
            info[0]         = runs - (tail ? 1 : 0);
            info[1]         = E - (tail ? counts[runs - 1] : 0);
        }

        // ---------------------------------------------------------------------------------------- impacts

        __global__ void impact_flags_kernel(const ALSurfaceView s,
                                            const ptrdiff_t     n_vf,
                                            const idx_t* const  v,
                                            const idx_t* const  f,
                                            const real_t* const vf_toi,
                                            const ptrdiff_t     n_ee,
                                            const idx_t* const  e0,
                                            const idx_t* const  e1,
                                            const real_t* const ee_toi,
                                            const ALTypedImpacts typed,
                                            int* const          flags) {
            SFEM_AL_LOOP(c, n_vf + n_ee + typed.n) {
                if (c < n_vf) {
                    flags[c] = al_vertex_face_impact(s, v[c], f[c], vf_toi[c]);
                } else if (c < n_vf + n_ee) {
                    const ptrdiff_t i = c - n_vf;
                    flags[c]          = al_edge_edge_impact(s, e0[i], e1[i], ee_toi[i]);
                } else {
                    const ptrdiff_t i = c - n_vf - n_ee;
                    flags[c]          = al_typed_impact(s, typed.kind[i], typed.first[i], typed.second[i], typed.toi[i]);
                }
            }
        }

        __global__ void impact_scatter_kernel(const ptrdiff_t     n_vf,
                                              const idx_t* const  v,
                                              const idx_t* const  f,
                                              const real_t* const vf_toi,
                                              const ptrdiff_t     n_ee,
                                              const idx_t* const  e0,
                                              const idx_t* const  e1,
                                              const real_t* const ee_toi,
                                              const ALTypedImpacts typed,
                                              const int* const    flags,
                                              const int* const    pos,
                                              int* const          kind,
                                              idx_t* const        first,
                                              idx_t* const        second,
                                              real_t* const       toi,
                                              long long* const    count) {
            const ptrdiff_t N = n_vf + n_ee + typed.n;
            SFEM_AL_LOOP(c, N) {
                if (c == N - 1) *count = (long long)pos[c] + flags[c];
                if (!flags[c]) continue;
                const int p = pos[c];
                if (c < n_vf) {
                    kind[p]   = ALPairs::VERTEX_FACE;
                    first[p]  = v[c];
                    second[p] = f[c];
                    toi[p]    = vf_toi[c];
                } else if (c < n_vf + n_ee) {
                    const ptrdiff_t i = c - n_vf;
                    kind[p]           = ALPairs::EDGE_EDGE;
                    first[p]          = e0[i] < e1[i] ? e0[i] : e1[i];
                    second[p]         = e0[i] < e1[i] ? e1[i] : e0[i];
                    toi[p]            = ee_toi[i];
                } else {
                    const ptrdiff_t i = c - n_vf - n_ee;
                    kind[p]           = typed.kind[i];
                    first[p]          = typed.first[i];
                    second[p]         = typed.second[i];
                    toi[p]            = typed.toi[i];
                }
            }
        }

        // ---------------------------------------------------------------------------------------- active set

        // A pair's key: (kind, first, second) in 2 + 31 + 31 bits, ordered as al_key_less (KEY_NONE is kind 3
        // with both ids 2^31 - 1, which no pair has)
        constexpr unsigned long long KEY_NONE = ~0ull;

        SFEM_HOST_DEVICE SFEM_INLINE unsigned long long pair_key(const int kind, const idx_t first, const idx_t second) {
            return ((unsigned long long)kind << 62) | ((unsigned long long)first << 31) | (unsigned long long)second;
        }

        /// The keys below `key` in the sorted keys[0, n)
        __device__ ptrdiff_t keys_below(const unsigned long long* const keys, const ptrdiff_t n, const unsigned long long key) {
            ptrdiff_t lo = 0, hi = n;
            while (lo < hi) {
                const ptrdiff_t mid = (lo + hi) / 2;
                if (keys[mid] < key) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }

        __global__ void fill_kernel(const ptrdiff_t n, const real_t value, real_t* const x) {
            SFEM_AL_LOOP(i, n) { x[i] = value; }
        }

        /// The earliest time of a vertex: toi >= 0, so its bits order as the value
        __device__ void atomic_min_toi(real_t* const at, const real_t t) {
            if constexpr (sizeof(real_t) == 8) {
                atomicMin((unsigned long long*)at, (unsigned long long)__double_as_longlong((double)t));
            } else {
                atomicMin((unsigned int*)at, (unsigned int)__float_as_int((float)t));
            }
        }

        __global__ void fresh_kernel(const ALPairsView  old,
                                     const ALSurfaceView s,
                                     const ptrdiff_t     n,
                                     const int* const    kind,
                                     const idx_t* const  first,
                                     const idx_t* const  second,
                                     const real_t* const toi,
                                     char* const         fresh,
                                     real_t* const       vt) {
            const int npp = s.nodes_per_pair();
            SFEM_AL_LOOP(c, n) {
                const ptrdiff_t at = al_pairs_find(old, kind[c], first[c], second[c]);
                fresh[c]           = at < 0;
                if (!fresh[c]) {
                    // Colliding again: full weight, so that the merge keeps it (lambda kept); repeats write the same
                    old.gamma[at] = 1;
                    continue;
                }
                idx_t v[AL_MAX_PAIR_NODES];
                al_pair_vertices(s, kind[c], first[c], second[c], v);
                for (int j = 0; j < npp; ++j) atomic_min_toi(&vt[v[j]], toi[c]);
            }
        }

        __global__ void taken_keys_kernel(const ALSurfaceView       s,
                                          const ptrdiff_t           n,
                                          const int* const          kind,
                                          const idx_t* const        first,
                                          const idx_t* const        second,
                                          const real_t* const       toi,
                                          const char* const         fresh,
                                          const real_t* const       vt,
                                          const bool                all_impacts,
                                          unsigned long long* const keys) {
            const int npp = s.nodes_per_pair();
            SFEM_AL_LOOP(c, n) {
                bool earliest = false;
                if (fresh[c]) {
                    idx_t v[AL_MAX_PAIR_NODES];
                    al_pair_vertices(s, kind[c], first[c], second[c], v);
                    earliest = all_impacts;
                    for (int j = 0; j < npp; ++j) earliest = earliest || toi[c] <= vt[v[j]];
                }
                keys[c] = earliest ? pair_key(kind[c], first[c], second[c]) : KEY_NONE;
            }
        }

        __global__ void kept_flags_kernel(const ALPairsView old, int* const flags) {
            SFEM_AL_LOOP(i, old.size) { flags[i] = old.gamma[i] >= real_t(0.01); }
        }

        __global__ void kept_keys_kernel(const ALPairsView old, const int* const flags, const int* const pos, unsigned long long* const keys) {
            SFEM_AL_LOOP(i, old.size) {
                if (flags[i]) keys[pos[i]] = pair_key(old.kind[i], old.first[i], old.second[i]);
            }
        }

        /// info: the joining pairs (unique keys less KEY_NONE) and the kept ones
        __global__ void merge_counts_kernel(const unsigned long long* const unique,
                                            const int* const                n_unique,
                                            const ptrdiff_t                 n_old,
                                            const int* const                flags,
                                            const int* const                pos,
                                            long long* const                info) {
            if (blockIdx.x || threadIdx.x) return;
            const int u = n_unique ? *n_unique : 0;
            info[0]     = u - (u > 0 && unique[u - 1] == KEY_NONE ? 1 : 0);
            info[1]     = n_old > 0 ? (long long)pos[n_old - 1] + flags[n_old - 1] : 0;
        }

        __global__ void merge_old_kernel(const ALPairsView               old,
                                         const int* const                flags,
                                         const int* const                pos,
                                         const unsigned long long* const fresh_keys,
                                         const ptrdiff_t                 n_fresh,
                                         const ALPairsView               out) {
            SFEM_AL_LOOP(i, old.size) {
                if (!flags[i]) continue;
                const ptrdiff_t m = pos[i] + keys_below(fresh_keys, n_fresh, pair_key(old.kind[i], old.first[i], old.second[i]));
                out.kind[m]       = old.kind[i];
                out.first[m]      = old.first[i];
                out.second[m]     = old.second[i];
                out.lambda[m]     = old.lambda[i];
                for (int d = 0; d < 3; ++d) out.lambda_t[d][m] = old.lambda_t[d][i];
                out.gamma[m] = old.gamma[i];
            }
        }

        __global__ void merge_fresh_kernel(const unsigned long long* const fresh_keys,
                                           const ptrdiff_t                 n_fresh,
                                           const unsigned long long* const kept_keys,
                                           const ptrdiff_t                 n_kept,
                                           const ALPairsView               out) {
            SFEM_AL_LOOP(j, n_fresh) {
                const unsigned long long key = fresh_keys[j];
                const ptrdiff_t          m   = j + keys_below(kept_keys, n_kept, key);
                out.kind[m]                  = (int)(key >> 62);
                out.first[m]                 = (idx_t)((key >> 31) & 0x7fffffffull);
                out.second[m]                = (idx_t)(key & 0x7fffffffull);
                out.lambda[m]                = 0;
                for (int d = 0; d < 3; ++d) out.lambda_t[d][m] = 0;
                out.gamma[m] = 1;
            }
        }


        cudaStream_t as_stream(void* const stream) { return (cudaStream_t)stream; }

        /// Two counts back from the device (the stream waited for)
        void read_info(const long long* const d_info, long long* const info, const cudaStream_t s) {
            SFEM_CUDA_CHECK(cudaMemcpyAsync(info, d_info, 2 * sizeof(long long), cudaMemcpyDeviceToHost, s));
            SFEM_CUDA_CHECK(cudaStreamSynchronize(s));
        }

        template <typename T>
        T* slot_of(ALDeviceScratch& scratch, const int slot, const ptrdiff_t n) {
            return (T*)scratch.get(slot, std::max<ptrdiff_t>(n, 1) * sizeof(T));
        }

        // ------------------------------------------------------------------------------- intersections

        // The faces' boxes at X + u, SoA in bx: rows 0..2 the lower corner, 3..5 the upper
        __global__ void face_boxes_kernel(const ALSurfaceView s, const ptrdiff_t n_faces, const real_t* const X, const real_t* const u, real_t* const bx) {
            const int nf = s.face_nodes;
            SFEM_AL_LOOP(fc, n_faces) {
                for (int d = 0; d < 3; ++d) {
                    real_t lo = INFINITY, hi = -INFINITY;
                    for (int j = 0; j < nf; ++j) {
                        const idx_t  a = s.to_body[s.faces[j][fc]];
                        const real_t v = X[3 * a + d] + u[3 * a + d];
                        lo             = fmin(lo, v);
                        hi             = fmax(hi, v);
                    }
                    bx[d * n_faces + fc]       = lo;
                    bx[(3 + d) * n_faces + fc] = hi;
                }
            }
        }

        // Sum and sum of squares of the boxes' centres along one axis (lo, hi: its rows)
        __global__ void centre_moments_kernel(const ptrdiff_t n, const real_t* const lo, const real_t* const hi, real_t* const partial) {
            real_t a = 0, b = 0;
            SFEM_AL_LOOP(i, n) {
                const real_t c = (lo[i] + hi[i]) / 2;
                a += c;
                b += c * c;
            }
            block_reduce2<Sum, Sum>(a, b, partial);
        }

        __global__ void widest_kernel(const ptrdiff_t n, const real_t* const lo, const real_t* const hi, real_t* const partial) {
            real_t m = 0;
            SFEM_AL_LOOP(i, n) { m = fmax(m, hi[i] - lo[i]); }
            block_reduce2<Max, Max>(m, m, partial);
        }

        __global__ void iota_kernel(const ptrdiff_t n, idx_t* const v) {
            SFEM_AL_LOOP(i, n) { v[i] = (idx_t)i; }
        }

        // ALSelfContactSolver::intersections' loop: each edge against the faces whose box starts within
        // [edge min - widest face, edge max] along the axis (sm: the starts sorted, ord: their faces), no
        // shared vertex, the boxes overlapping, then the exact test
        template <int NF>
        __global__ void crossings_kernel(const ALSurfaceView s,
                                         const ptrdiff_t     n_faces,
                                         const ptrdiff_t     n_edges,
                                         const real_t* const X,
                                         const real_t* const u,
                                         const real_t* const bx,
                                         const real_t* const sm,
                                         const idx_t* const  ord,
                                         const int           axis,
                                         const real_t        width,
                                         const real_t        tol,
                                         const real_t        qtol,
                                         real_t* const       partial) {
            real_t count = 0;
            SFEM_AL_LOOP(e, n_edges) {
                const idx_t a = s.to_body[s.edges[0][e]], b = s.to_body[s.edges[1][e]];
                real_t      P[3], Q[3], elo[3], ehi[3];
                for (int d = 0; d < 3; ++d) {
                    P[d]   = X[3 * a + d] + u[3 * a + d];
                    Q[d]   = X[3 * b + d] + u[3 * b + d];
                    elo[d] = fmin(P[d], Q[d]);
                    ehi[d] = fmax(P[d], Q[d]);
                }
                // lower_bound of elo - width in sm
                const real_t key = elo[axis] - width;
                ptrdiff_t    lo = 0, hi = n_faces;
                while (lo < hi) {
                    const ptrdiff_t mid = lo + (hi - lo) / 2;
                    if (sm[mid] < key) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                for (ptrdiff_t i = lo; i < n_faces && sm[i] <= ehi[axis]; ++i) {
                    const idx_t fc = ord[i];
                    idx_t       fn[NF];
                    bool        shared = false;
                    for (int j = 0; j < NF; ++j) {
                        fn[j]  = s.to_body[s.faces[j][fc]];
                        shared = shared || fn[j] == a || fn[j] == b;
                    }
                    if (shared) continue;
                    bool overlap = true;
                    for (int d = 0; d < 3 && overlap; ++d) overlap = !(bx[(3 + d) * n_faces + fc] < elo[d] || bx[d * n_faces + fc] > ehi[d]);
                    if (!overlap) continue;
                    real_t F[NF][3];
                    for (int j = 0; j < NF; ++j)
                        for (int d = 0; d < 3; ++d) F[j][d] = X[3 * fn[j] + d] + u[3 * fn[j] + d];
                    bool crosses;
                    if constexpr (NF == 4) {
                        crosses = al_segment_crosses_quad(P, Q, F[0], F[1], F[2], F[3], qtol);
                    } else {
                        crosses = al_segment_crosses_triangle(P, Q, F[0], F[1], F[2], tol);
                    }
                    count += crosses;
                }
            }
            block_reduce2<Sum, Sum>(count, 0, partial);
        }

#undef SFEM_AL_LOOP

    }  // namespace

    // -------------------------------------------------------------------------------------------- scratch

    ALDeviceScratch::~ALDeviceScratch() {
        for (int k = 0; k < SLOTS; ++k)
            if (p_[k]) cudaFree(p_[k]);
    }

    void* ALDeviceScratch::get(const int slot, const size_t bytes) {
        if (slot < 0 || slot >= SLOTS) SFEM_ERROR("ALDeviceScratch: slot %d of %d\n", slot, SLOTS);
        if (n_[slot] < bytes) {
            if (p_[slot]) SFEM_CUDA_CHECK(cudaFree(p_[slot]));
            const size_t n = std::max(bytes, n_[slot] + n_[slot] / 2);
            SFEM_CUDA_CHECK(cudaMalloc(&p_[slot], n));
            n_[slot] = n;
        }
        return p_[slot];
    }

    size_t ALDeviceScratch::bytes() const {
        size_t b = 0;
        for (int k = 0; k < SLOTS; ++k) b += n_[k];
        return b;
    }

    ALSlotsView ALDeviceSlots::view() const {
        ALSlotsView v;
        v.rows  = rows;
        v.nodes = nodes ? nodes->data() : nullptr;
        v.ptr   = ptr ? ptr->data() : nullptr;
        v.slot  = slot ? slot->data() : nullptr;
        return v;
    }

    size_t ALDeviceSlots::bytes() const {
        return (nodes ? nodes->size() * sizeof(idx_t) : 0) + (ptr ? ptr->size() * sizeof(count_t) : 0) + (slot ? slot->size() * sizeof(idx_t) : 0);
    }

    // -------------------------------------------------------------------------------------------- loops

    void d_al_synchronize(void* const stream) { SFEM_CUDA_CHECK(cudaStreamSynchronize(as_stream(stream))); }

    void d_al_copy_pairs(const ALPairsView& from, const ALPairsView& to, void* const stream) {
        if (from.size <= 0) return;
        copy_pairs_kernel<<<grid_for(from.size), BLOCK, 0, as_stream(stream)>>>(from, to);
        SFEM_CHECK_LAUNCH(stream);
    }

    void d_al_linearise(const ALPairsView&   pairs,
                        const ALSurfaceView& s,
                        const real_t* const  X,
                        const real_t* const  x,
                        const real_t         delta,
                        const ALLinView&     lin,
                        void* const          stream) {
        if (pairs.size <= 0) return;
        linearise_kernel<<<grid_for(pairs.size), BLOCK, 0, as_stream(stream)>>>(pairs, s, X, x, delta, lin);
        SFEM_CHECK_LAUNCH(stream);
    }

    real_t d_al_energy(const ALLinView&    lin,
                       const real_t        mu,
                       const real_t        friction,
                       const real_t* const x,
                       const real_t* const xn,
                       const real_t* const y,
                       void* const         stream) {
        if (lin.size <= 0) return 0;
        const int  blocks  = reduction_grid(lin.size);
        const auto scratch = reduction_scratch<real_t>(2 * blocks);
        AL_DISPATCH_NPP(lin.npp, SFEM_ERROR("energy_kernel: %d node slots\n", lin.npp), (energy_kernel<NPP_><<<blocks, BLOCK, 0, as_stream(stream)>>>(lin, mu, friction, x, xn, y, scratch.device)));
        SFEM_CHECK_LAUNCH(stream);
        real_t e, unused;
        finish2<Sum, Sum>(blocks, scratch, as_stream(stream), &e, &unused);
        return e;
    }

    void d_al_pair_forces(const ALLinView&    lin,
                          const real_t        mu,
                          const real_t        friction,
                          const bool          all_pairs,
                          const real_t* const x,
                          const real_t* const xn,
                          const real_t* const y,
                          real_t* const       F,
                          real_t* const       M3,
                          void* const         stream) {
        if (lin.size <= 0) return;
        AL_DISPATCH_NPP(lin.npp, SFEM_ERROR("forces_kernel: %d node slots\n", lin.npp), (forces_kernel<NPP_><<<grid_for(lin.size), BLOCK, 0, as_stream(stream)>>>(lin, mu, friction, all_pairs, x, xn, y, F, M3)));
        SFEM_CHECK_LAUNCH(stream);
    }

    void d_al_gather_forces(const ALLinView& lin, const ALSlotsView& slots, const real_t* const F, real_t* const g, void* const stream) {
        if (slots.rows <= 0) return;
        gather_forces_kernel<<<grid_for(slots.rows), BLOCK, 0, as_stream(stream)>>>(lin, slots, F, g);
        SFEM_CHECK_LAUNCH(stream);
    }

    void d_al_pair_apply(const ALLinView&    lin,
                         const ALSlotsView&  slots,
                         const real_t* const M3,
                         const char* const   fixed,
                         const idx_t* const  fixed_dofs,
                         const ptrdiff_t     n_fixed_dofs,
                         const real_t* const x,
                         real_t* const       y,
                         void* const         stream) {
        const ptrdiff_t rows = lin.size > 0 ? slots.rows : 0;
        if (rows <= 0 && n_fixed_dofs <= 0) return;
        const int          pair_blocks = rows > 0 ? grid_for(rows) : 0;
        const int          grid        = pair_blocks + (n_fixed_dofs > 0 ? grid_for(n_fixed_dofs) : 0);
        const cudaStream_t s           = as_stream(stream);
        ALSlotsView        sv          = slots;
        sv.rows                        = rows;
        AL_DISPATCH_NPP(lin.npp, SFEM_ERROR("pair_apply_kernel: %d node slots\n", lin.npp), (pair_apply_kernel<NPP_><<<grid, BLOCK, 0, s>>>(lin, sv, M3, fixed, fixed_dofs, n_fixed_dofs, pair_blocks, x, y)));
        SFEM_CHECK_LAUNCH(stream);
    }

    ptrdiff_t d_al_fixed_dofs(const ptrdiff_t n, const char* const fixed, ALDeviceScratch& scratch, SharedBuffer<idx_t>& out, void* const stream) {
        if (n <= 0) return 0;
        const cudaStream_t st    = as_stream(stream);
        idx_t* const       iot   = slot_of<idx_t>(scratch, 0, n);
        idx_t* const       sel   = slot_of<idx_t>(scratch, 1, n);
        int* const         n_sel = slot_of<int>(scratch, 4, 1);
        iota_kernel<<<grid_for(n), BLOCK, 0, st>>>(n, iot);
        size_t bytes = 0;
        SFEM_CUDA_CHECK(cub::DeviceSelect::Flagged(nullptr, bytes, iot, fixed, sel, n_sel, (int)n, st));
        SFEM_CUDA_CHECK(cub::DeviceSelect::Flagged(scratch.get(6, bytes), bytes, iot, fixed, sel, n_sel, (int)n, st));
        int count = 0;
        SFEM_CUDA_CHECK(cudaMemcpyAsync(&count, n_sel, sizeof(int), cudaMemcpyDeviceToHost, st));
        SFEM_CUDA_CHECK(cudaStreamSynchronize(st));
        if (!out || (ptrdiff_t)out->size() < std::max(count, 1)) out = create_buffer<idx_t>(std::max(count, 1), EXECUTION_SPACE_DEVICE);
        if (count > 0) SFEM_CUDA_CHECK(cudaMemcpyAsync(out->data(), sel, count * sizeof(idx_t), cudaMemcpyDeviceToDevice, st));
        return count;
    }

    void d_al_pair_block_diag(const ALLinView&    lin,
                              const ALSlotsView&  slots,
                              const real_t* const M3,
                              const ptrdiff_t     n_nodes,
                              const char* const   fixed,
                              real_t* const       D,
                              void* const         stream) {
        const cudaStream_t s = as_stream(stream);
        if (lin.size > 0 && slots.rows > 0) {
            block_diag_pairs_kernel<<<grid_for(slots.rows), BLOCK, 0, s>>>(lin, slots, M3, D);
            SFEM_CHECK_LAUNCH(stream);
        }
        block_diag_fixed_kernel<<<grid_for(n_nodes), BLOCK, 0, s>>>(n_nodes, fixed, D);
        SFEM_CHECK_LAUNCH(stream);
    }

    void d_al_extract_block_diag(const ptrdiff_t      n_nodes,
                                 const count_t* const rowptr,
                                 const idx_t* const   colidx,
                                 const float* const   values,
                                 real_t* const        D,
                                 void* const          stream) {
        block_diag_extract_kernel<<<grid_for(n_nodes), BLOCK, 0, as_stream(stream)>>>(n_nodes, rowptr, colidx, values, D);
        SFEM_CHECK_LAUNCH(stream);
    }

    void d_al_block_diag_add_diagonal(const ptrdiff_t n_nodes, const real_t* const diag, real_t* const D, void* const stream) {
        block_diag_add_diagonal_kernel<<<grid_for(n_nodes), BLOCK, 0, as_stream(stream)>>>(n_nodes, diag, D);
        SFEM_CHECK_LAUNCH(stream);
    }

    void d_al_make_positive_definite(const ptrdiff_t n_nodes, real_t* const D, void* const stream) {
        block_diag_positive_kernel<<<grid_for(n_nodes), BLOCK, 0, as_stream(stream)>>>(n_nodes, D);
        SFEM_CHECK_LAUNCH(stream);
    }

    void d_al_update_multipliers(const ALLinView&    lin,
                                 const real_t        mu,
                                 const real_t        friction,
                                 const real_t* const x,
                                 const real_t* const xn,
                                 const real_t* const y,
                                 real_t* const       dn,
                                 real_t* const       dt,
                                 int* const          active,
                                 void* const         stream) {
        *dn = *dt = 0;
        if (lin.size <= 0) return;
        const int  blocks  = reduction_grid(lin.size);
        const auto scratch = reduction_scratch<real_t>(2 * blocks);
        update_multipliers_kernel<<<blocks, BLOCK, 0, as_stream(stream)>>>(lin, mu, friction, x, xn, y, active, scratch.device);
        SFEM_CHECK_LAUNCH(stream);
        finish2<Max, Max>(blocks, scratch, as_stream(stream), dn, dt);
    }

    void d_al_store_multipliers(const ALLinView& lin, const int* const active, const real_t Gamma, const ALPairsView& pairs, void* const stream) {
        if (lin.size <= 0) return;
        store_multipliers_kernel<<<grid_for(lin.size), BLOCK, 0, as_stream(stream)>>>(lin, active, Gamma, pairs);
        SFEM_CHECK_LAUNCH(stream);
    }

    void d_al_gap_stats(const ALLinView&    lin,
                        const int* const    active,
                        const real_t* const x,
                        const real_t* const xn,
                        const real_t* const y,
                        ptrdiff_t* const    n_active,
                        real_t* const       cmin,
                        void* const         stream) {
        *n_active = 0;
        *cmin     = 0;
        if (lin.size <= 0) return;
        const int  blocks  = reduction_grid(lin.size);
        const auto scratch = reduction_scratch<real_t>(2 * blocks);
        gap_stats_kernel<<<blocks, BLOCK, 0, as_stream(stream)>>>(lin, active, x, xn, y, scratch.device);
        SFEM_CHECK_LAUNCH(stream);
        real_t na;
        finish2<Sum, Min>(blocks, scratch, as_stream(stream), &na, cmin);
        *n_active = (ptrdiff_t)na;
    }

    real_t d_al_min_det_jacobian_tet4(const ptrdiff_t           n_elements,
                                      const idx_t* const* const elements,
                                      const real_t* const       Dinv,
                                      const real_t* const       X,
                                      const real_t* const       x,
                                      ptrdiff_t* const          n_inverted,
                                      void* const               stream) {
        const int  blocks  = reduction_grid(n_elements);
        const auto scratch = reduction_scratch<real_t>(2 * blocks);
        det_kernel<0><<<blocks, BLOCK, 0, as_stream(stream)>>>(n_elements, elements, Dinv, X, x, scratch.device);
        SFEM_CHECK_LAUNCH(stream);
        real_t m, inv;
        finish2<Min, Sum>(blocks, scratch, as_stream(stream), &m, &inv);
        if (n_inverted) *n_inverted = (ptrdiff_t)inv;
        return m;
    }

    real_t d_al_min_det_jacobian_hex8(const ptrdiff_t           n_elements,
                                      const idx_t* const* const elements,
                                      const real_t* const       X,
                                      const real_t* const       x,
                                      ptrdiff_t* const          n_inverted,
                                      void* const               stream) {
        const int  blocks  = reduction_grid(n_elements);
        const auto scratch = reduction_scratch<real_t>(2 * blocks);
        det_kernel<1><<<blocks, BLOCK, 0, as_stream(stream)>>>(n_elements, elements, nullptr, X, x, scratch.device);
        SFEM_CHECK_LAUNCH(stream);
        real_t m, inv;
        finish2<Min, Sum>(blocks, scratch, as_stream(stream), &m, &inv);
        if (n_inverted) *n_inverted = (ptrdiff_t)inv;
        return m;
    }

    void d_al_surface_positions(const ptrdiff_t      n_vertices,
                                const idx_t* const   to_body,
                                const real_t* const  X,
                                const real_t* const  x0,
                                const real_t* const  x1,
                                real_t* const* const p0,
                                real_t* const* const p1,
                                void* const          stream) {
        if (n_vertices <= 0) return;
        surface_positions_kernel<<<grid_for(n_vertices), BLOCK, 0, as_stream(stream)>>>(n_vertices, to_body, X, x0, x1, p0, p1);
        SFEM_CHECK_LAUNCH(stream);
    }

    real_t d_al_max_abs(const ptrdiff_t n, const real_t* const x, void* const stream) {
        if (n <= 0) return 0;
        const int  blocks  = reduction_grid(n);
        const auto scratch = reduction_scratch<real_t>(2 * blocks);
        max_abs_kernel<<<blocks, BLOCK, 0, as_stream(stream)>>>(n, x, scratch.device);
        SFEM_CHECK_LAUNCH(stream);
        real_t m, unused;
        finish2<Max, Max>(blocks, scratch, as_stream(stream), &m, &unused);
        return m;
    }

    real_t d_al_max_distance(const ptrdiff_t n_nodes, const real_t* const z, const real_t* const x, void* const stream) {
        if (n_nodes <= 0) return 0;
        const int  blocks  = reduction_grid(n_nodes);
        const auto scratch = reduction_scratch<real_t>(2 * blocks);
        max_distance_kernel<<<blocks, BLOCK, 0, as_stream(stream)>>>(n_nodes, z, x, scratch.device);
        SFEM_CHECK_LAUNCH(stream);
        real_t m, unused;
        finish2<Max, Max>(blocks, scratch, as_stream(stream), &m, &unused);
        return std::sqrt(m);
    }

    namespace {
        /// One reduction kernel's launch and its host finish
        template <class O0, class O1, typename Launch>
        void reduce2(const ptrdiff_t n, void* const stream, real_t* const a, real_t* const b, Launch&& launch) {
            const int  blocks  = reduction_grid(n);
            const auto scratch = reduction_scratch<real_t>(2 * blocks);
            launch(blocks, as_stream(stream), scratch.device);
            SFEM_CHECK_LAUNCH(stream);
            finish2<O0, O1>(blocks, scratch, as_stream(stream), a, b);
        }
    }  // namespace

    ptrdiff_t d_al_count_crossings(const ALSurfaceView& s,
                                   const ptrdiff_t      n_faces,
                                   const ptrdiff_t      n_edges,
                                   const real_t* const  X,
                                   const real_t* const  u,
                                   const real_t         tol,
                                   const real_t         qtol,
                                   ALDeviceScratch&     scratch,
                                   void* const          stream) {
        if (n_faces <= 0 || n_edges <= 0) return 0;
        if (n_faces > INT_MAX) SFEM_ERROR("d_al_count_crossings: %ld faces (at most %d)\n", (long)n_faces, INT_MAX);
        const cudaStream_t cs = as_stream(stream);
        real_t* const      bx  = slot_of<real_t>(scratch, 0, 6 * n_faces);
        real_t* const      sm  = slot_of<real_t>(scratch, 1, n_faces);
        idx_t* const       iot = slot_of<idx_t>(scratch, 2, n_faces);
        idx_t* const       ord = slot_of<idx_t>(scratch, 3, n_faces);
        face_boxes_kernel<<<grid_for(n_faces), BLOCK, 0, cs>>>(s, n_faces, X, u, bx);
        SFEM_CHECK_LAUNCH(stream);

        // The sweep's axis: the largest variance of the boxes' centres (sccd's choice); it decides the work,
        // not the count
        int    axis = 0;
        real_t best = -1;
        for (int d = 0; d < 3; ++d) {
            const real_t* const lo = bx + d * n_faces;
            const real_t* const hi = bx + (3 + d) * n_faces;
            real_t              sum, sum2;
            reduce2<Sum, Sum>(n_faces, stream, &sum, &sum2, [&](const int g, const cudaStream_t st, real_t* const p) { centre_moments_kernel<<<g, BLOCK, 0, st>>>(n_faces, lo, hi, p); });
            const real_t mean = sum / n_faces, var = sum2 / n_faces - mean * mean;
            if (var > best) {
                best = var;
                axis = d;
            }
        }
        const real_t* const lo = bx + axis * n_faces;
        const real_t* const hi = bx + (3 + axis) * n_faces;
        real_t              width, unused;
        reduce2<Max, Max>(n_faces, stream, &width, &unused, [&](const int g, const cudaStream_t st, real_t* const p) { widest_kernel<<<g, BLOCK, 0, st>>>(n_faces, lo, hi, p); });

        iota_kernel<<<grid_for(n_faces), BLOCK, 0, cs>>>(n_faces, iot);
        size_t bytes = 0;
        SFEM_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, bytes, lo, sm, iot, ord, (int)n_faces, 0, 8 * (int)sizeof(real_t), cs));
        SFEM_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(scratch.get(6, bytes), bytes, lo, sm, iot, ord, (int)n_faces, 0, 8 * (int)sizeof(real_t), cs));
        SFEM_CHECK_LAUNCH(stream);

        real_t count;
        reduce2<Sum, Sum>(n_edges, stream, &count, &unused, [&](const int g, const cudaStream_t st, real_t* const p) {
            if (s.face_nodes == 4) {
                crossings_kernel<4><<<g, BLOCK, 0, st>>>(s, n_faces, n_edges, X, u, bx, sm, ord, axis, width, tol, qtol, p);
            } else {
                crossings_kernel<3><<<g, BLOCK, 0, st>>>(s, n_faces, n_edges, X, u, bx, sm, ord, axis, width, tol, qtol, p);
            }
        });
        return (ptrdiff_t)count;
    }

    real_t d_al_max_abs_diff(const ptrdiff_t n, const real_t* const a, const real_t* const b, void* const stream) {
        if (n <= 0) return 0;
        real_t m, unused;
        reduce2<Max, Max>(n, stream, &m, &unused, [&](const int g, const cudaStream_t s, real_t* const p) { max_abs_diff_kernel<<<g, BLOCK, 0, s>>>(n, a, b, p); });
        return m;
    }

    real_t d_al_move_toward(const ptrdiff_t n, real_t* const x, const real_t* const xh, const real_t alpha, void* const stream) {
        if (n <= 0) return 0;
        real_t m, unused;
        reduce2<Max, Max>(n, stream, &m, &unused, [&](const int g, const cudaStream_t s, real_t* const p) { move_toward_kernel<<<g, BLOCK, 0, s>>>(n, x, xh, alpha, p); });
        return m;
    }

    void d_al_secant(const ptrdiff_t n, const real_t* const d, const real_t* const dp, real_t* const num, real_t* const den, void* const stream) {
        *num = *den = 0;
        if (n <= 0) return;
        reduce2<Sum, Sum>(n, stream, num, den, [&](const int g, const cudaStream_t s, real_t* const p) { secant_kernel<<<g, BLOCK, 0, s>>>(n, d, dp, p); });
    }

    real_t d_al_zero_fixed_norm(const ptrdiff_t n, const char* const fixed, real_t* const g, void* const stream) {
        if (n <= 0) return 0;
        real_t s2, unused;
        reduce2<Sum, Sum>(n, stream, &s2, &unused, [&](const int gr, const cudaStream_t s, real_t* const p) { zero_fixed_norm_kernel<<<gr, BLOCK, 0, s>>>(n, fixed, g, p); });
        return std::sqrt(s2);
    }

    void d_al_copy_fixed(const ptrdiff_t n, const char* const fixed, const real_t* const x, real_t* const y, void* const stream) {
        if (n <= 0) return;
        copy_fixed_kernel<<<grid_for(n), BLOCK, 0, as_stream(stream)>>>(n, fixed, x, y);
        SFEM_CHECK_LAUNCH(stream);
    }

    void d_al_eliminate_fixed_bsr(const ptrdiff_t      n_nodes,
                                  const count_t* const rowptr,
                                  const idx_t* const   colidx,
                                  const char* const    fixed,
                                  float* const         values,
                                  void* const          stream) {
        if (n_nodes <= 0) return;
        eliminate_fixed_bsr_kernel<<<grid_for(n_nodes), BLOCK, 0, as_stream(stream)>>>(n_nodes, rowptr, colidx, fixed, values);
        SFEM_CHECK_LAUNCH(stream);
    }

    void d_al_fixed_from_values(const ptrdiff_t n, const real_t* const constrained, char* const fixed, void* const stream) {
        if (n <= 0) return;
        fixed_from_values_kernel<<<grid_for(n), BLOCK, 0, as_stream(stream)>>>(n, constrained, fixed);
        SFEM_CHECK_LAUNCH(stream);
    }

    real_t d_al_max_block_diagonal(const ptrdiff_t n_nodes, const real_t* const D, void* const stream) {
        if (n_nodes <= 0) return 0;
        real_t m, unused;
        reduce2<Max, Max>(n_nodes, stream, &m, &unused, [&](const int g, const cudaStream_t s, real_t* const p) { max_block_diagonal_kernel<<<g, BLOCK, 0, s>>>(n_nodes, D, p); });
        return m;
    }

    real_t d_al_min(const ptrdiff_t n, const real_t* const x, const real_t init, void* const stream) {
        if (n <= 0) return init;
        real_t lo, hi;
        reduce2<Min, Max>(n, stream, &lo, &hi, [&](const int g, const cudaStream_t s, real_t* const p) { min_max_kernel<<<g, BLOCK, 0, s>>>(n, x, init, -INFINITY, p); });
        return lo;
    }

    real_t d_al_max(const ptrdiff_t n, const real_t* const x, const real_t init, void* const stream) {
        if (n <= 0) return init;
        real_t lo, hi;
        reduce2<Min, Max>(n, stream, &lo, &hi, [&](const int g, const cudaStream_t s, real_t* const p) { min_max_kernel<<<g, BLOCK, 0, s>>>(n, x, INFINITY, init, p); });
        return hi;
    }

    ptrdiff_t d_al_count_positive(const ptrdiff_t n, const real_t* const x, void* const stream) {
        if (n <= 0) return 0;
        real_t c, unused;
        reduce2<Sum, Sum>(n, stream, &c, &unused, [&](const int g, const cudaStream_t s, real_t* const p) { count_positive_kernel<<<g, BLOCK, 0, s>>>(n, x, p); });
        return (ptrdiff_t)c;
    }

    // -------------------------------------------------------------------------------------------- bookkeeping

    void d_al_pair_slots(const ALLinView& lin, const ptrdiff_t n_nodes, ALDeviceSlots& out, ALDeviceScratch& scratch, void* const stream) {
        const cudaStream_t s = as_stream(stream);
        const ptrdiff_t    E = lin.npp * lin.size;
        if (E > INT_MAX) SFEM_ERROR("d_al_pair_slots: %ld node slots (at most %d)\n", (long)E, INT_MAX);
        if ((size_t)n_nodes >= (size_t)std::numeric_limits<ukey_t>::max()) SFEM_ERROR("d_al_pair_slots: %ld nodes\n", (long)n_nodes);

        if (!out.nodes || (ptrdiff_t)out.nodes->size() < std::max<ptrdiff_t>(E, 1)) {
            const ptrdiff_t cap = std::max<ptrdiff_t>(E + E / 2, 1);
            out.nodes           = create_buffer<idx_t>(cap, EXECUTION_SPACE_DEVICE);
            out.ptr             = create_buffer<count_t>(cap + 1, EXECUTION_SPACE_DEVICE);
            out.slot            = create_buffer<idx_t>(cap, EXECUTION_SPACE_DEVICE);
        }
        out.rows    = 0;
        out.entries = 0;
        SFEM_CUDA_CHECK(cudaMemsetAsync(out.ptr->data(), 0, sizeof(count_t), s));
        if (E == 0) return;

        // The keys' bits: those of the sentinel n_nodes
        const ukey_t sentinel = (ukey_t)n_nodes;
        int          end_bit  = 1;
        while (end_bit < (int)(8 * sizeof(ukey_t)) && (sentinel >> end_bit) != 0) end_bit++;

        ukey_t* const    keys_in  = slot_of<ukey_t>(scratch, 0, E);
        idx_t* const     vals_in  = slot_of<idx_t>(scratch, 1, E);
        ukey_t* const    keys_out = slot_of<ukey_t>(scratch, 2, E);
        int* const       counts   = slot_of<int>(scratch, 3, E);
        int* const       n_runs   = slot_of<int>(scratch, 4, 1);
        long long* const d_info   = slot_of<long long>(scratch, 5, 2);
        ukey_t* const    unique   = (ukey_t*)out.nodes->data();

        slot_entries_kernel<<<grid_for(E), BLOCK, 0, s>>>(lin, sentinel, keys_in, vals_in);
        SFEM_CHECK_LAUNCH(stream);

        // Stable: a node's slots stay in their increasing order
        size_t b_sort = 0, b_rle = 0, b_scan = 0;
        SFEM_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, b_sort, keys_in, keys_out, vals_in, out.slot->data(), (int)E, 0, end_bit, s));
        SFEM_CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(nullptr, b_rle, keys_out, unique, counts, n_runs, (int)E, s));
        SFEM_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, b_scan, counts, out.ptr->data() + 1, (int)E, s));
        void* const temp = scratch.get(6, std::max(b_sort, std::max(b_rle, b_scan)));

        SFEM_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(temp, b_sort, keys_in, keys_out, vals_in, out.slot->data(), (int)E, 0, end_bit, s));
        SFEM_CUDA_CHECK(cub::DeviceRunLengthEncode::Encode(temp, b_rle, keys_out, unique, counts, n_runs, (int)E, s));
        slot_runs_kernel<<<1, 1, 0, s>>>(E, sentinel, unique, counts, n_runs, d_info);
        long long info[2];
        read_info(d_info, info, s);
        out.rows    = (ptrdiff_t)info[0];
        out.entries = (ptrdiff_t)info[1];

        // ptr[0] = 0, ptr[k + 1] = the slots of rows 0 .. k (the sentinel's run left out)
        if (out.rows > 0) {
            b_scan = 0;
            SFEM_CUDA_CHECK(cub::DeviceScan::InclusiveSum(nullptr, b_scan, counts, out.ptr->data() + 1, (int)out.rows, s));
            SFEM_CUDA_CHECK(cub::DeviceScan::InclusiveSum(scratch.get(6, b_scan), b_scan, counts, out.ptr->data() + 1, (int)out.rows, s));
        }
        SFEM_CHECK_LAUNCH(stream);
    }

    ptrdiff_t d_al_filter_impacts(const ALSurfaceView& s,
                                  const ptrdiff_t      n_vf,
                                  const idx_t* const   v,
                                  const idx_t* const   f,
                                  const real_t* const  vf_toi,
                                  const ptrdiff_t      n_ee,
                                  const idx_t* const   e0,
                                  const idx_t* const   e1,
                                  const real_t* const  ee_toi,
                                  int* const           kind,
                                  idx_t* const         first,
                                  idx_t* const         second,
                                  real_t* const        toi,
                                  ALDeviceScratch&     scratch,
                                  void* const          stream,
                                  const ALTypedImpacts& typed) {
        const cudaStream_t st = as_stream(stream);
        const ptrdiff_t    N  = n_vf + n_ee + typed.n;
        if (N <= 0) return 0;
        if (N > INT_MAX) SFEM_ERROR("d_al_filter_impacts: %ld impacts (at most %d)\n", (long)N, INT_MAX);

        int* const       flags  = slot_of<int>(scratch, 0, N);
        int* const       pos    = slot_of<int>(scratch, 1, N);
        long long* const d_info = slot_of<long long>(scratch, 5, 2);

        impact_flags_kernel<<<grid_for(N), BLOCK, 0, st>>>(s, n_vf, v, f, vf_toi, n_ee, e0, e1, ee_toi, typed, flags);
        SFEM_CHECK_LAUNCH(stream);
        size_t bytes = 0;
        SFEM_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, flags, pos, (int)N, st));
        SFEM_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scratch.get(6, bytes), bytes, flags, pos, (int)N, st));
        impact_scatter_kernel<<<grid_for(N), BLOCK, 0, st>>>(n_vf, v, f, vf_toi, n_ee, e0, e1, ee_toi, typed, flags, pos, kind, first, second, toi, d_info);
        SFEM_CHECK_LAUNCH(stream);

        long long count;
        SFEM_CUDA_CHECK(cudaMemcpyAsync(&count, d_info, sizeof(long long), cudaMemcpyDeviceToHost, st));
        SFEM_CUDA_CHECK(cudaStreamSynchronize(st));
        return (ptrdiff_t)count;
    }

    std::shared_ptr<ALPairs> d_al_merge_active_set(ALPairs&             old,
                                                   const ALSurfaceView& s,
                                                   const ptrdiff_t      n,
                                                   const int* const     kind,
                                                   const idx_t* const   first,
                                                   const idx_t* const   second,
                                                   const real_t* const  toi,
                                                   const bool           all_impacts,
                                                   const ptrdiff_t      n_vertices,
                                                   real_t* const        vertex_toi,
                                                   ptrdiff_t* const     added,
                                                   ALDeviceScratch&     scratch,
                                                   void* const          stream) {
        const cudaStream_t st = as_stream(stream);
        const ALPairsView  ov = al_view(old);
        // The keys hold first and second in 31 bits each: surface vertices, faces and edges below 2^31
        if (n_vertices >= (ptrdiff_t(1) << 29)) SFEM_ERROR("d_al_merge_active_set: %ld surface vertices (at most 2^29)\n", (long)n_vertices);
        if (n > INT_MAX || ov.size > INT_MAX) SFEM_ERROR("d_al_merge_active_set: %ld impacts, %ld pairs (at most %d)\n", (long)n, (long)ov.size, INT_MAX);

        unsigned long long* const keys       = slot_of<unsigned long long>(scratch, 0, n);
        unsigned long long* const fresh_keys = slot_of<unsigned long long>(scratch, 1, n);
        unsigned long long* const unique     = slot_of<unsigned long long>(scratch, 2, n);
        char* const               fresh      = slot_of<char>(scratch, 3, n);
        int* const                n_unique   = slot_of<int>(scratch, 4, 1);
        long long* const          d_info     = slot_of<long long>(scratch, 5, 2);
        int* const                flags      = slot_of<int>(scratch, 7, ov.size);
        int* const                pos        = slot_of<int>(scratch, 8, ov.size);
        unsigned long long* const kept_keys  = slot_of<unsigned long long>(scratch, 9, ov.size);

        // The vertices' earliest times of the new impacts, the joining pairs' keys sorted and made unique
        fill_kernel<<<grid_for(n_vertices), BLOCK, 0, st>>>(n_vertices, real_t(1), vertex_toi);
        SFEM_CUDA_CHECK(cudaMemsetAsync(n_unique, 0, sizeof(int), st));
        if (n > 0) {
            fresh_kernel<<<grid_for(n), BLOCK, 0, st>>>(ov, s, n, kind, first, second, toi, fresh, vertex_toi);
            SFEM_CHECK_LAUNCH(stream);
            taken_keys_kernel<<<grid_for(n), BLOCK, 0, st>>>(s, n, kind, first, second, toi, fresh, vertex_toi, all_impacts, keys);
            SFEM_CHECK_LAUNCH(stream);
            size_t b_sort = 0, b_unique = 0;
            SFEM_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, b_sort, keys, fresh_keys, (int)n, 0, 64, st));
            SFEM_CUDA_CHECK(cub::DeviceSelect::Unique(nullptr, b_unique, fresh_keys, unique, n_unique, (int)n, st));
            void* const temp = scratch.get(6, std::max(b_sort, b_unique));
            SFEM_CUDA_CHECK(cub::DeviceRadixSort::SortKeys(temp, b_sort, keys, fresh_keys, (int)n, 0, 64, st));
            SFEM_CUDA_CHECK(cub::DeviceSelect::Unique(temp, b_unique, fresh_keys, unique, n_unique, (int)n, st));
        }

        // The kept pairs (weight at least 0.01): their places among themselves and their keys
        if (ov.size > 0) {
            kept_flags_kernel<<<grid_for(ov.size), BLOCK, 0, st>>>(ov, flags);
            size_t bytes = 0;
            SFEM_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(nullptr, bytes, flags, pos, (int)ov.size, st));
            SFEM_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(scratch.get(6, bytes), bytes, flags, pos, (int)ov.size, st));
            kept_keys_kernel<<<grid_for(ov.size), BLOCK, 0, st>>>(ov, flags, pos, kept_keys);
            SFEM_CHECK_LAUNCH(stream);
        }
        merge_counts_kernel<<<1, 1, 0, st>>>(unique, n > 0 ? n_unique : nullptr, ov.size, flags, pos, d_info);
        long long info[2];
        read_info(d_info, info, st);
        const ptrdiff_t n_fresh = (ptrdiff_t)info[0], n_kept = (ptrdiff_t)info[1];

        // Each pair's place in the union: its place in its own list and the keys below it in the other (the
        // lists share no key: a joining pair is not in old)
        auto              merged = ALPairs::create(n_kept + n_fresh, EXECUTION_SPACE_DEVICE);
        const ALPairsView mv     = al_view(*merged);
        if (ov.size > 0) {
            merge_old_kernel<<<grid_for(ov.size), BLOCK, 0, st>>>(ov, flags, pos, unique, n_fresh, mv);
            SFEM_CHECK_LAUNCH(stream);
        }
        if (n_fresh > 0) {
            merge_fresh_kernel<<<grid_for(n_fresh), BLOCK, 0, st>>>(unique, n_fresh, kept_keys, n_kept, mv);
            SFEM_CHECK_LAUNCH(stream);
        }
        *added = n_fresh;
        return merged;
    }

}  // namespace sfem
