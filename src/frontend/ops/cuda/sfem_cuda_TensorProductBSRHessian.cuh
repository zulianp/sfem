#ifndef SFEM_CUDA_TENSOR_PRODUCT_BSR_HESSIAN_CUH
#define SFEM_CUDA_TENSOR_PRODUCT_BSR_HESSIAN_CUH

// The Hessian of a vector tensor-product element (NS1^3 nodes, NQ1^3 points, 3 components) added to a
// BSR matrix of 3x3 blocks, a thread per element and point (`bsr_hessian`). No thread holds the element
// matrix: up to 27 nodes it is formed in shared memory, all pairs of nodes at once (`node_pairs_kernel`);
// beyond, where it does not fit there, a trial node at a time and added as it is made
// (`bsr_hessian_kernel`). Neo-Hookean on a GH200, against a thread per element with the matrix in its
// stack: HEX8 (3,090,903 dofs) 4.6 ms and 39.7, HEX27 (2,738,019 dofs) 10.6 ms and 85.2.
//
// A trial node at a time: with w the point weight, G_s(q) the reference gradient of shape s at point q
// (a product of the 1D tables b, g) and A_q the material's point tangent pulled back to the reference
// cell (`M::point`, generated per material: symmetric, 45 slots, `sfem::cooperative::packed`), the
// column of trial dof (cj, j) is
//
//   K[(ci, i), (cj, j)] = sum_q G_i(q)^T F_q(ci),   F_q(ci)_a = w_q sum_b A_q[(ci, a), (cj, b)] G_j(q)_b,
//
// and the sum over q is factorised along x, y, z (`contract_pair`): 3 NS1 NQ1 (NQ1^2 + 2 NS1 NQ1 + NS1^2)
// multiply-adds per column against NS NQ 9 directly.
//
// Thread q of the block owns point q: it differentiates there, keeps w_q A_q in registers for the
// element's 3 NS columns and writes F_q into shared memory; groups of 32 threads contract. HEX64 in
// double: 46 KB of shared memory and 250 registers a thread, where a thread holding the element
// matrix needs 295 KB of stack, beyond an AMD GPU's 128 KB and more than an H100 reserves for a launch.
// On an H100 (8,000 elements, SVK): 9.3 ms, 0.86 M elements/s.

#include <cstddef>

#include "sfem_base.hpp"
#include "sfem_cuda_base.hpp"

namespace sfem {
    namespace tensor_product {
        namespace cuda {

            /// The slot of entry (r, c) of a symmetric 9x9 tangent packed by rows of its upper
            /// triangle (`inexact_contract_d3<true>::SLOT`).
            __host__ __device__ constexpr int symmetric_slot(const int r, const int c) {
                return r <= c ? r * 9 - r * (r - 1) / 2 + c - r : c * 9 - c * (c - 1) / 2 + r - c;
            }

            template <typename s_t, int N>
            struct Parameters {
                s_t value[N];
            };

            /// The integration-point fields a material's tangent reads, a pointer per field: the component c at
            /// point q of an element is field[(c NQ + q) nelements + element].
            template <typename s_t, int N>
            struct QuadratureFields {
                const s_t *field[N > 0 ? N : 1];
            };

            /// The fields' components at one point, field by field: what `M::point` takes as `qp`.
            template <class M, int NQ, typename s_t>
            __device__ __forceinline__ void load_quadrature_fields(const QuadratureFields<s_t, M::n_quadrature_fields> &fields,
                                                                   const ptrdiff_t                                      nelements,
                                                                   const ptrdiff_t                                      element,
                                                                   const int                                            q,
                                                                   s_t *const SFEM_RESTRICT                             qp) {
                int at = 0;
#pragma unroll
                for (int f = 0; f < M::n_quadrature_fields; ++f) {
#pragma unroll
                    for (int c = 0; c < M::quadrature_components(f); ++c, ++at) {
                        qp[at] = fields.field[f][(ptrdiff_t)(c * NQ + q) * nelements + element];
                    }
                }
            }

            template <class M>
            __host__ __device__ constexpr int n_quadrature_components() {
                int n = 0;
                for (int f = 0; f < M::n_quadrature_fields; ++f) n += M::quadrature_components(f);
                return n;
            }

            /// Node s of element e into shared memory, its coordinates x and displacement u (left alone where ux is
            /// null) less those of the element's first node: the gradients do not change, and what the element's
            /// nodes share is not rounded in their sums. In single precision the HEX8 matrix came to 3.5e-7 of the
            /// double one so, to 6.5e-6 with the values as they are (Neo-Hookean, elements of 1/100 of the domain).
            template <typename s_t, typename g_t, int NS>
            __device__ __forceinline__ idx_t gather_node(idx_t **const SFEM_RESTRICT           elements,
                                                         const g_t *const *const SFEM_RESTRICT points,
                                                         const ptrdiff_t                       u_stride,
                                                         const s_t *const SFEM_RESTRICT        ux,
                                                         const s_t *const SFEM_RESTRICT        uy,
                                                         const s_t *const SFEM_RESTRICT        uz,
                                                         const ptrdiff_t                       e,
                                                         const int                             s,
                                                         s_t (*const x)[NS],
                                                         s_t (*const u)[NS]) {
                const idx_t node = elements[s][e], origin = elements[0][e];
#pragma unroll
                for (int d = 0; d < 3; ++d) x[d][s] = s_t(points[d][node]) - s_t(points[d][origin]);
                if (ux) {
                    u[0][s] = ux[node * u_stride] - ux[origin * u_stride];
                    u[1][s] = uy[node * u_stride] - uy[origin * u_stride];
                    u[2][s] = uz[node * u_stride] - uz[origin * u_stride];
                }
                return node;
            }

            /// w_q A_q at point q: the geometry and the displacement gradient there from the element's
            /// coordinates x and displacement u (shared memory, `gather_node`), then the material's tangent (with
            /// PROJECT projected to positive semidefinite, for a material generated with the projection).
            template <class M, class Quad, typename s_t, int NQ1, int NS1, bool PROJECT = false>
            __device__ __forceinline__ void point_tangent(const s_t *const                         b1,
                                                          const s_t *const                         g1,
                                                          const s_t (*const x)[NS1 * NS1 * NS1],
                                                          const s_t (*const u)[NS1 * NS1 * NS1],
                                                          const int                                q,
                                                          const Parameters<s_t, M::n_parameters> &parameters,
                                                          const s_t *const                         qp,
                                                          s_t (&A)[45]) {
                const s_t(*const b)[NS1] = reinterpret_cast<const s_t(*)[NS1]>(b1);
                const s_t(*const g)[NS1] = reinterpret_cast<const s_t(*)[NS1]>(g1);
                const int qx = q % NQ1, qy = (q / NQ1) % NQ1, qz = q / (NQ1 * NQ1);
                s_t       J[9] = {0}, gu[9] = {0};
                // A line of nodes along x at a time, then its place along y and z: a node at a time, the block diagonal
                // of PROTEUS_HEX64 took 1.3 times as long.
#pragma unroll
                for (int sz = 0; sz < NS1; ++sz) {
#pragma unroll
                    for (int sy = 0; sy < NS1; ++sy) {
                        const s_t bb = b[qy][sy] * b[qz][sz], gb = g[qy][sy] * b[qz][sz], bg = b[qy][sy] * g[qz][sz];
                        const int line = NS1 * (sy + NS1 * sz);
#pragma unroll
                        for (int d = 0; d < 3; ++d) {
                            s_t xb = 0, xg = 0, ub = 0, ug = 0;
#pragma unroll
                            for (int sx = 0; sx < NS1; ++sx) {
                                xb += x[d][line + sx] * b[qx][sx];
                                xg += x[d][line + sx] * g[qx][sx];
                                ub += u[d][line + sx] * b[qx][sx];
                                ug += u[d][line + sx] * g[qx][sx];
                            }
                            J[d * 3 + 0] += xg * bb;
                            J[d * 3 + 1] += xb * gb;
                            J[d * 3 + 2] += xb * bg;
                            gu[d * 3 + 0] += ug * bb;
                            gu[d * 3 + 1] += ub * gb;
                            gu[d * 3 + 2] += ub * bg;
                        }
                    }
                }
                s_t adj[9];
                adj[0]        = J[4] * J[8] - J[5] * J[7];
                adj[1]        = J[2] * J[7] - J[1] * J[8];
                adj[2]        = J[1] * J[5] - J[2] * J[4];
                adj[3]        = J[5] * J[6] - J[3] * J[8];
                adj[4]        = J[0] * J[8] - J[2] * J[6];
                adj[5]        = J[2] * J[3] - J[0] * J[5];
                adj[6]        = J[3] * J[7] - J[4] * J[6];
                adj[7]        = J[1] * J[6] - J[0] * J[7];
                adj[8]        = J[0] * J[4] - J[1] * J[3];
                const s_t det = J[0] * adj[0] + J[1] * adj[3] + J[2] * adj[6];
                const s_t w = Quad::q_weight_1d()[qx] * Quad::q_weight_1d()[qy] * Quad::q_weight_1d()[qz];
                if constexpr (PROJECT)
                    M::template point<s_t, true>(parameters.value, gu, adj, det, w, qp, A);
                else
                    M::template point<s_t>(parameters.value, gu, adj, det, w, qp, A);
            }

            /// The element's NS nodes in ascending order (`sorted`) with the local index of each (`local`):
            /// thread s writes node s at its rank (an element's nodes are distinct).
            template <int NS>
            __device__ __forceinline__ void sort_nodes(const idx_t *const node, idx_t *const sorted, int *const local) {
                for (int s = threadIdx.x; s < NS; s += blockDim.x) {
                    int rank = 0;
                    for (int t = 0; t < NS; ++t) rank += node[t] < node[s];
                    sorted[rank] = node[s];
                    local[rank]  = s;
                }
            }

            /// The blocks of row `row` at the element's NS nodes: block[i] the entry of the column of
            /// node i; whether the row has any. The block's threads read the row once, coalesced, and
            /// look each column up among the element's sorted nodes (shared memory): one trip to global
            /// memory, where a search per node took one per halving. The graph must hold every pair of
            /// the element's nodes (the element-node graph does): an entry not found keeps the previous
            /// row's value.
            template <int NS>
            __device__ __forceinline__ bool row_blocks(const idx_t                        row,
                                                       const count_t *const SFEM_RESTRICT rowptr,
                                                       const idx_t *const SFEM_RESTRICT   colidx,
                                                       const idx_t *const                 sorted,
                                                       const int *const                   local,
                                                       count_t *const                     block) {
                const count_t begin = rowptr[row], end = rowptr[row + 1];
                for (count_t k = begin + threadIdx.x; k < end; k += blockDim.x) {
                    const idx_t col = colidx[k];
                    int         lo = 0, hi = NS;
                    while (lo < hi) {
                        const int mid = (lo + hi) / 2;
                        if (sorted[mid] < col)
                            lo = mid + 1;
                        else
                            hi = mid;
                    }
                    if (lo < NS && sorted[lo] == col) block[local[lo]] = k;
                }
                return begin < end;
            }

            /// Threads that contract one (trial component, test component) pair together.
            static constexpr int GROUP  = 32;
            static constexpr int GROUPS = 4;

            template <typename s_t, int NQ1, int NS1>
            struct BSRHessianShared {
                static constexpr int NQ = NQ1 * NQ1 * NQ1;
                static constexpr int NS = NS1 * NS1 * NS1;

                s_t     b[NQ1 * NS1], g[NQ1 * NS1];
                s_t     x[3][NS], u[3][NS];
                s_t     flux[3][9][NQ];                    // F_q for trial component cj: [cj][ci * 3 + a][q]
                s_t     pqr[GROUPS][3][NS1][NQ1 * NQ1];    // a group's pair after x: [term][ix][qy + NQ1 qz]
                s_t     uv[GROUPS][2][NS1 * NS1][NQ1];     // and after y: [term][ix + NS1 iy][qz]
                count_t block[NS];
                idx_t   node[NS], sorted[NS];
                int     local[NS];
                int     has_row;
            };

            /// out(i) = sum_q G_i(q) . F_q(cj)[ci] by sum factorisation, the 32 threads of one group,
            /// added to the BSR blocks of row j at entry (cj, ci). Each thread reads a line of NQ1 values
            /// once and forms the NS1 results that use it, the 1D tables read at constant indices
            /// (unrolled): shared memory is read once per NS1 multiply-adds, where a result per thread
            /// read two values per multiply-add and bound the kernel to an eighth of the H100's FP64 rate.
            template <class Ref, typename s_t, typename v_t, int NQ1, int NS1>
            __device__ __forceinline__ void contract_pair(BSRHessianShared<s_t, NQ1, NS1> &sh,
                                                          const int                             group,
                                                          const int                             lane,
                                                          const int                             cj,
                                                          const int                             ci,
                                                          v_t *const SFEM_RESTRICT              values) {
                const s_t *const b = Ref::shape_1d();  // b[q * NS1 + s]
                const s_t *const g = Ref::grad_1d();
                s_t(*const pqr)[NS1][NQ1 * NQ1] = sh.pqr[group];
                s_t(*const uv)[NS1 * NS1][NQ1]  = sh.uv[group];

                // Along x, a line (term, qy, qz) of F at a time: P = g^T F0, Q = b^T F1, R = b^T F2.
                for (int t = lane; t < 3 * NQ1 * NQ1; t += GROUP) {
                    const int        yz   = t % (NQ1 * NQ1);
                    const int        term = t / (NQ1 * NQ1);
                    const s_t *const f    = sh.flux[cj][ci * 3 + term] + yz * NQ1;
                    s_t              line[NQ1];
#pragma unroll
                    for (int qx = 0; qx < NQ1; ++qx) line[qx] = f[qx];
                    if (term == 0) {
#pragma unroll
                        for (int ix = 0; ix < NS1; ++ix) {
                            s_t acc = 0;
#pragma unroll
                            for (int qx = 0; qx < NQ1; ++qx) acc += g[qx * NS1 + ix] * line[qx];
                            pqr[0][ix][yz] = acc;
                        }
                    } else {
#pragma unroll
                        for (int ix = 0; ix < NS1; ++ix) {
                            s_t acc = 0;
#pragma unroll
                            for (int qx = 0; qx < NQ1; ++qx) acc += b[qx * NS1 + ix] * line[qx];
                            pqr[term][ix][yz] = acc;
                        }
                    }
                }
                __syncwarp();

                // Along y, a line (term, ix, qz): U = b^T P + g^T Q, V = b^T R.
                for (int t = lane; t < 2 * NS1 * NQ1; t += GROUP) {
                    const int qz   = t % NQ1;
                    const int ix   = (t / NQ1) % NS1;
                    const int term = t / (NQ1 * NS1);
                    if (term == 0) {
                        s_t p[NQ1], r[NQ1];
#pragma unroll
                        for (int qy = 0; qy < NQ1; ++qy) {
                            p[qy] = pqr[0][ix][qy + NQ1 * qz];
                            r[qy] = pqr[1][ix][qy + NQ1 * qz];
                        }
#pragma unroll
                        for (int iy = 0; iy < NS1; ++iy) {
                            s_t acc = 0;
#pragma unroll
                            for (int qy = 0; qy < NQ1; ++qy) acc += b[qy * NS1 + iy] * p[qy] + g[qy * NS1 + iy] * r[qy];
                            uv[0][ix + NS1 * iy][qz] = acc;
                        }
                    } else {
                        s_t p[NQ1];
#pragma unroll
                        for (int qy = 0; qy < NQ1; ++qy) p[qy] = pqr[2][ix][qy + NQ1 * qz];
#pragma unroll
                        for (int iy = 0; iy < NS1; ++iy) {
                            s_t acc = 0;
#pragma unroll
                            for (int qy = 0; qy < NQ1; ++qy) acc += b[qy * NS1 + iy] * p[qy];
                            uv[1][ix + NS1 * iy][qz] = acc;
                        }
                    }
                }
                __syncwarp();

                // Along z, a line (ix, iy), and into the matrix.
                for (int xy = lane; xy < NS1 * NS1; xy += GROUP) {
                    s_t u0[NQ1], u1[NQ1];
#pragma unroll
                    for (int qz = 0; qz < NQ1; ++qz) {
                        u0[qz] = uv[0][xy][qz];
                        u1[qz] = uv[1][xy][qz];
                    }
#pragma unroll
                    for (int iz = 0; iz < NS1; ++iz) {
                        s_t acc = 0;
#pragma unroll
                        for (int qz = 0; qz < NQ1; ++qz) acc += b[qz * NS1 + iz] * u0[qz] + g[qz * NS1 + iz] * u1[qz];
                        atomicAdd(&values[(ptrdiff_t)sh.block[xy + NS1 * NS1 * iz] * 9 + cj * 3 + ci], v_t(acc));
                    }
                }
                __syncwarp();
            }

            /// The node kernel: a pass per trial node j, its three columns' F_q written at once (one
            /// block barrier), then the nine (cj, ci) contractions, each by a group of 32 threads that
            /// synchronise among themselves only: two block barriers per node (a column at a time with
            /// block-wide stages took four per column, 1.55 times as long on an H100).
            template <class M, class Ref, class Quad, typename s_t, typename v_t, typename g_t, int NQ1, int NS1, bool PROJECT>
            __global__ void __launch_bounds__(GROUP *GROUPS)
                    bsr_hessian_kernel(const ptrdiff_t                                     nelements,
                                       idx_t **const SFEM_RESTRICT                         elements,
                                       const g_t *const *const SFEM_RESTRICT               points,
                                       const Parameters<s_t, M::n_parameters>              parameters,
                                       const QuadratureFields<s_t, M::n_quadrature_fields> fields,
                                       const ptrdiff_t                                     u_stride,
                                       const s_t *const SFEM_RESTRICT                      ux,
                                       const s_t *const SFEM_RESTRICT                      uy,
                                       const s_t *const SFEM_RESTRICT                      uz,
                                       const count_t *const SFEM_RESTRICT                  rowptr,
                                       const idx_t *const SFEM_RESTRICT                    colidx,
                                       v_t *const SFEM_RESTRICT                            values) {
                using Shared         = BSRHessianShared<s_t, NQ1, NS1>;
                static constexpr int NQ = Shared::NQ, NS = Shared::NS;
                __shared__ Shared sh;

                const int q     = threadIdx.x;
                const int group = threadIdx.x / GROUP, lane = threadIdx.x % GROUP;
                const int qx = q % NQ1, qy = (q / NQ1) % NQ1, qz = q / (NQ1 * NQ1);

                for (int t = threadIdx.x; t < NQ1 * NS1; t += blockDim.x) {
                    sh.b[t] = Ref::shape_1d()[t];
                    sh.g[t] = Ref::grad_1d()[t];
                }

                for (ptrdiff_t e = blockIdx.x; e < nelements; e += gridDim.x) {
                    __syncthreads();
                    if (threadIdx.x == 0) sh.has_row = 0;
                    __syncthreads();
                    for (int s = threadIdx.x; s < NS; s += blockDim.x) {
                        const idx_t node = gather_node(elements, points, u_stride, ux, uy, uz, e, s, sh.x, sh.u);
                        sh.node[s]       = node;
                        if (rowptr[node] < rowptr[node + 1]) sh.has_row = 1;
                    }
                    __syncthreads();
                    if (!sh.has_row) continue;
                    sort_nodes<NS>(sh.node, sh.sorted, sh.local);

                    s_t A[45];
                    if (q < NQ) {
                        s_t qp[n_quadrature_components<M>() + 1];
                        load_quadrature_fields<M, NQ>(fields, nelements, e, q, qp);
                        point_tangent<M, Quad, s_t, NQ1, NS1, PROJECT>(sh.b, sh.g, sh.x, sh.u, q, parameters, qp, A);
                    }

                    for (int j = 0; j < NS; ++j) {
                        __syncthreads();  // the previous node's contractions are done with flux and block
                        const bool has_row = row_blocks<NS>(sh.node[j], rowptr, colidx, sh.sorted, sh.local, sh.block);
                        if (q < NQ) {
                            const int jx = j % NS1, jy = (j / NS1) % NS1, jz = j / (NS1 * NS1);
                            const s_t Gj[3] = {sh.g[qx * NS1 + jx] * sh.b[qy * NS1 + jy] * sh.b[qz * NS1 + jz],
                                               sh.b[qx * NS1 + jx] * sh.g[qy * NS1 + jy] * sh.b[qz * NS1 + jz],
                                               sh.b[qx * NS1 + jx] * sh.b[qy * NS1 + jy] * sh.g[qz * NS1 + jz]};
#pragma unroll
                            for (int cj = 0; cj < 3; ++cj) {
#pragma unroll
                                for (int r = 0; r < 9; ++r) {
                                    sh.flux[cj][r][q] = A[symmetric_slot(r, cj * 3 + 0)] * Gj[0] + A[symmetric_slot(r, cj * 3 + 1)] * Gj[1] +
                                                        A[symmetric_slot(r, cj * 3 + 2)] * Gj[2];
                                }
                            }
                        }
                        __syncthreads();
                        if (!has_row) continue;
                        for (int pair = group; pair < 9; pair += GROUPS) contract_pair<Ref, s_t, v_t, NQ1, NS1>(sh, group, lane, pair / 3, pair % 3, values);
                    }
                }
            }

            /// The entries of a row of the graph, [begin, end), in the columns of an element's nodes, given in
            /// ascending order (`sorted`, node `local[r]` the r-th): entry[t] for node t, left alone where the row has
            /// none. The row's columns ascend, so one pass over both finds them; a collapsed element has a node more
            /// than once, each with the same entry. The loads go out in groups and wait together: each waiting for
            /// the one before, the rows of a million HEX8 took a GH200 2.7 ms, 1.3 so.
            template <int NS>
            __device__ __forceinline__ void row_entries(const idx_t *const               sorted,
                                                        const int *const                 local,
                                                        const count_t                    begin,
                                                        const count_t                    end,
                                                        const idx_t *const SFEM_RESTRICT colidx,
                                                        count_t *const                   entry) {
                static constexpr int LOADS  = 9;
                int                  next   = 0;
                idx_t                wanted = sorted[0];
                for (count_t k = begin; k < end && next < NS; k += LOADS) {
                    idx_t column[LOADS];
#pragma unroll
                    for (int i = 0; i < LOADS; ++i) column[i] = colidx[k + i < end ? k + i : end - 1];
#pragma unroll
                    for (int i = 0; i < LOADS; ++i) {
                        while (next < NS && wanted < column[i]) {
                            if (++next < NS) wanted = sorted[next];
                        }
                        while (next < NS && wanted == column[i]) {
                            entry[local[next]] = k + i;
                            if (++next < NS) wanted = sorted[next];
                        }
                    }
                }
            }

            /// The kernel of the small elements: a thread per element and point, 32 threads or more to a block,
            /// and the element matrix's 6 component pairs (ci <= cj) formed for all pairs of nodes at once.
            ///
            ///   K[(s, ci), (t, cj)] = sum_q sum_{m, n} A_q[(ci, m), (cj, n)] G_s(q)_m G_t(q)_n,
            ///
            /// where G_s(q)_m G_t(q)_n is a product of 1D tables (b b, b g, g b or g g in each direction), so
            /// the sum over q is factorised: along x and y at once, the nine (m, n) falling into the four
            /// products along z, then along z: some 12,000 multiply-adds for a HEX8, where a pair of nodes at a
            /// time takes 27,648. The threads of a warp read neighbouring words of shared memory at each step.
            template <int NQ>
            __host__ __device__ constexpr int node_pairs_elements() {
                return NQ >= 32 ? 1 : 32 / NQ;
            }

            template <typename s_t, int NQ1, int NS1>
            struct NodePairsShared {
                static constexpr int NQ  = NQ1 * NQ1 * NQ1;
                static constexpr int NS  = NS1 * NS1 * NS1;
                static constexpr int NS2 = NS1 * NS1;
                static constexpr int NE  = node_pairs_elements<NQ>();
                static_assert(NS <= NQ, "a thread per node");
                static_assert(6 * NS * NS >= 45 * NQ, "the blocks take the tangents' place");

                s_t buffer[6 * NS * NS][NE];  // the points' tangents, then the blocks (`tangent_at`)
                union {                       // one after the other
                    struct {
                        s_t x[NE][3][NS], u[NE][3][NS];
                    } state;
                    s_t line[4 * NQ1][NS2 * NS2][NE];  // [product along z * NQ1 + qz][pair of y * NS2 + pair of x]
                    struct {
                        idx_t   sorted[NE][NS];
                        int     local[NE][NS];
                        count_t entry[NS][NE][NS];  // [s][element][t]: the block of nodes (s, t) in the matrix, or -1
                    } rows;
                };
                idx_t node[NE][NS];
                int   has_row;
            };

            /// The component pairs in the order they are contracted: (0,1) (0,2) (1,2) (0,0) (1,1) (2,2).
            __host__ __device__ constexpr int pair_row(const int p) { return p < 2 ? 0 : p == 2 ? 1 : p - 3; }
            __host__ __device__ constexpr int pair_col(const int p) { return p == 0 ? 1 : p < 3 ? 2 : p - 3; }
            __host__ __device__ constexpr int pair_of(const int ci, const int cj) { return ci == cj ? 3 + ci : ci + cj - 1; }

            /// Where the NQ values A_q[(ci, m), (cj, n)] of component pair p are in the buffer: at its end, so that
            /// the pairs' blocks, NS^2 numbers a pair from its beginning, only overwrite tangents already contracted.
            template <int NQ, int NS>
            __host__ __device__ constexpr int tangent_at(const int p, const int m, const int n) {
                const int first = p < 3 ? 9 * p : 27 + 6 * (p - 3);
                const int lo = m < n ? m : n, hi = m < n ? n : m;
                return 6 * NS * NS - 45 * NQ + (first + (p < 3 ? 3 * m + n : lo * 3 - lo * (lo - 1) / 2 + hi - lo)) * NQ;
            }

            template <class M, class Ref, class Quad, typename s_t, typename v_t, typename g_t, int NQ1, int NS1, bool PROJECT>
            __global__ void __launch_bounds__(node_pairs_elements<NQ1 * NQ1 * NQ1>() * NQ1 * NQ1 * NQ1)
                    node_pairs_kernel(const ptrdiff_t                                     nelements,
                                      idx_t **const SFEM_RESTRICT                         elements,
                                      const g_t *const *const SFEM_RESTRICT               points,
                                      const Parameters<s_t, M::n_parameters>              parameters,
                                      const QuadratureFields<s_t, M::n_quadrature_fields> fields,
                                      const ptrdiff_t                                     u_stride,
                                      const s_t *const SFEM_RESTRICT                      ux,
                                      const s_t *const SFEM_RESTRICT                      uy,
                                      const s_t *const SFEM_RESTRICT                      uz,
                                      const count_t *const SFEM_RESTRICT                  rowptr,
                                      const idx_t *const SFEM_RESTRICT                    colidx,
                                      v_t *const SFEM_RESTRICT                            values) {
                using Shared = NodePairsShared<s_t, NQ1, NS1>;
                static_assert(sizeof(Shared) <= 47 * 1024, "a block has 48 KB of shared memory, 1 KB of it reserved");
                static constexpr int NQ = Shared::NQ, NS = Shared::NS, NE = Shared::NE, NS2 = Shared::NS2;
                static constexpr int THREADS = NE * NQ;
                __shared__ Shared    sh;
                const s_t *const     b = Ref::shape_1d();  // b[q * NS1 + s]
                const s_t *const     g = Ref::grad_1d();

                // The thread's element of the block, and its turn there: a node, a point, a pair.
                const int       le = threadIdx.x % NE, turn = threadIdx.x / NE;
                const ptrdiff_t first = (ptrdiff_t)blockIdx.x * NE, element = first + le;
                const bool      active = element < nelements, has_node = active && turn < NS;
                count_t         row_begin = 0, row_end = 0;

                if (threadIdx.x == 0) sh.has_row = 0;
                __syncthreads();
                if (has_node) {
                    const idx_t node =
                            gather_node(elements, points, u_stride, ux, uy, uz, element, turn, sh.state.x[le], sh.state.u[le]);
                    sh.node[le][turn] = node;
                    row_begin         = rowptr[node];
                    row_end           = rowptr[node + 1];
                    if (row_begin < row_end) sh.has_row = 1;
                }
                __syncthreads();
                if (!sh.has_row) return;

                if (active) {
                    const int qz = turn % NQ1, qxy = turn / NQ1, q = qxy + NQ1 * NQ1 * qz;
                    s_t       A[45], qp[n_quadrature_components<M>() + 1];
                    load_quadrature_fields<M, NQ>(fields, nelements, element, q, qp);
                    point_tangent<M, Quad, s_t, NQ1, NS1, PROJECT>(b, g, sh.state.x[le], sh.state.u[le], q, parameters, qp, A);
#pragma unroll
                    for (int p = 0; p < 6; ++p) {
#pragma unroll
                        for (int m = 0; m < 3; ++m) {
#pragma unroll
                            for (int n = p < 3 ? 0 : m; n < 3; ++n)
                                sh.buffer[tangent_at<NQ, NS>(p, m, n) + turn][le] =
                                        A[symmetric_slot(pair_row(p) * 3 + m, pair_col(p) * 3 + n)];
                        }
                    }
                }
                __syncthreads();

                {
                    // The thread's pair (s, t) along x and its point along z.
                    const int  ax = turn / NQ1, qz = turn % NQ1;
                    const bool on = active && ax < NS2;
                    s_t        bb[NQ1], bg[NQ1], gb[NQ1], gg[NQ1];
#pragma unroll
                    for (int q = 0; q < NQ1; ++q) {
                        const int s = on ? ax % NS1 : 0, t = on ? ax / NS1 : 0;
                        bb[q] = b[q * NS1 + s] * b[q * NS1 + t];
                        bg[q] = b[q * NS1 + s] * g[q * NS1 + t];
                        gb[q] = g[q * NS1 + s] * b[q * NS1 + t];
                        gg[q] = g[q * NS1 + s] * g[q * NS1 + t];
                    }
#pragma unroll
                    for (int p = 0; p < 6; ++p) {
                        if (on) {
                            s_t v[3][3][NQ1];
#pragma unroll
                            for (int m = 0; m < 3; ++m) {
#pragma unroll
                                for (int n = 0; n < 3; ++n) {
                                    const s_t *const table = m == 0 ? (n == 0 ? gg : gb) : (n == 0 ? bg : bb);
#pragma unroll
                                    for (int qy = 0; qy < NQ1; ++qy) {
                                        s_t acc = 0;
#pragma unroll
                                        for (int qx = 0; qx < NQ1; ++qx)
                                            acc += sh.buffer[tangent_at<NQ, NS>(p, m, n) + (qx + NQ1 * qy) * NQ1 + qz][le] *
                                                   table[qx];
                                        v[m][n][qy] = acc;
                                    }
                                }
                            }
#pragma unroll
                            for (int ay = 0; ay < NS2; ++ay) {
                                s_t zbb = 0, zbg = 0, zgb = 0, zgg = 0;
#pragma unroll
                                for (int q = 0; q < NQ1; ++q) {
                                    const s_t bs = b[q * NS1 + ay % NS1], bt = b[q * NS1 + ay / NS1];
                                    const s_t gs = g[q * NS1 + ay % NS1], gt = g[q * NS1 + ay / NS1];
                                    zbb += (v[0][0][q] * bs + v[1][0][q] * gs) * bt + (v[0][1][q] * bs + v[1][1][q] * gs) * gt;
                                    zbg += (v[0][2][q] * bs + v[1][2][q] * gs) * bt;
                                    zgb += (v[2][0][q] * bt + v[2][1][q] * gt) * bs;
                                    zgg += v[2][2][q] * bs * bt;
                                }
                                sh.line[0 * NQ1 + qz][ay * NS2 + ax][le] = zbb;
                                sh.line[1 * NQ1 + qz][ay * NS2 + ax][le] = zbg;
                                sh.line[2 * NQ1 + qz][ay * NS2 + ax][le] = zgb;
                                sh.line[3 * NQ1 + qz][ay * NS2 + ax][le] = zgg;
                            }
                        }
                        __syncthreads();
#pragma unroll
                        for (int from = 0; from < NS2 * NS2; from += NQ) {
                            const int a = from + turn;  // the pair of y * NS2 + the pair of x
                            if (!active || a >= NS2 * NS2) continue;
                            s_t in[4][NQ1];
#pragma unroll
                            for (int c = 0; c < 4; ++c) {
#pragma unroll
                                for (int q = 0; q < NQ1; ++q) in[c][q] = sh.line[c * NQ1 + q][a][le];
                            }
#pragma unroll
                            for (int az = 0; az < NS2; ++az) {
                                s_t acc = 0;
#pragma unroll
                                for (int q = 0; q < NQ1; ++q) {
                                    const s_t bs = b[q * NS1 + az % NS1], bt = b[q * NS1 + az / NS1];
                                    const s_t gs = g[q * NS1 + az % NS1], gt = g[q * NS1 + az / NS1];
                                    acc += (in[0][q] * bs + in[2][q] * gs) * bt + (in[1][q] * bs + in[3][q] * gs) * gt;
                                }
                                sh.buffer[(p * NS2 + az) * NS2 * NS2 + a][le] = acc;
                            }
                        }
                        __syncthreads();
                    }
                }

                if (has_node) {
                    const idx_t node = sh.node[le][turn];
                    int         rank = 0;
#pragma unroll
                    for (int t = 0; t < NS; ++t) {
                        rank += sh.node[le][t] < node || (sh.node[le][t] == node && t < turn);
                        sh.rows.entry[turn][le][t] = count_t(-1);
                    }
                    sh.rows.sorted[le][rank] = node;
                    sh.rows.local[le][rank]  = turn;
                }
                __syncthreads();
                if (has_node)
                    row_entries<NS>(sh.rows.sorted[le], sh.rows.local[le], row_begin, row_end, colidx, sh.rows.entry[turn][le]);
                __syncthreads();

                // Into the matrix: the block's threads take the numbers of row s of its elements in the order of
                // their places in memory, so that a warp's additions fall on few lines. A block a thread, HEX8 took
                // 1.5 times as long; adding first what neighbouring elements have in common took twice as long.
                static constexpr int ROW = NS * NE * 9;
#pragma unroll
                for (int from = 0; from < ROW; from += THREADS) {
                    const int number = from + threadIdx.x;
                    if (number >= ROW) continue;
                    const int k = number % 9, t = (number / 9) % NS, l = number / (9 * NS), ci = k / 3, cj = k % 3;
                    if (first + l >= nelements) continue;
                    const int p = pair_of(ci, cj);
                    for (int s = 0; s < NS; ++s) {
                        const count_t block = sh.rows.entry[s][l][t];
                        if (block == count_t(-1)) continue;
                        // Below the diagonal, component pair (cj, ci) of the nodes the other way round.
                        const int r = ci <= cj ? s : t, c = ci <= cj ? t : s;
                        const int ax = r % NS1 + NS1 * (c % NS1), ay = (r / NS1) % NS1 + NS1 * ((c / NS1) % NS1),
                                  az = r / NS2 + NS1 * (c / NS2);
                        atomicAdd(&values[(ptrdiff_t)block * 9 + k], v_t(sh.buffer[((p * NS2 + az) * NS2 + ay) * NS2 + ax][l]));
                    }
                }
            }

#ifndef NDEBUG
            /// Debug builds: counts the pairs of an element's nodes whose column is missing from a row the
            /// graph has, a block per element.
            template <int NS>
            __global__ void bsr_hessian_graph_check_kernel(const ptrdiff_t                    nelements,
                                                           idx_t **const SFEM_RESTRICT        elements,
                                                           const count_t *const SFEM_RESTRICT rowptr,
                                                           const idx_t *const SFEM_RESTRICT   colidx,
                                                           unsigned long long *const          missing) {
                for (ptrdiff_t e = blockIdx.x; e < nelements; e += gridDim.x) {
                    for (int k = threadIdx.x; k < NS * NS; k += blockDim.x) {
                        const idx_t row = elements[k / NS][e], col = elements[k % NS][e];
                        bool        found = rowptr[row] == rowptr[row + 1];
                        for (count_t c = rowptr[row]; c < rowptr[row + 1] && !found; ++c) found = colidx[c] == col;
                        if (!found) atomicAdd(missing, 1ull);
                    }
                }
            }
#endif

            /// Adds the elements' Hessians to the BSR `values` of the element-node graph, or of a window of its rows,
            /// the others empty; a row's columns ascend. PROJECT: each point's tangent projected to positive
            /// semidefinite first. ux, uy and uz are null for a material whose tangent does not read the state.
            template <class M,
                      class Ref,
                      class Quad,
                      typename s_t,
                      typename v_t,
                      typename g_t,
                      int  NQ1,
                      int  NS1,
                      bool PROJECT = false>
            int bsr_hessian(const ptrdiff_t                                     nelements,
                            idx_t **const                                       elements,
                            const g_t *const *const                             points,
                            const Parameters<s_t, M::n_parameters>              parameters,
                            const QuadratureFields<s_t, M::n_quadrature_fields> fields,
                            const ptrdiff_t                                     u_stride,
                            const s_t *const                                    ux,
                            const s_t *const                                    uy,
                            const s_t *const                                    uz,
                            const count_t *const                                rowptr,
                            const idx_t *const                                  colidx,
                            v_t *const                                          values,
                            void *const                                         stream) {
                static_assert(NQ1 * NQ1 * NQ1 <= 128, "a thread per point");
                if (nelements <= 0) return SFEM_SUCCESS;
                [[maybe_unused]] const int grid = (int)(nelements < 65535 * 16 ? nelements : 65535 * 16);
#ifndef NDEBUG
                {
                    unsigned long long *d_missing = nullptr, missing = 0;
                    SFEM_CUDA_CHECK(cudaMalloc((void **)&d_missing, sizeof(missing)));
                    SFEM_CUDA_CHECK(cudaMemsetAsync(d_missing, 0, sizeof(missing), (cudaStream_t)stream));
                    bsr_hessian_graph_check_kernel<NS1 * NS1 * NS1>
                            <<<grid, GROUP * GROUPS, 0, (cudaStream_t)stream>>>(nelements, elements, rowptr, colidx, d_missing);
                    SFEM_CUDA_CHECK(cudaMemcpyAsync(&missing, d_missing, sizeof(missing), cudaMemcpyDeviceToHost, (cudaStream_t)stream));
                    SFEM_CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)stream));
                    SFEM_CUDA_CHECK(cudaFree(d_missing));
                    if (missing) {
                        SFEM_ERROR("bsr_hessian: %llu pairs of element nodes are missing from the graph (it must hold the "
                                   "element-node graph)\n",
                                   missing);
                    }
                }
#endif
                if constexpr (NS1 <= 3) {
                    static constexpr int NQ = NQ1 * NQ1 * NQ1, NE = node_pairs_elements<NQ>();
                    node_pairs_kernel<M, Ref, Quad, s_t, v_t, g_t, NQ1, NS1, PROJECT>
                            <<<(int)((nelements + NE - 1) / NE), NE * NQ, 0, (cudaStream_t)stream>>>(nelements,
                                                                                                     elements,
                                                                                                     points,
                                                                                                     parameters,
                                                                                                     fields,
                                                                                                     u_stride,
                                                                                                     ux,
                                                                                                     uy,
                                                                                                     uz,
                                                                                                     rowptr,
                                                                                                     colidx,
                                                                                                     values);
                } else {
                    bsr_hessian_kernel<M, Ref, Quad, s_t, v_t, g_t, NQ1, NS1, PROJECT>
                            <<<grid, GROUP * GROUPS, 0, (cudaStream_t)stream>>>(nelements,
                                                                                elements,
                                                                                points,
                                                                                parameters,
                                                                                fields,
                                                                                u_stride,
                                                                                ux,
                                                                                uy,
                                                                                uz,
                                                                                rowptr,
                                                                                colidx,
                                                                                values);
                }
                return cudaPeekAtLastError() == cudaSuccess ? SFEM_SUCCESS : SFEM_FAILURE;
            }

        }  // namespace cuda
    }  // namespace tensor_product
}  // namespace sfem

#endif  // SFEM_CUDA_TENSOR_PRODUCT_BSR_HESSIAN_CUH
