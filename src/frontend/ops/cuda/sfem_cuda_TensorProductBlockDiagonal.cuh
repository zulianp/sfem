#ifndef SFEM_CUDA_TENSOR_PRODUCT_BLOCK_DIAGONAL_CUH
#define SFEM_CUDA_TENSOR_PRODUCT_BLOCK_DIAGONAL_CUH

// The symmetric 3x3 diagonal blocks of the Hessian of a vector tensor-product element (NS1^3 nodes,
// NQ1^3 points, 3 components), a thread per element and point and no element matrix.
//
// With A_q the material's weighted point tangent pulled back to the reference cell (`point_tangent`
// of sfem_cuda_TensorProductBSRHessian.cuh) and G_s(q) the reference gradient of shape s, the block
// of node s is
//
//   D_s[i][j] = sum_q sum_{m <= n} S_q[ij][mn] G_s(q)_m G_s(q)_n,
//   S_q[ij][mn] = A_q[(i, m), (j, n)] + (m != n) A_q[(i, n), (j, m)],
//
// and G_s(q)_m G_s(q)_n is a product of 1D tables (g g, g b or b b in each direction), so the sum over
// q is factorised along x, y, z: 6 (6 NS1 NQ1^3 + 6 NS1^2 NQ1^2 + 3 NS1^3 NQ1) multiply-adds an element
// against 36 NS NQ directly. A direction's results overwrite its inputs (NS1 <= NQ1).

#include <cstddef>

#include "sfem_base.hpp"
#include "sfem_cuda_TensorProductBSRHessian.cuh"
#include "sfem_cuda_base.hpp"

namespace sfem {
    namespace tensor_product {
        namespace cuda {

            /// Elements per block, a thread per element and point: 64 threads, or the points of an element with
            /// more. HEX8, Neo-Hookean, 3,257,475 dofs on a GH200: 1.48 ms; with 32 threads 1.53, with 128 1.76.
            template <int NQ>
            __host__ __device__ constexpr int block_diag_elements() {
                return NQ >= 64 ? 1 : 64 / NQ;
            }

            template <typename s_t, int NQ1, int NS1>
            struct BlockDiagShared {
                static constexpr int NQ = NQ1 * NQ1 * NQ1;
                static constexpr int NS = NS1 * NS1 * NS1;
                static constexpr int NE = block_diag_elements<NQ>();

                s_t   b[NQ1 * NS1], g[NQ1 * NS1];
                s_t   x[NE][3][NS], u[NE][3][NS];
                s_t   S[NE][6][6][NQ];  // [element][ij][mn][x + NQ1 (y + NQ1 z)], pairs by rows of the upper triangle
                idx_t node[NE][NS];
            };

            template <class M, class Ref, class Quad, typename s_t, typename g_t, int NQ1, int NS1, bool PROJECT>
            __global__ void __launch_bounds__(block_diag_elements<NQ1 * NQ1 * NQ1>() * NQ1 * NQ1 * NQ1)
                    block_diag_sym_kernel(const ptrdiff_t                        nelements,
                                          idx_t **const SFEM_RESTRICT            elements,
                                          const g_t *const *const SFEM_RESTRICT  points,
                                          const Parameters<s_t, M::n_parameters> parameters,
                                          const QuadratureFields<s_t, M::n_quadrature_fields> fields,
                                          const ptrdiff_t                        u_stride,
                                          const s_t *const SFEM_RESTRICT         ux,
                                          const s_t *const SFEM_RESTRICT         uy,
                                          const s_t *const SFEM_RESTRICT         uz,
                                          s_t *const SFEM_RESTRICT               values) {
                using Shared            = BlockDiagShared<s_t, NQ1, NS1>;
                static constexpr int NQ = Shared::NQ, NS = Shared::NS, NE = Shared::NE;
                static constexpr int NQ2 = NQ1 * NQ1;
                __shared__ Shared    sh;

                const ptrdiff_t first = (ptrdiff_t)blockIdx.x * NE;
                const int       count = (int)(nelements - first < NE ? nelements - first : NE);

                for (int t = threadIdx.x; t < NQ1 * NS1; t += blockDim.x) {
                    sh.b[t] = Ref::shape_1d()[t];
                    sh.g[t] = Ref::grad_1d()[t];
                }
                for (int t = threadIdx.x; t < count * NS; t += blockDim.x) {
                    const int   le = t / NS, s = t % NS;
                    const idx_t node = elements[s][first + le];
                    sh.node[le][s]   = node;
#pragma unroll
                    for (int d = 0; d < 3; ++d) sh.x[le][d][s] = s_t(points[d][node]);
                    if (!ux) continue;
                    sh.u[le][0][s] = ux[node * u_stride];
                    sh.u[le][1][s] = uy[node * u_stride];
                    sh.u[le][2][s] = uz[node * u_stride];
                }
                __syncthreads();

                {
                    const int le = threadIdx.x / NQ, q = threadIdx.x % NQ;
                    if (le < count) {
                        s_t A[45], qp[n_quadrature_components<M>() + 1];
                        load_quadrature_fields<M, NQ>(fields, nelements, first + le, q, qp);
                        point_tangent<M, Quad, s_t, NQ1, NS1, PROJECT>(sh.b, sh.g, sh.x[le], sh.u[le], q, parameters, qp, A);
                        int c = 0;
#pragma unroll
                        for (int i = 0; i < 3; ++i) {
#pragma unroll
                            for (int j = i; j < 3; ++j, ++c) {
                                int p = 0;
#pragma unroll
                                for (int m = 0; m < 3; ++m) {
#pragma unroll
                                    for (int n = m; n < 3; ++n, ++p) {
                                        s_t entry = A[symmetric_slot(i * 3 + m, j * 3 + n)];
                                        if (m != n) entry += A[symmetric_slot(i * 3 + n, j * 3 + m)];
                                        sh.S[le][c][p][q] = entry;
                                    }
                                }
                            }
                        }
                    }
                }
                __syncthreads();

                const s_t *const b = Ref::shape_1d();  // b[q * NS1 + s]
                const s_t *const g = Ref::grad_1d();

                // Along x, a line (mn, element, ij, qy, qz) at a time: g g for xx, g b for xy and xz, b b for the rest.
                for (int t = threadIdx.x; t < 36 * count * NQ2; t += blockDim.x) {
                    const int  yz = t % NQ2, le = (t / NQ2) % count, k = t / (NQ2 * count);
                    const int  p = k / 6, c = k % 6;
                    s_t *const line = sh.S[le][c][p] + yz * NQ1;
                    s_t        in[NQ1];
#pragma unroll
                    for (int q = 0; q < NQ1; ++q) in[q] = line[q];
#pragma unroll
                    for (int s = 0; s < NS1; ++s) {
                        s_t gg = 0, gb = 0, bb = 0;
#pragma unroll
                        for (int q = 0; q < NQ1; ++q) {
                            const s_t bq = b[q * NS1 + s], gq = g[q * NS1 + s];
                            gg += gq * gq * in[q];
                            gb += gq * bq * in[q];
                            bb += bq * bq * in[q];
                        }
                        line[s] = p == 0 ? gg : p < 3 ? gb : bb;
                    }
                }
                __syncthreads();

                // Along y, a line (element, ij, ix, qz), the terms that meet the same table along z together:
                // xx, xy and yy (b b), xz and yz (g b), zz (g g).
                for (int t = threadIdx.x; t < 6 * count * NS1 * NQ1; t += blockDim.x) {
                    const int qz = t % NQ1, ix = (t / NQ1) % NS1, c = (t / (NQ1 * NS1)) % 6, le = t / (NQ1 * NS1 * 6);
                    const int at      = ix + NQ2 * qz;
                    s_t(*const S)[NQ] = sh.S[le][c];
                    s_t in[6][NQ1];
#pragma unroll
                    for (int p = 0; p < 6; ++p) {
#pragma unroll
                        for (int q = 0; q < NQ1; ++q) in[p][q] = S[p][at + NQ1 * q];
                    }
#pragma unroll
                    for (int s = 0; s < NS1; ++s) {
                        s_t zbb = 0, zgb = 0, zgg = 0;
#pragma unroll
                        for (int q = 0; q < NQ1; ++q) {
                            const s_t bq = b[q * NS1 + s], gq = g[q * NS1 + s];
                            zbb += bq * bq * in[0][q] + gq * bq * in[1][q] + gq * gq * in[3][q];
                            zgb += bq * bq * in[2][q] + gq * bq * in[4][q];
                            zgg += bq * bq * in[5][q];
                        }
                        S[0][at + NQ1 * s] = zbb;
                        S[1][at + NQ1 * s] = zgb;
                        S[2][at + NQ1 * s] = zgg;
                    }
                }
                __syncthreads();

                // Along z, a line (element, ij, ix, iy), and into the nodes' blocks.
                for (int t = threadIdx.x; t < 6 * count * NS1 * NS1; t += blockDim.x) {
                    const int ix = t % NS1, iy = (t / NS1) % NS1, c = (t / (NS1 * NS1)) % 6, le = t / (NS1 * NS1 * 6);
                    const int at            = ix + NQ1 * iy;
                    const s_t(*const S)[NQ] = sh.S[le][c];
                    s_t in[3][NQ1];
#pragma unroll
                    for (int p = 0; p < 3; ++p) {
#pragma unroll
                        for (int q = 0; q < NQ1; ++q) in[p][q] = S[p][at + NQ2 * q];
                    }
#pragma unroll
                    for (int s = 0; s < NS1; ++s) {
                        s_t acc = 0;
#pragma unroll
                        for (int q = 0; q < NQ1; ++q) {
                            const s_t bq = b[q * NS1 + s], gq = g[q * NS1 + s];
                            acc += bq * bq * in[0][q] + gq * bq * in[1][q] + gq * gq * in[2][q];
                        }
                        atomicAdd(&values[(ptrdiff_t)sh.node[le][ix + NS1 * (iy + NS1 * s)] * 6 + c], acc);
                    }
                }
            }

            /// Adds the element's symmetric diagonal blocks to `values`, 6 entries a node (the upper triangle by
            /// rows). PROJECT: each point's tangent projected to positive semidefinite first. ux, uy and uz are null
            /// for a material whose tangent does not read the state.
            template <class M, class Ref, class Quad, typename s_t, typename g_t, int NQ1, int NS1, bool PROJECT = false>
            int block_diag_sym(const ptrdiff_t                        nelements,
                               idx_t **const                          elements,
                               const g_t *const *const                points,
                               const Parameters<s_t, M::n_parameters> parameters,
                               const QuadratureFields<s_t, M::n_quadrature_fields> fields,
                               const ptrdiff_t                        u_stride,
                               const s_t *const                       ux,
                               const s_t *const                       uy,
                               const s_t *const                       uz,
                               s_t *const                             values,
                               void *const                            stream) {
                static constexpr int NQ = NQ1 * NQ1 * NQ1, NE = block_diag_elements<NQ>();
                static_assert(NQ <= 128, "a thread per point");
                static_assert(NS1 <= NQ1, "a direction's results overwrite its inputs");
                if (nelements <= 0) return SFEM_SUCCESS;
                const int grid = (int)((nelements + NE - 1) / NE);
                block_diag_sym_kernel<M, Ref, Quad, s_t, g_t, NQ1, NS1, PROJECT><<<grid, NE * NQ, 0, (cudaStream_t)stream>>>(
                        nelements, elements, points, parameters, fields, u_stride, ux, uy, uz, values);
                return cudaPeekAtLastError() == cudaSuccess ? SFEM_SUCCESS : SFEM_FAILURE;
            }

        }  // namespace cuda
    }  // namespace tensor_product
}  // namespace sfem

#endif  // SFEM_CUDA_TENSOR_PRODUCT_BLOCK_DIAGONAL_CUH
