#include "ml_fused_kernels.hpp"

#include <cuda_fp16.h>

#include <cstdio>
#include <cstdlib>

namespace sfem {
    namespace ml {

        namespace {

            constexpr int WIDTH = 96, HIDDEN = 384, LANES = 32;
            /// A warpgroup takes a tile of 64 nodes. The tensor cores' fragments of a 64 x N matrix (PTX ISA,
            /// wgmma.mma_async.m64nNk16) decide who holds what: thread 32 * w + 4 * r + q has of the rows
            /// 16 * w + r and 16 * w + r + 8 the columns 8 * j + 2 * q and the next, for every j, as
            ///   d[4 * j + 0, 1] in the first row and d[4 * j + 2, 3] in the second.
            /// Sixteen columns of that, in halves, are the fragment of a left factor: what a layer gives is what
            /// the next one takes, and nothing leaves the registers.
            constexpr int GROUP = 128, TILE = 64, SHARE = WIDTH / 2, PACKED = SHARE / 2;
#ifndef SFEM_ML_FUSED_GROUPS
#define SFEM_ML_FUSED_GROUPS 3
#endif
            constexpr int GROUPS = SFEM_ML_FUSED_GROUPS, BLOCK = GROUPS * GROUP;
            /// A processor's 65536 registers, shared among the threads of a block in units of 8.
            constexpr int REGISTERS = 65536 / BLOCK / 8 * 8 > 255 ? 255 : 65536 / BLOCK / 8 * 8;
            static_assert(FUSED_PADDING % TILE == 0, "hidden and normed are padded to whole tiles");

            constexpr float  TINY          = 1.17549435e-38f;
            constexpr float  MIN_LOG_SCALE = -20;
            constexpr double POOL_UNIT     = 4294967296.0;  // 2^32

            constexpr int RESIDUAL_BLOCK = 256, RESIDUAL_ROWS = 2048;
            constexpr int FINISH_BLOCK = 128, FINISH_ROWS = 512;
            constexpr int JUDGE_BLOCK = 256;

            /// The calling thread's default stream, SFEM's; unlike LibTorch's, the legacy one, a graph can record it.
            const cudaStream_t STREAM = cudaStreamPerThread;

            void ok(const cudaError_t error, const char *const what) {
                if (error == cudaSuccess) return;
                fprintf(stderr, "ml_fused_kernels: %s: %s\n", what, cudaGetErrorString(error));
                abort();
            }

            /// Without a division, whose special cases branch.
            __device__ __forceinline__ float silu(const float x) {
                const float s = rsqrtf(1 + expf(-x));
                return x * s * s;
            }

            /// x (1 + erf(x / sqrt(2))) / 2, with 1 - erf(z) = p(z)^-16 (Abramowitz and Stegun 7.1.28): to 1e-6.
            __device__ __forceinline__ float gelu(const float x) {
                const float z = fabsf(x) * 0.70710678f;
                float       p = fmaf(z, 0.0000430638f, 0.0002765672f);
                p             = fmaf(z, p, 0.0001520143f);
                p             = fmaf(z, p, 0.0092705272f);
                p             = fmaf(z, p, 0.0422820123f);
                p             = fmaf(z, p, 0.0705230784f);
                float q       = rsqrtf(fmaf(z, p, 1.f));
                q *= q;
                q *= q;
                q *= q;
                q *= q;
                q *= q;
                return fmaf(-0.5f * fabsf(x), q, fmaxf(x, 0.f));
            }

            /// This thread's place in its tile.
            struct Place {
                int q, row;  // row: of the first of its two rows, in the tile
                __device__ __forceinline__ Place() : q(threadIdx.x % 4), row(threadIdx.x % GROUP / LANES * 16 + threadIdx.x % LANES / 4) {}
                __device__ __forceinline__ int column(const int j) const { return 8 * j + 2 * q; }
            };

            __device__ __forceinline__ unsigned pack(const float a, const float b) {
                const half2 h = __floats2half2_rn(a, b);
                return *(const unsigned *)&h;
            }

            __device__ __forceinline__ float2 unpack(const unsigned h) { return __half22float2(*(const half2 *)&h); }

            __device__ __forceinline__ void pack(const float (&d)[SHARE], unsigned (&a)[PACKED]) {
#pragma unroll
                for (int i = 0; i < PACKED; ++i) a[i] = pack(d[2 * i], d[2 * i + 1]);
            }

            /// d = the entries of a bias that belong to it, in both rows.
            template <int N>
            __device__ __forceinline__ void spread(float (&d)[N], const float *const bias, const Place &p) {
#pragma unroll
                for (int j = 0; j < N / 4; ++j) {
                    const float2 b = *(const float2 *)(bias + p.column(j));
                    d[4 * j] = d[4 * j + 2] = b.x;
                    d[4 * j + 1] = d[4 * j + 3] = b.y;
                }
            }

            /// `hidden` and `normed` are stored by node in the fragments' order: the four lanes of a row read
            /// 64 bytes side by side.
            __device__ __forceinline__ uint4 *stored(uint16_t *const array, const int node, const int i, const int q) {
                return (uint4 *)array + (size_t)node * (WIDTH / 8) + 4 * i + q;
            }

            __device__ __forceinline__ void store(uint16_t *const array, const float (&d)[SHARE], const int node, const int q) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
#pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        const float *const v                      = d + 16 * i + 2 * s;
                        *stored(array, node + 8 * s, i, q) = make_uint4(pack(v[0], v[1]), pack(v[4], v[5]), pack(v[8], v[9]), pack(v[12], v[13]));
                    }
                }
            }

            /// This lane's part of a row of `hidden` or `normed`.
            struct Row {
                uint4 v[3];
                __device__ __forceinline__ void read(const uint16_t *const array, const int node, const int q) {
#pragma unroll
                    for (int i = 0; i < 3; ++i) v[i] = *stored(const_cast<uint16_t *>(array), node, i, q);
                }
            };

            /// Adds it to the part s, 0 or 1, of d.
            __device__ __forceinline__ void add(const Row &row, const int s, float (&d)[SHARE]) {
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const unsigned p[4] = {row.v[i].x, row.v[i].y, row.v[i].z, row.v[i].w};
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const float2 f = unpack(p[e]);
                        d[16 * i + 4 * e + 2 * s] += f.x;
                        d[16 * i + 4 * e + 2 * s + 1] += f.y;
                    }
                }
            }

            /// d += a * b, asynchronously.
            __device__ __forceinline__ void multiply(float (&d)[48], const unsigned *const a, const uint64_t b) {
                asm volatile(
                    "wgmma.mma_async.sync.aligned.m64n96k16.f32.f16.f16 "
                    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, "
                    "%21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, "
                    "%40, %41, %42, %43, %44, %45, %46, %47}, "
                    "{%48, %49, %50, %51}, %52, 1, 1, 1, 0;"
                    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]),
                      "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
                      "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]),
                      "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
                      "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]),
                      "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]),
                      "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]),
                      "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
            }
            __device__ __forceinline__ void multiply(float (&d)[4], const unsigned *const a, const uint64_t b) {
                asm volatile(
                    "wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 "
                    "{%0, %1, %2, %3}, "
                    "{%4, %5, %6, %7}, %8, 1, 1, 1, 0;"
                    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(b));
            }

            /// A right factor in shared memory, [in, out], in blocks of 8 x 8 that are contiguous by `in` first:
            /// the blocks along `in` follow each other, `blocks_in` of them to a row (no swizzling).
            __device__ __forceinline__ uint64_t descriptor(const uint16_t *const weights, const int blocks_in) {
                uint64_t address;
                asm("cvta.to.shared.u64 %0, %1;" : "=l"(address) : "l"(weights));
                return ((address & 0x3FFFF) >> 4) | (uint64_t(128 >> 4) << 16) | (uint64_t(blocks_in * 128 >> 4) << 32);
            }
            constexpr uint64_t NEXT_16_IN = 2 * 128 >> 4;

            __device__ __forceinline__ void begin() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
            __device__ __forceinline__ void end() {
                asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
                asm volatile("wgmma.wait_group.sync.aligned 0;" ::: "memory");
            }

            /// d += a * b for a of all 96 columns.
            template <int N>
            __device__ __forceinline__ void layer(float (&d)[N], const unsigned (&a)[PACKED], const uint64_t b) {
                begin();
#pragma unroll
                for (int k = 0; k < WIDTH / 16; ++k) multiply(d, a + 4 * k, b + k * NEXT_16_IN);
                end();
            }

            /// Rows to mean 0 and variance 1.
            __device__ __forceinline__ void normalize(float (&d)[SHARE], const float eps) {
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    float *const v    = d + 2 * s;
                    float        mean = 0, square = 0;
#pragma unroll
                    for (int j = 0; j < WIDTH / 8; ++j) mean += v[4 * j] + v[4 * j + 1];
                    mean += __shfl_xor_sync(~0u, mean, 1);
                    mean += __shfl_xor_sync(~0u, mean, 2);
                    mean *= 1.f / WIDTH;
#pragma unroll
                    for (int j = 0; j < WIDTH / 8; ++j) {
                        v[4 * j] -= mean;
                        v[4 * j + 1] -= mean;
                        square += v[4 * j] * v[4 * j] + v[4 * j + 1] * v[4 * j + 1];
                    }
                    square += __shfl_xor_sync(~0u, square, 1);
                    square += __shfl_xor_sync(~0u, square, 2);
                    const float scale = rsqrtf(square * (1.f / WIDTH) + eps);
#pragma unroll
                    for (int j = 0; j < WIDTH / 8; ++j) {
                        v[4 * j] *= scale;
                        v[4 * j + 1] *= scale;
                    }
                }
            }

            /// The weights of a kernel into the block's shared memory, for as many tiles as it takes.
            template <typename Weights>
            __device__ __forceinline__ const Weights &load(const Weights *const weights, void *const memory) {
                static_assert(sizeof(Weights) % sizeof(uint4) == 0, "whole loads");
                for (size_t i = threadIdx.x; i < sizeof(Weights) / sizeof(uint4); i += BLOCK) ((uint4 *)memory)[i] = ((const uint4 *)weights)[i];
                asm volatile("fence.proxy.async;" ::: "memory");  // the tensor cores read them
                __syncthreads();
                return *(const Weights *)memory;
            }

            /// f(the first of this thread's two nodes) for the tiles of this warpgroup.
            template <typename F>
            __device__ __forceinline__ void each_tile(const int n_nodes, const Place &p, F &&f) {
                const int tiles = (n_nodes + TILE - 1) / TILE;
                for (int t = blockIdx.x + threadIdx.x / GROUP * gridDim.x; t < tiles; t += GROUPS * gridDim.x) f(t * TILE + p.row);
            }

            template <typename real_t>
            __global__ void residual_kernel(const int                         n,
                                            const float *__restrict__ const   free,
                                            const real_t *__restrict__ const  gradient,
                                            float *__restrict__ const         raw,
                                            double *__restrict__ const        partial,
                                            const int                         parts) {
                __shared__ double sums[RESIDUAL_BLOCK / LANES][2];
                double            square = 0;
                float             dofs   = 0;
                const int         first  = blockIdx.x * RESIDUAL_ROWS, last = min(first + RESIDUAL_ROWS, n);
                for (int i = first + threadIdx.x; i < last; i += RESIDUAL_BLOCK) {
                    for (int c = 0; c < 3; ++c) {
                        const float f = free[3 * i + c], g = (float)gradient[3 * i + c] * f;
                        raw[3 * i + c] = g;
                        square += (double)g * g;
                        dofs += f;
                    }
                }
                double free_dofs = dofs;
                for (int l = LANES / 2; l > 0; l /= 2) {
                    square += __shfl_xor_sync(~0u, square, l);
                    free_dofs += __shfl_xor_sync(~0u, free_dofs, l);
                }
                if (threadIdx.x % LANES == 0) {
                    sums[threadIdx.x / LANES][0] = square;
                    sums[threadIdx.x / LANES][1] = free_dofs;
                }
                __syncthreads();
                if (threadIdx.x < 2) {
                    double sum = 0;
                    for (int w = 0; w < RESIDUAL_BLOCK / LANES; ++w) sum += sums[w][threadIdx.x];
                    partial[threadIdx.x * parts + blockIdx.x] = sum;
                }
            }

            /// The run goes on while this holds.
            __global__ void condition_kernel(const FusedState *const state, const cudaGraphConditionalHandle handle) {
                cudaGraphSetConditional(handle, state->stop == FusedStop::RUNNING);
            }

            /// The sums of residual_kernel, and what they say about the run.
            __global__ void judge_kernel(const FusedRun     r,
                                         const FusedLimits  limits,
                                         const FusedJudged  judged,
                                         const int          parts,
                                         const cudaGraphConditionalHandle handle) {
                __shared__ double sums[JUDGE_BLOCK / LANES][2];
                double            square = 0, dofs = 0;
                for (int i = threadIdx.x; i < parts; i += JUDGE_BLOCK) {
                    square += r.partial[i];
                    dofs += r.partial[parts + i];
                }
                for (int l = LANES / 2; l > 0; l /= 2) {
                    square += __shfl_xor_sync(~0u, square, l);
                    dofs += __shfl_xor_sync(~0u, dofs, l);
                }
                if (threadIdx.x % LANES == 0) {
                    sums[threadIdx.x / LANES][0] = square;
                    sums[threadIdx.x / LANES][1] = dofs;
                }
                __syncthreads();
                if (threadIdx.x) return;
                square = dofs = 0;
                for (int w = 0; w < JUDGE_BLOCK / LANES; ++w) {
                    square += sums[w][0];
                    dofs += sums[w][1];
                }
                FusedState s = *r.state;
                s.norm       = sqrt(square);
                s.rms        = fmaxf((float)sqrt(square / fmax(dofs, 1.)), TINY);
                if (judged == FusedJudged::START) {
                    s.iterations = 0;
                    s.reference  = s.norm;
                    s.tolerance  = fmax(limits.atol, limits.rtol * s.norm);
                } else if (judged == FusedJudged::ITERATION) {
                    s.iterations++;
                    for (int c = 0; c < 3; ++c) r.log_scale[c] = r.new_log_scale[c];
                }
                s.stop = !isfinite(s.norm)                                                   ? FusedStop::NON_FINITE
                         : s.iterations && s.norm > limits.divergence_factor * s.reference ? FusedStop::DIVERGED
                         : s.norm <= s.tolerance                                             ? FusedStop::CONVERGED
                         : s.iterations >= limits.max_it                                     ? FusedStop::MAX_IT
                                                                                             : FusedStop::RUNNING;
                *r.state                = s;
                *r.host                 = s;
                r.norms[s.iterations]   = s.norm;
                if (handle) cudaGraphSetConditional(handle, s.stop == FusedStop::RUNNING);
            }

            __global__ __maxnreg__(REGISTERS) void encode_kernel(const FusedNetworkData          d,
                                          const float *__restrict__ const raw,
                                          float *__restrict__ const       last_gradient,
                                          const float *__restrict__ const last_update,
                                          const float *__restrict__ const log_scale,
                                          const FusedState *__restrict__ const state) {
                extern __shared__ __align__(16) char memory[];
                const Place                          p;
                if (blockIdx.x == 0 && threadIdx.x < WIDTH) d.pool[threadIdx.x] = 0;
                const auto    &w       = load(d.encode, memory);
                const uint64_t first   = descriptor(w.encoder1, 16 / 8), second = descriptor(w.encoder2, WIDTH / 8);
                const float    step[3] = {fmaxf(expf(log_scale[0]), TINY), fmaxf(expf(log_scale[1]), TINY), fmaxf(expf(log_scale[2]), TINY)};
                const float    rms     = state->rms;

                const auto feature = [&](const int node, const int c) {
                    if (node >= d.n_nodes || c >= 9) return 0.f;
                    const int   at = 3 * node + c % 3;
                    const float v  = c < 3 ? raw[at] / rms : (c < 6 ? last_gradient[at] / rms : last_update[at] / step[c % 3]) * d.free[at];
                    if (c >= 3 && c < 6) last_gradient[at] = raw[at];  // one thread alone asks for each entry, once
                    return 10 * tanhf(v / 10);
                };

                each_tile(d.n_nodes, p, [&](const int node) {
                    unsigned features[4], x[PACKED];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int c = p.column(i / 2), k = node + 8 * (i % 2);
                        features[i] = pack(feature(k, c), feature(k, c + 1));
                    }
                    float h[SHARE];
                    spread(h, w.encoder1_bias, p);
                    __syncwarp();
                    begin();
                    multiply(h, features, first);
                    end();
#pragma unroll
                    for (float &v : h) v = silu(v);
                    pack(h, x);
                    spread(h, w.encoder2_bias, p);
                    layer(h, x, second);
                    store(d.hidden, h, node, p.q);

                    normalize(h, d.eps);
                    float scale[SHARE], shift[SHARE];
                    spread(scale, w.norm1_scale, p);
                    spread(shift, w.norm1_shift, p);
#pragma unroll
                    for (int i = 0; i < SHARE; ++i) h[i] = h[i] * scale[i] + shift[i];
                    store(d.normed, h, node, p.q);
                });
            }

            struct UpdateMemory {
                UpdateWeights weights;
                float         sums[BLOCK][PACKED];  ///< over a thread's nodes
            };

            __global__ __maxnreg__(REGISTERS) void update_kernel(const FusedNetworkData d) {
                extern __shared__ __align__(16) char memory[];
                const Place                          p;
                const auto    &w          = load(d.update, memory);
                const uint64_t projection = descriptor(w.projection, WIDTH / 8), mlp1 = descriptor(w.mlp1, WIDTH / 8),
                               mlp2 = descriptor(w.mlp2, HIDDEN / 8), direction1 = descriptor(w.direction1, WIDTH / 8),
                               direction2 = descriptor(w.direction2, WIDTH / 8);
                auto &all  = ((UpdateMemory *)memory)->sums;
                auto &sums = all[threadIdx.x];
#pragma unroll
                for (float &v : sums) v = 0;

                each_tile(d.n_nodes, p, [&](const int node) {
                    unsigned x[PACKED], t[PACKED];
                    float    y[SHARE], h[SHARE] = {};
                    // The mean over the neighbours, two of them at a time for each of the two nodes, whose
                    // indices were asked for while the ones before were added up.
                    const int    here[2]    = {node < d.n_nodes ? node : -1, node + 8 < d.n_nodes ? node + 8 : -1};
                    const int    degree[2]  = {here[0] < 0 ? 0 : d.degree[here[0]], here[1] < 0 ? 0 : d.degree[here[1]]};
                    const int    most       = max(degree[0], degree[1]);
                    const auto   neighbour  = [&](const int s, const int k) {
                        return k < degree[s] ? d.neighbours[(size_t)k * d.n_nodes + here[s]] : d.zero_row;
                    };
                    int next[2][2] = {{neighbour(0, 0), neighbour(0, 1)}, {neighbour(1, 0), neighbour(1, 1)}};
                    for (int k = 0; k < most; k += 2) {
                        Row rows[2][2];
#pragma unroll
                        for (int e = 0; e < 4; ++e) rows[e / 2][e % 2].read(d.normed, next[e / 2][e % 2], p.q);
#pragma unroll
                        for (int e = 0; e < 4; ++e) next[e / 2][e % 2] = neighbour(e / 2, k + 2 + e % 2);
#pragma unroll
                        for (int e = 0; e < 4; ++e) add(rows[e / 2][e % 2], e / 2, h);
                    }
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        const float inverse = 1.f / max(degree[s], 1);
#pragma unroll
                        for (int j = 0; j < WIDTH / 8; ++j) {
                            h[4 * j + 2 * s] *= inverse;
                            h[4 * j + 2 * s + 1] *= inverse;
                        }
                    }
                    pack(h, x);
                    spread(y, w.projection_bias, p);
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        Row row;
                        row.read(d.hidden, node + 8 * s, p.q);
                        add(row, s, y);
                    }
                    __syncwarp();
                    layer(y, x, projection);

                    // The residual stays in y; its normalised copy goes through the layers.
#pragma unroll
                    for (int i = 0; i < SHARE; ++i) h[i] = y[i];
                    normalize(h, d.eps);
                    pack(h, x);
                    spread(h, w.mlp2_bias, p);
#pragma unroll
                    for (int i = 0; i < SHARE; ++i) y[i] += h[i];
#pragma unroll
                    for (int c = 0; c < HIDDEN / WIDTH; ++c) {
                        spread(h, w.mlp1_bias + c * WIDTH, p);
                        layer(h, x, mlp1 + c * (WIDTH / 8) * (WIDTH / 8) * (128 >> 4));
#pragma unroll
                        for (float &v : h) v = gelu(v);
                        pack(h, t);
                        layer(y, t, mlp2 + c * (WIDTH / 16) * NEXT_16_IN);
                    }

                    normalize(y, d.eps);
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        if (node + 8 * s >= d.n_nodes) continue;
#pragma unroll
                        for (int j = 0; j < WIDTH / 8; ++j) {
                            sums[2 * j] += y[4 * j + 2 * s];
                            sums[2 * j + 1] += y[4 * j + 2 * s + 1];
                        }
                    }
                    pack(y, x);
                    spread(h, w.direction1_bias, p);
                    __syncwarp();
                    layer(h, x, direction1);
#pragma unroll
                    for (float &v : h) v = silu(v);
                    pack(h, x);
                    float direction[4];
                    spread(direction, w.direction2_bias, p);
                    layer(direction, x, direction2);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int c = 2 * p.q + i % 2, k = node + 8 * (i / 2);
                        if (c < 3 && k < d.n_nodes) d.direction[3 * k + c] = tanhf(direction[i]);
                    }
                });

                __syncthreads();
                if (threadIdx.x < WIDTH) {
                    const int c = threadIdx.x, q = c % 8 / 2, i = c / 8 * 2 + c % 2;
                    double    sum = 0;
                    for (int k = q; k < BLOCK; k += 4) sum += all[k][i];
                    atomicAdd(d.pool + threadIdx.x, (unsigned long long)llrint(sum * POOL_UNIT));
                }
            }

            template <typename real_t>
            __global__ void finish_kernel(const FusedNetworkData          d,
                                          const float *__restrict__ const log_scale,
                                          float *__restrict__ const       new_log_scale,
                                          float *__restrict__ const       update,
                                          real_t *__restrict__ const      x) {
                __shared__ float pooled[WIDTH], layer[WIDTH], scale[3];
                const int        t = threadIdx.x;
                if (t < WIDTH) pooled[t] = (float)((double)(long long)d.pool[t] / POOL_UNIT / d.n_nodes);
                __syncthreads();
                if (t < WIDTH) {
                    float y = d.scale1_bias[t];
                    for (int k = 0; k < WIDTH; ++k) y += pooled[k] * d.scale1[k * WIDTH + t];
                    layer[t] = silu(y);
                }
                __syncthreads();
                if (t < 3) {
                    float y = d.scale2_bias[t];
                    for (int k = 0; k < WIDTH; ++k) y += layer[k] * d.scale2[k * 3 + t];
                    const float next = fmaxf(log_scale[t] + (2 * tanhf(y / 2) - 1), MIN_LOG_SCALE);
                    scale[t]         = expf(next);
                    if (blockIdx.x == 0) new_log_scale[t] = next;
                }
                __syncthreads();
                const int first = blockIdx.x * FINISH_ROWS, last = min(first + FINISH_ROWS, d.n_nodes);
                for (int i = first + t; i < last; i += FINISH_BLOCK) {
                    for (int c = 0; c < 3; ++c) {
                        const float u     = scale[c] * d.direction[3 * i + c] * d.free[3 * i + c];
                        update[3 * i + c] = u;
                        x[3 * i + c] += u;
                    }
                }
            }

            int cdiv(const int a, const int b) { return (a + b - 1) / b; }

            struct Device {
                int  processors{0};
                bool supported{false};
            };

            /// Queried once, with the more than 48 KB of shared memory that a kernel has to ask for.
            const Device &device() {
                static const Device ret = [] {
                    Device d;
                    int    id = 0, major = 0, minor = 0, shared = 0;
                    ok(cudaGetDevice(&id), "the device");
                    ok(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, id), "the architecture");
                    ok(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, id), "the architecture");
                    ok(cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, id), "the shared memory");
                    ok(cudaDeviceGetAttribute(&d.processors, cudaDevAttrMultiProcessorCount, id), "the processors");
                    d.supported = major == 9 && minor == 0 && shared >= (int)sizeof(UpdateMemory);
                    if (d.supported) {
                        ok(cudaFuncSetAttribute(encode_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(EncodeWeights)), "encode's memory");
                        ok(cudaFuncSetAttribute(update_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(UpdateMemory)), "update's memory");
                    }
                    return d;
                }();
                return ret;
            }

            /// A block for each processor, unless there are fewer tiles.
            int blocks(const FusedNetworkData &d) { return min(device().processors, cdiv(d.n_nodes, TILE)); }
        }  // namespace

        bool fused_supported() { return device().supported; }

        int fused_residual_parts(const int n_nodes) { return cdiv(n_nodes, RESIDUAL_ROWS); }

        template <typename real_t>
        void fused_judge(const FusedNetworkData &d, const FusedRun &r, const real_t *const gradient, const FusedLimits &limits, const FusedJudged judged, const unsigned long long handle) {
            const int parts = fused_residual_parts(d.n_nodes);
            residual_kernel<real_t><<<parts, RESIDUAL_BLOCK, 0, STREAM>>>(d.n_nodes, d.free, gradient, r.gradient, r.partial, parts);
            ok(cudaGetLastError(), "residual");
            judge_kernel<<<1, JUDGE_BLOCK, 0, STREAM>>>(r, limits, judged, parts, handle);
            ok(cudaGetLastError(), "judge");
        }

        template <typename real_t>
        void fused_step(const FusedNetworkData &d, const FusedRun &r, real_t *const x) {
            encode_kernel<<<blocks(d), BLOCK, sizeof(EncodeWeights), STREAM>>>(d, r.gradient, r.last_gradient, r.last_update, r.log_scale, r.state);
            ok(cudaGetLastError(), "encode");
            update_kernel<<<blocks(d), BLOCK, sizeof(UpdateMemory), STREAM>>>(d);
            ok(cudaGetLastError(), "update");
            finish_kernel<real_t><<<cdiv(d.n_nodes, FINISH_ROWS), FINISH_BLOCK, 0, STREAM>>>(d, r.log_scale, r.new_log_scale, r.last_update, x);
            ok(cudaGetLastError(), "finish");
        }

        void fused_copy(float *const to, const float *const from, const int64_t n) {
            ok(cudaMemcpyAsync(to, from, n * sizeof(float), cudaMemcpyDeviceToDevice, STREAM), "copy");
        }

        void fused_wait() { ok(cudaStreamSynchronize(STREAM), "wait"); }

        FusedLoop::~FusedLoop() {
            if (graph_) cudaGraphExecDestroy((cudaGraphExec_t)graph_);
        }

        bool FusedLoop::launch(const FusedState *const state, const std::function<bool(unsigned long long)> &iteration) {
            cudaGraph_t                graph = nullptr, body = nullptr;
            cudaGraphNode_t            root = nullptr, loop = nullptr;
            cudaGraphConditionalHandle handle = 0;
            ok(cudaGraphCreate(&graph, 0), "a graph");
            ok(cudaGraphConditionalHandleCreate(&handle, graph, 0, cudaGraphCondAssignDefault), "a condition");

            // Whether there is a first iteration, which the host does not know yet.
            void                *arguments[] = {(void *)&state, (void *)&handle};
            cudaKernelNodeParams first       = {};
            first.func                       = (void *)condition_kernel;
            first.gridDim                    = dim3(1);
            first.blockDim                   = dim3(1);
            first.kernelParams               = arguments;
            ok(cudaGraphAddKernelNode(&root, graph, nullptr, 0, &first), "the first condition");

            cudaGraphNodeParams params = {};
            params.type                = cudaGraphNodeTypeConditional;
            params.conditional.handle  = handle;
            params.conditional.type    = cudaGraphCondTypeWhile;
            params.conditional.size    = 1;
            ok(cudaGraphAddNode(&loop, graph, &root, 1, &params), "a loop");
            body = params.conditional.phGraph_out[0];

            ok(cudaStreamBeginCaptureToGraph(STREAM, body, nullptr, nullptr, 0, cudaStreamCaptureModeThreadLocal), "recording");
            bool good = iteration(handle);
            good      = cudaStreamEndCapture(STREAM, &body) == cudaSuccess && good;
            // Updated in place where the iteration has the kernels it had.
            if (good && graph_) {
                cudaGraphExecUpdateResultInfo info;
                if (cudaGraphExecUpdate((cudaGraphExec_t)graph_, graph, &info) != cudaSuccess) {
                    ok(cudaGraphExecDestroy((cudaGraphExec_t)graph_), "the last graph");
                    graph_ = nullptr;
                }
            }
            if (good && !graph_) {
                cudaGraphExec_t made = nullptr;
                good                 = cudaGraphInstantiate(&made, graph, 0) == cudaSuccess;
                graph_               = made;
            }
            cudaGetLastError();
            ok(cudaGraphDestroy(graph), "a graph");
            if (good) {
                ok(cudaGraphLaunch((cudaGraphExec_t)graph_, STREAM), "the loop");
                ++launches_;
            }
            return good;
        }

        template void fused_judge(const FusedNetworkData &, const FusedRun &, const double *, const FusedLimits &, FusedJudged, unsigned long long);
        template void fused_judge(const FusedNetworkData &, const FusedRun &, const float *, const FusedLimits &, FusedJudged, unsigned long long);
        template void fused_step(const FusedNetworkData &, const FusedRun &, double *);
        template void fused_step(const FusedNetworkData &, const FusedRun &, float *);

    }  // namespace ml
}  // namespace sfem
