#include "sfem_group_galerkin_cuda.hpp"

#include "sfem_amg_cuda.hpp"

namespace sfem {

#if !defined(__HIP__)
    namespace {

        // The block of P^T A P for the groups g and h is the sum over the blocks A_ij with i in g and j in h of
        // xi_p(i) a_ce xi_q(j): with a row per (p, q) and a column per (c, e) the product of a 16 x n and an n x 9 matrix. A
        // thread block sorts the blocks A_ij of its group by h into shared memory, each fetched and freed from its nodes'
        // normals once, and takes the products from there.
        constexpr int C = 3, D = 3, F = D + 1, M = C * F, THREADS = 192, WARPS = THREADS / 32;
        constexpr int CHUNK = 32, NO_PLACE = 255, MOST_NODES = 255, MOST_ENTRIES = 65535;

        // A node's group, with this bit where some of its dofs are held or it has a normal; -1 for none.
        constexpr int HELD = 1 << 30;

        // `info` of an entry: its node and place in the bytes 0 and 1, its rank among those of its chunk with the same place,
        // and whether it is on the diagonal of A or has a node with the bit HELD.
        constexpr uint32_t DIAGONAL = 1u << 24, WITH_HELD = 1u << 25;

        // What a thread block keeps in shared memory. An entry is a block A_ij of a node i of the group, a place one in the
        // group's row of the coarse matrix; those of the upper half of A are sorted by it.
        struct GroupScratch {
            double   *own;     // [warp][M M] its part of the block of the group with itself
            float4   *xi;      // [node]
            float    *other;   // [warp][M M] the block it is at
            int      *begin;   // [node] the first block of its row
            int      *length;  // [node]
            int      *first;   // [node + 1] its first entry
            int      *group;   // [place]
            int      *start;   // [place + 1] its first among the sorted
            uint32_t *info;    // [entry]
            float    *block;   // [C C][sorted] halved on the diagonal of A
            float    *xj;      // [D][sorted]
            uint16_t *tally;   // [place][chunk]
            uint8_t  *node;    // [sorted]
            int       upper;   // the most sorted
            size_t    bytes;

            SFEM_HOST_DEVICE GroupScratch(char *const base, const AffineGroups::Most &most) : upper(most.upper) {
                size_t     at   = 0;
                const auto take = [&](auto *&p, const size_t n) {
                    p = reinterpret_cast<std::decay_t<decltype(p)>>(base + at);
                    at += n * sizeof(*p);
                };
                take(own, WARPS * M * M);
                take(xi, most.nodes);
                take(other, WARPS * M * M);
                take(begin, most.nodes);
                take(length, most.nodes);
                take(first, most.nodes + 1);
                take(group, most.places);
                take(start, most.places + 1);
                take(info, most.entries);
                take(block, size_t(C * C) * most.upper);
                take(xj, size_t(D) * most.upper);
                take(tally, size_t(most.places) * ((most.entries + CHUNK - 1) / CHUNK));
                take(node, most.upper);
                bytes = at;
            }
        };

        // The last of the n ascending numbers that is not above v.
        __device__ int last_up_to(const int v, const int n, const int *const p) {
            int lo = 0, hi = n;
            while (hi - lo > 1) {
                const int mid           = (lo + hi) / 2;
                (p[mid] <= v ? lo : hi) = mid;
            }
            return lo;
        }

        // The lanes with the same place.
        __device__ uint32_t lanes_with(const int place) {
            uint32_t ret = 0xffffffffu;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const bool     bit   = (place >> b) & 1;
                const uint32_t lanes = __ballot_sync(0xffffffffu, bit);
                ret &= bit ? lanes : ~lanes;
            }
            return ret;
        }

        // The xi of the nodes and their groups; of those with the bit HELD the normal, 0 for none, and the bits of the held dofs.
        __global__ void nodes_kernel(const ptrdiff_t n, const AffineFrames<C, D> s, float4 *const X, float4 *const hold) {
            SFEM_THREAD_ITEM(i, n);
            const idx_t g = s.of[i];
            if (g == SFEM_IDX_INVALID) {
                X[i] = make_float4(0, 0, 0, __int_as_float(-1));
                return;
            }
            float xi[F];
            s.at_node(i, g, xi);
            const real_t *const normal = s.normal_at(i);
            int                 bits   = 0;
            for (int c = 0; c < C; ++c) bits |= s.is_held(i * C + c) << c;
            const bool held = normal || bits;
            X[i]            = make_float4(xi[1], xi[2], xi[3], __int_as_float(held ? int(g) | HELD : int(g)));
            hold[i]         = normal ? make_float4(normal[0], normal[1], normal[2], __int_as_float(bits))
                                     : make_float4(0, 0, 0, __int_as_float(bits));
        }

        // A block between the free parts of its nodes, as AffineFrames::free_row: nothing in the held rows and along the normals.
        __device__ void free_block(const float4 &ni, const float4 &nj, float (&a)[C * C]) {
            double row[C * C];
#pragma unroll
            for (int e = 0; e < C; ++e) {
                const double along = double(ni.x) * a[e] + double(ni.y) * a[C + e] + double(ni.z) * a[2 * C + e];
#pragma unroll
                for (int c = 0; c < C; ++c) row[c * C + e] = a[c * C + e] - (&ni.x)[c] * along;
            }
#pragma unroll
            for (int c = 0; c < C; ++c) {
                const double along = row[c * C] * nj.x + row[c * C + 1] * nj.y + row[c * C + 2] * nj.z;
                const bool   held  = (__float_as_int(ni.w) >> c) & 1;
#pragma unroll
                for (int e = 0; e < C; ++e) a[c * C + e] = held ? 0.f : float(row[c * C + e] - along * (&nj.x)[e]);
            }
        }

        // xi_p of a node of the group.
        __device__ double xi_of(const float4 &xi, const int p) { return p == 0 ? 1. : double((&xi.x)[p - 1]); }

        // D += A B on tensor cores for A of 16 x 16 and B of 16 x 8 entries. Lane l has, with g = l / 4 and t = l % 4, the
        // rows g and g + 8 of the columns 4 u + t of A in a[2 u] and a[2 u + 1], column g of the rows 4 u + t of B in b[u], and
        // of D the rows g, g, g + 8, g + 8 in the columns 2 t, 2 t + 1, 2 t, 2 t + 1.
        // https://docs.nvidia.com/cuda/parallel-thread-execution, "Matrix Fragments for mma"
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define SFEM_FP64_TENSOR_CORES
        __device__ void multiply_add(double (&d)[4], const double (&a)[8], const double (&b)[4]) {
#if __CUDA_ARCH__ >= 900
            asm("mma.sync.aligned.m16n8k16.row.col.f64.f64.f64.f64 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7, %8, %9, %10, %11}, {%12, %13, %14, %15}, {%0, %1, %2, %3};"
                : "+d"(d[0]), "+d"(d[1]), "+d"(d[2]), "+d"(d[3])
                : "d"(a[0]),
                  "d"(a[1]),
                  "d"(a[2]),
                  "d"(a[3]),
                  "d"(a[4]),
                  "d"(a[5]),
                  "d"(a[6]),
                  "d"(a[7]),
                  "d"(b[0]),
                  "d"(b[1]),
                  "d"(b[2]),
                  "d"(b[3]));
#else
#pragma unroll
            for (int u = 0; u < 4; ++u) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    asm("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0, %1}, {%2}, {%3}, {%0, %1};"
                        : "+d"(d[2 * h]), "+d"(d[2 * h + 1])
                        : "d"(a[2 * u + h]), "d"(b[u]));
                }
            }
#endif
        }
#endif

        __global__ void group_kernel(const AffineFrames<C, D> s,
                                     const AffineGroups::Most most,
                                     const float4 *const      X,
                                     const float4 *const      hold,
                                     const count_t *const     rowptr,
                                     const idx_t *const       colidx,
                                     const float *const       a,
                                     float *const             values) {
            extern __shared__ __align__(16) char pool[];
            __shared__ int                       next;
            const GroupScratch                   w(pool, most);
            const ptrdiff_t                      g = blockIdx.x;
            const int                            t = threadIdx.x, lane = t % 32, warp = t / 32;
            const count_t *const                 node_at = &s.first[g];
            const count_t *const                 row     = &s.row_ptr[g];
            const int                            nodes = node_at[1] - node_at[0], places = row[1] - row[0];

            for (int m = t; m < nodes; m += THREADS) {
                const idx_t i = s.nodes[node_at[0] + m];
                w.xi[m]       = X[i];
                w.begin[m]    = rowptr[i];
                w.length[m]   = rowptr[i + 1] - rowptr[i];
            }
            for (int k = t; k < places; k += THREADS) w.group[k] = s.col_idx[row[0] + k];
            __syncthreads();
            for (int m = t; m <= nodes; m += THREADS) {
                int sum = 0;
                for (int b = 0; b < m; ++b) sum += w.length[b];
                w.first[m] = sum;
            }
            if (t == 0) next = 0;
            __syncthreads();
            const int entries = w.first[nodes], chunks = (entries + CHUNK - 1) / CHUNK;
            for (int k = t; k < places * chunks; k += THREADS) w.tally[k] = 0;
            __syncthreads();

            // Where each entry goes: a warp counts those of a chunk for each place.
            const int self = last_up_to(int(g), places, w.group);
            for (int c = warp; c < chunks; c += WARPS) {
                const int e     = c * CHUNK + lane;
                int       place = NO_PLACE;
                uint32_t  info  = 0;
                if (e < entries) {
                    const int   m  = last_up_to(e, nodes, w.first);
                    const idx_t j  = colidx[ptrdiff_t(w.begin[m]) + e - w.first[m]];
                    const int   of = __float_as_int(X[j].w), to = of < 0 ? -1 : of & ~HELD;
                    if (to >= g) {
                        const idx_t i = to == g ? s.nodes[node_at[0] + m] : 0;
                        if (to > g || j >= i) place = last_up_to(to, places, w.group);
                        info = uint32_t(m) | (to == g && j == i ? DIAGONAL : 0) |
                               ((of | __float_as_int(w.xi[m].w)) & HELD ? WITH_HELD : 0);
                    }
                    w.info[e] = NO_PLACE << 8;
                }
                const uint32_t same = lanes_with(place), before = same & ((1u << lane) - 1);
                if (place == NO_PLACE) continue;
                if (!before) w.tally[place * chunks + c] = uint16_t(__popc(same));
                w.info[e] = info | uint32_t(place) << 8 | uint32_t(__popc(before)) << 16;
            }
            __syncthreads();
            for (int k = t; k < places; k += THREADS) {
                int sum = 0;
                for (int c = 0; c < chunks; ++c) {
                    const int here          = w.tally[k * chunks + c];
                    w.tally[k * chunks + c] = uint16_t(sum);
                    sum += here;
                }
                w.start[k + 1] = sum;
            }
            __syncthreads();
            if (t == 0) {
                w.start[0] = 0;
                for (int k = 0; k < places; ++k) w.start[k + 1] += w.start[k];
            }
            __syncthreads();
            for (int c = warp; c < chunks; c += WARPS) {
                const int e = c * CHUNK + lane;
                if (e >= entries) continue;
                const uint32_t info  = w.info[e];
                const int      place = int(info >> 8) & 255;
                if (place == NO_PLACE) continue;
                const int       to = w.start[place] + w.tally[place * chunks + c] + (int(info >> 16) & 31), m = int(info & 255);
                const ptrdiff_t k = ptrdiff_t(w.begin[m]) + e - w.first[m];
                const idx_t     j = colidx[k];
                const float4    y = X[j];
                float           block[C * C];
#pragma unroll
                for (int ce = 0; ce < C * C; ++ce) block[ce] = a[k * C * C + ce];
                if (info & WITH_HELD) free_block(hold[s.nodes[node_at[0] + m]], hold[j], block);
#pragma unroll
                for (int ce = 0; ce < C * C; ++ce) w.block[ce * w.upper + to] = info & DIAGONAL ? block[ce] / 2 : block[ce];
                w.xj[to]               = y.x;
                w.xj[w.upper + to]     = y.y;
                w.xj[2 * w.upper + to] = y.z;
                w.node[to]             = uint8_t(m);
            }
            __syncthreads();

            // The products: a part of the group's own for each warp, then the others, a warp for each. The lower half follows
            // from the upper.
            for (int turn = 0;; ++turn) {
                int k = self, from = w.start[self], to = w.start[self + 1];
                if (turn == 0) {
                    const int part = (to - from + 16 * WARPS - 1) / (16 * WARPS) * 16;
                    from           = min(to, from + warp * part);
                    to             = min(to, from + part);
                } else {
                    if (lane == 0) k = atomicAdd(&next, 1);
                    k = __shfl_sync(0xffffffffu, k, 0);
                    if (k >= places) break;
                    from = w.start[k];
                    to   = w.start[k + 1];
                    // The other row writes it.
                    if (k <= self) continue;
                }
                double *const own   = &w.own[warp * M * M];
                float *const  other = &w.other[warp * M * M];
                const auto    put   = [&](const int pq, const int ce, const double v) {
                    const int at = (ce / C * F + pq / F) * M + ce % C * F + pq % F;
                    if (turn == 0) {
                        own[at] = v;
                    } else {
                        other[at] = float(v);
                    }
                };
#ifdef SFEM_FP64_TENSOR_CORES
                const int row8 = lane / 4, column = lane % 4, p = row8 / F, q = row8 % F;
                double    d[4] = {0, 0, 0, 0}, last[2] = {0, 0};
                for (int at = from; at < to; at += 16) {
                    double A[8], B[4];
#pragma unroll
                    for (int u = 0; u < 4; ++u) {
                        A[2 * u] = A[2 * u + 1] = B[u] = 0;
                        const int here                 = at + 4 * u + column;
                        if (here < to) {
                            const float4 &xi    = w.xi[w.node[here]];
                            const double  x     = q == 0 ? 1. : double(w.xj[(q - 1) * w.upper + here]);
                            const double  ninth = w.block[8 * w.upper + here];
                            A[2 * u]            = xi_of(xi, p) * x;
                            A[2 * u + 1]        = xi_of(xi, p + 2) * x;
                            B[u]                = w.block[row8 * w.upper + here];
                            last[0] += A[2 * u] * ninth;
                            last[1] += A[2 * u + 1] * ninth;
                        }
                    }
                    multiply_add(d, A, B);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    last[h] += __shfl_xor_sync(0xffffffffu, last[h], 1);
                    last[h] += __shfl_xor_sync(0xffffffffu, last[h], 2);
                    put(row8 + 8 * h, 2 * column, d[2 * h]);
                    put(row8 + 8 * h, 2 * column + 1, d[2 * h + 1]);
                    if (column == h) put(row8 + 8 * h, 8, last[h]);
                }
#else
                // A lane per row, for the even and the odd entries.
                const int pq = lane % 16, p = pq / F, q = pq % F;
                double    d[C * C];
#pragma unroll
                for (int ce = 0; ce < C * C; ++ce) d[ce] = 0;
                for (int here = from + lane / 16; here < to; here += 2) {
                    const double x = xi_of(w.xi[w.node[here]], p) * (q == 0 ? 1. : double(w.xj[(q - 1) * w.upper + here]));
#pragma unroll
                    for (int ce = 0; ce < C * C; ++ce) d[ce] += x * w.block[ce * w.upper + here];
                }
                __syncwarp();
#pragma unroll
                for (int ce = 0; ce < C * C; ++ce) {
                    d[ce] += __shfl_xor_sync(0xffffffffu, d[ce], 16);
                    if (lane < 16) put(pq, ce, d[ce]);
                }
#endif
                if (turn == 0) continue;
                __syncwarp();
                const idx_t          h      = w.group[k];
                const ptrdiff_t      upper  = ptrdiff_t(row[0]) + k;
                const count_t *const mirror = &s.row_ptr[h];
                const ptrdiff_t lower = ptrdiff_t(mirror[0]) + last_up_to(int(g), mirror[1] - mirror[0], &s.col_idx[mirror[0]]);
#pragma unroll
                for (int v = lane; v < M * M; v += 32) {
                    values[upper * M * M + v] = other[v];
                    values[lower * M * M + v] = other[v % M * M + v / M];
                }
                __syncwarp();
            }
            __syncthreads();
            for (int v = t; v < M * M; v += THREADS) {
                double sum = 0;
#pragma unroll
                for (int b = 0; b < WARPS; ++b) sum += w.own[b * M * M + v] + w.own[b * M * M + v % M * M + v / M];
                values[(ptrdiff_t(row[0]) + self) * M * M + v] = float(sum);
            }
        }

    }  // namespace
#endif  // !__HIP__

    bool d_group_galerkin(const AffineSpaces &spaces, const AMGMatrix &A, DeviceWork &work, float *const values) {
#if !defined(__HIP__)
        const auto     &groups = spaces.levels.front();
        const auto     &most   = groups.most;
        const ptrdiff_t n = groups.of_node->size(), count = groups.count();
        if (spaces.components != C || spaces.dim != D || count >= HELD) return false;
        if (most.nodes > MOST_NODES || most.places >= NO_PLACE || most.entries > MOST_ENTRIES) return false;

        const size_t bytes  = GroupScratch(nullptr, most).bytes;
        int          device = 0, limit = 0;
        SFEM_CUDA_CHECK(cudaGetDevice(&device));
        SFEM_CUDA_CHECK(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
        if (bytes + 16 > size_t(limit)) return false;  // `next` is before the pool, which begins at a multiple of 16
        SFEM_CUDA_CHECK(cudaFuncSetAttribute(group_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));

        const auto               stream = work.stream();
        const AffineFrames<C, D> s(spaces, 0);
        const auto               X = work.buffer<float>(4 * n), hold = work.buffer<float>(4 * n);
        const auto               x = reinterpret_cast<float4 *>(X->data()), h = reinterpret_cast<float4 *>(hold->data());
        SFEM_LAUNCH_ITEMS(nodes_kernel, n, stream, n, s, x, h);
        if (count > 0) {
            group_kernel<<<int(count), THREADS, bytes, stream>>>(
                    s, most, x, h, A.row_ptr->data(), A.col_idx->data(), A.values->data(), values);
            SFEM_CHECK_LAUNCH(stream);
        }
        return true;
#else
        (void)spaces, (void)A, (void)work, (void)values;
        return false;
#endif
    }

}  // namespace sfem
