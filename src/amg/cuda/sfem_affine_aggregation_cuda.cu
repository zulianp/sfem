#include "sfem_affine_aggregation_cuda.hpp"

#include <limits>

#include "sfem_amg_cuda.hpp"
#include "sfem_execution_context.hpp"
#include "sfem_group_galerkin_cuda.hpp"
#include "sfem_sparse_pattern_cuda.cuh"

namespace sfem {

    namespace {

        // One thread per node.
        template <int C, int D>
        __global__ void prolongate_kernel(const ptrdiff_t n, const AffineFrames<C, D> s, const real_t *const x, real_t *const y) {
            constexpr int F = D + 1, M = C * F;
            SFEM_THREAD_ITEM(i, n);
            const idx_t g = s.of[i];
            if (g == SFEM_IDX_INVALID) return;
            const real_t *const u = &x[ptrdiff_t(g) * M];
            if (s.points) {
                real_t xi[F], v[C];
                s.at_node(i, g, xi);
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    v[c] = 0;
#pragma unroll
                    for (int p = 0; p < F; ++p) v[c] += xi[p] * u[c * F + p];
                }
                s.free_part(i, v);
#pragma unroll
                for (int c = 0; c < C; ++c) y[i * C + c] += v[c];
            } else {
                real_t shift[D], ratio;
                s.on_part(i, g, shift, ratio);
#pragma unroll
                for (int c = 0; c < C; ++c) {
                    real_t sum = u[c * F];
#pragma unroll
                    for (int d = 0; d < D; ++d) {
                        const real_t slope = u[c * F + 1 + d];
                        sum += shift[d] * slope;
                        y[i * M + c * F + 1 + d] += ratio * slope;
                    }
                    y[i * M + c * F] += sum;
                }
            }
        }

        // G threads per group.
        template <int C, int D, int G>
        __global__ void restrict_kernel(const ptrdiff_t          count,
                                        const AffineFrames<C, D> s,
                                        const real_t *const      x,
                                        real_t *const            y) {
            constexpr int   F = D + 1, M = C * F;
            const ptrdiff_t thread = (ptrdiff_t)blockIdx.x * blockDim.x + threadIdx.x, g = thread / G;
            const int       lane   = int(thread % G);
            const bool      active = g < count;
            real_t          sum[M];
#pragma unroll
            for (int e = 0; e < M; ++e) sum[e] = 0;
            if (active) {
                for (count_t k = s.first[g] + lane; k < s.first[g + 1]; k += G) {
                    const ptrdiff_t i = s.nodes[k];
                    if (s.points) {
                        real_t xi[F], r[C];
                        s.at_node(i, g, xi);
#pragma unroll
                        for (int c = 0; c < C; ++c) r[c] = x[i * C + c];
                        s.free_part(i, r);
#pragma unroll
                        for (int c = 0; c < C; ++c) {
#pragma unroll
                            for (int p = 0; p < F; ++p) sum[c * F + p] += xi[p] * r[c];
                        }
                    } else {
                        real_t shift[D], ratio;
                        s.on_part(i, g, shift, ratio);
#pragma unroll
                        for (int c = 0; c < C; ++c) {
                            const real_t *const r = &x[i * M + c * F];
                            sum[c * F] += r[0];
#pragma unroll
                            for (int d = 0; d < D; ++d) sum[c * F + 1 + d] += shift[d] * r[0] + ratio * r[1 + d];
                        }
                    }
                }
            }
#pragma unroll
            for (int e = 0; e < M; ++e)
#pragma unroll
                for (int o = G / 2; o > 0; o /= 2) sum[e] += __shfl_down_sync(0xffffffffu, sum[e], o, G);
            if (active && lane == 0) {
#pragma unroll
                for (int e = 0; e < M; ++e) y[g * M + e] = sum[e];
            }
        }

        // Past the index of any group.
        constexpr idx_t NO_GROUP = std::numeric_limits<idx_t>::max();

        // The first group after `last` that a column of row i is in, or NO_GROUP.
        template <int C, int D>
        __device__ idx_t next_met(const AffineFrames<C, D> &s,
                                  const count_t *const      rowptr,
                                  const idx_t *const        colidx,
                                  const ptrdiff_t           i,
                                  const idx_t               last) {
            idx_t ret = NO_GROUP;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                const idx_t g = s.of[colidx[k]];
                if (g != SFEM_IDX_INVALID && g > last && g < ret) ret = g;
            }
            return ret;
        }

        // The row of entry k.
        __device__ ptrdiff_t row_of(const count_t k, const ptrdiff_t n, const count_t *const rowptr) {
            ptrdiff_t lo = 0, hi = n;
            while (hi - lo > 1) {
                const ptrdiff_t mid          = lo + (hi - lo) / 2;
                (rowptr[mid] <= k ? lo : hi) = mid;
            }
            return lo;
        }

        // P^T A P in two steps. A P first: row i of it has a block for each group that the columns of row i of A are in, met one
        // after the other in ascending order. `count`: their number.
        template <int C, int D>
        __global__ void count_met_kernel(const ptrdiff_t          n,
                                         const AffineFrames<C, D> s,
                                         const count_t *const     rowptr,
                                         const idx_t *const       colidx,
                                         count_t *const           count) {
            SFEM_THREAD_ITEM(i, n);
            count_t met = 0;
            if (s.of[i] != SFEM_IDX_INVALID) {
                for (idx_t to = next_met(s, rowptr, colidx, i, -1); to != NO_GROUP; to = next_met(s, rowptr, colidx, i, to)) {
                    ++met;
                }
            }
            count[i] = met;
        }

        // Row r of the blocks of a node (R = C) or part (R = C F) i, a thread each: the sums over j of A_ij xi(j)^T, and which
        // groups they are for. Summed in double precision.
        template <int C, int D, int R>
        __global__ void coarse_columns_kernel(const ptrdiff_t          n,
                                              const AffineFrames<C, D> s,
                                              const count_t *const     rowptr,
                                              const idx_t *const       colidx,
                                              const float *const       a,
                                              const count_t *const     first,
                                              idx_t *const             met,
                                              float *const             AP) {
            constexpr int F = D + 1, M = C * F;
            SFEM_THREAD_ITEM(row, n * R);
            const ptrdiff_t i  = row / R;
            const int       r  = int(row % R);
            count_t         at = first[i];
            if (at == first[i + 1]) return;
            for (idx_t to = next_met(s, rowptr, colidx, i, -1); to != NO_GROUP; ++at) {
                double sum[M];
#pragma unroll
                for (int e = 0; e < M; ++e) sum[e] = 0;
                idx_t next = NO_GROUP;
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const idx_t j = colidx[k], g = s.of[j];
                    if (g != to) {
                        if (g != SFEM_IDX_INVALID && g > to && g < next) next = g;
                        continue;
                    }
                    if constexpr (R == C) {
                        double xi[F], of_a[C];
                        s.at_node(j, to, xi);
                        s.free_row(i, j, &a[ptrdiff_t(k) * C * C], r, of_a);
#pragma unroll
                        for (int e = 0; e < C; ++e) {
#pragma unroll
                            for (int q = 0; q < F; ++q) sum[e * F + q] += of_a[e] * xi[q];
                        }
                    } else {
                        double shift[D], ratio;
                        s.on_part(j, to, shift, ratio);
                        const float *const b = &a[(ptrdiff_t(k) * M + r) * M];
#pragma unroll
                        for (int e = 0; e < C; ++e) {
                            sum[e * F] += b[e * F];
#pragma unroll
                            for (int d = 0; d < D; ++d) sum[e * F + 1 + d] += b[e * F] * shift[d] + ratio * b[e * F + 1 + d];
                        }
                    }
                }
                if (r == 0) met[at] = to;
#pragma unroll
                for (int e = 0; e < M; ++e) AP[(ptrdiff_t(at) * R + r) * M + e] = float(sum[e]);
                to = next;
            }
        }

        // Row c F + p of a block of P^T A P, a thread each: the sum over the nodes i of its group that meet the other of xi_p(i)
        // times row c of theirs in A P, or over its parts.
        template <int C, int D, int R>
        __global__ void coarse_rows_kernel(const ptrdiff_t          blocks,
                                           const ptrdiff_t          count,
                                           const AffineFrames<C, D> s,
                                           const count_t *const     first,
                                           const idx_t *const       met,
                                           const float *const       AP,
                                           float *const             values) {
            constexpr int F = D + 1, M = C * F;
            SFEM_THREAD_ITEM(row, blocks * M);
            const ptrdiff_t k = row / M;
            const int       r = int(row % M), c = r / F, p = r % F;
            const ptrdiff_t g  = row_of(k, count, s.row_ptr);
            const idx_t     to = s.col_idx[k];
            double          sum[M];
#pragma unroll
            for (int e = 0; e < M; ++e) sum[e] = 0;
            for (count_t m = s.first[g]; m < s.first[g + 1]; ++m) {
                const ptrdiff_t i    = s.nodes[m];
                const count_t   last = first[i + 1];
                count_t         at   = first[i];
                while (at < last && met[at] < to) ++at;
                if (at == last || met[at] != to) continue;
                if constexpr (R == C) {
                    double xi[F];
                    s.at_node(i, g, xi);
                    const float *const b = &AP[(ptrdiff_t(at) * R + c) * M];
#pragma unroll
                    for (int e = 0; e < M; ++e) sum[e] += xi[p] * b[e];
                } else {
                    double shift[D], ratio;
                    s.on_part(i, g, shift, ratio);
                    const float *const b = &AP[(ptrdiff_t(at) * R + r) * M], *const value = &AP[(ptrdiff_t(at) * R + c * F) * M];
                    const double slope = p > 0 ? shift[p - 1] : 0, scale = p > 0 ? ratio : 1;
#pragma unroll
                    for (int e = 0; e < M; ++e) sum[e] += scale * b[e] + slope * value[e];
                }
            }
#pragma unroll
            for (int e = 0; e < M; ++e) values[row * M + e] = float(sum[e]);
        }

        template <class F>
        void with_frames(const AffineSpaces &s, const int level, F &&f) {
            switch (s.components * 10 + s.dim) {
                case 12:
                    return f(AffineFrames<1, 2>(s, level));
                case 13:
                    return f(AffineFrames<1, 3>(s, level));
                case 22:
                    return f(AffineFrames<2, 2>(s, level));
                case 33:
                    return f(AffineFrames<3, 3>(s, level));
                default:
                    SFEM_ERROR("affine_aggregation: %d components in %dD\n", s.components, s.dim);
            }
        }

        template <int C, int D>
        void launch_prolongation(const AffineFrames<C, D> &s,
                                 const ptrdiff_t           n,
                                 const real_t *const       x,
                                 real_t *const             y,
                                 const cudaStream_t        stream) {
            constexpr auto kernel = prolongate_kernel<C, D>;
            SFEM_LAUNCH_ITEMS(kernel, n, stream, n, s, x, y);
        }

        template <int C, int D>
        void launch_restriction(const AffineFrames<C, D> &s,
                                const ptrdiff_t           count,
                                const real_t *const       x,
                                real_t *const             y,
                                const cudaStream_t        stream) {
            const int threads = 128;
            if (count <= 0) return;
            if (s.points) {
                restrict_kernel<C, D, 16><<<(count * 16 + threads - 1) / threads, threads, 0, stream>>>(count, s, x, y);
            } else {
                restrict_kernel<C, D, 2><<<(count * 2 + threads - 1) / threads, threads, 0, stream>>>(count, s, x, y);
            }
            SFEM_CHECK_LAUNCH(stream);
        }

        // R: rows of a block of A.
        template <int C, int D, int R>
        void launch_galerkin(const AffineFrames<C, D> &s,
                             const ptrdiff_t           n,
                             const ptrdiff_t           count,
                             const ptrdiff_t           blocks,
                             const AMGMatrix          &A,
                             DeviceWork               &work,
                             float *const              values) {
            constexpr int        M      = C * (D + 1);
            const auto           stream = work.stream();
            const count_t *const rowptr = A.row_ptr->data();
            const idx_t *const   colidx = A.col_idx->data();
            const auto           in_row = work.buffer<count_t>(n), first = work.buffer<count_t>(n + 1);
            constexpr auto       count_met = count_met_kernel<C, D>;
            SFEM_LAUNCH_ITEMS(count_met, n, stream, n, s, rowptr, colidx, in_row->data());
            const ptrdiff_t entries = d_row_pointers(work.shared_from_this(), n, in_row->data(), first);
            const auto      met     = work.buffer<idx_t>(entries);
            const auto      AP      = work.buffer<float>(entries * R * M);
            constexpr auto  columns = coarse_columns_kernel<C, D, R>;
            constexpr auto  rows    = coarse_rows_kernel<C, D, R>;
            SFEM_LAUNCH_ITEMS(
                    columns, n * R, stream, n, s, rowptr, colidx, A.values->data(), first->data(), met->data(), AP->data());
            SFEM_LAUNCH_ITEMS(rows, blocks * M, stream, blocks, count, s, first->data(), met->data(), AP->data(), values);
        }

    }  // namespace

    std::shared_ptr<Operator<real_t>> d_prolongation_op(const std::shared_ptr<AffineSpaces> &spaces, const int level) {
        const auto     &groups = spaces->levels[level];
        const ptrdiff_t n      = groups.of_node->size();
        const auto      stream = (cudaStream_t)default_device_stream();
        return make_op<real_t>(
                n * (level == 0 ? spaces->components : spaces->functions()),
                groups.count() * spaces->functions(),
                [=](const real_t *const x, real_t *const y) {
                    with_frames(*spaces, level, [&](const auto &s) { launch_prolongation(s, n, x, y, stream); });
                },
                EXECUTION_SPACE_DEVICE,
                OperatorOutput::ADDED);
    }

    std::shared_ptr<Operator<real_t>> d_restriction_op(const std::shared_ptr<AffineSpaces> &spaces, const int level) {
        const auto     &groups = spaces->levels[level];
        const ptrdiff_t n = groups.of_node->size(), count = groups.count();
        const auto      stream = (cudaStream_t)default_device_stream();
        return make_op<real_t>(
                count * spaces->functions(),
                n * (level == 0 ? spaces->components : spaces->functions()),
                [=](const real_t *const x, real_t *const y) {
                    with_frames(*spaces, level, [&](const auto &s) { launch_restriction(s, count, x, y, stream); });
                },
                EXECUTION_SPACE_DEVICE,
                OperatorOutput::REPLACED);
    }

    std::shared_ptr<AMGMatrix> d_galerkin(const AffineSpaces &spaces, const int level, const AMGMatrix &A) {
        SFEM_TRACE_SCOPE("amg::d_affine_galerkin");
        const auto        &groups = spaces.levels[level];
        const int          M      = spaces.functions();
        const ptrdiff_t    n = groups.of_node->size(), count = groups.count(), blocks = groups.col_idx->size();
        const auto         work   = DeviceWork::create(default_device_stream());
        const auto         values = smesh::create_device_buffer<float>(blocks * M * M);
        // In one step where it can be: 134 us instead of 545 on LDP24 (TET4, 466,602 dofs).
        const bool done = level == 0 && d_group_galerkin(spaces, A, *work, values->data());
        if (!done)
            with_frames(spaces, level, [&](const auto &s) {
                using S = std::decay_t<decltype(s)>;
                if (level == 0) {
                    launch_galerkin<S::M / S::F, S::F - 1, S::M / S::F>(s, n, count, blocks, A, *work, values->data());
                } else {
                    launch_galerkin<S::M / S::F, S::F - 1, S::M>(s, n, count, blocks, A, *work, values->data());
                }
            });
        return d_amg_matrix(count, count, M, M, groups.row_ptr, groups.col_idx, values);
    }

}  // namespace sfem
