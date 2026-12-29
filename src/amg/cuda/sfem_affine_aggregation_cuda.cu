#include "sfem_affine_aggregation_cuda.hpp"

#include "sfem_amg_cuda.hpp"
#include "sfem_execution_context.hpp"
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

        static __device__ count_t place_of(const idx_t column, count_t lo, const count_t end, const idx_t *const colidx) {
            count_t hi = end;
            while (lo < hi) {
                const count_t mid = lo + (hi - lo) / 2;
                if (colidx[mid] < column) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }

        // Row c F + p of the blocks of a group, a thread each: the sum over its nodes i of xi_p(i) sum_j A_ij xi(j)^T. The
        // threads of a group read the same entries at the same time.
        template <int C, int D>
        __global__ void galerkin_kernel(const ptrdiff_t          count,
                                        const AffineFrames<C, D> s,
                                        const count_t *const     rowptr,
                                        const idx_t *const       colidx,
                                        const float *const       a,
                                        double *const            sums,
                                        float *const             values) {
            constexpr int F = D + 1, M = C * F;
            SFEM_THREAD_ITEM(row, count * M);
            const ptrdiff_t g = row / M;
            const int       r = int(row % M), c = r / F, p = r % F;
            const count_t   first = s.row_ptr[g], last = s.row_ptr[g + 1];
            for (count_t k = first; k < last; ++k) {
#pragma unroll
                for (int e = 0; e < M; ++e) sums[(ptrdiff_t(k) * M + r) * M + e] = 0;
            }
            // Of the group's own functions, and of the last other one met: most neighbours are in these.
            const count_t own = place_of(idx_t(g), first, last, s.col_idx);
            double        diagonal[M], other[M];
#pragma unroll
            for (int e = 0; e < M; ++e) diagonal[e] = other[e] = 0;
            count_t    at       = -1;
            idx_t      at_group = SFEM_IDX_INVALID;
            const auto flush    = [&]() {
                if (at < 0) return;
#pragma unroll
                for (int e = 0; e < M; ++e) {
                    sums[(ptrdiff_t(at) * M + r) * M + e] += other[e];
                    other[e] = 0;
                }
            };
            for (count_t m = s.first[g]; m < s.first[g + 1]; ++m) {
                const ptrdiff_t i = s.nodes[m];
                // Row r of T_i^T A: for a node of the mesh its row c times xi_p, for a part its row (c, p) times ratio and
                // its row (c, 0) times shift.
                double weight = 1, slope = 0;
                if (s.points) {
                    double xi[F];
                    s.at_node(i, g, xi);
                    weight = xi[p];
                    if (s.is_held(i * C + c)) continue;
                } else if (p > 0) {
                    double shift[D], ratio;
                    s.on_part(i, g, shift, ratio);
                    weight = ratio;
                    slope  = shift[p - 1];
                }
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const idx_t j = colidx[k], to = s.of[j];
                    if (to == SFEM_IDX_INVALID) continue;
                    double part[M];
                    if (s.points) {
                        double xi[F], of_a[C];
                        s.at_node(j, to, xi);
                        s.free_row(i, j, &a[ptrdiff_t(k) * C * C], c, of_a);
#pragma unroll
                        for (int e = 0; e < C; ++e) {
                            const double v = weight * of_a[e];
#pragma unroll
                            for (int q = 0; q < F; ++q) part[e * F + q] = v * xi[q];
                        }
                    } else {
                        double shift[D], ratio;
                        s.on_part(j, to, shift, ratio);
                        const float *const b = &a[ptrdiff_t(k) * M * M];
#pragma unroll
                        for (int e = 0; e < C; ++e) {
                            double v[F];
#pragma unroll
                            for (int q = 0; q < F; ++q) {
                                v[q] = weight * b[r * M + e * F + q];
                                if (p > 0) v[q] += slope * b[c * F * M + e * F + q];
                            }
                            part[e * F] = v[0];
#pragma unroll
                            for (int d = 0; d < D; ++d) part[e * F + 1 + d] = v[0] * shift[d] + ratio * v[1 + d];
                        }
                    }
                    if (to == g) {
#pragma unroll
                        for (int e = 0; e < M; ++e) diagonal[e] += part[e];
                        continue;
                    }
                    if (to != at_group) {
                        flush();
                        at_group = to;
                        at       = place_of(to, first, last, s.col_idx);
                    }
#pragma unroll
                    for (int e = 0; e < M; ++e) other[e] += part[e];
                }
            }
            flush();
            for (count_t k = first; k < last; ++k) {
                for (int e = 0; e < M; ++e) {
                    const ptrdiff_t to = (ptrdiff_t(k) * M + r) * M + e;
                    values[to]         = float(k == own ? diagonal[e] : sums[to]);
                }
            }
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

        template <int C, int D>
        void launch_galerkin(const AffineFrames<C, D> &s,
                             const ptrdiff_t           count,
                             const AMGMatrix          &A,
                             double *const             sums,
                             float *const              values,
                             const cudaStream_t        stream) {
            constexpr auto  kernel = galerkin_kernel<C, D>;
            const ptrdiff_t rows   = count * C * (D + 1);
            SFEM_LAUNCH_ITEMS(
                    kernel, rows, stream, count, s, A.row_ptr->data(), A.col_idx->data(), A.values->data(), sums, values);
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
        const ptrdiff_t    count = groups.count(), entries = ptrdiff_t(groups.col_idx->size()) * M * M;
        const auto         work   = DeviceWork::create(default_device_stream());
        const cudaStream_t stream = work->stream();
        const auto         sums   = work->buffer<double>(entries);
        const auto         values = smesh::create_device_buffer<float>(entries);
        with_frames(spaces, level, [&](const auto &s) { launch_galerkin(s, count, A, sums->data(), values->data(), stream); });
        return d_amg_matrix(count, count, M, M, groups.row_ptr, groups.col_idx, values);
    }

}  // namespace sfem
