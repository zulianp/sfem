#include "sfem_affine_aggregation.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_corner_transfer.hpp"
#include "sfem_fresh_buffer.hpp"
#include "sfem_mask.hpp"
#include "sfem_team.h"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_affine_aggregation_cuda.hpp"
#include "smesh_device_buffer.hpp"
#endif

namespace sfem {

    namespace {

        /// Sweeps over the nodes; the iterations of the solver gain nothing from more.
        constexpr int SWEEPS = 10;
        /// Fewer nodes do not carry an affine function in each component well.
        constexpr int SMALLEST = 12;

        // The nodes a level's groups are made of. Coordinates are integers, 2^24 along the longest side of the mesh, and
        // summed as such: the groups are the same for any number of threads.
        struct Nodes {
            ptrdiff_t            n{0};
            int                  dim{0};
            const count_t       *rowptr{nullptr};
            const idx_t         *colidx{nullptr};
            std::vector<int64_t> sum;     // [node][dim], of the nodes of the mesh in it
            std::vector<int64_t> weight;  // how many those are, 0 for a node left out
            std::vector<double>  spread;  // the sum of their squared distances to its centre; none on the mesh
        };

        // The nodes that take part, along a space-filling curve.
        std::vector<idx_t> along_curve(const Nodes &nodes) {
            struct Entry {
                uint64_t key;
                idx_t    node;
                bool     operator<(const Entry &other) const { return key != other.key ? key < other.key : node < other.node; }
            };
            constexpr int      BUCKETS = 1 << 12, SHIFT = 63 - 12;
            const int          dim = nodes.dim;
            std::vector<Entry> entries(nodes.n), sorted(nodes.n);
            const auto         key = [&](const ptrdiff_t i) {
                uint64_t ret = 0;
                for (int d = 0; d < dim; ++d) {
                    const auto at = uint64_t(nodes.sum[i * dim + d] / nodes.weight[i]) >> 3;
                    for (int bit = 0; bit < 21; ++bit) ret |= ((at >> bit) & 1) << (dim * bit + d + (3 - dim) * 21);
                }
                return ret;
            };
            const int              threads = sfem_team_max_threads();
            std::vector<ptrdiff_t> counts(size_t(threads) * BUCKETS, 0), begin(BUCKETS + 1, 0);
#pragma omp parallel num_threads(threads)
            {
                ptrdiff_t *const mine = &counts[size_t(sfem_team_current(0).tid) * BUCKETS];
#pragma omp for schedule(static)
                for (ptrdiff_t i = 0; i < nodes.n; ++i) {
                    if (!nodes.weight[i]) continue;
                    entries[i] = {key(i), idx_t(i)};
                    mine[entries[i].key >> SHIFT]++;
                }
#pragma omp single
                {
                    ptrdiff_t at = 0;
                    for (int b = 0; b < BUCKETS; ++b) {
                        begin[b] = at;
                        for (int t = 0; t < threads; ++t) at += std::exchange(counts[size_t(t) * BUCKETS + b], at);
                    }
                    begin[BUCKETS] = at;
                }
#pragma omp for schedule(static)
                for (ptrdiff_t i = 0; i < nodes.n; ++i) {
                    if (nodes.weight[i]) sorted[mine[entries[i].key >> SHIFT]++] = entries[i];
                }
#pragma omp for schedule(dynamic, 1)
                for (int b = 0; b < BUCKETS; ++b) std::sort(sorted.begin() + begin[b], sorted.begin() + begin[b + 1]);
            }
            std::vector<idx_t> ret(begin[BUCKETS]);
#pragma omp parallel for schedule(static)
            for (ptrdiff_t k = 0; k < ptrdiff_t(ret.size()); ++k) ret[k] = sorted[k].node;
            return ret;
        }

        // The sums of the nodes in each group.
        struct Sums {
            std::vector<int64_t> sum, weight, nodes;

            Sums(const Nodes &n, const std::vector<idx_t> &of, const ptrdiff_t count)
                : sum(count * n.dim, 0), weight(count, 0), nodes(count, 0) {
#pragma omp parallel for schedule(static)
                for (ptrdiff_t i = 0; i < n.n; ++i) {
                    if (of[i] != SFEM_IDX_INVALID) add(n, i, of[i], 1);
                }
            }

            void add(const Nodes &n, const ptrdiff_t i, const idx_t g, const int sign) {
                for (int d = 0; d < n.dim; ++d) {
#pragma omp atomic update
                    sum[ptrdiff_t(g) * n.dim + d] += sign * n.sum[i * n.dim + d];
                }
#pragma omp atomic update
                weight[g] += sign * n.weight[i];
#pragma omp atomic update
                nodes[g] += sign;
            }
        };

        // The squared distance from node i to the centre of group g.
        double distance(const Nodes &n, const ptrdiff_t i, const double *const centre) {
            double ret = 0;
            for (int d = 0; d < n.dim; ++d) {
                const double by = double(n.sum[i * n.dim + d]) / double(n.weight[i]) - centre[d];
                ret += by * by;
            }
            return ret;
        }

        // Compact groups of about `size` nodes each: chunks of a space-filling curve, then each node over and over to the
        // nearest centre among its own group's and its neighbours' (Lloyd's method, without a search and with groups that
        // stay within a connected body). What is not connected to most of its group, and groups of fewer than `smallest`
        // nodes, go to the neighbouring groups. Returns how many there are.
        ptrdiff_t group(const Nodes &nodes, const double size, const int smallest, std::vector<idx_t> &of) {
            SFEM_TRACE_SCOPE("amg::affine_groups");
            const auto      curve = along_curve(nodes);
            const ptrdiff_t total = ptrdiff_t(curve.size()),
                            count = std::max(ptrdiff_t(1), ptrdiff_t(std::llround(double(total) / size)));
            const int       dim   = nodes.dim;
            of.assign(nodes.n, SFEM_IDX_INVALID);
            if (total == 0) return 0;
#pragma omp parallel for schedule(static)
            for (ptrdiff_t k = 0; k < total; ++k) of[curve[k]] = idx_t(k * count / total);

            std::vector<idx_t>  next(of);
            std::vector<double> centre(count * dim);
            Sums                sums(nodes, of, count);
            const auto          update_centres = [&]() {
#pragma omp parallel for schedule(static)
                for (ptrdiff_t g = 0; g < count; ++g) {
                    for (int d = 0; d < dim; ++d) {
                        centre[g * dim + d] = double(sums.sum[g * dim + d]) / double(std::max(int64_t(1), sums.weight[g]));
                    }
                }
            };
            // To the nearest centre among the neighbours' groups `which` accepts, or `own`.
            const auto nearest = [&](const ptrdiff_t i, const idx_t own, const auto &which) {
                idx_t  best = own;
                double by   = own == SFEM_IDX_INVALID ? 0 : distance(nodes, i, &centre[ptrdiff_t(own) * dim]);
                for (count_t k = nodes.rowptr[i]; k < nodes.rowptr[i + 1]; ++k) {
                    const idx_t j = nodes.colidx[k], g = j < nodes.n ? of[j] : SFEM_IDX_INVALID;
                    if (g == SFEM_IDX_INVALID || g == best || g == own || !which(j)) continue;
                    const double to = distance(nodes, i, &centre[ptrdiff_t(g) * dim]);
                    if (best == SFEM_IDX_INVALID || to < by || (to == by && g < best)) {
                        best = g;
                        by   = to;
                    }
                }
                return best;
            };
            for (int sweep = 0; sweep < SWEEPS; ++sweep) {
                update_centres();
#pragma omp parallel
                {
#pragma omp for schedule(static)
                    for (ptrdiff_t i = 0; i < nodes.n; ++i) {
                        if (of[i] != SFEM_IDX_INVALID) next[i] = nearest(i, of[i], [](idx_t) { return true; });
                    }
#pragma omp for schedule(static)
                    for (ptrdiff_t i = 0; i < nodes.n; ++i) {
                        if (next[i] == of[i]) continue;
                        sums.add(nodes, i, of[i], -1);
                        sums.add(nodes, i, next[i], 1);
                        of[i] = next[i];
                    }
                }
            }
            update_centres();

            // The largest connected piece of each group stays.
            std::vector<uint8_t> loose(nodes.n, 0);
            {
                std::vector<count_t> first(count + 1, 0);
                std::vector<idx_t>   member(total), piece(nodes.n, SFEM_IDX_INVALID);
                for (ptrdiff_t g = 0; g < count; ++g) first[g + 1] = first[g] + count_t(sums.nodes[g]);
                std::vector<count_t> at(first.begin(), first.end() - 1);
                for (ptrdiff_t i = 0; i < nodes.n; ++i) {
                    if (of[i] != SFEM_IDX_INVALID) member[at[of[i]]++] = idx_t(i);
                }
#pragma omp parallel
                {
                    std::vector<idx_t> queue;
#pragma omp for schedule(dynamic, 64)
                    for (ptrdiff_t g = 0; g < count; ++g) {
                        idx_t  kept = SFEM_IDX_INVALID;
                        size_t most = 0;
                        for (count_t k = first[g]; k < first[g + 1]; ++k) {
                            const idx_t root = member[k];
                            if (piece[root] != SFEM_IDX_INVALID) continue;
                            queue.assign(1, root);
                            piece[root] = root;
                            for (size_t q = 0; q < queue.size(); ++q) {
                                for (count_t e = nodes.rowptr[queue[q]]; e < nodes.rowptr[queue[q] + 1]; ++e) {
                                    const idx_t j = nodes.colidx[e];
                                    if (j >= nodes.n || of[j] != g || piece[j] != SFEM_IDX_INVALID) continue;
                                    piece[j] = root;
                                    queue.push_back(j);
                                }
                            }
                            if (queue.size() > most) {
                                most = queue.size();
                                kept = root;
                            }
                        }
                        for (count_t k = first[g]; k < first[g + 1]; ++k) {
                            loose[member[k]] = piece[member[k]] != kept || int(most) < smallest;
                        }
                    }
                }
            }
            for (bool any = true; any;) {
                any = false;
#pragma omp parallel for schedule(static) reduction(|| : any)
                for (ptrdiff_t i = 0; i < nodes.n; ++i) {
                    if (!loose[i]) continue;
                    next[i] = nearest(i, SFEM_IDX_INVALID, [&](const idx_t j) { return !loose[j]; });
                    any     = any || next[i] != SFEM_IDX_INVALID;
                }
                if (!any) break;
#pragma omp parallel for schedule(static)
                for (ptrdiff_t i = 0; i < nodes.n; ++i) {
                    if (!loose[i] || next[i] == SFEM_IDX_INVALID) continue;
                    of[i]    = next[i];
                    loose[i] = 0;
                }
            }

            // The groups left, in their order; behind them the bodies too small to have one.
            std::vector<idx_t> number(count, 0);
            for (ptrdiff_t i = 0; i < nodes.n; ++i) {
                if (of[i] != SFEM_IDX_INVALID && !loose[i]) number[of[i]] = 1;
            }
            ptrdiff_t left = 0;
            for (auto &g : number) g = g ? idx_t(left++) : SFEM_IDX_INVALID;
            std::vector<idx_t> queue;
            for (ptrdiff_t i = 0; i < nodes.n; ++i) {
                if (of[i] == SFEM_IDX_INVALID) continue;
                if (!loose[i]) {
                    of[i] = number[of[i]];
                    continue;
                }
                if (loose[i] == 2) continue;
                queue.assign(1, idx_t(i));
                loose[i] = 2;
                for (size_t q = 0; q < queue.size(); ++q) {
                    for (count_t e = nodes.rowptr[queue[q]]; e < nodes.rowptr[queue[q] + 1]; ++e) {
                        const idx_t j = nodes.colidx[e];
                        if (j >= nodes.n || of[j] == SFEM_IDX_INVALID || loose[j] != 1) continue;
                        loose[j] = 2;
                        queue.push_back(j);
                    }
                }
                for (const idx_t j : queue) of[j] = idx_t(left);
                ++left;
            }
            return left;
        }

        // What a level keeps of its groups, and the pattern of the matrix on them. `spread`: theirs, for the next level.
        AffineGroups describe(const Nodes              &nodes,
                              const std::vector<idx_t> &of,
                              const ptrdiff_t           count,
                              const double *const       origin,
                              const double              unit,
                              std::vector<double>      &spread) {
            SFEM_TRACE_SCOPE("amg::affine_pattern");
            AffineGroups ret;
            ret.of_node = create_host_buffer<idx_t>(nodes.n);
            std::copy(of.begin(), of.end(), ret.of_node->data());
            const Sums sums(nodes, of, count);
            ret.first            = create_host_buffer<count_t>(count + 1);
            count_t *const first = ret.first->data();
            for (ptrdiff_t g = 0; g < count; ++g) first[g + 1] = first[g] + count_t(sums.nodes[g]);
            ret.nodes = create_host_buffer<idx_t>(first[count]);
            std::vector<count_t> at(first, first + count);
            for (ptrdiff_t i = 0; i < nodes.n; ++i) {
                if (of[i] != SFEM_IDX_INVALID) ret.nodes->data()[at[of[i]]++] = idx_t(i);
            }

            // The size: the root mean square of the distances of the mesh's nodes to the centre. With those of the parts'
            // centres a group of one part has none, and its functions no common scale: the 16-bit codes lose the small
            // ones (LDP24HX: three times the iterations).
            spread.assign(count, 0);
            ret.frame                = create_host_buffer<real_t>(4 * count);
            real_t *const      frame = ret.frame->data();
            const idx_t *const node  = ret.nodes->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t g = 0; g < count; ++g) {
                double centre[3] = {0, 0, 0}, square = 0;
                for (int d = 0; d < nodes.dim; ++d) {
                    centre[d]        = double(sums.sum[g * nodes.dim + d]) / double(sums.weight[g]);
                    frame[4 * g + d] = real_t(origin[d] + unit * centre[d]);
                }
                for (count_t k = first[g]; k < first[g + 1]; ++k) {
                    square += double(nodes.weight[node[k]]) * distance(nodes, node[k], centre);
                    if (!nodes.spread.empty()) square += nodes.spread[node[k]];
                }
                spread[g]         = square;
                const double size = unit * std::sqrt(square / double(sums.weight[g]));
                frame[4 * g + 3]  = real_t(size > 0 ? 1 / size : 1);
            }

            ret.row_ptr          = create_host_buffer<count_t>(count + 1);
            count_t *const row   = ret.row_ptr->data();
            const auto     fills = [&](const bool counts, idx_t *const col) {
#pragma omp parallel
                {
                    std::vector<idx_t> seen(count, SFEM_IDX_INVALID), columns;
#pragma omp for schedule(dynamic, 16)
                    for (ptrdiff_t g = 0; g < count; ++g) {
                        columns.clear();
                        for (count_t m = first[g]; m < first[g + 1]; ++m) {
                            const idx_t i = node[m];
                            for (count_t k = nodes.rowptr[i]; k < nodes.rowptr[i + 1]; ++k) {
                                const idx_t j = nodes.colidx[k], to = j < nodes.n ? of[j] : SFEM_IDX_INVALID;
                                if (to == SFEM_IDX_INVALID || seen[to] == g) continue;
                                seen[to] = idx_t(g);
                                columns.push_back(to);
                            }
                        }
                        if (counts) {
                            row[g + 1] = count_t(columns.size());
                        } else {
                            std::sort(columns.begin(), columns.end());
                            std::copy(columns.begin(), columns.end(), &col[row[g]]);
                        }
                    }
                }
            };
            fills(true, nullptr);
            for (ptrdiff_t g = 0; g < count; ++g) row[g + 1] += row[g];
            ret.col_idx = create_host_buffer<idx_t>(row[count]);
            fills(false, ret.col_idx->data());

            int most_nodes = 0, most_places = 0, most_entries = 0, most_upper = 0;
#pragma omp parallel for schedule(dynamic, 16) reduction(max : most_nodes, most_places, most_entries, most_upper)
            for (ptrdiff_t g = 0; g < count; ++g) {
                count_t entries = 0, upper = 0;
                for (count_t m = first[g]; m < first[g + 1]; ++m) {
                    const idx_t i = node[m];
                    entries += nodes.rowptr[i + 1] - nodes.rowptr[i];
                    for (count_t k = nodes.rowptr[i]; k < nodes.rowptr[i + 1]; ++k) {
                        const idx_t j = nodes.colidx[k], to = j < nodes.n ? of[j] : SFEM_IDX_INVALID;
                        if (to != SFEM_IDX_INVALID && (to > g || (to == g && j >= i))) ++upper;
                    }
                }
                most_nodes   = std::max(most_nodes, int(first[g + 1] - first[g]));
                most_places  = std::max(most_places, int(row[g + 1] - row[g]));
                most_entries = std::max(most_entries, int(entries));
                most_upper   = std::max(most_upper, int(upper));
            }
            ret.most = {most_nodes, most_places, most_entries, most_upper};
            return ret;
        }

        template <int C, int D>
        void galerkin(const AffineFrames<C, D> &s,
                      const ptrdiff_t           count,
                      const bool                of_mesh,
                      const AMGMatrix          &A,
                      float *const              values) {
            constexpr int        F = D + 1, M = C * F;
            const count_t *const rowptr = A.row_ptr->data();
            const idx_t *const   colidx = A.col_idx->data();
            const float *const   a      = A.values->data();
            count_t              widest = 0;
            for (ptrdiff_t g = 0; g < count; ++g) widest = std::max(widest, s.row_ptr[g + 1] - s.row_ptr[g]);
#pragma omp parallel
            {
                auto           place_ = create_host_buffer<count_t>(count);
                auto           used_  = create_host_buffer<count_t>(widest);
                auto           sums_  = create_host_buffer<double>(ptrdiff_t(widest) * M * M);
                auto           part_  = create_host_buffer<double>(ptrdiff_t(widest) * M * M);
                count_t *const place = place_->data(), *const used = used_->data();
                double *const sums = sums_->data(), *const part = part_->data();
#pragma omp for schedule(dynamic, 16)
                for (ptrdiff_t g = 0; g < count; ++g) {
                    const count_t begin = s.row_ptr[g], width = s.row_ptr[g + 1] - begin;
                    for (count_t k = 0; k < width; ++k) place[s.col_idx[begin + k]] = k;
                    std::fill(sums, sums + ptrdiff_t(width) * M * M, 0.);
                    for (count_t m = s.first[g]; m < s.first[g + 1]; ++m) {
                        const idx_t i = s.nodes[m];
                        // The parts of node i's rows in each group, summed over its nodes first: there are few groups.
                        int        n_used  = 0;
                        const auto part_of = [&](const idx_t to, const int size) {
                            const count_t at = place[to];
                            int           u  = 0;
                            while (u < n_used && used[u] != at) ++u;
                            if (u == n_used) {
                                used[n_used++] = at;
                                std::fill(&part[ptrdiff_t(u) * size], &part[ptrdiff_t(u + 1) * size], 0.);
                            }
                            return &part[ptrdiff_t(u) * size];
                        };
                        if (of_mesh) {
                            constexpr int SIZE = C * C * F;
                            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                                const idx_t j = colidx[k], to = s.of[j];
                                if (to == SFEM_IDX_INVALID) continue;
                                double *const w = part_of(to, SIZE);
                                double        xi[F];
                                s.at_node(j, to, xi);
                                for (int c = 0; c < C; ++c) {
                                    double row[C];
                                    s.free_row(i, j, &a[ptrdiff_t(k) * C * C], c, row);
                                    for (int e = 0; e < C; ++e) {
                                        for (int q = 0; q < F; ++q) w[(c * C + e) * F + q] += row[e] * xi[q];
                                    }
                                }
                            }
                            double xi[F];
                            s.at_node(i, g, xi);
                            for (int u = 0; u < n_used; ++u) {
                                double *const       sum = &sums[ptrdiff_t(used[u]) * M * M];
                                const double *const w   = &part[ptrdiff_t(u) * SIZE];
                                for (int c = 0; c < C; ++c) {
                                    for (int p = 0; p < F; ++p) {
                                        double *const to = &sum[(c * F + p) * M];
                                        for (int e = 0; e < M; ++e) to[e] += xi[p] * w[c * M + e];
                                    }
                                }
                            }
                        } else {
                            constexpr int SIZE = M * M;
                            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                                const idx_t j = colidx[k], to = s.of[j];
                                if (to == SFEM_IDX_INVALID) continue;
                                double *const      w = part_of(to, SIZE);
                                const float *const b = &a[ptrdiff_t(k) * M * M];
                                double             shift[D], ratio;
                                s.on_part(j, to, shift, ratio);
                                for (int r = 0; r < M; ++r) {
                                    for (int e = 0; e < C; ++e) {
                                        const double constant = b[r * M + e * F];
                                        w[r * M + e * F] += constant;
                                        for (int d = 0; d < D; ++d) {
                                            w[r * M + e * F + 1 + d] += constant * shift[d] + ratio * b[r * M + e * F + 1 + d];
                                        }
                                    }
                                }
                            }
                            double shift[D], ratio;
                            s.on_part(i, g, shift, ratio);
                            for (int u = 0; u < n_used; ++u) {
                                double *const       sum = &sums[ptrdiff_t(used[u]) * M * M];
                                const double *const w   = &part[ptrdiff_t(u) * SIZE];
                                for (int c = 0; c < C; ++c) {
                                    const double *const constant = &w[c * F * M];
                                    for (int e = 0; e < M; ++e) sum[c * F * M + e] += constant[e];
                                    for (int d = 0; d < D; ++d) {
                                        double *const       to   = &sum[(c * F + 1 + d) * M];
                                        const double *const from = &w[(c * F + 1 + d) * M];
                                        for (int e = 0; e < M; ++e) to[e] += shift[d] * constant[e] + ratio * from[e];
                                    }
                                }
                            }
                        }
                    }
                    float *const out = &values[ptrdiff_t(begin) * M * M];
                    for (ptrdiff_t e = 0; e < ptrdiff_t(width) * M * M; ++e) out[e] = float(sums[e]);
                }
            }
        }

        template <int C, int D>
        void prolongate(const AffineFrames<C, D> &s,
                        const bool                of_mesh,
                        const ptrdiff_t           begin,
                        const ptrdiff_t           end,
                        const real_t *const       x,
                        real_t *const             y) {
            constexpr int F = D + 1, M = C * F;
            for (ptrdiff_t i = begin; i < end; ++i) {
                const idx_t g = s.of[i];
                if (g == SFEM_IDX_INVALID) continue;
                const real_t *const u = &x[ptrdiff_t(g) * M];
                if (of_mesh) {
                    real_t xi[F], v[C];
                    s.at_node(i, g, xi);
                    for (int c = 0; c < C; ++c) {
                        v[c] = 0;
                        for (int p = 0; p < F; ++p) v[c] += xi[p] * u[c * F + p];
                    }
                    s.free_part(i, v);
                    for (int c = 0; c < C; ++c) y[i * C + c] += v[c];
                } else {
                    real_t shift[D], ratio;
                    s.on_part(i, g, shift, ratio);
                    for (int c = 0; c < C; ++c) {
                        real_t sum = u[c * F];
                        for (int d = 0; d < D; ++d) {
                            sum += shift[d] * u[c * F + 1 + d];
                            y[i * M + c * F + 1 + d] += ratio * u[c * F + 1 + d];
                        }
                        y[i * M + c * F] += sum;
                    }
                }
            }
        }

        template <int C, int D>
        void restrict_to(const AffineFrames<C, D> &s,
                         const bool                of_mesh,
                         const ptrdiff_t           begin,
                         const ptrdiff_t           end,
                         const real_t *const       x,
                         real_t *const             y) {
            constexpr int F = D + 1, M = C * F;
            for (ptrdiff_t g = begin; g < end; ++g) {
                real_t sum[M] = {0};
                for (count_t k = s.first[g]; k < s.first[g + 1]; ++k) {
                    const ptrdiff_t i = s.nodes[k];
                    if (of_mesh) {
                        real_t xi[F], r[C];
                        s.at_node(i, g, xi);
                        for (int c = 0; c < C; ++c) r[c] = x[i * C + c];
                        s.free_part(i, r);
                        for (int c = 0; c < C; ++c) {
                            for (int p = 0; p < F; ++p) sum[c * F + p] += xi[p] * r[c];
                        }
                    } else {
                        real_t shift[D], ratio;
                        s.on_part(i, g, shift, ratio);
                        for (int c = 0; c < C; ++c) {
                            const real_t *const r = &x[i * M + c * F];
                            sum[c * F] += r[0];
                            for (int d = 0; d < D; ++d) sum[c * F + 1 + d] += shift[d] * r[0] + ratio * r[1 + d];
                        }
                    }
                }
                for (int e = 0; e < M; ++e) y[g * M + e] += sum[e];
            }
        }

        // f with the frames of `level` for its components and dimensions.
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

        bool on_device(const AffineSpaces &s, const int level) {
            return s.levels[level].of_node->mem_space() == smesh::MEMORY_SPACE_DEVICE;
        }

    }  // namespace

    std::shared_ptr<AffineSpaces> create_affine_spaces(const int                     components,
                                                       const int                     dim,
                                                       const SharedBuffer<geom_t *> &points,
                                                       const SharedBuffer<mask_t>   &held,
                                                       const SharedBuffer<count_t>  &rowptr,
                                                       const SharedBuffer<idx_t>    &colidx,
                                                       const AMGOptions             &options) {
        SFEM_TRACE_SCOPE("create_affine_spaces");
        if (options.group_groups < 2 || options.coarsest_dofs < 1) SFEM_ERROR("create_affine_spaces: options not resolved\n");
        auto ret        = std::make_shared<AffineSpaces>();
        ret->components = components;
        ret->dim        = dim;
        ret->points     = points;
        ret->held       = held;

        const ptrdiff_t n     = ptrdiff_t(rowptr->size()) - 1;
        double          lo[3] = {0, 0, 0}, side = 0;
        for (int d = 0; d < dim; ++d) {
            const geom_t *const x     = points->data()[d];
            geom_t              least = n > 0 ? x[0] : 0, most = least;
#pragma omp parallel for schedule(static) reduction(min : least) reduction(max : most)
            for (ptrdiff_t i = 0; i < n; ++i) {
                least = std::min(least, x[i]);
                most  = std::max(most, x[i]);
            }
            lo[d] = least;
            side  = std::max(side, double(most) - double(least));
        }
        const double unit = side > 0 ? side / double((1 << 24) - 1) : 1;

        Nodes nodes;
        nodes.n      = n;
        nodes.dim    = dim;
        nodes.rowptr = rowptr->data();
        nodes.colidx = colidx->data();
        nodes.sum.resize(n * dim);
        nodes.weight.resize(n);
#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n; ++i) {
            for (int d = 0; d < dim; ++d) nodes.sum[i * dim + d] = int64_t((double(points->data()[d][i]) - lo[d]) / unit);
            nodes.weight[i] = 0;
            for (int c = 0; c < components; ++c) nodes.weight[i] |= !mask_get(i * components + c, held->data());
        }

        const int           functions = ret->functions();
        std::vector<idx_t>  of;
        std::vector<double> spread;
        ptrdiff_t           before = n;
        while (int(ret->levels.size()) + 2 <= options.max_levels) {
            const bool      first = ret->levels.empty();
            const ptrdiff_t count = group(nodes, first ? options.group_nodes : options.group_groups, first ? SMALLEST : 1, of);
            if (count == 0 || count >= before) break;
            ret->levels.push_back(describe(nodes, of, count, lo, unit, spread));
            if (count * functions <= options.coarsest_dofs) break;
            const auto &made = ret->levels.back();
            Sums        sums(nodes, of, count);
            // A body that is one group by now has nothing coarser: the inverse of its diagonal block solves it.
#pragma omp parallel for schedule(static)
            for (ptrdiff_t g = 0; g < count; ++g) {
                if (made.row_ptr->data()[g + 1] - made.row_ptr->data()[g] == 1) sums.weight[g] = 0;
            }
            nodes.n = before = count;
            nodes.rowptr     = made.row_ptr->data();
            nodes.colidx     = made.col_idx->data();
            nodes.sum        = std::move(sums.sum);
            nodes.weight     = std::move(sums.weight);
            nodes.spread     = std::move(spread);
        }
        return ret;
    }

    std::shared_ptr<AffineSpaces> to_space(const std::shared_ptr<AffineSpaces> &spaces, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            auto ret    = std::make_shared<AffineSpaces>(*spaces);
            ret->points = smesh::to_device(spaces->points);
            ret->held   = smesh::to_device(spaces->held);
            ret->corners = to_space(spaces->corners, es);
            for (auto &level : ret->levels) {
                level.of_node = smesh::to_device(level.of_node);
                level.first   = smesh::to_device(level.first);
                level.nodes   = smesh::to_device(level.nodes);
                level.frame   = smesh::to_device(level.frame);
                level.row_ptr = smesh::to_device(level.row_ptr);
                level.col_idx = smesh::to_device(level.col_idx);
            }
            return ret;
        }
#endif
        return spaces;
    }

    std::shared_ptr<Operator<real_t>> prolongation_op(const std::shared_ptr<AffineSpaces> &spaces, const int level) {
#ifdef SFEM_ENABLE_CUDA
        if (on_device(*spaces, level)) return d_prolongation_op(spaces, level);
#endif
        const auto     &groups = spaces->levels[level];
        const int       to     = level == 0 ? spaces->components : spaces->functions();
        const ptrdiff_t rows = ptrdiff_t(groups.of_node->size()) * to, cols = groups.count() * spaces->functions();
        return make_team_lambda_op<real_t>(rows, cols, false, [=](const Team &team, const real_t *const x, real_t *const y) {
            with_frames(*spaces, level, [&](const auto &s) { prolongate(s, level == 0, team.begin / to, team.end / to, x, y); });
        });
    }

    std::shared_ptr<Operator<real_t>> restriction_op(const std::shared_ptr<AffineSpaces> &spaces, const int level) {
#ifdef SFEM_ENABLE_CUDA
        if (on_device(*spaces, level)) return d_restriction_op(spaces, level);
#endif
        const auto     &groups = spaces->levels[level];
        const int       M      = spaces->functions();
        const ptrdiff_t rows   = groups.count() * M,
                        cols   = ptrdiff_t(groups.of_node->size()) * (level == 0 ? spaces->components : M);
        return make_team_lambda_op<real_t>(rows, cols, false, [=](const Team &team, const real_t *const x, real_t *const y) {
            with_frames(*spaces, level, [&](const auto &s) { restrict_to(s, level == 0, team.begin / M, team.end / M, x, y); });
        });
    }

    std::shared_ptr<AMGMatrix> galerkin(const AffineSpaces &spaces, const int level, const AMGMatrix &A) {
#ifdef SFEM_ENABLE_CUDA
        if (on_device(spaces, level)) return d_galerkin(spaces, level, A);
#endif
        SFEM_TRACE_SCOPE("amg::affine_galerkin");
        const auto     &groups = spaces.levels[level];
        const int       M      = spaces.functions();
        const ptrdiff_t count  = groups.count();
        auto            values = create_fresh_buffer<float>(ptrdiff_t(groups.col_idx->size()) * M * M);
        with_frames(spaces, level, [&](const auto &s) { galerkin(s, count, level == 0, A, values->data()); });
        return h_bsr_spmv<count_t, idx_t, float, real_t>(count, count, M, M, groups.row_ptr, groups.col_idx, values, real_t(1));
    }

    NearNullSpace rigid_modes(const AffineSpaces &spaces) {
        const auto     &groups = spaces.levels.back();
        const auto      frame  = copy_to_host(groups.frame);
        const ptrdiff_t count  = groups.count();
        const int       C = spaces.components, F = spaces.dim + 1, M = spaces.functions();
        NearNullSpace   ret;
        ret.modes  = C == 1 ? 1 : (C == 2 ? 3 : 6);
        ret.stored = create_host_buffer<real_t>(count * M * ret.modes);
        // About the mean of the centres.
        double centre[3] = {0, 0, 0};
        for (ptrdiff_t g = 0; g < count; ++g) {
            for (int d = 0; d < 3; ++d) centre[d] += double(frame->data()[4 * g + d]) / double(count);
        }
        for (ptrdiff_t g = 0; g < count; ++g) {
            const real_t *const f = &frame->data()[4 * g];
            real_t *const       v = &ret.stored->data()[g * M * ret.modes];
            for (int c = 0; c < C; ++c) v[c * F * ret.modes + c] = 1;
            // The rotations of the plane (a, b), as Modes has them.
            for (int r = 0; r < ret.modes - C; ++r) {
                const int a = r, b = (r + 1) % C, m = C + r;
                v[(a * F) * ret.modes + m]         = -real_t(double(f[b]) - centre[b]);
                v[(a * F + 1 + b) * ret.modes + m] = -1 / f[3];
                v[(b * F) * ret.modes + m]         = real_t(double(f[a]) - centre[a]);
                v[(b * F + 1 + a) * ret.modes + m] = 1 / f[3];
            }
        }
        return ret;
    }

}  // namespace sfem
