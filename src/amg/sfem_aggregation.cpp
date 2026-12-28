#include "sfem_aggregation.hpp"

#include "sfem_fresh_buffer.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>


namespace sfem {

    namespace {

        // A node's state: in the set, out of it, or undecided with its priority in between.
        using State             = int64_t;
        constexpr State IN_SET  = 0;
        constexpr State OUT     = std::numeric_limits<State>::max();
        constexpr int   ID_BITS = 32;

        inline uint64_t mix(uint64_t x) {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            return x * 0x2545F4914F6CDD1Dull;
        }

        // Drawn again in every round, the node's number telling equal draws apart.
        inline State priority(const int round, const idx_t node) {
            const uint64_t draw = mix(mix(uint64_t(round) + 1) ^ mix(uint64_t(node) + 1)) >> (ID_BITS + 1);
            return State((draw << ID_BITS) | (uint64_t(node) + 1));
        }

        // The entries of `list` that `keep` keeps, in their order; returns their number.
        template <class Keep>
        ptrdiff_t compact(const ptrdiff_t n, idx_t *const list, idx_t *const scratch, count_t *const offset, Keep &&keep) {
            constexpr ptrdiff_t chunk    = 4096;
            const ptrdiff_t     n_chunks = (n + chunk - 1) / chunk;
#pragma omp parallel for schedule(static)
            for (ptrdiff_t c = 0; c < n_chunks; ++c) {
                const ptrdiff_t end  = std::min(n, (c + 1) * chunk);
                idx_t          *to   = &scratch[c * chunk];
                count_t         kept = 0;
                for (ptrdiff_t k = c * chunk; k < end; ++k) {
                    if (keep(list[k])) to[kept++] = list[k];
                }
                offset[c] = kept;
            }
            ptrdiff_t total = 0;
            for (ptrdiff_t c = 0; c < n_chunks; ++c) {
                const count_t kept = offset[c];
                offset[c]          = total;
                total += kept;
            }
#pragma omp parallel for schedule(static)
            for (ptrdiff_t c = 0; c < n_chunks; ++c) {
                const ptrdiff_t kept = (c + 1 < n_chunks ? offset[c + 1] : total) - offset[c];
                std::copy(&scratch[c * chunk], &scratch[c * chunk] + kept, &list[offset[c]]);
            }
            return total;
        }

        // A maximal set of active nodes no two of which are neighbours or have a neighbour in common, in
        // the graph of the active nodes. state: IN_SET or OUT for every node on return.
        void independent_set(const ptrdiff_t      n_nodes,
                             const count_t *const rowptr,
                             const idx_t *const   colidx,
                             const uint8_t *const active,
                             State *const         state) {
            auto         closest_ = create_host_buffer<State>(n_nodes);
            auto         lists    = create_host_buffer<idx_t>(3 * n_nodes);
            auto         offset   = create_host_buffer<count_t>(n_nodes / 4096 + 2);
            State *const closest  = closest_->data();  // the smallest state among a node and its neighbours
            idx_t *const undecided = lists->data();
            idx_t *const open      = undecided + n_nodes;  // nodes without a member of the set in reach
            idx_t *const scratch   = open + n_nodes;

#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n_nodes; ++i) {
                state[i]     = OUT;
                closest[i]   = OUT;
                undecided[i] = i;
            }
            ptrdiff_t n_undecided = compact(n_nodes, undecided, scratch, offset->data(), [=](const idx_t i) { return active[i]; });
            ptrdiff_t n_open      = n_undecided;
            std::copy(undecided, undecided + n_undecided, open);

            for (int round = 0; n_undecided > 0; ++round) {
#pragma omp parallel
                {
#pragma omp for schedule(static)
                    for (ptrdiff_t k = 0; k < n_undecided; ++k) state[undecided[k]] = priority(round, undecided[k]);

#pragma omp for schedule(static)
                    for (ptrdiff_t k = 0; k < n_open; ++k) {
                        const idx_t i        = open[k];
                        State       smallest = state[i];
                        for (count_t e = rowptr[i]; e < rowptr[i + 1]; ++e) {
                            if (active[colidx[e]]) smallest = std::min(smallest, state[colidx[e]]);
                        }
                        closest[i] = smallest == IN_SET ? OUT : smallest;
                    }

#pragma omp for schedule(static)
                    for (ptrdiff_t k = 0; k < n_undecided; ++k) {
                        const idx_t i     = undecided[k];
                        bool        out   = closest[i] == OUT;
                        bool        first = closest[i] == state[i];
                        for (count_t e = rowptr[i]; e < rowptr[i + 1] && !out; ++e) {
                            if (!active[colidx[e]]) continue;
                            const State c = closest[colidx[e]];
                            out           = c == OUT;
                            first &= c == state[i];
                        }
                        if (out) {
                            state[i] = OUT;
                        } else if (first) {
                            state[i] = IN_SET;
                        }
                    }
                }
                n_undecided = compact(n_undecided, undecided, scratch, offset->data(), [=](const idx_t i) {
                    return state[i] != OUT && state[i] != IN_SET;
                });
                n_open = compact(n_open, open, scratch, offset->data(), [=](const idx_t i) { return closest[i] != OUT; });
            }
        }

    }  // namespace

    StrongGraph strong_graph(const ptrdiff_t      n_nodes,
                             const count_t *const rowptr,
                             const idx_t *const   colidx,
                             const float *const   coupling,
                             const float          threshold) {
        SFEM_TRACE_SCOPE("amg::strong_graph");
        auto           largest_ = create_fresh_buffer<float>(n_nodes);
        auto           rows     = create_fresh_buffer<count_t>(n_nodes + 1);
        float *const   largest  = largest_->data();
        count_t *const row      = rows->data();

#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            float m = 0;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                if (colidx[k] != i) m = std::max(m, coupling[k]);
            }
            largest[i] = m;
        }

        const auto strong = [=](const ptrdiff_t i, const count_t k) {
            const idx_t j = colidx[k];
            return j != i && coupling[k] > 0 && coupling[k] >= threshold * std::min(largest[i], largest[j]);
        };

#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            count_t n = 0;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) n += strong(i, k);
            row[i + 1] = n;
        }
        for (ptrdiff_t i = 0; i < n_nodes; ++i) row[i + 1] += row[i];

        StrongGraph graph{rows, create_fresh_buffer<idx_t>(row[n_nodes]), create_fresh_buffer<float>(row[n_nodes])};
        idx_t *const col = graph.colidx->data();
        float *const c   = graph.coupling->data();
#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            count_t to = row[i];
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                if (!strong(i, k)) continue;
                col[to] = colidx[k];
                c[to++] = coupling[k];
            }
        }
        return graph;
    }

    Aggregates aggregate(const ptrdiff_t n_nodes, const StrongGraph &graph) {
        SFEM_TRACE_SCOPE("amg::aggregate");
        const count_t *const rowptr   = graph.rowptr->data();
        const idx_t *const   colidx   = graph.colidx->data();
        const float *const   coupling = graph.coupling->data();

        // root[i]: the root of i's aggregate, by its node number.
        auto           root_   = create_host_buffer<idx_t>(n_nodes);
        auto           joined_ = create_host_buffer<idx_t>(n_nodes);
        auto           active_ = create_host_buffer<uint8_t>(n_nodes);
        auto           state_  = create_host_buffer<State>(n_nodes);
        idx_t *const   root    = root_->data();
        idx_t *const   joined  = joined_->data();
        uint8_t *const active  = active_->data();
        State *const   state   = state_->data();

#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            root[i]   = SFEM_IDX_INVALID;
            active[i] = rowptr[i + 1] > rowptr[i];
        }

        // Around the first set every node, around the second the nodes left over by the first.
        for (int pass = 0; pass < 2; ++pass) {
            independent_set(n_nodes, rowptr, colidx, active, state);
            const auto accepted = [=](const ptrdiff_t i) {
                if (state[i] != IN_SET) return false;
                int size = 1;
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) size += active[colidx[k]];
                return pass == 0 || size >= 3;
            };
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n_nodes; ++i) joined[i] = active[i] && accepted(i) ? idx_t(i) : SFEM_IDX_INVALID;
            // At most one neighbour is a root: two of them would share this node.
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n_nodes; ++i) {
                if (!active[i]) continue;
                idx_t r = joined[i];
                for (count_t k = rowptr[i]; k < rowptr[i + 1] && r == SFEM_IDX_INVALID; ++k) {
                    const idx_t j = colidx[k];
                    if (active[j] && joined[j] == j) r = j;
                }
                root[i] = r;
            }
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n_nodes; ++i) active[i] = active[i] && root[i] == SFEM_IDX_INVALID;
        }

        // The rest: the neighbouring aggregate with the largest sum of couplings, of equal ones the first.
#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            joined[i] = root[i];
            if (!active[i]) continue;
            float best = -1;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                const idx_t r = root[colidx[k]];
                if (r == SFEM_IDX_INVALID) continue;
                float sum = 0;
                for (count_t l = rowptr[i]; l < rowptr[i + 1]; ++l) sum += root[colidx[l]] == r ? coupling[l] : 0;
                if (sum > best || (sum == best && r < joined[i])) {
                    best      = sum;
                    joined[i] = r;
                }
            }
        }

        // The roots' numbers, in their order.
        Aggregates ret;
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            root[i] = joined[i] == i ? idx_t(ret.count++) : SFEM_IDX_INVALID;
        }
        ret.of_node     = create_host_buffer<idx_t>(n_nodes);
        idx_t *const of = ret.of_node->data();
#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n_nodes; ++i) of[i] = joined[i] == SFEM_IDX_INVALID ? SFEM_IDX_INVALID : root[joined[i]];
        return ret;
    }

}  // namespace sfem
