#include "sfem_aggregation_cuda.hpp"

#include "sfem_independent_set.hpp"
#include "sfem_sparse_pattern_cuda.cuh"

#include <utility>

namespace sfem {

    namespace {

        // ---------------------------------------------------------------------- the strong connections

        __global__ void trace_scale_kernel(const ptrdiff_t      n,
                                           const int            bs,
                                           const count_t *const rowptr,
                                           const idx_t *const   colidx,
                                           const float *const   values,
                                           float *const         scale) {
            SFEM_THREAD_ITEM(i, n);
            const count_t k     = d_diagonal_entry(i, rowptr, colidx);
            float         trace = 0;
            if (k >= 0) {
                for (int d = 0; d < bs; ++d) trace += values[(ptrdiff_t(k) * bs + d) * bs + d];
            }
            scale[i] = trace > 0 ? 1 / sqrtf(trace) : 0;
        }

        struct Couplings {
            const count_t *rowptr;
            const idx_t   *colidx;
            const float   *values;
            const float   *scale;
            int            bs;
            ptrdiff_t      n;

            __device__ float operator()(const ptrdiff_t i, const count_t k) const {
                if (colidx[k] >= n) return 0;  // another rank's node is in no aggregate here
                const float *const block = &values[ptrdiff_t(k) * bs * bs];
                float              trace = 0;
                for (int d = 0; d < bs; ++d) trace += block[d * bs + d];
                return fmaxf(0.f, -trace) * (scale[i] * scale[colidx[k]]);
            }
        };

        __global__ void largest_coupling_kernel(const ptrdiff_t n, const Couplings c, float *const largest) {
            SFEM_THREAD_ITEM(i, n);
            float m = 0;
            for (count_t k = c.rowptr[i]; k < c.rowptr[i + 1]; ++k) {
                if (c.colidx[k] != i) m = fmaxf(m, c(i, k));
            }
            largest[i] = m;
        }

        // Counts the strong connections of a node, or writes them.
        template <bool WRITE>
        __global__ void strong_kernel(const ptrdiff_t      n,
                                      const Couplings      c,
                                      const float *const   largest,
                                      const float          threshold,
                                      count_t *const       counts,
                                      const count_t *const row,
                                      idx_t *const         col,
                                      float *const         coupling) {
            SFEM_THREAD_ITEM(i, n);
            count_t to = WRITE ? row[i] : 0;
            for (count_t k = c.rowptr[i]; k < c.rowptr[i + 1]; ++k) {
                const idx_t j = c.colidx[k];
                if (j == i) continue;
                const float value = c(i, k);
                if (!(value > 0 && value >= threshold * fminf(largest[i], largest[j]))) continue;
                if constexpr (WRITE) {
                    col[to]      = j;
                    coupling[to] = value;
                }
                ++to;
            }
            if constexpr (!WRITE) counts[i] = to;
        }

        // ---------------------------------------------------------------------- the independent set

        struct Active {
            const uint8_t        *active;
            SFEM_HOST_DEVICE bool operator()(const idx_t i) const { return active[i]; }
        };

        struct Undecided {
            const SetState       *state;
            SFEM_HOST_DEVICE bool operator()(const idx_t i) const {
                return state[i] != SET_STATE_OUT && state[i] != SET_STATE_IN;
            }
        };

        struct Open {
            const SetState       *closest;
            SFEM_HOST_DEVICE bool operator()(const idx_t i) const { return closest[i] != SET_STATE_OUT; }
        };

        // A list of nodes that shrinks, in its order.
        class NodeList {
        public:
            NodeList(const std::shared_ptr<DeviceWork> &work, const ptrdiff_t n)
                : work_(work), nodes_(work->buffer<idx_t>(n)), next_(work->buffer<idx_t>(n)), kept_(work->buffer<int>(1)) {}

            idx_t    *nodes() const { return nodes_->data(); }
            ptrdiff_t size() const { return size_; }

            template <class Keep>
            void keep(const idx_t *const from, const ptrdiff_t n, const Keep &which) {
                size_ = 0;
                if (n > 0) {
                    idx_t *const to   = next_->data();
                    int *const   kept = kept_->data();
                    work_->run([&](void *const storage, size_t &bytes) {
                        return cub::DeviceSelect::If(storage, bytes, from, to, kept, (int)n, which, work_->stream());
                    });
                    size_ = work_->read(kept);
                }
                std::swap(nodes_, next_);
            }

            template <class Keep>
            void keep(const Keep &which) {
                keep(nodes_->data(), size_, which);
            }

        private:
            std::shared_ptr<DeviceWork> work_;
            SharedBuffer<idx_t>         nodes_, next_;
            SharedBuffer<int>           kept_;
            ptrdiff_t                   size_{0};
        };

        __global__ void start_kernel(const ptrdiff_t n, SetState *const state, SetState *const closest, idx_t *const all) {
            SFEM_THREAD_ITEM(i, n);
            state[i]   = SET_STATE_OUT;
            closest[i] = SET_STATE_OUT;
            all[i]     = idx_t(i);
        }

        __global__ void priority_kernel(const ptrdiff_t n, const idx_t *const undecided, const int round, SetState *const state) {
            SFEM_THREAD_ITEM(k, n);
            state[undecided[k]] = set_priority(round, undecided[k]);
        }

        __global__ void closest_kernel(const ptrdiff_t       n,
                                       const idx_t *const    open,
                                       const count_t *const  rowptr,
                                       const idx_t *const    colidx,
                                       const uint8_t *const  active,
                                       const SetState *const state,
                                       SetState *const       closest) {
            SFEM_THREAD_ITEM(k, n);
            const idx_t i        = open[k];
            SetState    smallest = state[i];
            for (count_t e = rowptr[i]; e < rowptr[i + 1]; ++e) {
                const idx_t j = colidx[e];
                if (active[j] && state[j] < smallest) smallest = state[j];
            }
            closest[i] = smallest == SET_STATE_IN ? SET_STATE_OUT : smallest;
        }

        __global__ void decide_kernel(const ptrdiff_t       n,
                                      const idx_t *const    undecided,
                                      const count_t *const  rowptr,
                                      const idx_t *const    colidx,
                                      const uint8_t *const  active,
                                      const SetState *const closest,
                                      SetState *const       state) {
            SFEM_THREAD_ITEM(k, n);
            const idx_t    i     = undecided[k];
            const SetState mine  = state[i];
            bool           out   = closest[i] == SET_STATE_OUT;
            bool           first = closest[i] == mine;
            for (count_t e = rowptr[i]; e < rowptr[i + 1] && !out; ++e) {
                const idx_t j = colidx[e];
                if (!active[j]) continue;
                const SetState c = closest[j];
                out              = c == SET_STATE_OUT;
                first            = first && c == mine;
            }
            if (out) {
                state[i] = SET_STATE_OUT;
            } else if (first) {
                state[i] = SET_STATE_IN;
            }
        }

        __global__ void leave_out_kernel(const ptrdiff_t n, const idx_t *const undecided, SetState *const state) {
            SFEM_THREAD_ITEM(k, n);
            state[undecided[k]] = SET_STATE_OUT;
        }

        // independent_set of the host, node by node.
        void independent_set(const std::shared_ptr<DeviceWork> &work,
                             const ptrdiff_t                    n,
                             const count_t *const               rowptr,
                             const idx_t *const                 colidx,
                             const uint8_t *const               active,
                             SetState *const                    state) {
            const cudaStream_t s        = work->stream();
            const auto         closest_ = work->buffer<SetState>(n);
            const auto         all      = work->buffer<idx_t>(n);
            SetState *const    closest  = closest_->data();
            SFEM_LAUNCH_ITEMS(start_kernel, n, s, n, state, closest, all->data());
            NodeList undecided(work, n), open(work, n);
            undecided.keep(all->data(), n, Active{active});
            open.keep(all->data(), n, Active{active});
            for (int round = 0; undecided.size() > 0; ++round) {
                const ptrdiff_t before = undecided.size();
                SFEM_LAUNCH_ITEMS(priority_kernel, undecided.size(), s, undecided.size(), undecided.nodes(), round, state);
                SFEM_LAUNCH_ITEMS(
                        closest_kernel, open.size(), s, open.size(), open.nodes(), rowptr, colidx, active, state, closest);
                SFEM_LAUNCH_ITEMS(decide_kernel,
                                  undecided.size(),
                                  s,
                                  undecided.size(),
                                  undecided.nodes(),
                                  rowptr,
                                  colidx,
                                  active,
                                  closest,
                                  state);
                undecided.keep(Undecided{state});
                if (undecided.size() == before) {  // as on the host
                    SFEM_LAUNCH_ITEMS(leave_out_kernel, before, s, before, undecided.nodes(), state);
                    return;
                }
                open.keep(Open{closest});
            }
        }

        // ---------------------------------------------------------------------- the aggregates

        __global__ void connected_kernel(const ptrdiff_t      n,
                                         const count_t *const rowptr,
                                         idx_t *const         root,
                                         uint8_t *const       active) {
            SFEM_THREAD_ITEM(i, n);
            root[i]   = SFEM_IDX_INVALID;
            active[i] = rowptr[i + 1] > rowptr[i];
        }

        __global__ void accept_kernel(const ptrdiff_t       n,
                                      const int             smallest,
                                      const count_t *const  rowptr,
                                      const idx_t *const    colidx,
                                      const uint8_t *const  active,
                                      const SetState *const state,
                                      idx_t *const          joined) {
            SFEM_THREAD_ITEM(i, n);
            joined[i] = SFEM_IDX_INVALID;
            if (!active[i] || state[i] != SET_STATE_IN) return;
            int size = 1;
            for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) size += active[colidx[k]];
            if (size >= smallest) joined[i] = idx_t(i);
        }

        __global__ void around_roots_kernel(const ptrdiff_t      n,
                                            const count_t *const rowptr,
                                            const idx_t *const   colidx,
                                            const uint8_t *const active,
                                            const idx_t *const   joined,
                                            idx_t *const         root) {
            SFEM_THREAD_ITEM(i, n);
            if (!active[i]) return;
            idx_t r = joined[i];
            for (count_t k = rowptr[i]; k < rowptr[i + 1] && r == SFEM_IDX_INVALID; ++k) {
                const idx_t j = colidx[k];
                if (active[j] && joined[j] == j) r = j;
            }
            root[i] = r;
        }

        __global__ void left_over_kernel(const ptrdiff_t n, const idx_t *const root, uint8_t *const active) {
            SFEM_THREAD_ITEM(i, n);
            active[i] = active[i] && root[i] == SFEM_IDX_INVALID;
        }

        __global__ void join_strongest_kernel(const ptrdiff_t      n,
                                              const count_t *const rowptr,
                                              const idx_t *const   colidx,
                                              const float *const   coupling,
                                              const uint8_t *const active,
                                              const idx_t *const   root,
                                              idx_t *const         joined,
                                              count_t *const       is_root) {
            SFEM_THREAD_ITEM(i, n);
            idx_t to = root[i];
            if (active[i]) {
                float best = -1;
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const idx_t r = root[colidx[k]];
                    if (r == SFEM_IDX_INVALID) continue;
                    float sum = 0;
                    for (count_t l = rowptr[i]; l < rowptr[i + 1]; ++l) sum += root[colidx[l]] == r ? coupling[l] : 0;
                    if (sum > best || (sum == best && r < to)) {
                        best = sum;
                        to   = r;
                    }
                }
            }
            joined[i]  = to;
            is_root[i] = to == idx_t(i);
        }

        // number[i]: the roots up to node i, itself included.
        __global__ void number_kernel(const ptrdiff_t      n,
                                      const idx_t *const   joined,
                                      const count_t *const number,
                                      idx_t *const         of) {
            SFEM_THREAD_ITEM(i, n);
            of[i] = joined[i] == SFEM_IDX_INVALID ? SFEM_IDX_INVALID : idx_t(number[joined[i]] - 1);
        }

    }  // namespace

    StrongGraph d_strong_graph(const std::shared_ptr<DeviceWork> &work, const AMGMatrix &A, const float threshold) {
        SFEM_TRACE_SCOPE("amg::d_strong_graph");
        const cudaStream_t s       = work->stream();
        const ptrdiff_t    n       = ptrdiff_t(A.row_ptr->size()) - 1;
        const int          bs      = A.block_size();
        const auto         scale   = work->buffer<float>(n);
        const auto         largest = work->buffer<float>(n);
        const auto         counts  = work->buffer<count_t>(n);
        const Couplings    c{A.row_ptr->data(), A.col_idx->data(), A.values->data(), scale->data(), bs, n};
        SFEM_LAUNCH_ITEMS(trace_scale_kernel, n, s, n, bs, c.rowptr, c.colidx, c.values, scale->data());
        SFEM_LAUNCH_ITEMS(largest_coupling_kernel, n, s, n, c, largest->data());
        SFEM_LAUNCH_ITEMS(
                strong_kernel<false>, n, s, n, c, largest->data(), threshold, counts->data(), nullptr, nullptr, nullptr);
        StrongGraph     graph;
        const ptrdiff_t nnz = d_row_pointers(work, n, counts->data(), graph.rowptr = work->buffer<count_t>(n + 1));
        graph.colidx        = work->buffer<idx_t>(nnz);
        graph.coupling      = work->buffer<float>(nnz);
        SFEM_LAUNCH_ITEMS(strong_kernel<true>,
                          n,
                          s,
                          n,
                          c,
                          largest->data(),
                          threshold,
                          nullptr,
                          graph.rowptr->data(),
                          graph.colidx->data(),
                          graph.coupling->data());
        return graph;
    }

    Aggregates d_aggregate(const std::shared_ptr<DeviceWork> &work, const StrongGraph &graph) {
        SFEM_TRACE_SCOPE("amg::d_aggregate");
        const cudaStream_t   s       = work->stream();
        const ptrdiff_t      n       = ptrdiff_t(graph.rowptr->size()) - 1;
        const count_t *const rowptr  = graph.rowptr->data();
        const idx_t *const   colidx  = graph.colidx->data();
        const auto           root_   = work->buffer<idx_t>(n);
        const auto           joined_ = work->buffer<idx_t>(n);
        const auto           active_ = work->buffer<uint8_t>(n);
        const auto           state_  = work->buffer<SetState>(n);
        idx_t *const         root    = root_->data();
        idx_t *const         joined  = joined_->data();
        uint8_t *const       active  = active_->data();
        SetState *const      state   = state_->data();

        SFEM_LAUNCH_ITEMS(connected_kernel, n, s, n, rowptr, root, active);
        for (int pass = 0; pass < 2; ++pass) {
            independent_set(work, n, rowptr, colidx, active, state);
            SFEM_LAUNCH_ITEMS(accept_kernel, n, s, n, pass == 0 ? 1 : 3, rowptr, colidx, active, state, joined);
            SFEM_LAUNCH_ITEMS(around_roots_kernel, n, s, n, rowptr, colidx, active, joined, root);
            SFEM_LAUNCH_ITEMS(left_over_kernel, n, s, n, root, active);
        }
        const auto is_root = work->buffer<count_t>(n);
        const auto number  = work->buffer<count_t>(n);
        SFEM_LAUNCH_ITEMS(
                join_strongest_kernel, n, s, n, rowptr, colidx, graph.coupling->data(), active, root, joined, is_root->data());
        Aggregates ret;
        if (n > 0) {
            work->run([&](void *const storage, size_t &bytes) {
                return cub::DeviceScan::InclusiveSum(storage, bytes, is_root->data(), number->data(), (int)n, s);
            });
            ret.count = work->read(&number->data()[n - 1]);
        }
        ret.of_node = work->buffer<idx_t>(n);
        SFEM_LAUNCH_ITEMS(number_kernel, n, s, n, joined, number->data(), ret.of_node->data());
        return ret;
    }

}  // namespace sfem
