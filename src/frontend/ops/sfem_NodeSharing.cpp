#include "sfem_NodeSharing.hpp"

#include "element_share.hpp"

#include <algorithm>

namespace sfem {

    // A few of the elements' nodes: a reordering of the block, in place, changes them.
    size_t NodeSharing::sample(const ElementRange &range) const {
        constexpr ptrdiff_t N     = 16;
        const idx_t *const  first = block_->elements()->data()[0];
        const ptrdiff_t     n     = range.end - range.begin;
        size_t              ret   = 0;
        for (ptrdiff_t i = 0; i < std::min(N, n); ++i) ret = ret * 1000003u + size_t(first[range.begin + n * i / N]);
        return ret;
    }

    NodeSharing::View NodeSharing::of(const ElementRange &range, const ptrdiff_t nnodes) {
        int  threads = 1;
        bool inside  = false;
#ifdef _OPENMP
        inside  = omp_in_parallel();
        threads = inside ? omp_get_num_threads() : omp_get_max_threads();
#endif
        if (threads == 1 || range.begin >= range.end) return {};

        const auto   same    = [&](const Marks &m) {
            return m.range.begin == range.begin && m.range.end == range.end && m.nnodes == nnodes && m.threads == threads;
        };
        auto         it      = std::find_if(marks_.begin(), marks_.end(), same);
        if (inside) return it == marks_.end() ? View{} : View{threads, it->shared->data()};

        const size_t current = sample(range);
        if (it != marks_.end()) {
            if (it->sample == current) return {threads, it->shared->data()};
            marks_.erase(it);
        }

        SFEM_TRACE_SCOPE("NodeSharing::mark");
        auto           shared   = create_host_buffer<uint8_t>(nnodes);
        auto           toucher  = create_host_buffer<int>(nnodes);
        uint8_t *const mark     = shared->data();
        int *const     last     = toucher->data();
        idx_t **const  elements = block_->elements()->data();
        const int      nxe      = block_->n_nodes_per_element();
        int            split    = threads;
#pragma omp parallel num_threads(threads)
        {
            int t = 0;
#ifdef _OPENMP
            t = omp_get_thread_num();
#pragma omp single
            split = omp_get_num_threads();
#endif
            // One of the threads that touch a node leaves its number there, and the others see it is not theirs.
            const codegen::ElementShare share(range.begin, range.end);
            for (int k = 0; k < nxe; ++k) {
                for (ptrdiff_t e = share.begin; e < share.end; ++e) {
#pragma omp atomic write
                    last[elements[k][e]] = t;
                }
            }
#pragma omp barrier
            for (int k = 0; k < nxe; ++k) {
                for (ptrdiff_t e = share.begin; e < share.end; ++e) {
                    const idx_t node = elements[k][e];
                    if (last[node] != t) {
#pragma omp atomic write
                        mark[node] = 1;
                    }
                }
            }
        }
        if (split != threads) return {};  // The runtime gave fewer threads: not the split that was asked for.
        marks_.push_back({range, nnodes, threads, current, shared});
        return {threads, mark};
    }

}  // namespace sfem
