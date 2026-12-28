#include "sfem_node_graph_cuda.hpp"

#include <climits>

#include "sfem_sparse_pattern_cuda.cuh"

namespace sfem {

    namespace {

        // The nodes of each element one after the other, and the element of each.
        __global__ void element_nodes_kernel(const ptrdiff_t           n_elements,
                                             const int                 nodes_per_element,
                                             const idx_t *const *const elements,
                                             const idx_t               first_element,
                                             const count_t             first_entry,
                                             count_t *const            begin,
                                             idx_t *const              nodes,
                                             idx_t *const              element) {
            SFEM_THREAD_ITEM(i, n_elements * nodes_per_element);
            const ptrdiff_t e = i / nodes_per_element;
            const int       a = int(i % nodes_per_element);
            nodes[i]          = elements[a][e];
            element[i]        = first_element + idx_t(e);
            if (a == 0) begin[e] = first_entry + count_t(i);
        }

        __global__ void set_kernel(count_t *const at, const count_t value) {
            if (threadIdx.x == 0) *at = value;
        }

    }  // namespace

    std::shared_ptr<CRSGraph> d_node_graph(const ptrdiff_t n_nodes, const std::vector<ElementGroup> &groups, void *const stream) {
        SFEM_TRACE_SCOPE("d_node_graph");
        ptrdiff_t n_elements = 0, entries = 0;
        for (const auto &g : groups) {
            n_elements += g.n_elements;
            entries += g.n_elements * g.nodes_per_element;
        }
        if (entries > INT_MAX) return nullptr;

        const auto         work  = DeviceWork::create(stream);
        const cudaStream_t s     = work->stream();
        const auto         begin = work->buffer<count_t>(n_elements + 1);
        const auto         nodes = work->buffer<idx_t>(entries);

        // The elements of each node.
        const auto node_begin = work->buffer<count_t>(n_nodes + 1);
        const auto of_node    = work->buffer<idx_t>(entries);
        {
            const auto element = work->buffer<idx_t>(entries);
            ptrdiff_t  e = 0, k = 0;
            for (const auto &g : groups) {
                SFEM_LAUNCH_ITEMS(element_nodes_kernel,
                                  g.n_elements * g.nodes_per_element,
                                  s,
                                  g.n_elements,
                                  g.nodes_per_element,
                                  g.elements,
                                  idx_t(e),
                                  count_t(k),
                                  &begin->data()[e],
                                  &nodes->data()[k],
                                  &element->data()[k]);
                e += g.n_elements;
                k += g.n_elements * g.nodes_per_element;
            }
            set_kernel<<<1, 1, 0, s>>>(&begin->data()[n_elements], count_t(entries));
            SFEM_CHECK_LAUNCH(s);

            const auto sorted = work->buffer<idx_t>(entries);
            d_sort_pairs(work, entries, n_nodes - 1, nodes->data(), sorted->data(), element->data(), of_node->data());
            d_first_of(work, n_nodes, entries, sorted->data(), node_begin->data());
        }

        // Node to element times element to node.
        SharedBuffer<count_t> rowptr;
        SharedBuffer<idx_t>   colidx;
        if (!d_product_pattern(work,
                               n_nodes,
                               {node_begin->data(), of_node->data()},
                               {begin->data(), nodes->data()},
                               Keep::RESULT,
                               rowptr,
                               colidx)) {
            return nullptr;
        }
        SFEM_CUDA_CHECK(cudaStreamSynchronize(s));
        return std::make_shared<CRSGraph>(rowptr, colidx);
    }

}  // namespace sfem
