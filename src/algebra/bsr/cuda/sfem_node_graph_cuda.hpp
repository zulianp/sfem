#ifndef SFEM_NODE_GRAPH_CUDA_HPP
#define SFEM_NODE_GRAPH_CUDA_HPP

#include <memory>
#include <vector>

#include "sfem_aliases.hpp"

namespace sfem {

    /// Elements of one type on the device, elements[node of the element][element].
    struct ElementGroup {
        int                 nodes_per_element;
        ptrdiff_t           n_elements;
        const idx_t *const *elements;
    };

    /// The graph that couples every two nodes of an element, built on the device, the columns of a row
    /// ascending. Null where a node has too many neighbours for the device's shared memory.
    std::shared_ptr<CRSGraph> d_node_graph(const ptrdiff_t n_nodes, const std::vector<ElementGroup> &groups, void *const stream);

}  // namespace sfem

#endif  // SFEM_NODE_GRAPH_CUDA_HPP
