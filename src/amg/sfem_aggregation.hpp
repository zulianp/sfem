#ifndef SFEM_AGGREGATION_HPP
#define SFEM_AGGREGATION_HPP

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

namespace sfem {

    /// Disjoint groups of the nodes of a graph, numbered in the order of their roots.
    struct Aggregates {
        SharedBuffer<idx_t> of_node;  // the node's aggregate, SFEM_IDX_INVALID for a node in none
        ptrdiff_t           count{0};
    };

    /// The entries of a graph that couple strongly: (i, j) with coupling[k] at least `threshold` times
    /// the smaller of the largest couplings of i and of j. Symmetric where the couplings are. The
    /// diagonal, and entries of coupling zero, are no connection.
    struct StrongGraph {
        SharedBuffer<count_t> rowptr;
        SharedBuffer<idx_t>   colidx;
        SharedBuffer<float>   coupling;
    };

    StrongGraph strong_graph(const ptrdiff_t      n_nodes,
                             const count_t *const rowptr,
                             const idx_t *const   colidx,
                             const float *const   coupling,
                             const float          threshold);

    /// Aggregates of a node and its neighbours, around roots at distance three or more from each other:
    /// a maximal independent set of the graph's square, found in parallel, the same for any number of
    /// threads (Kelley and Rajamanickam, Parallel, portable algorithms for distance-2 maximal
    /// independent set and graph coarsening, 2022, Algorithms 1 and 3). The nodes left over form
    /// aggregates of their own where they are three or more, and otherwise join the neighbouring
    /// aggregate they couple with most. A node without a connection is in none.
    Aggregates aggregate(const ptrdiff_t n_nodes, const StrongGraph &graph);

}  // namespace sfem

#endif  // SFEM_AGGREGATION_HPP
