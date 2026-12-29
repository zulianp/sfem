#ifndef SFEM_JOINED_NODES_CUDA_HPP
#define SFEM_JOINED_NODES_CUDA_HPP

#include <vector>

#include "sfem_joined_nodes.hpp"

namespace sfem {

    /// Those of sfem_joined_nodes.hpp for arrays on the device; the pairs are copied to the host, in any order.
    std::vector<StrongPair> d_strong_pairs(const AMGMatrix &A, const float *const inverse_diagonal);
    void                    d_joined_inverses(const AMGMatrix &A, JoinedNodes &joined);
    void d_hold_joined(JoinedNodes &joined, const HeldNormals *const normals, const float *const inverse_diagonal);
    /// y += `beside` x, on `stream` (a cudaStream_t)
    void d_add_joined(const JoinedNodes &joined, const real_t *const x, real_t *const y, void *const stream);

}  // namespace sfem

#endif  // SFEM_JOINED_NODES_CUDA_HPP
