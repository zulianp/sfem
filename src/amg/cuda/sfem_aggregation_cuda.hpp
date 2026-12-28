#ifndef SFEM_AGGREGATION_CUDA_HPP
#define SFEM_AGGREGATION_CUDA_HPP

#include <memory>

#include "sfem_aggregation.hpp"
#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    class DeviceWork;

    /// strong_graph of the couplings -tr(A_ij) / sqrt(tr(A_ii) tr(A_jj)), entry by entry that of the host.
    /// A on the device, the graph in `work`.
    StrongGraph d_strong_graph(const std::shared_ptr<DeviceWork> &work, const AMGMatrix &A, const float threshold);

    /// aggregate on the device: the aggregates of the host, node by node. In `work`.
    Aggregates d_aggregate(const std::shared_ptr<DeviceWork> &work, const StrongGraph &graph);

}  // namespace sfem

#endif  // SFEM_AGGREGATION_CUDA_HPP
