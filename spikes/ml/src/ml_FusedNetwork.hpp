#ifndef SFEM_ML_FUSED_NETWORK_HPP
#define SFEM_ML_FUSED_NETWORK_HPP

#include <memory>

#include "ml_Network.hpp"

#include "cuda/ml_fused_kernels.hpp"

namespace sfem {
    namespace ml {

        /// The network for inference on one CUDA device, one mesh: four launches an iteration in place
        /// of LibTorch's one per operation (cuda/ml_fused_kernels.hpp). Its products are in half
        /// precision. Network is what it is a copy of, and what it is tested against.
        class FusedNetwork {
        public:
            /// Null where it does not apply: another width or depth, several meshes, a network or a
            /// gradient (`sfem_device`) elsewhere than on CUDA, a GPU other than sm_90, a build without CUDA.
            /// Copies the weights.
            static std::shared_ptr<FusedNetwork> create(const Network       &network,
                                                        const PackedMeshes  &meshes,
                                                        const torch::Device &sfem_device);

            /// A gradient as the network reads it, and its norms over the free dofs.
            struct Residual {
                torch::Tensor gradient;  ///< [n_nodes, 3], float32
                double        norm{0};
                double        rms{0};
            };

            /// Of SFEM's gradient, float64 or float32. Waits for the device.
            Residual residual(const PackedMeshes &meshes, const torch::Tensor &gradient);

            /// One iteration: adds the update to `iterate`, SFEM's vector, and returns what the next one
            /// remembers. Does not wait. `history` is left as it is.
            History step(const PackedMeshes &meshes, const Residual &residual, const History &history, const torch::Tensor &iterate);

        private:
            FusedNetwork() = default;

            FusedNetworkData           data_;
            std::vector<torch::Tensor> owned_;    ///< what data_ points to
            torch::Tensor              partial_;  ///< pinned
        };

    }  // namespace ml
}  // namespace sfem

#endif  // SFEM_ML_FUSED_NETWORK_HPP
