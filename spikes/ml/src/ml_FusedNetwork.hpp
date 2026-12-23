#ifndef SFEM_ML_FUSED_NETWORK_HPP
#define SFEM_ML_FUSED_NETWORK_HPP

#include <memory>

#include "ml_Network.hpp"

#include "cuda/ml_fused_kernels.hpp"

namespace sfem {
    namespace ml {

        /// The network for inference on one CUDA device, one mesh: a few launches an iteration in place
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

            /// Starts a run from a copy of `history`, over the free dofs as they stand.
            void begin(const PackedMeshes &meshes, const History &history, const FusedLimits &limits);

            /// Takes in SFEM's gradient (float64 or float32). `handle`: FusedLoop's, while it records.
            void judge(const torch::Tensor &gradient, FusedJudged judged, unsigned long long handle = 0);

            /// One iteration: adds the network's update to `iterate`, SFEM's vector.
            void step(const torch::Tensor &iterate);

            /// Iterations until the state says stop, in one launch; `iteration` as FusedLoop's. False where it cannot
            /// be recorded.
            bool loop(const std::function<bool(unsigned long long)> &iteration) { return loop_.launch(run_.state, iteration); }

            int recorded_loops() const { return loop_.launches(); }

            /// The state after everything launched so far, for which it waits.
            const FusedState &wait() const;
            /// The residual's norm after each of its iterations, and before the first.
            const double *norms() const { return run_.norms; }

            /// What the run remembers, to be taken over when it is accepted (`history` is then the next run's).
            History &history() { return history_; }

        private:
            FusedNetwork() = default;

            FusedNetworkData           data_;
            FusedRun                   run_;
            FusedLimits                limits_;
            FusedLoop                  loop_;
            History                    history_;
            std::vector<torch::Tensor> owned_;  ///< what data_ and run_ point to
            torch::Tensor              norms_;
        };

    }  // namespace ml
}  // namespace sfem

#endif  // SFEM_ML_FUSED_NETWORK_HPP
