#ifndef SFEM_ML_FUSED_KERNELS_HPP
#define SFEM_ML_FUSED_KERNELS_HPP

#include <cstdint>
#include <functional>

// The network of ml_Network.hpp (width 96, one graph block, one mesh) in fused CUDA kernels, after
// NeDO's nedo/nn/fused.py (Apache-2.0; see NOTICE). Matrix products run on the tensor cores in half
// precision and accumulate in single; everything else is in single precision. The tensor cores are
// addressed as only sm_90 (H100, H200, GH200) has them; elsewhere the network runs in LibTorch.
//
// No LibTorch and no SFEM here: ml_FusedNetwork owns the memory. All pointers are the device's unless
// said otherwise; everything is launched on the calling thread's default stream, SFEM's.

namespace sfem {
    namespace ml {

        /// `hidden` and `normed` have their nodes up to a multiple of this.
        constexpr int FUSED_PADDING = 256;

        // What the encoder's kernel and the graph block's copy into their shared memory. The half-precision
        // matrices, [in, out], are stored as [out / 8, in / 8, 8 out, 8 in]. The scales and shifts of the second
        // and the last normalisation are folded into the layers after them.
        struct alignas(16) EncodeWeights {
            uint16_t encoder1[16 * 96], encoder2[96 * 96];
            float    encoder1_bias[96], encoder2_bias[96], norm1_scale[96], norm1_shift[96];
        };
        struct alignas(16) UpdateWeights {
            uint16_t projection[96 * 96], mlp1[96 * 384], mlp2[384 * 96], direction1[96 * 96], direction2[96 * 8];
            float    projection_bias[96], mlp1_bias[384], mlp2_bias[96], direction1_bias[96], direction2_bias[8];
        };

        struct FusedNetworkData {
            int                  n_nodes{0};
            const int           *neighbours{nullptr};  ///< [k, n_nodes]: the first degree[i] entries of column i
            int                  zero_row{0};          ///< a row of `normed` that stays zero
            const int           *degree{nullptr};      ///< [n_nodes]
            const float         *free{nullptr};        ///< [n_nodes, 3]
            const EncodeWeights *encode{nullptr};
            const UpdateWeights *update{nullptr};
            const float         *scale1{nullptr}, *scale2{nullptr};  ///< [96, 96], [96, 3], both [in, out]
            const float         *scale1_bias{nullptr}, *scale2_bias{nullptr};
            float                eps{1e-5f};  ///< of the normalisations
            // Between the kernels.
            uint16_t           *hidden{nullptr}, *normed{nullptr};  ///< [n_nodes, padded, and a row, 96], in the kernels' order
            float              *direction{nullptr};                 ///< [n_nodes, 3]
            unsigned long long *pool{nullptr};                      ///< [96], fixed point: a sum in any order
        };

        /// Whether the current device can run them.
        bool fused_supported();

        /// Why a run stopped.
        enum class FusedStop : int { RUNNING, CONVERGED, MAX_IT, DIVERGED, NON_FINITE };

        struct FusedLimits {
            double atol{0}, rtol{0}, divergence_factor{0};
            int    max_it{0};
        };

        struct FusedState {
            int       iterations{0};
            FusedStop stop{FusedStop::RUNNING};
            float     rms{0};  ///< of the gradient over the free dofs
            double    norm{0}, reference{0}, tolerance{0};
        };

        /// What a run reads and writes: the history in place, the rest its own.
        struct FusedRun {
            float      *gradient{nullptr};                                ///< [n_nodes, 3], as the network reads it
            float      *last_gradient{nullptr}, *last_update{nullptr};    ///< [n_nodes, 3]
            float      *log_scale{nullptr}, *new_log_scale{nullptr};      ///< [3]
            double     *partial{nullptr};                                 ///< [2, fused_residual_parts]
            FusedState *state{nullptr};
            FusedState *host{nullptr};   ///< its copy, pinned
            double     *norms{nullptr};  ///< pinned: the norm after each iteration, and the first
        };

        /// What a gradient is of: the run's start, the state after an iteration, or that state moved back.
        enum class FusedJudged : int { START, ITERATION, AGAIN };

        int fused_residual_parts(int n_nodes);

        /// SFEM's gradient to the network's, zero at the constrained dofs; its norm, and whether the run goes on.
        /// `handle`: of the graph's loop that is being recorded, or 0.
        template <typename real_t>
        void fused_judge(const FusedNetworkData &d, const FusedRun &r, const real_t *gradient, const FusedLimits &limits, FusedJudged judged, unsigned long long handle);

        /// The network: the update into the history, and added to x.
        template <typename real_t>
        void fused_step(const FusedNetworkData &d, const FusedRun &r, real_t *x);

        void fused_copy(float *to, const float *from, int64_t n);

        /// Iterations as one launch: a graph whose loop runs on the device until the state says stop.
        class FusedLoop {
        public:
            FusedLoop() = default;
            ~FusedLoop();
            FusedLoop(const FusedLoop &)            = delete;
            FusedLoop &operator=(const FusedLoop &) = delete;

            /// Records `iteration`, which launches one and ends with fused_judge and the handle it is given, and
            /// starts the loop. False, with nothing launched, where it cannot be recorded.
            bool launch(const FusedState *state, const std::function<bool(unsigned long long)> &iteration);

            /// How many launches there were.
            int launches() const { return launches_; }

        private:
            void *graph_{nullptr};  ///< a cudaGraphExec_t, updated by the next launch
            int   launches_{0};
        };

        /// Waits for what was launched.
        void fused_wait();

    }  // namespace ml
}  // namespace sfem

#endif  // SFEM_ML_FUSED_KERNELS_HPP
