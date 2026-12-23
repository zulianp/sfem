#ifndef SFEM_ML_FUSED_KERNELS_HPP
#define SFEM_ML_FUSED_KERNELS_HPP

#include <cstdint>

// The network of ml_Network.hpp (width 96, one graph block, one mesh) in four CUDA kernels, after
// NeDO's nedo/nn/fused.py (Apache-2.0; see NOTICE). Matrix products run on the tensor cores in half
// precision and accumulate in single; everything else is in single precision. The tensor cores are
// addressed as only sm_90 (H100, H200, GH200) has them; elsewhere the network runs in LibTorch.
//
// No LibTorch and no SFEM here: ml_FusedNetwork owns the memory. All pointers are the device's unless
// said otherwise; everything is launched on the default stream, which SFEM and LibTorch use.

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

        /// How many entries `fused_residual` writes to its `partial`.
        int fused_residual_parts(int n_nodes);

        /// raw = gradient * free, and into `partial` (host, pinned) sums of raw^2, then the number of free
        /// dofs, part by part. The caller synchronises before it reads them.
        template <typename real_t>
        void fused_residual(const FusedNetworkData &d, const real_t *gradient, float *raw, double *partial);

        /// The nine features of a node through the encoder and the first normalisation.
        void fused_encode(const FusedNetworkData &d,
                          const float            *raw,
                          const float            *last_gradient,
                          const float            *last_update,
                          const float            *log_scale,
                          float                   rms);

        /// The graph block, the last normalisation, its sum over the nodes and the direction.
        void fused_update(const FusedNetworkData &d);

        /// The scale; update = scale * direction * free, added to x.
        template <typename real_t>
        void fused_finish(const FusedNetworkData &d, const float *log_scale, float *new_log_scale, float *update, real_t *x);

        /// Waits for what was launched.
        void fused_wait();

    }  // namespace ml
}  // namespace sfem

#endif  // SFEM_ML_FUSED_KERNELS_HPP
