#include "ml_FusedNetwork.hpp"

#include <cmath>
#include <limits>

namespace sfem {
    namespace ml {

#ifdef SFEM_ML_ENABLE_CUDA

        std::shared_ptr<FusedNetwork> FusedNetwork::create(const Network       &source,
                                                           const PackedMeshes  &meshes,
                                                           const torch::Device &sfem_device) {
            Network    network = source;  // the same module, of which LibTorch hands out no const parts
            const auto device  = network->output_norm->weight.device();
            if (network->options.width != 96 || network->options.depth != 1 || meshes.n_meshes() != 1 || !device.is_cuda() ||
                !sfem_device.is_cuda() || !meshes.free.device().is_cuda() || !fused_supported()) {
                return nullptr;
            }

            torch::NoGradGuard            no_grad;
            std::shared_ptr<FusedNetwork> ret(new FusedNetwork());
            auto                         &d = ret->data_;

            const auto own = [&](const torch::Tensor &t) {
                ret->owned_.push_back(t.contiguous());
                return ret->owned_.back().data_ptr();
            };
            const auto floats = [&](const torch::Tensor &t) { return (const float *)own(t.to(device, torch::kFloat32, false, true)); };
            // [in, out], the scale of the normalisation before it folded in, padded to whole tiles.
            const auto matrix = [&](torch::nn::Linear &l, const torch::nn::LayerNorm &norm, const int64_t rows, const int64_t columns) {
                auto w = l->weight.to(torch::kFloat64).t();
                if (norm) w = norm->weight.to(torch::kFloat64).unsqueeze(1) * w;
                return torch::constant_pad_nd(w, {0, columns - w.size(1), 0, rows - w.size(0)});
            };
            const auto bias = [&](torch::nn::Linear &l, const torch::nn::LayerNorm &norm, const int64_t size) {
                auto b = l->bias.to(torch::kFloat64);
                if (norm) b = b + l->weight.to(torch::kFloat64).mv(norm->bias.to(torch::kFloat64));
                return torch::constant_pad_nd(b, {0, size - b.size(0)});
            };
            // The bytes of EncodeWeights and UpdateWeights, member by member.
            const auto halves = [](const torch::Tensor &w) {
                return w.t().contiguous().view({w.size(1) / 8, 8, w.size(0) / 8, 8}).permute({0, 2, 1, 3}).to(torch::kFloat16).contiguous().view(-1).view(torch::kUInt8);
            };
            const auto singles = [](const torch::Tensor &b) { return b.to(torch::kFloat32).contiguous().view(torch::kUInt8); };
            const auto linear = [](const torch::nn::Sequential &s, const int64_t i) {
                return torch::nn::Linear(std::dynamic_pointer_cast<torch::nn::LinearImpl>(s->ptr(i)));
            };
            const torch::nn::LayerNorm none{nullptr};

            auto &block      = *network->blocks[0]->as<MeanGraphBlock>();
            auto  encoder1   = linear(network->input_encoder, 0), encoder2 = linear(network->input_encoder, 2);
            auto  mlp1       = linear(block.mlp, 0), mlp2 = linear(block.mlp, 2);
            auto  direction1 = linear(network->direction_head, 0), direction2 = linear(network->direction_head, 2);
            auto  scale1     = linear(network->scale_head, 0), scale2 = linear(network->scale_head, 2);

            const auto encode = torch::cat({halves(matrix(encoder1, none, 16, 96)),
                                            halves(matrix(encoder2, none, 96, 96)),
                                            singles(bias(encoder1, none, 96)),
                                            singles(bias(encoder2, none, 96)),
                                            singles(block.norm1->weight),
                                            singles(block.norm1->bias)});
            const auto update = torch::cat({halves(matrix(block.projection, none, 96, 96)),
                                            halves(matrix(mlp1, block.norm2, 96, 384)),
                                            halves(matrix(mlp2, none, 384, 96)),
                                            halves(matrix(direction1, network->output_norm, 96, 96)),
                                            halves(matrix(direction2, none, 96, 8)),
                                            singles(bias(block.projection, none, 96)),
                                            singles(bias(mlp1, block.norm2, 384)),
                                            singles(bias(mlp2, none, 96)),
                                            singles(bias(direction1, network->output_norm, 96)),
                                            singles(bias(direction2, none, 8))});
            TORCH_CHECK(encode.numel() == sizeof(EncodeWeights) && update.numel() == sizeof(UpdateWeights));
            d.encode      = (const EncodeWeights *)own(encode);
            d.update      = (const UpdateWeights *)own(update);
            d.scale1      = floats(matrix(scale1, network->output_norm, 96, 96));
            d.scale1_bias = floats(bias(scale1, network->output_norm, 96));
            d.scale2      = floats(matrix(scale2, none, 96, 3));
            d.scale2_bias = floats(bias(scale2, none, 3));
            d.eps         = (float)network->output_norm->options.eps();

            const int64_t n = meshes.n_nodes(), rows = (n + FUSED_PADDING - 1) / FUSED_PADDING * FUSED_PADDING;
            d.n_nodes    = (int)n;
            d.zero_row   = (int)rows;
            d.neighbours = (const int *)own(meshes.neighbours.t().to(device, torch::kInt32, false, true));
            d.degree     = (const int *)own((meshes.neighbours != n).sum(1).to(device, torch::kInt32, false, true));
            d.hidden     = (uint16_t *)own(torch::zeros({rows + 1, 96}, torch::TensorOptions(torch::kFloat16).device(device)));
            d.normed     = (uint16_t *)own(torch::zeros({rows + 1, 96}, torch::TensorOptions(torch::kFloat16).device(device)));
            d.direction  = (float *)own(torch::zeros({n, 3}, torch::TensorOptions(torch::kFloat32).device(device)));
            d.pool       = (unsigned long long *)own(torch::zeros({96}, torch::TensorOptions(torch::kInt64).device(device)));
            ret->partial_ = torch::zeros({2, fused_residual_parts(d.n_nodes)}, torch::TensorOptions(torch::kFloat64).pinned_memory(true));
            return ret;
        }

        FusedNetwork::Residual FusedNetwork::residual(const PackedMeshes &meshes, const torch::Tensor &gradient) {
            Residual ret;
            ret.gradient        = torch::empty_like(meshes.free);
            data_.free          = meshes.free.data_ptr<float>();
            auto *const partial = partial_.data_ptr<double>();
            if (gradient.scalar_type() == torch::kFloat64) {
                fused_residual(data_, gradient.data_ptr<double>(), ret.gradient.data_ptr<float>(), partial);
            } else {
                fused_residual(data_, gradient.data_ptr<float>(), ret.gradient.data_ptr<float>(), partial);
            }
            fused_wait();
            const int64_t parts  = partial_.size(1);
            double        square = 0, dofs = 0;
            for (int64_t i = 0; i < parts; ++i) {
                square += partial[i];
                dofs += partial[parts + i];
            }
            ret.norm = std::sqrt(square);
            ret.rms  = std::max(std::sqrt(square / std::max(dofs, 1.0)), (double)std::numeric_limits<float>::min());
            return ret;
        }

        History FusedNetwork::step(const PackedMeshes  &meshes,
                                   const Residual      &residual,
                                   const History       &history,
                                   const torch::Tensor &iterate) {
            History next{residual.gradient, torch::empty_like(meshes.free), torch::empty_like(history.log_scale)};
            data_.free            = meshes.free.data_ptr<float>();
            const auto *log_scale = history.log_scale.data_ptr<float>();
            fused_encode(data_,
                         residual.gradient.data_ptr<float>(),
                         history.last_gradient.data_ptr<float>(),
                         history.last_update.data_ptr<float>(),
                         log_scale,
                         (float)residual.rms);
            fused_update(data_);
            auto *new_log_scale = next.log_scale.data_ptr<float>();
            auto *update        = next.last_update.data_ptr<float>();
            if (iterate.scalar_type() == torch::kFloat64) {
                fused_finish(data_, log_scale, new_log_scale, update, iterate.data_ptr<double>());
            } else {
                fused_finish(data_, log_scale, new_log_scale, update, iterate.data_ptr<float>());
            }
            return next;
        }

#else

        std::shared_ptr<FusedNetwork> FusedNetwork::create(const Network &, const PackedMeshes &, const torch::Device &) { return nullptr; }
        FusedNetwork::Residual        FusedNetwork::residual(const PackedMeshes &, const torch::Tensor &) { return {}; }
        History FusedNetwork::step(const PackedMeshes &, const Residual &, const History &history, const torch::Tensor &) { return history; }

#endif

    }  // namespace ml
}  // namespace sfem
