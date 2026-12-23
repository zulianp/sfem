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

            const auto on = torch::TensorOptions(device);
            auto      &r  = ret->run_;
            r.gradient      = (float *)own(torch::zeros({n, 3}, on.dtype(torch::kFloat32)));
            r.new_log_scale = (float *)own(torch::zeros({3}, on.dtype(torch::kFloat32)));
            r.partial       = (double *)own(torch::zeros({2, fused_residual_parts(d.n_nodes)}, on.dtype(torch::kFloat64)));
            r.state         = (FusedState *)own(torch::zeros({(int64_t)sizeof(FusedState)}, on.dtype(torch::kUInt8)));
            r.host          = (FusedState *)own(torch::zeros({(int64_t)sizeof(FusedState)}, torch::TensorOptions(torch::kUInt8).pinned_memory(true)));
            ret->history_   = network->initial_history(meshes);
            return ret;
        }

        void FusedNetwork::begin(const PackedMeshes &meshes, const History &history, const FusedLimits &limits) {
            data_.free         = meshes.free.data_ptr<float>();
            run_.last_gradient = history_.last_gradient.data_ptr<float>();
            run_.last_update   = history_.last_update.data_ptr<float>();
            run_.log_scale     = history_.log_scale.data_ptr<float>();
            fused_copy(run_.last_gradient, history.last_gradient.data_ptr<float>(), history.last_gradient.numel());
            fused_copy(run_.last_update, history.last_update.data_ptr<float>(), history.last_update.numel());
            fused_copy(run_.log_scale, history.log_scale.data_ptr<float>(), history.log_scale.numel());
            if (!norms_.defined() || norms_.size(0) <= limits.max_it) {
                norms_ = torch::zeros({limits.max_it + 1}, torch::TensorOptions(torch::kFloat64).pinned_memory(true));
            }
            run_.norms = norms_.data_ptr<double>();
            limits_    = limits;
        }

        void FusedNetwork::judge(const torch::Tensor &gradient, const FusedJudged judged, const unsigned long long handle) {
            if (gradient.scalar_type() == torch::kFloat64) {
                fused_judge(data_, run_, gradient.data_ptr<double>(), limits_, judged, handle);
            } else {
                fused_judge(data_, run_, gradient.data_ptr<float>(), limits_, judged, handle);
            }
        }

        void FusedNetwork::step(const torch::Tensor &iterate) {
            if (iterate.scalar_type() == torch::kFloat64) {
                fused_step(data_, run_, iterate.data_ptr<double>());
            } else {
                fused_step(data_, run_, iterate.data_ptr<float>());
            }
        }

        const FusedState &FusedNetwork::wait() const {
            fused_wait();
            return *run_.host;
        }

#else

        std::shared_ptr<FusedNetwork> FusedNetwork::create(const Network &, const PackedMeshes &, const torch::Device &) { return nullptr; }
        void              FusedNetwork::begin(const PackedMeshes &, const History &, const FusedLimits &) {}
        void              FusedNetwork::judge(const torch::Tensor &, FusedJudged, unsigned long long) {}
        void              FusedNetwork::step(const torch::Tensor &) {}
        const FusedState &FusedNetwork::wait() const { return *run_.host; }
        FusedLoop::~FusedLoop() = default;
        bool FusedLoop::launch(const FusedState *, const std::function<bool(unsigned long long)> &) { return false; }

#endif

    }  // namespace ml
}  // namespace sfem
