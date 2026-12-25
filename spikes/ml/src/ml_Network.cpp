#include "ml_Network.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iterator>
#include <limits>
#include <stdexcept>

#include <torch/csrc/jit/serialization/pickle.h>

namespace sfem {
    namespace ml {

        namespace {
            constexpr double MIN_LOG_SCALE = -20;
            const float      TINY          = std::numeric_limits<float>::min();

            torch::Tensor soft_clip(const torch::Tensor &value) { return 10 * torch::tanh(value / 10); }

            torch::nn::Sequential head(const int64_t in, const int64_t width, const int64_t out) {
                return torch::nn::Sequential(torch::nn::Linear(in, width), torch::nn::SiLU(), torch::nn::Linear(width, out));
            }

            /// y = A x, with A the 0/1 matrix of a symmetric graph given as its table: its own transpose.
            torch::Tensor gather_sum(const torch::Tensor &neighbours, const torch::Tensor &x) {
                const auto padded = torch::cat({x, torch::zeros({1, x.size(1)}, x.options())});
                return padded.index_select(0, neighbours.flatten()).view({neighbours.size(0), neighbours.size(1), x.size(1)}).sum(1);
            }

            struct NeighbourMean : torch::autograd::Function<NeighbourMean> {
                static torch::Tensor forward(torch::autograd::AutogradContext *ctx,
                                             const torch::Tensor              &x,
                                             const torch::Tensor              &neighbours,
                                             const torch::Tensor              &inverse_degree) {
                    ctx->save_for_backward({neighbours, inverse_degree});
                    return gather_sum(neighbours, x) * inverse_degree;
                }
                static torch::autograd::variable_list backward(torch::autograd::AutogradContext *ctx, torch::autograd::variable_list g) {
                    const auto saved = ctx->get_saved_variables();
                    return {gather_sum(saved[0], g[0] * saved[1]), torch::Tensor(), torch::Tensor()};
                }
            };
        }  // namespace

        torch::Tensor PackedMeshes::neighbour_mean(const torch::Tensor &values) const {
            return NeighbourMean::apply(values, neighbours, inverse_degree);
        }

        torch::Tensor PackedMeshes::rms(const torch::Tensor &values) const {
            // Scaled by the largest entry, so that the squares of a small gradient do not vanish.
            const auto peak   = values.abs().amax().clamp_min(TINY);
            const auto square = (values / peak).square().sum(1, /*keepdim=*/true);
            return (peak * (sum(square) * inverse_free_dofs).clamp_min(TINY).sqrt()).clamp_min(TINY);
        }

        PackedMeshes PackedMeshes::create(const torch::Tensor &row, const torch::Tensor &column, const torch::Tensor &free) {
            const int64_t n      = free.size(0);
            const auto    degree = torch::bincount(row, {}, n);
            const int64_t k      = std::max<int64_t>(1, degree.max().item<int64_t>());
            const auto    first  = degree.cumsum(0) - degree;
            const auto    place  = torch::arange(row.size(0)) - first.index_select(0, row);

            PackedMeshes m;
            m.neighbours = torch::full({n, k}, n, torch::kInt64);
            m.neighbours.view({-1}).index_copy_(0, row * k + place, column);
            m.inverse_degree    = degree.clamp_min(1).to(torch::kFloat32).reciprocal().unsqueeze(1);
            m.mesh_of_node      = torch::zeros({n}, torch::kInt64);
            m.membership        = torch::ones({1, n});
            m.free              = free;
            m.inverse_free_dofs = free.sum().clamp_min(1).reciprocal().reshape({1, 1});
            m.inverse_nodes     = torch::full({1, 1}, 1.0f / (float)n);
            return m;
        }

        PackedMeshes PackedMeshes::concatenate(const std::vector<PackedMeshes> &meshes) {
            if (meshes.size() == 1) return meshes[0];
            int64_t n = 0, k = 0;
            for (const auto &m : meshes) {
                n += m.n_nodes();
                k = std::max(k, m.neighbours.size(1));
            }
            std::vector<torch::Tensor> neighbours, degree, mesh_of_node, membership, free, dofs, nodes;
            int64_t                    node_offset = 0, mesh_offset = 0;
            for (const auto &m : meshes) {
                const int64_t size  = m.n_nodes();
                const auto    table = torch::where(m.neighbours == size, n, m.neighbours + node_offset);
                neighbours.push_back(torch::constant_pad_nd(table, {0, k - m.neighbours.size(1)}, n));
                membership.push_back(torch::constant_pad_nd(m.membership, {node_offset, n - node_offset - size}, 0));
                mesh_of_node.push_back(m.mesh_of_node + mesh_offset);
                degree.push_back(m.inverse_degree);
                free.push_back(m.free);
                dofs.push_back(m.inverse_free_dofs);
                nodes.push_back(m.inverse_nodes);
                node_offset += size;
                mesh_offset += m.n_meshes();
            }
            return {torch::cat(neighbours),
                    torch::cat(degree),
                    torch::cat(mesh_of_node),
                    torch::cat(membership),
                    torch::cat(free),
                    torch::cat(dofs),
                    torch::cat(nodes)};
        }

        MeanGraphBlockImpl::MeanGraphBlockImpl(const int64_t width) {
            norm1      = register_module("norm1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({width})));
            projection = register_module("projection", torch::nn::Linear(width, width));
            norm2      = register_module("norm2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({width})));
            mlp        = register_module("mlp",
                                  torch::nn::Sequential(torch::nn::Linear(width, 4 * width),
                                                        torch::nn::GELU(),
                                                        torch::nn::Linear(4 * width, width)));
        }

        torch::Tensor MeanGraphBlockImpl::forward(torch::Tensor x, const PackedMeshes &meshes) {
            x = x + projection(meshes.neighbour_mean(norm1(x)));
            return x + mlp->forward(norm2(x));
        }

        NetworkImpl::NetworkImpl(const NetworkOptions &options) : options(options) {
            const auto w  = options.width;
            input_encoder = register_module("input_encoder", head(9, w, w));
            blocks        = register_module("blocks", torch::nn::ModuleList());
            for (int64_t i = 0; i < options.depth; ++i) blocks->push_back(MeanGraphBlock(w));
            output_norm    = register_module("output_norm", torch::nn::LayerNorm(torch::nn::LayerNormOptions({w})));
            direction_head = register_module("direction_head", head(w, w, 3));
            scale_head     = register_module("scale_head", head(w, w, 3));

            // The untrained optimizer stands still: direction 0, scale unchanged up to 2 tanh(log(3) / 2) - 1 = 0.
            torch::NoGradGuard no_grad;
            auto              *direction = direction_head[2]->as<torch::nn::Linear>();
            auto              *scale     = scale_head[2]->as<torch::nn::Linear>();
            direction->weight.zero_();
            direction->bias.zero_();
            scale->weight.zero_();
            scale->bias.fill_(std::log(3.0));
        }

        Proposal NetworkImpl::forward(const PackedMeshes &meshes, const torch::Tensor &gradient, const History &history) {
            const auto &ids         = meshes.mesh_of_node;
            const auto  g           = gradient * meshes.free;
            const auto  rms         = meshes.rms(g).index_select(0, ids);
            const auto  last_scale  = history.log_scale.exp().clamp_min(TINY).index_select(0, ids);
            const auto  features    = torch::cat({soft_clip(g / rms),
                                                  soft_clip(history.last_gradient * meshes.free / rms),
                                                  soft_clip(history.last_update * meshes.free / last_scale)},
                                             1);

            auto hidden = input_encoder->forward(features);
            for (const auto &block : *blocks) hidden = block->as<MeanGraphBlock>()->forward(hidden, meshes);
            hidden = output_norm(hidden);

            Proposal p;
            p.direction       = torch::tanh(direction_head->forward(hidden));
            const auto pooled = meshes.sum(hidden) * meshes.inverse_nodes;
            p.log_scale_step  = 2 * torch::tanh(scale_head->forward(pooled) / 2) - 1;
            p.log_scale       = (history.log_scale + p.log_scale_step).clamp_min(MIN_LOG_SCALE);
            p.update          = p.log_scale.exp().index_select(0, ids) * p.direction * meshes.free;
            return p;
        }

        History NetworkImpl::initial_history(const PackedMeshes &meshes) const {
            return {torch::zeros_like(meshes.free),
                    torch::zeros_like(meshes.free),
                    torch::full({meshes.n_meshes(), 3}, std::log(options.initial_scale), meshes.free.options())};
        }

        int64_t NetworkImpl::n_parameters() const {
            int64_t n = 0;
            for (const auto &p : parameters()) n += p.numel();
            return n;
        }

        void save_weights(const Network &network, const std::string &path) {
            c10::Dict<std::string, torch::Tensor> weights;
            for (const auto &p : network->named_parameters()) weights.insert(p.key(), p.value().detach().cpu());
            c10::impl::GenericDict options(c10::StringType::get(), c10::AnyType::get());
            options.insert("width", network->options.width);
            options.insert("depth", network->options.depth);
            options.insert("initial_scale", network->options.initial_scale);
            c10::impl::GenericDict config(c10::StringType::get(), c10::AnyType::get());
            config.insert("network", options);
            c10::impl::GenericDict root(c10::StringType::get(), c10::AnyType::get());
            root.insert("network", weights);
            root.insert("config", config);

            const auto    bytes = torch::pickle_save(root);
            std::ofstream os(path, std::ios::binary);
            os.write(bytes.data(), (std::streamsize)bytes.size());
            if (!os.good()) throw std::runtime_error("cannot write " + path);
        }

        Network load_weights(const std::string &path) {
            std::ifstream is(path, std::ios::binary);
            if (!is.good()) throw std::runtime_error("cannot read " + path);
            const std::vector<char> bytes((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
            const auto              root   = torch::pickle_load(bytes).toGenericDict();
            const auto              config = root.at("config").toGenericDict().at("network").toGenericDict();

            NetworkOptions options;
            options.width         = config.at("width").toInt();
            options.depth         = config.at("depth").toInt();
            options.initial_scale = config.at("initial_scale").toDouble();
            Network    network(options);
            const auto weights = root.at("network").toGenericDict();

            torch::NoGradGuard no_grad;
            auto               parameters = network->named_parameters();
            if (weights.size() != parameters.size()) throw std::runtime_error(path + ": not the weights of this network");
            for (auto &p : parameters) {
                const auto value = weights.at(p.key()).toTensor();
                if (value.sizes() != p.value().sizes()) throw std::runtime_error(path + ": wrong shape of " + p.key());
                p.value().copy_(value);
            }
            return network;
        }

        torch::Device device_from_name(const std::string &name) {
            if (name != "auto") return torch::Device(name);
            if (torch::cuda::is_available()) return torch::Device(torch::kCUDA);
            if (torch::mps::is_available()) return torch::Device(torch::kMPS);
            return torch::Device(torch::kCPU);
        }

    }  // namespace ml
}  // namespace sfem
