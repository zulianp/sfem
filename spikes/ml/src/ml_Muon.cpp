#include "ml_Muon.hpp"

#include <algorithm>
#include <cmath>

namespace sfem {
    namespace ml {

        namespace {
            constexpr double MOMENTUM = 0.95;
        }

        Muon::Muon(std::vector<torch::Tensor> parameters, const double weight_decay)
            : parameters_(std::move(parameters)), weight_decay_(weight_decay) {
            for (const auto &p : parameters_) momentum_.push_back(torch::zeros_like(p));
        }

        torch::Tensor Muon::orthogonalize(const torch::Tensor &gradient) {
            const bool tall = gradient.size(0) > gradient.size(1);
            auto       q    = tall ? gradient.t() : gradient;
            q               = q / q.norm().clamp_min(1e-7);
            for (int i = 0; i < 5; ++i) {
                const auto gram = q.mm(q.t());
                q               = torch::addmm(q, torch::addmm(gram, gram, gram, -4.7750, 2.0315), q, 3.4445, 1);
            }
            return tall ? q.t() : q;
        }

        void Muon::step(const double learning_rate) {
            torch::NoGradGuard no_grad;
            for (size_t i = 0; i < parameters_.size(); ++i) {
                auto       &p = parameters_[i];
                const auto &g = p.grad();
                if (!g.defined()) continue;
                momentum_[i].lerp_(g, 1 - MOMENTUM);
                const auto   update = orthogonalize(g.lerp(momentum_[i], MOMENTUM));
                const double adjust = 0.2 * std::sqrt((double)std::max(p.size(0), p.size(1)));
                p.mul_(1 - learning_rate * weight_decay_);
                p.add_(update, -learning_rate * adjust);
            }
        }

        Optimizer::Optimizer(Network &network, const double weight_decay) : parameters_(network->parameters()) {
            const auto *direction = network->direction_head[2]->as<torch::nn::Linear>();
            const auto *scale     = network->scale_head[2]->as<torch::nn::Linear>();

            std::vector<torch::Tensor> matrices, others;
            for (const auto &p : parameters_) {
                const bool output = p.is_same(direction->weight) || p.is_same(scale->weight);
                (p.dim() == 2 && !output ? matrices : others).push_back(p);
            }
            muon_  = std::make_unique<Muon>(matrices, weight_decay);
            adamw_ = std::make_unique<torch::optim::AdamW>(others, torch::optim::AdamWOptions().weight_decay(weight_decay));
        }

        void Optimizer::step(const double learning_rate) {
            for (auto &group : adamw_->param_groups()) {
                static_cast<torch::optim::AdamWOptions &>(group.options()).lr(learning_rate);
            }
            muon_->step(learning_rate);
            adamw_->step();
        }

        void Optimizer::zero_grad() {
            for (auto &p : parameters_) p.mutable_grad().reset();
        }

        void Optimizer::save(const std::string &path) const {
            torch::serialize::OutputArchive archive, adamw;
            adamw_->save(adamw);
            archive.write("adamw", adamw);
            const auto &momentum = muon_->momentum();
            for (size_t i = 0; i < momentum.size(); ++i) archive.write("muon." + std::to_string(i), momentum[i]);
            archive.save_to(path);
        }

        void Optimizer::load(const std::string &path) {
            torch::NoGradGuard             no_grad;
            torch::serialize::InputArchive archive, adamw;
            archive.load_from(path, parameters_[0].device());
            archive.read("adamw", adamw);
            adamw_->load(adamw);
            auto &momentum = muon_->momentum();
            for (size_t i = 0; i < momentum.size(); ++i) {
                torch::Tensor value;
                archive.read("muon." + std::to_string(i), value);
                momentum[i].copy_(value);
            }
        }

    }  // namespace ml
}  // namespace sfem
