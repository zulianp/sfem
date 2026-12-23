#ifndef SFEM_ML_MUON_HPP
#define SFEM_ML_MUON_HPP

#include <memory>
#include <string>
#include <vector>

#include "ml_Network.hpp"

namespace sfem {
    namespace ml {

        /// Muon (Jordan et al., 2024) as torch.optim.Muon defines it, with adjust_lr_fn
        /// "match_rms_adamw": LibTorch has no C++ version. For matrices only.
        class Muon {
        public:
            Muon(std::vector<torch::Tensor> parameters, const double weight_decay);
            void step(const double learning_rate);

            std::vector<torch::Tensor> &momentum() { return momentum_; }

            /// The orthogonal factor of `gradient`, approximately: five quintic Newton-Schulz steps.
            static torch::Tensor orthogonalize(const torch::Tensor &gradient);

        private:
            std::vector<torch::Tensor> parameters_, momentum_;
            double                     weight_decay_;
        };

        /// Muon for the hidden matrices; AdamW for the biases, the norms and the two output layers
        /// (the split of NeDO's released training).
        class Optimizer {
        public:
            Optimizer(Network &network, const double weight_decay);
            void step(const double learning_rate);
            void zero_grad();
            void save(const std::string &path) const;
            void load(const std::string &path);

        private:
            std::vector<torch::Tensor>           parameters_;
            std::unique_ptr<Muon>                muon_;
            std::unique_ptr<torch::optim::AdamW> adamw_;
        };

    }  // namespace ml
}  // namespace sfem

#endif  // SFEM_ML_MUON_HPP
