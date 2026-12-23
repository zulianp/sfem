#ifndef SFEM_ML_TRAINER_HPP
#define SFEM_ML_TRAINER_HPP

#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "ml_Muon.hpp"
#include "ml_Problem.hpp"

namespace sfem {
    class Playground;
    class BDF2Scheme;

    namespace ml {

        struct Range {
            double lo{0}, hi{0};
        };

        /// What `ml_train` reads (cases/train.yaml documents the keys). The defaults are NeDO's.
        struct TrainOptions {
            std::vector<std::string> cases;           ///< Playground cases, relative to the file
            std::vector<std::string> case_overrides;  ///< for every case, as `playground --set`
            uint64_t                 seed{317};

            /// Sampled at the start of every episode; E and dt log-uniformly.
            Range young_modulus{1e4, 1e6}, poisson_ratio{0.2, 0.45}, dt{1. / 300, 1. / 300};
            Range speed{0, 2};    ///< of the initial velocity, length / time
            Range strain{0, 0.2};  ///< of the initial displacement, where nothing is constrained

            int              steps{500000};
            int              pool{12}, batch{8};
            std::vector<int> iterations{10, 20, 30};
            std::vector<int> horizons{1, 2, 4, 8, 16, 32, 64, 128};
            int              horizon_unlock_steps{5000}, horizon_max_active{6};
            /// At most this many episodes of the pool as long as `long_horizon` steps or longer, each length.
            int    long_horizon{32}, long_horizon_cap{2};
            double learning_rate{1e-4}, final_learning_rate{1e-7}, weight_decay{1e-6};
            double divergence_factor{1e4};
            int    log_every{100}, save_every{10000};

            /// Throws std::runtime_error on a file it cannot read or a key it does not know.
            static TrainOptions read(const std::string &path);
        };

        /// The gradients that enter the network's outputs for the objective G(x + update): SFEM's
        /// gradient at the updated state, chained through update = exp(log_scale) direction. With
        /// `normalize`, each output's is divided by its norm over each mesh, so that every episode
        /// weighs the same whatever its stiffness and its distance from the solution.
        struct OutputGradients {
            torch::Tensor direction, log_scale_step;
        };
        OutputGradients output_gradients(const PackedMeshes  &meshes,
                                         const Proposal      &proposal,
                                         const torch::Tensor &gradient,
                                         const bool           normalize);

        /// NeDO's training without data: a pool of simulations advanced by the network itself, each
        /// training step one iteration of a random batch of them, the loss the incremental potential
        /// at the updated state. SFEM assembles the cases (Playground), steps them (BDF2Scheme) and
        /// evaluates the one derivative the loss needs, its gradient.
        class Trainer {
        public:
            Trainer(const TrainOptions &options, const Network &network, const torch::Device &device);
            ~Trainer();

            struct StepReport {
                int accepted{0}, resets{0};
                /// Mean over the time steps finished since the last report of log10 |g_end| / |g_start|,
                /// and how many they are.
                double reduction{0};
                int    finished{0};
            };

            /// Training step `step` (from 1).
            void       step(const int step);
            StepReport take_report();
            double     learning_rate(const int step) const;

            Network   &network() { return network_; }
            Optimizer &optimizer() { return optimizer_; }

        private:
            struct Case;
            struct Episode;

            void start_episode(Episode &e, const int step);
            bool open_time_step(Episode &e);
            void random_state(Episode &e);

            TrainOptions                          options_;
            Network                               network_;
            torch::Device                         device_;
            Optimizer                             optimizer_;
            std::mt19937_64                       rng_;
            std::vector<std::unique_ptr<Episode>> pool_;
            StepReport                            report_;
        };

    }  // namespace ml
}  // namespace sfem

#endif  // SFEM_ML_TRAINER_HPP
