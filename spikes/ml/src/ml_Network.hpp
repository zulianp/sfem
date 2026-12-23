#ifndef SFEM_ML_NETWORK_HPP
#define SFEM_ML_NETWORK_HPP

#include <string>

#include <torch/torch.h>

// The network of NeDO (Zhou, Zhou, Cao, Macklin, Chen, "Neural Deformable Optimizer", 2026) as its
// authors released it (github.com/zhojyu/nedo, nedo/nn/network.py, Apache-2.0; see NOTICE): same
// layers, same parameter names, so their weights load here and ours load there.

namespace sfem {
    namespace ml {

        /// Several meshes side by side, nodes numbered through: what one pass of the network reads.
        struct PackedMeshes {
            /// int64 [n_nodes, k]: the neighbours of each node, filled up with n_nodes, a row of zeros. A
            /// table rather than a list of edges, because the graph is symmetric: the mean over the
            /// neighbours and its transpose are then both gathers. Scattering over edges needs atomic
            /// additions on a GPU, and Metal spent most of a training step in them.
            torch::Tensor neighbours;
            torch::Tensor inverse_degree;       ///< [n_nodes, 1]
            torch::Tensor mesh_of_node;         ///< int64 [n_nodes]
            torch::Tensor membership;           ///< [n_meshes, n_nodes]: 1 where the node is the mesh's
            torch::Tensor free;                 ///< [n_nodes, 3]: 0 at a constrained dof, 1 elsewhere
            torch::Tensor inverse_free_dofs;    ///< [n_meshes, 1]
            torch::Tensor inverse_nodes;        ///< [n_meshes, 1]

            int64_t n_meshes() const { return inverse_nodes.size(0); }
            int64_t n_nodes() const { return free.size(0); }
            /// Per mesh, the sum of `values` over its nodes.
            torch::Tensor sum(const torch::Tensor &values) const { return membership.mm(values); }
            /// Per node, the mean of `values` over its neighbours; differentiable.
            torch::Tensor neighbour_mean(const torch::Tensor &values) const;
            /// Per mesh, the root mean square of `values` over its free dofs [n_meshes, 1].
            torch::Tensor rms(const torch::Tensor &values) const;

            /// One mesh, from the edges (both ways) of its symmetric graph sorted by `row`, and its free dofs.
            static PackedMeshes create(const torch::Tensor &row, const torch::Tensor &column, const torch::Tensor &free);
            static PackedMeshes concatenate(const std::vector<PackedMeshes> &meshes);
        };

        /// What the optimizer remembers from one iteration to the next.
        struct History {
            torch::Tensor last_gradient;  ///< [n_nodes, 3]
            torch::Tensor last_update;    ///< [n_nodes, 3], as applied
            torch::Tensor log_scale;      ///< [n_meshes, 3]
        };

        struct Proposal {
            torch::Tensor direction;       ///< [n_nodes, 3], in (-1, 1), before the scale
            torch::Tensor log_scale_step;  ///< [n_meshes, 3]
            torch::Tensor log_scale;       ///< [n_meshes, 3], the new one
            torch::Tensor update;          ///< [n_nodes, 3], zero at the constrained dofs
        };

        struct MeanGraphBlockImpl : torch::nn::Module {
            explicit MeanGraphBlockImpl(int64_t width);
            torch::Tensor forward(torch::Tensor x, const PackedMeshes &meshes);

            torch::nn::LayerNorm  norm1{nullptr}, norm2{nullptr};
            torch::nn::Linear     projection{nullptr};
            torch::nn::Sequential mlp{nullptr};
        };
        TORCH_MODULE(MeanGraphBlock);

        struct NetworkOptions {
            int64_t width{96};
            int64_t depth{1};
            /// The scale of the first update, in the units of the displacement.
            double initial_scale{1e-4};
        };

        struct NetworkImpl : torch::nn::Module {
            explicit NetworkImpl(const NetworkOptions &options = NetworkOptions());

            /// The update for the gradient at the current iterate; reads no energy, no Hessian and no
            /// material.
            Proposal forward(const PackedMeshes &meshes, const torch::Tensor &gradient, const History &history);

            History initial_history(const PackedMeshes &meshes) const;
            int64_t n_parameters() const;

            NetworkOptions        options;
            torch::nn::Sequential input_encoder{nullptr}, direction_head{nullptr}, scale_head{nullptr};
            torch::nn::ModuleList blocks{nullptr};
            torch::nn::LayerNorm  output_norm{nullptr};
        };
        TORCH_MODULE(Network);

        /// {"network": {name: tensor}, "config": {"network": {...}}}, the format of the authors'
        /// released weights; readable by Python's torch.load.
        void    save_weights(const Network &network, const std::string &path);
        Network load_weights(const std::string &path);

        /// "auto": cuda, then mps, then cpu.
        torch::Device device_from_name(const std::string &name);

    }  // namespace ml
}  // namespace sfem

#endif  // SFEM_ML_NETWORK_HPP
