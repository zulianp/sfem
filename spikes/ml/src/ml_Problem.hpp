#ifndef SFEM_ML_PROBLEM_HPP
#define SFEM_ML_PROBLEM_HPP

#include <memory>

#include "ml_Network.hpp"

#include "sfem_ElasticityCase.hpp"
#include "sfem_Function.hpp"
#include "sfem_blas_factory.hpp"

namespace sfem {
    namespace ml {

        /// An `sfem::Function` as the network sees it: its node graph, its free dofs and its gradient.
        /// SFEM evaluates where it runs (real_t, host or device); the network reads float32 on its
        /// own device. On one CUDA device nothing is copied between the two but the change of type.
        class Problem {
        public:
            /// Null, with the reason on stderr, for a function the network cannot serve: it needs 3
            /// dofs per node and one rank.
            static std::shared_ptr<Problem> create(const std::shared_ptr<Function> &f, const torch::Device &device);

            /// The gradient at x, in SFEM's space: a view, valid until the next call. Zero at the constrained dofs
            /// unless the caller leaves them out itself.
            int gradient(const real_t *const x, torch::Tensor &g, bool zero_constrained = true);

            /// The free dofs as the constraints of the function now stand, and their number (Network's; the fused
            /// kernels count for themselves).
            void update_free_dofs(bool count = true);

            const PackedMeshes              &meshes() const { return meshes_; }
            const std::shared_ptr<Function> &function() const { return f_; }
            const torch::Device             &sfem_device() const { return sfem_device_; }
            int64_t                          n_nodes() const { return n_nodes_; }

            /// A vector of the function's space as a [n_nodes, 3] tensor over the same memory.
            torch::Tensor view(real_t *const x) const;

        private:
            Problem() = default;

            std::shared_ptr<Function>     f_;
            SharedBuffer<real_t>          g_;
            std::shared_ptr<BLAS<real_t>> blas_;
            PackedMeshes                  meshes_;
            torch::Device                 device_{torch::kCPU}, sfem_device_{torch::kCPU};
            int64_t                       n_nodes_{0};
        };

        /// Why a solver put in the Stepper cannot solve the case, null if it can: contact and a rotation's
        /// torque control live in the solver Playground builds, which it replaces.
        const char *unsupported(const ElasticityCase &config);

        /// mu and lmbda of a Neo-Hookean material, in every block, for the Young's modulus and Poisson's ratio
        /// it is to have at small strain: as its case file's young_modulus and poisson_ratio.
        void set_engineering_parameters(Op &material, const smesh::Mesh &mesh, double young_modulus, double poisson_ratio);

        /// To the network's device in float32, and back to SFEM's in real_t. The type changes on the
        /// side that has float64, which Metal does not.
        torch::Tensor to_network(const torch::Tensor &t, const torch::Device &device);
        torch::Tensor to_sfem(const torch::Tensor &t, const torch::Device &sfem_device);

    }  // namespace ml
}  // namespace sfem

#endif  // SFEM_ML_PROBLEM_HPP
