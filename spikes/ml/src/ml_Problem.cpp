#include "ml_Problem.hpp"

#include <cstring>
#include <type_traits>

#include "sfem_API.hpp"

namespace sfem {
    namespace ml {

        namespace {
            constexpr auto REAL = std::is_same<real_t, double>::value ? torch::kFloat64 : torch::kFloat32;
        }

        torch::Tensor to_network(const torch::Tensor &t, const torch::Device &device) {
            // Always a copy: `t` is often a view that SFEM writes again.
            return t.to(torch::kFloat32, /*non_blocking=*/false, /*copy=*/true).to(device);
        }

        torch::Tensor to_sfem(const torch::Tensor &t, const torch::Device &sfem_device) { return t.to(sfem_device).to(REAL); }

        std::shared_ptr<Problem> Problem::create(const std::shared_ptr<Function> &f, const torch::Device &device) {
            auto space = f->space();
            if (space->block_size() != 3 || space->mesh()->comm()->size() != 1) {
                fprintf(stderr, "ml::Problem: the network updates 3 dofs per node, on one rank\n");
                return nullptr;
            }

            std::shared_ptr<Problem> ret(new Problem());
            auto                    &p = *ret;
            p.f_                       = f;
            p.device_                  = device;
            p.sfem_device_ = torch::Device(f->execution_space() == EXECUTION_SPACE_DEVICE ? torch::kCUDA : torch::kCPU);
            p.n_nodes_     = space->n_dofs() / 3;
            p.g_           = create_buffer<real_t>(space->n_dofs(), f->execution_space());
            p.blas_        = blas<real_t>(f->execution_space());

            // SFEM's node graph with its diagonal: a node is one of its neighbours, as in NeDO.
            auto       graph  = space->node_to_node_graph();
            const auto rowptr = torch::from_blob(graph->rowptr()->data(),
                                                 {p.n_nodes_ + 1},
                                                 torch::CppTypeToScalarType<count_t>::value)
                                        .to(torch::kInt64);
            const auto colidx =
                    torch::from_blob(graph->colidx()->data(), {graph->nnz()}, torch::CppTypeToScalarType<idx_t>::value)
                            .to(torch::kInt64);
            const auto row = torch::arange(p.n_nodes_).repeat_interleave(rowptr.diff());
            p.meshes_      = PackedMeshes::create(row, colidx, torch::ones({p.n_nodes_, 3}));
            for (auto *t : {&p.meshes_.neighbours, &p.meshes_.inverse_degree, &p.meshes_.mesh_of_node, &p.meshes_.membership, &p.meshes_.inverse_nodes}) {
                *t = t->to(device);
            }
            p.update_free_dofs();
            return ret;
        }

        void Problem::update_free_dofs(const bool count) {
            auto free = view(g_->data());
            blas_->values(g_->size(), 1, g_->data());
            f_->set_value_to_constrained_dofs(0, g_->data());
            meshes_.free              = to_network(free, device_);
            if (count) meshes_.inverse_free_dofs = meshes_.free.sum().clamp_min(1).reciprocal().reshape({1, 1});
        }

        torch::Tensor Problem::view(real_t *const x) const {
            return torch::from_blob(x, {n_nodes_, 3}, torch::TensorOptions(REAL).device(sfem_device_));
        }

        int Problem::gradient(const real_t *const x, torch::Tensor &g, const bool zero_constrained) {
            g = view(g_->data());
            blas_->zeros(g_->size(), g_->data());
            if (f_->gradient(x, g_->data()) != SFEM_SUCCESS) return SFEM_FAILURE;
            return zero_constrained ? f_->apply_zero_constraints(g_->data()) : SFEM_SUCCESS;
        }

        void set_engineering_parameters(Op                &material,
                                        const smesh::Mesh &mesh,
                                        const double       young_modulus,
                                        const double       poisson_ratio) {
            const double mu     = young_modulus / (2 * (1 + poisson_ratio));
            const double lambda = young_modulus * poisson_ratio / ((1 + poisson_ratio) * (1 - 2 * poisson_ratio));
            // Its lmbda is lambda + mu (stable_neohookean.py, small_strain_lame); on the device the name has a prefix.
            const bool stable = strstr(material.name(), "GeneratedStableNeoHookean") != nullptr;
            for (const auto &block : mesh.blocks()) {
                material.set_value_in_block(block->name(), "mu", (real_t)mu);
                material.set_value_in_block(block->name(), "lmbda", (real_t)(stable ? lambda + mu : lambda));
            }
        }

        const char *unsupported(const ElasticityCase &config) {
            const auto root = config.root();
            if (root.has_child("contact")) return "a case with contact is solved by its contact backend only";
            if (root.has_child("constraints")) {
                for (const auto c : root["constraints"].children()) {
                    if (c.has_child("control")) return "a torque-controlled rotation is solved by the case's own solver only";
                }
            }
            return nullptr;
        }

    }  // namespace ml
}  // namespace sfem
