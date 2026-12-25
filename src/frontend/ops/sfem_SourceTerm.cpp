#include "sfem_SourceTerm.hpp"

#include "sfem_FunctionSpace.hpp"
#include "sfem_OpFactory.hpp"
#include "sfem_blas_factory.hpp"
#include "smesh_mesh.hpp"

namespace sfem {

    std::shared_ptr<SourceTerm> SourceTerm::create(const std::shared_ptr<FunctionSpace> &space,
                                                   const real_t                          value,
                                                   const std::map<std::string, real_t>  &block_value,
                                                   const ExecutionSpace                  es) {
        SFEM_TRACE_SCOPE("SourceTerm::create");

        if (space->block_size() != 1) {
            fprintf(stderr, "SourceTerm: for scalar spaces, not for %d components\n", space->block_size());
            return nullptr;
        }

        auto      mesh    = space->mesh();
        const int dim     = mesh->spatial_dimension();
        auto      vectors = FunctionSpace::create(mesh, dim);
        vectors->set_semi_structured_basis(space->semi_structured_basis());

        // Its gradient is -(density g_d, phi_i) for component d: the source as the first one.
        auto load = create_op(vectors, "GeneratedBodyForce", EXECUTION_SPACE_HOST);
        if (!load || load->initialize() != SFEM_SUCCESS) return nullptr;
        for (const auto &block : mesh->blocks()) {
            const auto own = block_value.find(block->name());
            load->set_value_in_block(block->name(), "density", 1);
            load->set_value_in_block(block->name(), "g0", own == block_value.end() ? value : own->second);
            for (int d = 1; d < dim; ++d) load->set_value_in_block(block->name(), "g" + std::to_string(d), 0);
        }

        auto all = create_host_buffer<real_t>(vectors->n_dofs());
        if (load->gradient(nullptr, all->data()) != SFEM_SUCCESS) return nullptr;

        const ptrdiff_t     n         = space->n_dofs();
        auto                component = create_host_buffer<real_t>(n);
        const real_t *const from      = all->data();
        real_t *const       to        = component->data();
#pragma omp parallel for
        for (ptrdiff_t i = 0; i < n; ++i) to[i] = from[i * dim];

        std::shared_ptr<SourceTerm> ret(new SourceTerm());
        ret->space_    = space;
        ret->es_       = es;
        ret->gradient_ = component;
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) ret->gradient_ = smesh::to_device(component);
#endif
        return ret;
    }

    int SourceTerm::gradient(const real_t *const, real_t *const out) {
        SFEM_TRACE_SCOPE("SourceTerm::gradient");
        blas<real_t>(es_)->axpy(space_->n_dofs(), 1, gradient_->data(), out);
        return SFEM_SUCCESS;
    }

    int SourceTerm::value(const real_t *x, real_t *const out) {
        SFEM_TRACE_SCOPE("SourceTerm::value");
        // This rank's owned rows: the ranks' values add up to the potential.
        *out += blas<real_t>(es_)->dot(space_->n_dofs_owned(), gradient_->data(), x);
        return SFEM_SUCCESS;
    }

}  // namespace sfem
