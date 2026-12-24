#include "sfem_LumpedMass.hpp"

#include "mass.hpp"
#include "tet10_mass.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_defs.hpp"
#include "sfem_logger.hpp"
#include "smesh_mesh.hpp"

#include <cassert>
#include <cstdio>
#include <functional>

namespace sfem {

    class LumpedMass::Impl {
    public:
        std::shared_ptr<FunctionSpace> space;
        std::shared_ptr<MultiDomainOp> domains;

        explicit Impl(const std::shared_ptr<FunctionSpace> &sp) : space(sp) {}

        int iterate(const std::function<int(const OpDomain &)> &func) { return domains->iterate(func); }

        /// The densities of the fine operator, by block name.
        void take_densities(const Impl &fine) {
            for (auto &domain : domains->domains()) {
                auto it = fine.domains->domains().find(domain.first);
                if (it == fine.domains->domains().end()) continue;
                domain.second.parameters->set_value("density", it->second.parameters->get_real_value("density", 1));
            }
        }
    };

    inline ptrdiff_t LumpedMass::n_dofs_domain() const { return impl_->space->n_dofs(); }

    inline ptrdiff_t LumpedMass::n_dofs_image() const { return impl_->space->n_dofs(); }

    int LumpedMass::initialize(const std::vector<std::string> &block_names) {
        SFEM_TRACE_SCOPE("LumpedMass::initialize");
        impl_->domains = std::make_shared<MultiDomainOp>(impl_->space, block_names);
        return SFEM_SUCCESS;
    }

    std::unique_ptr<Op> LumpedMass::create(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("LumpedMass::create");
        return std::make_unique<LumpedMass>(space);
    }

    std::shared_ptr<Op> LumpedMass::lor(const std::shared_ptr<FunctionSpace> &space) {
        if (impl_->space->has_semi_structured_mesh() && is_semistructured_type(impl_->space->element_type())) {
            fprintf(stderr, "[Error] LumpedMass::lor NOT IMPLEMENTED for semi-structured mesh!\n");
            assert(false);
            return nullptr;
        }
        auto ret            = std::make_shared<LumpedMass>(space);
        ret->impl_->domains = impl_->domains->lor(space, {});
        ret->impl_->take_densities(*impl_);
        return ret;
    }

    std::shared_ptr<Op> LumpedMass::derefine(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("LumpedMass::derefine");

        // TODO: can the following code be simplified?

        if (space->has_semi_structured_mesh() && is_semistructured_type(space->element_type())) {
            auto ret = std::make_shared<LumpedMass>(space);
            ret->initialize({});
            ret->impl_->take_densities(*impl_);
            return ret;
        }

        if (impl_->space->has_semi_structured_mesh() && is_semistructured_type(impl_->space->element_type()) &&
            !is_semistructured_type(space->element_type())) {
            auto ret = std::make_shared<LumpedMass>(space);
            ret->initialize({});
            ret->impl_->take_densities(*impl_);
            return ret;
        }

        auto ret            = std::make_shared<LumpedMass>(space);
        ret->impl_->domains = impl_->domains->derefine(space, {});
        ret->impl_->take_densities(*impl_);
        return ret;
    }

    LumpedMass::LumpedMass(const std::shared_ptr<FunctionSpace> &space) : impl_(std::make_unique<Impl>(space)) {}

    LumpedMass::~LumpedMass() = default;

    int LumpedMass::hessian_crs(const real_t *const  x,
                                const count_t *const rowptr,
                                const idx_t *const   colidx,
                                real_t *const        values) {
        assert(0);
        (void)x;
        (void)rowptr;
        (void)colidx;
        (void)values;
        return SFEM_FAILURE;
    }

    namespace {
        // The mass an inertia lumps: assemble_lumped_mass, except on TET10, whose row sums are
        // negative at the corners (a mass that pushes back), where HRZ's positive weights.
        void assemble_inertia_lumped_mass(const int                    element_type,
                                          const ptrdiff_t              nelements,
                                          const ptrdiff_t              nnodes,
                                          idx_t **const SFEM_RESTRICT  elements,
                                          geom_t **const SFEM_RESTRICT points,
                                          real_t *const SFEM_RESTRICT  values) {
            if (element_type == smesh::TET10) {
                tet10_assemble_hrz_lumped_mass(nelements, nnodes, elements, points, values);
                return;
            }
            assemble_lumped_mass(element_type, nelements, nnodes, elements, points, values);
        }
    }  // namespace

    int LumpedMass::hessian_diag(const real_t *const /*x*/, real_t *const values) {
        SFEM_TRACE_SCOPE("LumpedMass::hessian_diag");

        auto            mesh    = impl_->space->mesh();
        const ptrdiff_t n_nodes = mesh->n_nodes();
        const int       bs      = impl_->space->block_size();
        real_t         *temp    = (real_t *)calloc((size_t)n_nodes, sizeof(real_t));
        if (!temp) {
            return SFEM_FAILURE;
        }

        // The mass at unit density of the blocks that share one, scaled when it changes.
        real_t density = 1;
        auto   scatter = [&]() {
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < n_nodes; i++) {
                for (int b = 0; b < bs; b++) {
                    values[i * bs + b] += density * temp[i];
                }
                temp[i] = 0;
            }
        };

        const int err = impl_->iterate([&](const OpDomain &domain) {
            const real_t rho = domain.parameters->get_real_value("density", 1);
            // Nothing to add, and no element mass kernel needed.
            if (rho == real_t(0)) return SFEM_SUCCESS;
            if (!assemble_lumped_mass_supported(domain.element_type)) {
                fprintf(stderr, "LumpedMass: no kernel for element type %s\n", smesh::type_to_string(domain.element_type));
                return SFEM_FAILURE;
            }
            if (rho != density) {
                scatter();
                density = rho;
            }
            assemble_inertia_lumped_mass(static_cast<int>(domain.element_type),
                                         domain.block->n_elements(),
                                         n_nodes,
                                         domain.block->elements()->data(),
                                         mesh->points()->data(),
                                         temp);
            return SFEM_SUCCESS;
        });

        if (err == SFEM_SUCCESS) scatter();
        free(temp);
        return err;
    }

    int LumpedMass::gradient(const real_t *const x, real_t *const out) {
        assert(0);
        (void)x;
        (void)out;
        return SFEM_FAILURE;
    }

    int LumpedMass::apply(const real_t *const x, const real_t *const h, real_t *const out) {
        assert(0);
        (void)x;
        (void)h;
        (void)out;
        return SFEM_FAILURE;
    }

    int LumpedMass::value(const real_t *x, real_t *const out) {
        assert(0);
        (void)x;
        (void)out;
        return SFEM_FAILURE;
    }

    int LumpedMass::report(const real_t *const) { return SFEM_SUCCESS; }

    std::shared_ptr<Op> LumpedMass::clone() const {
        auto ret            = std::make_shared<LumpedMass>(impl_->space);
        ret->impl_->domains = impl_->domains;
        return ret;
    }

    void LumpedMass::set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) {
        impl_->domains->set_value_in_block(block_name, var_name, value);
    }

    void LumpedMass::override_element_types(const std::vector<smesh::ElemType> &element_types) {
        impl_->domains->override_element_types(element_types);
    }

    void LumpedMass::set_option(const std::string & /*name*/, bool /*val*/) {}

}  // namespace sfem
