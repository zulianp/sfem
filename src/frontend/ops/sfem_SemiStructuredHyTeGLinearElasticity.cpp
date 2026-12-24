#include "sfem_SemiStructuredHyTeGLinearElasticity.hpp"
#include "sfem_team.h"

#include "sshex8_linear_elasticity.hpp"
#include "sshex8_stencil_element_matrix_apply.hpp"

#include "sfem_LinearElasticity.hpp"
#include "smesh_glob.hpp"
#include "smesh_mesh.hpp"
#include "smesh_semistructured.hpp"

namespace sfem {

    namespace {
        static int require_sshex8_block(const char *const op_name, const smesh::Mesh &mesh, const size_t block_id) {
            const auto element_type = mesh.element_type(static_cast<smesh::block_idx_t>(block_id));
            if (!is_semistructured_type(element_type)) {
                SFEM_ERROR("%s supports semistructured blocks\n", op_name);
                return SFEM_FAILURE;
            }

            if (smesh::ss_source_family(element_type) != smesh::HEX8) {
                SFEM_ERROR("%s supports SSHEX8 blocks\n", op_name);
                return SFEM_FAILURE;
            }

            return SFEM_SUCCESS;
        }

    }  // namespace

    std::unique_ptr<Op> SemiStructuredHyTeGLinearElasticity::create(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("SemiStructuredHyTeGLinearElasticity::create");

        assert(space->has_semi_structured_mesh());
        if (!space->has_semi_structured_mesh()) {
            fprintf(stderr,
                    "[Error] SemiStructuredHyTeGLinearElasticity::create requires space with "
                    "semi_structured_mesh!\n");
            return nullptr;
        }

        assert(is_semistructured_type(space->element_type()));
        auto ret          = std::make_unique<SemiStructuredHyTeGLinearElasticity>(space);
        ret->element_type = (smesh::ElemType)space->element_type();
        return ret;
    }

    SemiStructuredHyTeGLinearElasticity::SemiStructuredHyTeGLinearElasticity(const std::shared_ptr<FunctionSpace> &space)
        : space(space) {}

    SemiStructuredHyTeGLinearElasticity::~SemiStructuredHyTeGLinearElasticity() {
        if (SFEM_PRINT_THROUGHPUT && calls) {
            printf("SemiStructuredHyTeGLinearElasticity[%d]::apply() called %ld times. Total: %g [s], "
                   "Avg: %g [s], TP %g [MDOF/s]\n",
                   smesh::semistructured_level(*space->mesh()),
                   calls,
                   total_time,
                   total_time / calls,
                   1e-6 * space->n_dofs() / (total_time / calls));
        }
    }

    std::shared_ptr<Op> SemiStructuredHyTeGLinearElasticity::lor(const std::shared_ptr<FunctionSpace> &) {
        SFEM_ERROR("[Error] LinearElasticityHyTeG::lor NOT IMPLEMENTED!\n");
        return nullptr;
    }

    std::shared_ptr<Op> SemiStructuredHyTeGLinearElasticity::derefine(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("SemiStructuredHyTeGLinearElasticity::derefine");

        if (space->has_semi_structured_mesh()) {
            auto ret          = std::make_shared<SemiStructuredHyTeGLinearElasticity>(space);
            ret->element_type = element_type;
            ret->domains      = domains->on_level(space);
            if (ret->assemble("") != SFEM_SUCCESS) return nullptr;
            return ret;
        }

        auto ret = std::make_shared<LinearElasticity>(space);
        if (ret->initialize(domains->block_names()) != SFEM_SUCCESS) return nullptr;
        for (const auto &domain : domains->domains()) {
            ret->set_value_in_block(domain.first, "mu", domain.second.parameters->require_real_value("mu"));
            ret->set_value_in_block(domain.first, "lambda", domain.second.parameters->require_real_value("lambda"));
        }
        return ret;
    }

    const char *SemiStructuredHyTeGLinearElasticity::name() const { return "LinearElasticityHyTeG"; }

    int SemiStructuredHyTeGLinearElasticity::initialize(const std::vector<std::string> &block_names) {
        SFEM_TRACE_SCOPE("SemiStructuredHyTeGLinearElasticity::initialize");

        real_t SFEM_SHEAR_MODULUS        = 1;
        real_t SFEM_FIRST_LAME_PARAMETER = 1;
        SFEM_READ_ENV(SFEM_SHEAR_MODULUS, atof);
        SFEM_READ_ENV(SFEM_FIRST_LAME_PARAMETER, atof);

        domains = std::make_shared<MultiDomainOp>(space, block_names);
        domains->set_value_in_block("", "mu", SFEM_SHEAR_MODULUS);
        domains->set_value_in_block("", "lambda", SFEM_FIRST_LAME_PARAMETER);
        return assemble("");
    }

    int SemiStructuredHyTeGLinearElasticity::assemble(const std::string &block_name) {
        auto &ssm  = *space->mesh();
        auto  mesh = space->derefine(1)->mesh();

        const auto n_blocks = ssm.n_blocks();
        category_stencils.resize(n_blocks);

        for (size_t b = 0; b < n_blocks; ++b) {
            const auto block_id = static_cast<smesh::block_idx_t>(b);
            const auto domain   = domains->domains().find(ssm.block(b)->name());
            if (domain == domains->domains().end() || (!block_name.empty() && block_name != domain->first)) {
                continue;
            }

            int err = require_sshex8_block(name(), ssm, b);
            if (err != SFEM_SUCCESS) {
                return err;
            }

            const ptrdiff_t ne     = mesh->n_elements(block_id);
            auto            matrix = sfem::create_host_buffer<scalar_t>(ne * 24 * 24);
            err = sshex8_linear_elasticity_element_matrix_cartesian(smesh::semistructured_level(ssm),
                                                                    ne,
                                                                    mesh->n_nodes(),
                                                                    mesh->elements(block_id)->data(),
                                                                    mesh->points()->data(),
                                                                    domain->second.parameters->require_real_value("mu"),
                                                                    domain->second.parameters->require_real_value("lambda"),
                                                                    matrix->data());
            if (err != SFEM_SUCCESS) {
                return err;
            }

            auto categories = sfem::create_host_buffer<scalar_t>(ne * 27 * 27 * 9);
            err = sshex8_linear_elasticity_element_matrix_to_category_stencils(ne, matrix->data(), categories->data());
            if (err != SFEM_SUCCESS) {
                return err;
            }

            category_stencils[b] = categories;
        }

        return SFEM_SUCCESS;
    }

    int SemiStructuredHyTeGLinearElasticity::hessian_crs(const real_t *const,
                                                         const count_t *const,
                                                         const idx_t *const,
                                                         real_t *const) {
        SFEM_ERROR("[Error] LinearElasticityHyTeG::hessian_crs NOT IMPLEMENTED!\n");
        return SFEM_FAILURE;
    }

    int SemiStructuredHyTeGLinearElasticity::hessian_diag(const real_t *const, real_t *const out) {
        SFEM_TRACE_SCOPE("SemiStructuredHyTeGLinearElasticity::hessian_diag");

        auto &ssm = *space->mesh();
        int   err = SFEM_SUCCESS;
        for (size_t b = 0; b < category_stencils.size(); ++b) {
            if (!category_stencils[b]) {
                continue;
            }

            const auto  block_id   = static_cast<smesh::block_idx_t>(b);
            const auto &parameters = *domains->domains().at(ssm.block(b)->name()).parameters;
            err                    = affine_sshex8_linear_elasticity_diag(smesh::semistructured_level(ssm),
                                                                          ssm.n_elements(block_id),
                                                                          ssm.n_nodes(),
                                                                          ssm.elements(block_id)->data(),
                                                                          ssm.points()->data(),
                                                                          parameters.require_real_value("mu"),
                                                                          parameters.require_real_value("lambda"),
                                                                          3,
                                                                          &out[0],
                                                                          &out[1],
                                                                          &out[2]);
            if (err != SFEM_SUCCESS) {
                return err;
            }
        }

        return SFEM_SUCCESS;
    }

    int SemiStructuredHyTeGLinearElasticity::hessian_block_diag_sym(const real_t *const, real_t *const values) {
        SFEM_TRACE_SCOPE("SemiStructuredHyTeGLinearElasticity::hessian_block_diag_sym");

        auto &ssm = *space->mesh();
        int   err = SFEM_SUCCESS;
        for (size_t b = 0; b < category_stencils.size(); ++b) {
            if (!category_stencils[b]) {
                continue;
            }

            const auto  block_id   = static_cast<smesh::block_idx_t>(b);
            const auto &parameters = *domains->domains().at(ssm.block(b)->name()).parameters;
            err                    = affine_sshex8_linear_elasticity_block_diag_sym(smesh::semistructured_level(ssm),
                                                                                    ssm.n_elements(block_id),
                                                                                    ssm.n_nodes(),
                                                                                    ssm.elements(block_id)->data(),
                                                                                    ssm.points()->data(),
                                                                                    parameters.require_real_value("mu"),
                                                                                    parameters.require_real_value("lambda"),
                                                                                    6,
                                                                                    &values[0],
                                                                                    &values[1],
                                                                                    &values[2],
                                                                                    &values[3],
                                                                                    &values[4],
                                                                                    &values[5]);
            if (err != SFEM_SUCCESS) {
                return err;
            }
        }

        return SFEM_SUCCESS;
    }

    int SemiStructuredHyTeGLinearElasticity::gradient(const real_t *const, real_t *const) {
        SFEM_ERROR("[Error] LinearElasticityHyTeG::gradient NOT IMPLEMENTED!\n");
        return SFEM_FAILURE;
    }

    template <bool TEAM>
    int SemiStructuredHyTeGLinearElasticity::apply_blocks(const real_t *const h, real_t *const out) {
        assert(is_semistructured_type(element_type));

        int err = SFEM_SUCCESS;
        for (size_t b = 0; b < category_stencils.size(); ++b) {
            auto &categories = category_stencils[b];
            if (!categories) {
                continue;
            }

            err = SFEM_TEAM_KERNEL(TEAM, sshex8_stencil_element_matrix_apply3_hyteg_stencil)(level,
                                                                                             block_views[b].n_elements,
                                                                                             block_views[b].elements,
                                                                                             categories->data(),
                                                                                             3,
                                                                                             &h[0],
                                                                                             &h[1],
                                                                                             &h[2],
                                                                                             3,
                                                                                             &out[0],
                                                                                             &out[1],
                                                                                             &out[2]);
            if (err != SFEM_SUCCESS) {
                return err;
            }
        }
        return err;
    }

    int SemiStructuredHyTeGLinearElasticity::apply(const real_t *const x, const real_t *const h, real_t *const out) {
        SFEM_TRACE_SCOPE("SemiStructuredHyTeGLinearElasticity::apply");

        double tick = smesh::time_seconds();
        int    err  = SFEM_SUCCESS;
        if (team_supported()) {
            err = op_team_region(
                    *this, space->n_dofs(), [&](const Team &team) { return team_apply(team, x, h, out, ElementScope::ALL); });
        } else {
            err = team_prepare();
            if (err == SFEM_SUCCESS) err = apply_blocks<false>(h, out);
        }
        double tock = smesh::time_seconds();
        total_time += (tock - tick);
        calls++;
        return err;
    }

    int SemiStructuredHyTeGLinearElasticity::team_prepare() {
        block_views = block_elements(*space->mesh());
        level       = smesh::semistructured_level(*space->mesh());
        return SFEM_SUCCESS;
    }

    // A semi-structured mesh on one rank: OWNED_NOT_SHARED is every element, SHARED_AND_AURA none.
    bool SemiStructuredHyTeGLinearElasticity::team_supported() const { return !mesh_is_distributed(*space->mesh()); }

    int SemiStructuredHyTeGLinearElasticity::team_apply(const Team &team,
                                                        const real_t *const /*x*/,
                                                        const real_t *const h,
                                                        real_t *const       out,
                                                        const ElementScope  scope) {
        (void)team;
        if (scope == ElementScope::SHARED_AND_AURA) return SFEM_SUCCESS;
        return apply_blocks<true>(h, out);
    }

    int SemiStructuredHyTeGLinearElasticity::value(const real_t *, real_t *const) {
        SFEM_ERROR("[Error] LinearElasticityHyTeG::value NOT IMPLEMENTED!\n");
        return SFEM_FAILURE;
    }

    int SemiStructuredHyTeGLinearElasticity::report(const real_t *const) { return SFEM_SUCCESS; }

    std::shared_ptr<Op> SemiStructuredHyTeGLinearElasticity::clone() const {
        auto ret = std::make_shared<SemiStructuredHyTeGLinearElasticity>(space);
        *ret     = *this;
        return ret;
    }

    void SemiStructuredHyTeGLinearElasticity::set_value_in_block(const std::string &block_name,
                                                                 const std::string &var_name,
                                                                 const real_t       value) {
        domains->set_value_in_block(block_name, var_name, value);
        if ((var_name == "mu" || var_name == "lambda") && assemble(block_name) != SFEM_SUCCESS) {
            SFEM_ERROR("LinearElasticityHyTeG: the stencils failed\n");
        }
    }

}  // namespace sfem
