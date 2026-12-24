#include "sfem_SemiStructuredEMLinearElasticity.hpp"
#include "sfem_team.h"

#include "sshex8_linear_elasticity.hpp"
#include "sshex8_stencil_element_matrix_apply.hpp"
#include "sstet4_linear_elasticity.hpp"

#include "sfem_LinearElasticity.hpp"
#include "smesh_mesh.hpp"
#include "smesh_semistructured.hpp"

#include "smesh_glob.hpp"

namespace sfem {

    namespace {
        static int require_supported_block(const char *const op_name, const smesh::Mesh &mesh, const size_t block_id) {
            const auto element_type = mesh.element_type(static_cast<smesh::block_idx_t>(block_id));
            if (!is_semistructured_type(element_type)) {
                SFEM_ERROR("%s supports semistructured blocks\n", op_name);
                return SFEM_FAILURE;
            }

            const auto family = smesh::ss_source_family(element_type);
            if (family != smesh::HEX8 && family != smesh::TET4) {
                SFEM_ERROR("%s supports SSHEX8 and SSTET4 blocks\n", op_name);
                return SFEM_FAILURE;
            }

            return SFEM_SUCCESS;
        }

        static std::shared_ptr<sstet4_linear_elasticity_stencil_t> make_sstet4_stencil(const int                    level,
                                                                                       const ptrdiff_t              nelements,
                                                                                       idx_t **const SFEM_RESTRICT  elements,
                                                                                       geom_t **const SFEM_RESTRICT points,
                                                                                       const real_t                 mu,
                                                                                       const real_t                 lambda) {
            sstet4_linear_elasticity_stencil_t *stencil = nullptr;
            if (sstet4_linear_elasticity_stencil_create_from_points(level, nelements, elements, points, mu, lambda, &stencil) !=
                SFEM_SUCCESS) {
                return nullptr;
            }

            return std::shared_ptr<sstet4_linear_elasticity_stencil_t>(
                    stencil, [](sstet4_linear_elasticity_stencil_t *s) { sstet4_linear_elasticity_stencil_destroy(s); });
        }
    }  // namespace

    std::unique_ptr<Op> SemiStructuredEMLinearElasticity::create(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("SemiStructuredEMLinearElasticity::create");

        assert(space->has_semi_structured_mesh());
        if (!space->has_semi_structured_mesh()) {
            fprintf(stderr,
                    "[Error] SemiStructuredEMLinearElasticity::create requires space with "
                    "semi_structured_mesh!\n");
            return nullptr;
        }

        assert(is_semistructured_type(space->element_type()));
        auto ret          = std::make_unique<SemiStructuredEMLinearElasticity>(space);
        ret->element_type = (smesh::ElemType)space->element_type();
        return ret;
    }

    SemiStructuredEMLinearElasticity::SemiStructuredEMLinearElasticity(const std::shared_ptr<FunctionSpace> &space)
        : space(space) {}

    SemiStructuredEMLinearElasticity::~SemiStructuredEMLinearElasticity() {
        if (SFEM_PRINT_THROUGHPUT && calls) {
            printf("SemiStructuredEMLinearElasticity[%d]::apply() called %ld times. Total: %g [s], "
                   "Avg: %g [s], TP %g [MDOF/s]\n",
                   smesh::semistructured_level(*space->mesh()),
                   calls,
                   total_time,
                   total_time / calls,
                   1e-6 * space->n_dofs() / (total_time / calls));
        }
    }

    std::shared_ptr<Op> SemiStructuredEMLinearElasticity::lor(const std::shared_ptr<FunctionSpace> & /*space*/) {
        SMESH_ERROR("SemiStructuredEMLinearElasticity::lor NOT IMPLEMENTED!\n");
        return nullptr;
    }

    std::shared_ptr<Op> SemiStructuredEMLinearElasticity::derefine(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("SemiStructuredEMLinearElasticity::derefine");

        if (space->has_semi_structured_mesh()) {
            auto ret          = std::make_shared<SemiStructuredEMLinearElasticity>(space);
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

    const char *SemiStructuredEMLinearElasticity::name() const { return "em:LinearElasticity"; }

    int SemiStructuredEMLinearElasticity::initialize(const std::vector<std::string> &block_names) {
        SFEM_TRACE_SCOPE("SemiStructuredEMLinearElasticity::initialize");

        real_t SFEM_SHEAR_MODULUS        = 1;
        real_t SFEM_FIRST_LAME_PARAMETER = 1;
        SFEM_READ_ENV(SFEM_SHEAR_MODULUS, atof);
        SFEM_READ_ENV(SFEM_FIRST_LAME_PARAMETER, atof);

        domains = std::make_shared<MultiDomainOp>(space, block_names);
        domains->set_value_in_block("", "mu", SFEM_SHEAR_MODULUS);
        domains->set_value_in_block("", "lambda", SFEM_FIRST_LAME_PARAMETER);
        return assemble("");
    }

    int SemiStructuredEMLinearElasticity::assemble(const std::string &block_name) {
        auto &ssm  = *space->mesh();
        auto  mesh = space->derefine(1)->mesh();

        const auto n_blocks = ssm.n_blocks();
        element_matrices.resize(n_blocks);
        sstet4_stencils.resize(n_blocks);

        for (size_t b = 0; b < n_blocks; ++b) {
            const auto block_id = static_cast<smesh::block_idx_t>(b);
            const auto domain   = domains->domains().find(ssm.block(b)->name());
            if (domain == domains->domains().end() || (!block_name.empty() && block_name != domain->first)) {
                continue;
            }

            int err = require_supported_block(name(), ssm, b);
            if (err != SFEM_SUCCESS) {
                return err;
            }

            const real_t mu     = domain->second.parameters->require_real_value("mu");
            const real_t lambda = domain->second.parameters->require_real_value("lambda");
            const auto   family = smesh::ss_source_family(ssm.element_type(block_id));
            if (family == smesh::HEX8) {
                auto matrix = sfem::create_host_buffer<scalar_t>(mesh->n_elements(block_id) * 24 * 24);
                err         = sshex8_linear_elasticity_element_matrix(smesh::semistructured_level(ssm),
                                                                      mesh->n_elements(block_id),
                                                                      mesh->n_nodes(),
                                                                      mesh->elements(block_id)->data(),
                                                                      mesh->points()->data(),
                                                                      mu,
                                                                      lambda,
                                                                      matrix->data());
                if (err != SFEM_SUCCESS) {
                    return err;
                }

                element_matrices[b] = matrix;
            } else {
                sstet4_stencils[b] = make_sstet4_stencil(smesh::semistructured_level(ssm),
                                                         ssm.n_elements(block_id),
                                                         ssm.elements(block_id)->data(),
                                                         ssm.points()->data(),
                                                         mu,
                                                         lambda);
                if (!sstet4_stencils[b]) {
                    return SFEM_FAILURE;
                }
            }
        }

        return SFEM_SUCCESS;
    }

    int SemiStructuredEMLinearElasticity::hessian_crs(const real_t *const,
                                                      const count_t *const,
                                                      const idx_t *const,
                                                      real_t *const) {
        SFEM_ERROR("[Error] em:LinearElasticity::hessian_crs NOT IMPLEMENTED!\n");
        return SFEM_FAILURE;
    }

    int SemiStructuredEMLinearElasticity::hessian_diag(const real_t *const, real_t *const out) {
        SFEM_TRACE_SCOPE("SemiStructuredEMLinearElasticity::hessian_diag");

        auto &ssm = *space->mesh();
        int   err = SFEM_SUCCESS;
        for (size_t b = 0; b < element_matrices.size(); ++b) {
            const auto block_id = static_cast<smesh::block_idx_t>(b);
            if (element_matrices[b]) {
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
            } else if (sstet4_stencils[b]) {
                err = sstet4_linear_elasticity_diag_stencil(sstet4_stencils[b].get(),
                                                            ssm.n_elements(block_id),
                                                            ssm.elements(block_id)->data(),
                                                            3,
                                                            &out[0],
                                                            &out[1],
                                                            &out[2]);
            }
            if (err != SFEM_SUCCESS) {
                return err;
            }
        }

        return SFEM_SUCCESS;
    }

    int SemiStructuredEMLinearElasticity::hessian_block_diag_sym(const real_t *const, real_t *const values) {
        SFEM_TRACE_SCOPE("SemiStructuredEMLinearElasticity::hessian_block_diag_sym");

        auto &ssm = *space->mesh();
        int   err = SFEM_SUCCESS;
        for (size_t b = 0; b < element_matrices.size(); ++b) {
            const auto block_id = static_cast<smesh::block_idx_t>(b);
            if (element_matrices[b]) {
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
            } else if (sstet4_stencils[b]) {
                err = sstet4_linear_elasticity_block_diag_sym_stencil(sstet4_stencils[b].get(),
                                                                      ssm.n_elements(block_id),
                                                                      ssm.elements(block_id)->data(),
                                                                      6,
                                                                      &values[0],
                                                                      &values[1],
                                                                      &values[2],
                                                                      &values[3],
                                                                      &values[4],
                                                                      &values[5]);
            }

            if (err != SFEM_SUCCESS) {
                return err;
            }
        }

        return SFEM_SUCCESS;
    }

    int SemiStructuredEMLinearElasticity::gradient(const real_t *const /*x*/, real_t *const /*out*/) {
        SFEM_ERROR("[Error] em:LinearElasticity::gradient NOT IMPLEMENTED!\n");
        return SFEM_FAILURE;
    }

    template <bool TEAM>
    int SemiStructuredEMLinearElasticity::apply_blocks(const real_t *const h, real_t *const out) {
        assert(is_semistructured_type(element_type));

        int err = SFEM_SUCCESS;
        for (size_t b = 0; b < element_matrices.size(); ++b) {
            auto &matrix = element_matrices[b];
            if (matrix) {
                err = SFEM_TEAM_KERNEL(TEAM, sshex8_stencil_element_matrix_apply3)(level,
                                                                                   block_views[b].n_elements,
                                                                                   block_views[b].elements,
                                                                                   matrix->data(),
                                                                                   3,
                                                                                   &h[0],
                                                                                   &h[1],
                                                                                   &h[2],
                                                                                   3,
                                                                                   &out[0],
                                                                                   &out[1],
                                                                                   &out[2]);
            } else if (sstet4_stencils[b]) {
                err = SFEM_TEAM_KERNEL(TEAM, sstet4_linear_elasticity_apply_stencil_global_vectorized)(
                        sstet4_stencils[b].get(), block_views[b].n_elements, block_views[b].elements, h, out);
            } else {
                continue;
            }
            if (err != SFEM_SUCCESS) {
                return err;
            }
        }
        return err;
    }

    int SemiStructuredEMLinearElasticity::apply(const real_t *const x, const real_t *const h, real_t *const out) {
        SFEM_TRACE_SCOPE("SemiStructuredEMLinearElasticity::apply");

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

    int SemiStructuredEMLinearElasticity::team_prepare() {
        block_views = block_elements(*space->mesh());
        level       = smesh::semistructured_level(*space->mesh());
        return SFEM_SUCCESS;
    }

    // A semi-structured mesh on one rank: OWNED_NOT_SHARED is every element, SHARED_AND_AURA none.
    bool SemiStructuredEMLinearElasticity::team_supported() const { return !mesh_is_distributed(*space->mesh()); }

    int SemiStructuredEMLinearElasticity::team_apply(const Team &team,
                                                     const real_t *const /*x*/,
                                                     const real_t *const h,
                                                     real_t *const       out,
                                                     const ElementScope  scope) {
        (void)team;
        if (scope == ElementScope::SHARED_AND_AURA) return SFEM_SUCCESS;
        return apply_blocks<true>(h, out);
    }

    int SemiStructuredEMLinearElasticity::value(const real_t * /*x*/, real_t *const /*out*/) {
        SFEM_ERROR("[Error] em:LinearElasticity::value NOT IMPLEMENTED!\n");
        return SFEM_FAILURE;
    }

    int SemiStructuredEMLinearElasticity::report(const real_t *const) { return SFEM_SUCCESS; }

    std::shared_ptr<Op> SemiStructuredEMLinearElasticity::clone() const {
        auto ret = std::make_shared<SemiStructuredEMLinearElasticity>(space);
        *ret     = *this;
        return ret;
    }

    void SemiStructuredEMLinearElasticity::set_value_in_block(const std::string &block_name,
                                                              const std::string &var_name,
                                                              const real_t       value) {
        domains->set_value_in_block(block_name, var_name, value);
        if ((var_name == "mu" || var_name == "lambda") && assemble(block_name) != SFEM_SUCCESS) {
            SFEM_ERROR("em:LinearElasticity: the element matrices failed\n");
        }
    }

}  // namespace sfem
