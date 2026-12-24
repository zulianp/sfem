#include "sfem_SemiStructuredEMLaplacian.hpp"
#include "sfem_team.h"

// C includes
#include "sshex8_laplacian.hpp"
#include "sshex8_stencil_element_matrix_apply.hpp"
#include "stencil3.hpp"

// C++ includes
#include "sfem_Laplacian.hpp"
#include "sfem_add_scaled.hpp"
#include "smesh_mesh.hpp"
#include "smesh_semistructured.hpp"

#include "smesh_glob.hpp"

#include <vector>

namespace sfem {

    namespace {

        static int require_sshex8_block(const char *const op_name, const smesh::Mesh &mesh, const size_t block_id) {
            const auto element_type = mesh.element_type(static_cast<smesh::block_idx_t>(block_id));
            if (!is_semistructured_type(element_type) || macro_base_elem(element_type) != smesh::PROTEUS_HEX8) {
                SFEM_ERROR("%s supports homogeneous SSHEX8 blocks\n", op_name);
                return SFEM_FAILURE;
            }

            return SFEM_SUCCESS;
        }
    }  // namespace

    std::unique_ptr<Op> SemiStructuredEMLaplacian::create(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("SemiStructuredEMLaplacian::create");

        assert(space->has_semi_structured_mesh());
        if (!space->has_semi_structured_mesh()) {
            fprintf(stderr,
                    "[Error] SemiStructuredEMLaplacian::create requires space with "
                    "semi_structured_mesh!\n");
            return nullptr;
        }

        assert(is_semistructured_type(space->element_type()));  // REMOVEME once generalized approach
        auto ret          = std::make_unique<SemiStructuredEMLaplacian>(space);
        ret->element_type = (smesh::ElemType)space->element_type();
        return ret;
    }

    SemiStructuredEMLaplacian::SemiStructuredEMLaplacian(const std::shared_ptr<FunctionSpace> &space) : space(space) {}

    SemiStructuredEMLaplacian::~SemiStructuredEMLaplacian() {
        if (SFEM_PRINT_THROUGHPUT && calls) {
            printf("SemiStructuredEMLaplacian[%d]::apply() called %ld times. Total: %g [s], "
                   "Avg: %g [s], TP %g [MDOF/s]\n",
                   smesh::semistructured_level(*space->mesh()),
                   calls,
                   total_time,
                   total_time / calls,
                   1e-6 * space->n_dofs() / (total_time / calls));
        }
    }

    std::shared_ptr<Op> SemiStructuredEMLaplacian::lor(const std::shared_ptr<FunctionSpace> & /*space*/) {
        SMESH_ERROR("SemiStructuredEMLaplacian::lor NOT IMPLEMENTED!\n");
        return nullptr;
    }

    std::shared_ptr<Op> SemiStructuredEMLaplacian::derefine(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("SemiStructuredEMLaplacian::derefine");

        if (space->has_semi_structured_mesh()) {
            auto ret          = std::make_shared<SemiStructuredEMLaplacian>(space);
            ret->element_type = element_type;
            ret->domains      = domains->on_level(space);
            // The matrices are the micro elements': they scale with the level.
            if (ret->assemble() != SFEM_SUCCESS) return nullptr;
            return ret;
        }

        auto ret = std::make_shared<Laplacian>(space);
        if (ret->initialize(domains->block_names()) != SFEM_SUCCESS) return nullptr;
        for (const auto &domain : domains->domains()) {
            ret->set_value_in_block(domain.first, "k", domain.second.parameters->require_real_value("k"));
        }
        return ret;
    }

    const char *SemiStructuredEMLaplacian::name() const { return "em:Laplacian"; }

    int SemiStructuredEMLaplacian::initialize(const std::vector<std::string> &block_names) {
        SFEM_TRACE_SCOPE("SemiStructuredEMLaplacian::initialize");

        domains = std::make_shared<MultiDomainOp>(space, block_names);
        domains->set_value_in_block("", "k", 1);
        return assemble();
    }

    int SemiStructuredEMLaplacian::assemble() {
        auto &ssm  = *space->mesh();
        auto  mesh = space->derefine(1)->mesh();

        const auto n_blocks = ssm.n_blocks();
        element_matrices.assign(n_blocks, nullptr);
        element_stencils.assign(n_blocks, nullptr);

        for (size_t b = 0; b < n_blocks; ++b) {
            const auto block_id = static_cast<smesh::block_idx_t>(b);
            const auto domain   = domains->domains().find(ssm.block(b)->name());
            if (domain == domains->domains().end()) {
                continue;
            }

            int err = require_sshex8_block(name(), ssm, b);
            if (err != SFEM_SUCCESS) {
                return err;
            }

            const ptrdiff_t nelements = mesh->n_elements(block_id);
            auto            matrix    = sfem::create_host_buffer<scalar_t>(nelements * 64);
            err                       = sshex8_laplacian_element_matrix(smesh::semistructured_level(ssm),
                                                                        nelements,
                                                                        mesh->n_nodes(),
                                                                        mesh->elements(block_id)->data(),
                                                                        mesh->points()->data(),
                                                                        matrix->data());
            if (err != SFEM_SUCCESS) {
                return err;
            }

            const real_t    k       = domain->second.parameters->require_real_value("k");
            auto            stencil = sfem::create_host_buffer<scalar_t>(nelements * 27);
            scalar_t *const A       = matrix->data();
#pragma omp parallel for
            for (ptrdiff_t e = 0; e < nelements; ++e) {
                for (int i = 0; i < 64; ++i) A[e * 64 + i] *= k;
                hex8_matrix_to_stencil(&A[e * 64], &stencil->data()[e * 27]);
            }

            element_matrices[b] = matrix;
            element_stencils[b] = stencil;
        }

        return SFEM_SUCCESS;
    }

    void SemiStructuredEMLaplacian::set_value_in_block(const std::string &block_name,
                                                       const std::string &var_name,
                                                       const real_t       value) {
        domains->set_value_in_block(block_name, var_name, value);
        if (var_name == "k" && assemble() != SFEM_SUCCESS) SFEM_ERROR("em:Laplacian: the element matrices failed\n");
    }

    int SemiStructuredEMLaplacian::hessian_crs(const real_t *const /*x*/,
                                               const count_t *const /*rowptr*/,
                                               const idx_t *const /*colidx*/,
                                               real_t *const /*values*/) {
        SFEM_ERROR("[Error] em:Laplacian::hessian_crs NOT IMPLEMENTED!\n");
        return SFEM_FAILURE;
    }

    int SemiStructuredEMLaplacian::hessian_diag(const real_t *const, real_t *const out) {
        SFEM_TRACE_SCOPE("SemiStructuredEMLaplacian::hessian_diag");

        auto &ssm = *space->mesh();
        int   err = SFEM_SUCCESS;
        for (size_t b = 0; b < element_matrices.size(); ++b) {
            if (!element_matrices[b]) {
                continue;
            }

            const auto   block_id = static_cast<smesh::block_idx_t>(b);
            const real_t k        = domains->domains().at(ssm.block(b)->name()).parameters->require_real_value("k");
            err                   = add_scaled(k, ssm.n_nodes(), out, [&](real_t *const diag) {
                return affine_sshex8_laplacian_diag(smesh::semistructured_level(ssm),
                                                    ssm.n_elements(block_id),
                                                    ssm.elements(block_id)->data(),
                                                    ssm.points()->data(),
                                                    diag);
            });
            if (err != SFEM_SUCCESS) {
                return err;
            }
        }

        return SFEM_SUCCESS;
    }

    int SemiStructuredEMLaplacian::gradient(const real_t *const /*x*/, real_t *const /*out*/) {
        SFEM_ERROR("[Error] em:Laplacian::gradient NOT IMPLEMENTED!\n");
        return SFEM_FAILURE;
    }

    template <bool TEAM>
    int SemiStructuredEMLaplacian::apply_blocks(const real_t *const h, real_t *const out) {
        assert(is_semistructured_type(element_type));  // REMOVEME once generalized approach

        int err = SFEM_SUCCESS;
        for (size_t b = 0; b < element_matrices.size(); ++b) {
            auto &matrix = element_matrices[b];
            if (!matrix) {
                continue;
            }

            if (element_stencils[b]) {
                err = SFEM_TEAM_KERNEL(TEAM, sshex8_stencil_element_matrix_apply_hyteg)(level,
                                                                                        block_views[b].n_elements,
                                                                                        block_views[b].elements,
                                                                                        matrix->data(),
                                                                                        element_stencils[b]->data(),
                                                                                        h,
                                                                                        out);
            } else {
                err = SFEM_TEAM_KERNEL(TEAM, sshex8_stencil_element_matrix_apply)(
                        level, block_views[b].n_elements, block_views[b].elements, matrix->data(), h, out);
            }
            if (err != SFEM_SUCCESS) {
                return err;
            }
        }
        return err;
    }

    int SemiStructuredEMLaplacian::apply(const real_t *const x, const real_t *const h, real_t *const out) {
        SFEM_TRACE_SCOPE("SemiStructuredEMLaplacian::apply");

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

    int SemiStructuredEMLaplacian::team_prepare() {
        block_views = block_elements(*space->mesh());
        level       = smesh::semistructured_level(*space->mesh());
        return SFEM_SUCCESS;
    }

    // A semi-structured mesh on one rank: OWNED_NOT_SHARED is every element, SHARED_AND_AURA none.
    bool SemiStructuredEMLaplacian::team_supported() const { return !mesh_is_distributed(*space->mesh()); }

    int SemiStructuredEMLaplacian::team_apply(const Team &team,
                                              const real_t *const /*x*/,
                                              const real_t *const h,
                                              real_t *const       out,
                                              const ElementScope  scope) {
        (void)team;
        if (scope == ElementScope::SHARED_AND_AURA) return SFEM_SUCCESS;
        return apply_blocks<true>(h, out);
    }

    int SemiStructuredEMLaplacian::value(const real_t * /*x*/, real_t *const /*out*/) {
        SFEM_ERROR("[Error] em:Laplacian::value NOT IMPLEMENTED!\n");
        return SFEM_FAILURE;
    }

    int SemiStructuredEMLaplacian::report(const real_t *const) { return SFEM_SUCCESS; }

    std::shared_ptr<Op> SemiStructuredEMLaplacian::clone() const {
        auto ret = std::make_shared<SemiStructuredEMLaplacian>(space);
        *ret     = *this;
        return ret;
    }

}  // namespace sfem
