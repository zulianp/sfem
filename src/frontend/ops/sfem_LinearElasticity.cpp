#include "sfem_LinearElasticity.hpp"

#include "linear_elasticity.hpp"
#include "sfem_team.h"
#include "sfem_FunctionSpace.hpp"
#include "sfem_GeneratedLinearElasticity_c_abi.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_OpTracer.hpp"
#include "sfem_Parameters.hpp"
#include "sfem_defs.hpp"
#include "sfem_logger.hpp"
#include "smesh_buffer.hpp"
#include "smesh_glob.hpp"
#include "smesh_kernel_data.hpp"
#include "smesh_mesh.hpp"
#include "smesh_spaces.hpp"
#include "smesh_ssquad4.hpp"
#include "smesh_ssquad4_mesh.hpp"
#include "sshex8_linear_elasticity.hpp"

#include "sfem_ElasticityParameters.hpp"
#include "sfem_ElementScope.hpp"

#include <algorithm>
#include <assert.h>
#include <functional>
#include <type_traits>
#include <vector>

namespace sfem {

    namespace {

        static void linear_elasticity_seed_material(MultiDomainOp &m, const real_t mu, const real_t lambda) {
            for (auto &kv : m.domains()) {
                kv.second.parameters->set_value("mu", mu);
                kv.second.parameters->set_value("lambda", lambda);
            }
        }

#ifdef SFEM_ENABLE_RYAML
        static bool yaml_read_real(const ryml::ConstNodeRef &node, const char *key, real_t &value) {
            if (!node.has_child(key)) {
                return false;
            }

            node[key].load(&value);
            return true;
        }

        static bool yaml_read_real_aliases(const ryml::ConstNodeRef &node,
                                           const char *const         keys[],
                                           const size_t              n_keys,
                                           real_t                   &value) {
            for (size_t i = 0; i < n_keys; i++) {
                if (yaml_read_real(node, keys[i], value)) {
                    return true;
                }
            }

            return false;
        }

        static std::string yaml_read_string(const ryml::ConstNodeRef &node) {
            const auto v = node.val();
            return std::string(v.str, v.len);
        }

        struct LinearElasticityParameters {
            real_t mu;
            real_t lambda;
        };

        static bool linear_elasticity_material_from_yaml(const ryml::ConstNodeRef        &node,
                                                         const LinearElasticityParameters base,
                                                         LinearElasticityParameters      &out) {
            static constexpr const char *mu_keys[]     = {"mu", "shear_modulus", "lame_second_parameter"};
            static constexpr const char *lambda_keys[] = {"lambda", "first_lame_parameter", "lame_first_parameter"};
            static constexpr const char *E_keys[]      = {"E", "youngs_modulus"};
            static constexpr const char *nu_keys[]     = {"nu", "poisson_ratio"};
            static constexpr const char *K_keys[]      = {"K", "bulk_modulus"};

            real_t mu = base.mu, lambda = base.lambda, E = 0, nu = 0, K = 0;

            const bool has_mu = yaml_read_real_aliases(node, mu_keys, sizeof(mu_keys) / sizeof(mu_keys[0]), mu);
            const bool has_lambda =
                    yaml_read_real_aliases(node, lambda_keys, sizeof(lambda_keys) / sizeof(lambda_keys[0]), lambda);
            const bool has_E  = yaml_read_real_aliases(node, E_keys, sizeof(E_keys) / sizeof(E_keys[0]), E);
            const bool has_nu = yaml_read_real_aliases(node, nu_keys, sizeof(nu_keys) / sizeof(nu_keys[0]), nu);
            const bool has_K  = yaml_read_real_aliases(node, K_keys, sizeof(K_keys) / sizeof(K_keys[0]), K);

            if (has_mu && has_lambda) {
                out = {mu, lambda};
                return true;
            }

            if (has_E && has_nu) {
                out = {ShearModulus(YoungsModulus(E), PoissonRatio(nu)).value,
                       LameFirstParameter(YoungsModulus(E), PoissonRatio(nu)).value};
                return true;
            }

            if (has_E && has_mu) {
                out = {mu, LameFirstParameter(YoungsModulus(E), ShearModulus(mu)).value};
                return true;
            }

            if (has_E && has_lambda) {
                out = {ShearModulus(YoungsModulus(E), LameFirstParameter(lambda)).value, lambda};
                return true;
            }

            if (has_nu && has_mu) {
                out = {mu, LameFirstParameter(PoissonRatio(nu), ShearModulus(mu)).value};
                return true;
            }

            if (has_nu && has_lambda) {
                out = {ShearModulus(PoissonRatio(nu), LameFirstParameter(lambda)).value, lambda};
                return true;
            }

            if (has_K && has_mu) {
                out = {mu, LameFirstParameter(BulkModulus(K), ShearModulus(mu)).value};
                return true;
            }

            if (has_K && has_lambda) {
                out = {ShearModulus(BulkModulus(K), LameFirstParameter(lambda)).value, lambda};
                return true;
            }

            if (has_K && has_E) {
                out = {ShearModulus(YoungsModulus(E), BulkModulus(K)).value,
                       LameFirstParameter(YoungsModulus(E), BulkModulus(K)).value};
                return true;
            }

            if (has_K && has_nu) {
                out = {ShearModulus(PoissonRatio(nu), BulkModulus(K)).value,
                       LameFirstParameter(PoissonRatio(nu), BulkModulus(K)).value};
                return true;
            }

            if (has_mu || has_lambda) {
                out = {mu, lambda};
                return true;
            }

            if (has_E || has_nu || has_K) {
                SFEM_ERROR("LinearElasticity::create_from_yaml requires two elastic constants to compute mu and lambda\n");
            }

            out = base;
            return false;
        }
#endif  // SFEM_ENABLE_RYAML

        smesh::block_idx_t block_id_for_domain(const smesh::Mesh &mesh, const smesh::Mesh::Block &block) {
            for (size_t i = 0; i < mesh.n_blocks(); i++) {
                if (mesh.block(i).get() == &block) {
                    return static_cast<smesh::block_idx_t>(i);
                }
            }
            SFEM_ERROR("LinearElasticity: mesh block pointer not found in mesh.blocks()");
            return 0;
        }

        bool domain_supports_adjugate_cache(const smesh::ElemType et) {
            return et == smesh::HEX8 ||
                   (sfem::is_semistructured_type(et) && smesh::is_hex_ss_family(et));
        }

        // A hex domain without the affine approximation: `initialize` caches the
        // macro Jacobians only for it, and the apply then takes the macro element's Jacobian at
        // every quadrature point -- so must its diagonals.
        bool isoparametric_hex(const OpDomain &domain) {
            return !domain.user_data &&
                   (domain.element_type == smesh::HEX8 ||
                    (sfem::is_semistructured_type(domain.element_type) && smesh::is_hex_ss_family(domain.element_type)));
        }

        /// What the isoparametric diagonals take of a hex domain: its level and its elements' nodes in
        /// lattice order. A plain HEX8 is one micro element.
        struct HexLattice {
            int     level;
            idx_t **elements;
            idx_t  *hex8[8];

            explicit HexLattice(const OpDomain &domain) : level(1), elements(domain.block->elements()->data()) {
                if (sfem::is_semistructured_type(domain.element_type)) {
                    level = smesh::semistructured_level(domain.element_type);
                    return;
                }
                static const int corner[8] = {0, 1, 3, 2, 4, 5, 7, 6};
                for (int i = 0; i < 8; ++i) hex8[i] = elements[corner[i]];
                elements = hex8;
            }
            HexLattice(const HexLattice &)            = delete;
            HexLattice &operator=(const HexLattice &) = delete;
        };

        /// The hand-written matrices take one Jacobian per element, which is not the product of an
        /// isoparametric domain.
        bool refuses_isoparametric_matrix(const OpDomain &domain, const char *const what) {
            if (!isoparametric_hex(domain)) return false;
            fprintf(stderr,
                    "LinearElasticity: the %s assembly of %s takes one Jacobian per element; without ASSUME_AFFINE use "
                    "GeneratedLinearElasticity\n",
                    what,
                    smesh::type_to_string(domain.element_type));
            return true;
        }

        ElementRange domain_element_range(const smesh::Mesh &mesh, const OpDomain &domain, const ElementScope scope) {
            if (!mesh_is_distributed(mesh)) {
                if (scope == ElementScope::SHARED_AND_AURA) {
                    return {0, 0};
                }
                return {0, domain.block->n_elements()};
            }
            const smesh::block_idx_t b = block_id_for_domain(mesh, *domain.block);
            return element_range(mesh, b, scope);
        }

        ElementRange clamp_to_block(const ElementRange range, const ptrdiff_t n_block) {
            const ptrdiff_t begin = std::max(range.begin, ptrdiff_t(0));
            const ptrdiff_t end   = std::min(range.end, n_block);
            if (begin >= end) {
                return {0, 0};
            }
            return {begin, end};
        }

        idx_t **element_soa_view(idx_t **const        elems,
                                 const int            nxe,
                                 const ptrdiff_t      begin,
                                 idx_t               *stack_view[32],
                                 std::vector<idx_t *> &heap_view) {
            if (begin == 0) {
                return elems;
            }
            if (nxe <= 32) {
                for (int v = 0; v < nxe; ++v) {
                    stack_view[v] = elems[v] + begin;
                }
                return stack_view;
            }
            heap_view.resize((size_t)nxe);
            for (int v = 0; v < nxe; ++v) {
                heap_view[v] = elems[v] + begin;
            }
            return heap_view.data();
        }

        static bool is_quad_ss_linear_elasticity(const smesh::ElemType et) {
            return sfem::is_semistructured_type(et) && smesh::is_quad_ss_family(et);
        }

        static auto expand_ssquad_to_quad4(const smesh::ElemType      element_type,
                                           const ptrdiff_t            nelements,
                                           idx_t **const              elements) {
            const int       level  = smesh::semistructured_level(element_type);
            const ptrdiff_t nmicro = nelements * static_cast<ptrdiff_t>(smesh::ssquad4_txe(level));
            auto            q4     = smesh::create_host_buffer<idx_t>(4, nmicro);
            if (nmicro > 0) {
                smesh::ssquad4_to_standard_quad4_mesh(level, nelements, elements, q4->data());
            }
            return q4;
        }

        template <typename Scalar>
        static int linear_elasticity_quad_ss_apply_aos(const smesh::ElemType element_type,
                                                       const ptrdiff_t       nelements,
                                                       const ptrdiff_t       nnodes,
                                                       idx_t **const         elements,
                                                       geom_t **const        points,
                                                       const Scalar          mu,
                                                       const Scalar          lambda,
                                                       const Scalar *const   u,
                                                       Scalar *const         values) {
            auto            q4     = expand_ssquad_to_quad4(element_type, nelements, elements);
            const ptrdiff_t nmicro = q4->extent(1);
            if (nmicro == 0) {
                return SFEM_SUCCESS;
            }
            const geom_t *const *pts = const_cast<const geom_t *const *>(points);
            // One entry point, told at run time which scalar it is handed.  It
            // used to be two symbols chosen by `if constexpr`; the generated C
            // ABI now carries the type as a `smesh::PrimitiveType` and takes the
            // buffers as `void *`, so the branch is gone rather than hidden.
            return linear_elasticity_apply_2d_i_msoa(smesh::QUAD4,
                                                                     smesh::TypeToEnum<Scalar>::value(),
                                                                     nmicro,
                                                                     nnodes,
                                                                     q4->data(),
                                                                     pts,
                                                                     lambda,
                                                                     mu,
                                                                     2,
                                                                     &u[0],
                                                                     &u[1],
                                                                     2,
                                                                     &values[0],
                                                                     &values[1]);
        }

        template <typename Scalar>
        static int linear_elasticity_quad_ss_block_diag_sym_aos(const smesh::ElemType element_type,
                                                                const ptrdiff_t       nelements,
                                                                const ptrdiff_t       nnodes,
                                                                idx_t **const         elements,
                                                                geom_t **const        points,
                                                                const Scalar          mu,
                                                                const Scalar          lambda,
                                                                Scalar *const         values) {
            auto            q4     = expand_ssquad_to_quad4(element_type, nelements, elements);
            const ptrdiff_t nmicro = q4->extent(1);
            if (nmicro == 0) {
                return SFEM_SUCCESS;
            }
            const geom_t *const *pts = const_cast<const geom_t *const *>(points);
            return linear_elasticity_hessian_block_diag_sym_2d_i_msoa(
                    smesh::QUAD4,
                    smesh::TypeToEnum<Scalar>::value(),
                    nmicro,
                    nnodes,
                    q4->data(),
                    pts,
                    lambda,
                    mu,
                    values);
        }

        /// out += A h over the domain's elements in `range_in`: by the threads of the caller's
        /// region (TEAM, team_supported: no buffer made per call) or opening its own. The kernels'
        /// trace scopes are the plain path's: none may open inside a region.
        template <bool TEAM>
        int linear_elasticity_dispatch_domain_vector(const OpDomain     &domain,
                                                     smesh::Mesh        &mesh,
                                                     const real_t        mu,
                                                     const real_t        lambda,
                                                     const real_t *const h,
                                                     real_t *const       out,
                                                     const ElementRange  range_in) {
            const ElementRange range = clamp_to_block(range_in, domain.block->n_elements());
            if (range.empty()) {
                return SFEM_SUCCESS;
            }

            auto                block        = domain.block;
            auto                element_type = domain.element_type;
            const ptrdiff_t     ne           = range.size();
            idx_t **const       elems        = block->elements()->data();
            const int           nxe          = elem_num_nodes(element_type);
            idx_t              *stack_view[32];
            std::vector<idx_t *> heap_view;
            idx_t **const       view         = element_soa_view(elems, nxe, range.begin, stack_view, heap_view);

            if (is_quad_ss_linear_elasticity(element_type)) {
                // The micro quadrilaterals are expanded for the call.
                if constexpr (TEAM) return SFEM_FAILURE;
                return linear_elasticity_quad_ss_apply_aos(element_type,
                                                           ne,
                                                           mesh.n_nodes(),
                                                           view,
                                                           mesh.points()->data(),
                                                           mu,
                                                           lambda,
                                                           h,
                                                           out);
            }
            if (domain.user_data) {
                auto             jac = std::static_pointer_cast<smesh::JacobianAdjugateAndDeterminant>(domain.user_data);
                const geom_t    *det = jac->jacobian_determinant()->data() + range.begin;
                if (element_type == smesh::HEX8) {
                    jacobian_t *adj_rows[9];
                    auto        adj = jac->jacobian_adjugate_SoA()->data();
                    if (range.begin != 0) {
                        for (int i = 0; i < 9; ++i) {
                            adj_rows[i] = adj[i] + range.begin;
                        }
                        adj = adj_rows;
                    }
                    return SFEM_TEAM_KERNEL(TEAM, linear_elasticity_apply_adjugate_soa)(element_type,
                                                                ne,
                                                                mesh.n_nodes(),
                                                                view,
                                                                mesh.points()->data(),
                                                                adj,
                                                                det,
                                                                mu,
                                                                lambda,
                                                                h,
                                                                out);
                }
                constexpr ptrdiff_t adjugate_size = 9;
                return SFEM_TEAM_KERNEL(TEAM, linear_elasticity_apply_adjugate_aos)(element_type,
                                                            ne,
                                                            mesh.n_nodes(),
                                                            view,
                                                            mesh.points()->data(),
                                                            jac->jacobian_adjugate_AoS()->data() + range.begin * adjugate_size,
                                                            det,
                                                            mu,
                                                            lambda,
                                                            h,
                                                            out);
            }
            return SFEM_TEAM_KERNEL(TEAM, linear_elasticity_apply_aos)(element_type,
                                               ne,
                                               mesh.n_nodes(),
                                               view,
                                               mesh.points()->data(),
                                               mu,
                                               lambda,
                                               h,
                                               out);
        }

    }  // namespace

    class LinearElasticity::Impl {
    public:
        std::shared_ptr<FunctionSpace> space;  ///< Function space for the operator
        std::shared_ptr<MultiDomainOp> domains;

        bool use_affine_approximation{true};

#if SFEM_PRINT_THROUGHPUT
        std::unique_ptr<OpTracer> op_profiler;
#endif
        Impl(const std::shared_ptr<FunctionSpace> &space) : space(space) {
#if SFEM_PRINT_THROUGHPUT
            op_profiler = std::make_unique<OpTracer>(space, "LinearElasticity::apply");
#endif
        }
        ~Impl() {}

        void print_info() { domains->print_info(); }

        int iterate(const std::function<int(const OpDomain &)> &func) { return domains->iterate(func); }
    };

    ptrdiff_t LinearElasticity::n_dofs_domain() const { return impl_->space->n_dofs(); }

    ptrdiff_t LinearElasticity::n_dofs_image() const { return impl_->space->n_dofs(); }

    int LinearElasticity::initialize(const std::vector<std::string> &block_names) {
        SFEM_TRACE_SCOPE("LinearElasticity::initialize");
        impl_->domains = std::make_shared<MultiDomainOp>(impl_->space, block_names);
        if (impl_->domains->require_supported_types("LinearElasticity", linear_elasticity_has_kernel) != SFEM_SUCCESS) {
            return SFEM_FAILURE;
        }

        real_t SFEM_SHEAR_MODULUS        = 1;
        real_t SFEM_FIRST_LAME_PARAMETER = 1;
        SFEM_READ_ENV(SFEM_SHEAR_MODULUS, atof);
        SFEM_READ_ENV(SFEM_FIRST_LAME_PARAMETER, atof);
        linear_elasticity_seed_material(*impl_->domains, SFEM_SHEAR_MODULUS, SFEM_FIRST_LAME_PARAMETER);

        auto mesh = impl_->space->mesh();

        for (auto &n2d : impl_->domains->domains()) {
            OpDomain &domain = n2d.second;
            if (!domain_supports_adjugate_cache(domain.element_type)) {
                continue;
            }
            if (!impl_->use_affine_approximation) {
                continue;
            }

            const smesh::block_idx_t block_id = block_id_for_domain(*mesh, *domain.block);
            std::shared_ptr<smesh::JacobianAdjugateAndDeterminant> jac;
            if (domain.element_type == smesh::HEX8) {
                jac = smesh::JacobianAdjugateAndDeterminant::create_SoA(mesh, smesh::MEMORY_SPACE_HOST, block_id);
            } else {
                jac = smesh::JacobianAdjugateAndDeterminant::create_AoS(mesh, smesh::MEMORY_SPACE_HOST, block_id);
            }
            if (!jac) {
                return SFEM_FAILURE;
            }

            domain.user_data = std::static_pointer_cast<void>(jac);
        }

        return SFEM_SUCCESS;
    }

    std::unique_ptr<Op> LinearElasticity::create(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("LinearElasticity::create");

        auto ret = std::make_unique<LinearElasticity>(space);

        int SFEM_HEX8_ASSUME_AFFINE = ret->impl_->use_affine_approximation ? 1 : 0;
        SFEM_READ_ENV(SFEM_HEX8_ASSUME_AFFINE, atoi);
        ret->impl_->use_affine_approximation = SFEM_HEX8_ASSUME_AFFINE;

        return ret;
    }

    std::shared_ptr<Op> LinearElasticity::lor(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("LinearElasticity::lor");

        if (impl_->space->has_semi_structured_mesh() && sfem::is_semistructured_type(impl_->space->element_type())) {
            SMESH_ERROR("LinearElasticity::lor NOT IMPLEMENTED for semi-structured mesh!\n");
            return nullptr;
        }

        // FIXME: Must work for all element types and multi-block

        auto ret            = std::make_shared<LinearElasticity>(space);
        ret->impl_->domains = impl_->domains->lor(space, impl_->domains->block_names());
        ret->impl_->domains->copy_parameters(*impl_->domains);
        ret->impl_->use_affine_approximation = impl_->use_affine_approximation;
        return ret;
    }

    std::shared_ptr<Op> LinearElasticity::derefine(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("LinearElasticity::derefine");

        if (space->has_semi_structured_mesh() && sfem::is_semistructured_type(space->element_type())) {
            auto ret = std::make_shared<LinearElasticity>(space);
            ret->initialize(impl_->domains->block_names());
            ret->impl_->domains->copy_parameters(*impl_->domains);
            ret->set_option("ASSUME_AFFINE", impl_->use_affine_approximation);
            return ret;
        }

        if (impl_->space->has_semi_structured_mesh() && sfem::is_semistructured_type(impl_->space->element_type()) &&
            !sfem::is_semistructured_type(space->element_type())) {
            auto ret = std::make_shared<LinearElasticity>(space);
            ret->initialize(impl_->domains->block_names());
            ret->impl_->domains->copy_parameters(*impl_->domains);
            ret->set_option("ASSUME_AFFINE", impl_->use_affine_approximation);
            return ret;
        }

        // FIXME: Must work for all element types and multi-block

        auto ret            = std::make_shared<LinearElasticity>(space);
        ret->impl_->domains = impl_->domains->derefine(space, impl_->domains->block_names());
        ret->impl_->domains->copy_parameters(*impl_->domains);
        ret->impl_->use_affine_approximation = impl_->use_affine_approximation;
        return ret;
    }

    LinearElasticity::LinearElasticity(const std::shared_ptr<FunctionSpace> &space) : impl_(std::make_unique<Impl>(space)) {
        // Initialize with empty block names to include all blocks
        // initialize({});
    }

    LinearElasticity::~LinearElasticity() = default;

    int LinearElasticity::hessian_crs(const real_t *const  /*x*/,
                                      const count_t *const /*rowptr*/,
                                      const idx_t *const   /*colidx*/,
                                      real_t *const        values) {
        SFEM_TRACE_SCOPE("LinearElasticity::hessian_crs");

        auto mesh  = impl_->space->mesh();
        auto graph = impl_->space->node_to_node_graph();

        return impl_->iterate([&](const OpDomain &domain) {
            auto block        = domain.block;
            auto lambda       = domain.parameters->require_real_value("lambda");
            auto mu           = domain.parameters->require_real_value("mu");
            auto element_type = domain.element_type;

            if (refuses_isoparametric_matrix(domain, "CRS")) return SFEM_FAILURE;

            return linear_elasticity_crs_aos(element_type,
                                             block->n_elements(),
                                             mesh->n_nodes(),
                                             block->elements()->data(),
                                             mesh->points()->data(),
                                             mu,
                                             lambda,
                                             graph->rowptr()->data(),
                                             graph->colidx()->data(),
                                             values);
        });
    }

    int LinearElasticity::hessian_bsr(const real_t *const  /*x*/,
                                      const count_t *const /*rowptr*/,
                                      const idx_t *const   /*colidx*/,
                                      real_t *const        values) {
        SFEM_TRACE_SCOPE("LinearElasticity::hessian_bsr");

        auto mesh  = impl_->space->mesh();
        auto graph = impl_->space->node_to_node_graph();

        return impl_->iterate([&](const OpDomain &domain) {
            auto block        = domain.block;
            auto lambda       = domain.parameters->require_real_value("lambda");
            auto mu           = domain.parameters->require_real_value("mu");
            auto element_type = domain.element_type;

            if (refuses_isoparametric_matrix(domain, "BSR")) return SFEM_FAILURE;

            return linear_elasticity_bsr(element_type,
                                         block->n_elements(),
                                         mesh->n_nodes(),
                                         block->elements()->data(),
                                         mesh->points()->data(),
                                         mu,
                                         lambda,
                                         graph->rowptr()->data(),
                                         graph->colidx()->data(),
                                         values);
        });
    }

    int LinearElasticity::hessian_bcrs_sym(const real_t *const  /*x*/,
                                           const count_t *const /*rowptr*/,
                                           const idx_t *const   /*colidx*/,
                                           const ptrdiff_t      block_stride,
                                           real_t **const       diag_values,
                                           real_t **const       off_diag_values) {
        SFEM_TRACE_SCOPE("LinearElasticity::hessian_bcrs_sym");

        auto mesh  = impl_->space->mesh();
        auto graph = impl_->space->mesh()->node_to_node_graph_upper_triangular();

        return impl_->iterate([&](const OpDomain &domain) {
            auto block        = domain.block;
            auto lambda       = domain.parameters->require_real_value("lambda");
            auto mu           = domain.parameters->require_real_value("mu");
            auto element_type = domain.element_type;

            if (refuses_isoparametric_matrix(domain, "symmetric BSR")) return SFEM_FAILURE;

            return linear_elasticity_bcrs_sym(element_type,
                                              block->n_elements(),
                                              mesh->n_nodes(),
                                              block->elements()->data(),
                                              mesh->points()->data(),
                                              mu,
                                              lambda,
                                              graph->rowptr()->data(),
                                              graph->colidx()->data(),
                                              block_stride,
                                              diag_values,
                                              off_diag_values);
        });
    }

    bool LinearElasticity::hessian_block_diag_sym_supported() const {
        if (!impl_->domains) return false;
        for (const auto &d : impl_->domains->domains()) {
            const auto element_type = d.second.element_type;
            if (!is_quad_ss_linear_elasticity(element_type) && element_type != smesh::TET10 &&
                !linear_elasticity_block_diag_sym_supported(element_type)) {
                return false;
            }
        }
        return true;
    }

    int LinearElasticity::hessian_block_diag_sym(const real_t *const /*x*/, real_t *const values) {
        SFEM_TRACE_SCOPE("LinearElasticity::hessian_block_diag_sym");

        auto mesh = impl_->space->mesh();

        return impl_->iterate([&](const OpDomain &domain) {
            auto block        = domain.block;
            auto lambda       = domain.parameters->require_real_value("lambda");
            auto mu           = domain.parameters->require_real_value("mu");
            auto element_type = domain.element_type;

            if (is_quad_ss_linear_elasticity(element_type)) {
                return linear_elasticity_quad_ss_block_diag_sym_aos(element_type,
                                                                    block->n_elements(),
                                                                    mesh->n_nodes(),
                                                                    block->elements()->data(),
                                                                    mesh->points()->data(),
                                                                    mu,
                                                                    lambda,
                                                                    values);
            }

            if (isoparametric_hex(domain)) {
                const HexLattice hex(domain);
                return sshex8_linear_elasticity_block_diag_sym(hex.level,
                                                               block->n_elements(),
                                                               mesh->n_nodes(),
                                                               hex.elements,
                                                               mesh->points()->data(),
                                                               mu,
                                                               lambda,
                                                               6,
                                                               &values[0],
                                                               &values[1],
                                                               &values[2],
                                                               &values[3],
                                                               &values[4],
                                                               &values[5]);
            }

            if (element_type == smesh::TET10) {
                return linear_elasticity_hessian_block_diag_sym_3d_i_msoa(element_type,
                                                                          smesh::TypeToEnum<real_t>::value(),
                                                                          block->n_elements(),
                                                                          mesh->n_nodes(),
                                                                          block->elements()->data(),
                                                                          const_cast<const geom_t *const *>(mesh->points()->data()),
                                                                          lambda,
                                                                          mu,
                                                                          values);
            }

            return linear_elasticity_block_diag_sym_aos(element_type,
                                                        block->n_elements(),
                                                        mesh->n_nodes(),
                                                        block->elements()->data(),
                                                        mesh->points()->data(),
                                                        mu,
                                                        lambda,
                                                        values);
        });
    }

    int LinearElasticity::hessian_block_diag_sym_soa(const real_t *const /*x*/, real_t **const values) {
        SFEM_TRACE_SCOPE("LinearElasticity::hessian_block_diag_sym_soa");

        auto mesh = impl_->space->mesh();

        return impl_->iterate([&](const OpDomain &domain) {
            auto block        = domain.block;
            auto lambda       = domain.parameters->require_real_value("lambda");
            auto mu           = domain.parameters->require_real_value("mu");
            auto element_type = domain.element_type;

            if (isoparametric_hex(domain)) {
                const HexLattice hex(domain);
                return sshex8_linear_elasticity_block_diag_sym(hex.level,
                                                               block->n_elements(),
                                                               mesh->n_nodes(),
                                                               hex.elements,
                                                               mesh->points()->data(),
                                                               mu,
                                                               lambda,
                                                               1,
                                                               values[0],
                                                               values[1],
                                                               values[2],
                                                               values[3],
                                                               values[4],
                                                               values[5]);
            }

            return linear_elasticity_block_diag_sym_soa(element_type,
                                                        block->n_elements(),
                                                        mesh->n_nodes(),
                                                        block->elements()->data(),
                                                        mesh->points()->data(),
                                                        mu,
                                                        lambda,
                                                        values);
        });
    }

    int LinearElasticity::hessian_diag(const real_t *const, real_t *const out) {
        SFEM_TRACE_SCOPE("LinearElasticity::hessian_diag");

        auto mesh = impl_->space->mesh();

        return impl_->iterate([&](const OpDomain &domain) {
            auto block        = domain.block;
            auto lambda       = domain.parameters->require_real_value("lambda");
            auto mu           = domain.parameters->require_real_value("mu");
            auto element_type = domain.element_type;

            if (isoparametric_hex(domain)) {
                const HexLattice hex(domain);
                return sshex8_linear_elasticity_diag(hex.level,
                                                     block->n_elements(),
                                                     mesh->n_nodes(),
                                                     hex.elements,
                                                     mesh->points()->data(),
                                                     mu,
                                                     lambda,
                                                     3,
                                                     &out[0],
                                                     &out[1],
                                                     &out[2]);
            }

            return linear_elasticity_assemble_diag_aos(element_type,
                                                       block->n_elements(),
                                                       mesh->n_nodes(),
                                                       block->elements()->data(),
                                                       mesh->points()->data(),
                                                       mu,
                                                       lambda,
                                                       out);
        });
    }

    int LinearElasticity::gradient(const real_t *const x, real_t *const out) {
        return gradient(x, out, ElementScope::ALL);
    }

    int LinearElasticity::apply(const real_t *const x, const real_t *const h, real_t *const out) {
        SFEM_TRACE_SCOPE("LinearElasticity::apply");
        SFEM_OP_CAPTURE();
        if (!team_supported()) return apply(x, h, out, ElementScope::ALL);
        return op_team_region(*this, impl_->space->n_dofs(), [&](const Team &team) {
            return team_apply(team, x, h, out, ElementScope::ALL);
        });
    }

    // Without a buffer made per call: every element but the semi-structured quadrilaterals,
    // whose micro elements are expanded for each product.
    bool LinearElasticity::team_supported() const {
        for (const auto &kv : impl_->domains->domains()) {
            if (is_quad_ss_linear_elasticity(kv.second.element_type)) return false;
        }
        return true;
    }

    int LinearElasticity::team_prepare() {
        impl_->domains->prepare_views();
        return SFEM_SUCCESS;
    }

    int LinearElasticity::team_apply(const Team &team,
                                     const real_t *const /*x*/,
                                     const real_t *const h,
                                     real_t *const       out,
                                     const ElementScope  scope) {
        (void)team;
        auto mesh = impl_->space->mesh();
        return impl_->iterate([&](const OpDomain &domain) {
            auto lambda = domain.parameters->require_real_value("lambda");
            auto mu     = domain.parameters->require_real_value("mu");
            return linear_elasticity_dispatch_domain_vector<true>(
                    domain, *mesh, mu, lambda, h, out, domain_element_range(*mesh, domain, scope));
        });
    }

    int LinearElasticity::gradient(const real_t *const x, real_t *const out, const ElementScope scope) {
        SFEM_TRACE_SCOPE("LinearElasticity::gradient");

        auto mesh = impl_->space->mesh();
        return impl_->iterate([&](const OpDomain &domain) {
            auto lambda = domain.parameters->require_real_value("lambda");
            auto mu     = domain.parameters->require_real_value("mu");
            return linear_elasticity_dispatch_domain_vector<false>(
                    domain, *mesh, mu, lambda, x, out, domain_element_range(*mesh, domain, scope));
        });
    }

    int LinearElasticity::apply(const real_t *const /*x*/,
                                const real_t *const h,
                                real_t *const       out,
                                const ElementScope  scope) {
        auto mesh = impl_->space->mesh();
        return impl_->iterate([&](const OpDomain &domain) {
            auto lambda = domain.parameters->require_real_value("lambda");
            auto mu     = domain.parameters->require_real_value("mu");
            return linear_elasticity_dispatch_domain_vector<false>(
                    domain, *mesh, mu, lambda, h, out, domain_element_range(*mesh, domain, scope));
        });
    }

    int LinearElasticity::value(const real_t *x, real_t *const out) {
        SFEM_TRACE_SCOPE("LinearElasticity::value");

        auto mesh = impl_->space->mesh();
        return impl_->iterate([&](const OpDomain &domain) {
            auto lambda = domain.parameters->require_real_value("lambda");
            auto mu     = domain.parameters->require_real_value("mu");

            return linear_elasticity_assemble_value_aos(domain.element_type,
                                                        domain.block->n_elements(),
                                                        mesh->n_nodes(),
                                                        domain.block->elements()->data(),
                                                        mesh->points()->data(),
                                                        mu,
                                                        lambda,
                                                        x,
                                                        out);
            return SFEM_FAILURE;
        });
    }

    int LinearElasticity::value_steps(const real_t       *x,
                                      const real_t       *h,
                                      const int           nsteps,
                                      const real_t *const steps,
                                      real_t *const       out) {
        SFEM_TRACE_SCOPE("LinearElasticity::value_steps");
        auto mesh = impl_->space->mesh();
        return impl_->iterate([&](const OpDomain &domain) {
            auto lambda = domain.parameters->require_real_value("lambda");
            auto mu     = domain.parameters->require_real_value("mu");
            return linear_elasticity_objective_steps_aos(domain.element_type,
                                                         domain.block->n_elements(),
                                                         1,
                                                         mesh->n_nodes(),
                                                         domain.block->elements()->data(),
                                                         mesh->points()->data(),
                                                         mu,
                                                         lambda,
                                                         x,
                                                         h,
                                                         nsteps,
                                                         steps,
                                                         out);
        });
    }

    int LinearElasticity::report(const real_t *const) { return SFEM_SUCCESS; }

    std::shared_ptr<Op> LinearElasticity::clone() const {
        auto ret                             = std::make_shared<LinearElasticity>(impl_->space);
        ret->impl_->domains                  = impl_->domains;
        ret->impl_->use_affine_approximation = impl_->use_affine_approximation;
        return ret;
    }

    void LinearElasticity::set_option(const std::string &name, bool val) {
        if (name == "ASSUME_AFFINE") {
            impl_->use_affine_approximation = val;
        }
    }

    void LinearElasticity::set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) {
        impl_->domains->set_value_in_block(block_name, var_name, value);
    }

    void LinearElasticity::override_element_types(const std::vector<smesh::ElemType> &element_types) {
        impl_->domains->override_element_types(element_types);
    }

#ifdef SFEM_ENABLE_RYAML
    std::shared_ptr<Op> LinearElasticity::create_from_yaml(const std::shared_ptr<FunctionSpace> &space,
                                                           const ryml::ConstNodeRef             &node) {
        auto ret = std::make_shared<LinearElasticity>(space);

        std::vector<std::string> block_names;
        if (node.has_child("blocks")) {
            auto blocks = node["blocks"];
            block_names.reserve(blocks.num_children());
            for (auto block : blocks.children()) {
                if (block.has_child("name")) {
                    block_names.push_back(yaml_read_string(block["name"]));
                }
            }
        }

        if (ret->initialize(block_names) != SFEM_SUCCESS) {
            return nullptr;
        }

        LinearElasticityParameters params{
                ret->impl_->domains->domains().begin()->second.parameters->require_real_value("mu"),
                ret->impl_->domains->domains().begin()->second.parameters->require_real_value("lambda")};

        LinearElasticityParameters default_params = params;
        if (linear_elasticity_material_from_yaml(node, params, default_params)) {
            linear_elasticity_seed_material(*ret->impl_->domains, default_params.mu, default_params.lambda);
        }

        if (node.has_child("ASSUME_AFFINE")) {
            int assume_affine = ret->impl_->use_affine_approximation ? 1 : 0;
            node["ASSUME_AFFINE"].load(&assume_affine);
            ret->impl_->use_affine_approximation = assume_affine != 0;
        } else if (node.has_child("assume_affine")) {
            int assume_affine = ret->impl_->use_affine_approximation ? 1 : 0;
            node["assume_affine"].load(&assume_affine);
            ret->impl_->use_affine_approximation = assume_affine != 0;
        }

        if (node.has_child("blocks")) {
            for (auto block : node["blocks"].children()) {
                if (!block.has_child("name")) {
                    continue;
                }

                const std::string block_name = yaml_read_string(block["name"]);

                LinearElasticityParameters block_params = default_params;
                if (linear_elasticity_material_from_yaml(block, default_params, block_params)) {
                    ret->set_value_in_block(block_name, "mu", block_params.mu);
                    ret->set_value_in_block(block_name, "lambda", block_params.lambda);
                }
            }
        }

        return ret;
    }
#endif  // SFEM_ENABLE_RYAML

}  // namespace sfem


