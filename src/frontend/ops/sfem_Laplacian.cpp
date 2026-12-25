#include "sfem_Laplacian.hpp"

#include "laplacian.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_MultiDomainOp.hpp"
#include "sfem_OpTracer.hpp"
#include "sfem_Parameters.hpp"
#include "sfem_add_scaled.hpp"
#include "sfem_defs.hpp"
#include "sfem_logger.hpp"
#include "sfem_team.h"
#include "smesh_glob.hpp"
#include "smesh_kernel_data.hpp"
#include "smesh_mesh.hpp"
#include "smesh_spaces.hpp"
#include "sstet4_laplacian.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

namespace sfem {

    namespace {

        smesh::block_idx_t block_id_for_domain(const smesh::Mesh &mesh, const smesh::Mesh::Block &block) {
            for (size_t i = 0; i < mesh.n_blocks(); i++) {
                if (mesh.block(i).get() == &block) {
                    return static_cast<smesh::block_idx_t>(i);
                }
            }
            SFEM_ERROR("Laplacian: mesh block pointer not found in mesh.blocks()");
            return 0;
        }

        /// Range into this domain's SoA only. Serial ALL/OWNED is the whole block;
        /// never a mesh-concatenated [0, n_elements()) that overruns later blocks.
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

        static real_t domain_diffusion(const OpDomain &domain) {
            if (!domain.parameters) {
                return real_t(1);
            }
            return domain.parameters->get_real_value("k", real_t(1));
        }

        static void laplacian_seed_diffusion(MultiDomainOp &m, const real_t k) {
            for (auto &kv : m.domains()) {
                kv.second.parameters->set_value("k", k);
            }
        }

        /// The kernels of these take one metric per (macro) element, made once.
        static bool laplacian_domain_uses_fff(const smesh::ElemType element_type) {
            if (smesh::is_semistructured_type(element_type)) {
                return smesh::is_hex_ss_family(element_type) || smesh::is_tet_ss_family(element_type);
            }

            return element_type == smesh::TET4 || element_type == smesh::TET10 || element_type == smesh::HEX8;
        }

        static bool laplacian_has_value_kernel(const smesh::ElemType element_type) {
            return element_type == smesh::TRI3 || element_type == smesh::TRI6 || element_type == smesh::TET4 ||
                   element_type == smesh::TET10;
        }

        /// Keeps the metric of the domain's elements times its coefficient `k`, six by six.
        static int laplacian_cache_metric(OpDomain &domain, const std::shared_ptr<smesh::Mesh> &mesh) {
            if (!laplacian_domain_uses_fff(domain.element_type)) {
                domain.user_data = nullptr;
                return SFEM_SUCCESS;
            }

            auto rows = laplacian_metric(mesh, block_id_for_domain(*mesh, *domain.block));
            if (!rows) return SFEM_FAILURE;

            const real_t            k      = domain_diffusion(domain);
            const ptrdiff_t         ne     = domain.block->n_elements();
            auto                    scaled = create_host_buffer<jacobian_t>(6 * ne);
            jacobian_t *const       out    = scaled->data();
            jacobian_t *const *const in     = rows->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t e = 0; e < ne; ++e) {
                for (int d = 0; d < 6; ++d) out[6 * e + d] = static_cast<jacobian_t>(k * in[d][e]);
            }
            domain.user_data = scaled;
            return SFEM_SUCCESS;
        }

        /// SoA view of [begin, begin+ne). begin==0 is the original columns (SS HEX nxe can be huge).
        idx_t **element_soa_view(idx_t **const elems,
                                 const int     nxe,
                                 const ptrdiff_t begin,
                                 idx_t        *stack_view[32],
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

        /// out += A u over the domain's elements in `range_in`: by the threads of the caller's
        /// region (TEAM, team_supported: no buffer made per call) or opening its own. The metric a domain
        /// keeps has its coefficient in it.
        template <bool TEAM>
        int laplacian_dispatch_domain_vector(const OpDomain     &domain,
                                             smesh::Mesh        &mesh,
                                             const real_t *const u,
                                             real_t *const       out,
                                             const ElementRange  range_in) {
            const ElementRange range = clamp_to_block(range_in, domain.block->n_elements());
            if (range.empty()) {
                return SFEM_SUCCESS;
            }

            const ptrdiff_t         ne    = range.size();
            idx_t **const           elems = domain.block->elements()->data();
            const int               nxe   = elem_num_nodes(domain.element_type);
            idx_t                  *stack_view[32];
            std::vector<idx_t *>    heap_view;
            idx_t **const           view  = element_soa_view(elems, nxe, range.begin, stack_view, heap_view);
            const real_t            k     = domain_diffusion(domain);

            if (domain.user_data) {
                auto fff = std::static_pointer_cast<Buffer<jacobian_t>>(domain.user_data);
                return SFEM_TEAM_KERNEL(TEAM, laplacian_apply_opt)(
                        domain.element_type, ne, view, fff->data() + 6 * range.begin, u, out);
            }

            if (k == real_t(1)) {
                return SFEM_TEAM_KERNEL(TEAM, laplacian_apply)(
                        domain.element_type, ne, mesh.n_nodes(), view, mesh.points()->data(), u, out);
            }
            if constexpr (TEAM) return SFEM_FAILURE;

            const ptrdiff_t n   = mesh.n_nodes();
            real_t         *tmp = (real_t *)calloc((size_t)n, sizeof(real_t));
            const int       err = laplacian_apply(domain.element_type, ne, n, view, mesh.points()->data(), u, tmp);
            for (ptrdiff_t i = 0; i < n; ++i) {
                out[i] += k * tmp[i];
            }
            free(tmp);
            return err;
        }

        int laplacian_value_domain_range(const OpDomain     &domain,
                                         smesh::Mesh        &mesh,
                                         const real_t *const x,
                                         real_t *const       out,
                                         const ElementRange  range_in) {
            const ElementRange range = clamp_to_block(range_in, domain.block->n_elements());
            if (range.empty()) {
                return SFEM_SUCCESS;
            }
            const ptrdiff_t         ne    = range.size();
            idx_t **const           elems = domain.block->elements()->data();
            const int               nxe   = elem_num_nodes(domain.element_type);
            idx_t                  *stack_view[32];
            std::vector<idx_t *>    heap_view;
            idx_t **const           view  = element_soa_view(elems, nxe, range.begin, stack_view, heap_view);
            const real_t            k     = domain_diffusion(domain);
            if (k == real_t(1)) {
                return laplacian_assemble_value(domain.element_type, ne, mesh.n_nodes(), view, mesh.points()->data(), x, out);
            }

            real_t    acc = 0;
            const int err =
                    laplacian_assemble_value(domain.element_type, ne, mesh.n_nodes(), view, mesh.points()->data(), x, &acc);
            *out += k * acc;
            return err;
        }

    }  // namespace

    class Laplacian::Impl {
    public:
        std::shared_ptr<FunctionSpace> space;
        std::shared_ptr<MultiDomainOp> domains;
        SharedBuffer<real_t>           product;  ///< of value(), made on first use
#if SFEM_PRINT_THROUGHPUT
        std::unique_ptr<OpTracer> op_profiler;
#endif
        explicit Impl(const std::shared_ptr<FunctionSpace> &sp) : space(sp) {
#if SFEM_PRINT_THROUGHPUT
            const std::string op_name = std::string("Laplacian[") + sfem::type_to_string(sp->element_type()) + "]::apply";
            op_profiler               = std::make_unique<OpTracer>(space, op_name);
#endif
        }

        void print_info() { domains->print_info(); }

        int iterate(const std::function<int(const OpDomain &)> &func) { return domains->iterate(func); }
    };

    inline ptrdiff_t Laplacian::n_dofs_domain() const { return impl_->space->n_dofs(); }

    inline ptrdiff_t Laplacian::n_dofs_image() const { return impl_->space->n_dofs(); }

    int Laplacian::initialize(const std::vector<std::string> &block_names) {
        SFEM_TRACE_SCOPE("Laplacian::initialize");
        impl_->domains = std::make_shared<MultiDomainOp>(impl_->space, block_names);
        if (impl_->domains->require_supported_types("Laplacian", laplacian_has_kernel) != SFEM_SUCCESS) {
            return SFEM_FAILURE;
        }
        laplacian_seed_diffusion(*impl_->domains, real_t(1));

        for (auto &n2d : impl_->domains->domains()) {
            if (laplacian_cache_metric(n2d.second, impl_->space->mesh()) != SFEM_SUCCESS) return SFEM_FAILURE;
        }

        return SFEM_SUCCESS;
    }

    std::unique_ptr<Op> Laplacian::create(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("Laplacian::create");

        assert(1 == space->block_size());

        return std::make_unique<Laplacian>(space);
    }

    std::shared_ptr<Op> Laplacian::lor(const std::shared_ptr<FunctionSpace> &space) {
        if (impl_->space->has_semi_structured_mesh() && is_semistructured_type(impl_->space->element_type())) {
            SMESH_ERROR("Laplacian::lor NOT IMPLEMENTED for semi-structured mesh!\n");
            return nullptr;
        }
        auto ret            = std::make_shared<Laplacian>(space);
        ret->impl_->domains = impl_->domains->lor(space, impl_->domains->block_names());
        ret->impl_->domains->copy_parameters(*impl_->domains);
        return ret;
    }

    std::shared_ptr<Op> Laplacian::derefine(const std::shared_ptr<FunctionSpace> &space) {
        SFEM_TRACE_SCOPE("Laplacian::derefine");

        // A level of a semi-structured mesh, or its coarsest, of standard elements (HEX8), which
        // MultiDomainOp::derefine would map with macro_base_elem.
        if (impl_->space->has_semi_structured_mesh() && is_semistructured_type(impl_->space->element_type())) {
            auto ret            = std::make_shared<Laplacian>(space);
            ret->impl_->domains = impl_->domains->on_level(space);
            for (auto &n2d : ret->impl_->domains->domains()) {
                if (laplacian_cache_metric(n2d.second, space->mesh()) != SFEM_SUCCESS) return nullptr;
            }
            return ret;
        }

        auto ret            = std::make_shared<Laplacian>(space);
        ret->impl_->domains = impl_->domains->derefine(space, impl_->domains->block_names());
        ret->impl_->domains->copy_parameters(*impl_->domains);
        return ret;
    }

    Laplacian::Laplacian(const std::shared_ptr<FunctionSpace> &space) : impl_(std::make_unique<Impl>(space)) {}

    Laplacian::~Laplacian() = default;

    int Laplacian::hessian_crs(const real_t *const  /*x*/,
                               const count_t *const /*rowptr*/,
                               const idx_t *const   /*colidx*/,
                               real_t *const        values) {
        SFEM_TRACE_SCOPE("Laplacian::hessian_crs");

        auto mesh  = impl_->space->mesh();
        auto graph = impl_->space->dof_to_dof_graph();

        return impl_->iterate([&](const OpDomain &domain) {
            // The entries of a semi-structured mesh are those of its micro elements.
            const auto type     = micro_element_type(domain.element_type);
            const int  n_micro  = micro_elements_per_element(domain.element_type);
            const bool semi     = is_semistructured_type(domain.element_type);
            auto       elements = domain.block->elements();
            return add_scaled(domain_diffusion(domain), graph->nnz(), values, [&](real_t *const out) {
                for (int m = 0; m < n_micro; ++m) {
                    auto      rows = semi ? micro_element_rows(domain.element_type, m, elements) : elements;
                    const int err  = laplacian_crs(type,
                                                  domain.block->n_elements(),
                                                  mesh->n_nodes(),
                                                  rows->data(),
                                                  mesh->points()->data(),
                                                  graph->rowptr()->data(),
                                                  graph->colidx()->data(),
                                                  out);
                    if (err != SFEM_SUCCESS) return err;
                }
                return int(SFEM_SUCCESS);
            });
        });
    }

    int Laplacian::hessian_crs_sym(const real_t *const  /*x*/,
                                   const count_t *const rowptr,
                                   const idx_t *const   colidx,
                                   real_t *const        diag_values,
                                   real_t *const        off_diag_values) {
        SFEM_TRACE_SCOPE("Laplacian::hessian_crs_sym");

        auto mesh = impl_->space->mesh();

        return impl_->iterate([&](const OpDomain &domain) {
            const real_t    k = domain_diffusion(domain);
            const ptrdiff_t n = mesh->n_nodes();
            return add_scaled(k, n, diag_values, [&](real_t *const diag) {
                return add_scaled(k, rowptr[n], off_diag_values, [&](real_t *const off_diag) {
                    return laplacian_crs_sym(domain.element_type,
                                             domain.block->n_elements(),
                                             n,
                                             domain.block->elements()->data(),
                                             mesh->points()->data(),
                                             rowptr,
                                             colidx,
                                             diag,
                                             off_diag);
                });
            });
        });
    }

    int Laplacian::hessian_diag(const real_t *const /*x*/, real_t *const values) {
        SFEM_TRACE_SCOPE("Laplacian::hessian_diag");

        auto mesh = impl_->space->mesh();
        const ptrdiff_t n = mesh->n_nodes();

        return impl_->iterate([&](const OpDomain &domain) {
            return add_scaled(domain_diffusion(domain), n, values, [&](real_t *const out) {
                return laplacian_diag(domain.element_type,
                                      domain.block->n_elements(),
                                      n,
                                      domain.block->elements()->data(),
                                      mesh->points()->data(),
                                      out);
            });
        });
    }

    int Laplacian::gradient(const real_t *const x, real_t *const out) {
        return gradient(x, out, ElementScope::ALL);
    }

    int Laplacian::apply(const real_t *const x, const real_t *const h, real_t *const out) {
        if (!team_supported()) return apply(x, h, out, ElementScope::ALL);
        SFEM_TRACE_SCOPE("Laplacian::apply");
        return op_team_region(*this, impl_->space->n_dofs(), [&](const Team &team) {
            return team_apply(team, x, h, out, ElementScope::ALL);
        });
    }

    int Laplacian::value(const real_t *x, real_t *const out) { return value(x, out, ElementScope::ALL); }

    int Laplacian::gradient(const real_t *const x, real_t *const out, const ElementScope scope) {
        auto mesh = impl_->space->mesh();
        return impl_->iterate([&](const OpDomain &domain) {
            return laplacian_dispatch_domain_vector<false>(domain, *mesh, x, out, domain_element_range(*mesh, domain, scope));
        });
    }

    int Laplacian::apply(const real_t *const /*x*/, const real_t *const h, real_t *const out, const ElementScope scope) {
        auto mesh = impl_->space->mesh();
        return impl_->iterate([&](const OpDomain &domain) {
            return laplacian_dispatch_domain_vector<false>(domain, *mesh, h, out, domain_element_range(*mesh, domain, scope));
        });
    }

    // Without a buffer made per call: the coefficient is one or in the metric the domain keeps.
    bool Laplacian::team_supported() const {
        for (const auto &kv : impl_->domains->domains()) {
            if (!kv.second.user_data && domain_diffusion(kv.second) != real_t(1)) return false;
        }
        return true;
    }

    int Laplacian::team_prepare() {
        impl_->domains->prepare_views();
        return SFEM_SUCCESS;
    }

    int Laplacian::team_apply(const Team &team,
                              const real_t *const /*x*/,
                              const real_t *const h,
                              real_t *const       out,
                              const ElementScope  scope) {
        (void)team;
        auto mesh = impl_->space->mesh();
        return impl_->iterate([&](const OpDomain &domain) {
            return laplacian_dispatch_domain_vector<true>(domain, *mesh, h, out, domain_element_range(*mesh, domain, scope));
        });
    }

    int Laplacian::value(const real_t *x, real_t *const out, const ElementScope scope) {
        auto mesh        = impl_->space->mesh();
        bool by_products = false;
        int  err         = impl_->iterate([&](const OpDomain &domain) {
            if (!laplacian_has_value_kernel(domain.element_type)) {
                by_products = true;
                return int(SFEM_SUCCESS);
            }
            return laplacian_value_domain_range(domain, *mesh, x, out, domain_element_range(*mesh, domain, scope));
        });
        if (err != SFEM_SUCCESS || !by_products) return err;

        // 1/2 x . (A x) of the elements without a kernel for it.
        const ptrdiff_t n = mesh->n_nodes();
        if (!impl_->product || ptrdiff_t(impl_->product->size()) != n) impl_->product = create_host_buffer<real_t>(n);
        real_t *const product = impl_->product->data();
#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n; ++i) product[i] = 0;
        err = impl_->iterate([&](const OpDomain &domain) {
            if (laplacian_has_value_kernel(domain.element_type)) return int(SFEM_SUCCESS);
            return laplacian_dispatch_domain_vector<false>(domain, *mesh, x, product, domain_element_range(*mesh, domain, scope));
        });
        if (err != SFEM_SUCCESS) return err;

        real_t energy = 0;
#pragma omp parallel for reduction(+ : energy) schedule(static)
        for (ptrdiff_t i = 0; i < n; ++i) energy += x[i] * product[i];
        *out += energy / 2;
        return SFEM_SUCCESS;
    }

    int Laplacian::report(const real_t *const) { return SFEM_SUCCESS; }

    void Laplacian::set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) {
        impl_->domains->set_value_in_block(block_name, var_name, value);
        if (var_name != "k") return;
        for (auto &kv : impl_->domains->domains()) {
            if (!kv.second.user_data || (!block_name.empty() && kv.first != block_name)) continue;
            if (laplacian_cache_metric(kv.second, impl_->space->mesh()) != SFEM_SUCCESS) {
                SFEM_ERROR("Laplacian: no metric for block %s\n", kv.first.c_str());
            }
        }
    }

    void Laplacian::override_element_types(const std::vector<smesh::ElemType> &element_types) {
        impl_->domains->override_element_types(element_types);
    }

    void Laplacian::set_option(const std::string & /*name*/, bool /*val*/) {}

    SharedBuffer<jacobian_t *> laplacian_metric(const std::shared_ptr<smesh::Mesh> &mesh, const smesh::block_idx_t block) {
        const auto type = mesh->element_type(block);
        if (!smesh::is_semistructured_type(type) || !smesh::is_tet_ss_family(type)) {
            auto fff = smesh::FFF::create_SoA(mesh, smesh::MEMORY_SPACE_HOST, block);
            return fff ? fff->fff_SoA() : nullptr;
        }
        const ptrdiff_t ne  = mesh->n_elements(block);
        auto            ret = create_host_buffer<jacobian_t>(6, ne);
        const int       err = sstet4_macro_fff_fill(
                smesh::semistructured_level(type), ne, mesh->elements(block)->data(), mesh->points()->data(), 1, ret->data());
        return err == SFEM_SUCCESS ? ret : nullptr;
    }

#ifdef SFEM_ENABLE_RYAML
    int laplacian_from_yaml(Op &op, const ryml::ConstNodeRef &node) {
        std::vector<std::string> names;
        if (node.has_child("blocks")) {
            for (auto block : node["blocks"].children()) {
                if (!block.has_child("name")) {
                    SFEM_ERROR("Laplacian: a block without a name\n");
                    return SFEM_FAILURE;
                }
                const auto name = block["name"].val();
                names.emplace_back(name.str, name.len);
            }
        }
        if (op.initialize(names) != SFEM_SUCCESS) return SFEM_FAILURE;

        const auto coefficient = [](const ryml::ConstNodeRef &from, const real_t otherwise) {
            real_t k = otherwise;
            if (from.has_child("kappa")) {
                from["kappa"].load(&k);
            } else if (from.has_child("k")) {
                from["k"].load(&k);
            }
            return k;
        };
        const real_t k = coefficient(node, 1);
        if (names.empty()) {
            if (k != 1) op.set_value_in_block("", "k", k);
            return SFEM_SUCCESS;
        }
        size_t i = 0;
        for (auto block : node["blocks"].children()) {
            const real_t own = coefficient(block, k);
            if (own != 1) op.set_value_in_block(names[i], "k", own);
            ++i;
        }
        return SFEM_SUCCESS;
    }

    std::shared_ptr<Op> Laplacian::create_from_yaml(const std::shared_ptr<FunctionSpace> &space, const ryml::ConstNodeRef &node) {
        SFEM_TRACE_SCOPE("Laplacian::create_from_yaml");
        auto ret = std::make_shared<Laplacian>(space);
        return laplacian_from_yaml(*ret, node) == SFEM_SUCCESS ? ret : nullptr;
    }
#endif  // SFEM_ENABLE_RYAML

}  // namespace sfem
