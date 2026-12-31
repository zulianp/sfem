#include "sfem_MultiDomainOp.hpp"

#include "sfem_FunctionSpace.hpp"
#include "sfem_NodeSharing.hpp"
#include "hierarchy/sstet4/smesh_sstet4_transfer.impl.hpp"
#include "macro_lattice.hpp"
#include "smesh_mesh.hpp"
#include "smesh_sshex8.hpp"
#include "smesh_ssquad4.hpp"
#include "smesh_sstet4.hpp"
#include "sfem_logger.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <mutex>
#include <vector>

namespace sfem {

    MultiDomainOp::MultiDomainOp(const std::shared_ptr<FunctionSpace> &space, const std::vector<std::string> &block_names) {
        const auto add = [&](const std::shared_ptr<smesh::Mesh::Block> &block) {
            // The domains go by name: of two blocks with one, the operator would leave out the first.
            int n_named = 0;
            for (auto &other : space->mesh()->blocks()) n_named += other->name() == block->name();
            if (n_named > 1) SFEM_ERROR("%d blocks of the mesh are named '%s': an operator needs a name for each\n", n_named, block->name().c_str());
            domains_[block->name()] = OpDomain{block->element_type(), block, std::make_shared<Parameters>(), nullptr};
            domains_[block->name()].sharing = std::make_shared<NodeSharing>(block);
        };
        if (block_names.empty()) {
            for (auto &block : space->mesh()->blocks()) add(block);
        } else {
            for (auto &block_name : block_names) {
                auto block = space->mesh()->find_block(block_name);
                if (!block) {
                    SFEM_ERROR("Block %s not found", block_name.c_str());
                }
                add(block);
            }
        }
    }

    namespace {

        /// The micro elements of a semi-structured element, by the rows of its connectivity.
        struct MicroElements {
            smesh::ElemType   type{smesh::INVALID};
            int               nxe{0}, n{0};
            SharedBuffer<int> rows;  ///< nxe rows per micro element, in the node order of `type`
            /// Per micro element the first one it is a translate of, with the nodes in the same order: on an
            /// affine element they have one Jacobian.
            SharedBuffer<int> shape;
            /// The first one the kernels of macro elements walk (macro_lattice.hpp), corner by corner in the
            /// same order.
            int first{0};
        };

        MicroElements micro_hexahedra(const int level) {
            const int     corners[8][3] = {{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}};
            MicroElements ret{smesh::HEX8, 8, level * level * level, nullptr, nullptr};
            ret.rows  = create_host_buffer<int>(ret.nxe * ret.n);
            ret.shape = create_host_buffer<int>(ret.n);
            for (int m = 0; m < ret.n; ++m) {
                const int x = m % level, y = (m / level) % level, z = m / (level * level);
                for (int c = 0; c < 8; ++c) {
                    ret.rows->data()[8 * m + c] =
                            smesh::sshex8_lidx(level, x + corners[c][0], y + corners[c][1], z + corners[c][2]);
                }
                ret.shape->data()[m] = 0;
            }
            return ret;
        }

        MicroElements micro_quadrilaterals(const int level) {
            const int     corners[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
            MicroElements ret{smesh::QUAD4, 4, level * level, nullptr, nullptr};
            ret.rows  = create_host_buffer<int>(ret.nxe * ret.n);
            ret.shape = create_host_buffer<int>(ret.n);
            for (int m = 0; m < ret.n; ++m) {
                const int x = m % level, y = m / level;
                for (int c = 0; c < 4; ++c) {
                    ret.rows->data()[4 * m + c] = smesh::ssquad4_lidx(level, x + corners[c][0], y + corners[c][1]);
                }
                ret.shape->data()[m] = 0;
            }
            return ret;
        }

        MicroElements micro_tetrahedra(const int level) {
            MicroElements ret{smesh::TET4, 4, smesh::sstet4_txe(level), nullptr, nullptr};
            ret.rows          = create_host_buffer<int>(ret.nxe * ret.n);
            ret.shape         = create_host_buffer<int>(ret.n);
            const int nodes   = smesh::sstet4_nxe(level);
            auto      lattice = create_host_buffer<int>(3, nodes);
            int     **at      = lattice->data();
            smesh::sstet4_transfer::fill_lattice_coords(level, at[0], at[1], at[2]);

            int n = 0;
            smesh::sstet4_transfer::for_each_microtet(level, [&](const int *const ev) {
                // In the order of the lattice, which is the same for translates; an odd permutation would
                // turn the element inside out.
                int *const v = &ret.rows->data()[4 * n];
                std::copy(ev, ev + 4, v);
                bool odd = false;
                for (int i = 1; i < 4; ++i) {
                    for (int j = i; j > 0 && v[j - 1] > v[j]; --j) {
                        std::swap(v[j - 1], v[j]);
                        odd = !odd;
                    }
                }
                if (odd) std::swap(v[2], v[3]);

                const auto translate = [&](const int m) {
                    const int *const w = &ret.rows->data()[4 * m];
                    for (int i = 1; i < 4; ++i) {
                        for (int d = 0; d < 3; ++d) {
                            if (at[d][v[i]] - at[d][v[0]] != at[d][w[i]] - at[d][w[0]]) return false;
                        }
                    }
                    return true;
                };
                int m = 0;
                while (m < n && (ret.shape->data()[m] != m || !translate(m))) ++m;
                ret.shape->data()[n++] = m;
            });

            ret.first = n;
            codegen::MacroTetrahedron::elements(level, 0, [&](const int *const at) {
                for (int m = 0; m < n && ret.first == n; ++m) {
                    if (std::equal(at, at + 4, &ret.rows->data()[4 * m])) ret.first = m;
                }
            });
            if (ret.first == n) SFEM_ERROR("MultiDomainOp: no first micro tetrahedron at level %d\n", level);
            return ret;
        }

        /// Of a semi-structured hexahedron, tetrahedron or quadrilateral; none of another element. Made once per type.
        const MicroElements *micro_elements_of(const smesh::ElemType type) {
            if (!smesh::is_semistructured_type(type)) return nullptr;
            const bool hex = smesh::is_hex_ss_family(type), quad = smesh::is_quad_ss_family(type);
            if (!hex && !quad && !smesh::is_tet_ss_family(type)) return nullptr;

            static std::mutex                               mutex;
            static std::map<smesh::ElemType, MicroElements> made;
            std::lock_guard<std::mutex>                     lock(mutex);
            auto                                            it = made.find(type);
            if (it == made.end()) {
                const int level = smesh::semistructured_level(type);
                it              = made.emplace(type,
                                  hex    ? micro_hexahedra(level)
                                  : quad ? micro_quadrilaterals(level)
                                         : micro_tetrahedra(level))
                             .first;
            }
            return &it->second;
        }

        /// The connectivity of one micro element of every macro element, viewing `elements` (on the host or
        /// the device, wherever it lives).
        SharedBuffer<idx_t *> micro_element_rows(const MicroElements         &micro,
                                                 const int                    micro_element,
                                                 const SharedBuffer<idx_t *> &elements) {
            const ptrdiff_t  nelements = elements->extent(1);
            const int        nxe       = micro.nxe;
            const int *const at        = &micro.rows->data()[(ptrdiff_t)nxe * micro_element];

#ifdef SFEM_ENABLE_CUDA
            if (elements->mem_space() == MEMORY_SPACE_DEVICE) {
                std::vector<idx_t *> rows(elements->extent(0)), view(nxe);
                copy_device_to_host(rows.size() * sizeof(idx_t *), elements->data(), rows.data());
                for (int c = 0; c < nxe; ++c) view[c] = rows[at[c]];
                auto dev = (idx_t **)d_buffer_alloc(nxe * sizeof(idx_t *));
                copy_host_to_device(nxe * sizeof(idx_t *), view.data(), dev);
                return std::make_shared<Buffer<idx_t *>>(
                        nxe, nelements, dev, [keep_alive = elements](int, void **v) { d_buffer_destroy(v); },
                        MEMORY_SPACE_DEVICE);
            }
#endif
            auto host = (idx_t **)malloc(nxe * sizeof(idx_t *));
            for (int c = 0; c < nxe; ++c) host[c] = elements->data()[at[c]];
            return std::make_shared<Buffer<idx_t *>>(
                    nxe, nelements, host, [keep_alive = elements](int, void **v) { free(v); }, elements->mem_space());
        }

        /// Whether the nodes of every macro element, hexahedron or tetrahedron, are where the affine map of its
        /// corners puts them, to the precision of the coordinates: only then have the translates among its
        /// micro elements one Jacobian. A mesh whose nodes were moved after the refinement has others, and so
        /// has a hexahedron that is no parallelepiped. Nor is it asked of a quadrilateral, whose kernels have no
        /// affine form.
        bool affine_elements(const smesh::Mesh &mesh, const smesh::Mesh::Block &block) {
            const auto type  = block.element_type();
            const bool plain = type == smesh::HEX8;
            if (!plain && !smesh::is_semistructured_type(type)) return false;
            const bool hex = plain || smesh::is_hex_ss_family(type);
            if (!hex && !smesh::is_tet_ss_family(type)) return false;

            const int       level     = plain ? 1 : smesh::semistructured_level(type);
            const int       nxe       = hex ? smesh::sshex8_nxe(level) : smesh::sstet4_nxe(level);
            const ptrdiff_t nelements = block.n_elements();
            const auto      points    = mesh.points()->data();
            const auto      elements  = block.elements()->data();
            const auto      node      = [&](const int x, const int y, const int z) {
                if (plain) return 4 * z + (y ? 3 - x : x);
                return hex ? smesh::sshex8_lidx(level, x, y, z) : smesh::sstet4_lidx(level, x, y, z);
            };
            auto        lattice = create_host_buffer<int>(3, nxe);
            int **const at      = lattice->data();
            if (hex) {
                for (int z = 0; z <= level; ++z) {
                    for (int y = 0; y <= level; ++y) {
                        for (int x = 0; x <= level; ++x) {
                            const int i = node(x, y, z);
                            at[0][i]    = x;
                            at[1][i]    = y;
                            at[2][i]    = z;
                        }
                    }
                }
            } else {
                smesh::sstet4_transfer::fill_lattice_coords(level, at[0], at[1], at[2]);
            }
            const int corner[4] = {node(0, 0, 0), node(level, 0, 0), node(0, level, 0), node(0, 0, level)};

            // A coordinate is as precise as it is large, each direction's for itself: a layer can be thin.
            double off[3] = {0}, extent[3] = {0};
#pragma omp parallel for reduction(max : off, extent) schedule(static)
            for (ptrdiff_t e = 0; e < nelements; ++e) {
                for (int d = 0; d < 3; ++d) {
                    double p[4];
                    for (int c = 0; c < 4; ++c) p[c] = points[d][elements[corner[c]][e]];
                    for (int i = 0; i < nxe; ++i) {
                        const double x = points[d][elements[i][e]];
                        const double affine =
                                p[0] + (at[0][i] * (p[1] - p[0]) + at[1][i] * (p[2] - p[0]) + at[2][i] * (p[3] - p[0])) / level;
                        off[d]    = std::max(off[d], std::abs(x - affine));
                        extent[d] = std::max(extent[d], std::abs(x));
                    }
                }
            }
            const double tol = 8 * double(std::numeric_limits<smesh::geom_t>::epsilon());
            return off[0] <= tol * extent[0] && off[1] <= tol * extent[1] && off[2] <= tol * extent[2];
        }

        smesh::block_idx_t block_id_of(const smesh::Mesh &mesh, const smesh::Mesh::Block &block) {
            for (size_t i = 0; i < mesh.n_blocks(); ++i) {
                if (mesh.block(i).get() == &block) return static_cast<smesh::block_idx_t>(i);
            }
            SFEM_ERROR("MultiDomainOp: block %s is not of the mesh\n", block.name().c_str());
            return 0;
        }
    }  // namespace

    bool affine_macro_elements(const smesh::Mesh &mesh) {
        ptrdiff_t curved = 0;
        for (const auto &block : mesh.blocks()) curved += !affine_elements(mesh, *block);
        return mesh.comm()->sum(curved) == 0;
    }

    bool assume_affine_where_exact(Op &op, const FunctionSpace &space) {
        if (space.has_semi_structured_mesh() && !space.micro_elements()) return false;
        if (!affine_macro_elements(*space.mesh())) return false;
        op.set_option("ASSUME_AFFINE", true);
        return true;
    }

    int micro_elements_per_element(const smesh::ElemType type) {
        const auto micro = micro_elements_of(type);
        return micro ? micro->n : 1;
    }

    smesh::ElemType micro_element_type(const smesh::ElemType type) {
        const auto micro = micro_elements_of(type);
        return micro ? micro->type : type;
    }

    SharedBuffer<idx_t *> micro_element_rows(const smesh::ElemType        type,
                                             const int                    micro_element,
                                             const SharedBuffer<idx_t *> &elements) {
        return micro_element_rows(*micro_elements_of(type), micro_element, elements);
    }

    void MultiDomainOp::set_micro_elements(const bool micro, const ExecutionSpace es) {
        micro_ = micro;
        es_    = es;
        micro_views_.clear();
        macro_views_.clear();
    }

    std::vector<OpDomain> &MultiDomainOp::micro_views(const std::string &name, const OpDomain &domain) {
        auto it = micro_views_.find(name);
        if (it != micro_views_.end()) return it->second;

        const auto           &micro = *micro_elements_of(domain.element_type);
        std::vector<OpDomain> views;
        views.reserve(micro.n);
        for (int m = 0; m < micro.n; ++m) {
            auto rows  = micro_element_rows(micro, m, domain.block->elements());
            auto block = std::make_shared<smesh::Mesh::Block>(domain.block->name(), micro.type, rows);
#ifdef SFEM_ENABLE_CUDA
            // The rows of the block's own copy there, not a copy of each view's.
            if (es_ == EXECUTION_SPACE_DEVICE) {
                block->set_device_elements_SoA(micro_element_rows(micro, m, domain.block->device_elements_SoA()));
            }
#endif
            views.push_back(OpDomain{micro.type, block, domain.parameters, nullptr, m, nullptr, domain.sharing});
        }
        auto macro   = std::make_shared<MacroElements>();
        macro->level = smesh::semistructured_level(domain.element_type);
        macro_views_[name] = OpDomain{micro.type, domain.block, domain.parameters, nullptr, -1, macro, domain.sharing};
        return micro_views_[name] = std::move(views);
    }

    // At level 1 too: its one micro element has another order of the nodes (HEX8) and another type.
    bool MultiDomainOp::splits(const OpDomain &domain) const { return micro_ && micro_elements_of(domain.element_type); }

    int MultiDomainOp::n_micro_elements(const OpDomain &domain) const {
        return micro_ ? micro_elements_per_element(domain.element_type) : 1;
    }

    smesh::ElemType MultiDomainOp::iterated_type(const OpDomain &domain) const {
        return splits(domain) ? micro_element_type(domain.element_type) : domain.element_type;
    }

    int MultiDomainOp::cache_geometry(const std::shared_ptr<smesh::Mesh>         &mesh,
                                      const std::function<bool(smesh::ElemType)> &needed,
                                      const GeometryOf                           &fill) {
        for (auto &entry : domains_) {
            OpDomain &domain = entry.second;
            if (!needed(iterated_type(domain))) continue;
            if (!splits(domain)) {
                if (fill(domain, mesh, block_id_of(*mesh, *domain.block)) != SFEM_SUCCESS) return SFEM_FAILURE;
                continue;
            }
            const auto      &micro  = *micro_elements_of(domain.element_type);
            const int *const shape  = micro.shape->data();
            const bool       shares = affine_elements(*mesh, *domain.block);
            auto            &views  = micro_views(entry.first, domain);
            for (auto &view : views) {
                if (shares && shape[view.micro_element] != view.micro_element) {
                    view.user_data = views[shape[view.micro_element]].user_data;
                    continue;
                }
                auto alone = std::make_shared<smesh::Mesh>(
                        Communicator::self(), std::vector<OpDomain::SharedBlock>{view.block}, mesh->points());
                if (fill(view, alone, 0) != SFEM_SUCCESS) return SFEM_FAILURE;
            }
            if (!shares) continue;
            auto macro    = std::make_shared<MacroElements>();
            macro->level  = smesh::semistructured_level(domain.element_type);
            macro->affine = true;
            auto &whole     = macro_views_.at(entry.first);
            whole.macro     = macro;
            whole.user_data = views[micro.first].user_data;
        }
        return SFEM_SUCCESS;
    }

    void MultiDomainOp::each_geometry(const std::function<void(const std::shared_ptr<void> &)> &func) const {
        for (const auto &entry : domains_) {
            if (entry.second.user_data) func(entry.second.user_data);
        }
        for (const auto &entry : micro_views_) {
            const int *const shape = micro_elements_of(domains_.at(entry.first).element_type)->shape->data();
            for (const auto &view : entry.second) {
                const int  first  = shape[view.micro_element];
                const bool shared = first != view.micro_element && entry.second[first].user_data == view.user_data;
                if (view.user_data && !shared) func(view.user_data);
            }
        }
    }

    void MultiDomainOp::prepare_views() {
        for (auto &domain : domains_) {
            if (splits(domain.second)) micro_views(domain.first, domain.second);
        }
    }

    void MultiDomainOp::prepare_sharing(const smesh::Mesh &mesh) {
        for (auto &domain : domains_) {
            for (const auto scope : {ElementScope::ALL, ElementScope::OWNED_NOT_SHARED, ElementScope::SHARED_AND_AURA}) {
                domain.second.sharing->of(element_range(mesh, *domain.second.block, scope), mesh.n_nodes());
            }
        }
    }

    int MultiDomainOp::iterate(const std::function<int(const OpDomain &)>  &func,
                               const std::function<bool(const OpDomain &)> &whole) {
        for (auto &domain : domains_) {
            if (splits(domain.second)) {
                const auto &views = micro_views(domain.first, domain.second);
                if (whole && whole(macro_views_.at(domain.first))) {
                    const int err = func(macro_views_.at(domain.first));
                    if (err != SFEM_SUCCESS) return err;
                    continue;
                }
                for (const auto &view : views) {
                    const int err = func(view);
                    if (err != SFEM_SUCCESS) return err;
                }
                continue;
            }
            int err = func(domain.second);
            if (err != SFEM_SUCCESS) {
                return err;
            }
        }
        return SFEM_SUCCESS;
    }

    int MultiDomainOp::require_supported_types(const char                                      *op_name,
                                               const std::function<bool(smesh::ElemType)> &has_kernel) const {
        for (const auto &kv : domains_) {
            const auto et = iterated_type(kv.second);
            if (has_kernel(et)) {
                continue;
            }

            if (smesh::is_wedge_ss_family(et)) {
                SFEM_ERROR("%s: no kernel for WEDGE family on block '%s' (%s); hex-dominant apply is not implemented\n",
                           op_name,
                           kv.first.c_str(),
                           smesh::type_to_string(et));
            } else if (smesh::is_pyramid_ss_family(et)) {
                SFEM_ERROR("%s: no kernel for PYRAMID family on block '%s' (%s); hex-dominant apply is not implemented\n",
                           op_name,
                           kv.first.c_str(),
                           smesh::type_to_string(et));
            } else {
                SFEM_ERROR("%s: no kernel for block '%s' element type %s\n",
                           op_name,
                           kv.first.c_str(),
                           smesh::type_to_string(et));
            }
            return SFEM_FAILURE;
        }

        return SFEM_SUCCESS;
    }

    void MultiDomainOp::override_element_types(const std::vector<smesh::ElemType> &element_types) {
        micro_views_.clear();
        macro_views_.clear();
        size_t i = 0;
        for (auto &domain : domains_) {
            assert(i < element_types.size());
            domain.second.element_type = element_types[i];
            i++;
        }
    }

    std::shared_ptr<MultiDomainOp> MultiDomainOp::lor(const std::shared_ptr<FunctionSpace> &space,
                                                         const std::vector<std::string>       &block_names) {
        auto ret = std::make_shared<MultiDomainOp>(space, block_names);

        for (auto &domain : ret->domains_) {
            domain.second.element_type = macro_type_variant(domain.second.element_type);
        }

        return ret;
    }

    std::shared_ptr<MultiDomainOp> MultiDomainOp::derefine(const std::shared_ptr<FunctionSpace> &space,
                                                              const std::vector<std::string>       &block_names) {
        auto ret = std::make_shared<MultiDomainOp>(space, block_names);

        for (auto &domain : ret->domains_) {
            domain.second.element_type = macro_base_elem(domain.second.element_type);
        }

        return ret;
    }

    void MultiDomainOp::print_info() {
        for (auto &domain : domains_) {
            printf("Domain %s: %s\n", domain.first.c_str(), domain.second.block->name().c_str());
        }
    }

    void MultiDomainOp::set_value_in_block(const std::string &block_name, const std::string &var_name, const real_t value) {
        auto block = domains_.find(block_name);
        if (block == domains_.end()) {
            if (!block_name.empty()) SFEM_ERROR("Block %s not found", block_name.c_str());
            for (auto &domain : domains_) domain.second.parameters->set_value(var_name, value);
            return;
        }
        block->second.parameters->set_value(var_name, value);
    }

    std::vector<std::string> MultiDomainOp::block_names() const {
        std::vector<std::string> names;
        for (const auto &domain : domains_) names.push_back(domain.first);
        return names;
    }

    void MultiDomainOp::copy_parameters(const MultiDomainOp &from) {
        for (const auto &domain : from.domains_) {
            const auto it = domains_.find(domain.first);
            if (it != domains_.end()) it->second.parameters->set_values(*domain.second.parameters);
        }
    }

    std::shared_ptr<MultiDomainOp> MultiDomainOp::on_level(const std::shared_ptr<FunctionSpace> &space) const {
        auto ret = std::make_shared<MultiDomainOp>(space, block_names());
        ret->copy_parameters(*this);
        return ret;
    }

}  // namespace sfem

