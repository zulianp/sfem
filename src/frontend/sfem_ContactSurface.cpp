#include "sfem_ContactSurface.hpp"

// C

// 
#include "smesh_ssquad4_mesh.hpp"

#include "smesh_device_buffer.hpp"
#include "smesh_exchange.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "contact_surface_cuda.hpp"
#include "sfem_Function_incore_cuda.hpp"
#endif

// C++
#include "sfem_ContactConditions.hpp"
#include "sfem_Function.hpp"
#include "sfem_Input.hpp"
#include "sfem_MicroSides.hpp"
#include "sfem_blas_factory.hpp"
#include "smesh_semistructured.hpp"
#include "smesh_sshex8.hpp"

#include "smesh_glob.hpp"
#include "smesh_mesh.hpp"
#include "smesh_sideset.hpp"
#include "smesh_sshex8_graph.hpp"
#include "smesh_ssquad4.hpp"
#include "smesh_ssquad4_graph.hpp"
#include "smesh_ssquad4_mesh.hpp"
#include "smesh_sstet4.hpp"
#include "smesh_sstet4_graph.hpp"
#include "smesh_sstet4_mesh.hpp"
#include "sshex8.hpp"

#include <cstring>
#include <limits>
#include <tuple>
#include <unordered_map>
#include <vector>

namespace sfem {

    void remap_elements_to_contiguous_index(const ptrdiff_t  n_elements,
                                            const int        nxe,
                                            idx_t **const    elements,
                                            ptrdiff_t *const out_n_contiguous,
                                            idx_t **const    out_node_mapping) {
        idx_t n = 0;
        for (int d = 0; d < nxe; d++) {
            for (ptrdiff_t i = 0; i < n_elements; i++) {
                n = MAX(elements[d][i], n);
            }
        }

        n += 1;

        idx_t *remap = (idx_t *)malloc(n * sizeof(idx_t));
        for (ptrdiff_t i = 0; i < n; ++i) {
            remap[i] = SFEM_IDX_INVALID;
        }

        ptrdiff_t n_contiguous = 0;
        for (ptrdiff_t i = 0; i < n_elements; ++i) {
            for (int d = 0; d < nxe; ++d) {
                idx_t idx = elements[d][i];
                if (remap[idx] < 0) {
                    remap[idx] = n_contiguous++;
                }
            }
        }

        for (int d = 0; d < nxe; d++) {
            for (ptrdiff_t i = 0; i < n_elements; i++) {
                elements[d][i] = remap[elements[d][i]];
            }
        }

        idx_t *node_mapping = (idx_t *)malloc(n_contiguous * sizeof(idx_t));
        for (ptrdiff_t i = 0; i < n; ++i) {
            if (remap[i] != SFEM_IDX_INVALID) {
                node_mapping[remap[i]] = i;
            }
        }

        free(remap);
        *out_n_contiguous = n_contiguous;
        *out_node_mapping = node_mapping;
    }

    SurfaceNodes SurfaceNodes::create(const std::shared_ptr<Mesh> &mesh,
                                      const SharedBuffer<idx_t>   &nodes,
                                      const SharedBuffer<idx_t *> &sides) {
        if (!mesh || !mesh->is_distributed() || !mesh->comm() || mesh->comm()->size() <= 1 || !mesh->distributed()) {
            return {nodes, nodes, nullptr};
        }

        const auto         dist        = mesh->distributed();
        const ptrdiff_t    n_owned_vol = dist->n_nodes_owned();
        const ptrdiff_t    n           = nodes->size();
        const idx_t *const node        = nodes->data();

        // An owned node can have faces on other ranks only: they tell its owner. Then `at` is the position in
        // `owned` of each of the mesh's nodes, which the owners tell the others.
        const auto   volume = smesh::Exchange::create_nodal(mesh, smesh::Exchange::ExchangeScope::GhostsAndAura);
        const auto   ats    = create_host_buffer<idx_t>(dist->n_nodes_local());
        idx_t *const at     = ats->data();
        for (ptrdiff_t i = 0; i < n; ++i) at[node[i]] = 1;
        volume->scatter_add(at, 1);
        for (ptrdiff_t i = 0; i < n; ++i) at[node[i]] = 0;

        std::vector<idx_t> all, renumbered(n, SFEM_IDX_INVALID);
        all.reserve(n);
        for (ptrdiff_t i = 0; i < n; ++i) {
            if (node[i] >= n_owned_vol) continue;
            renumbered[i] = static_cast<idx_t>(all.size());
            all.push_back(node[i]);
        }
        for (ptrdiff_t i = 0; i < n_owned_vol; ++i) {
            if (at[i] != 0) all.push_back(static_cast<idx_t>(i));
        }
        const ptrdiff_t n_owned = static_cast<ptrdiff_t>(all.size());
        for (ptrdiff_t i = 0; i < n; ++i) {
            if (renumbered[i] != SFEM_IDX_INVALID) continue;
            renumbered[i] = static_cast<idx_t>(all.size());
            all.push_back(node[i]);
        }

        for (ptrdiff_t r = 0; r < static_cast<ptrdiff_t>(sides->extent(0)); ++r) {
            idx_t *const row = sides->data()[r];
            for (ptrdiff_t e = 0; e < static_cast<ptrdiff_t>(sides->extent(1)); ++e) {
                if (row[e] < 0 || static_cast<ptrdiff_t>(row[e]) >= n) {
                    SFEM_ERROR("SurfaceNodes: surface id %ld is out of range (n=%ld)\n", (long)row[e], (long)n);
                }
                row[e] = renumbered[row[e]];
            }
        }

        SurfaceNodes ret;
        ret.owned = create_host_buffer<idx_t>(n_owned);
        ret.all   = create_host_buffer<idx_t>(all.size());
        std::copy_n(all.data(), n_owned, ret.owned->data());
        std::copy(all.begin(), all.end(), ret.all->data());

#ifdef SMESH_ENABLE_MPI
        for (ptrdiff_t i = 0; i < n_owned; ++i) at[all[i]] = static_cast<idx_t>(i);
        volume->gather(at, 1);
        const ptrdiff_t        n_all = static_cast<ptrdiff_t>(all.size());
        std::vector<int>       owner(n_all, mesh->comm()->rank());
        std::vector<idx_t>     position(n_all - n_owned);
        std::vector<ptrdiff_t> no_offsets(mesh->comm()->size() + 1, 0);  // position: the owner's own numbering
        for (ptrdiff_t i = n_owned; i < n_all; ++i) {
            owner[i]              = dist->node_owner()->data()[all[i]];
            position[i - n_owned] = at[all[i]];
        }
        ret.exchange = smesh::Exchange::create(mesh->comm(),
                                               smesh::Exchange::ExchangeScope::GhostsAndAura,
                                               n_all,
                                               n_owned,
                                               owner.data(),
                                               no_offsets.data(),
                                               position.data());
#endif
        return ret;
    }

    template <typename T>
    using ptr = std::shared_ptr<T>;

    // std::tuple<smesh::ElemType, ptr<Buffer<idx_t *>>, ptr<Buffer<geom_t *>>, ptr<Buffer<idx_t>>> read_surface(
    //         const std::shared_ptr<FunctionSpace> &space,
    //         const std::string                    &path) {
    //     // Read mesh surface information
    //     const smesh::ElemType element_type      = space->element_type();
    //     const smesh::ElemType side_element_type = shell_type(side_type(element_type));
    //     const int           nxe               = elem_num_nodes(side_element_type);

    //     // space->has_semi_structured_mesh() ? elem_num_nodes(type_from_string(surface_elem_type.c_str()))

    //     idx_t   **raw_sides = (idx_t **)malloc(nxe * sizeof(idx_t *));
    //     ptrdiff_t _nope_ = SFEM_PTRDIFF_INVALID, len = SFEM_PTRDIFF_INVALID;

    //     char pattern[SFEM_MAX_PATH_LENGTH];
    //     sprintf(pattern, "%s/i*.*raw", path.c_str());

    //     auto paths = sfem::find_files(pattern);

    //     assert((int)paths.size() == nxe);

    //     auto mesh = space->mesh();

    //     for (int d = 0; d < nxe; d++) {
    //         idx_t    *idx   = nullptr;
    //         ptrdiff_t len_d = SFEM_PTRDIFF_INVALID;
    //         if (array_create_from_file(mesh->comm(), paths[d].c_str(), SFEM_MPI_IDX_T, (void **)&idx, &_nope_, &len_d)) {
    //             SFEM_ERROR("Unable to read path %s\n", paths[d].c_str());
    //         }

    //         raw_sides[d] = idx;

    //         assert(len == SFEM_PTRDIFF_INVALID || len_d == len);
    //         len = len_d;
    //     }

    //     auto               sides = sfem::manage_host_buffer(nxe, len, raw_sides);
    //     ptr<Buffer<idx_t>> node_mapping;

    //     // bool has_parent_indexing = points == "parent";
    //     // if (has_parent_indexing) {
    //     //     idx_t    *idx          = nullptr;
    //     //     ptrdiff_t n_contiguous = SFEM_PTRDIFF_INVALID;
    //     //     remap_elements_to_contiguous_index(
    //     //             sides->extent(1), sides->extent(0), sides->data(), &n_contiguous, &idx);
    //     //     node_mapping = sfem::manage_host_buffer(n_contiguous, idx);

    //     // } else {
    //     std::string path_node_mapping = path + "/node_mapping.raw";

    //     idx_t *idx = nullptr;
    //     if (array_create_from_file(mesh->comm(), path_node_mapping.c_str(), SFEM_MPI_IDX_T, (void **)&idx, &_nope_, &len)) {
    //         SFEM_ERROR("Unable to read path %s\n", path_node_mapping.c_str());
    //     }

    //     node_mapping = sfem::manage_host_buffer(len, idx);
    //     // }

    //     // Allocate buffer for point information
    //     auto surface_points = create_host_buffer<geom_t>(mesh->spatial_dimension(), node_mapping->size());
    //     return {side_element_type, sides, surface_points, node_mapping};
    // }

    class ContactSurface::Impl {
    public:
        std::shared_ptr<FunctionSpace>        space;
        std::vector<std::shared_ptr<Sideset>> sidesets;

        std::shared_ptr<Buffer<idx_t *>>  sides;
        std::shared_ptr<Buffer<idx_t *>>  semi_structured_sides;
        SurfaceNodes                      nodes;
        std::shared_ptr<Buffer<geom_t *>> surface_points;
        std::shared_ptr<Buffer<geom_t *>> surface_points_rest;
        SharedBuffer<real_t>              surface_displacement;  // 3 per point, in the execution space
        smesh::ElemType                   element_type{smesh::INVALID};
        enum ExecutionSpace               execution_space { EXECUTION_SPACE_HOST };

#ifdef SFEM_ENABLE_CUDA
        std::shared_ptr<Buffer<idx_t *>>  sides_device;
        std::shared_ptr<Buffer<idx_t>>    node_mapping_device;
        std::shared_ptr<Buffer<idx_t>>    geometry_node_mapping_device;
        std::shared_ptr<Buffer<geom_t *>> surface_points_rest_device;
        std::shared_ptr<Buffer<geom_t *>> surface_points_device;
#endif

        void collect_points(std::shared_ptr<Buffer<geom_t *>> &surface_points) {
            SFEM_TRACE_SCOPE("ContactSurface::collect_points");

            auto               mesh = space->mesh();
            const ptrdiff_t    n    = nodes.all->size();
            const idx_t *const idx  = nodes.all->data();
            const int          dim  = mesh->spatial_dimension();
            const int          pdim = static_cast<int>(surface_points->extent(0));

            for (int d = 0; d < dim; d++) {
                const geom_t *const x   = mesh->points()->data()[d];
                geom_t *const       x_s = surface_points->data()[d];

#pragma omp parallel for
                for (ptrdiff_t i = 0; i < n; ++i) {
                    x_s[i] = x[idx[i]];
                }
            }

            for (int d = dim; d < pdim; ++d) {
                geom_t *const x_s = surface_points->data()[d];
#pragma omp parallel for
                for (ptrdiff_t i = 0; i < n; ++i) {
                    x_s[i] = geom_t(0);
                }
            }
        }

        void reset_points() {
            SFEM_TRACE_SCOPE("ContactSurface::reset_points");
            collect_points(surface_points);
            collect_points(surface_points_rest);
            sfem::blas<real_t>(execution_space)->zeros(surface_displacement->size(), surface_displacement->data());

#ifdef SFEM_ENABLE_CUDA
            if (EXECUTION_SPACE_DEVICE == this->execution_space) {
                // FIXME: maybe this could be optimized by avoiding deallocating and allocating the buffer
                surface_points_rest_device = smesh::to_device(surface_points);
                surface_points_device      = smesh::to_device(surface_points);
            }
#endif
        }

        void displace_points(const real_t *disp) {
            SFEM_TRACE_SCOPE("ContactSurface::displace_points");

            auto            mesh = space->mesh();
            const ptrdiff_t n    = nodes.all->size();
            const int       dim  = mesh->spatial_dimension();

#ifdef SFEM_ENABLE_CUDA
            if (EXECUTION_SPACE_DEVICE == this->execution_space) {
                if (!surface_points_device) {
                    // Lazy initialization of the device buffer, from the rest positions so the
                    // coordinates beyond dim are their zeros
                    surface_points_device = smesh::to_device(surface_points);
                }

                cu_displace_surface_points(dim,
                                           n,
                                           geometry_node_mapping_device->data(),
                                           surface_points_rest_device->data(),
                                           disp,
                                           surface_points_device->data(),
                                           surface_displacement->data(),
                                           nullptr);
                return;
            }
#endif

            const idx_t *const idx = nodes.all->data();

            for (int d = 0; d < dim; d++) {
                const geom_t *const x   = mesh->points()->data()[d];
                geom_t *const       x_s = surface_points->data()[d];

#pragma omp parallel for
                for (ptrdiff_t i = 0; i < n; ++i) {
                    const ptrdiff_t b = static_cast<ptrdiff_t>(idx[i]);
                    x_s[i]            = x[b] + disp[b * dim + d];
                }
            }

            real_t *const u_s = surface_displacement->data();
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < n; ++i) {
                const ptrdiff_t b = static_cast<ptrdiff_t>(idx[i]);
                for (int d = 0; d < 3; ++d) u_s[i * 3 + d] = d < dim ? disp[b * dim + d] : real_t(0);
            }
        }

        // The type of the surface's faces, `type` of the `n` of this rank: one without a face takes the others'.
        smesh::ElemType type_on_all_ranks(const smesh::ElemType type, const ptrdiff_t n) const {
            const auto mesh = space->mesh();
            if (!mesh->is_distributed()) return type;
            const int none  = std::numeric_limits<int>::min();
            const int last  = mesh->comm()->max(n > 0 ? int(type) : none);
            const int first = -mesh->comm()->max(n > 0 ? -int(type) : none + 1);
            if (last == none) return type;
            if (first != last) {
                SFEM_ERROR("ContactSurface: faces of %s and of %s in one surface are not supported\n",
                           smesh::type_to_string(static_cast<smesh::ElemType>(first)),
                           smesh::type_to_string(static_cast<smesh::ElemType>(last)));
            }
            return static_cast<smesh::ElemType>(last);
        }

        // The faces of the sidesets on the mesh, their nodes numbered by node_mapping. A rank can hold none.
        void collect_sides() {
            // Until the faces are known: a prism has triangles and quadrilaterals
            element_type = shell_type(smesh::side_type(space->element_type(), 0));
            if (element_type == smesh::INVALID) {
                SFEM_ERROR("Invalid element type: %d\n", space->element_type());
            }

            auto node_mapping = sfem::create_host_buffer<idx_t>(0);
            ptrdiff_t n_sides = 0;
            for (const auto &s : sidesets) n_sides += s->size();
            if (n_sides > 0) {
                std::tie(element_type, sides) = smesh::create_surface_from_sidesets(space->mesh(), sidesets);
                element_type                  = shell_type(element_type);
                if (!sides) SFEM_ERROR("ContactSurface: no surface of one element type from the %td faces\n", n_sides);
            }
            element_type = type_on_all_ranks(element_type, n_sides);
            if (!sides) sides = create_host_buffer<idx_t>(smesh::elem_num_nodes(element_type), 0);
            if (sides->extent(1) > 0) {
                idx_t    *idx          = nullptr;
                ptrdiff_t n_contiguous = SFEM_PTRDIFF_INVALID;
                remap_elements_to_contiguous_index(sides->extent(1), sides->extent(0), sides->data(), &n_contiguous, &idx);
                node_mapping = sfem::manage_host_buffer(n_contiguous, idx);
            }

            nodes = SurfaceNodes::create(space->mesh(), node_mapping, sides);
        }

        // On a semi-structured mesh: the faces of the macro elements, and those of the micro elements on them.
        void collect_semi_structured_sides() {
            auto     &ssmesh = *space->mesh();
            const int level  = smesh::semistructured_level(ssmesh);

            smesh::ElemType family{smesh::INVALID};
            std::tie(family, semi_structured_sides) = macro_sides(space->mesh(), sidesets);
            if (const auto of_all = type_on_all_ranks(family, semi_structured_sides->extent(1)); of_all != family) {
                family                = of_all;
                semi_structured_sides = no_macro_sides(family, level);
            }
#ifdef SFEM_ENABLE_CUDA
            if (execution_space == EXECUTION_SPACE_DEVICE && family != smesh::HEX8) {
                SFEM_ERROR("ContactSurface: device contact is implemented for HEX SSQUAD faces only\n");
            }
#endif

            auto node_mapping = sfem::create_host_buffer<idx_t>(0);
            if (semi_structured_sides->extent(1) > 0) {
                idx_t           *idx          = nullptr;
                ptrdiff_t        n_contiguous = SFEM_PTRDIFF_INVALID;
                std::vector<int> levels(smesh::sshex8_hierarchical_n_levels(level));
                smesh::sshex8_hierarchical_mesh_levels(level, levels.size(), levels.data());

                const auto remap = family == smesh::HEX8   ? smesh::ssquad4_hierarchical_remapping<idx_t>
                                   : family == smesh::TET4 ? smesh::sstri_hierarchical_remapping<idx_t>
                                                           : smesh::ssedge_hierarchical_remapping<idx_t>;
                remap(level,
                      levels.size(),
                      levels.data(),
                      semi_structured_sides->extent(1),
                      ssmesh.n_nodes(),
                      semi_structured_sides->data(),
                      &idx,
                      &n_contiguous);
                node_mapping = sfem::manage_host_buffer(n_contiguous, idx);
            }

            nodes = SurfaceNodes::create(space->mesh(), node_mapping, semi_structured_sides);
            std::tie(element_type, sides) = micro_sides(family, level, semi_structured_sides);
        }
    };

    ContactSurface::ContactSurface() : impl_(std::make_unique<Impl>()) {}
    ContactSurface::~ContactSurface() = default;

    SharedBuffer<geom_t *> ContactSurface::points() { return impl_->surface_points; }
    SharedBuffer<geom_t *> ContactSurface::rest_points() { return impl_->surface_points_rest; }
    SharedBuffer<real_t>   ContactSurface::displacement() { return impl_->surface_displacement; }
    SharedBuffer<idx_t *>  ContactSurface::elements() { return impl_->sides; }
    SharedBuffer<idx_t *>  ContactSurface::semi_structured_elements() { return impl_->semi_structured_sides; }
    SharedBuffer<idx_t>    ContactSurface::node_mapping() { return impl_->nodes.owned; }
    SharedBuffer<idx_t>    ContactSurface::geometry_node_mapping() { return impl_->nodes.all; }
    const SurfaceNodes    &ContactSurface::nodes() const { return impl_->nodes; }

#ifdef SFEM_ENABLE_CUDA
    SharedBuffer<geom_t *> ContactSurface::points_device() { return impl_->surface_points_device; }
    SharedBuffer<geom_t *> ContactSurface::rest_points_device() { return impl_->surface_points_rest_device; }
    SharedBuffer<idx_t *>  ContactSurface::elements_device() { return impl_->sides_device; }
    SharedBuffer<idx_t>    ContactSurface::node_mapping_device() {
        // Copied once, on first use, also for a surface built on the host.
        if (!impl_->node_mapping_device) impl_->node_mapping_device = smesh::to_device(impl_->nodes.owned);
        return impl_->node_mapping_device;
    }
#endif

    smesh::ElemType ContactSurface::element_type() const { return impl_->element_type; }

    void ContactSurface::displace_points(const real_t *disp) { impl_->displace_points(disp); }
    void ContactSurface::reset_points() { impl_->reset_points(); }

    std::shared_ptr<ContactSurface> ContactSurface::create(const std::shared_ptr<FunctionSpace>        &space,
                                                           const std::vector<std::shared_ptr<Sideset>> &sidesets,
                                                           const enum ExecutionSpace                    es) {
        auto  ret            = std::make_shared<ContactSurface>();
        auto &impl           = *ret->impl_;
        impl.space           = space;
        impl.sidesets        = sidesets;
        impl.execution_space = es;
        if (space->has_semi_structured_mesh()) {
            impl.collect_semi_structured_sides();
        } else {
            impl.collect_sides();
        }

        // Three coordinates in 2D too, the last zero: the shell samplers read x, y and z.
        const ptrdiff_t n         = impl.nodes.all->size();
        impl.surface_points       = create_host_buffer<geom_t>(3, n);
        impl.surface_points_rest  = create_host_buffer<geom_t>(3, n);
        impl.surface_displacement = create_buffer<real_t>(3 * n, es);

#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            impl.sides_device        = to_device(impl.sides);
            impl.node_mapping_device = to_device(impl.nodes.owned);
            impl.geometry_node_mapping_device = impl.nodes.all == impl.nodes.owned ? impl.node_mapping_device
                                                                                   : to_device(impl.nodes.all);
        }
#endif

        return ret;
    }

}  // namespace sfem
