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

    // Pack owned volume nodes as a contiguous prefix and send ghosts to a geometry-only tail.
    // Constraint node_mapping is owned-only; SS sides keep ghost vertices for SDF/normals.
    static void pack_owned_contact_nodes(const std::shared_ptr<Mesh> &mesh,
                                         SharedBuffer<idx_t>        &node_mapping,
                                         SharedBuffer<idx_t *>      &ss_sides,
                                         SharedBuffer<idx_t>        &geometry_node_mapping) {
        geometry_node_mapping = node_mapping;
        if (!mesh || !mesh->is_distributed() || !mesh->comm() || mesh->comm()->size() <= 1 || !mesh->distributed()) {
            return;
        }

        const ptrdiff_t n_owned_vol = mesh->distributed()->n_nodes_owned();
        const ptrdiff_t n_old       = node_mapping->size();
        auto            old_map     = node_mapping->data();

        // An owned node can have contact faces on other ranks only: they tell its owner. Every rank takes part.
        auto   marks      = create_host_buffer<real_t>(mesh->distributed()->n_nodes_local());
        real_t *const mark = marks->data();
        for (ptrdiff_t i = 0; i < n_old; ++i) mark[old_map[i]] = 1;
        smesh::Exchange::create_nodal(mesh, smesh::Exchange::ExchangeScope::GhostsAndAura)->scatter_add(mark, 1);
        for (ptrdiff_t i = 0; i < n_old; ++i) mark[old_map[i]] = 0;

        std::vector<idx_t> owned;
        std::vector<idx_t> ghosts;
        owned.reserve(static_cast<size_t>(n_old));
        ghosts.reserve(static_cast<size_t>(n_old));
        std::vector<idx_t> old_to_new(static_cast<size_t>(n_old));

        for (ptrdiff_t i = 0; i < n_old; ++i) {
            if (old_map[i] < n_owned_vol) {
                old_to_new[static_cast<size_t>(i)] = static_cast<idx_t>(owned.size());
                owned.push_back(old_map[i]);
            } else {
                old_to_new[static_cast<size_t>(i)] = SFEM_IDX_INVALID;
            }
        }
        for (ptrdiff_t i = 0; i < n_owned_vol; ++i) {
            if (mark[i] != 0) owned.push_back(static_cast<idx_t>(i));
        }
        const ptrdiff_t n_constrained = static_cast<ptrdiff_t>(owned.size());
        for (ptrdiff_t i = 0; i < n_old; ++i) {
            if (old_to_new[static_cast<size_t>(i)] == SFEM_IDX_INVALID) {
                old_to_new[static_cast<size_t>(i)] = static_cast<idx_t>(n_constrained + static_cast<ptrdiff_t>(ghosts.size()));
                ghosts.push_back(old_map[i]);
            }
        }

        const int       nxe = static_cast<int>(ss_sides->extent(0));
        const ptrdiff_t ne  = ss_sides->extent(1);
        for (int r = 0; r < nxe; ++r) {
            auto row = ss_sides->data()[r];
            for (ptrdiff_t e = 0; e < ne; ++e) {
                const idx_t old_id = row[e];
                if (old_id < 0 || static_cast<ptrdiff_t>(old_id) >= n_old) {
                    SFEM_ERROR("ContactSurface: surface id %ld is out of range (n=%ld)\n", (long)old_id, (long)n_old);
                }
                row[e] = old_to_new[static_cast<size_t>(old_id)];
            }
        }

        geometry_node_mapping = create_host_buffer<idx_t>(n_constrained + static_cast<ptrdiff_t>(ghosts.size()));
        auto geom             = geometry_node_mapping->data();
        for (ptrdiff_t i = 0; i < n_constrained; ++i) {
            geom[i] = owned[static_cast<size_t>(i)];
        }
        for (size_t i = 0; i < ghosts.size(); ++i) {
            geom[n_constrained + static_cast<ptrdiff_t>(i)] = ghosts[i];
        }

        node_mapping = create_host_buffer<idx_t>(n_constrained);
        auto nm      = node_mapping->data();
        for (ptrdiff_t i = 0; i < n_constrained; ++i) {
            nm[i] = owned[static_cast<size_t>(i)];
        }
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
        std::shared_ptr<Buffer<idx_t>>    node_mapping;
        std::shared_ptr<Buffer<idx_t>>    geometry_node_mapping;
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
            const ptrdiff_t    n    = geometry_node_mapping->size();
            const idx_t *const idx  = geometry_node_mapping->data();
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
            const ptrdiff_t n    = geometry_node_mapping->size();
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

            const idx_t *const idx = geometry_node_mapping->data();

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

        // The faces of the sidesets on the mesh, their nodes numbered by node_mapping. A rank can hold none.
        void collect_sides() {
            element_type = shell_type(side_type(space->element_type()));
            if (element_type == smesh::INVALID) {
                SFEM_ERROR("Invalid element type: %d\n", space->element_type());
            }

            node_mapping = sfem::create_host_buffer<idx_t>(0);
            sides        = smesh::create_surface_from_sidesets(space->mesh(), sidesets).second;
            if (!sides) sides = create_host_buffer<idx_t>(smesh::elem_num_nodes(element_type), 0);
            if (sides->extent(1) > 0) {
                idx_t    *idx          = nullptr;
                ptrdiff_t n_contiguous = SFEM_PTRDIFF_INVALID;
                remap_elements_to_contiguous_index(sides->extent(1), sides->extent(0), sides->data(), &n_contiguous, &idx);
                node_mapping = sfem::manage_host_buffer(n_contiguous, idx);
            }

            pack_owned_contact_nodes(space->mesh(), node_mapping, sides, geometry_node_mapping);
        }

        // On a semi-structured mesh: the faces of the macro elements, and those of the micro elements on them.
        void collect_semi_structured_sides() {
            auto     &ssmesh = *space->mesh();
            const int level  = smesh::semistructured_level(ssmesh);

            smesh::ElemType family{smesh::INVALID};
            std::tie(family, semi_structured_sides) = macro_sides(space->mesh(), sidesets);
#ifdef SFEM_ENABLE_CUDA
            if (execution_space == EXECUTION_SPACE_DEVICE && family != smesh::HEX8) {
                SFEM_ERROR("ContactSurface: device contact is implemented for HEX SSQUAD faces only\n");
            }
#endif

            node_mapping = sfem::create_host_buffer<idx_t>(0);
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

            pack_owned_contact_nodes(space->mesh(), node_mapping, semi_structured_sides, geometry_node_mapping);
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
    SharedBuffer<idx_t>    ContactSurface::node_mapping() { return impl_->node_mapping; }
    SharedBuffer<idx_t>    ContactSurface::geometry_node_mapping() { return impl_->geometry_node_mapping; }

#ifdef SFEM_ENABLE_CUDA
    SharedBuffer<geom_t *> ContactSurface::points_device() { return impl_->surface_points_device; }
    SharedBuffer<geom_t *> ContactSurface::rest_points_device() { return impl_->surface_points_rest_device; }
    SharedBuffer<idx_t *>  ContactSurface::elements_device() { return impl_->sides_device; }
    SharedBuffer<idx_t>    ContactSurface::node_mapping_device() {
        // Copied once, on first use, also for a surface built on the host.
        if (!impl_->node_mapping_device) impl_->node_mapping_device = smesh::to_device(impl_->node_mapping);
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
        const ptrdiff_t n         = impl.geometry_node_mapping->size();
        impl.surface_points       = create_host_buffer<geom_t>(3, n);
        impl.surface_points_rest  = create_host_buffer<geom_t>(3, n);
        impl.surface_displacement = create_buffer<real_t>(3 * n, es);

#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            impl.sides_device        = to_device(impl.sides);
            impl.node_mapping_device = to_device(impl.node_mapping);
            impl.geometry_node_mapping_device = impl.geometry_node_mapping == impl.node_mapping
                                                        ? impl.node_mapping_device
                                                        : to_device(impl.geometry_node_mapping);
        }
#endif

        return ret;
    }

}  // namespace sfem
