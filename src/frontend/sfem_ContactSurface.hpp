#ifndef SFEM_CONTACT_SURFACE_HPP
#define SFEM_CONTACT_SURFACE_HPP

#include "sfem_defs.hpp"

#include "sfem_aliases.hpp"
#include "sfem_ForwardDeclarations.hpp"
#include "smesh_grid.hpp"

#include <mpi.h>
#include <memory>

namespace sfem {
    class ContactSurface final {
    public:
        /// The faces of `sidesets` on the mesh, semi-structured or not. On a distributed mesh those of this
        /// rank, which can be none.
        static std::shared_ptr<ContactSurface> create(const std::shared_ptr<FunctionSpace>        &space,
                                                      const std::vector<std::shared_ptr<Sideset>> &sidesets,
                                                      const enum ExecutionSpace                    es);

        ContactSurface();
        ~ContactSurface();

        SharedBuffer<geom_t *> points();
        SharedBuffer<idx_t *>  elements();
        /// The mesh's nodes the constraints are at: the surface's, on a distributed mesh the owned ones.
        SharedBuffer<idx_t> node_mapping();
        /// Those of points() and elements(): node_mapping()'s, then the ghosts.
        SharedBuffer<idx_t> geometry_node_mapping();
        smesh::ElemType     element_type() const;

#ifdef SFEM_ENABLE_CUDA
        SharedBuffer<geom_t *> points_device();
        SharedBuffer<idx_t *>  elements_device();
        SharedBuffer<idx_t>    node_mapping_device();
#endif

        /// The rest positions of points() (host), and the displacement displace_points last added, in
        /// real_t (3 components per point, AoS, zero beyond the mesh's dimension; zero after
        /// reset_points; in the execution space): points() rounds their sum to geom_t. A sampler
        /// that adds them keeps the displacement's precision.
        SharedBuffer<geom_t *> rest_points();
        SharedBuffer<real_t>   displacement();
#ifdef SFEM_ENABLE_CUDA
        SharedBuffer<geom_t *> rest_points_device();
#endif

        /// On a semi-structured mesh the macro elements' faces, each with all its nodes; else null.
        SharedBuffer<idx_t *> semi_structured_elements();

        void displace_points(const real_t *disp);
        void reset_points();

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

    inline std::shared_ptr<ContactSurface> create_contact_surface(const std::shared_ptr<FunctionSpace>        &space,
                                                                  const std::vector<std::shared_ptr<Sideset>> &sidesets,
                                                                  const enum ExecutionSpace                    es) {
        return ContactSurface::create(space, sidesets, es);
    }
}  // namespace sfem

#endif  // SFEM_CONTACT_SURFACE_HPP
