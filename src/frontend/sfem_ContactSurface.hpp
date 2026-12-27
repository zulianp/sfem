#ifndef SFEM_CONTACT_SURFACE_HPP
#define SFEM_CONTACT_SURFACE_HPP

#include "sfem_defs.hpp"

#include "sfem_aliases.hpp"
#include "sfem_ForwardDeclarations.hpp"
#include "smesh_grid.hpp"

#include <memory>

namespace smesh {
    class Exchange;
}

namespace sfem {
    /// The mesh's nodes some faces are at. On several ranks `owned` has this rank's, those included that only
    /// other ranks' faces touch, and `all` continues with the other ranks' nodes that this rank's faces touch.
    struct SurfaceNodes {
        SharedBuffer<idx_t>              owned;
        SharedBuffer<idx_t>              all;       // `owned` itself on one rank
        std::shared_ptr<smesh::Exchange> exchange;  // of a field on `all`, host; null on one rank

        /// `sides` are this rank's faces, their nodes numbered by position in `nodes`; they are renumbered to
        /// positions in `all`, in place. Every rank takes part.
        static SurfaceNodes create(const std::shared_ptr<Mesh>  &mesh,
                                   const SharedBuffer<idx_t>    &nodes,
                                   const SharedBuffer<idx_t *>  &sides);
    };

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
        /// Both, with the exchange between the ranks.
        const SurfaceNodes &nodes() const;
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
