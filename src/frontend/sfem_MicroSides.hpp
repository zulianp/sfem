#ifndef SFEM_MICRO_SIDES_HPP
#define SFEM_MICRO_SIDES_HPP

#include <memory>
#include <utility>
#include <vector>

#include "sfem_base.hpp"
#include "smesh_buffer.hpp"
#include "smesh_elem_type.hpp"
#include "smesh_mesh.hpp"
#include "smesh_sideset.hpp"

namespace sfem {

    /// The faces of `sidesets` on a semi-structured mesh, one after the other, each with all its nodes, and the
    /// family of their elements: HEX8, TET4 or QUAD4, the same in every block. Without a face the buffer is
    /// empty. (smesh's create_surface_from_sidesets has no type for the faces of TET4 above level 3 and returns
    /// none.)
    std::pair<smesh::ElemType, smesh::SharedBuffer<idx_t *>> macro_sides(
            const std::shared_ptr<smesh::Mesh>                 &mesh,
            const std::vector<std::shared_ptr<smesh::Sideset>> &sidesets);

    /// The faces of the micro elements on `sides`, the faces of macro elements of the family HEX8, TET4 or
    /// QUAD4 at `level`, and their shell type: those of face e are the entries [e k, (e + 1) k), k = level^2,
    /// or level in 2D.
    std::pair<smesh::ElemType, smesh::SharedBuffer<idx_t *>> micro_sides(const smesh::ElemType                family,
                                                                         const int                            level,
                                                                         const smesh::SharedBuffer<idx_t *> &sides);

}  // namespace sfem

#endif  // SFEM_MICRO_SIDES_HPP
