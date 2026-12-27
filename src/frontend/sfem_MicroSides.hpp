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
#include "smesh_ssquad4.hpp"
#include "smesh_sstet4.hpp"

namespace sfem {

    /// The faces of `sidesets` on a semi-structured mesh, one after the other, each with all its nodes, and the
    /// family of their elements: HEX8, TET4 or QUAD4, the same in every block. Without a face the buffer is
    /// empty. (smesh's create_surface_from_sidesets has no type for the faces of TET4 above level 3 and returns
    /// none.)
    std::pair<smesh::ElemType, smesh::SharedBuffer<idx_t *>> macro_sides(
            const std::shared_ptr<smesh::Mesh>                 &mesh,
            const std::vector<std::shared_ptr<smesh::Sideset>> &sidesets);

    /// Its buffer for no faces of the family `family`.
    smesh::SharedBuffer<idx_t *> no_macro_sides(const smesh::ElemType family, const int level);

    /// The faces of the micro elements on `sides`, the faces of macro elements of the family HEX8, TET4 or
    /// QUAD4 at `level`, and their shell type: those of face e are the entries [e k, (e + 1) k), k = level^2,
    /// or level in 2D.
    std::pair<smesh::ElemType, smesh::SharedBuffer<idx_t *>> micro_sides(const smesh::ElemType                family,
                                                                         const int                            level,
                                                                         const smesh::SharedBuffer<idx_t *> &sides);

    /// f(rows) for each of those faces of one macro element's, in the same order, without their list: `rows` are
    /// the rows of its nodes in `sides`, `type` its element type.
    template <typename F>
    inline void each_micro_side(const smesh::ElemType type, const int level, F &&f) {
        if (type == smesh::QUADSHELL4 || type == smesh::QUAD4) {
            for (int y = 0; y < level; ++y) {
                for (int x = 0; x < level; ++x) {
                    const int rows[4] = {smesh::ssquad4_lidx(level, x, y),
                                         smesh::ssquad4_lidx(level, x + 1, y),
                                         smesh::ssquad4_lidx(level, x + 1, y + 1),
                                         smesh::ssquad4_lidx(level, x, y + 1)};
                    f(rows);
                }
            }
        } else if (type == smesh::TRISHELL3 || type == smesh::TRI3) {
            for (int y = 0; y < level; ++y) {
                for (int x = 0; x < level - y; ++x) {
                    const int right = smesh::sstri_lidx(level, x + 1, y), up = smesh::sstri_lidx(level, x, y + 1);
                    const int rows[3] = {smesh::sstri_lidx(level, x, y), right, up};
                    f(rows);
                    if (x + y + 1 < level) {
                        const int flipped[3] = {right, smesh::sstri_lidx(level, x + 1, y + 1), up};
                        f(flipped);
                    }
                }
            }
        } else {
            for (int x = 0; x < level; ++x) {
                const int rows[2] = {x, x + 1};
                f(rows);
            }
        }
    }

}  // namespace sfem

#endif  // SFEM_MICRO_SIDES_HPP
