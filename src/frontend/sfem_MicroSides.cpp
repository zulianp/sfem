#include "sfem_MicroSides.hpp"

#include <cstring>

#include "smesh_semistructured.hpp"
#include "smesh_ssquad4.hpp"
#include "smesh_ssquad4_mesh.hpp"
#include "smesh_sstet4.hpp"
#include "smesh_sstet4_mesh.hpp"

namespace sfem {

    std::pair<smesh::ElemType, smesh::SharedBuffer<idx_t *>> macro_sides(
            const std::shared_ptr<smesh::Mesh>                 &mesh,
            const std::vector<std::shared_ptr<smesh::Sideset>> &sidesets) {
        const int                                 level  = smesh::semistructured_level(*mesh);
        smesh::ElemType                           family = smesh::INVALID, family_without_sides = smesh::INVALID;
        std::vector<smesh::SharedBuffer<idx_t *>> parts;

        for (const auto &ss : sidesets) {
            if (!ss) {
                continue;
            }
            auto block = mesh->block(ss->block_id());
            if (!block) {
                SFEM_ERROR("macro_sides: unable to find block %d of a sideset!\n", static_cast<int>(ss->block_id()));
            }
            const auto blk_family = smesh::ss_source_family(block->element_type());
            // A selection has a set for every block, those the surface is not at included
            if (ss->parent()->size() == 0) {
                if (family_without_sides == smesh::INVALID) family_without_sides = blk_family;
                continue;
            }
            if (family == smesh::INVALID) {
                family = blk_family;
            } else if (family != blk_family) {
                SFEM_ERROR("macro_sides: mixed SS families in one surface are not supported\n");
            }
            auto extracted = smesh::create_surface_from_sideset(mesh, ss);
            if (!extracted.second) {
                SFEM_ERROR("Unable to extract surface from sideset!\n");
            }
            parts.push_back(extracted.second);
        }

        if (family == smesh::INVALID) family = family_without_sides;
        if (family == smesh::INVALID) {
            if (mesh->n_blocks() == 0) {
                SFEM_ERROR("macro_sides: mesh has no blocks\n");
            }
            family = smesh::ss_source_family(mesh->element_type(0));
        }

        if (family != smesh::HEX8 && family != smesh::TET4 && family != smesh::QUAD4) {
            SFEM_ERROR("macro_sides: SS family %s is not implemented\n", smesh::type_to_string(family));
        }

        if (parts.size() == 1) return {family, parts[0]};

        if (parts.empty()) return {family, no_macro_sides(family, level)};

        const int nxe = static_cast<int>(parts[0]->extent(0));
        ptrdiff_t ne  = 0;
        for (const auto &p : parts) {
            if (static_cast<int>(p->extent(0)) != nxe) {
                SFEM_ERROR("macro_sides: sideset SoA row mismatch\n");
            }
            ne += p->extent(1);
        }
        auto      ret = smesh::create_host_buffer<idx_t>(nxe, ne);
        ptrdiff_t off = 0;
        for (const auto &p : parts) {
            for (int r = 0; r < nxe; ++r) {
                std::memcpy(ret->data()[r] + off, p->data()[r], p->extent(1) * sizeof(idx_t));
            }
            off += p->extent(1);
        }
        return {family, ret};
    }

    smesh::SharedBuffer<idx_t *> no_macro_sides(const smesh::ElemType family, const int level) {
        int nxe = (level + 1) * (level + 1);
        if (family == smesh::TET4) {
            nxe = smesh::sstri_nxe(level);
        } else if (family == smesh::QUAD4) {
            nxe = smesh::ssedge_nxe(level);
        }
        return smesh::create_host_buffer<idx_t>(nxe, 0);
    }

    std::pair<smesh::ElemType, smesh::SharedBuffer<idx_t *>> micro_sides(const smesh::ElemType                family,
                                                                         const int                            level,
                                                                         const smesh::SharedBuffer<idx_t *> &sides) {
        int  nnxs = 4;
        int  nexs = level * level;
        auto type = smesh::QUADSHELL4;
        if (family == smesh::TET4) {
            nnxs = 3;
            nexs = smesh::sstri_txe(level);
            type = smesh::TRISHELL3;
        } else if (family == smesh::QUAD4) {
            nnxs = 2;
            nexs = smesh::ssedge_txe(level);
            type = smesh::EDGESHELL2;
        } else if (family != smesh::HEX8) {
            SFEM_ERROR("micro_sides: no faces of micro elements for the family %s\n", smesh::type_to_string(family));
        }

        auto ret = smesh::create_host_buffer<idx_t>(nnxs, sides->extent(1) * nexs);
        if (sides->extent(1) > 0) {
            if (family == smesh::HEX8) {
                smesh::ssquad4_to_standard_quad4_mesh(level, sides->extent(1), sides->data(), ret->data());
            } else if (family == smesh::TET4) {
                smesh::sstri_to_standard_tri3_mesh(level, sides->extent(1), sides->data(), ret->data());
            } else {
                smesh::ssedge_to_standard_edge2_mesh(level, sides->extent(1), sides->data(), ret->data());
            }
        }
        return {type, ret};
    }

}  // namespace sfem
