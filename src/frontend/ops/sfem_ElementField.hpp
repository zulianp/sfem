#pragma once

#include <vector>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "sfem_logger.hpp"
#include "smesh_buffer.hpp"
#include "smesh_mesh.hpp"

namespace sfem {

    /// A field of `n_values` values per element over the whole mesh, its blocks one after the other:
    /// what each block's kernels read of it, views of `v`.
    inline std::vector<SharedBuffer<real_t>> element_field_by_block(const Mesh                 &mesh,
                                                                    const SharedBuffer<real_t> &v,
                                                                    const int                   n_values) {
        if ((ptrdiff_t)v->size() != n_values * mesh.n_elements()) {
            SFEM_ERROR("Element field: %ld values, the mesh has %ld elements of %d\n",
                       (long)v->size(),
                       (long)mesh.n_elements(),
                       n_values);
        }
        std::vector<SharedBuffer<real_t>> ret;
        ptrdiff_t                         begin = 0;
        for (const auto &block : mesh.blocks()) {
            const ptrdiff_t end = begin + n_values * block->n_elements();
            ret.push_back(smesh::view(v, begin, end));
            begin = end;
        }
        return ret;
    }

}  // namespace sfem
