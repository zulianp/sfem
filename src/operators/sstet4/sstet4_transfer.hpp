#ifndef SFEM_SSTET4_TRANSFER_HPP
#define SFEM_SSTET4_TRANSFER_HPP

#include <stddef.h>
#include <stdint.h>

#include "sfem_aliases.hpp"
#include "sfem_defs.hpp"

/// The transfers between two levels of a semi-structured tetrahedron, of which the coarse one is nested in the
/// fine one: node i of the fine lattice interpolates the coarse nodes `nodes[4 * i + k]` with `weights[4 * i + k]`,
/// the same in every macro element.
struct SSTet4Transfer {
    int                        coarse_nxe{0}, fine_nxe{0};
    sfem::SharedBuffer<int>    nodes;
    sfem::SharedBuffer<real_t> weights;
};

SSTet4Transfer sstet4_transfer(const int coarse_level, const int fine_level);

/// fine = P coarse, written once per element a node is of. By every thread of the caller's region.
int sstet4_prolongate_team(const SSTet4Transfer             &transfer,
                           const ptrdiff_t                   nelements,
                           idx_t **const SFEM_RESTRICT       coarse_elements,
                           idx_t **const SFEM_RESTRICT       fine_elements,
                           const int                         block_size,
                           const real_t *const SFEM_RESTRICT coarse,
                           real_t *const SFEM_RESTRICT       fine);

/// coarse += P^T fine, with `incidence` the macro elements a fine node is of. By every thread of the caller's region.
int sstet4_restrict_team(const SSTet4Transfer               &transfer,
                         const ptrdiff_t                     nelements,
                         idx_t **const SFEM_RESTRICT         coarse_elements,
                         idx_t **const SFEM_RESTRICT         fine_elements,
                         const uint16_t *const SFEM_RESTRICT incidence,
                         const int                           block_size,
                         const real_t *const SFEM_RESTRICT   fine,
                         real_t *const SFEM_RESTRICT         coarse);

#endif  // SFEM_SSTET4_TRANSFER_HPP
