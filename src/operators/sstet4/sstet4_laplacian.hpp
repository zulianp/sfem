#ifndef SSTET4_LAPLACIAN_H
#define SSTET4_LAPLACIAN_H

#include <stddef.h>

#include "sfem_base.hpp"
#include "smesh_buffer.hpp"

/// The Laplacian of an affine tetrahedron with the lattice of `level`: every entry of its matrix is one of
/// a few weights, each a combination with integer coefficients of the six entries of the element's metric,
/// weight w = (sum_d coeffs[6 w + d] fff[d]) / level. The table is that of the level, whatever the elements.
struct SSTet4LaplacianStencil {
    int                      level{0}, nxe{0}, n_weights{0};
    smesh::SharedBuffer<int> rowptr;   ///< nxe + 1
    smesh::SharedBuffer<int> entries;  ///< by row, column | weight << 16
    smesh::SharedBuffer<int> diag;     ///< nxe: the weight on the diagonal
    smesh::SharedBuffer<int> coeffs;   ///< 6 n_weights

    static int column(const int entry) { return entry & 0xffff; }
    static int weight(const int entry) { return entry >> 16; }
};

/// Made on the first call for a level; any thread of a region may make it.
const SSTet4LaplacianStencil &sstet4_laplacian_stencil(const int level);

/// The metric of each element from its four corners: fff[d][e * stride].
int sstet4_macro_fff_fill(const int                              level,
                          const ptrdiff_t                        nelements,
                          idx_t **const SFEM_RESTRICT            elements,
                          geom_t **const SFEM_RESTRICT           points,
                          const ptrdiff_t                        stride,
                          jacobian_t *const SFEM_RESTRICT *const fff);

/// values += A u with `fff` the elements' metrics, six by six.
int sstet4_laplacian_apply_fff_team(const int                             level,
                                    const ptrdiff_t                       nelements,
                                    idx_t **const SFEM_RESTRICT           elements,
                                    const jacobian_t *const SFEM_RESTRICT fff,
                                    const real_t *const SFEM_RESTRICT     u,
                                    real_t *const SFEM_RESTRICT           values);

int sstet4_laplacian_apply_fff(const int                             level,
                               const ptrdiff_t                       nelements,
                               idx_t **const SFEM_RESTRICT           elements,
                               const jacobian_t *const SFEM_RESTRICT fff,
                               const real_t *const SFEM_RESTRICT     u,
                               real_t *const SFEM_RESTRICT           values);

int sstet4_laplacian_diag(const int                    level,
                          const ptrdiff_t              nelements,
                          idx_t **const SFEM_RESTRICT  elements,
                          geom_t **const SFEM_RESTRICT points,
                          real_t *const SFEM_RESTRICT  values);

/// The same from the points, micro tetrahedron by micro tetrahedron: the elements may be curved.
int sstet4_laplacian_apply_points_team(const int                         level,
                                       const ptrdiff_t                   nelements,
                                       idx_t **const SFEM_RESTRICT       elements,
                                       geom_t **const SFEM_RESTRICT      points,
                                       const real_t *const SFEM_RESTRICT u,
                                       real_t *const SFEM_RESTRICT       values);

int sstet4_laplacian_apply_points(const int                         level,
                                  const ptrdiff_t                   nelements,
                                  idx_t **const SFEM_RESTRICT       elements,
                                  geom_t **const SFEM_RESTRICT      points,
                                  const real_t *const SFEM_RESTRICT u,
                                  real_t *const SFEM_RESTRICT       values);

#endif  // SSTET4_LAPLACIAN_H
