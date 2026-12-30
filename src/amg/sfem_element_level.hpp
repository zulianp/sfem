#ifndef SFEM_ELEMENT_LEVEL_HPP
#define SFEM_ELEMENT_LEVEL_HPP

#include <functional>
#include <memory>

#include "sfem_ForwardDeclarations.hpp"
#include "sfem_InexactSetup.hpp"
#include "sfem_corner_transfer.hpp"
#include "sfem_invert_semidefinite.hpp"

namespace sfem {

    /// Adds to symmetric blocks [node][6] (xx, xy, xz, yy, yz, zz), where the vectors live, what a tangent has beyond the
    /// Hessian of its function: an obstacle's curvature, a shift of the diagonal.
    using AddNodeBlocks = std::function<int(real_t *const blocks)>;

    /// D += one of them
    SFEM_HOST_DEVICE inline void add_node_block(const real_t *const block, float *const D) {
        int s = 0;
        for (int d = 0; d < 3; ++d) {
            for (int e = d; e < 3; ++e, ++s) {
                D[3 * d + e] += float(block[s]);
                if (e != d) D[3 * e + d] += float(block[s]);
            }
        }
    }

    /// The level of a mesh of TET10 and the matrix on its corners, P^T K P, without the matrix on the mesh. The
    /// gradients of the linear functions are constant on an element: they see its tangent only summed over the points
    /// (inexact::ElementTangents), 45 numbers that are given back once the corners' matrix is there.
    struct ElementLevel {
        std::shared_ptr<Operator<real_t>> op;                ///< K, as given
        SharedBuffer<float>               inverse_diagonal;  ///< of its 3 x 3 blocks; null for a level nobody smooths
        std::shared_ptr<JoinedNodes>      joined;            ///< null for none
        real_t                            lambda{0};         ///< a bound on the eigenvalues of D^-1 K
        std::shared_ptr<AMGMatrix>        corners;
    };

    /// `corners`: null for a space that has none.
    bool element_level_supported(const Function &f, const CornerTransfer *const corners);

    /// K: the Hessian of f at x, the rows of the constrained dofs those of the identity, and what `add` adds, if given.
    /// Null where one of them fails. Without `smoothed` for Multigrid::correct alone, the corners' matrix is all there is.
    std::shared_ptr<ElementLevel> create_element_level(const std::shared_ptr<Function>         &f,
                                                       const real_t *const                      x,
                                                       const std::shared_ptr<Operator<real_t>> &K,
                                                       const CornerTransfer                    &corners,
                                                       const AddNodeBlocks                     &add      = {},
                                                       const bool                               smoothed = true);

    /// What the loops and kernels read to make P^T K P and the inverse blocks.
    struct ElementLevelView {
        static constexpr int ENTRIES = inexact::ElementTangents::ENTRIES;

        CornerView     t;
        const idx_t   *tets;
        const count_t *tets_begin;
        const idx_t   *tets_at;
        const count_t *row_ptr;
        const idx_t   *col_idx;
        const float   *sums;      // [element][ENTRIES]
        const real_t  *blocks;    // [node][6]
        const real_t  *diagonal;  // per dof

        ElementLevelView(const CornerTransfer &transfer, const float *const s, const real_t *const b, const real_t *const d)
            : t(transfer),
              tets(transfer.tets->data()),
              tets_begin(transfer.tets_begin->data()),
              tets_at(transfer.tets_at->data()),
              row_ptr(transfer.row_ptr->data()),
              col_idx(transfer.col_idx->data()),
              sums(s),
              blocks(b),
              diagonal(d) {}

        /// The place of a column in the row of corner c.
        SFEM_HOST_DEVICE count_t place(const ptrdiff_t c, const idx_t column) const {
            count_t lo = row_ptr[c], hi = row_ptr[c + 1];
            while (lo < hi) {
                const count_t mid = lo + (hi - lo) / 2;
                if (col_idx[mid] < column) {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }

        /// Component d of the block row of corner c. The nodes next to a corner have none of its free dofs held.
        SFEM_HOST_DEVICE void corner_row(const ptrdiff_t c, const int d, float *const values) const {
            const auto entry = [values, d](const count_t k, const int e) -> float & {
                return values[(ptrdiff_t(k) * 3 + d) * 3 + e];
            };
            for (count_t k = row_ptr[c]; k < row_ptr[c + 1]; ++k) {
                for (int e = 0; e < 3; ++e) entry(k, e) = 0;
            }
            if (CornerView::get(t.held_corners, c * 3 + d)) {
                entry(place(c, idx_t(c)), d) = 1;
                return;
            }
            for (count_t s = tets_begin[c]; s < tets_begin[c + 1]; ++s) {
                const idx_t        at = tets_at[s];
                const int          a  = at % 4;
                const float *const S  = &sums[ptrdiff_t(at / 4) * ENTRIES];
                // The gradient of corner a is e_(a - 1), of corner 0 -(1, 1, 1).
                double flux[9];
                for (int j = 0; j < 9; ++j) {
                    if (a > 0) {
                        flux[j] = S[inexact::detail::packed_slot(3 * d + a - 1, j)];
                    } else {
                        flux[j] = 0;
                        for (int m = 0; m < 3; ++m) flux[j] -= S[inexact::detail::packed_slot(3 * d + m, j)];
                    }
                }
                for (int b = 0; b < 4; ++b) {
                    const count_t k = place(c, tets[at - a + b]);
                    for (int e = 0; e < 3; ++e) {
                        const double *const g = &flux[3 * e];
                        entry(k, e) += float(b > 0 ? g[b - 1] : -(g[0] + g[1] + g[2]));
                    }
                }
            }
            for (count_t s = t.nodes_begin[c]; s < t.nodes_begin[c + 1]; ++s) {
                const ptrdiff_t i     = t.nodes[s];
                const count_t   begin = t.corners_begin[i], end = t.corners_begin[i + 1];
                const double    mean = 1 / double(end - begin);
                double          B[3];
                bool            any = false;
                for (int e = 0; e < 3; ++e) {
                    B[e] = mean * mean * (double(blocks[6 * i + packed(d, e)]) + (d == e ? double(diagonal[3 * i + d]) : 0.));
                    any  = any || B[e] != 0;
                }
                if (!any) continue;
                for (count_t p = begin; p < end; ++p) {
                    const count_t k = place(c, t.corners[p]);
                    for (int e = 0; e < 3; ++e) entry(k, e) += float(B[e]);
                }
            }
            for (count_t k = row_ptr[c]; k < row_ptr[c + 1]; ++k) {
                for (int e = 0; e < 3; ++e) {
                    if (CornerView::get(t.held_corners, ptrdiff_t(col_idx[k]) * 3 + e)) entry(k, e) = 0;
                }
            }
        }

        /// The inverse of block i of `blocks`, the rows of the held dofs those of the identity.
        SFEM_HOST_DEVICE void inverse_block(const ptrdiff_t i, float *const inverse) const {
            double a[9];
            for (int d = 0; d < 3; ++d) {
                for (int e = 0; e < 3; ++e) {
                    const bool held = CornerView::get(t.held, i * 3 + d) || CornerView::get(t.held, i * 3 + e);
                    a[3 * d + e]    = held ? double(d == e) : double(blocks[6 * i + packed(d, e)]);
                }
            }
            invert_semidefinite(3, a, inverse);
        }

    private:
        static SFEM_HOST_DEVICE int packed(const int d, const int e) {
            const int r = d < e ? d : e, c = d < e ? e : d;
            return r * 3 - r * (r - 1) / 2 + c - r;
        }
    };

}  // namespace sfem

#endif  // SFEM_ELEMENT_LEVEL_HPP
