#ifndef SFEM_JOINED_NODES_HPP
#define SFEM_JOINED_NODES_HPP

#include <memory>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "sfem_invert_semidefinite.hpp"
#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    struct HeldNormals;

    /// Nodes that hold on to one another far more than to the rest of the mesh, as those of a flat tetrahedron. The inverses
    /// of their own diagonal blocks are far from that of the matrix, and no coarse function is that short. A smoother takes
    /// the inverse of the matrix of the group for them. Linear elasticity on the valves and membranes of LDP25F, 1.3M dofs and
    /// 4,400 such pairs: 58 iterations with smoothed aggregation, 102 without.
    struct JoinedNodes {
        static constexpr int    MOST   = 4;    ///< nodes of a group, those of a tetrahedron
        static constexpr double STRONG = 0.8;  ///< the coupling (joined_coupling2) from which on two nodes are joined

        int                 block{0};
        SharedBuffer<idx_t> nodes;    ///< [group][MOST], ascending, SFEM_IDX_INVALID past the last
        SharedBuffer<idx_t> place;    ///< where in `nodes` those of all groups are, by ascending node
        SharedBuffer<float> inverse;  ///< [group], of the matrix of its nodes: MOST * block rows and columns
        SharedBuffer<float> beside;   ///< `inverse` less those of the nodes' own blocks, which the smoother has: what it adds

        ptrdiff_t groups() const { return ptrdiff_t(nodes->size()) / MOST; }
    };

    /// Two nodes i < j that are to be joined.
    struct StrongPair {
        idx_t  i, j;
        double coupling2;
    };

    /// Of a level with blocks of up to 3 x 3 and their inverses, in its memory space; null where no two nodes are to be joined.
    /// Of the nodes that A has rows for.
    std::shared_ptr<JoinedNodes> join_nodes(const AMGMatrix &A, const SharedBuffer<float> &inverse_diagonal);

    /// `beside` for the inverses `inverse_diagonal` with some normals held (hold_normals), or none for null.
    void hold_joined(JoinedNodes &joined, const HeldNormals *const normals, const SharedBuffer<float> &inverse_diagonal);

    /// y += `beside` x in the rows of the nodes from begin to end, on the host.
    void add_joined(const JoinedNodes  &joined,
                    const ptrdiff_t     begin,
                    const ptrdiff_t     end,
                    const real_t *const x,
                    real_t *const       y);

    /// The squared Frobenius norm of D_i^(-1/2) A_ij D_j^(-1/2), from the inverses of the diagonal blocks.
    template <typename T = double>
    SFEM_HOST_DEVICE inline T joined_coupling2(const int          b,
                                               const float *const inverse_i,
                                               const float *const A,
                                               const float *const inverse_j) {
        T sum = 0;
        for (int r = 0; r < b; ++r) {
            T row[3];  // of D_i^-1 A_ij
            for (int c = 0; c < b; ++c) {
                row[c] = 0;
                for (int k = 0; k < b; ++k) row[c] += T(inverse_i[r * b + k]) * A[k * b + c];
            }
            for (int c = 0; c < b; ++c) {
                T by = 0;  // of D_j^-1 A_ij^T
                for (int k = 0; k < b; ++k) by += T(inverse_j[c * b + k]) * A[r * b + k];
                sum += row[c] * by;
            }
        }
        return sum;
    }

    /// The inverse of the matrix of a group.
    SFEM_HOST_DEVICE inline void joined_inverse(const int            b,
                                                const idx_t *const   nodes,
                                                const count_t *const rowptr,
                                                const idx_t *const   colidx,
                                                const float *const   values,
                                                float *const         inverse) {
        constexpr int MOST = JoinedNodes::MOST;
        const int     n    = MOST * b;
        double        a[9 * MOST * MOST];
        for (int e = 0; e < n * n; ++e) a[e] = 0;
        for (int p = 0; p < MOST && nodes[p] != SFEM_IDX_INVALID; ++p) {
            for (count_t k = rowptr[nodes[p]]; k < rowptr[nodes[p] + 1]; ++k) {
                for (int q = 0; q < MOST; ++q) {
                    if (nodes[q] == SFEM_IDX_INVALID || colidx[k] != nodes[q]) continue;
                    for (int r = 0; r < b; ++r) {
                        for (int c = 0; c < b; ++c) {
                            const double half = 0.5 * double(values[(ptrdiff_t(k) * b + r) * b + c]);
                            a[(p * b + r) * n + q * b + c] += half;
                            a[(q * b + c) * n + p * b + r] += half;
                        }
                    }
                }
            }
        }
        invert_semidefinite(n, a, inverse);
    }

    /// `beside` of a group. normal: [place][3] of the held normals, of_node the places; both null for none.
    SFEM_HOST_DEVICE inline void joined_beside(const int           b,
                                               const idx_t *const  nodes,
                                               const float *const  inverse,
                                               const idx_t *const  of_node,
                                               const real_t *const normal,
                                               const float *const  inverse_diagonal,
                                               float *const        beside) {
        constexpr int MOST = JoinedNodes::MOST;
        const int     n    = MOST * b;
        double        H[9 * MOST * MOST];
        for (int e = 0; e < n * n; ++e) H[e] = double(inverse[e]);
        for (int p = 0; normal && p < MOST && nodes[p] != SFEM_IDX_INVALID; ++p) {
            const idx_t place = of_node[nodes[p]];
            if (place == SFEM_IDX_INVALID) continue;
            // H - (H n) (H n)^T / (n . H n), one node after the other.
            const real_t *const v = &normal[ptrdiff_t(place) * b];
            double              Hn[3 * MOST], scale = 0, before = 0;
            for (int r = 0; r < n; ++r) {
                Hn[r] = 0;
                for (int c = 0; c < b; ++c) Hn[r] += H[r * n + p * b + c] * v[c];
            }
            for (int r = 0; r < b; ++r) {
                scale += v[r] * Hn[p * b + r];
                for (int c = 0; c < b; ++c) before += v[r] * double(inverse[(p * b + r) * n + p * b + c]) * v[c];
            }
            // Nothing beyond rounding: the nodes held before hold this one.
            if (!(scale > 1e-5 * before)) continue;
            for (int r = 0; r < n; ++r) {
                for (int c = 0; c < n; ++c) H[r * n + c] -= Hn[r] * Hn[c] / scale;
            }
        }
        for (int p = 0; p < MOST && nodes[p] != SFEM_IDX_INVALID; ++p) {
            const float *const own = &inverse_diagonal[ptrdiff_t(nodes[p]) * b * b];
            for (int r = 0; r < b; ++r) {
                for (int c = 0; c < b; ++c) H[(p * b + r) * n + p * b + c] -= double(own[r * b + c]);
            }
        }
        for (int e = 0; e < n * n; ++e) beside[e] = float(H[e]);
    }

    /// y += the rows of `beside` that belong to the node at `place`.
    SFEM_HOST_DEVICE inline void add_joined_node(const int           b,
                                                 const idx_t *const  nodes,
                                                 const idx_t         place,
                                                 const float *const  beside,
                                                 const real_t *const x,
                                                 real_t *const       y) {
        constexpr int      MOST  = JoinedNodes::MOST;
        const ptrdiff_t    group = place / MOST;
        const idx_t *const all   = &nodes[group * MOST];
        const float *const rows  = &beside[(group * MOST + place % MOST) * b * MOST * b];
        for (int r = 0; r < b; ++r) {
            real_t sum = 0;
            for (int q = 0; q < MOST && all[q] != SFEM_IDX_INVALID; ++q) {
                for (int c = 0; c < b; ++c) sum += real_t(rows[(r * MOST + q) * b + c]) * x[ptrdiff_t(all[q]) * b + c];
            }
            y[ptrdiff_t(nodes[place]) * b + r] += sum;
        }
    }

}  // namespace sfem

#endif  // SFEM_JOINED_NODES_HPP
