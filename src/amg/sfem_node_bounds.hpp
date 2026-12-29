#ifndef SFEM_NODE_BOUNDS_HPP
#define SFEM_NODE_BOUNDS_HPP

#include <cmath>
#include <limits>
#include <memory>

#include "sfem_affine_aggregation.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "sfem_mask.hpp"

namespace sfem {

    /// n_i . x_i <= bound_i at some nodes i of a displacement in 3D, and which of them hold as equalities at present: those
    /// whose normals `held` has. In one memory space.
    struct NodeBounds {
        std::shared_ptr<HeldNormals> held;
        SharedBuffer<real_t>         normal;   ///< [place][3], of length one and zero in the held dofs; all zero for no bound
        SharedBuffer<real_t>         bound;    ///< [place]
        SharedBuffer<mask_t>         blocked;  ///< [place]: held where it is, at its bound, whatever the gradient (block)

        ptrdiff_t      size() const { return ptrdiff_t(held->nodes->size()); }
        ExecutionSpace execution_space() const {
            return bound->mem_space() == smesh::MEMORY_SPACE_DEVICE ? EXECUTION_SPACE_DEVICE : EXECUTION_SPACE_HOST;
        }

        /// Of `nodes` (on the host) among n, none bounded.
        static NodeBounds create(const SharedBuffer<idx_t> &nodes, const ptrdiff_t n, const ExecutionSpace es);

        /// normals[d][place] . x_i <= gap[place] for x with the constrained dofs of `mask` at the values of `lift`: what is
        /// left of it for the others. None where the normal has no part of theirs.
        void set(const real_t *const *const normals, const real_t *const gap, const mask_t *const mask, const real_t *const lift);

        /// d so that x + d is the nearest point within the bounds, node by node, the blocked nodes at theirs.
        void clip(const real_t *const x, real_t *const d) const;

        struct Held {
            ptrdiff_t count{0}, changed{0};
            real_t    leaving{0};  ///< the norm of the normal part of g at the held nodes that it takes off their bounds
        };
        /// Holds the nodes that are at their bound and that the gradient g of an energy at x pushes against it or that are
        /// blocked, and no others; `free` (g on entry) loses the held normals' part.
        Held hold(const real_t *const x, const real_t *const g, real_t *const free);

        /// Blocks the nodes that are not held and that d takes past their bound within a step of `reach`, or that are at it;
        /// those blocked before stay so.
        void block(const real_t *const x, const real_t *const d, const real_t reach);
        /// Blocks the nodes held at present, wherever they are, and no others.
        void block_held();
        void unblock();

        /// r loses the held normals' part.
        void remove_held(real_t *const r) const;
        /// The same for the nodes of the mesh from `begin` to `end` by the calling thread, on the host.
        void remove_held(real_t *const r, const ptrdiff_t begin, const ptrdiff_t end) const;

        /// The largest t with x + t d within the bounds of the nodes that are not held; infinity for none.
        real_t first_bound(const real_t *const x, const real_t *const d) const;
    };

    /// The inverse of each 3 x 3 block of `free_blocks` (themselves inverses, of all nodes) on the directions orthogonal to
    /// the normal held at the node, into `blocks`: for the nodes that may be held, the others' are left as they are.
    void hold_normals(const HeldNormals   &held,
                      const int            components,
                      const float *const   free_blocks,
                      float *const         blocks,
                      const ExecutionSpace es);

    /// One node of the loops and kernels.
    namespace node_bounds {
        SFEM_HOST_DEVICE inline real_t dot(const real_t *const a, const real_t *const b) {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        SFEM_HOST_DEVICE inline void remove(const real_t *const n, real_t *const v) {
            const real_t along = dot(n, v);
            for (int d = 0; d < 3; ++d) v[d] -= along * n[d];
        }

        SFEM_HOST_DEVICE inline bool is_held(const real_t *const n) { return n[0] != 0 || n[1] != 0 || n[2] != 0; }

        SFEM_HOST_DEVICE inline void clip(const real_t *const n,
                                          const real_t        bound,
                                          const bool          blocked,
                                          const real_t *const x,
                                          real_t *const       d) {
            real_t past = dot(n, x) + dot(n, d) - bound;
            if (!(past > 0 || blocked)) return;
            // Twice: where the obstacle takes most of a long d the first leaves the rounding of that length, not of x's.
            for (int pass = 0; pass < 2; ++pass) {
                for (int k = 0; k < 3; ++k) d[k] -= past * n[k];
                past = dot(n, x) + dot(n, d) - bound;
            }
        }

        /// Whether x is at its bound up to the rounding of `clip` and of the steps to x: that of the whole of x, of which the
        /// part along the normal may be next to nothing.
        SFEM_HOST_DEVICE inline bool at_bound(const real_t *const n, const real_t bound, const real_t *const x) {
            real_t size = fabs(bound);
            for (int d = 0; d < 3; ++d) size += fabs(x[d]);
            return dot(n, x) >= bound - 16 * std::numeric_limits<real_t>::epsilon() * size;
        }

        SFEM_HOST_DEVICE inline bool is_blocked(const real_t *const n,
                                                const real_t        bound,
                                                const real_t *const held,
                                                const real_t *const x,
                                                const real_t *const d,
                                                const real_t        reach) {
            const real_t rate = dot(n, d);
            return !is_held(held) && rate > 0 && (at_bound(n, bound, x) || bound - dot(n, x) <= reach * rate);
        }

        /// The bound left for the dofs of a node that are not constrained.
        SFEM_HOST_DEVICE inline void free_bound(const bool (&constrained)[3],
                                                const real_t *const lift,
                                                real_t *const       n,
                                                real_t *const       bound) {
            real_t left = 0;
            for (int d = 0; d < 3; ++d) {
                if (constrained[d]) {
                    *bound -= n[d] * lift[d];
                    n[d] = 0;
                }
                left += n[d] * n[d];
            }
            if (left < real_t(1e-6)) {
                for (int d = 0; d < 3; ++d) n[d] = 0;
                *bound = 0;
                return;
            }
            const real_t scale = 1 / sqrt(left);
            for (int d = 0; d < 3; ++d) n[d] *= scale;
            *bound *= scale;
        }

        /// D^-1 - (D^-1 n) (D^-1 n)^T / (n . D^-1 n): of D between the directions orthogonal to n.
        SFEM_HOST_DEVICE inline void hold_block(const real_t *const n, const float *const inverse, float *const block) {
            real_t Dn[3], scale = 0;
            for (int d = 0; d < 3; ++d) {
                Dn[d] = 0;
                for (int e = 0; e < 3; ++e) Dn[d] += real_t(inverse[3 * d + e]) * n[e];
                scale += n[d] * Dn[d];
            }
            for (int d = 0; d < 3; ++d) {
                for (int e = 0; e < 3; ++e)
                    block[3 * d + e] = scale > 0 ? float(real_t(inverse[3 * d + e]) - Dn[d] * Dn[e] / scale) : inverse[3 * d + e];
            }
        }
    }  // namespace node_bounds

}  // namespace sfem

#endif  // SFEM_NODE_BOUNDS_HPP
