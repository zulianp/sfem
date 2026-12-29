#ifndef SFEM_OBSTACLE_CYCLE_KERNELS_HPP
#define SFEM_OBSTACLE_CYCLE_KERNELS_HPP

#include <cmath>
#include <cstddef>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

namespace sfem {

    /// The contact nodes of ObstacleCycle at one configuration, by [place], in one memory space. The obstacle pushes a node by
    /// t = max(0, multiplier - k gap) against its normal: the gradient g of the Lagrangian is that of the energy + t normal.
    struct CycleContact {
        enum : mask_t { ACTIVE = 1, AT_BOUND = 2, CLIPPED = 4 };

        ptrdiff_t     size{0};
        const idx_t  *node{nullptr};
        const real_t *k{nullptr};  ///< [dof]: a node's stiffness is that of its first
        real_t       *multiplier{nullptr};
        mask_t       *state{nullptr};
        real_t       *normal{nullptr};  ///< [place][3], the obstacle's, zero in the constrained dofs
        real_t       *gap{nullptr};
        real_t       *force{nullptr};  ///< t
    };

    /// The elements of a block and the corners the volume is looked at.
    struct CycleCorners {
        ptrdiff_t           size{0};
        const idx_t *const *elements{nullptr};
        bool                hex{false};

        SFEM_HOST_DEVICE inline int count() const { return hex ? 8 : 1; }
        /// The neighbour k of 3 of corner c, in positive order.
        SFEM_HOST_DEVICE inline int next(const int c, const int k) const {
            if (!hex) return k + 1;
            // Four bits each, those of k = 0 the lowest.
            const unsigned of[8] = {0x431, 0x502, 0x613, 0x720, 0x057, 0x164, 0x275, 0x346};
            return int(of[c] >> (4 * k)) & 15;
        }
    };

    /// One node or element of the loops and kernels.
    namespace obstacle_cycle {

        SFEM_HOST_DEVICE inline real_t dot(const real_t *const a, const real_t *const b) {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }

        /// Below it a normal has next to no part in the dofs that are not constrained.
        SFEM_HOST_DEVICE inline bool has_normal(const real_t *const n) { return dot(n, n) >= real_t(1e-6); }

        SFEM_HOST_DEVICE inline real_t force(const CycleContact &c, const ptrdiff_t i) {
            return fmax(real_t(0), c.multiplier[i] - c.k[3 * ptrdiff_t(c.node[i])] * c.gap[i]);
        }

        SFEM_HOST_DEVICE inline void add_force(const CycleContact &c, const ptrdiff_t i, const real_t scale, real_t *const g) {
            for (int d = 0; d < 3; ++d) g[3 * ptrdiff_t(c.node[i]) + d] += scale * c.force[i] * c.normal[3 * i + d];
        }

        /// The obstacle's sample, and its push into g.
        SFEM_HOST_DEVICE inline void sample(const CycleContact &c,
                                            const ptrdiff_t     i,
                                            const real_t        gap,
                                            const real_t (&normal)[3],
                                            const bool (&constrained)[3],
                                            real_t *const g) {
            c.gap[i] = gap;
            for (int d = 0; d < 3; ++d) c.normal[3 * i + d] = constrained[d] ? real_t(0) : normal[d];
            c.force[i] = force(c, i);
            add_force(c, i, 1, g);
        }

        /// In contact: pushed, or brought to the obstacle by the last step and with a gradient that keeps it there.
        SFEM_HOST_DEVICE inline void activate(const CycleContact &c, const ptrdiff_t i, const real_t *const g) {
            const bool at_bound = c.state[i] & CycleContact::AT_BOUND;
            const bool active   = c.force[i] > 0 || (at_bound && dot(&c.normal[3 * i], &g[3 * ptrdiff_t(c.node[i])]) < 0);
            c.state[i]          = (at_bound ? CycleContact::AT_BOUND : 0) | (active ? CycleContact::ACTIVE : 0);
        }

        /// The multiplier that balances g, the energy's gradient on entry, along the normal of a node in contact, or none.
        SFEM_HOST_DEVICE inline void balance(const CycleContact &c, const ptrdiff_t i, const bool none, real_t *const g) {
            const real_t along = dot(&c.normal[3 * i], &g[3 * ptrdiff_t(c.node[i])]);
            c.multiplier[i]    = !none && (c.state[i] & CycleContact::ACTIVE) ? fmax(real_t(0), -along) : real_t(0);
            c.force[i]         = force(c, i);
            add_force(c, i, 1, g);
            activate(c, i, g);
        }

        /// The step of a node that is not pushed ends where the obstacle would begin to.
        SFEM_HOST_DEVICE inline void clip(const CycleContact &c, const ptrdiff_t i, real_t *const step) {
            c.state[i] &= CycleContact::ACTIVE | CycleContact::AT_BOUND;
            const real_t *const n = &c.normal[3 * i];
            if (c.force[i] > 0 || !has_normal(n)) return;
            const ptrdiff_t at   = 3 * ptrdiff_t(c.node[i]);
            const real_t    past = dot(n, &step[at]) - c.gap[i] - c.multiplier[i] / c.k[at];
            if (!(past > 0)) return;
            c.state[i] |= CycleContact::CLIPPED;
            const real_t share = past / dot(n, n);
            for (int d = 0; d < 3; ++d) step[at + d] -= share * n[d];
        }

        /// After a step, c and g those of its end.
        SFEM_HOST_DEVICE inline void settle(const CycleContact &c, const ptrdiff_t i, const real_t *const g) {
            c.state[i] = c.state[i] & CycleContact::CLIPPED ? CycleContact::AT_BOUND : 0;
            activate(c, i, g);
        }

        /// The normals of the nodes in contact, of length one.
        SFEM_HOST_DEVICE inline void hold(const CycleContact &c, const ptrdiff_t i, real_t *const held) {
            const real_t *const n     = &c.normal[3 * i];
            const bool          is    = (c.state[i] & CycleContact::ACTIVE) && has_normal(n);
            const real_t        scale = is ? 1 / sqrt(dot(n, n)) : real_t(0);
            for (int d = 0; d < 3; ++d) held[3 * i + d] = scale * n[d];
        }

        /// n n^T of every contact node, 6 entries, and the stiffness k of those in contact.
        SFEM_HOST_DEVICE inline void spring(const CycleContact &c,
                                            const ptrdiff_t     i,
                                            real_t *const       block,
                                            real_t *const       stiffness) {
            const real_t *const n = &c.normal[3 * i];
            for (int d = 0, at = 6 * i; d < 3; ++d) {
                for (int e = d; e < 3; ++e) block[at++] = n[d] * n[e];
            }
            stiffness[i] = c.state[i] & CycleContact::ACTIVE ? c.k[3 * ptrdiff_t(c.node[i])] : real_t(0);
        }

        /// What the pushes add to the energy.
        SFEM_HOST_DEVICE inline double energy(const CycleContact &c, const ptrdiff_t i) {
            const double t = c.force[i], l = c.multiplier[i];
            return (t * t - l * l) / (2 * double(c.k[3 * ptrdiff_t(c.node[i])]));
        }

        SFEM_HOST_DEVICE inline double det(const double (&a)[3][3]) {
            return a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) +
                   a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
        }

        /// Whether det F at a corner of element e falls below half of the least of 1 and what it is, from u to v.
        template <typename Points>
        SFEM_HOST_DEVICE inline bool collapses(const CycleCorners &c,
                                               const ptrdiff_t     e,
                                               const Points       &points,
                                               const real_t *const u,
                                               const real_t *const v) {
            constexpr double LEAST = 0.5;
            for (int corner = 0; corner < c.count(); ++corner) {
                const ptrdiff_t o = c.elements[corner][e];
                double          at_rest[3][3], from[3][3], to[3][3];
                for (int k = 0; k < 3; ++k) {
                    const ptrdiff_t q = c.elements[c.next(corner, k)][e];
                    for (int d = 0; d < 3; ++d) {
                        at_rest[k][d] = double(points[d][q]) - double(points[d][o]);
                        from[k][d]    = at_rest[k][d] + (double(u[3 * q + d]) - double(u[3 * o + d]));
                        to[k][d]      = at_rest[k][d] + (double(v[3 * q + d]) - double(v[3 * o + d]));
                    }
                }
                const double volume = det(at_rest);
                if (volume == 0) continue;  // two corners in one place, as in a wedge written as a hexahedron
                if (!(det(to) / volume > LEAST * fmin(1., det(from) / volume))) return true;
            }
            return false;
        }

    }  // namespace obstacle_cycle

}  // namespace sfem

#endif  // SFEM_OBSTACLE_CYCLE_KERNELS_HPP
