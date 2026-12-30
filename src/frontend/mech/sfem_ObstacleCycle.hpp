#ifndef SFEM_OBSTACLE_CYCLE_HPP
#define SFEM_OBSTACLE_CYCLE_HPP

#include <functional>
#include <memory>

#include "sfem_ObstacleLevels.hpp"
#include "sfem_base.hpp"

namespace sfem {

    class Function;
    class MemoryLedger;
    class NodeObstacleContact;
    class ObstacleMultigrid;

    /// A step with a rigid obstacle by one multigrid cycle after the other on the nonlinear problem itself, without Newton's
    /// linear solves: the least energy of a displacement in 3D with gap_i(u) >= 0 at the contact nodes.
    ///
    /// A cycle smooths, corrects, and smooths. The smoothing is a polynomial of degree three in the tangent and in springs of
    /// each node's own stiffness along the normals of the nodes in contact, preconditioned by the diagonal blocks. The
    /// correction is that of the coarse levels of ObstacleMultigrid, which leaves those normals out, and goes as far in it and
    /// in the last cycle's whole step as their quadratic model has its least. No step takes a node through the obstacle or an
    /// element to less than half its volume, and each is halved until the forces at its end no longer pull ahead by more than
    /// half of what they did, or the energy is less. The multipliers are what balances the material's forces along the normals.
    ///
    /// The tangent and the levels serve some twenty cycles: LDP24AT in TET4, 467k dofs in 16 load steps, takes 1.6 s on a
    /// GH200, Newton with ObstacleMultigrid 3.3. A membrane pump takes as long as with Newton, 1.2 times on Grace; with a
    /// Poisson ratio of 0.46 to 0.485, where Newton fails in two runs of three, it converges. On one rank.
    class ObstacleCycle {
    public:
        struct Options {
            int max_it{500};
            /// The cycles without a merit below nine tenths of the least so far before it gives up. Those that converge have 181
            /// at most, a membrane pump's while it buckles.
            int max_stall{200};
            /// Steps of the smoothing's polynomial.
            int degree{3};
            /// The cycles that a tangent serves with its levels.
            int tangent_each{21};
        };

        struct Problem {
            /// The stiffness of the nodes' equations, one for each dof, the same for a contact node's three.
            const real_t *k{nullptr};
            /// Of the merit. Where rounding leaves a cycle nothing to do before, the solve succeeds, too.
            real_t        tol{0};
            /// What is to fall below tol: of the energy's gradient r at u, with the contact updated there.
            std::function<real_t(const real_t *const u, const real_t *const r)> merit;
            /// The tangent at u for the reactions of the residual r, with the obstacle's curvature, or, not `whole`, its positive
            /// part. All but Tangent::add and Tangent::state.
            std::function<int(const real_t *const u, const real_t *const r, const bool whole, ObstacleLevels::Tangent &tangent)>
                    linearize;
            /// Adds what of it is not the function's Hessian to its diagonal blocks, 6 entries a node, the curvature's positive
            /// part.
            std::function<int(const real_t *const u, const real_t *const r, real_t *const blocks)> add_to_blocks;
        };

        /// It takes turns with `multigrid`, of the same function and contact, whose levels, bounds and vectors it works with:
        /// it makes levels of its own in every solve and leaves none. Null, with a message, for a function it cannot take.
        static std::shared_ptr<ObstacleCycle> create(const std::shared_ptr<Function>            &f,
                                                     const std::shared_ptr<NodeObstacleContact> &contact,
                                                     const ObstacleMultigrid                    &multigrid,
                                                     const Options                              &options);
        ~ObstacleCycle();

        /// Whether an element collapses on the way from u to v: it would not start at v.
        bool collapses(const real_t *const u, const real_t *const v) const;

        /// From u, the constrained dofs at their values, to the solution. Where it fails, u is the last cycle's.
        int solve(const Problem &problem, real_t *const u);

        /// Forgets what the next solve would start from: it does as the first does.
        void reset();

        /// The last solve's.
        int  iterations() const;
        bool stalled() const;
        bool capped() const;
        /// The merit at the u it started from, and at the one it left.
        real_t first_merit() const;
        real_t last_merit() const;

        void account(MemoryLedger &ledger) const;

    private:
        ObstacleCycle();

        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_OBSTACLE_CYCLE_HPP
