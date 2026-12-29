#ifndef SFEM_OBSTACLE_MULTIGRID_HPP
#define SFEM_OBSTACLE_MULTIGRID_HPP

#include <memory>

#include "sfem_AMGOptions.hpp"
#include "sfem_Operator.hpp"
#include "sfem_base.hpp"
#include "sfem_element_level.hpp"

namespace sfem {

    class Function;
    class MemoryLedger;
    class NodeObstacleContact;
    template <typename T>
    class TeamOperator;

    /// The QP of NodeObstacleStep, min_s s . K s / 2 + r . s with n_i . s_i <= gap_i at the contact nodes, by an active set
    /// method on truncated multigrid (Kornhuber 1994; Graeser and Kornhuber 2009) with affine functions on fixed groups of
    /// nodes for its coarse spaces (sfem_affine_aggregation.hpp).
    ///
    /// An iteration holds the nodes that the gradient pushes against the bound they are at, minimises over the rest with a few
    /// steps of CG, one cycle its preconditioner, and brings the result back within the bounds node by node: that far where
    /// the energy falls enough, else to the least of it on the way. Nodes that leave their bounds only to be brought back
    /// are held until a step gets through, and so are, at the start, those the last solve held: LDP24AT takes 85 cycles for
    /// six Newton steps with new levels in each, 145 without the first, 103 without the second. Projected gradient steps in
    /// between find the nodes to hold. Every iterate is within the bounds and lowers the energy (but for Problem::stationary).
    /// The levels serve the next tangents, until CG has taken more with them than new ones cost. On one rank.
    class ObstacleMultigrid {
    public:
        struct Options {
            AMGOptions amg;
            /// The share of its residual that the minimisation over the free part leaves.
            real_t forcing{0.1};
            /// The iterations before it gives up, and CG's within one.
            int max_it{60};
            int cg_max_it{60};
            /// The iterations without a gradient below nine tenths of the least so far before it gives up. Over the valve
            /// cases the solves that converge have three at most; the others, of a body that turns with next to no stiffness
            /// and meets one bound after the other, went on for forty and more.
            int max_stall{8};
            int gradient_steps{2};
            /// Over the diagonal's: a step by a tenth of the body's size along which the curvature is less counts as one of
            /// negative curvature.
            real_t least_curvature{1e-5};
        };

        struct Problem {
            /// y = K x, y overwritten; on the host the one a region runs, too, where there is one.
            std::shared_ptr<Operator<real_t>>     K;
            std::shared_ptr<TeamOperator<real_t>> team_K;
            /// Whether K is a stored tangent (INEXACT, SELL). It is the finest level then, where the coarse matrices can be made
            /// of the elements' tangents (sfem_element_level.hpp): nothing is assembled. Otherwise that is a copy of the matrix
            /// in 16 bits, whose cycles are faster than a double precision BSR's (0.39 s against 0.49 for LDP24AT in TET10 on
            /// a GH200) and the matrix-free product's.
            bool stored{false};
            /// The state K is of, and what K has beyond the function's Hessian there.
            const real_t *state{nullptr};
            AddNodeBlocks add;
            const real_t *r{nullptr};
            /// The values of the constrained dofs of s; the rest is where the iteration starts. May be s.
            const real_t *start{nullptr};
            /// S and a bound on the eigenvalues of S K S, one entry for each contact node's three: the gradient steps' lengths.
            const real_t *scale{nullptr};
            const real_t *inverse_scale{nullptr};
            real_t        max_eig{0};
            /// On the norm of the gradient less the reactions.
            real_t atol{0};
            /// A stationary point will do: CG goes on past directions of no positive curvature, and the solve fails on them only
            /// where a step that meets a bound descends along one. For those of a few elements, of which the step has little.
            bool stationary{false};
        };

        static std::shared_ptr<ObstacleMultigrid> create(const std::shared_ptr<Function>            &f,
                                                         const std::shared_ptr<NodeObstacleContact> &contact,
                                                         const Options                              &options);
        ~ObstacleMultigrid();

        /// s, with the contact's gaps and normals as they stand. Fails on a direction of no positive curvature, where it
        /// stalls, and at max_it.
        int solve(const Problem &problem, real_t *const s);

        /// Forgets the levels and the nodes the last solve held: the next one starts as the first does.
        void reset();

        /// The last solve's: CG's iterations, whether it met negative curvature, stalled, or stopped at max_it.
        int  iterations() const;
        bool met_negative_curvature() const;
        bool stalled() const;
        /// How far below zero that curvature was, over the direction's in the diagonal S^-2: a shift of K's diagonal by more
        /// of it makes the direction one of positive curvature.
        real_t deficit() const;
        bool   capped() const;

        void account(MemoryLedger &ledger) const;

    private:
        ObstacleMultigrid();

        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_OBSTACLE_MULTIGRID_HPP
