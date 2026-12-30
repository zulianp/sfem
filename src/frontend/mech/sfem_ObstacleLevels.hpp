#ifndef SFEM_OBSTACLE_LEVELS_HPP
#define SFEM_OBSTACLE_LEVELS_HPP

#include <memory>

#include "sfem_AMGOptions.hpp"
#include "sfem_Operator.hpp"
#include "sfem_affine_aggregation.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "sfem_element_level.hpp"

namespace sfem {

    class AffineMultigrid;
    class BSRTangent;
    class Function;
    class MemoryLedger;
    template <typename T>
    class TeamOperator;

    /// The levels of ObstacleMultigrid and ObstacleCycle: affine functions on fixed groups of nodes
    /// (sfem_affine_aggregation.hpp), whose corrections leave out the normals held at the nodes in contact. The groups are
    /// the mesh's, and stay until other dofs are constrained. On one rank, for a displacement in 3D with a symmetric tangent.
    class ObstacleLevels {
    public:
        /// A linearisation, with the obstacle's curvature.
        struct Tangent {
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
            /// Whether the levels' cycle is asked for, or the corrections of the coarse ones alone (Multigrid::correct).
            bool smoothed{true};
        };

        /// Null, with a message, for a function it cannot take.
        static std::shared_ptr<ObstacleLevels> create(const std::shared_ptr<Function>    &f,
                                                      const std::shared_ptr<HeldNormals> &held,
                                                      const AMGOptions                   &options);

        /// Reads the constrained dofs; where they are others than before there are no levels any more, and the groups new.
        void update_constraints();
        /// A bit per dof, where the function runs.
        const SharedBuffer<mask_t> &constrained() const { return mask_; }

        /// The levels of this tangent, with the normals held now, in place of those there are.
        int make(const Tangent &tangent);
        /// Null for none.
        const std::shared_ptr<AffineMultigrid> &get() const { return levels_; }
        void                                    drop() { levels_ = nullptr; }
        /// The same where none follow for now: on the device their memory is free for others then.
        void release() {
            drop();
            memory_ = nullptr;
        }

        void account(MemoryLedger &ledger) const;

    private:
        ObstacleLevels() = default;

        std::shared_ptr<Function>        f_;
        std::shared_ptr<HeldNormals>     held_;
        AMGOptions                       options_;
        std::shared_ptr<void>            memory_;   // the device's, for levels one after the other
        std::shared_ptr<BSRTangent>      tangent_;  // the matrix the levels are made of, where that is assembled
        std::shared_ptr<AffineSpaces>    spaces_;
        std::shared_ptr<AffineMultigrid> levels_;
        SharedBuffer<mask_t>             mask_, spaces_mask_;  // the latter on the host, what `spaces_` are of
    };

}  // namespace sfem

#endif  // SFEM_OBSTACLE_LEVELS_HPP
