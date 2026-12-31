#ifndef SFEM_AMG_OPTIONS_HPP
#define SFEM_AMG_OPTIONS_HPP

#include <cstddef>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"

namespace sfem {

    /// The functions of a coarse level on each of its aggregates.
    enum class AMGCoarseSpace {
        SMOOTHED_MODES,  ///< the near-null space of the matrix, smoothed across the aggregates
        AFFINE           ///< affine functions on groups of nodes that depend on the mesh only (sfem_affine_aggregation.hpp)
    };

    struct AMGOptions {
        AMGCoarseSpace coarse_space{AMGCoarseSpace::SMOOTHED_MODES};
        /// AFFINE: the nodes in a group of the first coarse level, and its groups in one of the next. 0: 4 on the host; 16
        /// on the device, for which few levels with a larger dense inverse are faster.
        int group_nodes{64};
        /// The fewest of them: fewer do not carry an affine function in each component well.
        static constexpr int LEAST_GROUP_NODES = 12;
        int group_groups{0};
        /// The share of a node's largest coupling (the negative trace of the block) an entry must reach to
        /// be a strong connection. Below zero: 0.3 for a scalar problem, 0.1 for a displacement, whose
        /// prolongation is smoothed over the weak ones too (small aggregates would fill the coarse levels).
        real_t strength{-1};
        /// The prolongation is (I - prolongation_damping / lambda D^-1 A) T, lambda the largest eigenvalue of
        /// D^-1 A, T constant (the rigid body modes) on each aggregate.
        real_t prolongation_damping{1.6};
        /// Chebyshev steps before and after the coarse correction, and the part of the spectrum of D^-1 A
        /// they damp: [smoother_band, 1] lambda. 0: 0.2, for AFFINE, whose first coarse level is coarser, 0.1.
        int    smoothing_steps{2};
        real_t smoother_band{0};
        /// No level is added below one with this many degrees of freedom, whose inverse is stored. 0: 400, for AFFINE on
        /// the device 2500.
        ptrdiff_t coarsest_dofs{0};
        int       max_levels{12};
        /// Set up on the device, a level with this many nodes or fewer continues on the host, which is faster
        /// for the small ones.
        ptrdiff_t device_rows{2000};
        /// Distributed, a level with this many degrees of freedom or fewer on all ranks together is gathered: each
        /// rank continues with all of it. At least coarsest_dofs.
        ptrdiff_t gathered_dofs{20000};
        /// Prints the levels.
        bool verbose{false};

        /// With the values that a 0 above stands for.
        AMGOptions resolved(const ExecutionSpace es) const {
            AMGOptions ret    = *this;
            const bool affine = coarse_space == AMGCoarseSpace::AFFINE, device = es == EXECUTION_SPACE_DEVICE;
            if (!group_groups) ret.group_groups = device ? 16 : 4;
            if (smoother_band == 0) ret.smoother_band = affine ? real_t(0.1) : real_t(0.2);
            if (!coarsest_dofs) ret.coarsest_dofs = affine && device ? 2500 : 400;
            return ret;
        }
    };

}  // namespace sfem

#endif  // SFEM_AMG_OPTIONS_HPP
