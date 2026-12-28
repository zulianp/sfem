#ifndef SFEM_SMOOTHED_AGGREGATION_HPP
#define SFEM_SMOOTHED_AGGREGATION_HPP

#include <memory>
#include <vector>

#include "sfem_BSR.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "sfem_near_null_space.hpp"

namespace sfem {

    class AMGHalo;

    /// The matrices of a hierarchy are stored in single precision: a preconditioner's entries need no
    /// more, and the traffic of a product is half.
    using AMGMatrix = BSR<count_t, idx_t, float, real_t>;

    struct AMGOptions {
        /// The share of a node's largest coupling (the negative trace of the block) an entry must reach to
        /// be a strong connection. Below zero: 0.3 for a scalar problem, 0.1 for a displacement, whose
        /// prolongation is smoothed over the weak ones too (small aggregates would fill the coarse levels).
        real_t strength{-1};
        /// The prolongation is (I - prolongation_damping / lambda D^-1 A) T, lambda the largest eigenvalue of
        /// D^-1 A, T constant (the rigid body modes) on each aggregate.
        real_t prolongation_damping{1.6};
        /// Chebyshev steps before and after the coarse correction, and the part of the spectrum of D^-1 A
        /// they damp: [smoother_band, 1] lambda.
        int    smoothing_steps{2};
        real_t smoother_band{0.2};
        /// No level is added below one with this many degrees of freedom, whose inverse is stored.
        ptrdiff_t coarsest_dofs{400};
        int       max_levels{12};
        /// Set up on the device, a level with this many nodes or fewer continues on the host, which is faster
        /// for the small ones.
        ptrdiff_t device_rows{2000};
        /// Distributed, a level with this many degrees of freedom or fewer on all ranks together is gathered: each
        /// rank continues with all of it. At least coarsest_dofs.
        ptrdiff_t gathered_dofs{20000};
        /// Prints the levels.
        bool verbose{false};
    };

    /// The transpose of a prolongation P, whose blocks stay where they are: row c has the blocks entry[k] of P,
    /// in its rows row[k], ascending, for k = row_ptr[c] ... row_ptr[c + 1] - 1.
    struct AMGTranspose {
        SharedBuffer<count_t> row_ptr;
        SharedBuffer<idx_t>   row;
        SharedBuffer<count_t> entry;

        ptrdiff_t rows() const { return ptrdiff_t(row_ptr->size()) - 1; }
    };

    /// One level: A x = b with A in blocks, the inverses of its diagonal blocks, the largest eigenvalue of
    /// D^-1 A; the prolongation from the next level (null on the last) and its transpose.
    /// Distributed, the rows of A are the nodes owned here and its columns these and the ghosts (`halo`). The
    /// prolongation has rows for the ghosts too, its columns the next level's nodes here; the restriction those for the
    /// owned nodes of the next level, which read the ghosts' entries.
    struct AMGLevel {
        std::shared_ptr<AMGMatrix> A;
        SharedBuffer<float>        inverse_diagonal;
        real_t                     lambda{0};
        std::shared_ptr<AMGMatrix> prolongation;
        AMGTranspose               restriction;
        std::shared_ptr<AMGHalo>   halo;  ///< null on one rank
    };

    struct AMGHierarchy {
        std::vector<AMGLevel> levels;
        /// The inverse of the last level's matrix, dense, row by row: the pseudoinverse where the matrix
        /// has a kernel (the rigid body modes of a body no one holds). Null where
        /// coarsening stopped too early for one: the last level is then smoothed.
        SharedBuffer<float> coarsest_inverse;
        /// The last level's matrix of all ranks and what follows it, on each of them; null on one rank, and where
        /// coarsening stopped too early.
        std::shared_ptr<AMGHierarchy> gathered;

        /// Stored entries of all levels over those of the first.
        double operator_complexity() const;
    };

    /// Smoothed aggregation (Vanek, Mandel, Brezina 1996), for a symmetric positive (semi)definite A, on the
    /// device where the buffers of A and `space` are there (its small levels on the host), else on the
    /// host. The coarse levels leave out the dofs held in `space`.
    /// Distributed, the first level's halo is `halo`. Aggregates stay within a rank; the prolongation is smoothed
    /// across them.
    AMGHierarchy smoothed_aggregation(const std::shared_ptr<AMGMatrix> &A,
                                      const NearNullSpace              &space,
                                      const AMGOptions                 &options,
                                      const std::shared_ptr<AMGHalo>   &halo = nullptr);

    /// The level of A with what its smoother needs, without transfers.
    AMGLevel smoothed_level(const std::shared_ptr<AMGMatrix> &A, const std::shared_ptr<AMGHalo> &halo = nullptr);

    /// The inverses of the diagonal blocks of A, a dof without a stiffness of its own left at zero.
    SharedBuffer<float> inverse_diagonal_blocks(const AMGMatrix &A);

}  // namespace sfem

#endif  // SFEM_SMOOTHED_AGGREGATION_HPP
