#ifndef SFEM_SMOOTHED_AGGREGATION_HPP
#define SFEM_SMOOTHED_AGGREGATION_HPP

#include <memory>
#include <vector>

#include "sfem_AMGOptions.hpp"
#include "sfem_BSR.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "sfem_near_null_space.hpp"

namespace sfem {

    class AMGHalo;
    struct JoinedNodes;

    /// The matrices of a hierarchy are stored in single precision: a preconditioner's entries need no
    /// more, and the traffic of a product is half.
    using AMGMatrix = BSR<count_t, idx_t, float, real_t>;

    /// The transpose of a prolongation P, whose blocks stay where they are: row c has the blocks entry[k] of P,
    /// in its rows row[k], ascending, for k = row_ptr[c] ... row_ptr[c + 1] - 1.
    struct AMGTranspose {
        SharedBuffer<count_t> row_ptr;
        SharedBuffer<idx_t>   row;
        SharedBuffer<count_t> entry;

        ptrdiff_t rows() const { return ptrdiff_t(row_ptr->size()) - 1; }
    };

    /// One level: A x = b with A in blocks, the inverses of its diagonal blocks, on the finest one those of the nodes that are
    /// joined (null for none), the largest eigenvalue of D^-1 A for the D^-1 that they make; the prolongation from the next level
    /// (null on the last) and its transpose. Distributed, the rows of A are the nodes owned here and its columns these and the
    /// ghosts (`halo`). The prolongation has rows for the ghosts too, its columns the next level's nodes here; the restriction
    /// those for the owned nodes of the next level, which read the ghosts' entries.
    struct AMGLevel {
        std::shared_ptr<AMGMatrix> A;
        SharedBuffer<float>        inverse_diagonal;
        std::shared_ptr<JoinedNodes> joined;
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

    /// The modes of the bodies of a matrix that nothing holds.
    struct FreeModes {
        int                  modes{0};  ///< 0: every body is held
        SharedBuffer<double> values;    ///< [dof][mode], orthonormal on each body, zero on one that is held
        SharedBuffer<idx_t>  part;      ///< the body of each dof
        double               shift{0};  ///< the largest diagonal entry of the matrix, the energy they get for its inverse
    };

    /// What single precision leaves of A v, over the largest row sum of the coarsest matrix A, is below, v a unit mode of a
    /// body nothing holds. Of smoothed modes: up to 2.4e-5 for beams of 1:100, against 1.1e-4 for such beams held at one end.
    /// Of affine functions, whose coarse matrices are sums over the elements: up to 2.5e-7, against 2.2e-5.
    constexpr double ROUNDING_OF_SMOOTHED_MODES = 5e-5;
    constexpr double ROUNDING_OF_AFFINE         = 2e-6;

    /// The inverse of the last level's matrix, in its memory space; on a body nothing holds the pseudoinverse, which leaves
    /// out the modes the matrix maps to zero: up to `rounding`, whose inverse would be all there is.
    SharedBuffer<float> dense_inverse(const AMGMatrix     &A,
                                      const NearNullSpace &space,
                                      const double         rounding = ROUNDING_OF_SMOOTHED_MODES);

    /// The inverses of the diagonal blocks of A, in its memory space, a dof without a stiffness of its own left at zero.
    SharedBuffer<float> inverse_diagonal_blocks(const AMGMatrix &A);

}  // namespace sfem

#endif  // SFEM_SMOOTHED_AGGREGATION_HPP
