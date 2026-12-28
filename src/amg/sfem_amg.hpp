#ifndef SFEM_AMG_HPP
#define SFEM_AMG_HPP

#include <memory>

#include "sfem_ForwardDeclarations.hpp"
#include "sfem_Multigrid.hpp"
#include "sfem_aliases.hpp"
#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    /// One cycle of algebraic multigrid, a preconditioner for CG on the Hessian of `f` at `x` (null for a
    /// linear problem): smoothed aggregation, the near-null space the constant for a scalar problem and
    /// the rigid body modes for a displacement. For a symmetric positive (semi)definite Hessian, on any
    /// number of ranks. From elements of order two the first step is to the linear elements on their corners,
    /// aggregates come after it (sfem_corner_transfer.hpp).
    ///
    /// The finest level applies the matrix assembled to coarsen from, or `A` where given: a matrix-free
    /// operator, with which that matrix is not kept. The set-up is in single precision, the solve reads
    /// blocks of 16-bit integers (sfem_amg_codes.hpp), or the floats of a scalar problem. The set-up runs in
    /// `es`, on the device but for its small levels and, on several ranks, those after the corners' step.
    std::shared_ptr<Multigrid<real_t>> create_amg(const std::shared_ptr<Function>         &f,
                                                  const SharedBuffer<real_t>              &x,
                                                  const ExecutionSpace                     es,
                                                  const AMGOptions                        &options = {},
                                                  const std::shared_ptr<Operator<real_t>> &A       = nullptr);

}  // namespace sfem

#endif  // SFEM_AMG_HPP
