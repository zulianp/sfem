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
    /// the rigid body modes for a displacement. For a symmetric positive (semi)definite Hessian, on one
    /// process.
    ///
    /// The finest level applies the matrix assembled to coarsen from, or `A` where given: a matrix-free
    /// operator, with which that matrix is not kept. All matrices are in blocks, in single precision;
    /// the hierarchy is built on the host for both spaces.
    std::shared_ptr<Multigrid<real_t>> create_amg(const std::shared_ptr<Function>         &f,
                                                  const SharedBuffer<real_t>              &x,
                                                  const ExecutionSpace                     es,
                                                  const AMGOptions                        &options = {},
                                                  const std::shared_ptr<Operator<real_t>> &A       = nullptr);

    /// near_null of smoothed_aggregation for a displacement of `dim` components on nodes at `points`:
    /// 3 modes in 2D, 6 in 3D.
    SharedBuffer<real_t> rigid_body_modes(const ptrdiff_t n_nodes, const int dim, const geom_t *const *const points);

}  // namespace sfem

#endif  // SFEM_AMG_HPP
