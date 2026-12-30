#ifndef SFEM_AMG_HPP
#define SFEM_AMG_HPP

#include <functional>
#include <memory>

#include "sfem_ForwardDeclarations.hpp"
#include "sfem_Multigrid.hpp"
#include "sfem_affine_aggregation.hpp"
#include "sfem_aliases.hpp"
#include "sfem_element_level.hpp"
#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    class BSRTangent;
    class MemoryLedger;

    /// One cycle of algebraic multigrid, a preconditioner for CG on the Hessian of `f` at `x` (null for a
    /// linear problem): smoothed aggregation, the near-null space the constant for a scalar problem and
    /// the rigid body modes for a displacement. For a symmetric positive (semi)definite Hessian, on any
    /// number of ranks. From elements of order two the first step is to the linear elements on their corners,
    /// aggregates come after it (sfem_corner_transfer.hpp).
    ///
    /// The finest level applies the matrix assembled to coarsen from, or `A` where given: an operator without a matrix,
    /// which may move on with the state while the levels stay. That matrix is not kept then, and on TET10 not even made
    /// (sfem_element_level.hpp). The set-up is in single precision, the solve reads blocks of 16-bit integers
    /// (sfem_amg_codes.hpp), or the floats of a scalar problem. The set-up runs in `es`, on the device but for its small
    /// levels.
    std::shared_ptr<Multigrid<real_t>> create_amg(const std::shared_ptr<Function>         &f,
                                                  const SharedBuffer<real_t>              &x,
                                                  const ExecutionSpace                     es,
                                                  const AMGOptions                        &options = {},
                                                  const std::shared_ptr<Operator<real_t>> &A       = nullptr,
                                                  const std::shared_ptr<AffineSpaces>     &spaces  = nullptr);

    /// Starts what the first set-up in `es` would wait for, tens of milliseconds on the device: the library that inverts
    /// the coarsest matrix loads meanwhile. For solvers that make their levels later.
    void prepare_amg(const ExecutionSpace es);

    /// The Hessian of `f` at `x` as create_amg coarsens it: in single precision, the rows and columns of the constrained
    /// dofs those of the identity. `add` adds to its diagonal blocks before they are, if given. Null where it fails.
    std::shared_ptr<AMGMatrix> amg_matrix(const std::shared_ptr<Function> &f,
                                          const real_t *const              x,
                                          const ExecutionSpace             es,
                                          const AddNodeBlocks             &add = {});
    /// The same in the values of a tangent there is, of 4 bytes each, which the matrix shows: for one linearisation after
    /// the other. `constrained`: a bit per dof, where the tangent is. `stored`: BSRTangent::assemble.
    std::shared_ptr<AMGMatrix> amg_matrix(const std::shared_ptr<BSRTangent> &tangent,
                                          const real_t *const                x,
                                          const SharedBuffer<mask_t>        &constrained,
                                          const AddNodeBlocks               &add    = {},
                                          const bool                         stored = false);

    /// The multigrid of AMGCoarseSpace::AFFINE for A. Where the spaces have normals (HeldNormals) its corrections leave
    /// out the ones held.
    class AffineMultigrid {
    public:
        /// The finest level applies A, or `finest` where given. Without `smoothed` for Multigrid::correct alone: the finest
        /// level has neither an operator nor a smoother, A is not kept and the coarse matrices do not follow other normals.
        static std::shared_ptr<AffineMultigrid> create(const std::shared_ptr<AffineSpaces>     &spaces,
                                                       const std::shared_ptr<AMGMatrix>        &A,
                                                       const AMGOptions                        &options,
                                                       const std::shared_ptr<Operator<real_t>> &finest   = nullptr,
                                                       const bool                               smoothed = true);
        /// The same from the level of the mesh, smoothed where it has its blocks, and the matrix on its corners.
        static std::shared_ptr<AffineMultigrid> create(const std::shared_ptr<AffineSpaces> &spaces,
                                                       const ElementLevel                  &mesh,
                                                       const AMGOptions                    &options);
        ~AffineMultigrid();

        /// One cycle, a preconditioner for flexible CG.
        const std::shared_ptr<Multigrid<real_t>> &cycle() const;

        /// To call once other normals are held: the finest smoother's blocks at the nodes that may be held follow, and with
        /// `coarse` the coarse matrices, which otherwise stay those of the normals held before. (The transfers read the
        /// normals.) The products with A and the bounds of the smoothers stay.
        void update_normals(const bool coarse = true);

        /// The levels' matrices and groups (STEP).
        void account(MemoryLedger &ledger) const;

    private:
        AffineMultigrid();

        class Impl;
        std::unique_ptr<Impl> impl_;
    };

    /// The coarse spaces of AMGCoarseSpace::AFFINE in `es`, for all linearisations with the same held dofs.
    std::shared_ptr<AffineSpaces> create_affine_spaces(const std::shared_ptr<Function> &f,
                                                       const ExecutionSpace             es,
                                                       const AMGOptions                &options = {});

}  // namespace sfem

#endif  // SFEM_AMG_HPP
