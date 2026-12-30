#ifndef SFEM_AMG_CUDA_HPP
#define SFEM_AMG_CUDA_HPP

#include <cstddef>
#include <memory>

#include "sfem_base.hpp"
#include "sfem_mask.hpp"
#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    /// y += D x, D `n_blocks` full blocks of block_size (1, 2, 3, 4, 6 or 12), row by row; on `stream` (a
    /// cudaStream_t). SFEM_FAILURE for another block size.
    int d_block_diagonal_apply(const ptrdiff_t                  n_blocks,
                               const int                        block_size,
                               const float *const SFEM_RESTRICT  D,
                               const real_t *const SFEM_RESTRICT x,
                               real_t *const SFEM_RESTRICT       y,
                               void *const                      stream);

    /// A matrix whose arrays are on the device: y += A x there.
    std::shared_ptr<AMGMatrix> d_amg_matrix(const ptrdiff_t              block_rows,
                                            const ptrdiff_t              block_cols,
                                            const int                    row_block,
                                            const int                    col_block,
                                            const SharedBuffer<count_t> &rowptr,
                                            const SharedBuffer<idx_t>   &colidx,
                                            const SharedBuffer<float>   &values);

    /// y += P^T x on the device, R the transpose of P, in blocks of 1 x 1.
    std::shared_ptr<Operator<real_t>> d_transposed_op(const std::shared_ptr<AMGMatrix> &P, const AMGTranspose &R);

    /// The rows and columns of the dofs in `constrained` (on the device) become those of the identity.
    void d_constrain(AMGMatrix &A, const mask_t *const constrained, void *const stream);

    /// To the diagonal blocks of a matrix in blocks of 3 x 3 (AddNodeBlocks).
    void d_add_node_blocks(const ptrdiff_t      n,
                           const count_t *const rowptr,
                           const idx_t *const   colidx,
                           const real_t *const  blocks,
                           float *const         values,
                           void *const          stream);

    /// While it is held, the steps of a set-up in this thread take their work memory from one pool (DeviceWork::share).
    std::shared_ptr<void> d_shared_work();

    /// While it is held, the levels that this thread makes one after the other take their memory from one pool, too
    /// (DeviceWork::hold).
    std::shared_ptr<void> d_held_work();

    /// Memory of a level, of any value (d_result), and the BLAS whose vectors are from there.
    template <typename T>
    SharedBuffer<T>               d_level_buffer(const ptrdiff_t n);
    std::shared_ptr<BLAS<real_t>> d_level_blas();

}  // namespace sfem

#endif  // SFEM_AMG_CUDA_HPP
