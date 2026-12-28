#ifndef SFEM_AMG_CODES_HPP
#define SFEM_AMG_CODES_HPP

#include <memory>

#include "sfem_aliases.hpp"
#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    /// The blocks of a level's matrix or prolongation as the solve reads them: 16-bit integers times a power
    /// of two of their block, 24 bytes with its column in place of 40 for 3 x 3, 80 in place of 148 for
    /// 6 x 6. An entry is off by up to 2^-15 of the largest of its block, which costs CG no iterations, or
    /// a few on thin bodies. A diagonal block has two codes, off by 2^-30: LDP25F takes 100 iterations in single
    /// precision, 107 so, 427 with one.
    struct AMGCodes {
        int                   row_block{0}, col_block{0};
        ptrdiff_t             block_rows{0}, block_cols{0};
        SharedBuffer<count_t> row_ptr;
        SharedBuffer<idx_t>   col_idx;
        /// amg_code_words(row_block * col_block) words of each block: its integers row by row, then the biased
        /// exponent of their factor, as in a float.
        SharedBuffer<int> codes;
        /// What the codes of the diagonal blocks leave, a block for each row.
        /// Null for a prolongation.
        SharedBuffer<int> rest;
    };

    constexpr int amg_code_words(const int entries) { return (entries + 2) / 2; }

    /// The largest block of a level: 6 x 6.
    constexpr int AMG_MAX_ENTRIES = 36;

    /// Of A, in its memory space.
    AMGCodes encode(const AMGMatrix &A, const bool with_rest);

    /// y += A x, where the arrays of A are.
    std::shared_ptr<Operator<real_t>> product_op(const AMGCodes &A);

    /// y += P^T x, R the transpose of P, its arrays where those of P are.
    std::shared_ptr<Operator<real_t>> transposed_op(const AMGCodes &P, const AMGTranspose &R);

}  // namespace sfem

#endif  // SFEM_AMG_CODES_HPP
