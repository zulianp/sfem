#ifndef SFEM_AMG_CODES_HPP
#define SFEM_AMG_CODES_HPP

#include <memory>

#include "sfem_aliases.hpp"
#include "sfem_smoothed_aggregation.hpp"

namespace sfem {

    /// The blocks of a level's matrix or prolongation as the solve reads them: 16-bit integers times a power
    /// of two of their block, 24 bytes with its column in place of 40 for 3 x 3, 80 in place of 148 for
    /// 6 x 6. An entry is off by up to 2^-15 of the largest of its block, which costs CG no iterations, or
    /// a few on thin bodies. A diagonal block has two codes, off by 2^-30: a valve with thin membranes takes 100
    /// iterations in single precision, 107 so, 427 with one.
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

    /// Clears the rows and columns of D that A does not have: functions that are zero on their group, as the slope across
    /// a flat one.
    template <typename T>
    SFEM_HOST_DEVICE inline void drop_empty(const int n, const float *const A, T *const D) {
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                if (A[r * (n + 1)] == 0 || A[c * (n + 1)] == 0) D[r * n + c] = 0;
            }
        }
    }

    /// The affine functions in each component of blocks of n x n: 4 in 3D (4, 12), 3 in 2D (3, 6).
    SFEM_HOST_DEVICE constexpr int affine_functions(const int n) { return n % 4 == 0 ? 4 : 3; }

    /// The largest block of a level: 12 x 12.
    constexpr int AMG_MAX_ENTRIES = 144;

    /// Of A, in its memory space.
    /// `frame`: of a matrix on groups with the affine functions on them (sfem_affine_aggregation.hpp), their frames. What
    /// the codes of a row's other blocks leave out goes to its diagonal block then, as it acts on a function that is
    /// affine on the whole body: the codes add no energy to one. LDP24HX takes 61 iterations without it, with it the 40 of
    /// the matrix in float32.
    AMGCodes encode(const AMGMatrix &A, const bool with_rest, const SharedBuffer<real_t> &frame = nullptr);

    /// D += (E T + (E T)^T) / 2 for blocks of n x n: E what the codes of the block (i, j) leave out, T takes the functions
    /// of group i, of which those with a slope are F - 1 in each component, to those of group j.
    template <typename T>
    SFEM_HOST_DEVICE inline void add_affine_rest(const int           n,
                                                 const int           F,
                                                 const real_t *const frame_i,
                                                 const real_t *const frame_j,
                                                 const float *const  E,
                                                 T *const            D) {
        const T ratio = T(frame_i[3] / frame_j[3]);
        for (int c = 0; c < n; c += F) {
            for (int p = 0; p < F; ++p) {
                const T shift = p > 0 ? T((frame_j[p - 1] - frame_i[p - 1]) * frame_i[3]) : T(1);
                for (int r = 0; r < n; ++r) {
                    const T half = T(0.5) * (shift * E[r * n + c] + (p > 0 ? ratio * E[r * n + c + p] : T(0)));
                    D[r * n + c + p] += half;
                    D[(c + p) * n + r] += half;
                }
            }
        }
    }

    /// The product with a level's codes on the device: y = A x, and in the same pass over the rows what a cycle does with it.
    class SmoothedProduct : public Operator<real_t> {
    public:
        /// p = beta p + D (A x - b), D the inverse diagonal blocks, on the device; x null for zero. r = A x - b, if not null.
        virtual void smooth(const float *const  D,
                            const real_t *const b,
                            const real_t *const x,
                            const real_t        beta,
                            real_t *const       p,
                            real_t *const       r) = 0;
    };

    /// A x for a y of zeros (OperatorOutput: what else it may hold), where the arrays of A are.
    std::shared_ptr<Operator<real_t>> product_op(const AMGCodes &A);

    /// P^T x likewise, R the transpose of P, its arrays where those of P are.
    std::shared_ptr<Operator<real_t>> transposed_op(const AMGCodes &P, const AMGTranspose &R);

}  // namespace sfem

#endif  // SFEM_AMG_CODES_HPP
