#ifndef SFEM_BSR_SPMV_HPP
#define SFEM_BSR_SPMV_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "sfem_MatrixFreeLinearSolver.hpp"
#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "sfem_fixed_chunks.hpp"
#include "smesh_types.hpp"

namespace sfem {
    template <typename R, typename C, typename TStorage>
    int bsr_transpose_sym(const ptrdiff_t                     block_rows,
                          const ptrdiff_t                     block_cols,
                          const int                           row_block_size,
                          const int                           col_block_size,
                          const R* const SFEM_RESTRICT        a_rowptr,
                          const C* const SFEM_RESTRICT        a_colidx,
                          const TStorage* const SFEM_RESTRICT a_values,
                          R* const SFEM_RESTRICT              b_rowptr) {
        (void)row_block_size;
        (void)col_block_size;
        (void)a_values;

        for (ptrdiff_t i = 0; i <= block_cols; i++) {
            b_rowptr[i] = 0;
        }

        for (ptrdiff_t i = 0; i < block_rows; i++) {
            const R                      a_begin = a_rowptr[i];
            const R                      a_end   = a_rowptr[i + 1];
            const C* const SFEM_RESTRICT a_cols  = &a_colidx[a_begin];

            for (R a_k = 0, a_len = a_end - a_begin; a_k < a_len; a_k++) {
                b_rowptr[a_cols[a_k] + 1]++;
            }
        }

        for (ptrdiff_t i = 0; i < block_cols; i++) {
            b_rowptr[i + 1] += b_rowptr[i];
        }

        return SFEM_SUCCESS;
    }

    template <int RowBlockSize, int ColBlockSize, typename R, typename C, typename TStorage>
    void bsr_transpose_apply_static(const ptrdiff_t                     block_rows,
                                    const ptrdiff_t                     block_cols,
                                    const R* const SFEM_RESTRICT        a_rowptr,
                                    const C* const SFEM_RESTRICT        a_colidx,
                                    const TStorage* const SFEM_RESTRICT a_values,
                                    const R* const SFEM_RESTRICT        b_rowptr,
                                    C* const SFEM_RESTRICT              b_colidx,
                                    TStorage* const SFEM_RESTRICT       b_values,
                                    R* const SFEM_RESTRICT              next_workspace) {
        constexpr int block_matrix_size = RowBlockSize * ColBlockSize;

        for (ptrdiff_t i = 0; i < block_cols; i++) {
            next_workspace[i] = b_rowptr[i];
        }

        for (ptrdiff_t i = 0; i < block_rows; i++) {
            const C                      b_j     = static_cast<C>(i);
            const R                      a_begin = a_rowptr[i];
            const R                      a_end   = a_rowptr[i + 1];
            const C* const SFEM_RESTRICT a_cols  = &a_colidx[a_begin];

            for (R a_k = 0, a_len = a_end - a_begin; a_k < a_len; a_k++) {
                const C b_i    = a_cols[a_k];
                const R offset = next_workspace[b_i]++;

                b_colidx[offset] = b_j;

                const TStorage* const SFEM_RESTRICT a_block = &a_values[((ptrdiff_t)a_begin + a_k) * block_matrix_size];
                TStorage* const SFEM_RESTRICT       b_block = &b_values[(ptrdiff_t)offset * block_matrix_size];

                for (int d2 = 0; d2 < ColBlockSize; d2++) {
                    TStorage* const SFEM_RESTRICT b_row = &b_block[d2 * RowBlockSize];
                    for (int d1 = 0; d1 < RowBlockSize; d1++) {
                        b_row[d1] = a_block[d1 * ColBlockSize + d2];
                    }
                }
            }
        }
    }

    template <typename R, typename C, typename TStorage>
    void bsr_transpose_apply_dynamic(const ptrdiff_t                     block_rows,
                                     const ptrdiff_t                     block_cols,
                                     const int                           row_block_size,
                                     const int                           col_block_size,
                                     const R* const SFEM_RESTRICT        a_rowptr,
                                     const C* const SFEM_RESTRICT        a_colidx,
                                     const TStorage* const SFEM_RESTRICT a_values,
                                     const R* const SFEM_RESTRICT        b_rowptr,
                                     C* const SFEM_RESTRICT              b_colidx,
                                     TStorage* const SFEM_RESTRICT       b_values,
                                     R* const SFEM_RESTRICT              next_workspace) {
        const int block_matrix_size = row_block_size * col_block_size;

        for (ptrdiff_t i = 0; i < block_cols; i++) {
            next_workspace[i] = b_rowptr[i];
        }

        for (ptrdiff_t i = 0; i < block_rows; i++) {
            const C                      b_j     = static_cast<C>(i);
            const R                      a_begin = a_rowptr[i];
            const R                      a_end   = a_rowptr[i + 1];
            const C* const SFEM_RESTRICT a_cols  = &a_colidx[a_begin];

            for (R a_k = 0, a_len = a_end - a_begin; a_k < a_len; a_k++) {
                const C b_i    = a_cols[a_k];
                const R offset = next_workspace[b_i]++;

                b_colidx[offset] = b_j;

                const TStorage* const SFEM_RESTRICT a_block = &a_values[((ptrdiff_t)a_begin + a_k) * block_matrix_size];
                TStorage* const SFEM_RESTRICT       b_block = &b_values[(ptrdiff_t)offset * block_matrix_size];

                for (int d2 = 0; d2 < col_block_size; d2++) {
                    TStorage* const SFEM_RESTRICT b_row = &b_block[d2 * row_block_size];
                    for (int d1 = 0; d1 < row_block_size; d1++) {
                        b_row[d1] = a_block[d1 * col_block_size + d2];
                    }
                }
            }
        }
    }

    template <typename R, typename C, typename TStorage>
    void bsr_transpose_apply(const ptrdiff_t                     block_rows,
                             const ptrdiff_t                     block_cols,
                             const int                           row_block_size,
                             const int                           col_block_size,
                             const R* const SFEM_RESTRICT        a_rowptr,
                             const C* const SFEM_RESTRICT        a_colidx,
                             const TStorage* const SFEM_RESTRICT a_values,
                             const R* const SFEM_RESTRICT        b_rowptr,
                             C* const SFEM_RESTRICT              b_colidx,
                             TStorage* const SFEM_RESTRICT       b_values,
                             R* const SFEM_RESTRICT              next_workspace) {
        if (row_block_size == 3 && col_block_size == 3) {
            bsr_transpose_apply_static<3, 3>(
                    block_rows, block_cols, a_rowptr, a_colidx, a_values, b_rowptr, b_colidx, b_values, next_workspace);
        } else if (row_block_size == 6 && col_block_size == 6) {
            bsr_transpose_apply_static<6, 6>(
                    block_rows, block_cols, a_rowptr, a_colidx, a_values, b_rowptr, b_colidx, b_values, next_workspace);
        } else if (row_block_size == 3 && col_block_size == 6) {
            bsr_transpose_apply_static<3, 6>(
                    block_rows, block_cols, a_rowptr, a_colidx, a_values, b_rowptr, b_colidx, b_values, next_workspace);
        } else if (row_block_size == 6 && col_block_size == 3) {
            bsr_transpose_apply_static<6, 3>(
                    block_rows, block_cols, a_rowptr, a_colidx, a_values, b_rowptr, b_colidx, b_values, next_workspace);
        } else {
            bsr_transpose_apply_dynamic(block_rows,
                                        block_cols,
                                        row_block_size,
                                        col_block_size,
                                        a_rowptr,
                                        a_colidx,
                                        a_values,
                                        b_rowptr,
                                        b_colidx,
                                        b_values,
                                        next_workspace);
        }
    }

    template <typename R, typename C, typename TStorage>
    int bsr_transpose(const ptrdiff_t               block_rows,
                      const ptrdiff_t               block_cols,
                      const int                     row_block_size,
                      const int                     col_block_size,
                      const SharedBuffer<R>&        a_rowptr,
                      const SharedBuffer<C>&        a_colidx,
                      const SharedBuffer<TStorage>& a_values,
                      SharedBuffer<R>&              b_rowptr,
                      SharedBuffer<C>&              b_colidx,
                      SharedBuffer<TStorage>&       b_values) {
        const ptrdiff_t block_matrix_size = (ptrdiff_t)row_block_size * col_block_size;

        if ((ptrdiff_t)b_rowptr->size() != block_cols + 1) {
            b_rowptr = create_host_buffer<R>(block_cols + 1);
        }

        const R* const SFEM_RESTRICT        d_a_rowptr = a_rowptr->data();
        const C* const SFEM_RESTRICT        d_a_colidx = a_colidx->data();
        const TStorage* const SFEM_RESTRICT d_a_values = a_values->data();

        R* const SFEM_RESTRICT d_b_rowptr = b_rowptr->data();

        bsr_transpose_sym(block_rows, block_cols, row_block_size, col_block_size, d_a_rowptr, d_a_colidx, d_a_values, d_b_rowptr);

        const ptrdiff_t nblocks = d_b_rowptr[block_cols];

        if ((ptrdiff_t)b_colidx->size() != nblocks) {
            b_colidx = create_host_buffer<C>(nblocks);
        }

        if ((ptrdiff_t)b_values->size() != nblocks * block_matrix_size) {
            b_values = create_host_buffer<TStorage>(nblocks * block_matrix_size);
        }

        C* const SFEM_RESTRICT        d_b_colidx = b_colidx->data();
        TStorage* const SFEM_RESTRICT d_b_values = b_values->data();

        auto next_workspace = create_host_buffer<R>(block_cols);

        bsr_transpose_apply(block_rows,
                            block_cols,
                            row_block_size,
                            col_block_size,
                            d_a_rowptr,
                            d_a_colidx,
                            d_a_values,
                            d_b_rowptr,
                            d_b_colidx,
                            d_b_values,
                            next_workspace->data());

        return SFEM_SUCCESS;
    }

    template <typename R, typename C>
    void bsr_mm_sym(const ptrdiff_t              block_rows,
                    const ptrdiff_t              c_block_cols,
                    const R* const SFEM_RESTRICT a_rowptr,
                    const C* const SFEM_RESTRICT a_colidx,
                    const R* const SFEM_RESTRICT b_rowptr,
                    const C* const SFEM_RESTRICT b_colidx,
                    R* const SFEM_RESTRICT       c_rowptr,
                    R* const SFEM_RESTRICT       mask_workspace,
                    const int                    n_workspaces) {
        SFEM_UNUSED(n_workspaces);  // only the OpenMP region reads it
        const R unseen = smesh::invalid_idx<R>();

        c_rowptr[0] = 0;

#pragma omp parallel num_threads(n_workspaces)
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            R* const SFEM_RESTRICT mask = &mask_workspace[tid * c_block_cols];

            for (ptrdiff_t i = 0; i < c_block_cols; i++) {
                mask[i] = unseen;
            }

#pragma omp for schedule(static)
            for (ptrdiff_t i = 0; i < block_rows; i++) {
                R nnz = 0;

                const R                      a_begin = a_rowptr[i];
                const R                      a_end   = a_rowptr[i + 1];
                const C* const SFEM_RESTRICT a_cols  = &a_colidx[a_begin];

                for (R a_k = 0, a_len = a_end - a_begin; a_k < a_len; a_k++) {
                    const C a_j = a_cols[a_k];

                    const R                      b_begin = b_rowptr[a_j];
                    const R                      b_end   = b_rowptr[a_j + 1];
                    const C* const SFEM_RESTRICT b_cols  = &b_colidx[b_begin];

                    for (R b_k = 0, b_len = b_end - b_begin; b_k < b_len; b_k++) {
                        const C b_j = b_cols[b_k];

                        if (mask[b_j] != i) {
                            mask[b_j] = i;
                            nnz++;
                        }
                    }
                }

                c_rowptr[i + 1] = nnz;
            }
        }

        for (ptrdiff_t c_i = 0; c_i < block_rows; c_i++) {
            c_rowptr[c_i + 1] += c_rowptr[c_i];
        }
    }

    /// The diagonal block of block row `row`, or null if the row stores none.
    template <typename R, typename C, typename TStorage>
    TStorage* bsr_diagonal_block(const ptrdiff_t                     row,
                                 const R* const SFEM_RESTRICT        rowptr,
                                 const C* const SFEM_RESTRICT        colidx,
                                 const int                           block_size,
                                 TStorage* const SFEM_RESTRICT       values) {
        for (R k = rowptr[row]; k < rowptr[row + 1]; ++k) {
            if ((ptrdiff_t)colidx[k] == row) return &values[(ptrdiff_t)k * block_size * block_size];
        }
        return nullptr;
    }

    /// The scalar diagonal, `out[row * block_size + d]` the entry (d, d) of the row's diagonal
    /// block; zero where a row stores none.
    template <typename R, typename C, typename TStorage, typename T>
    void bsr_extract_diagonal(const ptrdiff_t                     block_rows,
                              const int                           block_size,
                              const R* const SFEM_RESTRICT        rowptr,
                              const C* const SFEM_RESTRICT        colidx,
                              const TStorage* const SFEM_RESTRICT values,
                              T* const SFEM_RESTRICT              out) {
#pragma omp parallel for
        for (ptrdiff_t row = 0; row < block_rows; ++row) {
            const TStorage* const B = bsr_diagonal_block(row, rowptr, colidx, block_size, values);
            for (int d = 0; d < block_size; ++d) {
                out[row * block_size + d] = B ? (T)B[d * block_size + d] : T(0);
            }
        }
    }

    /// The upper triangles of the diagonal blocks, row by row (3 x 3: 00 01 02 11 12 22), packed one
    /// block after the other as `Op::hessian_block_diag_sym` packs them; zero where a row stores none.
    template <typename R, typename C, typename TStorage, typename T>
    void bsr_extract_block_diagonal_sym(const ptrdiff_t                     block_rows,
                                        const int                           block_size,
                                        const R* const SFEM_RESTRICT        rowptr,
                                        const C* const SFEM_RESTRICT        colidx,
                                        const TStorage* const SFEM_RESTRICT values,
                                        T* const SFEM_RESTRICT              out) {
        const int sym_size = block_size * (block_size + 1) / 2;
#pragma omp parallel for
        for (ptrdiff_t row = 0; row < block_rows; ++row) {
            const TStorage* const B  = bsr_diagonal_block(row, rowptr, colidx, block_size, values);
            T*                    to = &out[row * sym_size];
            for (int r = 0; r < block_size; ++r) {
                for (int c = r; c < block_size; ++c) *to++ = B ? (T)B[r * block_size + c] : T(0);
            }
        }
    }

    /// The largest absolute scalar row sum, max_i sum_j |a_ij|: a bound on the largest
    /// eigenvalue in modulus (Gershgorin). With `scale`, of S A S, S = diag(scale): max_i
    /// sum_j |scale_i a_ij scale_j|.
    template <typename R, typename C, typename TStorage, typename T>
    T bsr_max_abs_row_sum(const ptrdiff_t                     block_rows,
                          const int                           block_size,
                          const R* const SFEM_RESTRICT        rowptr,
                          const C* const SFEM_RESTRICT        colidx,
                          const TStorage* const SFEM_RESTRICT values,
                          const T* const SFEM_RESTRICT        scale = nullptr) {
        const int bs2   = block_size * block_size;
        T         bound = 0;
#pragma omp parallel for reduction(max : bound)
        for (ptrdiff_t row = 0; row < block_rows; ++row) {
            for (int r = 0; r < block_size; ++r) {
                T row_sum = 0;
                for (R k = rowptr[row]; k < rowptr[row + 1]; ++k) {
                    for (int c = 0; c < block_size; ++c) {
                        const T a = std::abs((T)values[(ptrdiff_t)k * bs2 + r * block_size + c]);
                        row_sum += scale ? a * scale[(ptrdiff_t)colidx[k] * block_size + c] : a;
                    }
                }
                bound = std::max(bound, scale ? row_sum * scale[row * block_size + r] : row_sum);
            }
        }
        return bound;
    }

    /// Adds `factor * |reference[row * block_size + d]|` to the entry (d, d) of each row's
    /// diagonal block.
    template <typename R, typename C, typename TStorage, typename T>
    void bsr_shift_diagonal(const ptrdiff_t              block_rows,
                            const int                    block_size,
                            const R* const SFEM_RESTRICT rowptr,
                            const C* const SFEM_RESTRICT colidx,
                            const T                      factor,
                            const T* const SFEM_RESTRICT reference,
                            TStorage* const SFEM_RESTRICT values) {
#pragma omp parallel for
        for (ptrdiff_t row = 0; row < block_rows; ++row) {
            TStorage* const B = bsr_diagonal_block(row, rowptr, colidx, block_size, values);
            if (!B) continue;
            for (int d = 0; d < block_size; ++d) {
                B[d * block_size + d] += (TStorage)(factor * std::abs(reference[row * block_size + d]));
            }
        }
    }

    template <typename TStorage>
    void bsr_block_mm_acc(const TStorage* const SFEM_RESTRICT a_block,
                          const TStorage* const SFEM_RESTRICT b_block,
                          TStorage* const SFEM_RESTRICT       c_block,
                          const int                           row_block_size,
                          const int                           inner_block_size,
                          const int                           col_block_size,
                          const bool                          init) {
        if (init) {
            for (int d1 = 0; d1 < row_block_size; d1++) {
                TStorage* const SFEM_RESTRICT c_row = &c_block[d1 * col_block_size];
                for (int d2 = 0; d2 < col_block_size; d2++) {
                    TStorage sum = 0;
                    for (int d_inner = 0; d_inner < inner_block_size; d_inner++) {
                        sum += a_block[d1 * inner_block_size + d_inner] * b_block[d_inner * col_block_size + d2];
                    }
                    c_row[d2] = sum;
                }
            }
        } else {
            for (int d1 = 0; d1 < row_block_size; d1++) {
                TStorage* const SFEM_RESTRICT c_row = &c_block[d1 * col_block_size];
                for (int d2 = 0; d2 < col_block_size; d2++) {
                    TStorage sum = 0;
                    for (int d_inner = 0; d_inner < inner_block_size; d_inner++) {
                        sum += a_block[d1 * inner_block_size + d_inner] * b_block[d_inner * col_block_size + d2];
                    }
                    c_row[d2] += sum;
                }
            }
        }
    }

    template <typename R, typename C, typename TStorage>
    void bsr_mm_apply(const ptrdiff_t                     block_rows,
                      const ptrdiff_t                     c_block_cols,
                      const int                           a_row_block_size,
                      const int                           a_col_block_size,
                      const int                           b_col_block_size,
                      const R* const SFEM_RESTRICT        a_rowptr,
                      const C* const SFEM_RESTRICT        a_colidx,
                      const TStorage* const SFEM_RESTRICT a_values,
                      const R* const SFEM_RESTRICT        b_rowptr,
                      const C* const SFEM_RESTRICT        b_colidx,
                      const TStorage* const SFEM_RESTRICT b_values,
                      const R* const SFEM_RESTRICT        c_rowptr,
                      C* const SFEM_RESTRICT              c_colidx,
                      TStorage* const SFEM_RESTRICT       c_values,
                      R* const SFEM_RESTRICT              next_workspace,
                      TStorage* const SFEM_RESTRICT       acc_workspace,
                      const int                           n_workspaces) {
        SFEM_UNUSED(n_workspaces);  // only the OpenMP region reads it
        const R init   = std::numeric_limits<R>::max();
        const R unseen = smesh::invalid_idx<R>();

        const int a_block_matrix_size = a_row_block_size * a_col_block_size;
        const int b_block_matrix_size = a_col_block_size * b_col_block_size;
        const int c_block_matrix_size = a_row_block_size * b_col_block_size;

#pragma omp parallel num_threads(n_workspaces)
        {
#ifdef _OPENMP
            const int tid = omp_get_thread_num();
#else
            const int tid = 0;
#endif
            R* const SFEM_RESTRICT        next = &next_workspace[tid * c_block_cols];
            TStorage* const SFEM_RESTRICT acc  = &acc_workspace[(ptrdiff_t)tid * c_block_cols * c_block_matrix_size];

            for (ptrdiff_t i = 0; i < c_block_cols; i++) {
                next[i] = unseen;
            }

#pragma omp for schedule(static)
            for (ptrdiff_t i = 0; i < block_rows; i++) {
                R head = init;
                R len  = 0;

                const R                      a_begin = a_rowptr[i];
                const R                      a_end   = a_rowptr[i + 1];
                const C* const SFEM_RESTRICT a_cols  = &a_colidx[a_begin];

                for (R a_k = 0, a_len = a_end - a_begin; a_k < a_len; a_k++) {
                    const C a_j = a_cols[a_k];

                    const R                      b_begin = b_rowptr[a_j];
                    const R                      b_end   = b_rowptr[a_j + 1];
                    const C* const SFEM_RESTRICT b_cols  = &b_colidx[b_begin];

                    const TStorage* const SFEM_RESTRICT a_block = &a_values[((ptrdiff_t)a_begin + a_k) * a_block_matrix_size];

                    for (R b_k = 0, b_len = b_end - b_begin; b_k < b_len; b_k++) {
                        const C b_j = b_cols[b_k];

                        const TStorage* const SFEM_RESTRICT b_block = &b_values[((ptrdiff_t)b_begin + b_k) * b_block_matrix_size];

                        if (next[b_j] == unseen) {
                            next[b_j] = head;
                            head      = b_j;
                            bsr_block_mm_acc(a_block,
                                             b_block,
                                             &acc[(ptrdiff_t)b_j * c_block_matrix_size],
                                             a_row_block_size,
                                             a_col_block_size,
                                             b_col_block_size,
                                             true);
                            len++;
                        } else {
                            bsr_block_mm_acc(a_block,
                                             b_block,
                                             &acc[(ptrdiff_t)b_j * c_block_matrix_size],
                                             a_row_block_size,
                                             a_col_block_size,
                                             b_col_block_size,
                                             false);
                        }
                    }
                }

                R offset = c_rowptr[i];
                for (R k = 0; k < len; k++) {
                    c_colidx[offset] = head;

                    TStorage* const SFEM_RESTRICT       c_block   = &c_values[(ptrdiff_t)offset * c_block_matrix_size];
                    const TStorage* const SFEM_RESTRICT acc_block = &acc[(ptrdiff_t)head * c_block_matrix_size];
                    for (int d = 0; d < c_block_matrix_size; d++) {
                        c_block[d] = acc_block[d];
                    }

                    offset++;

                    const R temp = head;
                    head         = next[head];
                    next[temp]   = unseen;
                }
            }
        }
    }

    template <typename R, typename C, typename TStorage>
    int bsr_mm(const ptrdiff_t               c_block_cols,
               const int                     a_row_block_size,
               const int                     a_col_block_size,
               const int                     b_col_block_size,
               const SharedBuffer<R>&        a_rowptr,
               const SharedBuffer<C>&        a_colidx,
               const SharedBuffer<TStorage>& a_values,
               const SharedBuffer<R>&        b_rowptr,
               const SharedBuffer<C>&        b_colidx,
               const SharedBuffer<TStorage>& b_values,
               SharedBuffer<R>&              c_rowptr,
               SharedBuffer<C>&              c_colidx,
               SharedBuffer<TStorage>&       c_values) {
        const ptrdiff_t block_rows = a_rowptr->size() - 1;

        if ((ptrdiff_t)c_rowptr->size() != block_rows + 1) {
            c_rowptr = create_host_buffer<R>(block_rows + 1);
        }

        const R* const SFEM_RESTRICT        d_a_rowptr = a_rowptr->data();
        const C* const SFEM_RESTRICT        d_a_colidx = a_colidx->data();
        const TStorage* const SFEM_RESTRICT d_a_values = a_values->data();
        const R* const SFEM_RESTRICT        d_b_rowptr = b_rowptr->data();
        const C* const SFEM_RESTRICT        d_b_colidx = b_colidx->data();
        const TStorage* const SFEM_RESTRICT d_b_values = b_values->data();

        R* const SFEM_RESTRICT d_c_rowptr = c_rowptr->data();

#ifdef _OPENMP
        const int n_workspaces = omp_get_max_threads();
#else
        const int n_workspaces = 1;
#endif

        auto mask_workspace = create_host_buffer<R>(n_workspaces * c_block_cols);

        bsr_mm_sym(block_rows,
                   c_block_cols,
                   d_a_rowptr,
                   d_a_colidx,
                   d_b_rowptr,
                   d_b_colidx,
                   d_c_rowptr,
                   mask_workspace->data(),
                   n_workspaces);

        const ptrdiff_t nblocks             = d_c_rowptr[block_rows];
        const ptrdiff_t c_block_matrix_size = (ptrdiff_t)a_row_block_size * b_col_block_size;

        if ((ptrdiff_t)c_colidx->size() != nblocks) {
            c_colidx = create_host_buffer<C>(nblocks);
        }

        if ((ptrdiff_t)c_values->size() != nblocks * c_block_matrix_size) {
            c_values = create_host_buffer<TStorage>(nblocks * c_block_matrix_size);
        }

        C* const SFEM_RESTRICT        d_c_colidx = c_colidx->data();
        TStorage* const SFEM_RESTRICT d_c_values = c_values->data();

        auto next_workspace = create_host_buffer<R>(n_workspaces * c_block_cols);
        auto acc_workspace  = create_host_buffer<TStorage>(n_workspaces * c_block_cols * c_block_matrix_size);

        bsr_mm_apply(block_rows,
                     c_block_cols,
                     a_row_block_size,
                     a_col_block_size,
                     b_col_block_size,
                     d_a_rowptr,
                     d_a_colidx,
                     d_a_values,
                     d_b_rowptr,
                     d_b_colidx,
                     d_b_values,
                     d_c_rowptr,
                     d_c_colidx,
                     d_c_values,
                     next_workspace->data(),
                     acc_workspace->data(),
                     n_workspaces);

        return SFEM_SUCCESS;
    }

    // -------------------------------------------------------------------------
    // Every ABSOLUTE block index is widened to ptrdiff_t before it is multiplied by a block's
    // entry count. R is the matrix's count type and is int32_t in the default configuration, so
    // `row_begin * block_matrix_size` is evaluated in 32 bits and wraps once the block index
    // passes 2^31/block_matrix_size -- 134,217,727 for a 4x4 block. A CVFEM HEX8 cube has
    // (3n+1)^3 blocks, so n=160 sits at 83% of that and n=192, at 192,100,033 blocks, wraps about
    // seventy per cent of the way down the rows and segfaults there. It is the SCALAR count that
    // overflows, not the block count: 192 million blocks is 9% of int32, the 3.07 billion scalars
    // they address are 143% of it.
    //
    // The row-relative k inside the SpMV row loops is deliberately left narrow: `vals` is already
    // offset by the row start, so that index is bounded by one row's length.
    //
    // Measured on Grace, 72 threads, CVFEM HEX8: n=172 and n=176 segfaulted before this and run
    // after it, and n=192 goes from SIGSEGV to 441 MDOF/s f64 and 888 f32 on a 23.4 GiB matrix.
    // It costs nothing -- n=160 reads 440.6 before and 440.5 after -- because the widened
    // multiply is once per row, not once per block.
    // -------------------------------------------------------------------------
    // Host BSR SpMV
    // Portable: fused scale, register y, unrolled 3x3, nnz blocking, software
    // prefetch of upcoming x/A blocks. TStorage may differ from T (mixed precision).
    // Platform SIMD left to the compiler for the short 3-wide microkernel —
    // explicit NEON/AVX horizontal reductions were slower on M1.
    // -------------------------------------------------------------------------
    enum : int {
        SFEM_BSR_SPMV_NNZ_BLOCK     = 4,
        SFEM_BSR_SPMV_PREFETCH_DIST = 2
    };

    static SFEM_FORCE_INLINE void bsr_spmv_prefetch_r(const void* const addr) {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(addr, 0, 1);
#else
        (void)addr;
#endif
    }

    template <int RowBlockSize, int ColBlockSize, typename TStorage, typename T>
    SFEM_FORCE_INLINE void bsr_spmv_block_fma(const TStorage* const SFEM_RESTRICT aij,
                                              const T* const SFEM_RESTRICT        block_x,
                                              T* const SFEM_RESTRICT              y_acc) {
#pragma unroll(RowBlockSize)
        for (int d1 = 0; d1 < RowBlockSize; d1++) {
            T sum = y_acc[d1];
#pragma unroll(ColBlockSize)
            for (int d2 = 0; d2 < ColBlockSize; d2++) {
                sum += static_cast<T>(aij[d1 * ColBlockSize + d2]) * block_x[d2];
            }
            y_acc[d1] = sum;
        }
    }

    // Default portable 3x3 microkernel. Prefer this over explicit NEON/AVX dots:
    // on M1 the compiler already emits FMAs, and horizontal reductions from
    // hand-written SIMD hurt the short 3-wide dependency chain.
    template <typename TStorage, typename T>
    SFEM_FORCE_INLINE void bsr_spmv_block_fma_3x3(const TStorage* const SFEM_RESTRICT aij,
                                                  const T* const SFEM_RESTRICT        block_x,
                                                  T&                                 y0,
                                                  T&                                 y1,
                                                  T&                                 y2) {
        const T x0 = block_x[0];
        const T x1 = block_x[1];
        const T x2 = block_x[2];

        y0 += static_cast<T>(aij[0]) * x0 + static_cast<T>(aij[1]) * x1 + static_cast<T>(aij[2]) * x2;
        y1 += static_cast<T>(aij[3]) * x0 + static_cast<T>(aij[4]) * x1 + static_cast<T>(aij[5]) * x2;
        y2 += static_cast<T>(aij[6]) * x0 + static_cast<T>(aij[7]) * x1 + static_cast<T>(aij[8]) * x2;
    }

    template <typename R, typename C, typename TStorage, typename T = TStorage>
    void bsr_spmv_static_3x3(const ptrdiff_t                     first_row,
                             const ptrdiff_t                     end_row,
                             const R* const SFEM_RESTRICT        rows_begin,
                             const R* const SFEM_RESTRICT        rows_end,
                             const C* const SFEM_RESTRICT        colidx,
                             const TStorage* const SFEM_RESTRICT values,
                             const T                             scale_output,
                             const T* const SFEM_RESTRICT        x,
                             T* const SFEM_RESTRICT              y) {
        constexpr int BS            = 3;
        constexpr int BENTRIES      = BS * BS;
        constexpr int NNZ_BLOCK     = SFEM_BSR_SPMV_NNZ_BLOCK;
        constexpr int PREFETCH_DIST = SFEM_BSR_SPMV_PREFETCH_DIST;

        for (ptrdiff_t i = first_row; i < end_row; i++) {
            const R row_begin = rows_begin[i];
            const R extent    = rows_end[i] - row_begin;

            const C* const SFEM_RESTRICT        cols = &colidx[row_begin];
            const TStorage* const SFEM_RESTRICT vals = &values[(ptrdiff_t)row_begin * BENTRIES];
            T* const SFEM_RESTRICT              yi   = &y[i * BS];

            T y0, y1, y2;
            if (scale_output == T(0)) {
                y0 = y1 = y2 = T(0);
            } else if (scale_output == T(1)) {
                y0 = yi[0];
                y1 = yi[1];
                y2 = yi[2];
            } else {
                y0 = scale_output * yi[0];
                y1 = scale_output * yi[1];
                y2 = scale_output * yi[2];
            }

            const R n_blocks = extent / NNZ_BLOCK;
            const R b_extent = n_blocks * NNZ_BLOCK;

            for (R k = 0; k < b_extent; k += NNZ_BLOCK) {
                if (k + PREFETCH_DIST < extent) {
                    bsr_spmv_prefetch_r(&x[cols[k + PREFETCH_DIST] * BS]);
                    bsr_spmv_prefetch_r(&vals[(k + PREFETCH_DIST) * BENTRIES]);
                }
                if (k + PREFETCH_DIST + 1 < extent) {
                    bsr_spmv_prefetch_r(&x[cols[k + PREFETCH_DIST + 1] * BS]);
                }
#pragma unroll(NNZ_BLOCK)
                for (int b = 0; b < NNZ_BLOCK; b++) {
                    bsr_spmv_block_fma_3x3<TStorage, T>(&vals[(k + b) * BENTRIES], &x[cols[k + b] * BS], y0, y1, y2);
                }
            }

            for (R k = b_extent; k < extent; k++) {
                bsr_spmv_block_fma_3x3<TStorage, T>(&vals[k * BENTRIES], &x[cols[k] * BS], y0, y1, y2);
            }

            yi[0] = y0;
            yi[1] = y1;
            yi[2] = y2;
        }
    }

    template <typename TStorage, typename T>
    SFEM_FORCE_INLINE void bsr_spmv_block_fma_4x4(const TStorage* const SFEM_RESTRICT aij,
                                                  const T* const SFEM_RESTRICT        block_x,
                                                  T&                                 y0,
                                                  T&                                 y1,
                                                  T&                                 y2,
                                                  T&                                 y3) {
        const T x0 = block_x[0];
        const T x1 = block_x[1];
        const T x2 = block_x[2];
        const T x3 = block_x[3];

        y0 += static_cast<T>(aij[0]) * x0 + static_cast<T>(aij[1]) * x1 + static_cast<T>(aij[2]) * x2 +
              static_cast<T>(aij[3]) * x3;
        y1 += static_cast<T>(aij[4]) * x0 + static_cast<T>(aij[5]) * x1 + static_cast<T>(aij[6]) * x2 +
              static_cast<T>(aij[7]) * x3;
        y2 += static_cast<T>(aij[8]) * x0 + static_cast<T>(aij[9]) * x1 + static_cast<T>(aij[10]) * x2 +
              static_cast<T>(aij[11]) * x3;
        y3 += static_cast<T>(aij[12]) * x0 + static_cast<T>(aij[13]) * x1 + static_cast<T>(aij[14]) * x2 +
              static_cast<T>(aij[15]) * x3;
    }

    template <typename R, typename C, typename TStorage, typename T = TStorage>
    void bsr_spmv_static_4x4(const ptrdiff_t                     first_row,
                             const ptrdiff_t                     end_row,
                             const R* const SFEM_RESTRICT        rows_begin,
                             const R* const SFEM_RESTRICT        rows_end,
                             const C* const SFEM_RESTRICT        colidx,
                             const TStorage* const SFEM_RESTRICT values,
                             const T                             scale_output,
                             const T* const SFEM_RESTRICT        x,
                             T* const SFEM_RESTRICT              y) {
        constexpr int BS            = 4;
        constexpr int BENTRIES      = BS * BS;
        constexpr int NNZ_BLOCK     = SFEM_BSR_SPMV_NNZ_BLOCK;
        constexpr int PREFETCH_DIST = SFEM_BSR_SPMV_PREFETCH_DIST;

        for (ptrdiff_t i = first_row; i < end_row; i++) {
            const R row_begin = rows_begin[i];
            const R extent    = rows_end[i] - row_begin;

            const C* const SFEM_RESTRICT        cols = &colidx[row_begin];
            const TStorage* const SFEM_RESTRICT vals = &values[(ptrdiff_t)row_begin * BENTRIES];
            T* const SFEM_RESTRICT              yi   = &y[i * BS];

            T y0, y1, y2, y3;
            if (scale_output == T(0)) {
                y0 = y1 = y2 = y3 = T(0);
            } else if (scale_output == T(1)) {
                y0 = yi[0];
                y1 = yi[1];
                y2 = yi[2];
                y3 = yi[3];
            } else {
                y0 = scale_output * yi[0];
                y1 = scale_output * yi[1];
                y2 = scale_output * yi[2];
                y3 = scale_output * yi[3];
            }

            const R n_blocks = extent / NNZ_BLOCK;
            const R b_extent = n_blocks * NNZ_BLOCK;

            for (R k = 0; k < b_extent; k += NNZ_BLOCK) {
                if (k + PREFETCH_DIST < extent) {
                    bsr_spmv_prefetch_r(&x[cols[k + PREFETCH_DIST] * BS]);
                    bsr_spmv_prefetch_r(&vals[(k + PREFETCH_DIST) * BENTRIES]);
                }
                if (k + PREFETCH_DIST + 1 < extent) {
                    bsr_spmv_prefetch_r(&x[cols[k + PREFETCH_DIST + 1] * BS]);
                }
#pragma unroll(NNZ_BLOCK)
                for (int b = 0; b < NNZ_BLOCK; b++) {
                    bsr_spmv_block_fma_4x4<TStorage, T>(
                            &vals[(k + b) * BENTRIES], &x[cols[k + b] * BS], y0, y1, y2, y3);
                }
            }

            for (R k = b_extent; k < extent; k++) {
                bsr_spmv_block_fma_4x4<TStorage, T>(&vals[k * BENTRIES], &x[cols[k] * BS], y0, y1, y2, y3);
            }

            yi[0] = y0;
            yi[1] = y1;
            yi[2] = y2;
            yi[3] = y3;
        }
    }

    template <int RowBlockSize, int ColBlockSize, typename R, typename C, typename TStorage, typename T = TStorage>
    void bsr_spmv_static(const ptrdiff_t                     first_row,
                         const ptrdiff_t                     end_row,
                         const R* const SFEM_RESTRICT        rows_begin,
                         const R* const SFEM_RESTRICT        rows_end,
                         const C* const SFEM_RESTRICT        colidx,
                         const TStorage* const SFEM_RESTRICT values,
                         const T                             scale_output,
                         const T* const SFEM_RESTRICT        x,
                         T* const SFEM_RESTRICT              y) {
        static_assert(RowBlockSize > 0, "RowBlockSize must be positive");
        static_assert(ColBlockSize > 0, "ColBlockSize must be positive");

        constexpr int block_matrix_size = RowBlockSize * ColBlockSize;
        constexpr int NNZ_BLOCK         = SFEM_BSR_SPMV_NNZ_BLOCK;
        constexpr int PREFETCH_DIST     = SFEM_BSR_SPMV_PREFETCH_DIST;

        for (ptrdiff_t i = first_row; i < end_row; i++) {
            const R row_begin = rows_begin[i];
            const R extent    = rows_end[i] - row_begin;

            const C* const SFEM_RESTRICT        cols = &colidx[row_begin];
            const TStorage* const SFEM_RESTRICT vals = &values[(ptrdiff_t)row_begin * block_matrix_size];
            T* const SFEM_RESTRICT              yi   = &y[i * RowBlockSize];

            T y_acc[RowBlockSize];
#pragma unroll(RowBlockSize)
            for (int d1 = 0; d1 < RowBlockSize; d1++) {
                if (scale_output == T(0)) {
                    y_acc[d1] = T(0);
                } else if (scale_output == T(1)) {
                    y_acc[d1] = yi[d1];
                } else {
                    y_acc[d1] = scale_output * yi[d1];
                }
            }

            const R n_blocks = extent / NNZ_BLOCK;
            const R b_extent = n_blocks * NNZ_BLOCK;

            for (R k = 0; k < b_extent; k += NNZ_BLOCK) {
                if (k + PREFETCH_DIST < extent) {
                    bsr_spmv_prefetch_r(&x[cols[k + PREFETCH_DIST] * ColBlockSize]);
                    bsr_spmv_prefetch_r(&vals[(k + PREFETCH_DIST) * block_matrix_size]);
                }
#pragma unroll(NNZ_BLOCK)
                for (int b = 0; b < NNZ_BLOCK; b++) {
                    bsr_spmv_block_fma<RowBlockSize, ColBlockSize, TStorage, T>(
                            &vals[(k + b) * block_matrix_size], &x[cols[k + b] * ColBlockSize], y_acc);
                }
            }

            for (R k = b_extent; k < extent; k++) {
                bsr_spmv_block_fma<RowBlockSize, ColBlockSize, TStorage, T>(
                        &vals[k * block_matrix_size], &x[cols[k] * ColBlockSize], y_acc);
            }

#pragma unroll(RowBlockSize)
            for (int d1 = 0; d1 < RowBlockSize; d1++) {
                yi[d1] = y_acc[d1];
            }
        }
    }

    template <typename R, typename C, typename TStorage, typename T = TStorage>
    void bsr_spmv_dynamic(const ptrdiff_t                     first_row,
                          const ptrdiff_t                     end_row,
                          const int                           row_block_size,
                          const int                           col_block_size,
                          const R* const SFEM_RESTRICT        rows_begin,
                          const R* const SFEM_RESTRICT        rows_end,
                          const C* const SFEM_RESTRICT        colidx,
                          const TStorage* const SFEM_RESTRICT values,
                          const T                             scale_output,
                          const T* const SFEM_RESTRICT        x,
                          T* const SFEM_RESTRICT              y) {
        const int block_matrix_size = row_block_size * col_block_size;

        for (ptrdiff_t i = first_row; i < end_row; i++) {
            const R row_begin = rows_begin[i];
            const R row_end   = rows_end[i];

            T* const SFEM_RESTRICT yi = &y[i * row_block_size];

            // Fuse scale into the row buffer, then accumulate in-place and write once.
            // Stack buffer covers common FEM block sizes; larger sizes fall back to yi itself.
            constexpr int kMaxStackBs = 16;
            T             y_stack[kMaxStackBs];
            T* const SFEM_RESTRICT y_acc = (row_block_size <= kMaxStackBs) ? y_stack : yi;

            if (y_acc == yi) {
                if (scale_output == T(0)) {
                    for (int d1 = 0; d1 < row_block_size; d1++) {
                        yi[d1] = T(0);
                    }
                } else if (scale_output != T(1)) {
                    for (int d1 = 0; d1 < row_block_size; d1++) {
                        yi[d1] *= scale_output;
                    }
                }
            } else {
                for (int d1 = 0; d1 < row_block_size; d1++) {
                    if (scale_output == T(0)) {
                        y_acc[d1] = T(0);
                    } else if (scale_output == T(1)) {
                        y_acc[d1] = yi[d1];
                    } else {
                        y_acc[d1] = scale_output * yi[d1];
                    }
                }
            }

            for (R k = row_begin; k < row_end; k++) {
                const C                         j       = colidx[k];
                const auto* const SFEM_RESTRICT block_x = &x[j * col_block_size];
                const auto* const SFEM_RESTRICT aij     = &values[(ptrdiff_t)k * block_matrix_size];

                for (int d1 = 0; d1 < row_block_size; d1++) {
                    T sum = y_acc[d1];
                    for (int d2 = 0; d2 < col_block_size; d2++) {
                        sum += static_cast<T>(aij[d1 * col_block_size + d2]) * block_x[d2];
                    }
                    y_acc[d1] = sum;
                }
            }

            if (y_acc != yi) {
                for (int d1 = 0; d1 < row_block_size; d1++) {
                    yi[d1] = y_acc[d1];
                }
            }
        }
    }

    template <typename R, typename C, typename TStorage, typename T = TStorage>
    /// bsr_spmv_ranges over the block rows [first_row, end_row) by the calling thread alone: for
    /// a thread's share of a region it opened itself (Team).
    void bsr_spmv_rows(const ptrdiff_t                     first_row,
                       const ptrdiff_t                     end_row,
                       const int                           row_block_size,
                       const int                           col_block_size,
                       const R* const SFEM_RESTRICT        rows_begin,
                       const R* const SFEM_RESTRICT        rows_end,
                       const C* const SFEM_RESTRICT        colidx,
                       const TStorage* const SFEM_RESTRICT values,
                       const T                             scale_output,
                       const T* const SFEM_RESTRICT        x,
                       T* const SFEM_RESTRICT              y) {
        if (row_block_size == 3 && col_block_size == 3) {
            bsr_spmv_static_3x3(first_row, end_row, rows_begin, rows_end, colidx, values, scale_output, x, y);
        } else if (row_block_size == 6 && col_block_size == 6) {
            bsr_spmv_static<6, 6>(first_row, end_row, rows_begin, rows_end, colidx, values, scale_output, x, y);
        } else if (row_block_size == 3 && col_block_size == 6) {
            bsr_spmv_static<3, 6>(first_row, end_row, rows_begin, rows_end, colidx, values, scale_output, x, y);
        } else if (row_block_size == 6 && col_block_size == 3) {
            bsr_spmv_static<6, 3>(first_row, end_row, rows_begin, rows_end, colidx, values, scale_output, x, y);
        } else if (row_block_size == 4 && col_block_size == 4) {
            bsr_spmv_static_4x4(first_row, end_row, rows_begin, rows_end, colidx, values, scale_output, x, y);
        } else if (row_block_size == 1 && col_block_size == 1) {
            bsr_spmv_static<1, 1>(first_row, end_row, rows_begin, rows_end, colidx, values, scale_output, x, y);
        } else if (row_block_size == 2 && col_block_size == 2) {
            bsr_spmv_static<2, 2>(first_row, end_row, rows_begin, rows_end, colidx, values, scale_output, x, y);
        } else if (row_block_size == 2 && col_block_size == 3) {
            bsr_spmv_static<2, 3>(first_row, end_row, rows_begin, rows_end, colidx, values, scale_output, x, y);
        } else if (row_block_size == 3 && col_block_size == 2) {
            bsr_spmv_static<3, 2>(first_row, end_row, rows_begin, rows_end, colidx, values, scale_output, x, y);
        } else {
            bsr_spmv_dynamic(
                    first_row, end_row, row_block_size, col_block_size, rows_begin, rows_end, colidx, values, scale_output, x, y);
        }
    }

    template <typename R, typename C, typename TStorage, typename T = TStorage>
    /// y = scale_output y + A x with block row i the entries [rows_begin[i], rows_end[i]): the
    /// row pointer's pairs (rowptr, rowptr + 1) for the whole matrix, or two views of it -- the
    /// entries of a row split at a column, each part taken alone.
    void bsr_spmv_ranges(const ptrdiff_t                     block_rows,
                         const int                           row_block_size,
                         const int                           col_block_size,
                         const R* const SFEM_RESTRICT        rows_begin,
                         const R* const SFEM_RESTRICT        rows_end,
                         const C* const SFEM_RESTRICT        colidx,
                         const TStorage* const SFEM_RESTRICT values,
                         const T                             scale_output,
                         const T* const SFEM_RESTRICT        x,
                         T* const SFEM_RESTRICT              y) {
        // Each thread the rows schedule(static) gives it: contiguous, as even as they divide.
#pragma omp parallel
        {
            int tid = 0, threads = 1;
#ifdef _OPENMP
            tid     = omp_get_thread_num();
            threads = omp_get_num_threads();
#endif
            ptrdiff_t first, end;
            blas_chunk_bounds(block_rows, threads, tid, &first, &end);
            bsr_spmv_rows(first, end, row_block_size, col_block_size, rows_begin, rows_end, colidx, values, scale_output, x, y);
        }
    }

    template <typename R, typename C, typename TStorage, typename T = TStorage>
    void bsr_spmv(const ptrdiff_t                     block_rows,
                  const ptrdiff_t                     block_cols,
                  const int                           row_block_size,
                  const int                           col_block_size,
                  const R* const SFEM_RESTRICT        rowptr,
                  const C* const SFEM_RESTRICT        colidx,
                  const TStorage* const SFEM_RESTRICT values,
                  const T                             scale_output,
                  const T* const SFEM_RESTRICT        x,
                  T* const SFEM_RESTRICT              y) {
        (void)block_cols;
        bsr_spmv_ranges(block_rows, row_block_size, col_block_size, rowptr, rowptr + 1, colidx, values, scale_output, x, y);
    }

    template <typename R, typename C, typename TStorage, typename T = TStorage>
    void bsr_spmv(const ptrdiff_t                     block_rows,
                  const ptrdiff_t                     block_cols,
                  const int                           block_size,
                  const R* const SFEM_RESTRICT        rowptr,
                  const C* const SFEM_RESTRICT        colidx,
                  const TStorage* const SFEM_RESTRICT values,
                  const T                             scale_output,
                  const T* const SFEM_RESTRICT        x,
                  T* const SFEM_RESTRICT              y) {
        bsr_spmv(block_rows, block_cols, block_size, block_size, rowptr, colidx, values, scale_output, x, y);
    }

    template <typename R, typename C, typename TStorage, typename T = TStorage>
    class BSR : public Operator<T> {
    public:
        std::function<void(const T* const, T* const)> apply_;

        std::shared_ptr<BSR<R, C, TStorage, T>> transpose() const {
            SFEM_TRACE_SCOPE("BSR::transpose");
            if (this->execution_space() != EXECUTION_SPACE_HOST) {
                // TODO: Implement device version
                SFEM_ERROR("Transpose is not supported for non-host execution space");
                return nullptr;
            }

            const ptrdiff_t block_rows = row_ptr->size() - 1;

            auto ret     = std::make_shared<BSR<R, C, TStorage, T>>();
            ret->row_ptr = create_host_buffer<R>(0);
            ret->col_idx = create_host_buffer<C>(0);
            ret->values  = create_host_buffer<TStorage>(0);

            bsr_transpose(block_rows,
                          block_cols_,
                          row_block_size_,
                          col_block_size_,
                          row_ptr,
                          col_idx,
                          values,
                          ret->row_ptr,
                          ret->col_idx,
                          ret->values);

            // The transposed block has swapped row/column block sizes
            ret->block_cols_                = block_rows;
            ret->row_block_size_            = col_block_size_;
            ret->col_block_size_            = row_block_size_;
            ret->uniform_pre_output_scaling = uniform_pre_output_scaling;
            ret->context_                   = EXECUTION_SPACE_HOST;

            const ptrdiff_t ret_block_rows = block_cols_;
            const ptrdiff_t ret_block_cols = block_rows;
            const int       ret_row_bs     = col_block_size_;
            const int       ret_col_bs     = row_block_size_;
            const T         scaling        = uniform_pre_output_scaling;

            auto t_rowptr = ret->row_ptr;
            auto t_colidx = ret->col_idx;
            auto t_values = ret->values;

            ret->apply_ = [=](const T* const x, T* const y) {
                bsr_spmv(ret_block_rows,
                         ret_block_cols,
                         ret_row_bs,
                         ret_col_bs,
                         t_rowptr->data(),
                         t_colidx->data(),
                         t_values->data(),
                         scaling,
                         x,
                         y);
            };

            return ret;
        }

        std::shared_ptr<BSR<R, C, TStorage, T>> mm(const std::shared_ptr<BSR<R, C, TStorage, T>>& other) const {
            SFEM_TRACE_SCOPE("BSR::mm");
            if (this->execution_space() != EXECUTION_SPACE_HOST || other->execution_space() != EXECUTION_SPACE_HOST) {
                // TODO: Implement device version
                SFEM_ERROR("Matrix multiplication is not supported for non-host execution space");
                return nullptr;
            }

            const ptrdiff_t a_block_rows = row_ptr->size() - 1;
            const ptrdiff_t b_block_rows = other->row_ptr->size() - 1;
            if (block_cols_ != b_block_rows) {
                SFEM_ERROR("BSR::mm incompatible block dimensions: A has %td block cols, B has %td block rows",
                           block_cols_,
                           b_block_rows);
                return nullptr;
            }
            if (col_block_size_ != other->row_block_size_) {
                SFEM_ERROR("BSR::mm incompatible block sizes: A col block size %d, B row block size %d",
                           col_block_size_,
                           other->row_block_size_);
                return nullptr;
            }

            auto ret     = std::make_shared<BSR<R, C, TStorage, T>>();
            ret->row_ptr = create_host_buffer<R>(0);
            ret->col_idx = create_host_buffer<C>(0);
            ret->values  = create_host_buffer<TStorage>(0);

            bsr_mm(other->block_cols_,
                   row_block_size_,
                   col_block_size_,
                   other->col_block_size_,
                   row_ptr,
                   col_idx,
                   values,
                   other->row_ptr,
                   other->col_idx,
                   other->values,
                   ret->row_ptr,
                   ret->col_idx,
                   ret->values);

            const ptrdiff_t ret_block_rows = a_block_rows;
            const ptrdiff_t ret_block_cols = other->block_cols_;
            const int       ret_row_bs     = row_block_size_;
            const int       ret_col_bs     = other->col_block_size_;

            ret->block_cols_                = ret_block_cols;
            ret->row_block_size_            = ret_row_bs;
            ret->col_block_size_            = ret_col_bs;
            ret->uniform_pre_output_scaling = 0;
            ret->context_                   = EXECUTION_SPACE_HOST;

            auto c_rowptr = ret->row_ptr;
            auto c_colidx = ret->col_idx;
            auto c_values = ret->values;

            ret->apply_ = [=](const T* const x, T* const y) {
                bsr_spmv(ret_block_rows,
                         ret_block_cols,
                         ret_row_bs,
                         ret_col_bs,
                         c_rowptr->data(),
                         c_colidx->data(),
                         c_values->data(),
                         static_cast<T>(0),
                         x,
                         y);
            };

            return ret;
        }

        int apply(const T* const x, T* const y) override {
            SFEM_TRACE_SCOPE("BSR::apply");

            apply_(x, y);
            return 0;
        }

        std::ptrdiff_t rows() const override { return row_block_size_ * (row_ptr->size() - 1); }
        std::ptrdiff_t cols() const override { return col_block_size_ * block_cols_; }

        size_t     nbytes() const { return row_ptr->nbytes() + col_idx->nbytes() + values->nbytes(); }
        inline int row_block_size() const { return row_block_size_; }
        inline int col_block_size() const { return col_block_size_; }
        inline int block_size() const {
            assert(row_block_size_ == col_block_size_);
            return row_block_size_;
        }

        SharedBuffer<R>        row_ptr;
        SharedBuffer<C>        col_idx;
        SharedBuffer<TStorage> values;

        int       row_block_size_{0};
        int       col_block_size_{0};
        ptrdiff_t block_cols_{0};
        T         uniform_pre_output_scaling{0};

        ExecutionContext context_{EXECUTION_SPACE_INVALID};

        ExecutionContext execution_context() const override { return context_; }

        void print(std::ostream& os = std::cout) const {
            os << "BSR" << std::endl;

            os << "row_block_size: " << row_block_size_ << std::endl;
            os << "col_block_size: " << col_block_size_ << std::endl;
            os << "block_cols: " << block_cols_ << std::endl;

            const ptrdiff_t n = (row_ptr->size() - 1);
            for (ptrdiff_t i = 0; i < n; i++) {
                for (ptrdiff_t j = row_ptr->data()[i]; j < row_ptr->data()[i + 1]; j++) {
                    const auto* const block = &values->data()[j * row_block_size_ * col_block_size_];
                    idx_t             col   = col_idx->data()[j];
                    os << "(" << i << ", " << col << "): ";
                    os << "\n";
                    for (int d1 = 0; d1 < row_block_size_; d1++) {
                        for (int d2 = 0; d2 < col_block_size_; d2++) {
                            os << block[d1 * col_block_size_ + d2] << " ";
                        }
                        os << "\n";
                    }
                    os << "\n";
                }
            }

            os << std::endl;
        }
    };

    template <typename R, typename C, typename TStorage, typename T = TStorage>
    std::shared_ptr<BSR<R, C, TStorage, T>> h_bsr_spmv(const ptrdiff_t               block_rows,
                                                       const ptrdiff_t               block_cols,
                                                       const int                     row_block_size,
                                                       const int                     col_block_size,
                                                       const SharedBuffer<R>&        rowptr,
                                                       const SharedBuffer<C>&        colidx,
                                                       const SharedBuffer<TStorage>& values,
                                                       const T                       scale_output) {
        auto ret                        = std::make_shared<BSR<R, C, TStorage, T>>();
        ret->row_ptr                    = rowptr;
        ret->col_idx                    = colidx;
        ret->values                     = values;
        ret->block_cols_                = block_cols;
        ret->row_block_size_            = row_block_size;
        ret->col_block_size_            = col_block_size;
        ret->uniform_pre_output_scaling = scale_output;

        ret->context_ = EXECUTION_SPACE_HOST;

        ret->apply_ = [=](const T* const x, T* const y) {
            bsr_spmv(block_rows,
                     block_cols,
                     row_block_size,
                     col_block_size,
                     rowptr->data(),
                     colidx->data(),
                     values->data(),
                     scale_output,
                     x,
                     y);
        };

        return ret;
    }

    template <typename R, typename C, typename TStorage, typename T = TStorage>
    std::shared_ptr<BSR<R, C, TStorage, T>> h_bsr_spmv(const ptrdiff_t               block_rows,
                                                       const ptrdiff_t               block_cols,
                                                       const int                     block_size,
                                                       const SharedBuffer<R>&        rowptr,
                                                       const SharedBuffer<C>&        colidx,
                                                       const SharedBuffer<TStorage>& values,
                                                       const T                       scale_output) {
        return h_bsr_spmv(block_rows, block_cols, block_size, block_size, rowptr, colidx, values, scale_output);
    }

    template <typename R, typename C, typename TStorage, typename T = TStorage>
    std::shared_ptr<BSR<R, C, TStorage, T>> rap(const std::shared_ptr<BSR<R, C, TStorage, T>>& r,
                                                const std::shared_ptr<BSR<R, C, TStorage, T>>& a,
                                                const std::shared_ptr<BSR<R, C, TStorage, T>>& p) {
        // Compute D = A P
        auto d = a->mm(p);

        // Compute G = R D
        auto g = r->mm(d);
        return g;
    }
}  // namespace sfem

#endif  // SFEM_BSR_SPMV_HPP
