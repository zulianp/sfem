#ifndef SFEM_COO_SYM_HPP
#define SFEM_COO_SYM_HPP

#include <cstddef>
#include <memory>

#include "sfem_aliases.hpp"
#include "sfem_MatrixFreeLinearSolver.hpp"
#include "sfem_config.h"
#include "sfem_mask.hpp"
#include "sfem_BLAS_openmp.hpp"



// This class might be better off as just a sparse matrix, but the coarsen method is an optimized
// version of the matrix triple product ptap and transposing is basically a NOP
namespace sfem {
    template <typename R, typename T>
    class CooSym final : public Operator<T> {
    public:
        std::function<void(const T* const, T* const)> apply_;
        ptrdiff_t ndofs{SFEM_PTRDIFF_INVALID};
        std::shared_ptr<BLAS<T>> blas;

        SharedBuffer<mask_t> bdy_dofs;
        SharedBuffer<R> offdiag_rowidx;
        SharedBuffer<R> offdiag_colidx;
        SharedBuffer<T> values;
        SharedBuffer<T> diag_values;

        // The off-diagonal entries of every row, those below the diagonal included: entry_ is their place in
        // `values`, column_ their column.
        SharedBuffer<count_t> rowptr_;
        SharedBuffer<count_t> entry_;
        SharedBuffer<R> column_;

        void default_init() {
            blas = OpenMPBLAS<T>::create();
            create_rows();
            apply_ = [=](const T* const x, T* const y) { return coo_sym_spmv_(x, y); };
        }

        void create_rows() {
            const R* const offdiag_row_indices = offdiag_rowidx->data();
            const R* const offdiag_col_indices = offdiag_colidx->data();
            const count_t offdiag_nnz = values->size();

            rowptr_ = create_host_buffer<count_t>(ndofs + 1);
            entry_ = create_host_buffer<count_t>(2 * (ptrdiff_t)offdiag_nnz);
            column_ = create_host_buffer<R>(2 * (ptrdiff_t)offdiag_nnz);
            count_t* const rowptr = rowptr_->data();
            count_t* const entry = entry_->data();
            R* const column = column_->data();

            // rowptr[i + 1] is where row i's next entry goes, at last the end of the row.
            for (count_t k = 0; k < offdiag_nnz; k++) {
                if (offdiag_row_indices[k] + 2 <= ndofs) rowptr[offdiag_row_indices[k] + 2]++;
                if (offdiag_col_indices[k] + 2 <= ndofs) rowptr[offdiag_col_indices[k] + 2]++;
            }
            for (ptrdiff_t i = 2; i <= ndofs; i++) rowptr[i] += rowptr[i - 1];
            for (count_t k = 0; k < offdiag_nnz; k++) {
                const R i = offdiag_row_indices[k];
                const R j = offdiag_col_indices[k];
                const count_t at_i = rowptr[i + 1]++;
                entry[at_i] = k;
                column[at_i] = j;
                const count_t at_j = rowptr[j + 1]++;
                entry[at_j] = k;
                column[at_j] = i;
            }
        }

        /* Operator */
        int apply(const T* const x, T* const y) override {
            SFEM_TRACE_SCOPE("CooSym::apply");

            apply_(x, y);
            return SFEM_SUCCESS;
        }
        inline std::ptrdiff_t rows() const override { return ndofs; }
        inline std::ptrdiff_t cols() const override { return ndofs; }
        ExecutionContext execution_context() const override { return blas ? blas->context() : ExecutionContext(EXECUTION_SPACE_INVALID); }

        /* Sparse Matrix-Vector Multiplication using SymmCOO format */
        int coo_sym_spmv_(const T* const SFEM_RESTRICT x, T* const SFEM_RESTRICT y) {
            const count_t* const rowptr = rowptr_->data();
            const count_t* const entry = entry_->data();
            const R* const column = column_->data();
            const T* const offdiag_values = values->data();
            const T* const diag = diag_values->data();

#pragma omp parallel for schedule(static)
            for (R i = 0; i < ndofs; i++) {
                T sum = diag[i] * x[i];
                for (count_t p = rowptr[i]; p < rowptr[i + 1]; p++) {
                    sum += offdiag_values[entry[p]] * x[column[p]];
                }
                y[i] += sum;
            }

            if (bdy_dofs) {
#pragma omp parallel for
                for (R k = 0; k < ndofs; k++) {
                    if (mask_get(k, bdy_dofs->data())) {
                        y[k] = x[k];
                    }
                }
            }

            return SFEM_SUCCESS;
        }
    };

    template <typename R, typename T>
    std::shared_ptr<CooSym<R, T>> h_coosym(const SharedBuffer<mask_t>& bdy_dofs,
                                               const SharedBuffer<R>& offdiag_rowidx,
                                               const SharedBuffer<R>& offdiag_colidx,
                                               const SharedBuffer<T>& values,
                                               const SharedBuffer<T>& diag_values) {
        auto ret = std::make_shared<CooSym<R, T>>();
        ret->bdy_dofs = bdy_dofs;
        ret->offdiag_rowidx = offdiag_rowidx;
        ret->offdiag_colidx = offdiag_colidx;
        ret->values = values;
        ret->diag_values = diag_values;
        ret->ndofs = diag_values->size();
        ret->default_init();
        return ret;
    }

    /* TODO refactor this conversion code to create CooSym object.
    void csr_to_symmcoo(const ptrdiff_t nrows, const count_t nnz, const count_t *row_ptr,
                        const idx_t *col_indices, const real_t *values, SymmCOOMatrix *coo) {
        assert(nnz % 2 == 0);

        count_t nweights = (nnz - nrows) / 2;
        coo->offdiag_nnz = nweights;
        coo->dim = nrows;

        idx_t k = 0;
        for (idx_t i = 0; i < nrows; i++) {
            for (idx_t idx = row_ptr[i]; idx < row_ptr[i + 1]; idx++) {
                idx_t j = col_indices[idx];
                if (j > i) {
                    coo->offdiag_row_indices[k] = i;
                    coo->offdiag_col_indices[k] = j;
                    coo->offdiag_values[k] = values[idx];
                    k += 1;
                } else if (i == j) {
                    coo->diag[i] = values[idx];
                }
            }
        }
    }
    */
}  // namespace sfem

#endif  // SFEM_COO_SYM_HPP
