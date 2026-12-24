#include "sfem_crs_spmv_cuda.hpp"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include "sfem_aliases.hpp"
#include "sfem_CooSym.hpp"
#include "sfem_config.h"
#include "sfem_cuda_base.hpp"
#include "sfem_BLAS_cuda.hpp"
#include "sfem_BSR_cuda.hpp"

#ifdef SFEM_ENABLE_CUSPARSE

#include <cuda_runtime_api.h>  // cudaMalloc, cudaMemcpy, etc.
#include <cusparse.h>

#define CHECK_CUDA(func)                                               \
    do {                                                               \
        cudaError_t status = (func);                                   \
        if (status != cudaSuccess) {                                   \
            printf("CUDA API failed at line %d with error: %s (%d)\n", \
                   __LINE__,                                           \
                   cudaGetErrorString(status),                         \
                   status);                                            \
            sfem_abort();                                              \
        }                                                              \
    } while (0)

#define CHECK_CUSPARSE(func)                                               \
    do {                                                                   \
        cusparseStatus_t status = (func);                                  \
        if (status != CUSPARSE_STATUS_SUCCESS) {                           \
            printf("CUSPARSE API failed at line %d with error: %s (%d)\n", \
                   __LINE__,                                               \
                   cusparseGetErrorString(status),                         \
                   status);                                                \
            sfem_abort();                                                  \
        }                                                                  \
    } while (0)

typedef idx_t cu_compat_count_t;
#define SFEM_CUSPARSE_COMPAT_COUNT_T SFEM_CUSPARSE_IDX_T

namespace sfem {

    static bool sfem_cusparse_initialized = false;
    static cusparseHandle_t cusparse_handle;
    void __attribute__((destructor)) sfem_cusparse_destroy() {
        if (sfem_cusparse_initialized) {
            // printf("Destroy CuBLAS\n");
            cusparseDestroy(cusparse_handle);
        }
    }

    static void sfem_cusparse_init() {
        if (!sfem_cusparse_initialized) {
            CHECK_CUSPARSE(cusparseCreate(&cusparse_handle));
            sfem_cusparse_initialized = true;
        }
    }

    class CRSImpl {
    public:
        cusparseSpMatDescr_t matrix;
        cusparseIndexType_t csrRowOffsetsType{SFEM_CUSPARSE_COMPAT_COUNT_T};
        cusparseIndexType_t csrColIndType{SFEM_CUSPARSE_IDX_T};
        cusparseIndexBase_t idxBase{CUSPARSE_INDEX_BASE_ZERO};
        cudaDataType valueType{SFEM_CUSPARSE_REAL_T};
        cusparseOperation_t op_type{CUSPARSE_OPERATION_NON_TRANSPOSE};

#if CUDART_VERSION < 12000
        cusparseSpMVAlg_t alg{CUSPARSE_MV_ALG_DEFAULT};
#else
        cusparseSpMVAlg_t alg{CUSPARSE_SPMV_ALG_DEFAULT};
#endif
        cusparseDnVecDescr_t vecX, vecY;
        size_t bufferSize{0};
        bool initialized{false};
        ptrdiff_t rows;
        ptrdiff_t cols;
        void* dBuffer{NULL};
        double alpha{1};
        double beta{1};

        std::shared_ptr<Buffer<count_t>> rowptr;
        std::shared_ptr<Buffer<idx_t>> colidx;
        std::shared_ptr<Buffer<real_t>> values;

        std::shared_ptr<Buffer<cu_compat_count_t>> rowptr_compat;

        CRSImpl(const ptrdiff_t rows, const ptrdiff_t cols,
                    const std::shared_ptr<Buffer<count_t>>& rowptr,
                    const std::shared_ptr<Buffer<idx_t>>& colidx,
                    const std::shared_ptr<Buffer<real_t>>& values, const real_t scale_output)
            : rows(rows), cols(cols), colidx(colidx), values(values), beta(scale_output) {
            sfem_cusparse_init();
            assign_rowptr(rowptr, this->rowptr);
        }

        static const int needs_conversion = !std::is_same<cu_compat_count_t, count_t>::value;

        void assign_rowptr(const std::shared_ptr<Buffer<count_t>>& in,
                           std::shared_ptr<Buffer<cu_compat_count_t>>& out) {
            static_assert(!needs_conversion);
            out = in;
        }

        void initialize(const real_t* const x, real_t* const y) {
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, cols, (void*)x, valueType));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, rows, (void*)y, valueType));

            CHECK_CUSPARSE(cusparseCreateCsr(&matrix,
                                             rows,
                                             rows,
                                             colidx->size(),
                                             rowptr->data(),
                                             colidx->data(),
                                             values->data(),
                                             csrRowOffsetsType,
                                             csrColIndType,
                                             idxBase,
                                             valueType));

            CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse_handle,
                                                   op_type,
                                                   &alpha,
                                                   matrix,
                                                   vecX,
                                                   &beta,
                                                   vecY,
                                                   valueType,
                                                   alg,
                                                   &bufferSize));

            CHECK_CUDA(cudaMalloc(&dBuffer, bufferSize));

            CHECK_CUDA(cudaPeekAtLastError());
        }

        ~CRSImpl() {
            CHECK_CUDA(cudaFree(dBuffer));
            CHECK_CUSPARSE(cusparseDestroySpMat(matrix));
            CHECK_CUSPARSE(cusparseDestroyDnVec(vecX));
            CHECK_CUSPARSE(cusparseDestroyDnVec(vecY));
        }

        void apply(const real_t* const x, real_t* const y) {
            if (!initialized) {
                initialize(x, y);
                initialized = true;
            } else {
                CHECK_CUSPARSE(cusparseDnVecSetValues(vecX, (void*)x));
                CHECK_CUSPARSE(cusparseDnVecSetValues(vecY, (void*)y));
            }

            CHECK_CUSPARSE(cusparseSpMV(cusparse_handle,
                                        op_type,
                                        &alpha,
                                        matrix,
                                        vecX,
                                        &beta,
                                        vecY,
                                        valueType,
                                        alg,
                                        dBuffer));
        }
    };

    std::shared_ptr<CRS<count_t, idx_t, real_t>> d_crs_spmv(
            const ptrdiff_t rows, const ptrdiff_t cols,
            const std::shared_ptr<Buffer<count_t>>& rowptr,
            const std::shared_ptr<Buffer<idx_t>>& colidx,
            const std::shared_ptr<Buffer<real_t>>& values, const real_t scale_output) {
        auto ret = std::make_shared<CRS<count_t, idx_t, real_t>>();
        ret->row_ptr = rowptr;
        ret->col_idx = colidx;
        ret->values = values;
        ret->cols_ = cols;
        ret->uniform_pre_output_scaling = scale_output;
        ret->execution_space_ = EXECUTION_SPACE_DEVICE;

        auto impl = std::make_shared<CRSImpl>(rows, cols, rowptr, colidx, values, scale_output);
        ret->apply_ = [=](const real_t* const x, real_t* const y) {
            impl->beta = ret->uniform_pre_output_scaling;
            impl->apply(x, y);
        };
        return ret;
    }

    class SymCooSpMVImpl {
    public:
        cusparseSpMatDescr_t matrix;
        cusparseIndexType_t cooIndType{SFEM_CUSPARSE_IDX_T};
        cusparseIndexBase_t idxBase{CUSPARSE_INDEX_BASE_ZERO};
        cudaDataType valueType{SFEM_CUSPARSE_REAL_T};
        cusparseOperation_t op_type{CUSPARSE_OPERATION_NON_TRANSPOSE};

#if CUDART_VERSION < 12000
        cusparseSpMVAlg_t alg{CUSPARSE_MV_ALG_DEFAULT};
#else
        cusparseSpMVAlg_t alg{CUSPARSE_SPMV_ALG_DEFAULT};
#endif
        cusparseDnVecDescr_t vecX, vecY;
        size_t bufferSize{0};
        bool initialized{false};
        ptrdiff_t ndofs;
        void* dBuffer{NULL};
        double alpha{1};
        double beta{1};
        double one{1};
        std::shared_ptr<BLAS<real_t>> blas;

        std::shared_ptr<Buffer<count_t>> rowidx;
        std::shared_ptr<Buffer<idx_t>> colidx;
        std::shared_ptr<Buffer<real_t>> values;

        // probably should have alpha / beta args?
        SymCooSpMVImpl(const ptrdiff_t ndofs, const std::shared_ptr<Buffer<idx_t>>& rowidx,
                       const std::shared_ptr<Buffer<idx_t>>& colidx,
                       const std::shared_ptr<Buffer<real_t>>& values, const real_t scale_output)
            : ndofs(ndofs), rowidx(rowidx), colidx(colidx), values(values), beta(scale_output) {
            sfem_cusparse_init();

            assert(rowidx->size() == colidx->size());
            assert(values->size() == colidx->size());
        }

        void initialize(const real_t* const x, real_t* const y) {
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecX, ndofs, (void*)x, valueType));
            CHECK_CUSPARSE(cusparseCreateDnVec(&vecY, ndofs, (void*)y, valueType));

            // printf("SymCooSpMVImpl::initialize: %ld %ld\n", (long)ndofs, (long)rowidx->size());
            // fflush(stdout);

            CHECK_CUSPARSE(cusparseCreateCoo(&matrix,
                                             ndofs,
                                             ndofs,
                                             rowidx->size(),
                                             rowidx->data(),
                                             colidx->data(),
                                             values->data(),
                                             cooIndType,
                                             idxBase,
                                             valueType));

            CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse_handle,
                                                   CUSPARSE_OPERATION_NON_TRANSPOSE,
                                                   &alpha,
                                                   matrix,
                                                   vecX,
                                                   &beta,
                                                   vecY,
                                                   valueType,
                                                   alg,
                                                   &bufferSize));

            size_t bufferSize_transpose = 0;
            CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse_handle,
                                                   CUSPARSE_OPERATION_TRANSPOSE,
                                                   &alpha,
                                                   matrix,
                                                   vecX,
                                                   &beta,
                                                   vecY,
                                                   valueType,
                                                   alg,
                                                   &bufferSize_transpose));
            bufferSize = (bufferSize > bufferSize_transpose) ? bufferSize : bufferSize_transpose;
            CHECK_CUDA(cudaMalloc(&dBuffer, bufferSize));

            CHECK_CUDA(cudaPeekAtLastError());
        }

        ~SymCooSpMVImpl() {
            CHECK_CUSPARSE(cusparseDestroySpMat(matrix));
            CHECK_CUDA(cudaFree(dBuffer));

            CHECK_CUSPARSE(cusparseDestroyDnVec(vecX));
            CHECK_CUSPARSE(cusparseDestroyDnVec(vecY));
        }

        void apply(const real_t* const x, real_t* const y) {
            SFEM_DEBUG_SYNCHRONIZE(nullptr);
            if (!initialized) {
                initialize(x, y);
                initialized = true;
            } else {
                CHECK_CUSPARSE(cusparseDnVecSetValues(vecX, (void*)x));
                CHECK_CUSPARSE(cusparseDnVecSetValues(vecY, (void*)y));
            }

            CHECK_CUSPARSE(cusparseSpMV(cusparse_handle,
                                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                                        &alpha,
                                        matrix,
                                        vecX,
                                        &beta,
                                        vecY,
                                        valueType,
                                        alg,
                                        dBuffer));

            CHECK_CUSPARSE(cusparseSpMV(cusparse_handle,
                                        CUSPARSE_OPERATION_TRANSPOSE,
                                        &alpha,
                                        matrix,
                                        vecX,
                                        &one,
                                        vecY,
                                        valueType,
                                        alg,
                                        dBuffer));
            SFEM_DEBUG_SYNCHRONIZE(nullptr);
        }
    };

    // Boundary conditions should be imposed before by hand... (if any) so cusparse API is valid
    std::shared_ptr<CooSym<idx_t, real_t>> d_sym_coo_spmv(
            const ptrdiff_t ndofs, const std::shared_ptr<Buffer<idx_t>>& rowidx,
            const std::shared_ptr<Buffer<idx_t>>& colidx,
            const std::shared_ptr<Buffer<real_t>>& values,
            const std::shared_ptr<Buffer<real_t>>& diag_values, const real_t scale_output) {
        auto ret = std::make_shared<CooSym<idx_t, real_t>>();
        ret->offdiag_colidx = colidx;
        ret->offdiag_rowidx = rowidx;
        ret->values = values;
        ret->diag_values = diag_values;
        ret->ndofs = ndofs;
        ret->execution_space_ = EXECUTION_SPACE_DEVICE;

        ret->blas = GPUBLAS<real_t>::create();
        auto impl = std::make_shared<SymCooSpMVImpl>(ndofs, rowidx, colidx, values, scale_output);
        ret->apply_ = [=](const real_t* const x, real_t* const y) {
            impl->apply(x, y);
            ret->blas->xypaz(ndofs, diag_values->data(), x, 1, y);
        };
        return ret;
    }

#if CUDART_VERSION >= 12000
#if defined(SFEM_ENABLE_HIP)
    // hipSPARSE has no generic BSR matrix (cusparseCreateBsr): its bsrmv takes the same arrays, row-major
    // blocks and 32-bit indices.
    static hipsparseStatus_t hip_bsrmv(const int mb, const int nb, const int nnzb, const double* alpha,
                                       const hipsparseMatDescr_t descr, const double* values, const int* rowptr,
                                       const int* colidx, const int block_size, const double* x, const double* beta,
                                       double* y) {
        return hipsparseDbsrmv(cusparse_handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nb,
                               nnzb, alpha, descr, values, rowptr, colidx, block_size, x, beta, y);
    }

    static hipsparseStatus_t hip_bsrmv(const int mb, const int nb, const int nnzb, const float* alpha,
                                       const hipsparseMatDescr_t descr, const float* values, const int* rowptr,
                                       const int* colidx, const int block_size, const float* x, const float* beta,
                                       float* y) {
        return hipsparseSbsrmv(cusparse_handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nb,
                               nnzb, alpha, descr, values, rowptr, colidx, block_size, x, beta, y);
    }

    class BSRImpl {
    public:
        static_assert(std::is_same<count_t, int>::value && std::is_same<idx_t, int>::value,
                      "hipSPARSE's bsrmv takes 32-bit row pointers and column indices");

        hipsparseMatDescr_t descr{nullptr};
        ptrdiff_t           block_rows;
        ptrdiff_t           block_cols;
        int                 block_size;
        real_t              alpha{1};
        real_t              beta{1};

        std::shared_ptr<Buffer<count_t>> rowptr;
        std::shared_ptr<Buffer<idx_t>>   colidx;
        std::shared_ptr<Buffer<real_t>>  values;

        BSRImpl(const ptrdiff_t block_rows, const ptrdiff_t block_cols, const int block_size,
                const std::shared_ptr<Buffer<count_t>>& rowptr, const std::shared_ptr<Buffer<idx_t>>& colidx,
                const std::shared_ptr<Buffer<real_t>>& values, const real_t scale_output)
            : block_rows(block_rows),
              block_cols(block_cols),
              block_size(block_size),
              beta(scale_output),
              rowptr(rowptr),
              colidx(colidx),
              values(values) {
            sfem_cusparse_init();
            CHECK_CUSPARSE(hipsparseCreateMatDescr(&descr));
            CHECK_CUSPARSE(hipsparseSetMatIndexBase(descr, HIPSPARSE_INDEX_BASE_ZERO));
        }

        ~BSRImpl() { CHECK_CUSPARSE(hipsparseDestroyMatDescr(descr)); }

        void apply(const real_t* const x, real_t* const y) {
            SFEM_TRACE_SCOPE("BSR_CUDA::apply");
            CHECK_CUSPARSE(hip_bsrmv(block_rows,
                                     block_cols,
                                     colidx->size(),
                                     &alpha,
                                     descr,
                                     values->data(),
                                     rowptr->data(),
                                     colidx->data(),
                                     block_size,
                                     x,
                                     &beta,
                                     y));
        }
    };
#else
    class BSRImpl {
    public:
        cusparseSpMatDescr_t matrix;
        cusparseIndexType_t csrRowOffsetsType{SFEM_CUSPARSE_COMPAT_COUNT_T};
        cusparseIndexType_t csrColIndType{SFEM_CUSPARSE_IDX_T};
        cusparseIndexBase_t idxBase{CUSPARSE_INDEX_BASE_ZERO};
        cudaDataType valueType{SFEM_CUSPARSE_REAL_T};
        cusparseOperation_t op_type{CUSPARSE_OPERATION_NON_TRANSPOSE};

        cusparseSpMVAlg_t alg{CUSPARSE_SPMV_ALG_DEFAULT};

        cusparseDnVecDescr_t vecX, vecY;
        size_t bufferSize{0};
        bool initialized{false};
        ptrdiff_t block_rows;
        ptrdiff_t block_cols;
        int block_size;
        void* dBuffer{NULL};
        double alpha{1};
        double beta{1};
        cusparseOrder_t order{CUSPARSE_ORDER_ROW};

        std::shared_ptr<Buffer<count_t>> rowptr;
        std::shared_ptr<Buffer<idx_t>> colidx;
        std::shared_ptr<Buffer<real_t>> values;

        std::shared_ptr<Buffer<cu_compat_count_t>> rowptr_compat;

        BSRImpl(const ptrdiff_t block_rows, const ptrdiff_t block_cols, const int block_size,
                    const std::shared_ptr<Buffer<count_t>>& rowptr,
                    const std::shared_ptr<Buffer<idx_t>>& colidx,
                    const std::shared_ptr<Buffer<real_t>>& values, const real_t scale_output)
            : block_rows(block_rows),
              block_cols(block_cols),
              block_size(block_size),
              colidx(colidx),
              values(values),
              beta(scale_output) {
            sfem_cusparse_init();
            assign_rowptr(rowptr, this->rowptr);
        }

        static const int needs_conversion = !std::is_same<cu_compat_count_t, count_t>::value;

        void assign_rowptr(const std::shared_ptr<Buffer<count_t>>& in,
                           std::shared_ptr<Buffer<cu_compat_count_t>>& out) {
            static_assert(!needs_conversion);
            out = in;
        }

        void initialize(const real_t* const x, real_t* const y) {
            CHECK_CUSPARSE(
                    cusparseCreateDnVec(&vecX, block_cols * block_size, (void*)x, valueType));
            CHECK_CUSPARSE(
                    cusparseCreateDnVec(&vecY, block_rows * block_size, (void*)y, valueType));

            CHECK_CUSPARSE(cusparseCreateBsr(&matrix,
                                             block_rows,
                                             block_rows,
                                             colidx->size(),
                                             block_size,
                                             block_size,
                                             rowptr->data(),
                                             colidx->data(),
                                             values->data(),
                                             csrRowOffsetsType,
                                             csrColIndType,
                                             idxBase,
                                             valueType,
                                             order));

            CHECK_CUSPARSE(cusparseSpMV_bufferSize(cusparse_handle,
                                                   op_type,
                                                   &alpha,
                                                   matrix,
                                                   vecX,
                                                   &beta,
                                                   vecY,
                                                   valueType,
                                                   alg,
                                                   &bufferSize));

            CHECK_CUDA(cudaMalloc(&dBuffer, bufferSize));

            CHECK_CUDA(cudaPeekAtLastError());
        }

        ~BSRImpl() {
            CHECK_CUDA(cudaFree(dBuffer));
            CHECK_CUSPARSE(cusparseDestroySpMat(matrix));
            CHECK_CUSPARSE(cusparseDestroyDnVec(vecX));
            CHECK_CUSPARSE(cusparseDestroyDnVec(vecY));
        }

        void apply(const real_t* const x, real_t* const y) {
            SFEM_TRACE_SCOPE("BSR_CUDA::apply");

            if (!initialized) {
                initialize(x, y);
                initialized = true;
            } else {
                CHECK_CUSPARSE(cusparseDnVecSetValues(vecX, (void*)x));
                CHECK_CUSPARSE(cusparseDnVecSetValues(vecY, (void*)y));
            }

            CHECK_CUSPARSE(cusparseSpMV(cusparse_handle,
                                        op_type,
                                        &alpha,
                                        matrix,
                                        vecX,
                                        &beta,
                                        vecY,
                                        valueType,
                                        alg,
                                        dBuffer));
        }
    };
#endif  // SFEM_ENABLE_HIP

    std::shared_ptr<BSR<count_t, idx_t, real_t>> d_bsr_spmv(const ptrdiff_t                         block_rows,
                                                            const ptrdiff_t                         block_cols,
                                                            const int                               block_size,
                                                            const std::shared_ptr<Buffer<count_t>>& rowptr,
                                                            const std::shared_ptr<Buffer<idx_t>>&   colidx,
                                                            const std::shared_ptr<Buffer<real_t>>&  values,
                                                            const real_t                            scale_output,
                                                            const ExecutionContext&                 context) {
        auto ret = std::make_shared<BSR<count_t, idx_t, real_t>>();
        ret->row_ptr = rowptr;
        ret->col_idx = colidx;
        ret->values = values;
        ret->block_cols_ = block_cols;
        ret->row_block_size_ = block_size;
        ret->col_block_size_ = block_size;
        ret->context_        = context;

        auto impl = std::make_shared<BSRImpl>(
                block_rows, block_cols, block_size, rowptr, colidx, values, scale_output);
        ret->apply_ = [=](const real_t* const x, real_t* const y) { impl->apply(x, y); };
        return ret;
    }

#else
    std::shared_ptr<BSR<count_t, idx_t, real_t>> d_bsr_spmv(const ptrdiff_t                         rows,
                                                            const ptrdiff_t                         cols,
                                                            const int                               block_size,
                                                            const std::shared_ptr<Buffer<count_t>>& rowptr,
                                                            const std::shared_ptr<Buffer<idx_t>>&   colidx,
                                                            const std::shared_ptr<Buffer<real_t>>&  values,
                                                            const real_t                            scale_output,
                                                            const ExecutionContext&                 context) {
        assert(false);
        return nullptr;
    }
#endif

}  // namespace sfem

#else

namespace sfem {
    std::shared_ptr<CRS<count_t, idx_t, real_t>> d_crs_spmv(
            const ptrdiff_t rows, const ptrdiff_t cols,
            const std::shared_ptr<Buffer<count_t>>& rowptr,
            const std::shared_ptr<Buffer<idx_t>>& colidx,
            const std::shared_ptr<Buffer<real_t>>& values, const real_t scale_output) {
        SFEM_UNUSED(rows);
        SFEM_UNUSED(cols);
        SFEM_UNUSED(rowptr);
        SFEM_UNUSED(colidx);
        SFEM_UNUSED(values);
        SFEM_UNUSED(scale_output);
        SFEM_ERROR("The device product of a CRS matrix needs a build with SFEM_ENABLE_CUSPARSE=ON\n");
        return nullptr;
    }

    std::shared_ptr<CooSym<idx_t, real_t>> d_sym_coo_spmv(
            const ptrdiff_t ndofs,
            const std::shared_ptr<Buffer<idx_t>>& rowidx,
            const std::shared_ptr<Buffer<idx_t>>& colidx,
            const std::shared_ptr<Buffer<real_t>>& values,
            const std::shared_ptr<Buffer<real_t>>& diag_values,
            const real_t scale_output) {
        SFEM_UNUSED(ndofs);
        SFEM_UNUSED(rowidx);
        SFEM_UNUSED(colidx);
        SFEM_UNUSED(values);
        SFEM_UNUSED(diag_values);
        SFEM_UNUSED(scale_output);
        SFEM_ERROR("The device product of a COO_SYM matrix needs a build with SFEM_ENABLE_CUSPARSE=ON\n");
        return nullptr;
    }

    // Without cuSPARSE the library's own kernel (sfem_BSR_cuda.cu).
    std::shared_ptr<BSR<count_t, idx_t, real_t>> d_bsr_spmv(const ptrdiff_t                         rows,
                                                            const ptrdiff_t                         cols,
                                                            const int                               block_size,
                                                            const std::shared_ptr<Buffer<count_t>>& rowptr,
                                                            const std::shared_ptr<Buffer<idx_t>>&   colidx,
                                                            const std::shared_ptr<Buffer<real_t>>&  values,
                                                            const real_t                            scale_output,
                                                            const ExecutionContext&                 context) {
        auto ret                        = std::make_shared<BSR<count_t, idx_t, real_t>>();
        ret->row_ptr                    = rowptr;
        ret->col_idx                    = colidx;
        ret->values                     = values;
        ret->block_cols_                = cols;
        ret->row_block_size_            = block_size;
        ret->col_block_size_            = block_size;
        ret->uniform_pre_output_scaling = scale_output;
        ret->context_                   = context;
        ret->apply_                     = [=](const real_t* const x, real_t* const y) {
            d_bsr_spmv_native<count_t, idx_t, real_t, real_t>(
                    rows, block_size, rowptr->data(), colidx->data(), values->data(), scale_output, x, y, context.stream());
        };
        return ret;
    }
}  // namespace sfem

#endif
