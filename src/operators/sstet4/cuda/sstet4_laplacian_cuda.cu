#include "sstet4_laplacian_cuda.hpp"

#include "sfem_cuda_base.hpp"

#include <algorithm>

namespace {
    constexpr int THREADS_PER_BLOCK = 128;
    /// Shared memory of a block: as many elements as fit it, one at least where they fit SHARED_LIMIT.
    constexpr size_t SHARED_TARGET = 12 * 1024;
    constexpr size_t SHARED_LIMIT  = 40 * 1024;
    constexpr int    MAX_ELEMENTS  = 32;
}  // namespace

/// A block takes `per_block` elements; its threads share out their nodes, then their weights, then their
/// rows, each thread the same node of neighbouring elements. GATHER keeps the elements' values of x in
/// shared memory; the lattices too large for it read them where they are.
template <typename T, bool GATHER>
__global__ void cu_sstet4_laplacian_apply_kernel(const int                                nxe,
                                                 const int                                n_weights,
                                                 const int                                per_block,
                                                 const T                                  h,
                                                 const int *const SFEM_RESTRICT           rowptr,
                                                 const int *const SFEM_RESTRICT           entries,
                                                 const int *const SFEM_RESTRICT           coeffs,
                                                 const ptrdiff_t                          nelements,
                                                 idx_t **const SFEM_RESTRICT              elements,
                                                 const ptrdiff_t                          fff_stride,
                                                 const cu_jacobian_t *const SFEM_RESTRICT fff,
                                                 const T *const SFEM_RESTRICT             x,
                                                 T *const SFEM_RESTRICT                   y) {
    extern __shared__ char shared[];
    T *const               weights = (T *)shared;
    T *const               u       = weights + n_weights * per_block;

    const ptrdiff_t first = blockIdx.x * (ptrdiff_t)per_block;
    const int       n     = nelements - first < per_block ? int(nelements - first) : per_block;

    if (GATHER) {
        for (int k = threadIdx.x; k < n * nxe; k += blockDim.x) {
            const int i = k / n;
            u[k]        = x[elements[i][first + (k - i * n)]];
        }
    }

    for (int k = threadIdx.x; k < n * n_weights; k += blockDim.x) {
        const int        w      = k / n;
        const ptrdiff_t  e      = first + (k - w * n);
        const int *const c      = &coeffs[6 * w];
        T                weight = 0;
        for (int d = 0; d < 6; ++d) weight += T(c[d]) * T(fff[d * fff_stride + e]);
        weights[k] = h * weight;
    }

    __syncthreads();

    for (int k = threadIdx.x; k < n * nxe; k += blockDim.x) {
        const int       i     = k / n;
        const int       local = k - i * n;
        const ptrdiff_t e     = first + local;
        const int       end   = rowptr[i + 1];

        T acc = 0;
        for (int s = rowptr[i]; s < end; ++s) {
            const int entry = entries[s];
            const int col   = entry & 0xffff;
            acc += weights[(entry >> 16) * n + local] * (GATHER ? u[col * n + local] : x[elements[col][e]]);
        }
        atomicAdd(&y[elements[i][e]], acc);
    }
}

template <typename T>
static int cu_sstet4_laplacian_apply_tpl(const int                                level,
                                         const int                                nxe,
                                         const int                                n_weights,
                                         const int *const SFEM_RESTRICT           rowptr,
                                         const int *const SFEM_RESTRICT           entries,
                                         const int *const SFEM_RESTRICT           coeffs,
                                         const ptrdiff_t                          nelements,
                                         idx_t **const SFEM_RESTRICT              elements,
                                         const ptrdiff_t                          fff_stride,
                                         const cu_jacobian_t *const SFEM_RESTRICT fff,
                                         const T *const SFEM_RESTRICT             x,
                                         T *const SFEM_RESTRICT                   y,
                                         void                                    *stream) {
    if (nelements == 0) return SFEM_SUCCESS;
    SFEM_DEBUG_SYNCHRONIZE(stream);

    const bool   gather  = size_t(nxe + n_weights) * sizeof(T) <= SHARED_LIMIT;
    const size_t element = size_t(n_weights + (gather ? nxe : 0)) * sizeof(T);
    if (element > SHARED_LIMIT) {
        SFEM_ERROR("cu_sstet4_laplacian_apply: the %d weights of level %d exceed the shared memory\n", n_weights, level);
        return SFEM_FAILURE;
    }
    const int       per_block = int(std::max(size_t(1), std::min(size_t(MAX_ELEMENTS), SHARED_TARGET / element)));
    const ptrdiff_t n_blocks  = (nelements + per_block - 1) / per_block;
    const T         h         = T(1) / level;

    if (gather) {
        cu_sstet4_laplacian_apply_kernel<T, true>
                <<<n_blocks, THREADS_PER_BLOCK, element * per_block, (cudaStream_t)stream>>>(
                        nxe, n_weights, per_block, h, rowptr, entries, coeffs, nelements, elements, fff_stride, fff, x, y);
    } else {
        cu_sstet4_laplacian_apply_kernel<T, false>
                <<<n_blocks, THREADS_PER_BLOCK, element * per_block, (cudaStream_t)stream>>>(
                        nxe, n_weights, per_block, h, rowptr, entries, coeffs, nelements, elements, fff_stride, fff, x, y);
    }
    return sfem::launch_status(stream, __func__);
}

template <typename T>
__global__ void cu_sstet4_laplacian_diag_kernel(const int                                nxe,
                                                const T                                  h,
                                                const int *const SFEM_RESTRICT           diag,
                                                const int *const SFEM_RESTRICT           coeffs,
                                                const ptrdiff_t                          nelements,
                                                idx_t **const SFEM_RESTRICT              elements,
                                                const ptrdiff_t                          fff_stride,
                                                const cu_jacobian_t *const SFEM_RESTRICT fff,
                                                T *const SFEM_RESTRICT                   values) {
    const ptrdiff_t k = blockIdx.x * (ptrdiff_t)blockDim.x + threadIdx.x;
    if (k >= nelements * nxe) return;
    const ptrdiff_t  i   = k / nelements;
    const ptrdiff_t  e   = k - i * nelements;
    const int *const c   = &coeffs[6 * diag[i]];
    T                acc = 0;
    for (int d = 0; d < 6; ++d) acc += T(c[d]) * T(fff[d * fff_stride + e]);
    atomicAdd(&values[elements[i][e]], h * acc);
}

template <typename T>
static int cu_sstet4_laplacian_diag_tpl(const int                                level,
                                        const int                                nxe,
                                        const int *const SFEM_RESTRICT           diag,
                                        const int *const SFEM_RESTRICT           coeffs,
                                        const ptrdiff_t                          nelements,
                                        idx_t **const SFEM_RESTRICT              elements,
                                        const ptrdiff_t                          fff_stride,
                                        const cu_jacobian_t *const SFEM_RESTRICT fff,
                                        T *const SFEM_RESTRICT                   values,
                                        void                                    *stream) {
    if (nelements == 0) return SFEM_SUCCESS;
    SFEM_DEBUG_SYNCHRONIZE(stream);
    const ptrdiff_t n_blocks = (nelements * nxe + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    cu_sstet4_laplacian_diag_kernel<T><<<n_blocks, THREADS_PER_BLOCK, 0, (cudaStream_t)stream>>>(
            nxe, T(1) / level, diag, coeffs, nelements, elements, fff_stride, fff, values);
    return sfem::launch_status(stream, __func__);
}

// The lattice node of one element per thread: its row, every entry added where the matrix has its column.
template <typename T>
__global__ void cu_sstet4_laplacian_crs_kernel(const int                                nxe,
                                               const T                                  h,
                                               const int *const SFEM_RESTRICT           rowptr,
                                               const int *const SFEM_RESTRICT           entries,
                                               const int *const SFEM_RESTRICT           coeffs,
                                               const ptrdiff_t                          nelements,
                                               idx_t **const SFEM_RESTRICT              elements,
                                               const ptrdiff_t                          fff_stride,
                                               const cu_jacobian_t *const SFEM_RESTRICT fff,
                                               const count_t *const SFEM_RESTRICT       matrix_rowptr,
                                               const idx_t *const SFEM_RESTRICT         matrix_colidx,
                                               T *const SFEM_RESTRICT                   values) {
    const ptrdiff_t k = blockIdx.x * (ptrdiff_t)blockDim.x + threadIdx.x;
    if (k >= nelements * nxe) return;
    const ptrdiff_t i   = k / nelements;
    const ptrdiff_t e   = k - i * nelements;
    const idx_t     row = elements[i][e];

    for (int s = rowptr[i]; s < rowptr[i + 1]; ++s) {
        const idx_t      col    = elements[entries[s] & 0xffff][e];
        const int *const c      = &coeffs[6 * (entries[s] >> 16)];
        T                weight = 0;
        for (int d = 0; d < 6; ++d) weight += T(c[d]) * T(fff[d * fff_stride + e]);
        for (count_t at = matrix_rowptr[row]; at < matrix_rowptr[row + 1]; ++at) {
            if (matrix_colidx[at] == col) {
                atomicAdd(&values[at], h * weight);
                break;
            }
        }
    }
}

template <typename T>
static int cu_sstet4_laplacian_crs_tpl(const int                                level,
                                       const int                                nxe,
                                       const int *const SFEM_RESTRICT           rowptr,
                                       const int *const SFEM_RESTRICT           entries,
                                       const int *const SFEM_RESTRICT           coeffs,
                                       const ptrdiff_t                          nelements,
                                       idx_t **const SFEM_RESTRICT              elements,
                                       const ptrdiff_t                          fff_stride,
                                       const cu_jacobian_t *const SFEM_RESTRICT fff,
                                       const count_t *const SFEM_RESTRICT       matrix_rowptr,
                                       const idx_t *const SFEM_RESTRICT         matrix_colidx,
                                       T *const SFEM_RESTRICT                   values,
                                       void                                    *stream) {
    if (nelements == 0) return SFEM_SUCCESS;
    SFEM_DEBUG_SYNCHRONIZE(stream);
    const ptrdiff_t n_blocks = (nelements * nxe + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;
    cu_sstet4_laplacian_crs_kernel<T><<<n_blocks, THREADS_PER_BLOCK, 0, (cudaStream_t)stream>>>(nxe,
                                                                                               T(1) / level,
                                                                                               rowptr,
                                                                                               entries,
                                                                                               coeffs,
                                                                                               nelements,
                                                                                               elements,
                                                                                               fff_stride,
                                                                                               fff,
                                                                                               matrix_rowptr,
                                                                                               matrix_colidx,
                                                                                               values);
    return sfem::launch_status(stream, __func__);
}

extern int cu_sstet4_laplacian_apply(const int                           level,
                                     const int                           nxe,
                                     const int                           n_weights,
                                     const int *const SFEM_RESTRICT      rowptr,
                                     const int *const SFEM_RESTRICT      entries,
                                     const int *const SFEM_RESTRICT      coeffs,
                                     const ptrdiff_t                     nelements,
                                     idx_t **const SFEM_RESTRICT         elements,
                                     const ptrdiff_t                     fff_stride,
                                     const void *const SFEM_RESTRICT     fff,
                                     const enum smesh::PrimitiveType     real_type,
                                     const void *const SFEM_RESTRICT     x,
                                     void *const SFEM_RESTRICT           y,
                                     void                               *stream) {
#define APPLY(T)                                      \
    cu_sstet4_laplacian_apply_tpl<T>(level,           \
                                     nxe,             \
                                     n_weights,       \
                                     rowptr,          \
                                     entries,         \
                                     coeffs,          \
                                     nelements,       \
                                     elements,        \
                                     fff_stride,      \
                                     (const cu_jacobian_t *)fff, \
                                     (const T *)x,    \
                                     (T *)y,          \
                                     stream)
    switch (real_type) {
        case smesh::SMESH_DEFAULT: return APPLY(real_t);
        case smesh::SMESH_FLOAT32: return APPLY(float);
        case smesh::SMESH_FLOAT64: return APPLY(double);
        default: {
            SFEM_ERROR("cu_sstet4_laplacian_apply: not implemented for type %s (code %d)\n",
                       smesh::to_string(real_type).data(),
                       real_type);
            return SFEM_FAILURE;
        }
    }
#undef APPLY
}

extern int cu_sstet4_laplacian_diag(const int                           level,
                                    const int                           nxe,
                                    const int *const SFEM_RESTRICT      diag,
                                    const int *const SFEM_RESTRICT      coeffs,
                                    const ptrdiff_t                     nelements,
                                    idx_t **const SFEM_RESTRICT         elements,
                                    const ptrdiff_t                     fff_stride,
                                    const void *const SFEM_RESTRICT     fff,
                                    const enum smesh::PrimitiveType     real_type,
                                    void *const SFEM_RESTRICT           values,
                                    void                               *stream) {
#define DIAG(T)                                      \
    cu_sstet4_laplacian_diag_tpl<T>(level,           \
                                    nxe,             \
                                    diag,            \
                                    coeffs,          \
                                    nelements,       \
                                    elements,        \
                                    fff_stride,      \
                                    (const cu_jacobian_t *)fff, \
                                    (T *)values,     \
                                    stream)
    switch (real_type) {
        case smesh::SMESH_DEFAULT: return DIAG(real_t);
        case smesh::SMESH_FLOAT32: return DIAG(float);
        case smesh::SMESH_FLOAT64: return DIAG(double);
        default: {
            SFEM_ERROR("cu_sstet4_laplacian_diag: not implemented for type %s (code %d)\n",
                       smesh::to_string(real_type).data(),
                       real_type);
            return SFEM_FAILURE;
        }
    }
#undef DIAG
}

extern int cu_sstet4_laplacian_crs(const int                          level,
                                   const int                          nxe,
                                   const int *const SFEM_RESTRICT     rowptr,
                                   const int *const SFEM_RESTRICT     entries,
                                   const int *const SFEM_RESTRICT     coeffs,
                                   const ptrdiff_t                    nelements,
                                   idx_t **const SFEM_RESTRICT        elements,
                                   const ptrdiff_t                    fff_stride,
                                   const void *const SFEM_RESTRICT    fff,
                                   const count_t *const SFEM_RESTRICT matrix_rowptr,
                                   const idx_t *const SFEM_RESTRICT   matrix_colidx,
                                   const enum smesh::PrimitiveType    real_type,
                                   void *const SFEM_RESTRICT          values,
                                   void                              *stream) {
#define CRS(T)                                                 \
    cu_sstet4_laplacian_crs_tpl<T>(level,                      \
                                   nxe,                        \
                                   rowptr,                     \
                                   entries,                    \
                                   coeffs,                     \
                                   nelements,                  \
                                   elements,                   \
                                   fff_stride,                 \
                                   (const cu_jacobian_t *)fff, \
                                   matrix_rowptr,              \
                                   matrix_colidx,              \
                                   (T *)values,                \
                                   stream)
    switch (real_type) {
        case smesh::SMESH_DEFAULT: return CRS(real_t);
        case smesh::SMESH_FLOAT32: return CRS(float);
        case smesh::SMESH_FLOAT64: return CRS(double);
        default: {
            SFEM_ERROR("cu_sstet4_laplacian_crs: not implemented for type %s (code %d)\n",
                       smesh::to_string(real_type).data(),
                       real_type);
            return SFEM_FAILURE;
        }
    }
#undef CRS
}
