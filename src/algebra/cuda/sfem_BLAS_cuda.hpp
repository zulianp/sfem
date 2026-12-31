#ifndef SFEM_CUDA_BLAS_HPP
#define SFEM_CUDA_BLAS_HPP

#include "sfem_base.hpp"
#include "sfem_tpl_blas.hpp"

#include <functional>
#include <memory>

#ifdef __cplusplus
extern "C" {
#endif

real_t *d_allocate(const size_t n);
void    d_destroy(void *a);

void *d_buffer_alloc(const size_t n);
void  d_buffer_destroy(void *a);

void d_memset(void *ptr, int value, const size_t n);
/// Bytes in use on the current device, by this process and any other: total minus free.
size_t d_memory_in_use(void);
// The device's stream-ordered pool's high-water mark (bytes since the process began): what updates
// held only while they ran, between two samples of d_memory_in_use.
size_t d_memory_pool_peak(void);
void copy_device_to_host(const size_t n, const void *const d, void *h);
void copy_host_to_device(const size_t n, const void *const h, void *d);
void d_memcpy(const ptrdiff_t n, const void *const src, void *const dest);

void device_to_host(const size_t n, const real_t *const d, real_t *h);
void host_to_device(const size_t n, const real_t *const h, real_t *d);

void d_copy(const ptrdiff_t n, const real_t *const src, real_t *const dest);

real_t d_dot(const ptrdiff_t n, const real_t *const l, const real_t *const r);

void d_ediv(const ptrdiff_t n, const real_t *const l, const real_t *const r, real_t *const result, void *const stream);

void d_axpby(const ptrdiff_t n, const real_t alpha, const real_t *const x, const real_t beta, real_t *const y);

void d_axpy(const ptrdiff_t n, const real_t alpha, const real_t *const x, real_t *const y);

void d_scal(const ptrdiff_t n, const real_t alpha, real_t *const x);

real_t d_nrm2(const ptrdiff_t n, const real_t *const x);

void d_zaxpby(const ptrdiff_t,
              const real_t        alpha,
              const real_t *const x,
              const real_t        beta,
              const real_t *const y,
              real_t *const       z);

#ifdef __cplusplus
}
#endif

namespace sfem {

    /// Keeps the current device's stream-ordered pool from returning freed memory at every
    /// synchronisation (CUDA's default release threshold is 0): a cudaMallocAsync then reuses the pool
    /// instead of mapping memory in the driver, which on a GH200 node stalls for up to hundreds of
    /// milliseconds while the processes on the other GPUs map and unmap theirs.  The pool holds at most
    /// its high-water mark.  Once per process, at the first device BLAS: after smesh has chosen the
    /// rank's GPU, before which CUDA must not start.
    void keep_the_device_pool();

    /// The device BLAS: every operation is ordered on its context's stream, and the scalar results
    /// of the reductions come back through a reusable pinned slot, with no allocation per call.
    template <typename T>
    class GPUBLAS final : public BLAS<T> {
    public:
        explicit GPUBLAS(const ExecutionContext& context) : BLAS<T>(context) { keep_the_device_pool(); }

        static std::shared_ptr<GPUBLAS<T>> create(const ExecutionContext& context = ExecutionContext::device()) {
            return std::make_shared<GPUBLAS<T>>(context);
        }

        T* allocate(const std::size_t n) override;
        void destroy(void* a) override;
        /// Memory for `allocate` other than cudaMalloc's, given and taken back in the order of the stream.
        void set_memory(const std::function<void*(std::size_t bytes)>& allocate, const std::function<void(void*)>& free) {
            allocate_ = allocate;
            free_     = free;
        }

        void zeros(const std::size_t size, T* const x) override;
        void values(const std::size_t size, const T value, T* const x) override;

        void copy(const ptrdiff_t n, const T* const src, T* const dest) override;

        T dot(const ptrdiff_t n, const T* const l, const T* const r) override;
        void dot(const ptrdiff_t n, const T* const l, const T* const r, T* const result) override;
        void dots(const int count, const ptrdiff_t n, const T *const *const l, const T *const *const r, T *const out) override;
        void axpy(const ptrdiff_t n, const T alpha, const T* const x, T* const y) override;
        void axpby(const ptrdiff_t n, const T alpha, const T* const x, const T beta, T* const y) override;
        void scal(const std::ptrdiff_t n, const T alpha, T* const x) override;
        void reciprocal(const std::ptrdiff_t n, const T alpha, T* const x) override;
        T norm2(const ptrdiff_t n, const T* const x) override;
        void zaxpby(const ptrdiff_t n, const T alpha, const T* const x, const T beta, const T* const y, T* const z) override;
        void xypaz(const ptrdiff_t n, const T* const x, const T* const y, const T alpha, T* const z) override;

    private:
        std::function<void*(std::size_t)> allocate_;
        std::function<void(void*)>        free_;
    };

    void device_synchronize();
    bool is_ptr_device(const void* ptr);

    template <typename T>
    int sbv_mult3(const ptrdiff_t    n_blocks,
                  const idx_t *const idx,
                  const T *const     dd,
                  const T *const     s,
                  const T *const     x,
                  T *const           y,
                  void *const        stream);

    /// y += the diagonal of the symmetric blocks `dd`, the upper triangle of each by rows (sbv: hessian_block_diag_sym).
    template <typename T>
    int add_diagonal_of_sbv(const ptrdiff_t n_blocks, const int block_size, const T *const dd, T *const y, void *const stream);

}  // namespace sfem

#endif  // SFEM_CUDA_BLAS_HPP
