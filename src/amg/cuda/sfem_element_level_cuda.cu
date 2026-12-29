#include "sfem_element_level_cuda.hpp"

#include "sfem_amg_cuda.hpp"
#include "sfem_device_work.cuh"
#include "sfem_execution_context.hpp"

namespace sfem {

    namespace {

        // A thread per row of a dof.
        __global__ void corner_matrix_kernel(const ptrdiff_t dofs, const ElementLevelView view, float *const values) {
            SFEM_THREAD_ITEM(dof, dofs);
            view.corner_row(dof / 3, int(dof % 3), values);
        }

        __global__ void inverse_blocks_kernel(const ptrdiff_t n, const ElementLevelView view, float *const inverse) {
            SFEM_THREAD_ITEM(i, n);
            view.inverse_block(i, &inverse[9 * i]);
        }

    }  // namespace

    template <typename T>
    SharedBuffer<T> d_work_zeros(const ptrdiff_t n) {
        const auto work = DeviceWork::create(default_device_stream());
        auto       ret  = work->buffer<T>(n);
        SFEM_CUDA_CHECK(cudaMemsetAsync(ret->data(), 0, n * sizeof(T), work->stream()));
        return ret;
    }

    template SharedBuffer<float>  d_work_zeros<float>(const ptrdiff_t);
    template SharedBuffer<double> d_work_zeros<double>(const ptrdiff_t);

    std::shared_ptr<AMGMatrix> d_corner_matrix(const CornerTransfer &transfer, const ElementLevelView &view) {
        SFEM_TRACE_SCOPE("amg::d_corner_matrix");
        const ptrdiff_t nc     = transfer.n_corners();
        const auto      values = smesh::create_device_buffer<float>(ptrdiff_t(transfer.col_idx->size()) * 9);
        SFEM_LAUNCH_ITEMS(corner_matrix_kernel, nc * 3, (cudaStream_t)default_device_stream(), nc * 3, view, values->data());
        return d_amg_matrix(nc, transfer.local_corners, 3, 3, transfer.row_ptr, transfer.col_idx, values);
    }

    SharedBuffer<float> d_inverse_blocks(const ptrdiff_t n, const ElementLevelView &view) {
        const auto ret = smesh::create_device_buffer<float>(n * 9);
        SFEM_LAUNCH_ITEMS(inverse_blocks_kernel, n, (cudaStream_t)default_device_stream(), n, view, ret->data());
        return ret;
    }

}  // namespace sfem
