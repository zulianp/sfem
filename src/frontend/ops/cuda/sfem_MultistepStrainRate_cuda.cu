#include "sfem_MultistepStrainRate_cuda.hpp"

#include <algorithm>

#include "sfem_cuda_base.hpp"

namespace sfem {

    namespace {

        template <int HEX8>
        __global__ void multistep_strain_rate(const MSRView v, int* const SFEM_RESTRICT err) {
            for (ptrdiff_t e = blockIdx.x * blockDim.x + threadIdx.x; e < v.n_elements; e += blockDim.x * gridDim.x) {
                const int bad = HEX8 ? msr_hex8_element(v, e) : msr_tet4_element(v, e);
                if (bad) atomicAdd(err, 1);
            }
        }

    }  // namespace

    int cu_multistep_strain_rate(const smesh::ElemType type, const MSRView& v, int* const n_bad, void* const stream) {
        SFEM_DEBUG_SYNCHRONIZE(stream);
        const cudaStream_t s   = (cudaStream_t)stream;
        int*               err = nullptr;
        if (cudaMallocAsync((void**)&err, sizeof(int), s) != cudaSuccess) return SFEM_FAILURE;
        cudaMemsetAsync(err, 0, sizeof(int), s);

        const int       block = 128;
        const ptrdiff_t grid  = std::max(ptrdiff_t(1), (v.n_elements + block - 1) / block);
        if (type == smesh::HEX8) {
            multistep_strain_rate<1><<<grid, block, 0, s>>>(v, err);
        } else {
            multistep_strain_rate<0><<<grid, block, 0, s>>>(v, err);
        }
        SFEM_DEBUG_SYNCHRONIZE(stream);

        cudaMemcpyAsync(n_bad, err, sizeof(int), cudaMemcpyDeviceToHost, s);
        cudaFreeAsync(err, s);
        return cudaStreamSynchronize(s) == cudaSuccess && cudaGetLastError() == cudaSuccess ? SFEM_SUCCESS : SFEM_FAILURE;
    }

}  // namespace sfem
