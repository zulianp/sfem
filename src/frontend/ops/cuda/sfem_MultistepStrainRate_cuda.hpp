#pragma once

#include "sfem_multistep_strain_rate_kernels.hpp"
#include "smesh_elem_type.hpp"

namespace sfem {

    /// set_multistep_strain_rate's elements on the device (msr_tet4_element, msr_hex8_element), v's pointers
    /// device memory; n_bad (host): the elements not positively oriented. Waits for the stream.
    int cu_multistep_strain_rate(const smesh::ElemType type, const MSRView& v, int* const n_bad, void* const stream);

}  // namespace sfem
