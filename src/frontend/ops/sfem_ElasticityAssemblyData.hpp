#ifndef SFEM_ELASTICITY_ASSEMBLY_DATA_HPP
#define SFEM_ELASTICITY_ASSEMBLY_DATA_HPP

#include "sfem_config.h"

#include "sfem_aliases.hpp"

namespace sfem {

    struct ElasticityAssemblyData {
        SharedBuffer<metric_tensor_t> partial_assembly_buffer;
        SharedBuffer<idx_t *>         elements;
        ptrdiff_t                     elements_stride{1};
    };

}  // namespace sfem

#endif  // SFEM_ELASTICITY_ASSEMBLY_DATA_HPP
