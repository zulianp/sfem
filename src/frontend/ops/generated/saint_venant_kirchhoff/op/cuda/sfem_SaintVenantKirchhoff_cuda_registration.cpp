#include "sfem_SaintVenantKirchhoff_cuda.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_SaintVenantKirchhoff_cuda_generated_op() {
    OpFactory::register_op("gpu:SaintVenantKirchhoff", GPUSaintVenantKirchhoff::create);
    OpFactory::register_op("gpu:ss:SaintVenantKirchhoff", GPUSaintVenantKirchhoff::create);
  }
}  // namespace sfem
