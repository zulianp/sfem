#include "sfem_SaintVenantKirchhoff.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_SaintVenantKirchhoff_generated_op() {
    OpFactory::register_op("SaintVenantKirchhoff", SaintVenantKirchhoff::create);
    OpFactory::register_op("ss:SaintVenantKirchhoff", SaintVenantKirchhoff::create);
  }
}  // namespace sfem
