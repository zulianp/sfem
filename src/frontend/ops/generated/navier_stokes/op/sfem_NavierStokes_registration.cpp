#include "sfem_NavierStokes.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_NavierStokes_generated_op() {
    OpFactory::register_op("NavierStokes", NavierStokes::create);
    OpFactory::register_op("ss:NavierStokes", NavierStokes::create);
  }
}  // namespace sfem
