#include "sfem_Laplace.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_Laplace_generated_op() {
    OpFactory::register_op("Laplace", Laplace::create);
    OpFactory::register_op("ss:Laplace", Laplace::create);
  }
}  // namespace sfem
