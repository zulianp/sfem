#include "sfem_Neumann.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_Neumann_generated_op() {
    OpFactory::register_op("Neumann", Neumann::create);
    OpFactory::register_op("ss:Neumann", Neumann::create);
  }
}  // namespace sfem
