#include "sfem_LinearElasticity.hpp"
#include "sfem_OpFactory.hpp"

namespace sfem {
  void register_LinearElasticity_generated_op() {
    OpFactory::register_op("LinearElasticity", LinearElasticity::create);
    OpFactory::register_op("ss:LinearElasticity", LinearElasticity::create);
  }
}  // namespace sfem
