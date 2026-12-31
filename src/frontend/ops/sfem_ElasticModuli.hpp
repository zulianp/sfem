#ifndef SFEM_ELASTIC_MODULI_HPP
#define SFEM_ELASTIC_MODULI_HPP

#include "sfem_ForwardDeclarations.hpp"
#include "sfem_base.hpp"

#ifdef SFEM_ENABLE_RYAML
#include <ryml.hpp>
#endif

namespace sfem {

    /// Gives an operator made with its default parameters those of the environment, SFEM_SHEAR_MODULUS and
    /// SFEM_FIRST_LAME_PARAMETER, where they are set; a scalar one on `space` has none.  After its `initialize`.
    void set_lame_from_env(Op &op, const FunctionSpace &space);

#ifdef SFEM_ENABLE_RYAML
    /// The Lame parameters of the two elastic moduli that `node` names, itself or in its `parameters` or `material`:
    /// any two of `young_modulus` (`youngs_modulus`, `E`), `poisson_ratio` (`nu`), `bulk_modulus` (`K`), `shear_modulus`
    /// and `first_lame_parameter`.
    /// @return Whether it names any.  One alone, three, and moduli of no stable material end the run with a message.
    bool lame_from_yaml(const ryml::ConstNodeRef &node, real_t &mu, real_t &lambda);
#endif

}  // namespace sfem

#endif  // SFEM_ELASTIC_MODULI_HPP
