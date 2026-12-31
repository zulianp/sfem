#include "sfem_ElasticModuli.hpp"

#include "sfem_ElasticityParameters.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_Op.hpp"
#include "sfem_logger.hpp"
#include "smesh_env.hpp"

#include <cmath>
#include <cstdlib>
#include <initializer_list>

namespace sfem {

    void set_lame_from_env(Op &op, const FunctionSpace &space) {
        if (space.block_size() == 1) return;
        const struct {
            const char *variable, *parameter;
        } moduli[] = {{"SFEM_SHEAR_MODULUS", "mu"}, {"SFEM_FIRST_LAME_PARAMETER", "lambda"}};
        for (const auto &m : moduli) {
            if (std::getenv(m.variable)) op.set_value_in_block("", m.parameter, smesh::Env::read(m.variable, real_t(0)));
        }
    }

#ifdef SFEM_ENABLE_RYAML
    namespace {
        bool read(const ryml::ConstNodeRef &node, const std::initializer_list<const char *> names, real_t &value) {
            const auto of = [&](const ryml::ConstNodeRef &where) {
                for (const char *const name : names) {
                    if (!where.has_child(name)) continue;
                    where[name].load(&value);
                    return true;
                }
                return false;
            };
            return of(node) || (node.has_child("parameters") && of(node["parameters"])) ||
                   (node.has_child("material") && of(node["material"]));
        }
    }  // namespace

    bool lame_from_yaml(const ryml::ConstNodeRef &node, real_t &mu, real_t &lambda) {
        YoungsModulus      E(0);
        PoissonRatio       nu(0);
        BulkModulus        K(0);
        ShearModulus       shear(0);
        LameFirstParameter first(0);

        const bool has_E = read(node, {"young_modulus", "youngs_modulus", "E"}, E.value), has_nu = read(node, {"poisson_ratio", "nu"}, nu.value),
                   has_K = read(node, {"bulk_modulus", "K"}, K.value), has_shear = read(node, {"shear_modulus"}, shear.value),
                   has_first = read(node, {"first_lame_parameter"}, first.value);

        const int given = has_E + has_nu + has_K + has_shear + has_first;
        if (given == 0) return false;
        if (given != 2) {
            SFEM_ERROR("material: %d of the elastic moduli young_modulus, poisson_ratio, bulk_modulus, shear_modulus and "
                       "first_lame_parameter given; two define the material\n",
                       given);
        }

        if (!has_shear) {
            if (has_E && has_nu) shear = ShearModulus(E, nu);
            if (has_E && has_K) shear = ShearModulus(E, K);
            if (has_E && has_first) shear = ShearModulus(E, first);
            if (has_nu && has_K) shear = ShearModulus(nu, K);
            if (has_nu && has_first) shear = ShearModulus(nu, first);
            if (has_K && has_first) shear = ShearModulus(K, first);
        }
        if (!has_first) {
            if (has_E && has_nu) first = LameFirstParameter(E, nu);
            if (has_E && has_K) first = LameFirstParameter(E, K);
            if (has_E && has_shear) first = LameFirstParameter(E, shear);
            if (has_nu && has_K) first = LameFirstParameter(nu, K);
            if (has_nu && has_shear) first = LameFirstParameter(nu, shear);
            if (has_K && has_shear) first = LameFirstParameter(K, shear);
        }

        // A Poisson's ratio of [0, 0.5).
        if (!(shear.value > 0) || !(first.value >= 0) || !std::isfinite(shear.value) || !std::isfinite(first.value)) {
            SFEM_ERROR("material: the elastic moduli give mu = %g and lambda = %g; young_modulus > 0 and 0 <= poisson_ratio < 0.5\n",
                       (double)shear.value,
                       (double)first.value);
        }
        mu     = shear.value;
        lambda = first.value;
        return true;
    }
#endif  // SFEM_ENABLE_RYAML
}  // namespace sfem
