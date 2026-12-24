// The elasticity playground: one YAML case, any regime.
//
//   playground case.yaml [--set key.path=value]... [--dry-run]
//
// The case format is documented in frontend/mech/sfem_ElasticityCase.hpp. --set overrides a key
// of the case, --dry-run prints the case as resolved and stops.

#include "sfem_API.hpp"
#include "sfem_CaseMain.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Playground.hpp"

int main(int argc, char *argv[]) {
    auto ctx = sfem::initialize(argc, argv);
    return sfem::run_case<sfem::Playground, sfem::ElasticityCase>("playground", ctx->communicator(), argc, argv);
}
