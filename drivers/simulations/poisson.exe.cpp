// The Poisson problem -div(kappa grad u) = s of a YAML case.
//
//   poisson case.yaml [--set key.path=value]... [--dry-run]
//
// The case format is documented in frontend/poisson/sfem_PoissonCase.hpp, and cases are in
// workflows/poisson. --set overrides a key of the case, --dry-run prints the case as resolved and
// stops.

#include "sfem_API.hpp"
#include "sfem_CaseMain.hpp"
#include "sfem_Poisson.hpp"
#include "sfem_PoissonCase.hpp"

int main(int argc, char *argv[]) {
    auto ctx = sfem::initialize(argc, argv);
    return sfem::run_case<sfem::Poisson, sfem::PoissonCase>("poisson", ctx->communicator(), argc, argv);
}
