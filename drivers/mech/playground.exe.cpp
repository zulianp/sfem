// The elasticity playground: one YAML case, any regime.
//
//   playground case.yaml [--set key.path=value]... [--dry-run]
//
// The case format is documented in frontend/mech/sfem_ElasticityCase.hpp. --set overrides a key
// of the case, --dry-run prints the case as resolved and stops.

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_ElasticityCase.hpp"
#include "sfem_Playground.hpp"

int main(int argc, char *argv[]) {
    auto ctx = sfem::initialize(argc, argv);

    std::string              path;
    std::vector<std::string> overrides;
    bool                     dry_run = false;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--set") && i + 1 < argc) {
            overrides.push_back(argv[++i]);
        } else if (!strcmp(argv[i], "--dry-run")) {
            dry_run = true;
        } else if (path.empty()) {
            path = argv[i];
        } else {
            fprintf(stderr, "usage: %s case.yaml [--set key.path=value]... [--dry-run]\n", argv[0]);
            return SFEM_FAILURE;
        }
    }
    if (path.empty()) {
        fprintf(stderr, "usage: %s case.yaml [--set key.path=value]... [--dry-run]\n", argv[0]);
        return SFEM_FAILURE;
    }

    auto config = sfem::ElasticityCase::read(path, overrides);
    if (!config) return SFEM_FAILURE;
    if (dry_run) {
        printf("%s", config->emit().c_str());
        return SFEM_SUCCESS;
    }

    // A failure is this rank's: under MPI the whole job stops with it, for a rank that returned
    // alone would wait in MPI_Finalize while its peers wait for it in a collective.
    auto       comm       = ctx->communicator();
    auto       playground = sfem::Playground::create(comm, *config);
    const int  status     = playground ? playground->run() : SFEM_FAILURE;
    if (status != SFEM_SUCCESS && comm->size() > 1) {
        SFEM_ERROR("playground: rank %d %s\n", comm->rank(), playground ? "failed to run the case" : "failed to set up the case");
    }
    return status;
}
