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

    // Read on rank 0 and sent to every rank: a case that cannot be read fails on all.
    auto comm   = ctx->communicator();
    auto config = sfem::ElasticityCase::read(comm, path, overrides);
    if (!config) return SFEM_FAILURE;
    if (dry_run) {
        if (comm->rank() == 0) printf("%s", config->emit().c_str());
        return SFEM_SUCCESS;
    }

    // The run's outcome is agreed over the ranks (a case that stops on its cut-backs or diverges
    // stops on all). The playground is released first, so its output is complete and its writer
    // joined. A failure the ranks do not share stops the whole job: a rank that returned alone
    // would wait in MPI_Finalize while its peers wait for it in a collective.
    int  status = SFEM_FAILURE;
    bool set_up = false;
    {
        auto playground = sfem::Playground::create(comm, *config);
        set_up          = playground != nullptr;
        if (set_up) status = playground->run();
    }
    if (comm->size() > 1) {
        const int failed = status != SFEM_SUCCESS;
        const int any    = comm->max(failed);
        const int all    = 1 - comm->max(1 - failed);
        if (any != all) {
            if (failed) SFEM_ERROR("playground: rank %d %s alone\n", comm->rank(), set_up ? "failed to run the case" : "failed to set up the case");
            SFEM_ERROR("playground: rank %d succeeded where another rank failed\n", comm->rank());
        }
    }
    return status;
}
