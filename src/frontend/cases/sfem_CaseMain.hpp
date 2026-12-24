#ifndef SFEM_CASE_MAIN_HPP
#define SFEM_CASE_MAIN_HPP

#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "sfem_base.hpp"
#include "smesh_communicator.hpp"

namespace sfem {

    /// The main function of a driver that solves the problem a case describes:
    ///
    ///   <driver> case.yaml [--set key.path=value]... [--dry-run]
    ///
    /// --set overrides a key of the case, --dry-run prints the case as resolved and stops. `Case` is
    /// a CaseFile with a static `read`, `Problem` has a static `create` from one and a `run`.
    template <typename Problem, typename Case>
    int run_case(const char *const name, const std::shared_ptr<smesh::Communicator> &comm, const int argc, char *argv[]) {
        std::string              path;
        std::vector<std::string> overrides;
        bool                     dry_run = false;
        bool                     usage   = false;
        for (int i = 1; i < argc; ++i) {
            if (!strcmp(argv[i], "--set") && i + 1 < argc) {
                overrides.push_back(argv[++i]);
            } else if (!strcmp(argv[i], "--dry-run")) {
                dry_run = true;
            } else if (path.empty()) {
                path = argv[i];
            } else {
                usage = true;
            }
        }
        if (usage || path.empty()) {
            fprintf(stderr, "usage: %s case.yaml [--set key.path=value]... [--dry-run]\n", argv[0]);
            return SFEM_FAILURE;
        }

        // Read on rank 0 and sent to every rank: a case that cannot be read fails on all.
        auto config = Case::read(comm, path, overrides);
        if (!config) return SFEM_FAILURE;
        if (dry_run) {
            if (comm->rank() == 0) printf("%s", config->emit().c_str());
            return SFEM_SUCCESS;
        }

        // The run's outcome is agreed over the ranks (a case that stops on its cut-backs or diverges
        // stops on all). The problem is released first, so its output is complete and its writer
        // joined. A failure the ranks do not share stops the whole job: a rank that returned alone
        // would wait in MPI_Finalize while its peers wait for it in a collective.
        int  status = SFEM_FAILURE;
        bool set_up = false;
        {
            auto problem = Problem::create(comm, *config);
            set_up       = problem != nullptr;
            if (set_up) status = problem->run();
        }
        if (comm->size() > 1) {
            const int failed = status != SFEM_SUCCESS;
            const int any    = comm->max(failed);
            const int all    = 1 - comm->max(1 - failed);
            if (any != all) {
                if (failed)
                    SFEM_ERROR("%s: rank %d %s alone\n",
                               name,
                               comm->rank(),
                               set_up ? "failed to run the case" : "failed to set up the case");
                SFEM_ERROR("%s: rank %d succeeded where another rank failed\n", name, comm->rank());
            }
        }
        return status;
    }

}  // namespace sfem

#endif  // SFEM_CASE_MAIN_HPP
