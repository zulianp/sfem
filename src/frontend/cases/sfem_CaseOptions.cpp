#include "sfem_CaseOptions.hpp"

#ifdef SFEM_ENABLE_RYAML

#include <cstdio>
#include <string>

#include "sfem_CaseRead.hpp"
#include "sfem_log.hpp"
#include "smesh_communicator.hpp"

namespace sfem {

    using namespace case_read;

    int read_log_levels(const ryml::ConstNodeRef &root) {
        const auto node = child(root, "log");
        if (!node.readable()) return SFEM_SUCCESS;
        if (has(node, "level")) {
            const auto name  = read_string(node, "level", "normal");
            const int  level = log_level_from_name(name.c_str());
            if (level < 0) {
                fprintf(stderr, "unknown log.level \"%s\" (quiet, normal, verbose, debug)\n", name.c_str());
                return SFEM_FAILURE;
            }
            set_log_levels(level);
        }
        for (int c = 0; c < LOG_COMPONENTS; c++) {
            const char *key = log_component_name(c);
            if (!has(node, key)) continue;
            const auto name  = read_string(node, key, "normal");
            const int  level = log_level_from_name(name.c_str());
            if (level < 0) {
                fprintf(stderr, "unknown log.%s \"%s\" (quiet, normal, verbose, debug)\n", key, name.c_str());
                return SFEM_FAILURE;
            }
            set_log_level(c, level);
        }
        return SFEM_SUCCESS;
    }

    int read_execution_space(const ryml::ConstNodeRef &root, const std::shared_ptr<Communicator> &comm, ExecutionSpace &es) {
        const auto name = read_string(root, "execution_space", "host");
        if (name == "host") {
            es = EXECUTION_SPACE_HOST;
        } else if (name == "device") {
#ifdef SFEM_ENABLE_CUDA
            es = EXECUTION_SPACE_DEVICE;
#else
            fprintf(stderr, "execution_space device needs a CUDA build\n");
            return SFEM_FAILURE;
#endif
        } else {
            fprintf(stderr, "unknown execution_space \"%s\" (host, device)\n", name.c_str());
            return SFEM_FAILURE;
        }

        // NCCL within a node (smesh::DeviceCommunicator), its set-up beside the rest of this one.
        if (read<bool>(root, "nccl", false)) {
            if (es != EXECUTION_SPACE_DEVICE) {
                fprintf(stderr, "nccl needs execution_space device\n");
                return SFEM_FAILURE;
            }
#ifdef SMESH_ENABLE_NCCL
            if (comm->size() > 1) comm->enable_device();
#else
            fprintf(stderr, "nccl needs a build with NCCL (SFEM_ENABLE_NCCL, NCCL_HOME)\n");
            return SFEM_FAILURE;
#endif
        }
        return SFEM_SUCCESS;
    }

    void read_linear_solver_options(const ryml::ConstNodeRef &ln, LinearSolverOptions &options) {
        options.type           = read_string(ln, "type", options.type);
        options.format         = read_string(ln, "format", options.format);
        options.preconditioner = read_string(ln, "preconditioner", options.preconditioner);
        options.atol           = read<real_t>(ln, "atol", options.atol);
        options.max_it         = read<int>(ln, "max_it", options.max_it);
        options.storage_bytes  = read<int>(ln, "storage_bytes", options.storage_bytes);
        options.error_probe    = read<bool>(ln, "error_probe", options.error_probe);
        // Its levels; its tolerances are the solver's.
        {
            const auto mg                     = child(ln, "multigrid");
            options.multigrid.smoother        = read_string(mg, "smoother", options.multigrid.smoother);
            options.multigrid.smoothing_steps = read<int>(mg, "smoothing_steps", options.multigrid.smoothing_steps);
            options.multigrid.coarse_format   = read_string(mg, "coarse_format", options.multigrid.coarse_format);
            const auto cycle                  = read_string(mg, "cycle", options.multigrid.cycle == 2 ? "W" : "V");
            options.multigrid.cycle           = cycle == "V" ? 1 : cycle == "W" ? 2 : 0;
            // A case can hold them for the runs that select multigrid.
            if (mg.readable() && options.type != "multigrid" && options.preconditioner != "multigrid" &&
                log_enabled(LOG_SETUP, LOG_NORMAL) && Communicator::world()->rank() == 0) {
                log_printf(LOG_SETUP,
                           LOG_NORMAL,
                           LOG_SUMMARY,
                           "solver.linear.multigrid is not used: neither type nor preconditioner is multigrid");
            }
        }
        {
            const auto amg            = child(ln, "amg");
            const auto space          = read_string(amg, "coarse_space", "smoothed_modes");
            options.amg.coarse_space  = space == "affine" ? AMGCoarseSpace::AFFINE : AMGCoarseSpace::SMOOTHED_MODES;
            options.amg.group_nodes   = read<int>(amg, "group_nodes", options.amg.group_nodes);
            options.amg.group_groups  = read<int>(amg, "group_groups", options.amg.group_groups);
            options.amg.coarsest_dofs = read<int>(amg, "coarsest_dofs", int(options.amg.coarsest_dofs));
            if (space != "affine" && space != "smoothed_modes") {
                SFEM_ERROR("solver.linear.amg.coarse_space: %s is neither smoothed_modes nor affine\n", space.c_str());
            }
            if (options.amg.group_nodes < AMGOptions::LEAST_GROUP_NODES || options.amg.group_groups < 0 ||
                options.amg.group_groups == 1 || options.amg.coarsest_dofs < 0) {
                SFEM_ERROR(
                        "solver.linear.amg: needs group_nodes >= %d, group_groups >= 2 and coarsest_dofs >= 1, or 0 for the last "
                        "two\n",
                        AMGOptions::LEAST_GROUP_NODES);
            }
        }
        if (has(ln, "inexact")) options.inexact = inexact_options_from_yaml(ln["inexact"]);
        // Format SELL's values (SELLTangent): the bsr store's encodings.
        {
            const InexactOptions sell = InexactOptions::from_strings("bsr",
                                                                     read_string(child(ln, "sell"), "encoding", "f32"),
                                                                     "auto",
                                                                     "auto",
                                                                     "sell",
                                                                     read_string(child(ln, "sell"), "inertia", "auto"));
            options.sell_encoding     = sell.encoding;
            options.sell_inertia      = sell.inertia;
        }
    }

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
