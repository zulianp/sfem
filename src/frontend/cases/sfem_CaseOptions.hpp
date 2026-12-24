#ifndef SFEM_CASE_OPTIONS_HPP
#define SFEM_CASE_OPTIONS_HPP

#include <memory>

#include "sfem_UnconstrainedStep.hpp"
#include "sfem_aliases.hpp"

#ifdef SFEM_ENABLE_RYAML
#include <ryml.hpp>

namespace sfem {

    /// The case's `log` block: `level` for every component, then each component's own
    /// (sfem_log.hpp): `log: {level: normal, solid: verbose, contact: debug}`.
    int read_log_levels(const ryml::ConstNodeRef &root);

    /// The case's `execution_space` (host, device) and `nccl`: where the run works, and whether it
    /// exchanges by NCCL within a node (smesh::DeviceCommunicator, its set-up beside the rest).
    int read_execution_space(const ryml::ConstNodeRef &root, const std::shared_ptr<Communicator> &comm, ExecutionSpace &es);

    /// The keys of a case's linear solver (docs/playground/case-reference.md, solver.linear) that
    /// the node has, into `options`; rtol is the caller's, whose default depends on the problem.
    void read_linear_solver_options(const ryml::ConstNodeRef &node, LinearSolverOptions &options);

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
#endif  // SFEM_CASE_OPTIONS_HPP
