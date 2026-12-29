#include "sfem_PoissonCase.hpp"

#ifdef SFEM_ENABLE_RYAML

namespace sfem {

    namespace {
        const char *const SCHEMA[] = {
                "execution_space",
                "nccl",
                "mesh.path",
                "mesh.blocks",
                "mesh.box.type",
                "mesh.box.checkerboard",
                "mesh.box.n",
                "mesh.box.min",
                "mesh.box.max",
                "mesh.reorder",
                "mesh.promote_to_p2",
                "mesh.semistructured_level",
                "mesh.basis",
                "mesh.packed",
                "mesh.renumber",
                "mesh.sidesets[].name",
                "mesh.sidesets[].plane.axis",
                "mesh.sidesets[].plane.at",
                "mesh.sidesets[].plane.tol",
                "mesh.sidesets[].plane.block",
                "mesh.sidesets[].plane.center",
                "mesh.sidesets[].plane.radius",
                "mesh.sidesets[].file",
                "material.type",
                "material.kappa",
                "material.assume_affine",
                "material.objective_assume_affine",
                "material.gradient_assume_affine",
                "material.hessian_action_assume_affine",
                "material.apply_assume_affine",
                "material.blocks[].name",
                "material.blocks[].kappa",
                "loads.source.value",
                "loads.source.blocks[].name",
                "loads.source.blocks[].value",
                "loads.neumann.*",
                "dirichlet_conditions.*",
                "solver.linear.type",
                "solver.linear.format",
                "solver.linear.preconditioner",
                "solver.linear.multigrid.smoother",
                "solver.linear.multigrid.smoothing_steps",
                "solver.linear.multigrid.cycle",
                "solver.linear.multigrid.coarse_format",
                "solver.linear.amg.coarse_space",
                "solver.linear.amg.group_nodes",
                "solver.linear.amg.group_groups",
                "solver.linear.amg.coarsest_dofs",
                "solver.linear.rtol",
                "solver.linear.atol",
                "solver.linear.max_it",
                "solver.linear.storage_bytes",
                "solver.linear.error_probe",
                "solver.linear.inexact.store",
                "solver.linear.inexact.encoding",
                "solver.linear.inexact.fold",
                "solver.linear.inexact.traversal",
                "solver.linear.inexact.layout",
                "solver.linear.inexact.inertia",
                "solver.linear.sell.encoding",
                "solver.linear.sell.inertia",
                "output.path",
                "log.level",
                "log.setup",
                "log.solid",
        };

        const CaseSchema POISSON{"PoissonCase", SCHEMA, sizeof(SCHEMA) / sizeof(SCHEMA[0])};
    }  // namespace

    std::unique_ptr<PoissonCase> PoissonCase::read(const std::shared_ptr<smesh::Communicator> &comm,
                                                   const std::string                          &path,
                                                   const std::vector<std::string>             &overrides) {
        std::unique_ptr<PoissonCase> ret(new PoissonCase());
        return ret->CaseFile::read(comm, path, overrides, POISSON) == SFEM_SUCCESS ? std::move(ret) : nullptr;
    }

    std::unique_ptr<PoissonCase> PoissonCase::parse(const std::string              &yaml,
                                                    const std::string              &base_dir,
                                                    const std::vector<std::string> &overrides) {
        std::unique_ptr<PoissonCase> ret(new PoissonCase());
        return ret->CaseFile::parse(yaml, base_dir, overrides, POISSON) == SFEM_SUCCESS ? std::move(ret) : nullptr;
    }

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
