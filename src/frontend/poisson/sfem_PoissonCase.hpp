#ifndef SFEM_POISSON_CASE_HPP
#define SFEM_POISSON_CASE_HPP

#include "sfem_CaseFile.hpp"

#ifdef SFEM_ENABLE_RYAML

namespace sfem {

    /// A Poisson problem, -div(kappa grad u) = s with u or its flux kappa du/dn prescribed on the
    /// boundary, as one YAML document. `mesh`, the conditions, `solver.linear`, `output.path`, `log`
    /// and `execution_space` are those of an ElasticityCase (docs/playground/case-reference.md).
    ///
    /// ```yaml
    /// execution_space: host                  # host | device
    /// mesh:
    ///   box: {type: HEX8, checkerboard: true, n: [20, 20, 20], min: [0, 0, 0], max: [1, 1, 1]}
    ///   refine: 4                            # semi-structured: what preconditioner multigrid needs
    ///   sidesets:
    ///     - {name: bottom, plane: {axis: z, at: min}}
    ///     - {name: top, plane: {axis: z, at: max}}
    /// material:                              # an operator of a scalar field and its parameters; with
    ///   type: GeneratedLaplace               # blocks, every block of the mesh is listed
    ///   kappa: 1
    ///   blocks: [{name: white}, {name: black, kappa: 10}]
    /// loads:
    ///   source: {value: 1, blocks: [{name: white, value: 0}]}    # s, constant in each block
    ///   neumann:                             # the flux into the domain; or {file: neumann.yaml}
    ///     - {type: sideset, format: name, name: top, value: 1, component: 0}
    /// dirichlet_conditions:                  # or {file: dirichlet.yaml}
    ///   - {type: sideset, format: name, name: bottom, value: 0, component: 0}
    /// solver:
    ///   linear: {type: cg, format: MF, preconditioner: auto, rtol: 1e-8, max_it: 10000}
    /// output: {path: output_poisson}         # none without a path
    /// ```
    class PoissonCase final : public CaseFile {
    public:
        /// Reads the file, applies `overrides`, checks the keys. Null on a failure, with the reason
        /// on stderr.
        static std::unique_ptr<PoissonCase> read(const std::shared_ptr<smesh::Communicator> &comm,
                                                 const std::string                          &path,
                                                 const std::vector<std::string>             &overrides = {});

        /// The same for a document in memory; its relative paths are read against `base_dir`.
        static std::unique_ptr<PoissonCase> parse(const std::string              &yaml,
                                                  const std::string              &base_dir  = "",
                                                  const std::vector<std::string> &overrides = {});

    private:
        PoissonCase() = default;
    };

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
#endif  // SFEM_POISSON_CASE_HPP
