#ifndef SFEM_PLAYGROUND_HPP
#define SFEM_PLAYGROUND_HPP

#include <memory>

#include "smesh_path.hpp"

#include "sfem_ElasticityCase.hpp"
#include "sfem_NewtonSolver.hpp"
#include "sfem_Stepper.hpp"
#include "sfem_aliases.hpp"

#ifdef SFEM_ENABLE_RYAML

namespace sfem {

    class Function;
    class Op;

    /// An elasticity problem assembled from an `ElasticityCase`: the mesh and its named sidesets,
    /// the material and its loads, the boundary conditions, the time scheme the material holds,
    /// Newton with its linearised step, the stepper and its observers. The steady, quasi-static
    /// and dynamic regimes are the same objects with or without a scheme and with one step or
    /// many.
    class Playground {
    public:
        /// Null, with the reason on stderr, when the case cannot be assembled.
        /// On more than one rank a rank that cannot assemble it past its settings (from the mesh
        /// on) stops the job instead.
        static std::unique_ptr<Playground> create(const std::shared_ptr<Communicator> &comm, const ElasticityCase &config);
        ~Playground();

        /// Every step of the case. SFEM_FAILURE when a step could not be solved, and
        /// SFEM_STOPPED_FOR_RESTART when output.checkpoint.wall_limit or SIGTERM stopped it after
        /// a checkpoint. On more than one rank the status is every rank's (cut-backs, the
        /// observers); a failure one rank alone meets stops the job.
        int run();

        /// A checkpoint of the state the run is in (before `run`, or after it), written now into the
        /// folder `dir`: the solution, the time scheme's state, the material's history, the
        /// stepper's position and the observers' (sfem_Checkpoint.hpp). A case with
        /// `restart: <dir>` goes on from it to its t_end. Collective.
        int write_checkpoint(const smesh::Path &dir) const;

        std::shared_ptr<Function>   function() const;
        std::shared_ptr<Op>         material() const;
        std::shared_ptr<TimeScheme> scheme() const;
        NewtonSolver               &newton();
        Stepper                    &stepper();
        /// The state: the initial one before `run`, the last solution after it.
        SharedBuffer<real_t>        solution() const;

    private:
        Playground();
        // create on this rank alone: null where it stops; `past_settings` once it builds the mesh.
        static std::unique_ptr<Playground> build(const std::shared_ptr<Communicator> &comm,
                                                 const ElasticityCase                &config,
                                                 bool                                &past_settings);

        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
#endif  // SFEM_PLAYGROUND_HPP
