#ifndef SFEM_PLAYGROUND_HPP
#define SFEM_PLAYGROUND_HPP

#include <memory>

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

        /// Every step of the case. SFEM_FAILURE when a step could not be solved.
        /// On more than one rank SFEM_FAILURE is every rank's (cut-backs, the observers); a failure
        /// one rank alone meets stops the job.
        int run();

        /// The state a run carries between steps, after a committed step at time `t` (step
        /// `step`), into the folder `dir` (created): the solution, the time scheme's state, the
        /// material's history. A case with `restart: <dir>` starts from it at `t` and runs on to
        /// its t_end (the observers write afresh where the case says).
        int write_state(const std::string &dir, const real_t t, const int step) const;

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
