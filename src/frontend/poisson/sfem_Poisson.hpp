#ifndef SFEM_POISSON_HPP
#define SFEM_POISSON_HPP

#include <memory>

#include "sfem_ForwardDeclarations.hpp"
#include "sfem_PoissonCase.hpp"
#include "sfem_aliases.hpp"

#ifdef SFEM_ENABLE_RYAML

namespace sfem {

    class Function;

    /// The Poisson problem of a case, solved by one linear solve (UnconstrainedStep).
    class Poisson {
    public:
        /// Null on a failure, with the reason on stderr. Under MPI a failure past the case's own
        /// settings may be this rank's alone, and ends the job.
        static std::unique_ptr<Poisson> create(const std::shared_ptr<Communicator> &comm, const PoissonCase &config);
        ~Poisson();

        /// Solves, reports the size, the iterations, the residual and the times, and writes the
        /// output. SFEM_FAILURE where the solver did not reach its tolerance (the output is written).
        int run();

        std::shared_ptr<Function> function() const;
        std::shared_ptr<Op>       material() const;  ///< the operator of the case's material
        SharedBuffer<real_t>      solution() const;  ///< in the case's execution space
        int                       iterations() const;
        real_t                    relative_residual() const;  ///< ||r(u)|| / ||r(u_0)||, r of the free dofs

    private:
        Poisson();
        static std::unique_ptr<Poisson> build(const std::shared_ptr<Communicator> &comm,
                                              const PoissonCase                   &config,
                                              bool                                &past_settings);

        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
#endif  // SFEM_POISSON_HPP
