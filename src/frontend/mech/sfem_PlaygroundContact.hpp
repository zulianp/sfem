#ifndef SFEM_PLAYGROUND_CONTACT_HPP
#define SFEM_PLAYGROUND_CONTACT_HPP

// The Playground's contact (the case's `contact` section): each backend is one build function,
// self-contained, in its own file, that checks what it supports, reads its keys and hands the
// Playground what it plugs in. The Playground picks the backend by `contact.backend`; it knows no
// backend type. A combination a backend does not support (regime, scheme, ranks, mesh) is refused
// there, naming the key.
//
//   contact:
//     backend: node_sdf             # node_sdf (default), ssmgc or al_self (self-contact)
//     nodes: skin                   # the body's contact surface: skin, or a named sideset
//     obstacle:                     # the rigid obstacle
//       direction: z                #   the axis its normal is closest to
//       shape: {type: plane, ...}   #   or sdf: {file: ...} (node_sdf: a list, their union)
//     node_sdf: {...}               # the keys of the chosen backend only
//     ssmgc: {...}
//
// al_self (self-contact by the augmented Lagrangian) hands a nonlinear solver of its own and no
// step. A later backend (the frictional MPGP step with the De Saxce cone) returns the same struct:
// a step solving the linearised constraint set B u <= g in its contact frames (al_self's pairs,
// ALLinearised, are that set).


#include "sfem_ElasticityCase.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearizedStep.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_NewtonSolver.hpp"
#include "sfem_NonlinearSolver.hpp"
#include "sfem_Observers.hpp"
#include "sfem_SidesetLookup.hpp"
#include "sfem_Stepper.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_UnconstrainedStep.hpp"

#include "smesh_grid.hpp"
#include "smesh_path.hpp"

#include <algorithm>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifdef SFEM_ENABLE_RYAML

namespace sfem {

    /// The body's bounding box (over the ranks).
    struct BodyBox {
        real_t lo[3]{0, 0, 0};
        real_t hi[3]{0, 0, 0};
        real_t extent() const { return std::max({hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]}); }
    };

    /// What the Playground has built when it builds the contact: the case, the body, the regime's
    /// time scheme (null in a steady or quasi-static regime) and the solver's options.
    struct ContactBuild {
        const ElasticityCase       &config;
        ryml::ConstNodeRef          node;  ///< contact
        std::string                 regime;
        std::shared_ptr<Function>   f;
        ExecutionSpace              es;
        const SidesetLookup        &lookup;
        bool                        packed_renumbered;  ///< sidesets name the file's numbering, not this mesh's
        std::shared_ptr<TimeScheme> scheme;
        bool                        consistent_mass;
        BodyBox                     box;
        const NewtonOptions        &newton;
        const LinearSolverOptions  &linear;
    };

    using FieldFill = std::function<int(const StepRecord &, real_t *const)>;

    /// What a backend hands the Playground. Empty members are not plugged in.
    struct ContactSetup {
        std::shared_ptr<TimeScheme>       scheme;  ///< the scheme to step with: the build's, or one wrapping it
        std::shared_ptr<LinearizedStep>   step;    ///< Newton's step
        std::shared_ptr<NonlinearSolver>  solver;  ///< an outer loop around Newton (none: Newton itself)
        std::vector<std::pair<std::string, FieldFill>> fields;  ///< output.fields it offers (gap, contact_force)
        std::function<std::shared_ptr<Probe>()> probe;  ///< makes the history's `contact` probe, when asked for
        std::function<void(MemoryLedger &)> account;  ///< the backend's own buffers, for the memory probe
        /// The obstacle into output.path (rank 0 writes; a failure is reported, not returned).
        std::function<void(const smesh::Path &)> write_geometry;
        /// At the start of a run that is not a restart, with the initial solution.
        std::function<int(const real_t *const)> start;
        /// At each step's time, before it is solved.
        std::vector<std::function<int(const real_t)>> time_dependent;
    };

    /// The backend `contact.backend` names, built into setup; checks that no other backend's keys
    /// are given.
    int build_contact(const ContactBuild &build, ContactSetup *setup);

    /// The backends (sfem_Contact<Backend>.cpp).
    int build_contact_node_sdf(const ContactBuild &build, ContactSetup *setup);
    int build_contact_ssmgc(const ContactBuild &build, ContactSetup *setup);
    /// Self-contact of the body's skin by the augmented Lagrangian (sfem_ContactALSelf.cpp): its own
    /// nonlinear solver, no step.
    int build_contact_al_self(const ContactBuild &build, ContactSetup *setup);

    /// contact.obstacle, the rigid obstacle: the axis of its normal, its signed-distance grids
    /// (each rank's part; node_sdf takes a list, their union) and the whole of the first on one
    /// rank, for the output.
    struct RigidObstacle {
        int                                                    direction{2};
        std::vector<std::shared_ptr<smesh::Grid<geom_t>>>      sdfs;
        std::function<std::shared_ptr<smesh::Grid<geom_t>>()> whole;
        /// Rank 0 writes the first grid to <path>/sdf (contour sdf.xdmf at 0).
        void write(const std::shared_ptr<Communicator> &comm, const smesh::Path &path) const;
    };
    int read_rigid_obstacle(const ContactBuild &build, const bool several_grids, RigidObstacle *obstacle);

}  // namespace sfem

#endif  // SFEM_ENABLE_RYAML
#endif  // SFEM_PLAYGROUND_CONTACT_HPP
