#ifndef SFEM_FUNCTION_HPP
#define SFEM_FUNCTION_HPP

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "sfem_base.hpp"
#include "sfem_defs.hpp"
#include "sfem_InexactOptions.hpp"

#include "sfem_mask.hpp"

#include "sfem_Operator.hpp"
#include "sfem_aliases.hpp"

#include "sfem_DirichletConditions.hpp"
#include "sfem_ForwardDeclarations.hpp"
#include "sfem_FunctionSpace.hpp"
#include "sfem_NeumannConditions.hpp"
#include "smesh_glob.hpp"
#include "smesh_mesh.hpp"
#include "smesh_output.hpp"

// Operator includes
#include "sfem_Op.hpp"
#include "sfem_OpFactory.hpp"

#include "sfem_Constraint.hpp"

namespace sfem {
    namespace inexact {
        struct DiagonalExtra;
        struct ElementTangents;
    }
    class MemoryLedger;

    // using Output = smesh::Output;
    class Output {
    public:
        Output(const std::shared_ptr<FunctionSpace> &space);
        ~Output();
        void set_output_dir(const smesh::Path &path);
        int  write(const char *name, const real_t *const x);
        /// The fields of one time, and their components, share a number; it goes up with a new time,
        /// or with a field that this time has already.
        int  write_time_step(const char *name, const real_t t, const real_t *const x);
        /// Every component of every field written at one step shares the step's index.
        int  write_step(const char *name, const size_t step, const real_t *const x);
        void enable_AoS_to_SoA(const bool val);
        void clear();

        void log_time(const real_t t);

        /// time.txt kept to its first `entries` times and appended to from there: a run restarted

        /// from a checkpoint goes on after the exports the run that wrote it made.

        int  continue_time_log(const size_t entries);

    private:
        int write_numbered(const char *name, const real_t *const x, const size_t index);
        int write_field(const char *name, const real_t *const x, const std::string &suffix);

        class Impl;
        std::unique_ptr<Impl> impl_;
    };

    class Function final {
    public:
        Function(const std::shared_ptr<FunctionSpace> &space);
        ~Function();

        std::shared_ptr<Function> derefine(const bool dirichlet_as_zero);
        std::shared_ptr<Function> derefine(const std::shared_ptr<FunctionSpace> &space, const bool dirichlet_as_zero);

        inline static std::shared_ptr<Function> create(const std::shared_ptr<FunctionSpace> &space) {
            return std::make_shared<Function>(space);
        }

        std::shared_ptr<FunctionSpace> space();

        std::shared_ptr<Function> lor();
        std::shared_ptr<Function> lor(const std::shared_ptr<FunctionSpace> &space);

        void remove_operator(const std::shared_ptr<Op> &op);
        void add_operator(const std::shared_ptr<Op> &op);
        void add_constraint(const std::shared_ptr<Constraint> &c);
        void remove_constraint(const std::shared_ptr<Constraint> &c);
        bool has_constraint(const std::shared_ptr<Constraint> &c) const;
        const std::vector<std::shared_ptr<Constraint>> &constraints() const;
        void clear_constraints();
        void add_dirichlet_conditions(const std::shared_ptr<DirichletConditions> &c);

        std::shared_ptr<CRSGraph> crs_graph() const;

        int hessian_crs(const real_t *const x, const count_t *const rowptr, const idx_t *const colidx, real_t *const values);

        int hessian_bsr(const real_t *const x, const count_t *const rowptr, const idx_t *const colidx, real_t *const values);

        /// hessian_bsr into values of `values_type` (sfem_TangentValues.hpp). `stored`: x is the state of the last
        /// inexact_update, whose blocks are taken where an operator has them (Op::inexact_bsr).
        int hessian_bsr(const real_t *const        x,
                        const count_t *const       rowptr,
                        const idx_t *const         colidx,
                        const smesh::PrimitiveType values_type,
                        void *const                values,
                        const bool                 stored = false);

        int hessian_dia(const real_t *const x, const int *const diag_offsets, const ptrdiff_t ndiag, real_t *const values);

        int hessian_crs_sym(const real_t *const  x,
                            const count_t *const rowptr,
                            const idx_t *const   colidx,
                            real_t *const        diag_values,
                            real_t *const        off_diag_values);

        int hessian_diag(const real_t *const x, real_t *const values);

        int hessian_block_diag_sym(const real_t *const x, real_t *const values);
        /// Whether every operator with a tangent assembles them (Op::hessian_block_diag_sym_supported).
        bool hessian_block_diag_sym_supported() const;

        /// The elements' tangents of every operator with one, added up (Op::element_tangents).
        int  element_tangents(const real_t *const x, const inexact::ElementTangents &out);
        bool element_tangents_supported() const;

        int update(const real_t *const x);

        /**
         * @brief Whether any operator here can have its tangent stored and reapplied
         *
         * Any, not all. A function is a sum of operators and the split is worth
         * taking wherever it is offered: an operator that does not support it
         * keeps its exact apply, which is the same operator either way.
         */
        bool inexact_supported() const;

        /// Whether every stored tangent has the major symmetry.
        bool tangent_is_symmetric() const;

        /// The bytes of every operator's stored tangent (Op::inexact_bytes), where they run.
        std::size_t inexact_bytes() const;
        /// Extra diagonal blocks inexact_apply adds in the stored tangent's own pass, overwriting
        /// `out` when `overwrite` (Op::set_inexact_extra); null removes them. False, and nothing
        /// set, unless one operator with a store that takes them makes the whole product.
        bool set_inexact_extra(const inexact::DiagonalExtra *const extra, const bool overwrite);

        /// What it keeps between steps beside its operators' states: the mesh, the space's graphs,
        /// the operators' cached geometry.
        void account(MemoryLedger &ledger) const;

        /// The stored tangent's format, for every operator that stores one.
        void set_inexact_options(const InexactOptions &options);

        /// Whether every operator's assembled tangent can be projected to positive semidefinite.
        bool tangent_projection_supported() const;

        /// The assembled tangents that follow projected (Op::set_tangent_projection), or not.
        void set_tangent_projection(const bool on);

        /// Whether every operator whose tangent reads the state stores it (format INEXACT): the
        /// stored tangents are then projected where the assembled ones are.
        bool inexact_stores_every_tangent() const;

        /// The diagonal of the operator `inexact_apply` applies: the stored ones, and the exact
        /// diagonal of the operators that store nothing; the constrained rows are 1.
        int inexact_diag(const real_t *const x, real_t *const values);

        /**
         * @brief Assemble the stored tangent of every operator that has one
         *
         * Explicit, like the per-operator call it forwards to: the tangent stays
         * valid until the next call, so a Newton step assembles once here and
         * then applies for every Krylov iteration. Nothing invalidates it
         * implicitly.
         */
        int inexact_update(const real_t *const x);

        /**
         * @brief Apply the stored tangent, exactly where an operator has none
         *
         * Takes no state. An operator without a stored tangent is applied
         * exactly, at the state the last `inexact_update` took a copy of.
         */
        int inexact_apply(const real_t *const h, real_t *const out);
        int gradient(const real_t *const x, real_t *const out, const ElementScope scope = ElementScope::ALL);
        /// Whether a CUDA graph can record `gradient` (Op::gradient_recordable), all of it on the default device stream.
        bool gradient_recordable() const;
        int apply(const real_t *const x,
                  const real_t *const h,
                  real_t *const       out,
                  const ElementScope  scope = ElementScope::ALL);

        /// Whether `apply` and `inexact_apply` run on the threads of a region their caller
        /// opened (sfem_TeamOperator.hpp): every operator and constraint has a team form.
        /// The team's rows are the space's dofs.
        bool team_supported() const;
        bool team_inexact_supported() const;
        /// Outside any region, before its team products.
        int team_prepare();
        /// apply and inexact_apply by every thread of the caller's region, each with its Team;
        /// on return the calling thread's rows are complete. A scope other than ALL takes the
        /// operators' share of those elements and leaves the constraints to
        /// team_copy_constrained_dofs, once both halves are in.
        int team_apply(const Team         &team,
                       const real_t *const x,
                       const real_t *const h,
                       real_t *const       out,
                       const ElementScope  scope = ElementScope::ALL);
        /// copy_constrained_dofs on the calling thread's rows.
        void team_copy_constrained_dofs(const Team &team, const real_t *const src, real_t *const dest);
        /// Whether every constraint has a team form, and their set-up outside the region (whether
        /// or not the function handles its constraints in its products).
        bool team_constraints_supported() const;
        int  team_prepare_constraints();
        /// apply_zero_constraints on the calling thread's rows (after team_prepare_constraints).
        void team_apply_zero_constraints(const Team &team, real_t *const x);
        int team_inexact_apply(const Team         &team,
                               const real_t *const h,
                               real_t *const       out,
                               const ElementScope  scope = ElementScope::ALL);
        /**
         * @brief The sum of the operators' potentials at each trial step.
         *
         * Exists only when every operator is `energy_or_potential_based()`;
         * otherwise it refuses, naming the operator that has no potential,
         * because a squared residual norm and an energy are not terms of one
         * sum.  Appending a potential -- an inertia beside a static energy --
         * is how a material without transient terms becomes transient, and
         * this is the merit that stays available when you do.
         */
        int energy_merit(const real_t       *x,
                         const real_t       *h,
                         const int           nsteps,
                         const real_t *const steps,
                         real_t *const       out);

        /**
         * @brief `1/2 * ||R||^2` over the residual this Function assembles, at
         *        each trial step.
         *
         * Always available: every system has a residual.  The operators whose
         * `gradient` ignores the state are assembled **once** into an
         * accumulator, and the one operator that moves with the state is handed
         * that accumulator and asked to finish the sum at every step -- so a
         * twelve-point sampling line search costs close to one classical step
         * rather than twelve assemblies of everything.
         *
         * The overload taking `accumulator` lets a caller own the buffer; the
         * other allocates one lazily and keeps it.  It must hold `n_dofs()` and
         * live in this Function's execution space.
         */
        int residual_merit(const real_t       *x,
                           const real_t       *h,
                           const int           nsteps,
                           const real_t *const steps,
                           real_t *const       out);

        int residual_merit(const real_t       *x,
                           const real_t       *h,
                           const int           nsteps,
                           const real_t *const steps,
                           real_t *const       accumulator,
                           real_t *const       out);

        //! The merit at `x` itself: one trial step of length zero.  Both
        //! accumulate into `out` rather than assigning, as every 0-form here
        //! does, so a caller may sum several.
        /**
         * @brief Whether every operator has a potential, so `energy_merit` exists.
         *
         * A question, not a default: the caller still names the merit it wants.
         * `residual_merit` needs no such guard -- every system has a residual.
         */
        bool has_energy_merit() const;

        int energy_merit(const real_t *x, real_t *const out);
        int residual_merit(const real_t *x, real_t *const out);

        int apply_constraints(real_t *const x);
        int constraints_gradient(const real_t *const x, real_t *const g);
        int apply_zero_constraints(real_t *const x);
        int set_value_to_constrained_dofs(const real_t val, real_t *const x);
        int copy_constrained_dofs(const real_t *const src, real_t *const dest);
        int report_solution(const real_t *const x);
        int initial_guess(real_t *const x);
        int constraints_mask(mask_t *mask);

        int set_output_dir(const smesh::Path &path);

        std::shared_ptr<Output> output();
        ExecutionSpace          execution_space() const;

        double flops() const;
        double flops_value() const;
        double flops_gradient() const;
        double flops_apply() const;

        size_t memory_traffic_bytes() const;
        size_t memory_traffic_bytes_value() const;
        size_t memory_traffic_bytes_gradient() const;
        size_t memory_traffic_bytes_apply() const;

        void describe(std::ostream &os) const;

        /// True iff every attached Op is linear (empty ops count as linear).
        bool is_linear() const;

    private:
        friend class ParallelMatrixFreeOperator;

        class Impl;
        std::unique_ptr<Impl> impl_;
    };

    std::pair<smesh::ElemType, std::shared_ptr<Buffer<idx_t *>>> create_surface_from_sideset(
            const std::shared_ptr<FunctionSpace> &space,
            const std::shared_ptr<Sideset>       &sideset);

    SharedBuffer<idx_t *> mesh_connectivity_from_file(const std::shared_ptr<Communicator> &comm, const char *folder);

}  // namespace sfem

#endif  // SFEM_FUNCTION_HPP
