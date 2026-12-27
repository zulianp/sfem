#ifndef SFEM_OBSERVERS_HPP
#define SFEM_OBSERVERS_HPP

#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "sfem_RelaxationGroups.hpp"
#include "sfem_Stepper.hpp"
#include "smesh_path.hpp"

namespace sfem {
    class MemoryLedger;

    class Function;
    class Op;
    class DirichletConditions;

    /// Writes the solution (disp) and the fields it is given (add_field), in that order, every
    /// `export_freq` committed steps, the last step, and the initial state: `<path>/mesh`, and
    /// `<path>/out/<field>.<component>.<index>.raw` with `<path>/out/time.txt`, one index per
    /// export shared by every field.
    class FieldExport final : public StepObserver {
    public:
        FieldExport(const std::shared_ptr<Function> &f, const smesh::Path &path, const int export_freq);
        ~FieldExport() override;

        /// Exports at every step that passes a multiple of `dt` in time (and the last), in place of
        /// every export_freq-th step: frames evenly spaced in time whatever the step lengths (cut
        /// back, grown).
        void set_export_dt(const real_t dt);

        /// The solution's field, in place of "disp".
        void set_solution_name(const std::string &name);

        /// A field filled at each export, n_dofs entries in the function's execution space.
        void add_field(const std::string &name, const std::function<int(const StepRecord &, real_t *const)> &fill);

        /// Under MPI: every rank's owned values written by rank 0, in the numbering of
        /// `serial_mesh`, the case's mesh read there on its own (null on the other ranks). Each
        /// node is placed by its id in the file, which the distributed mesh's node_mapping and
        /// the serial mesh's carry alike, so the output is the one a serial run writes.
        /// Collective.
        int gather_to(const std::shared_ptr<Mesh> &serial_mesh);

        /// Under MPI, in place of gather_to: the ranks write the function's own mesh, a refined one as its
        /// micro elements, and their owned values into one file per field, by the nodes' global ids.
        /// Collective, and done when the export returns.
        void write_from_every_rank();

        /// Writes from a thread of its own (see Impl); the last step and a failed one wait for
        /// the files.
        int initial(const StepRecord &record) override;
        int committed(const StepRecord &record) override;
        int failed(const StepRecord &record) override;
        /// The export count: a restarted run goes on numbering its exports and time.txt from it.
        int write_state(Checkpoint &checkpoint) const override;
        int read_state(const Checkpoint &checkpoint) override;

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

    /// `<path>/quantities.yaml`: at every committed step the material's objective, the resultant
    /// of its reaction over the constrained dofs and over each Dirichlet condition.
    ///
    /// ```yaml
    /// material_objective_history:
    ///   - time: 1
    ///     value: 0.25
    ///     constrained_reaction_resultant: [1, 0, 0]
    ///     constraint_reactions:
    ///       - {condition: 0, component: 0, resultant: -1}
    /// ```
    class Quantities final : public StepObserver {
    public:
        /// `dirichlet` on the host, or null.
        Quantities(const std::shared_ptr<Function>            &f,
                   const std::shared_ptr<Op>                  &material,
                   const std::shared_ptr<DirichletConditions> &dirichlet,
                   const smesh::Path                          &path);
        ~Quantities() override;

        int initial(const StepRecord &record) override;
        int committed(const StepRecord &record) override;
        /// The file's length: a restarted run keeps the entries up to the checkpoint and appends.
        int write_state(Checkpoint &checkpoint) const override;
        int read_state(const Checkpoint &checkpoint) override;

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

    /// Scalars sampled at every committed step, as extra columns of the step history.
    class Probe {
    public:
        virtual ~Probe()                                                                       = default;
        virtual std::vector<std::string> columns() const                                       = 0;
        /// The step's solution before it is committed (StepObserver::converged), for what has to
        /// be read while the step's history and scheme are still open.
        virtual int                      converged(const StepRecord &) { return SFEM_SUCCESS; }
        virtual int                      sample(const StepRecord &record, real_t *const values) = 0;
    };

    /// A step's carried velocity and acceleration, evaluated once per step for every control
    /// point that reads them (two vectors, allocated at the first read).
    class CarriedRates;
    std::shared_ptr<CarriedRates> create_carried_rates(const std::shared_ptr<Function> &f);

    /// The displacement at the node nearest to a point, and with a time scheme its carried
    /// velocity and acceleration, from `rates` (shared by the control points of a run; null: its own).
    std::shared_ptr<Probe> create_control_point_probe(const std::shared_ptr<Function>     &f,
                                                      const std::vector<real_t>           &point,
                                                      const bool                           with_rates,
                                                      const std::shared_ptr<CarriedRates> &rates = nullptr);

    /// The state of a Prony series, group by group (`relaxations`, the material's): the step's
    /// relaxation factor gamma (<group>_gamma) and, for each term k of the series, the RMS over the
    /// integration points of every block of |H_k|, the overstress that term carries (<group>_H<k>,
    /// the stress's unit; the Frobenius norm of the symmetric tensor). Sampled once the step is
    /// committed. Prints which g and tau each k is. Every block must hold the same series.
    std::shared_ptr<Probe> create_prony_probe(RelaxationGroups &relaxations, const std::shared_ptr<Communicator> &comm);

    /// The memory of the run, summed over the ranks: the peak resident set of the host process
    /// (host_peak_rss) and, with CUDA, the largest and the current device memory in use seen at a
    /// sample (device_used_peak, device_used_now; total minus free, so anything else on the device
    /// counts too); and what `account` reports, by category (MemoryLedger): bytes_<category> on
    /// the host and bytes_<category>_device. Bytes.
    /// The Prony history at the committed steps ending at `times` (output.history_snapshots), for
    /// comparing storage formats field by field: per block and relaxation group the history the
    /// kernels read (`Shist`) and each stored term (`H<i>`), averaged over each element's points,
    /// decoded on the host, as `<dir>/<k>/<block>.<group>.{Shist,H<i>}.float64` (.float32 where
    /// real_t is), laid out [component][element]; k indexes `times`. One rank.
    std::shared_ptr<StepObserver> create_history_snapshots(RelaxationGroups          &relaxations,
                                                           const std::vector<real_t> &times,
                                                           const smesh::Path         &dir,
                                                           const ExecutionSpace       es);

    std::shared_ptr<Probe> create_memory_probe(const std::shared_ptr<Communicator>      &comm,
                                               const std::function<void(MemoryLedger &)> &account = {});

    /// The wall-clock seconds of each step's solve (`seconds`, rank 0's): from the last row to the
    /// step's solution, its attempts and predictor included, the output written after it not.
    std::shared_ptr<Probe> create_timing_probe();

    /// The same probe with its columns prefixed by `name` and an underscore, so that several of a
    /// kind can share one history.
    std::shared_ptr<Probe> create_named_probe(const std::string &name, const std::shared_ptr<Probe> &probe);

    /// One CSV row per committed step: the step, its time, how its nonlinear solve went, and the
    /// probes' columns. Also prints the row's summary.
    class StepHistory final : public StepObserver {
    public:
        /// An empty path writes no file.
        explicit StepHistory(const std::string &csv_path, const bool verbose = true);
        ~StepHistory() override;

        void add_probe(const std::shared_ptr<Probe> &probe);

        int initial(const StepRecord &record) override;
        int converged(const StepRecord &record) override;
        int committed(const StepRecord &record) override;
        int failed(const StepRecord &record) override;
        /// The file's length: a restarted run keeps the rows up to the checkpoint and appends.
        int write_state(Checkpoint &checkpoint) const override;
        int read_state(const Checkpoint &checkpoint) override;

    private:
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

}  // namespace sfem

#endif  // SFEM_OBSERVERS_HPP
