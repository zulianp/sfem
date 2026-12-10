#ifndef SFEM_CHECKPOINT_HPP
#define SFEM_CHECKPOINT_HPP

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "sfem_aliases.hpp"
#include "sfem_base.hpp"
#include "smesh_path.hpp"

namespace sfem {

    /// When and where a run writes its checkpoints (output.checkpoint in a playground case).
    struct CheckpointOptions {
        /// The folder of the checkpoint files, step_<step>.ckpt, and `latest`, the newest one's name.
        smesh::Path path{"checkpoint"};
        /// Every this many committed steps (0: not by steps).
        int every_steps{0};
        /// At the first committed step this long after the last checkpoint, in wall-clock seconds
        /// (0: not by time).
        real_t every_seconds{0};
        /// The newest this many are kept, older ones removed.
        int keep{2};
        /// After this many wall-clock seconds of the run, a last checkpoint and the run stops with
        /// SFEM_STOPPED_FOR_RESTART (0: no limit). SIGTERM (a job's time limit) does the same.
        real_t wall_limit{0};
        /// The file is written while the run goes on (finished at the next checkpoint or at the end).
        bool async{true};
        /// How each rank writes its segment (smesh::ParallelFile):
        ///   POSIX  by itself with POSIX I/O; async: a thread of the rank, which overlaps with any MPI
        ///   MPIIO  collective MPI-IO; async: nonblocking collective, which overlaps only where the MPI
        ///          library moves it in the background (Open MPI; not ROMIO: MPICH, Cray MPICH)
        /// Without MPI both are POSIX I/O.
        enum IO { POSIX = 0, MPIIO = 1 } io{POSIX};
    };

    /// The exit status of a run stopped by its wall limit or SIGTERM after its checkpoint: a job
    /// script resubmits it with `restart`.
    constexpr int SFEM_STOPPED_FOR_RESTART = 3;

    /// One checkpoint: the state a run carries from one step to the next, as named sections
    /// (raw bytes, or named numbers held exactly), of every rank in one file. Each object writes
    /// and reads its own sections (TimeScheme::write_state, HistoryDependent::write_history, ...).
    ///
    /// The file: rank 0's header (step, t, the ranks' segments), then one segment per rank, its
    /// section index and its payload, each on its own pages. A rank writes its segment from its arrays
    /// in place (smesh::ParallelFile: collective MPI-IO, POSIX I/O without MPI), or from one copy by
    /// a writer thread of its own (async); the file is written
    /// as step_<step>.ckpt.tmp and renamed once complete, so a checkpoint either exists whole or not
    /// at all. A restart reads it on as many ranks, each its own segment.
    class Checkpoint final {
    public:
        // -------------------------------------------------------------------------- writing

        /// A checkpoint of the state at the end of `step`, at time `t`, into options.path (created
        /// if missing). Collective.
        static std::shared_ptr<Checkpoint> create(const std::shared_ptr<Communicator> &comm,
                                                  const CheckpointOptions           &options,
                                                  const int64_t                      step,
                                                  const real_t                       t);

        /// `bytes` bytes at `data` (host or device memory). Host bytes are read when the file is
        /// written (write()), device bytes now.
        int put_bytes(const std::string &name, const void *const data, const size_t bytes, const MemorySpace space);

        template <typename T>
        int put(const std::string &name, const SharedBuffer<T> &b) {
            return put_bytes(name, b->data(), b->size() * sizeof(T), b->mem_space());
        }

        /// Named numbers, exact.
        int put_numbers(const std::string &name, const std::vector<std::pair<std::string, double>> &numbers);

        /// Writes the sections of every rank (collective). With options.async the sections are copied
        /// into one buffer and a thread of this rank writes it (POSIX I/O, no MPI) while the run goes
        /// on; finish() waits for it.
        int write();

        /// Waits for the write, then the file is complete: renamed, `latest` names it, and all but the
        /// newest options.keep checkpoints are removed. Collective.
        int finish();

        // -------------------------------------------------------------------------- reading

        /// The checkpoint at `path`: a checkpoint file, or a folder of them (its `latest`). Fails when
        /// it was written on another number of ranks. Collective.
        static std::shared_ptr<Checkpoint> open(const std::shared_ptr<Communicator> &comm, const smesh::Path &path);

        int64_t step() const;
        real_t  t() const;
        const smesh::Path &file() const;

        bool   has(const std::string &name) const;
        size_t bytes(const std::string &name) const;  ///< 0 when there is no such section

        /// The section into `bytes` bytes at `data` (host or device memory); fails unless it holds
        /// exactly that many.
        int get_bytes(const std::string &name, void *const data, const size_t bytes, const MemorySpace space) const;

        /// Into the buffer as it is: its size must be the section's.
        template <typename T>
        int get(const std::string &name, const SharedBuffer<T> &b) const {
            return get_bytes(name, b->data(), b->size() * sizeof(T), b->mem_space());
        }

        int get_numbers(const std::string &name, std::map<std::string, double> &numbers) const;

        ~Checkpoint();

    private:
        Checkpoint();
        class Impl;
        std::unique_ptr<Impl> impl_;
    };

    /// The 64-bit hash a checkpoint checks its sections with (a few GB/s).
    uint64_t checkpoint_hash(const void *const data, const size_t bytes);

    /// numbers[name], or fails with a message naming the number when it is missing.
    int checkpoint_number(const std::map<std::string, double> &numbers, const char *const name, double *const value);

}  // namespace sfem

#endif  // SFEM_CHECKPOINT_HPP
