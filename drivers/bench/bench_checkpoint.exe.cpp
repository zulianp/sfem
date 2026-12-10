// Checkpoint write and read bandwidth against the file system's (smesh::ParallelFile alone).
//
//   bench_checkpoint <dir> <MiB per rank> [sections (8)] [repetitions (3)]
//
// Per rank `MiB` of state in `sections` equal arrays (host memory). Times, best of the repetitions,
// over all ranks (the slowest rank's), with the aggregate bandwidth, for each way of writing
// (CheckpointOptions::io: mpiio, collective MPI-IO; posix, each rank with POSIX I/O):
//   file    ParallelFile alone: each rank's arrays at its offset (write_at_all / write_at), sync
//   sync    Checkpoint create, put, write, finish (async off): the run waits for all of it
//   async   Checkpoint write with async on: what the run waits for (the copy and the write's
//           start), then finish after as long as the sync write took (a run's steps meanwhile)
// and read: Checkpoint open and every section read back (hash checked).

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_Checkpoint.hpp"
#include "smesh_parallel_file.hpp"

namespace {
    double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
}  // namespace

int main(int argc, char *argv[]) {
    auto ctx  = sfem::initialize(argc, argv);
    auto comm = ctx->communicator();
    if (argc < 3) {
        if (comm->rank() == 0) fprintf(stderr, "usage: %s <dir> <MiB per rank> [sections] [repetitions]\n", argv[0]);
        return SFEM_FAILURE;
    }
    const smesh::Path dir(argv[1]);
    const double      mib      = atof(argv[2]);
    const int         sections = argc > 3 ? atoi(argv[3]) : 8;
    const int         reps     = argc > 4 ? atoi(argv[4]) : 3;
    const size_t      n        = size_t(mib * (1 << 20) / sizeof(real_t) / sections);
    const double      bytes    = double(n) * sizeof(real_t) * sections * comm->size();

    std::vector<sfem::SharedBuffer<real_t>> arrays;
    for (int s = 0; s < sections; ++s) {
        auto a = sfem::create_host_buffer<real_t>(ptrdiff_t(n));
        for (size_t i = 0; i < n; ++i) a->data()[i] = real_t(comm->rank()) + real_t(s) * 1e-3 + real_t(i) * 1e-9;
        arrays.push_back(a);
    }
    if (comm->rank() == 0 && !dir.exists()) dir.make_dir();
    comm->barrier();

    auto slowest = [&](const double t) { return comm->size() > 1 ? comm->max(t) : t; };
    auto fail    = [&](const char *what) {
        if (comm->rank() == 0) fprintf(stderr, "%s failed\n", what);
        return SFEM_FAILURE;
    };
    struct Times {
        double file{1e30}, sync{1e30}, async_wait{1e30}, async_total{1e30};
    } times[2];
    const char *io_names[2] = {"posix", "mpiio"};
    double      read        = 1e30;

    std::vector<smesh::FileSlice> slices;
    for (auto &a : arrays) slices.push_back({a->data(), smesh::i64(n * sizeof(real_t))});
    const smesh::i64        mine = smesh::i64(n * sizeof(real_t)) * sections;
    std::vector<smesh::i64> all(size_t(comm->size()));
    comm->allgather(&mine, all.data(), 1);
    smesh::i64 offset = 0;
    for (int k = 0; k < comm->rank(); ++k) offset += all[size_t(k)];

    for (int r = 0; r < reps; ++r) {
        for (int io = 0; io < 2; ++io) {
            auto &T = times[io];
            // ParallelFile alone
            {
                const smesh::Path file = dir / "file.bin";
                comm->barrier();
                const double t0 = now();
                auto         f  = smesh::ParallelFile::open(comm, file, smesh::ParallelFile::WRITE);
                if (!f) return fail("open");
                const int n_s = int(slices.size());
                int       err = io ? f->write_at_all(offset, slices.data(), n_s) : f->write_at(offset, slices.data(), n_s);
                if (comm->size() > 1) err = comm->max(err);
                if (err || f->sync() || f->close()) return fail("file write");
                T.file = std::min(T.file, slowest(now() - t0));
                comm->barrier();
                if (comm->rank() == 0) file.remove();
            }
            // the checkpoint, sync and async
            for (const bool async : {false, true}) {
                sfem::CheckpointOptions o;
                o.path  = dir / (std::string(io_names[io]) + (async ? "_async" : "_sync")).c_str();
                o.async = async;
                o.keep  = 1;
                o.io    = io ? sfem::CheckpointOptions::MPIIO : sfem::CheckpointOptions::POSIX;
                comm->barrier();
                const double t0  = now();
                auto         c   = sfem::Checkpoint::create(comm, o, r, real_t(r));
                int          err = !c;
                for (int s = 0; s < sections && !err; ++s) err = c->put("a" + std::to_string(s), arrays[size_t(s)]);
                err = err || c->put_numbers("numbers", {{"step", double(r)}});
                err = err || c->write();
                const double t1 = now();
                if (async) std::this_thread::sleep_for(std::chrono::duration<double>(T.sync));  // the run goes on
                const double t2 = now();
                err = err || c->finish();
                const double t3 = now();
                if (comm->size() > 1) err = comm->max(err);
                if (err) return fail("checkpoint write");
                if (async) {
                    T.async_wait  = std::min(T.async_wait, slowest((t1 - t0) + (t3 - t2)));
                    T.async_total = std::min(T.async_total, slowest(t3 - t0));
                } else {
                    T.sync = std::min(T.sync, slowest(t3 - t0));
                }
            }
        }
        // read
        {
            comm->barrier();
            const double t0  = now();
            auto         c   = sfem::Checkpoint::open(comm, dir / "posix_sync");
            int          err = !c;
            for (int s = 0; s < sections && !err; ++s) err = c->get("a" + std::to_string(s), arrays[size_t(s)]);
            c.reset();
            if (comm->size() > 1) err = comm->max(err);
            if (err) return fail("checkpoint read");
            read = std::min(read, slowest(now() - t0));
        }
    }

    if (comm->rank() == 0) {
        const double gb = bytes / 1e9;
        printf("ranks %d, %.0f MiB per rank in %d sections, %.2f GB in all, best of %d\n", comm->size(), mib, sections, gb, reps);
        printf("%-18s %10s %10s\n", "", "seconds", "GB/s");
        for (int io = 0; io < 2; ++io) {
            const auto &T = times[io];
            printf("%-6s %-11s %10.3f %10.2f\n", io_names[io], "file", T.file, gb / T.file);
            printf("%-6s %-11s %10.3f %10.2f\n", io_names[io], "sync", T.sync, gb / T.sync);
            printf("%-6s %-11s %10.3f %10.2f   (the run waits; %.3f s in all, %.3f s of it overlapped)\n", io_names[io],
                   "async wait", T.async_wait, gb / T.async_wait, T.async_total, T.async_total - T.async_wait);
        }
        printf("%-18s %10.3f %10.2f\n", "read", read, gb / read);
    }
    return SFEM_SUCCESS;
}
