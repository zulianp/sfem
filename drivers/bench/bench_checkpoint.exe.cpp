// Checkpoint write and read bandwidth against the file system's (smesh::ParallelFile alone).
//
//   bench_checkpoint <dir> <MiB per rank> [sections (8)] [repetitions (3)]
//
// Per rank `MiB` of state in `sections` equal arrays (host memory). Times, best of the repetitions,
// over all ranks (the slowest rank's), with the aggregate bandwidth:
//   raw     one ParallelFile::write_at_all of each rank's bytes at its offset (collective MPI-IO), sync
//   posix   ParallelFile::iwrite_at_all awaited at once (each rank's POSIX writes and fsync)
//   sync    Checkpoint create, put, write, finish (async off): the run waits for all of it
//   async   Checkpoint write with async on: what the run waits for (the copy and the request's
//           start), then finish after as long as the sync write took (a run's steps meanwhile)
//   read    Checkpoint open and every section read back (hash checked)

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
    double raw = 1e30, posix = 1e30, sync = 1e30, async_wait = 1e30, async_total = 1e30, read = 1e30;

    for (int r = 0; r < reps; ++r) {
        // raw
        {
            std::vector<smesh::FileSlice> slices;
            for (auto &a : arrays) slices.push_back({a->data(), smesh::i64(n * sizeof(real_t))});
            const smesh::i64          mine = smesh::i64(n * sizeof(real_t)) * sections;
            std::vector<smesh::i64>   all(size_t(comm->size()));
            comm->allgather(&mine, all.data(), 1);
            smesh::i64 offset = 0;
            for (int k = 0; k < comm->rank(); ++k) offset += all[size_t(k)];
            comm->barrier();
            const double t0 = now();
            auto         f  = smesh::ParallelFile::open(comm, dir / "raw.bin", smesh::ParallelFile::WRITE);
            if (!f || f->write_at_all(offset, slices.data(), int(slices.size())) || f->sync() || f->close()) {
                if (comm->rank() == 0) fprintf(stderr, "raw write failed\n");
                return SFEM_FAILURE;
            }
            raw = std::min(raw, slowest(now() - t0));
            comm->barrier();
            if (comm->rank() == 0) (dir / "raw.bin").remove();
            comm->barrier();
            const double t1 = now();
            f               = smesh::ParallelFile::open(comm, dir / "posix.bin", smesh::ParallelFile::WRITE);
            if (!f || f->iwrite_at_all(offset, slices.data(), int(slices.size())) || f->wait() || f->close()) {
                if (comm->rank() == 0) fprintf(stderr, "posix write failed\n");
                return SFEM_FAILURE;
            }
            posix = std::min(posix, slowest(now() - t1));
            comm->barrier();
            if (comm->rank() == 0) (dir / "posix.bin").remove();
        }
        // sync and async
        for (const bool async : {false, true}) {
            sfem::CheckpointOptions o;
            o.path  = dir / (async ? "async" : "sync");
            o.async = async;
            o.keep  = 1;
            comm->barrier();
            const double t0 = now();
            auto         c  = sfem::Checkpoint::create(comm, o, r, real_t(r));
            int          err = !c;
            for (int s = 0; s < sections && !err; ++s) err = c->put("a" + std::to_string(s), arrays[size_t(s)]);
            err = err || c->put_numbers("numbers", {{"step", double(r)}});
            err = err || c->write();
            const double t1 = now();
            if (async) std::this_thread::sleep_for(std::chrono::duration<double>(sync));  // the run goes on
            const double t2 = now();
            err = err || c->finish();
            const double t3 = now();
            if (comm->size() > 1) err = comm->max(err);
            if (err) {
                if (comm->rank() == 0) fprintf(stderr, "checkpoint write failed\n");
                return SFEM_FAILURE;
            }
            if (async) {
                async_wait  = std::min(async_wait, slowest((t1 - t0) + (t3 - t2)));
                async_total = std::min(async_total, slowest(t3 - t0));
            } else {
                sync = std::min(sync, slowest(t3 - t0));
            }
        }
        // read
        {
            comm->barrier();
            const double t0  = now();
            auto         c   = sfem::Checkpoint::open(comm, dir / "sync");
            int          err = !c;
            for (int s = 0; s < sections && !err; ++s) err = c->get("a" + std::to_string(s), arrays[size_t(s)]);
            c.reset();
            if (comm->size() > 1) err = comm->max(err);
            if (err) {
                if (comm->rank() == 0) fprintf(stderr, "checkpoint read failed\n");
                return SFEM_FAILURE;
            }
            read = std::min(read, slowest(now() - t0));
        }
    }

    if (comm->rank() == 0) {
        const double gb = bytes / 1e9;
        printf("ranks %d, %.0f MiB per rank in %d sections, %.2f GB in all, best of %d\n", comm->size(), mib, sections, gb, reps);
        printf("%-12s %10s %10s\n", "", "seconds", "GB/s");
        printf("%-12s %10.3f %10.2f\n", "raw", raw, gb / raw);
        printf("%-12s %10.3f %10.2f\n", "posix", posix, gb / posix);
        printf("%-12s %10.3f %10.2f\n", "sync", sync, gb / sync);
        printf("%-12s %10.3f %10.2f   (the run waits; %.3f s in all, %.3f s of it overlapped)\n", "async wait", async_wait,
               gb / async_wait, async_total, async_total - async_wait);
        printf("%-12s %10.3f %10.2f\n", "read", read, gb / read);
    }
    return SFEM_SUCCESS;
}
