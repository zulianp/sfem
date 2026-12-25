#include "sfem_Checkpoint.hpp"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "smesh_communicator.hpp"
#include "smesh_parallel_file.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "smesh_device_arrays.hpp"
#endif

// The file, all integers little-endian as the machine writes them (a checkpoint is read back on
// the machine that wrote it):
//
//   [0, header_bytes)  rank 0: FileHeader, then n_ranks × SegmentEntry (offset, bytes), zeros to
//                      a multiple of PAGE (4096)
//   segment of rank r  at its entry's offset (a multiple of PAGE): SegmentHead, n_sections ×
//                      SectionEntry each followed by its name and zeros to a multiple of 8, zeros to
//                      a multiple of 64; then the sections' bytes, each from a multiple of 64; zeros
//                      to a multiple of PAGE
//
// A segment is written by its rank, rank 0's header with its segment: from its pieces in place (no
// packing copy), or with async from one copy; by the rank with POSIX I/O (async: a thread of its
// own) or with collective MPI-IO in rounds of at most 1 GiB per rank (CheckpointOptions::io). Segments and the header fill whole pages (PAGE), so no two ranks write
// into one page.

namespace sfem {

    namespace {
        constexpr char     MAGIC[8] = {'S', 'F', 'E', 'M', 'C', 'K', 'P', 'T'};
        constexpr uint32_t VERSION  = 1;
        constexpr int64_t  ALIGN    = 64;

        enum SectionKind : uint32_t { BYTES = 0, NUMBERS = 1 };

        struct FileHeader {
            char     magic[8];
            uint32_t version;
            uint32_t n_ranks;
            int64_t  step;
            double   t;
            uint32_t real_bytes;
            uint32_t reserved0;
            int64_t  header_bytes;
            uint64_t hash;  ///< of the header with this at 0; 0 in files from before it was written
            int64_t  reserved;
        };
        static_assert(sizeof(FileHeader) == 64, "FileHeader");

        struct SegmentEntry {
            int64_t offset;
            int64_t bytes;
        };

        struct SegmentHead {
            uint64_t n_sections;
            uint64_t index_bytes;  ///< SegmentHead, the entries, their names, padded to ALIGN
        };

        struct SectionEntry {
            uint32_t name_bytes;
            uint32_t kind;
            uint64_t bytes;
            uint64_t offset;  ///< in the segment
            uint64_t hash;
        };

        int64_t align_up(const int64_t n, const int64_t a) { return (n + a - 1) / a * a; }

        /// Each rank's segment (and rank 0's header) starts on its own page: ranks on different
        /// nodes never write into one page (NFS writes pages; Lustre locks extents).
        constexpr int64_t PAGE = 4096;

        const char ZEROS[PAGE] = {0};

        /// A 64-bit hash of `bytes` bytes, to tell a damaged section from its copy (4 lanes of
        /// 8-byte words: a few GB/s, well above the file system's bandwidth per rank).
        uint64_t hash_bytes(const void *const data, const size_t bytes) {
            constexpr uint64_t P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
            const auto        *p  = static_cast<const unsigned char *>(data);
            uint64_t           h[4] = {P1, P2, P1 ^ P2, P1 + P2};
            size_t             i    = 0;
            for (; i + 32 <= bytes; i += 32) {
                for (int l = 0; l < 4; ++l) {
                    uint64_t w;
                    memcpy(&w, p + i + 8 * l, 8);
                    h[l] = (h[l] ^ w) * P1;
                    h[l] ^= h[l] >> 29;
                }
            }
            uint64_t r = bytes * P2;
            for (; i < bytes; ++i) r = (r ^ p[i]) * P1;
            for (int l = 0; l < 4; ++l) r = (r ^ h[l]) * P2, r ^= r >> 31;
            return r;
        }

        uint64_t header_hash(FileHeader header) {
            header.hash = 0;
            return hash_bytes(&header, sizeof(header));
        }

        void device_to_host_bytes(const void *const d, void *const h, const size_t bytes) {
#ifdef SFEM_ENABLE_CUDA
            if (bytes) smesh::device::device_to_host<char>(bytes, static_cast<const char *>(d), static_cast<char *>(h));
#else
            (void)d, (void)h, (void)bytes;
#endif
        }

        void host_to_device_bytes(const void *const h, void *const d, const size_t bytes) {
#ifdef SFEM_ENABLE_CUDA
            if (bytes) smesh::device::host_to_device<char>(bytes, static_cast<const char *>(h), static_cast<char *>(d));
#else
            (void)d, (void)h, (void)bytes;
#endif
        }

        bool on_device(const MemorySpace space) {
#ifdef SFEM_ENABLE_CUDA
            return space == MEMORY_SPACE_DEVICE;
#else
            (void)space;
            return false;
#endif
        }

        std::string step_name(const int64_t step) {
            char name[64];
            snprintf(name, sizeof(name), "step_%08" PRId64 ".ckpt", step);
            return name;
        }

        smesh::Path step_file(const smesh::Path &dir, const int64_t step) { return dir / step_name(step).c_str(); }

        smesh::Path with_suffix(const smesh::Path &p, const char *const suffix) {
            return smesh::Path((std::string(p.c_str()) + suffix).c_str());
        }

        int agree(const Communicator &comm, const int err) {
            return comm.size() > 1 ? (comm.max(err) ? SFEM_FAILURE : SFEM_SUCCESS) : (err ? SFEM_FAILURE : SFEM_SUCCESS);
        }

        /// The names in `latest`, oldest first, one per line (the checkpoints kept).
        std::vector<std::string> read_manifest(const smesh::Path &file) {
            std::vector<std::string> names;
            FILE                    *f = fopen(file.c_str(), "r");
            if (!f) return names;
            char line[512];
            while (fgets(line, sizeof(line), f)) {
                size_t n = strlen(line);
                while (n && (line[n - 1] == '\n' || line[n - 1] == '\r' || line[n - 1] == ' ')) line[--n] = 0;
                if (n) names.emplace_back(line);
            }
            fclose(f);
            return names;
        }

        bool write_manifest(const smesh::Path &file, const std::vector<std::string> &names) {
            const smesh::Path tmp = with_suffix(file, ".tmp");
            FILE             *f   = fopen(tmp.c_str(), "w");
            if (!f) return false;
            bool ok = true;
            for (const auto &n : names) ok = ok && fprintf(f, "%s\n", n.c_str()) > 0;
            ok = fclose(f) == 0 && ok;
            return ok && tmp.rename_to(file);
        }
    }  // namespace

    class Checkpoint::Impl {
    public:
        struct Section {
            std::string name;
            uint32_t    kind{BYTES};
            const void *data{nullptr};  ///< host bytes (the caller's, or `owned`)
            uint64_t    bytes{0};
            uint64_t    offset{0};
            uint64_t    hash{0};
            int         owned{-1};  ///< index in `owned`, or -1
        };

        std::shared_ptr<Communicator> comm;
        CheckpointOptions             options;
        int64_t                       step{0};
        real_t                        t{0};
        smesh::Path                   file;  ///< the final name
        bool                          writing{false};
        bool                          written{false};

        std::vector<Section>           sections;
        std::vector<std::vector<char>> owned;  ///< device sections' host copies, numbers, async staging

        std::shared_ptr<smesh::ParallelFile> pf;
        int64_t                              segment_offset{0};

        int find(const std::string &name) const {
            for (size_t i = 0; i < sections.size(); ++i) {
                if (sections[i].name == name) return int(i);
            }
            return -1;
        }

        int add(const std::string &name, const uint32_t kind, const void *const data, const uint64_t bytes, const int owned_index) {
            if (!writing || written) {
                fprintf(stderr, "Checkpoint: %s: not a checkpoint being written\n", name.c_str());
                return SFEM_FAILURE;
            }
            if (find(name) >= 0 || name.empty() || name.size() > 255) {
                fprintf(stderr, "Checkpoint: the section name \"%s\" is empty, too long or taken\n", name.c_str());
                return SFEM_FAILURE;
            }
            Section s;
            s.name  = name;
            s.kind  = kind;
            s.data  = data;
            s.bytes = bytes;
            s.owned = owned_index;
            sections.push_back(std::move(s));
            return SFEM_SUCCESS;
        }
    };

    Checkpoint::Checkpoint() : impl_(std::make_unique<Impl>()) {}

    Checkpoint::~Checkpoint() {
        // An unfinished asynchronous write still completes (the file stays .tmp).
        if (impl_->pf) impl_->pf->close();
    }

    std::shared_ptr<Checkpoint> Checkpoint::create(const std::shared_ptr<Communicator> &comm,
                                                   const CheckpointOptions           &options,
                                                   const int64_t                      step,
                                                   const real_t                       t) {
        int err = 0;
        if (comm->rank() == 0 && !options.path.exists() && !options.path.make_dir()) {
            fprintf(stderr, "Checkpoint: cannot create the folder %s\n", options.path.c_str());
            err = 1;
        }
        if (agree(*comm, err) != SFEM_SUCCESS) return nullptr;
        std::shared_ptr<Checkpoint> c(new Checkpoint());
        auto                       &impl = *c->impl_;
        impl.comm                        = comm;
        impl.options                     = options;
        impl.step                        = step;
        impl.t                           = t;
        impl.file                        = step_file(options.path, step);
        impl.writing                     = true;
        return c;
    }

    int Checkpoint::put_bytes(const std::string &name, const void *const data, const size_t bytes, const MemorySpace space) {
        auto &impl = *impl_;
        if (on_device(space)) {
            impl.owned.emplace_back(bytes);
            device_to_host_bytes(data, impl.owned.back().data(), bytes);
            return impl.add(name, BYTES, impl.owned.back().data(), bytes, int(impl.owned.size() - 1));
        }
        return impl.add(name, BYTES, data, bytes, -1);
    }

    int Checkpoint::put_numbers(const std::string &name, const std::vector<std::pair<std::string, double>> &numbers) {
        auto  &impl  = *impl_;
        size_t bytes = sizeof(uint64_t);
        for (const auto &n : numbers) bytes += sizeof(uint32_t) + n.first.size() + sizeof(double);
        impl.owned.emplace_back(bytes);
        char          *p     = impl.owned.back().data();
        const uint64_t count = numbers.size();
        memcpy(p, &count, sizeof(count));
        p += sizeof(count);
        for (const auto &n : numbers) {
            const uint32_t length = uint32_t(n.first.size());
            memcpy(p, &length, sizeof(length));
            p += sizeof(length);
            memcpy(p, n.first.data(), length);
            p += length;
            memcpy(p, &n.second, sizeof(double));
            p += sizeof(double);
        }
        return impl.add(name, NUMBERS, impl.owned.back().data(), bytes, int(impl.owned.size() - 1));
    }

    int Checkpoint::write() {
        auto &impl = *impl_;
        if (!impl.writing || impl.written) {
            fprintf(stderr, "Checkpoint::write: not a checkpoint being written, or written already\n");
            return SFEM_FAILURE;
        }
        impl.written     = true;
        auto      &comm  = *impl.comm;
        const int  rank  = comm.rank();
        const int  size  = comm.size();
        const auto n_sec = impl.sections.size();

        // This rank's index: the head, the entries with their names, then the sections.
        int64_t index_bytes = sizeof(SegmentHead);
        for (const auto &s : impl.sections) index_bytes += sizeof(SectionEntry) + align_up(int64_t(s.name.size()), 8);
        index_bytes      = align_up(index_bytes, ALIGN);
        int64_t position = index_bytes;
        for (auto &s : impl.sections) {
            s.offset = uint64_t(position);
            s.hash   = hash_bytes(s.data, s.bytes);
            position = align_up(position + int64_t(s.bytes), ALIGN);
        }
        const int64_t segment_bytes = align_up(position, PAGE);

        std::vector<char> index(size_t(index_bytes), 0);
        {
            char       *p    = index.data();
            SegmentHead head = {uint64_t(n_sec), uint64_t(index_bytes)};
            memcpy(p, &head, sizeof(head));
            p += sizeof(head);
            for (const auto &s : impl.sections) {
                SectionEntry e = {uint32_t(s.name.size()), s.kind, s.bytes, s.offset, s.hash};
                memcpy(p, &e, sizeof(e));
                p += sizeof(e);
                memcpy(p, s.name.data(), s.name.size());
                p += align_up(int64_t(s.name.size()), 8);
            }
        }

        // The segments' places: one allgather of their sizes.
        std::vector<int64_t> sizes(size_t(size), 0);
        comm.allgather(&segment_bytes, sizes.data(), 1);
        const int64_t header_bytes = align_up(int64_t(sizeof(FileHeader) + size * sizeof(SegmentEntry)), PAGE);
        std::vector<SegmentEntry> table(static_cast<size_t>(size));
        int64_t                   o = header_bytes;
        for (int r = 0; r < size; ++r) {
            table[size_t(r)] = {o, sizes[size_t(r)]};
            o += sizes[size_t(r)];
        }
        impl.segment_offset = table[size_t(rank)].offset;

        FileHeader header;
        memset(&header, 0, sizeof(header));
        memcpy(header.magic, MAGIC, sizeof(MAGIC));
        header.version      = VERSION;
        header.n_ranks      = uint32_t(size);
        header.step         = impl.step;
        header.t            = double(impl.t);
        header.real_bytes   = uint32_t(sizeof(real_t));
        header.header_bytes = header_bytes;
        header.hash         = header_hash(header);

        // The pieces in file order, from `start`: rank 0's header first.
        std::vector<smesh::FileSlice> slices;
        const int64_t                 start = rank == 0 ? 0 : impl.segment_offset;
        if (rank == 0) {
            slices.push_back({&header, int64_t(sizeof(header))});
            slices.push_back({table.data(), int64_t(table.size() * sizeof(SegmentEntry))});
            for (int64_t pad = header_bytes - int64_t(sizeof(header) + table.size() * sizeof(SegmentEntry)); pad > 0;
                 pad -= PAGE) {
                slices.push_back({const_cast<char *>(ZEROS), std::min(pad, PAGE)});
            }
        }
        slices.push_back({index.data(), index_bytes});
        int64_t at = index_bytes;
        for (const auto &s : impl.sections) {
            if (s.bytes) slices.push_back({const_cast<void *>(s.data), int64_t(s.bytes)});
            at += int64_t(s.bytes);
            const int64_t pad = align_up(at, ALIGN) - at;
            if (pad) slices.push_back({const_cast<char *>(ZEROS), pad});
            at += pad;
        }
        if (segment_bytes > at) slices.push_back({const_cast<char *>(ZEROS), segment_bytes - at});

        impl.pf = smesh::ParallelFile::open(impl.comm, with_suffix(impl.file, ".tmp"), smesh::ParallelFile::WRITE);
        if (!impl.pf) {
            if (rank == 0) fprintf(stderr, "Checkpoint: cannot write %s.tmp\n", impl.file.c_str());
            return SFEM_FAILURE;
        }

        const bool mpiio = impl.options.io == CheckpointOptions::MPIIO;
        if (!impl.options.async) {
            const int n   = int(slices.size());
            int       err = mpiio ? impl.pf->write_at_all(start, slices.data(), n) : impl.pf->write_at(start, slices.data(), n);
            err           = agree(comm, err != SMESH_SUCCESS) == SFEM_SUCCESS ? SMESH_SUCCESS : SMESH_FAILURE;  // write_at is per rank
            if (err != SMESH_SUCCESS && rank == 0) fprintf(stderr, "Checkpoint: writing %s.tmp failed\n", impl.file.c_str());
            return err == SMESH_SUCCESS ? SFEM_SUCCESS : SFEM_FAILURE;
        }

        // In the background: the pieces copied into one buffer first, for the run goes on to change
        // the caller's arrays.
        int64_t total = 0;
        for (const auto &s : slices) total += s.bytes;
        std::vector<char> staging(static_cast<size_t>(total));
        int64_t           p = 0;
        for (const auto &s : slices) {
            memcpy(staging.data() + p, s.data, size_t(s.bytes));
            p += s.bytes;
        }
        // The section copies are not needed any more: the staging buffer has them.
        impl.owned.clear();
        impl.owned.push_back(std::move(staging));
        for (auto &s : impl.sections) s.data = nullptr;
        smesh::FileSlice one = {impl.owned.back().data(), total};
        const int        err = mpiio ? impl.pf->iwrite_at_all(start, &one, 1) : impl.pf->iwrite_at(start, &one, 1);
        return err == SMESH_SUCCESS ? SFEM_SUCCESS : SFEM_FAILURE;
    }

    int Checkpoint::finish() {
        auto &impl = *impl_;
        if (!impl.written || !impl.pf) {
            fprintf(stderr, "Checkpoint::finish: nothing written\n");
            return SFEM_FAILURE;
        }
        auto &comm = *impl.comm;
        int   err  = impl.pf->wait() != SMESH_SUCCESS;
        err        = impl.pf->sync() != SMESH_SUCCESS || err;
        err        = impl.pf->close() != SMESH_SUCCESS || err;
        impl.pf.reset();
        impl.owned.clear();
        impl.owned.shrink_to_fit();
        if (err) {
            if (comm.rank() == 0) fprintf(stderr, "Checkpoint: writing %s failed\n", impl.file.c_str());
            return SFEM_FAILURE;
        }

        // Complete: under its name, then in `latest`, then the old ones go.
        if (comm.rank() == 0) {
            const smesh::Path dir    = impl.options.path;
            const smesh::Path latest = dir / "latest";
            const std::string name   = step_name(impl.step);
            err                      = !with_suffix(impl.file, ".tmp").rename_to(impl.file);
            auto names               = read_manifest(latest);
            names.erase(std::remove(names.begin(), names.end(), name), names.end());
            names.push_back(name);
            const size_t keep    = size_t(std::max(1, impl.options.keep));
            const size_t n_drop  = names.size() > keep ? names.size() - keep : 0;
            std::vector<std::string> kept(names.begin() + ptrdiff_t(n_drop), names.end());
            err = err || !write_manifest(latest, kept);
            if (!err) {
                for (size_t i = 0; i < n_drop; ++i) (dir / names[i].c_str()).remove();
            }
            if (err) fprintf(stderr, "Checkpoint: %s could not be committed\n", impl.file.c_str());
        }
        return agree(comm, err);
    }

    // ------------------------------------------------------------------------------- reading

    std::shared_ptr<Checkpoint> Checkpoint::open(const std::shared_ptr<Communicator> &comm, const smesh::Path &path) {
        // The file: `path`, or the newest in the folder's `latest` (rank 0 reads it).
        char name[1024] = {0};
        if (comm->rank() == 0) {
            const smesh::Path latest = path / "latest";
            if (latest.exists()) {
                const auto names = read_manifest(latest);
                if (!names.empty()) snprintf(name, sizeof(name), "%s", (path / names.back().c_str()).c_str());
            } else {
                snprintf(name, sizeof(name), "%s", path.c_str());
            }
        }
        if (comm->size() > 1) comm->broadcast(name, int(sizeof(name)), 0);
        if (!name[0]) {
            if (comm->rank() == 0) fprintf(stderr, "Checkpoint: no checkpoint in %s\n", path.c_str());
            return nullptr;
        }

        std::shared_ptr<Checkpoint> c(new Checkpoint());
        auto                       &impl = *c->impl_;
        impl.comm                        = comm;
        impl.file                        = smesh::Path(name);
        impl.pf                          = smesh::ParallelFile::open(comm, impl.file, smesh::ParallelFile::READ);
        if (!impl.pf) {
            if (comm->rank() == 0) fprintf(stderr, "Checkpoint: cannot read %s\n", name);
            return nullptr;
        }

        int          err = 0;
        FileHeader   header;
        SegmentEntry entry = {0, 0};
        memset(&header, 0, sizeof(header));
        if (impl.pf->read_at(0, &header, sizeof(header)) != SMESH_SUCCESS || memcmp(header.magic, MAGIC, sizeof(MAGIC)) != 0 ||
            header.version != VERSION) {
            if (comm->rank() == 0) fprintf(stderr, "Checkpoint: %s is not a checkpoint of this version\n", name);
            err = 1;
        } else if (header.hash != 0 && header.hash != header_hash(header)) {
            if (comm->rank() == 0) fprintf(stderr, "Checkpoint: the header of %s is damaged\n", name);
            err = 1;
        } else if (int(header.n_ranks) != comm->size()) {
            if (comm->rank() == 0) {
                fprintf(stderr, "Checkpoint: %s was written on %u ranks, this run has %d\n", name, header.n_ranks, comm->size());
            }
            err = 1;
        } else if (header.real_bytes != sizeof(real_t)) {
            if (comm->rank() == 0) fprintf(stderr, "Checkpoint: %s holds %u-byte reals, this build %zu\n", name, header.real_bytes, sizeof(real_t));
            err = 1;
        } else {
            err = impl.pf->read_at(int64_t(sizeof(FileHeader) + comm->rank() * sizeof(SegmentEntry)), &entry, sizeof(entry)) !=
                  SMESH_SUCCESS;
        }

        // This rank's index.
        SegmentHead       head = {0, 0};
        std::vector<char> index;
        if (!err) err = impl.pf->read_at(entry.offset, &head, sizeof(head)) != SMESH_SUCCESS;
        if (!err && (int64_t(head.index_bytes) > entry.bytes || head.index_bytes < sizeof(head))) err = 1;
        if (!err) {
            index.resize(size_t(head.index_bytes));
            err = impl.pf->read_at(entry.offset, index.data(), int64_t(index.size())) != SMESH_SUCCESS;
        }
        if (!err) {
            const char *p   = index.data() + sizeof(SegmentHead);
            const char *end = index.data() + index.size();
            for (uint64_t i = 0; i < head.n_sections && !err; ++i) {
                SectionEntry e;
                if (p + sizeof(e) > end) {
                    err = 1;
                    break;
                }
                memcpy(&e, p, sizeof(e));
                p += sizeof(e);
                if (p + e.name_bytes > end || int64_t(e.offset + e.bytes) > entry.bytes) {
                    err = 1;
                    break;
                }
                Impl::Section s;
                s.name.assign(p, e.name_bytes);
                s.kind   = e.kind;
                s.bytes  = e.bytes;
                s.offset = e.offset;
                s.hash   = e.hash;
                impl.sections.push_back(std::move(s));
                p += align_up(int64_t(e.name_bytes), 8);
            }
            if (err) fprintf(stderr, "Checkpoint: rank %d: the index of %s is damaged\n", comm->rank(), name);
        }
        if (agree(*comm, err) != SFEM_SUCCESS) return nullptr;

        impl.step           = header.step;
        impl.t              = real_t(header.t);
        impl.segment_offset = entry.offset;
        return c;
    }

    int64_t            Checkpoint::step() const { return impl_->step; }
    real_t             Checkpoint::t() const { return impl_->t; }
    const smesh::Path &Checkpoint::file() const { return impl_->file; }

    bool Checkpoint::has(const std::string &name) const { return impl_->find(name) >= 0; }

    size_t Checkpoint::bytes(const std::string &name) const {
        const int i = impl_->find(name);
        return i < 0 ? 0 : size_t(impl_->sections[size_t(i)].bytes);
    }

    int Checkpoint::get_bytes(const std::string &name, void *const data, const size_t bytes, const MemorySpace space) const {
        auto     &impl = *impl_;
        const int i    = impl.find(name);
        if (impl.writing || !impl.pf) {
            fprintf(stderr, "Checkpoint: %s: not a checkpoint being read\n", name.c_str());
            return SFEM_FAILURE;
        }
        if (i < 0) {
            fprintf(stderr, "Checkpoint: %s holds no section \"%s\"\n", impl.file.c_str(), name.c_str());
            return SFEM_FAILURE;
        }
        const auto &s = impl.sections[size_t(i)];
        if (s.kind != BYTES || s.bytes != bytes) {
            fprintf(stderr, "Checkpoint: the section \"%s\" holds %" PRIu64 " bytes, %zu expected\n", name.c_str(), s.bytes, bytes);
            return SFEM_FAILURE;
        }
        std::vector<char> staging;
        void             *host = data;
        if (on_device(space)) {
            staging.resize(bytes);
            host = staging.data();
        }
        if (bytes && impl.pf->read_at(impl.segment_offset + int64_t(s.offset), host, int64_t(bytes)) != SMESH_SUCCESS) {
            fprintf(stderr, "Checkpoint: reading \"%s\" from %s failed\n", name.c_str(), impl.file.c_str());
            return SFEM_FAILURE;
        }
        if (hash_bytes(host, bytes) != s.hash) {
            fprintf(stderr, "Checkpoint: the section \"%s\" of %s is damaged\n", name.c_str(), impl.file.c_str());
            return SFEM_FAILURE;
        }
        if (on_device(space)) host_to_device_bytes(host, data, bytes);
        return SFEM_SUCCESS;
    }

    int Checkpoint::get_numbers(const std::string &name, std::map<std::string, double> &numbers) const {
        auto     &impl = *impl_;
        const int i    = impl.find(name);
        if (impl.writing || !impl.pf || i < 0 || impl.sections[size_t(i)].kind != NUMBERS) {
            fprintf(stderr, "Checkpoint: %s holds no numbers \"%s\"\n", impl.file.c_str(), name.c_str());
            return SFEM_FAILURE;
        }
        const auto       &s = impl.sections[size_t(i)];
        std::vector<char> b(size_t(s.bytes));
        if (impl.pf->read_at(impl.segment_offset + int64_t(s.offset), b.data(), int64_t(b.size())) != SMESH_SUCCESS ||
            hash_bytes(b.data(), b.size()) != s.hash) {
            fprintf(stderr, "Checkpoint: the numbers \"%s\" of %s are damaged\n", name.c_str(), impl.file.c_str());
            return SFEM_FAILURE;
        }
        const char *p   = b.data();
        const char *end = p + b.size();
        uint64_t    count = 0;
        if (p + sizeof(count) > end) return SFEM_FAILURE;
        memcpy(&count, p, sizeof(count));
        p += sizeof(count);
        for (uint64_t k = 0; k < count; ++k) {
            uint32_t length = 0;
            if (p + sizeof(length) > end) return SFEM_FAILURE;
            memcpy(&length, p, sizeof(length));
            p += sizeof(length);
            if (p + length + sizeof(double) > end) return SFEM_FAILURE;
            std::string key(p, length);
            p += length;
            double v = 0;
            memcpy(&v, p, sizeof(v));
            p += sizeof(v);
            numbers[key] = v;
        }
        return SFEM_SUCCESS;
    }

    uint64_t checkpoint_hash(const void *const data, const size_t bytes) { return hash_bytes(data, bytes); }

    int checkpoint_number(const std::map<std::string, double> &numbers, const char *const name, double *const value) {
        auto it = numbers.find(name);
        if (it == numbers.end()) {
            fprintf(stderr, "Checkpoint: no number \"%s\"\n", name);
            return SFEM_FAILURE;
        }
        *value = it->second;
        return SFEM_SUCCESS;
    }

}  // namespace sfem
