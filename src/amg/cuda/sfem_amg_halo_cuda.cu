#include "sfem_amg_halo_cuda.cuh"

#include <algorithm>

#include "sfem_amg_cuda.hpp"
#include "sfem_fresh_buffer.hpp"
#include "smesh_exchange.hpp"

namespace sfem {

    namespace {

        __global__ void row_lengths_kernel(const ptrdiff_t      n,
                                           const idx_t *const   list,
                                           const ptrdiff_t      first,
                                           const count_t *const rowptr,
                                           count_t *const       lengths) {
            SFEM_THREAD_ITEM(k, n);
            const ptrdiff_t i = first + (list ? ptrdiff_t(list[k]) : k);
            lengths[k]        = rowptr[i + 1] - rowptr[i];
        }

        constexpr int ROW_THREADS = 32;

        // A listed row per block, from the matrix to its place in the message, or back.
        template <typename T, bool PACK>
        __global__ void move_rows_kernel(const idx_t *const   list,
                                         const ptrdiff_t      first,
                                         const count_t *const rowptr,
                                         const count_t *const place,
                                         const int            entries,
                                         T *const             data,
                                         T *const             message) {
            const ptrdiff_t k    = blockIdx.x;
            const ptrdiff_t i    = first + list[k];
            const ptrdiff_t n    = ptrdiff_t(rowptr[i + 1] - rowptr[i]) * entries;
            T *const        row  = &data[ptrdiff_t(rowptr[i]) * entries];
            T *const        sent = &message[ptrdiff_t(place[k]) * entries];
            for (ptrdiff_t e = threadIdx.x; e < n; e += blockDim.x) {
                if constexpr (PACK) {
                    sent[e] = row[e];
                } else {
                    row[e] = sent[e];
                }
            }
        }

        template <typename T, bool PACK>
        void move_rows(const cudaStream_t         s,
                       const SharedBuffer<idx_t> &list,
                       const ptrdiff_t            first,
                       const count_t *const       rowptr,
                       const count_t *const       place,
                       const int                  entries,
                       T *const                   data,
                       uint8_t *const             message) {
            if (list->size() == 0) return;
            constexpr auto kernel = move_rows_kernel<T, PACK>;
            kernel<<<int(list->size()), ROW_THREADS, 0, s>>>(
                    list->data(), first, rowptr, place, entries, data, reinterpret_cast<T *>(message));
            SFEM_CHECK_LAUNCH(s);
        }

        struct Elsewhere {
            idx_t                 first, end;
            SFEM_HOST_DEVICE bool operator()(const idx_t c) const { return c < first || c >= end; }
        };

        // The number on this rank of coarse node c: `ghosts` ascend.
        struct Numbers {
            idx_t        first, end;
            const idx_t *ghosts;
            idx_t        n_ghosts;

            __device__ idx_t operator()(const idx_t c) const {
                if (c >= first && c < end) return c - first;
                idx_t lo = 0, hi = n_ghosts;
                while (lo < hi) {
                    const idx_t mid = lo + (hi - lo) / 2;
                    if (ghosts[mid] < c) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                return end - first + lo;
            }
        };

        __global__ void number_kernel(const ptrdiff_t n, const Numbers number, idx_t *const colidx) {
            SFEM_THREAD_ITEM(k, n);
            colidx[k] = number(colidx[k]);
        }

        // Entry e of each block of a row, a row's owned columns before the others: they follow each other.
        __global__ void number_rows_kernel(const ptrdiff_t      n,
                                           const int            entries,
                                           const Numbers        number,
                                           const count_t *const rowptr,
                                           const idx_t *const   from_colidx,
                                           const float *const   from,
                                           idx_t *const         colidx,
                                           float *const         values) {
            SFEM_THREAD_ITEM(item, n * entries);
            const ptrdiff_t i     = item / entries;
            const int       e     = int(item % entries);
            const count_t   begin = rowptr[i], end = rowptr[i + 1];
            const auto      place = [=](const idx_t c) {
                count_t lo = begin, hi = end;
                while (lo < hi) {
                    const count_t mid = lo + (hi - lo) / 2;
                    if (from_colidx[mid] < c) {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                return lo;
            };
            const count_t own = place(number.first), after = place(number.end);
            for (count_t k = begin; k < end; ++k) {
                const count_t to = k >= after ? k : (k >= own ? k - (own - begin) : k + (after - own));
                if (e == 0) colidx[to] = number(from_colidx[k]);
                values[ptrdiff_t(to) * entries + e] = from[ptrdiff_t(k) * entries + e];
            }
        }

        SharedBuffer<idx_t> on_device(const SharedBuffer<idx_t> &list) {
            return list->size() ? smesh::to_device(list) : smesh::create_device_buffer<idx_t>(0);
        }

        void room_for(const cudaStream_t s, SharedBuffer<uint8_t> &buffer, const ptrdiff_t size) {
            if (buffer && ptrdiff_t(buffer->size()) >= size) return;
            SFEM_CUDA_CHECK(cudaStreamSynchronize(s));  // the last message may still be read
            buffer = nullptr;
            buffer = smesh::create_device_buffer<uint8_t>(size);
        }

    }  // namespace

    DeviceGhostRows::DeviceGhostRows(const std::shared_ptr<DeviceWork> &work,
                                     const std::shared_ptr<AMGHalo>    &halo,
                                     DeviceMessages                    &messages)
        : work_(work),
          halo_(halo),
          messages_(messages),
          sends_(on_device(halo->lists().sends)),
          receives_(on_device(halo->lists().receives)) {}

    bool DeviceGhostRows::all_ranks(const bool here) const { return halo_->comm()->max(int(!here)) == 0; }

    SharedBuffer<count_t> DeviceGhostRows::with_ghosts(const SharedBuffer<count_t> &rowptr, const Keep keep) {
        const cudaStream_t s = work_->stream();
        const ptrdiff_t    n = halo_->owned(), local = halo_->local();
        room_for(s, messages_.lengths, local * sizeof(count_t));
        count_t *const lengths = reinterpret_cast<count_t *>(messages_.lengths->data());
        SFEM_LAUNCH_ITEMS(row_lengths_kernel, n, s, n, nullptr, ptrdiff_t(0), rowptr->data(), lengths);
        halo_->gather(lengths, 1, EXECUTION_SPACE_DEVICE);
        rowptr_        = d_buffer<count_t>(work_, keep, local + 1);
        entries_       = d_row_pointers(work_, local, lengths, rowptr_);
        owned_entries_ = work_->read(&rowptr_->data()[n]);

        const auto places = [&](const SharedBuffer<idx_t>    &list,
                                const ptrdiff_t               first,
                                const std::vector<ptrdiff_t> &of_rank,
                                std::vector<ptrdiff_t>       &at) {
            const ptrdiff_t rows    = list->size();
            const auto      counts  = work_->buffer<count_t>(rows);
            auto            ret     = work_->buffer<count_t>(rows + 1);
            const auto      on_host = create_host_buffer<count_t>(rows + 1);
            SFEM_LAUNCH_ITEMS(row_lengths_kernel, rows, s, rows, list->data(), first, rowptr_->data(), counts->data());
            d_row_pointers(work_, rows, counts->data(), ret);
            SFEM_CUDA_CHECK(
                    cudaMemcpyAsync(on_host->data(), ret->data(), (rows + 1) * sizeof(count_t), cudaMemcpyDeviceToHost, s));
            SFEM_CUDA_CHECK(cudaStreamSynchronize(s));
            at.resize(of_rank.size());
            for (size_t r = 0; r < of_rank.size(); ++r) at[r] = on_host->data()[of_rank[r]];
            return ret;
        };
        out_ = places(sends_, 0, halo_->lists().to, to_);
        in_  = places(receives_, n, halo_->lists().from, from_);
        return rowptr_;
    }

    template <typename T>
    void DeviceGhostRows::gather(T *const data, const int entries) {
        SFEM_TRACE_SCOPE("DeviceGhostRows::gather");
        const cudaStream_t s     = work_->stream();
        const size_t       unit  = entries * sizeof(T);
        const auto         bytes = [unit](std::vector<ptrdiff_t> at) {
            for (auto &a : at) a *= unit;
            return at;
        };
        const auto to = bytes(to_), from = bytes(from_);
        room_for(s, messages_.out, to.back());
        room_for(s, messages_.in, from.back());
        move_rows<T, true>(s, sends_, 0, rowptr_->data(), out_->data(), entries, data, messages_.out->data());
        SFEM_CUDA_CHECK(cudaStreamSynchronize(s));  // before MPI reads it

        const auto device_bytes = [](const SharedBuffer<uint8_t> &b) { return reinterpret_cast<char *>(b->data()); };
        if (smesh::Exchange::mpi_takes_device_memory()) {
            halo_->exchange(device_bytes(messages_.out), to, device_bytes(messages_.in), from);
        } else {
            const auto out = create_fresh_buffer<uint8_t>(to.back()), in = create_fresh_buffer<uint8_t>(from.back());
            SFEM_CUDA_CHECK(cudaMemcpyAsync(out->data(), messages_.out->data(), to.back(), cudaMemcpyDeviceToHost, s));
            SFEM_CUDA_CHECK(cudaStreamSynchronize(s));
            halo_->exchange(reinterpret_cast<const char *>(out->data()), to, reinterpret_cast<char *>(in->data()), from);
            SFEM_CUDA_CHECK(cudaMemcpyAsync(messages_.in->data(), in->data(), from.back(), cudaMemcpyHostToDevice, s));
            SFEM_CUDA_CHECK(cudaStreamSynchronize(s));  // `in` is about to go
        }
        move_rows<T, false>(s, receives_, halo_->owned(), rowptr_->data(), in_->data(), entries, data, messages_.in->data());
    }

    template void DeviceGhostRows::gather(idx_t *const, const int);
    template void DeviceGhostRows::gather(float *const, const int);

    std::shared_ptr<AMGHalo> d_number_columns(const std::shared_ptr<DeviceWork>   &work,
                                              const std::shared_ptr<Communicator> &comm,
                                              const ptrdiff_t *const               offsets,
                                              AMGMatrix                           &P,
                                              std::shared_ptr<AMGMatrix>          &C) {
        SFEM_TRACE_SCOPE("amg::d_number_columns");
        const cudaStream_t s     = work->stream();
        const int          ranks = comm->size();
        const idx_t        first = idx_t(offsets[comm->rank()]), end = idx_t(offsets[comm->rank() + 1]);
        const ptrdiff_t    nc = end - first, in_P = P.col_idx->size(), in_C = C->col_idx->size();

        // The other ranks' columns, each once, ascending.
        const auto      count = work->buffer<int>(1);
        const auto      seen = work->buffer<idx_t>(in_P + in_C), sorted = work->buffer<idx_t>(in_P + in_C);
        const Elsewhere elsewhere{first, end};
        ptrdiff_t       n = 0;
        for (const auto *const A : {&P, C.get()}) {
            const ptrdiff_t nnz = A->col_idx->size();
            if (nnz == 0) continue;
            work->run([&](void *const storage, size_t &bytes) {
                return cub::DeviceSelect::If(
                        storage, bytes, A->col_idx->data(), seen->data() + n, count->data(), (int)nnz, elsewhere, s);
            });
            n += work->read(count->data());
        }
        ptrdiff_t n_ghosts = 0;
        if (n > 0) {
            work->run([&](void *const storage, size_t &bytes) {
                return cub::DeviceRadixSort::SortKeys(storage, bytes, seen->data(), sorted->data(), (int)n, 0, 31, s);
            });
            work->run([&](void *const storage, size_t &bytes) {
                return cub::DeviceSelect::Unique(storage, bytes, sorted->data(), seen->data(), count->data(), (int)n, s);
            });
            n_ghosts = work->read(count->data());
        }
        auto ghosts = create_host_buffer<idx_t>(n_ghosts);
        if (n_ghosts > 0) {
            SFEM_CUDA_CHECK(cudaMemcpyAsync(ghosts->data(), seen->data(), n_ghosts * sizeof(idx_t), cudaMemcpyDeviceToHost, s));
            SFEM_CUDA_CHECK(cudaStreamSynchronize(s));
        }
        auto owner = create_host_buffer<int>(n_ghosts);
        auto there = create_host_buffer<idx_t>(n_ghosts);
        for (ptrdiff_t g = 0; g < n_ghosts; ++g) {
            const int r      = int(std::upper_bound(offsets, offsets + ranks + 1, ptrdiff_t(ghosts->data()[g])) - offsets) - 1;
            owner->data()[g] = r;
            there->data()[g] = idx_t(ghosts->data()[g] - offsets[r]);
        }

        const Numbers number{first, end, seen->data(), idx_t(n_ghosts)};
        const int     entries = C->row_block_size() * C->col_block_size();
        const auto    colidx  = smesh::create_device_buffer<idx_t>(in_C);
        const auto    values  = smesh::create_device_buffer<float>(in_C * entries);
        SFEM_LAUNCH_ITEMS(number_kernel, in_P, s, in_P, number, P.col_idx->data());
        SFEM_LAUNCH_ITEMS(number_rows_kernel,
                          nc * entries,
                          s,
                          nc,
                          entries,
                          number,
                          C->row_ptr->data(),
                          C->col_idx->data(),
                          C->values->data(),
                          colidx->data(),
                          values->data());
        P.block_cols_ = nc + n_ghosts;
        C             = d_amg_matrix(nc, nc + n_ghosts, C->row_block_size(), C->col_block_size(), C->row_ptr, colidx, values);
        return AMGHalo::create(comm, nc, owner, there);
    }

}  // namespace sfem
