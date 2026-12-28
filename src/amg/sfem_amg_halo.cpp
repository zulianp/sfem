#include "sfem_amg_halo.hpp"

#include <algorithm>
#include <climits>
#include <vector>

#include "sfem_FunctionSpace.hpp"
#include "sfem_execution_context.hpp"
#include "sfem_fresh_buffer.hpp"
#include "smesh_exchange.hpp"
#include "smesh_mesh.hpp"

#ifdef SMESH_ENABLE_MPI
#include <mpi.h>
#endif

namespace sfem {

    class AMGHalo::Impl {
    public:
        std::shared_ptr<Communicator>    comm;
        std::shared_ptr<smesh::Exchange> exchange;
        std::shared_ptr<smesh::Exchange> device_exchange;  // from the first gather there on
        SharedBuffer<int>                owners;           // of the owned nodes and the ghosts
        bool                             ordered{true};    // the ghosts by their owners, on every rank
        ptrdiff_t                        owned{0};
        SharedBuffer<ptrdiff_t>          offsets;
        SharedBuffer<idx_t>              ghosts;
        Lists                            lists;

        template <typename T, class Sent>
        void gather_rows(const count_t *const rowptr, T *const data, const int entries, const Sent &sent) const;

        std::shared_ptr<smesh::Exchange> create_exchange(const ExecutionSpace es) const;
    };

    SharedBuffer<ptrdiff_t> coarse_offsets(const Communicator &comm, const ptrdiff_t here) {
        auto ret = create_host_buffer<ptrdiff_t>(comm.size() + 1);
        comm.allgather(&here, ret->data() + 1, 1);
        for (int r = 0; r < comm.size(); ++r) ret->data()[r + 1] += ret->data()[r];
        return ret;
    }

    AMGHalo::AMGHalo() : impl_(std::make_unique<Impl>()) {}
    AMGHalo::~AMGHalo() = default;

    const std::shared_ptr<Communicator> &AMGHalo::comm() const { return impl_->comm; }
    ptrdiff_t                            AMGHalo::owned() const { return impl_->owned; }
    ptrdiff_t                            AMGHalo::local() const { return impl_->owned + ptrdiff_t(impl_->ghosts->size()); }
    const ptrdiff_t                     *AMGHalo::offsets() const { return impl_->offsets->data(); }
    const idx_t                         *AMGHalo::ghosts() const { return impl_->ghosts->data(); }
    int                   AMGHalo::owner(const ptrdiff_t g) const { return impl_->owners->data()[impl_->owned + g]; }
    const AMGHalo::Lists &AMGHalo::lists() const { return impl_->lists; }

#ifdef SMESH_ENABLE_MPI

    namespace {
        void check(const int status) {
            if (status != MPI_SUCCESS) SFEM_ERROR("AMGHalo: MPI error %d\n", status);
        }

        // One message to and from each rank there is something for: `sends` from to[r] ... to[r + 1], times `bytes`.
        void messages(MPI_Comm                      comm,
                      const std::vector<ptrdiff_t> &to,
                      const char *const             send,
                      const std::vector<ptrdiff_t> &from,
                      char *const                   receive) {
            constexpr int            TAG   = 7313;
            const int                ranks = int(to.size()) - 1;
            std::vector<MPI_Request> requests;
            requests.reserve(2 * ranks);
            const auto size = [](const std::vector<ptrdiff_t> &at, const int r) {
                const ptrdiff_t n = at[r + 1] - at[r];
                if (n > INT_MAX) SFEM_ERROR("AMGHalo: a message of %td bytes\n", n);
                return int(n);
            };
            for (int r = 0; r < ranks; ++r) {
                if (const int n = size(from, r))
                    check(MPI_Irecv(receive + from[r], n, MPI_BYTE, r, TAG, comm, &requests.emplace_back()));
            }
            for (int r = 0; r < ranks; ++r) {
                if (const int n = size(to, r))
                    check(MPI_Isend(send + to[r], n, MPI_BYTE, r, TAG, comm, &requests.emplace_back()));
            }
            check(MPI_Waitall(int(requests.size()), requests.data(), MPI_STATUSES_IGNORE));
        }

        std::vector<ptrdiff_t> times(std::vector<ptrdiff_t> at, const ptrdiff_t factor) {
            for (auto &a : at) a *= factor;
            return at;
        }
    }  // namespace

    std::shared_ptr<AMGHalo> AMGHalo::create(const std::shared_ptr<Communicator> &comm,
                                             const ptrdiff_t                      owned,
                                             const SharedBuffer<int>             &owner,
                                             const SharedBuffer<idx_t>           &number) {
        SFEM_TRACE_SCOPE("AMGHalo::create");
        std::shared_ptr<AMGHalo> ret(new AMGHalo());
        auto                    &impl  = *ret->impl_;
        const int                ranks = comm->size();
        const ptrdiff_t          n     = owner->size();
        impl.comm                      = comm;
        impl.owned                     = owned;
        impl.offsets                   = coarse_offsets(*comm, owned);
        if (impl.offsets->data()[ranks] > ptrdiff_t(INT_MAX)) {
            SFEM_ERROR("AMGHalo: %td nodes, more than their numbers hold\n", impl.offsets->data()[ranks]);
        }

        impl.lists.from.assign(ranks + 1, 0);
        impl.lists.to.assign(ranks + 1, 0);
        for (ptrdiff_t k = 0; k < n; ++k) ++impl.lists.from[owner->data()[k] + 1];
        std::vector<ptrdiff_t> asked(impl.lists.from.begin() + 1, impl.lists.from.end()), given(ranks);
        check(MPI_Alltoall(asked.data(), 1, MPI_AINT, given.data(), 1, MPI_AINT, comm->get()));
        for (int r = 0; r < ranks; ++r) {
            impl.lists.from[r + 1] += impl.lists.from[r];
            impl.lists.to[r + 1] = impl.lists.to[r] + given[r];
        }
        impl.lists.receives = create_host_buffer<idx_t>(n);
        impl.lists.sends    = create_host_buffer<idx_t>(impl.lists.to[ranks]);
        impl.ghosts   = create_host_buffer<idx_t>(n);
        auto numbers  = create_host_buffer<idx_t>(n);
        auto next           = impl.lists.from;
        bool ordered  = true;
        for (ptrdiff_t k = 0; k < n; ++k) {
            const int       r         = owner->data()[k];
            const ptrdiff_t at        = next[r]++;
            impl.lists.receives->data()[at] = idx_t(k);
            numbers->data()[at]       = number->data()[k];
            impl.ghosts->data()[k]    = idx_t(impl.offsets->data()[r] + number->data()[k]);
            ordered                   = ordered && at == k;
        }
        messages(comm->get(),
                 times(impl.lists.from, sizeof(idx_t)),
                 reinterpret_cast<const char *>(numbers->data()),
                 times(impl.lists.to, sizeof(idx_t)),
                 reinterpret_cast<char *>(impl.lists.sends->data()));

        impl.ordered = comm->max(int(!ordered)) == 0;
        impl.owners  = create_host_buffer<int>(owned + n);
        std::fill(impl.owners->data(), impl.owners->data() + owned, comm->rank());
        std::copy(owner->data(), owner->data() + n, impl.owners->data() + owned);
        impl.exchange = impl.create_exchange(EXECUTION_SPACE_HOST);
        return ret;
    }

    std::shared_ptr<smesh::Exchange> AMGHalo::Impl::create_exchange(const ExecutionSpace es) const {
        // Ghosts in the order of their owners arrive in place.
        using Scope = smesh::Exchange::ExchangeScope;
        return smesh::Exchange::create(comm,
                                       ordered ? Scope::GhostsOnly : Scope::GhostsAndAura,
                                       ptrdiff_t(owners->size()),
                                       owned,
                                       owners->data(),
                                       offsets->data(),
                                       ghosts->data(),
                                       es);
    }

    std::shared_ptr<AMGHalo> AMGHalo::create(const FunctionSpace &space) {
        auto &fs   = const_cast<FunctionSpace &>(space);
        auto  mesh = fs.mesh();
        auto  comm = mesh->comm();
        if (comm->size() == 1 || !mesh->is_distributed()) return nullptr;
        const ptrdiff_t n = fs.n_dofs() / fs.block_size(), owned = fs.n_dofs_owned() / fs.block_size();
        auto            owner  = create_host_buffer<int>(n);
        auto            number = create_host_buffer<idx_t>(n);
        for (ptrdiff_t i = 0; i < owned; ++i) {
            owner->data()[i]  = comm->rank();
            number->data()[i] = idx_t(i);
        }
        const auto exchange =
                smesh::Exchange::create_nodal(mesh, smesh::Exchange::ExchangeScope::GhostsAndAura, EXECUTION_SPACE_HOST);
        if (!exchange || exchange->gather(owner->data(), 1) != SMESH_SUCCESS ||
            exchange->gather(number->data(), 1) != SMESH_SUCCESS) {
            SFEM_ERROR("AMGHalo: the space's exchange failed\n");
        }
        auto ghost_owner  = create_host_buffer<int>(n - owned);
        auto ghost_number = create_host_buffer<idx_t>(n - owned);
        std::copy(owner->data() + owned, owner->data() + n, ghost_owner->data());
        std::copy(number->data() + owned, number->data() + n, ghost_number->data());
        return create(comm, owned, ghost_owner, ghost_number);
    }

    template <typename T>
    void AMGHalo::gather(T *const x, const int block_size, const ExecutionSpace es) const {
        SFEM_TRACE_SCOPE("AMGHalo::gather");
        auto &exchange = es == EXECUTION_SPACE_DEVICE ? impl_->device_exchange : impl_->exchange;
        if (!exchange) exchange = impl_->create_exchange(es);
        void *const stream = es == EXECUTION_SPACE_DEVICE ? ExecutionContext(es).stream() : nullptr;
        if (exchange->gather_begin(x, ptrdiff_t(block_size), stream) != SMESH_SUCCESS ||
            exchange->gather_wait() != SMESH_SUCCESS) {
            SFEM_ERROR("AMGHalo: gather failed\n");
        }
    }

    // `sent` maps an entry of `data` to what its receiver gets.
    template <typename T, class Sent>
    void AMGHalo::Impl::gather_rows(const count_t *const rowptr, T *const data, const int entries, const Sent &sent) const {
        const int       ranks    = comm->size();
        const auto     &receives = lists.receives, &sends = lists.sends;
        const ptrdiff_t n_out = sends->size(), n_in = receives->size();
        // Where the rows of a list, one after the other, begin.
        const auto places = [&](const SharedBuffer<idx_t> &list, const ptrdiff_t first) {
            auto ret = create_host_buffer<ptrdiff_t>(list->size() + 1);
            for (size_t k = 0; k < list->size(); ++k) {
                const ptrdiff_t row = first + list->data()[k];
                ret->data()[k + 1]  = ret->data()[k] + ptrdiff_t(rowptr[row + 1] - rowptr[row]) * entries;
            }
            return ret;
        };
        const auto bytes = [&](const std::vector<ptrdiff_t> &of_rank, const SharedBuffer<ptrdiff_t> &place) {
            std::vector<ptrdiff_t> ret(ranks + 1);
            for (int r = 0; r <= ranks; ++r) ret[r] = place->data()[of_rank[r]] * ptrdiff_t(sizeof(T));
            return ret;
        };
        SharedBuffer<ptrdiff_t> out, in;
        SharedBuffer<T>         send, receive;  // `receive` only for ghosts that are not in the order they arrive in
#pragma omp single copyprivate(out, in, send, receive)
        {
            out  = places(sends, 0);
            in   = places(receives, owned);
            send = create_fresh_buffer<T>(out->data()[n_out]);
            if (!ordered) receive = create_fresh_buffer<T>(in->data()[n_in]);
        }
#pragma omp for schedule(static)
        for (ptrdiff_t k = 0; k < n_out; ++k) {
            const T *const row = &data[ptrdiff_t(rowptr[sends->data()[k]]) * entries];
            std::transform(row, row + (out->data()[k + 1] - out->data()[k]), &send->data()[out->data()[k]], sent);
        }
#pragma omp master
        messages(comm->get(),
                 bytes(lists.to, out),
                 reinterpret_cast<const char *>(send->data()),
                 bytes(lists.from, in),
                 reinterpret_cast<char *>(ordered ? &data[ptrdiff_t(rowptr[owned]) * entries] : receive->data()));
#pragma omp barrier
        if (ordered) return;
#pragma omp for schedule(static)
        for (ptrdiff_t k = 0; k < n_in; ++k) {
            const T *const row = &receive->data()[in->data()[k]];
            std::copy(row,
                      row + (in->data()[k + 1] - in->data()[k]),
                      &data[ptrdiff_t(rowptr[owned + receives->data()[k]]) * entries]);
        }
    }

    template <typename T>
    void AMGHalo::gather_rows(const count_t *const rowptr, T *const data, const int entries) const {
        impl_->gather_rows(rowptr, data, entries, [](const T value) { return value; });
    }

    void AMGHalo::exchange(const char *const             send,
                           const std::vector<ptrdiff_t> &to,
                           char *const                   receive,
                           const std::vector<ptrdiff_t> &from) const {
        messages(impl_->comm->get(), to, send, from, receive);
    }

    AMGNodes AMGHalo::gather_columns(const count_t *const rowptr, idx_t *const colidx, const AMGNodes &nodes) const {
        SFEM_TRACE_SCOPE("AMGHalo::gather_columns");
        const idx_t *const number = nodes.number->data();
#pragma omp parallel
        impl_->gather_rows(rowptr, colidx, 1, [number](const idx_t place) { return number[place]; });
        const count_t      own    = rowptr[owned()];
        const auto         ret    = nodes.with(rowptr[local()] - own, &colidx[own]);
        const auto         places = nodes.places_in(ret);
        const idx_t *const to     = places->data();
#pragma omp parallel for schedule(static)
        for (count_t k = 0; k < own; ++k) colidx[k] = to[colidx[k]];
        return ret;
    }

#else

    std::shared_ptr<AMGHalo> AMGHalo::create(const std::shared_ptr<Communicator> &,
                                             const ptrdiff_t,
                                             const SharedBuffer<int> &,
                                             const SharedBuffer<idx_t> &) {
        SFEM_ERROR("AMGHalo: a build without MPI\n");
        return nullptr;
    }
    std::shared_ptr<AMGHalo> AMGHalo::create(const FunctionSpace &) { return nullptr; }

    template <typename T>
    void AMGHalo::gather(T *const, const int, const ExecutionSpace) const {}
    template <typename T>
    void     AMGHalo::gather_rows(const count_t *const, T *const, const int) const {}
    AMGNodes AMGHalo::gather_columns(const count_t *const, idx_t *const, const AMGNodes &nodes) const { return nodes; }
    void AMGHalo::exchange(const char *const, const std::vector<ptrdiff_t> &, char *const, const std::vector<ptrdiff_t> &) const {
    }

#endif

    template void AMGHalo::gather(int *const, const int, const ExecutionSpace) const;
    template void AMGHalo::gather(float *const, const int, const ExecutionSpace) const;
    template void AMGHalo::gather(double *const, const int, const ExecutionSpace) const;
    template void AMGHalo::gather_rows(const count_t *const, int *const, const int) const;
    template void AMGHalo::gather_rows(const count_t *const, float *const, const int) const;

    AMGNodes AMGNodes::create(const ptrdiff_t first_number, const ptrdiff_t owned) {
        AMGNodes ret{create_host_buffer<idx_t>(owned), 0};
        for (ptrdiff_t c = 0; c < owned; ++c) ret.number->data()[c] = idx_t(first_number + c);
        return ret;
    }

    AMGNodes AMGNodes::with(const ptrdiff_t n, idx_t *const numbers) const {
        const idx_t *const have = number->data();
        std::vector<idx_t> more;
        const auto         sort = [](std::vector<idx_t> &v) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
        };
#pragma omp parallel
        {
            std::vector<idx_t> mine;
#pragma omp for schedule(static) nowait
            for (ptrdiff_t k = 0; k < n; ++k) {
                if (numbers[k] != SFEM_IDX_INVALID && !std::binary_search(have, have + size(), numbers[k]))
                    mine.push_back(numbers[k]);
            }
            sort(mine);
#pragma omp critical(sfem_amg_nodes)
            more.insert(more.end(), mine.begin(), mine.end());
        }
        sort(more);

        AMGNodes     ret{create_host_buffer<idx_t>(size() + ptrdiff_t(more.size())), 0};
        idx_t *const to = ret.number->data();
        ptrdiff_t    at = 0;
        size_t       m  = 0;
        for (ptrdiff_t k = 0; k < size(); ++k) {
            while (m < more.size() && more[m] < have[k]) to[at++] = more[m++];
            if (k == first) ret.first = at;
            to[at++] = have[k];
        }
        while (m < more.size()) to[at++] = more[m++];
#pragma omp parallel for schedule(static)
        for (ptrdiff_t k = 0; k < n; ++k) {
            if (numbers[k] != SFEM_IDX_INVALID) numbers[k] = idx_t(std::lower_bound(to, to + ret.size(), numbers[k]) - to);
        }
        return ret;
    }

    SharedBuffer<idx_t> AMGNodes::places_in(const AMGNodes &larger) const {
        auto               ret = create_host_buffer<idx_t>(size());
        const idx_t *const in  = larger.number->data();
        idx_t              at  = 0;
        for (ptrdiff_t k = 0; k < size(); ++k) {
            while (in[at] < number->data()[k]) ++at;
            ret->data()[k] = at;
        }
        return ret;
    }

}  // namespace sfem
