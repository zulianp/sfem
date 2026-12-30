#include "sfem_joined_nodes.hpp"

#include <algorithm>
#include <utility>
#include <vector>

#include "sfem_API.hpp"
#include "sfem_affine_aggregation.hpp"
#include "sfem_fresh_buffer.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_amg_cuda.hpp"
#include "sfem_joined_nodes_cuda.hpp"
#endif

namespace sfem {

    namespace {

        std::vector<StrongPair> strong_pairs(const AMGMatrix &A, const float *const inverse) {
            const ptrdiff_t      n      = ptrdiff_t(A.row_ptr->size()) - 1;
            const int            b      = A.block_size();
            const count_t *const rowptr = A.row_ptr->data();
            const idx_t *const   colidx = A.col_idx->data();
            const float *const   values = A.values->data();
            const auto           first  = create_fresh_buffer<count_t>(n + 1);
            count_t *const       begin  = first->data();
            const auto           of_row = [=](const ptrdiff_t i, StrongPair *const to) {
                count_t count = 0;
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const ptrdiff_t j = colidx[k];
                    if (j <= i || j >= n) continue;
                    const double c = joined_coupling2(b, &inverse[i * b * b], &values[ptrdiff_t(k) * b * b], &inverse[j * b * b]);
                    if (!(c > JoinedNodes::STRONG * JoinedNodes::STRONG)) continue;
                    if (to) to[count] = {idx_t(i), idx_t(j), c};
                    ++count;
                }
                return count;
            };
            begin[0] = 0;
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) begin[i + 1] = of_row(i, nullptr);
            for (ptrdiff_t i = 0; i < n; ++i) begin[i + 1] += begin[i];
            std::vector<StrongPair> ret(begin[n]);
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                if (begin[i + 1] > begin[i]) of_row(i, &ret[begin[i]]);
            }
            return ret;
        }

        // The strongest pairs first, as long as a group stays within its size.
        std::shared_ptr<JoinedNodes> group(const int b, std::vector<StrongPair> &pairs) {
            constexpr int   MOST  = JoinedNodes::MOST;
            const ptrdiff_t count = ptrdiff_t(pairs.size());
            std::sort(pairs.begin(), pairs.end(), [](const StrongPair &l, const StrongPair &r) {
                if (l.coupling2 != r.coupling2) return l.coupling2 > r.coupling2;
                return l.i != r.i ? l.i < r.i : l.j < r.j;
            });
            std::vector<idx_t> node;
            node.reserve(2 * count);
            for (ptrdiff_t e = 0; e < count; ++e) node.insert(node.end(), {pairs[e].i, pairs[e].j});
            std::sort(node.begin(), node.end());
            node.erase(std::unique(node.begin(), node.end()), node.end());
            const ptrdiff_t n = ptrdiff_t(node.size());
            // The nodes of a group are a list: its first, and of each the next.
            struct Member {
                idx_t first, last, next, size;
            };
            std::vector<Member> member(n);
            for (ptrdiff_t k = 0; k < n; ++k) member[k] = {idx_t(k), idx_t(k), SFEM_IDX_INVALID, 1};
            const auto at = [&](const idx_t i) { return std::lower_bound(node.begin(), node.end(), i) - node.begin(); };
            for (ptrdiff_t e = 0; e < count; ++e) {
                const idx_t l = member[at(pairs[e].i)].first, r = member[at(pairs[e].j)].first;
                if (l == r || member[l].size + member[r].size > MOST) continue;
                for (idx_t k = r; k != SFEM_IDX_INVALID; k = member[k].next) member[k].first = l;
                member[member[l].last].next = r;
                member[l].last              = member[r].last;
                member[l].size += member[r].size;
            }
            // Those alone do not stay: of two nodes the coupling joins at least one with another.
            ptrdiff_t groups = 0, joined = 0;
            for (ptrdiff_t k = 0; k < n; ++k) {
                if (member[k].first != k || member[k].size == 1) continue;
                ++groups;
                joined += member[k].size;
            }
            auto ret   = std::make_shared<JoinedNodes>();
            ret->block = b;
            ret->nodes = create_host_buffer<idx_t>(groups * MOST);
            ret->place = create_host_buffer<idx_t>(joined);
            std::fill(ret->nodes->data(), ret->nodes->data() + groups * MOST, SFEM_IDX_INVALID);
            std::vector<std::pair<idx_t, idx_t>> places;
            places.reserve(joined);
            for (ptrdiff_t k = 0, g = 0; k < n; ++k) {
                if (member[k].first != k || member[k].size == 1) continue;
                idx_t *const all  = &ret->nodes->data()[g * MOST];
                int          size = 0;
                for (idx_t m = idx_t(k); m != SFEM_IDX_INVALID; m = member[m].next) all[size++] = node[m];
                std::sort(all, all + size);
                for (int p = 0; p < size; ++p) places.push_back({all[p], idx_t(g * MOST + p)});
                ++g;
            }
            std::sort(places.begin(), places.end());
            for (ptrdiff_t k = 0; k < joined; ++k) ret->place->data()[k] = places[k].second;
            return ret;
        }

    }  // namespace

    std::shared_ptr<JoinedNodes> join_nodes(const AMGMatrix &A, const SharedBuffer<float> &inverse_diagonal) {
        SFEM_TRACE_SCOPE("amg::join_nodes");
        const int b = A.block_size();
        if (b > 3) SFEM_ERROR("join_nodes: blocks of %d\n", b);
#ifdef SFEM_ENABLE_CUDA
        const bool device = A.values->mem_space() == smesh::MEMORY_SPACE_DEVICE;
        auto       pairs  = device ? d_strong_pairs(A, inverse_diagonal->data()) : strong_pairs(A, inverse_diagonal->data());
#else
        auto pairs = strong_pairs(A, inverse_diagonal->data());
#endif
        if (pairs.empty()) return nullptr;
        auto            ret     = group(b, pairs);
        const ptrdiff_t entries = ret->groups() * JoinedNodes::MOST * JoinedNodes::MOST * b * b;
#ifdef SFEM_ENABLE_CUDA
        if (device) {
            ret->nodes   = smesh::to_device(ret->nodes);
            ret->place   = smesh::to_device(ret->place);
            ret->inverse = d_level_buffer<float>(entries);
            ret->beside  = d_level_buffer<float>(entries);
            d_joined_inverses(A, *ret);
            hold_joined(*ret, nullptr, inverse_diagonal);
            return ret;
        }
#endif
        ret->inverse = create_host_buffer<float>(entries);
        ret->beside  = create_host_buffer<float>(entries);
#pragma omp parallel for schedule(static)
        for (ptrdiff_t g = 0; g < ret->groups(); ++g) {
            joined_inverse(b,
                           &ret->nodes->data()[g * JoinedNodes::MOST],
                           A.row_ptr->data(),
                           A.col_idx->data(),
                           A.values->data(),
                           &ret->inverse->data()[g * JoinedNodes::MOST * JoinedNodes::MOST * b * b]);
        }
        hold_joined(*ret, nullptr, inverse_diagonal);
        return ret;
    }

    void hold_joined(JoinedNodes &joined, const HeldNormals *const normals, const SharedBuffer<float> &inverse_diagonal) {
        if (normals && joined.block != 3) SFEM_ERROR("hold_joined: %d components\n", joined.block);
#ifdef SFEM_ENABLE_CUDA
        if (joined.nodes->mem_space() == smesh::MEMORY_SPACE_DEVICE) {
            return d_hold_joined(joined, normals, inverse_diagonal->data());
        }
#endif
        const ptrdiff_t entries = JoinedNodes::MOST * JoinedNodes::MOST * joined.block * joined.block;
#pragma omp parallel for schedule(static)
        for (ptrdiff_t g = 0; g < joined.groups(); ++g) {
            joined_beside(joined.block,
                          &joined.nodes->data()[g * JoinedNodes::MOST],
                          &joined.inverse->data()[g * entries],
                          normals ? normals->of_node->data() : nullptr,
                          normals ? normals->normal->data() : nullptr,
                          inverse_diagonal->data(),
                          &joined.beside->data()[g * entries]);
        }
    }

    void add_joined(const JoinedNodes  &joined,
                    const ptrdiff_t     begin,
                    const ptrdiff_t     end,
                    const real_t *const x,
                    real_t *const       y) {
        const idx_t *const nodes = joined.nodes->data(), *const place = joined.place->data();
        const idx_t *const last = place + joined.place->size();
        for (const idx_t *p = std::partition_point(place, last, [=](const idx_t at) { return nodes[at] < begin; });
             p != last && nodes[*p] < end;
             ++p) {
            add_joined_node(joined.block, nodes, *p, joined.beside->data(), x, y);
        }
    }

}  // namespace sfem
