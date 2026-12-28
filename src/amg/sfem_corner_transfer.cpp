#include "sfem_corner_transfer.hpp"

#include <algorithm>

#include "sfem_FunctionSpace.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_amg_halo.hpp"
#include "sfem_fresh_buffer.hpp"
#include "sfem_mask.hpp"
#include "smesh_sshex8.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_corner_transfer_cuda.hpp"
#include "smesh_device_buffer.hpp"
#endif

namespace sfem {

    namespace {

        // Which corners each node of an element lies between, by their places in the element.
        struct ElementCorners {
            int nodes{0};  // none: neither of order two nor linear
            int count[27]{};
            int corner[27][8]{};

            void add(const int node, const int c) { corner[node][count[node]++] = c; }
        };

        template <class Slot>
        ElementCorners hexahedron(const Slot &slot) {
            ElementCorners ret;
            ret.nodes = 27;
            for (int z = 0; z < 3; ++z) {
                for (int y = 0; y < 3; ++y) {
                    for (int x = 0; x < 3; ++x) {
                        for (int c = 0; c < 8; ++c) {
                            const int at[3] = {c & 1, (c >> 1) & 1, c >> 2};
                            // Along an axis in the middle both ends, else its own.
                            if ((x != 1 && x != 2 * at[0]) || (y != 1 && y != 2 * at[1]) || (z != 1 && z != 2 * at[2])) continue;
                            ret.add(slot(x, y, z), slot(2 * at[0], 2 * at[1], 2 * at[2]));
                        }
                    }
                }
            }
            return ret;
        }

        ElementCorners element_corners(const smesh::ElemType type, bool &second_order) {
            ElementCorners ret;
            const auto     itself = [&](const int n) {
                for (int i = 0; i < n; ++i) ret.add(i, i);
                ret.nodes = std::max(ret.nodes, n);
            };
            const auto edges = [&](const int first, const std::initializer_list<std::pair<int, int>> &list) {
                int node = first;
                for (const auto &e : list) {
                    ret.add(node, e.first);
                    ret.add(node++, e.second);
                }
                ret.nodes = node;
            };
            switch (type) {
                case smesh::TRI3:
                    itself(3);
                    return ret;
                case smesh::QUAD4:
                case smesh::TET4:
                    itself(4);
                    return ret;
                case smesh::PYRAMID5:
                    itself(5);
                    return ret;
                case smesh::WEDGE6:
                    itself(6);
                    return ret;
                case smesh::HEX8:
                    itself(8);
                    return ret;
                case smesh::TRI6:
                    itself(3);
                    edges(3, {{0, 1}, {1, 2}, {0, 2}});
                    break;
                case smesh::QUAD9:
                    itself(4);
                    edges(4, {{0, 1}, {1, 2}, {2, 3}, {3, 0}});
                    for (int c = 0; c < 4; ++c) ret.add(8, c);
                    ret.nodes = 9;
                    break;
                case smesh::TET10:
                    itself(4);
                    edges(4, {{0, 1}, {1, 2}, {0, 2}, {0, 3}, {1, 3}, {2, 3}});
                    break;
                case smesh::HEX27:
                    ret = hexahedron(smesh::hex27_slot);
                    break;
                case smesh::PROTEUS_HEX27:
                    ret = hexahedron([](const int x, const int y, const int z) { return smesh::sshex8_lidx(2, x, y, z); });
                    break;
                default:
                    return ret;
            }
            second_order = true;
            return ret;
        }

    }  // namespace

    std::shared_ptr<CornerTransfer> create_corner_transfer(FunctionSpace              &fs,
                                                           const SharedBuffer<mask_t> &mask,
                                                           NearNullSpace              &space,
                                                           const AMGHalo *const        halo) {
        auto                       &mesh         = *fs.mesh();
        bool                        second_order = false;
        std::vector<ElementCorners> types;
        for (size_t b = 0; b < mesh.n_blocks(); ++b) {
            types.push_back(element_corners(fs.element_type(int(b)), second_order));
            if (types.back().nodes == 0) return nullptr;
        }
        if (!second_order || fs.micro_elements()) return nullptr;

        SFEM_TRACE_SCOPE("amg::corner_transfer");
        const ptrdiff_t n    = mesh.n_nodes();
        const int       bs   = fs.block_size();
        auto            ret  = std::make_shared<CornerTransfer>();
        ret->block_size      = bs;
        ret->held            = mask;
        ret->corners_begin   = create_host_buffer<count_t>(n + 1);
        count_t *const begin = ret->corners_begin->data();

        // Each element writes the same for a node.
        const auto each = [&](const auto &f) {
            for (size_t b = 0; b < mesh.n_blocks(); ++b) {
                const ElementCorners     &type     = types[b];
                const idx_t *const *const elements = mesh.elements(b)->data();
                const ptrdiff_t           ne       = mesh.n_elements(b);
#pragma omp parallel for schedule(static)
                for (ptrdiff_t e = 0; e < ne; ++e) {
                    for (int i = 0; i < type.nodes; ++i) {
                        idx_t corner[8];
                        for (int c = 0; c < type.count[i]; ++c) corner[c] = elements[type.corner[i][c]][e];
                        f(elements[i][e], type.count[i], corner);
                    }
                }
            }
        };
        each([=](const idx_t i, const int count, const idx_t *const) {
#pragma omp atomic write
            begin[i + 1] = count;
        });
        // The corners are numbered as the nodes are: `own` owned ones, then the ghosts.
        auto            number_ = create_host_buffer<idx_t>(n);
        idx_t *const    number  = number_->data();
        const ptrdiff_t owned   = halo ? halo->owned() : n;
        idx_t           nc = 0, own = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            if (i == owned) own = nc;
            number[i] = nc;
            nc += begin[i + 1] == 1;
            begin[i + 1] += begin[i];
        }
        if (owned == n) own = nc;
        ret->owned_nodes   = owned;
        ret->local_corners = nc;
        if (halo) {
            auto there = create_host_buffer<idx_t>(n);
            std::copy(number, number + n, there->data());
            halo->gather(there->data(), 1);
            auto ghost_owner  = create_host_buffer<int>(nc - own);
            auto ghost_number = create_host_buffer<idx_t>(nc - own);
            for (ptrdiff_t i = owned; i < n; ++i) {
                if (begin[i + 1] - begin[i] != 1) continue;
                ghost_owner->data()[number[i] - own]  = halo->owner(i - owned);
                ghost_number->data()[number[i] - own] = there->data()[i];
            }
            ret->halo = AMGHalo::create(halo->comm(), own, ghost_owner, ghost_number);
        }
        ret->corners         = create_host_buffer<idx_t>(begin[n]);
        idx_t *const corners = ret->corners->data();
        each([=](const idx_t i, const int count, idx_t *const corner) {
            std::sort(corner, corner + count);
            for (int c = 0; c < count; ++c) {
#pragma omp atomic write
                corners[begin[i] + c] = number[corner[c]];
            }
        });

        ret->nodes_begin         = create_host_buffer<count_t>(ptrdiff_t(own) + 1);
        ret->held_corners        = create_host_buffer<mask_t>(mask_count(ptrdiff_t(nc) * bs));
        count_t *const node_from = ret->nodes_begin->data();
        for (count_t k = 0; k < begin[n]; ++k) {
            if (corners[k] < own) node_from[corners[k] + 1]++;
        }
        for (idx_t c = 0; c < own; ++c) node_from[c + 1] += node_from[c];
        ret->nodes = create_host_buffer<idx_t>(node_from[own]);
        {
            auto next = create_host_buffer<count_t>(own);
            std::copy(node_from, node_from + own, next->data());
            for (ptrdiff_t i = 0; i < n; ++i) {
                for (count_t k = begin[i]; k < begin[i + 1]; ++k) {
                    if (corners[k] < own) ret->nodes->data()[next->data()[corners[k]]++] = idx_t(i);
                }
            }
        }

        auto points = space.points ? create_host_buffer<geom_t>(space.points->extent(0), nc) : nullptr;
        for (ptrdiff_t i = 0; i < n; ++i) {
            if (begin[i + 1] - begin[i] != 1) continue;
            const ptrdiff_t c = number[i];
            for (int d = 0; d < bs; ++d) {
                if (mask_get(i * bs + d, mask->data())) mask_set(c * bs + d, ret->held_corners->data());
            }
            for (int d = 0; points && d < int(points->extent(0)); ++d) points->data()[d][c] = space.points->data()[d][i];
        }
        space.points = points;
        space.held   = ret->held_corners;
        return ret;
    }

    std::shared_ptr<CornerTransfer> to_space(const std::shared_ptr<CornerTransfer> &transfer, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
        if (transfer && es == EXECUTION_SPACE_DEVICE) {
            auto ret           = std::make_shared<CornerTransfer>(*transfer);
            ret->corners_begin = smesh::to_device(transfer->corners_begin);
            ret->corners       = smesh::to_device(transfer->corners);
            ret->nodes_begin   = smesh::to_device(transfer->nodes_begin);
            ret->nodes         = smesh::to_device(transfer->nodes);
            ret->held          = smesh::to_device(transfer->held);
            ret->held_corners  = smesh::to_device(transfer->held_corners);
            return ret;
        }
#endif
        return transfer;
    }

    std::shared_ptr<Operator<real_t>> prolongation_op(const std::shared_ptr<CornerTransfer> &transfer) {
#ifdef SFEM_ENABLE_CUDA
        if (transfer->corners->mem_space() == smesh::MEMORY_SPACE_DEVICE) return d_prolongation_op(transfer);
#endif
        const int bs = transfer->block_size;
        return make_team_lambda_op<real_t>(transfer->owned_nodes * bs,
                                           transfer->local_corners * bs,
                                           false,
                                           [transfer, bs](const Team &team, const real_t *const x, real_t *const y) {
                                               const count_t *const begin   = transfer->corners_begin->data();
                                               const idx_t *const   corners = transfer->corners->data();
                                               const mask_t *const  mask    = transfer->held->data();
                                               for (ptrdiff_t i = team.begin / bs; i < team.end / bs; ++i) {
                                                   const real_t mean =
                                                           begin[i + 1] > begin[i] ? 1 / real_t(begin[i + 1] - begin[i]) : 0;
                                                   for (int d = 0; d < bs; ++d) {
                                                       if (mask_get(i * bs + d, mask)) continue;
                                                       real_t sum = 0;
                                                       for (count_t k = begin[i]; k < begin[i + 1]; ++k)
                                                           sum += x[ptrdiff_t(corners[k]) * bs + d];
                                                       y[i * bs + d] += mean * sum;
                                                   }
                                               }
                                           });
    }

    std::shared_ptr<Operator<real_t>> restriction_op(const std::shared_ptr<CornerTransfer> &transfer) {
#ifdef SFEM_ENABLE_CUDA
        if (transfer->corners->mem_space() == smesh::MEMORY_SPACE_DEVICE) return d_restriction_op(transfer);
#endif
        const int bs = transfer->block_size;
        return make_team_lambda_op<real_t>(
                transfer->n_corners() * bs,
                transfer->n_nodes() * bs,
                false,
                [transfer, bs](const Team &team, const real_t *const x, real_t *const y) {
                    const count_t *const begin = transfer->corners_begin->data();
                    const count_t *const from  = transfer->nodes_begin->data();
                    const idx_t *const   nodes = transfer->nodes->data();
                    const mask_t *const mask = transfer->held->data(), *const coarse = transfer->held_corners->data();
                    for (ptrdiff_t c = team.begin / bs; c < team.end / bs; ++c) {
                        real_t sum[3] = {0, 0, 0};
                        for (count_t k = from[c]; k < from[c + 1]; ++k) {
                            const ptrdiff_t i    = nodes[k];
                            const real_t    mean = 1 / real_t(begin[i + 1] - begin[i]);
                            for (int d = 0; d < bs; ++d) {
                                if (!mask_get(i * bs + d, mask)) sum[d] += mean * x[i * bs + d];
                            }
                        }
                        for (int d = 0; d < bs; ++d) {
                            if (!mask_get(c * bs + d, coarse)) y[c * bs + d] += sum[d];
                        }
                    }
                });
    }

    std::shared_ptr<AMGMatrix> galerkin(const CornerTransfer &transfer, const AMGMatrix &A) {
#ifdef SFEM_ENABLE_CUDA
        if (transfer.corners->mem_space() == smesh::MEMORY_SPACE_DEVICE) return d_galerkin(transfer, A);
#endif
        SFEM_TRACE_SCOPE("amg::corner_galerkin");
        const int            bs      = transfer.block_size;
        const ptrdiff_t      nc = transfer.n_corners(), columns = transfer.local_corners;
        const count_t *const begin   = transfer.corners_begin->data();
        const idx_t *const   corners = transfer.corners->data();
        const count_t *const from    = transfer.nodes_begin->data();
        const idx_t *const   nodes   = transfer.nodes->data();
        const mask_t *const mask = transfer.held->data(), *const coarse = transfer.held_corners->data();
        const count_t *const rowptr = A.row_ptr->data();
        const idx_t *const   colidx = A.col_idx->data();
        const float *const   values = A.values->data();

        // f(corner, i, j, k, weight) for every part of an entry k = (i, j) of A that goes into row c.
        const auto row = [=](const ptrdiff_t c, const auto &f) {
            for (count_t s = from[c]; s < from[c + 1]; ++s) {
                const idx_t  i    = nodes[s];
                const double mean = 1 / double(begin[i + 1] - begin[i]);
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const idx_t  j = colidx[k];
                    const double w = mean / double(begin[j + 1] - begin[j]);
                    for (count_t t = begin[j]; t < begin[j + 1]; ++t) f(corners[t], i, j, k, w);
                }
            }
        };
        auto           rows_ = create_host_buffer<count_t>(nc + 1);
        count_t *const rows  = rows_->data();
#pragma omp parallel
        {
            auto           last_ = create_host_buffer<count_t>(columns);  // the last row with a column, + 1
            count_t *const last  = last_->data();
#pragma omp for schedule(static)
            for (ptrdiff_t c = 0; c < nc; ++c) {
                count_t count = 0;
                row(c, [&](const idx_t to, idx_t, idx_t, count_t, double) {
                    count += last[to] != c + 1;
                    last[to] = count_t(c + 1);
                });
                rows[c + 1] = count;
            }
        }
        count_t widest = 0;
        for (ptrdiff_t c = 0; c < nc; ++c) {
            widest = std::max(widest, rows[c + 1]);
            rows[c + 1] += rows[c];
        }
        auto cols = create_fresh_buffer<idx_t>(rows[nc]);
        auto vals = create_fresh_buffer<float>(ptrdiff_t(rows[nc]) * bs * bs);
#pragma omp parallel
        {
            auto           place_ = create_host_buffer<count_t>(columns);  // of a column in the row, + 1
            auto           sums_  = create_host_buffer<double>(ptrdiff_t(widest) * bs * bs);
            count_t *const place  = place_->data();
            double *const  sums   = sums_->data();
#pragma omp for schedule(static)
            for (ptrdiff_t c = 0; c < nc; ++c) {
                idx_t *const  col   = &cols->data()[rows[c]];
                const count_t count = rows[c + 1] - rows[c];
                count_t       found = 0;
                row(c, [&](const idx_t to, idx_t, idx_t, count_t, double) {
                    if (place[to]) return;
                    place[to]    = 1;
                    col[found++] = to;
                });
                std::sort(col, col + count);
                for (count_t k = 0; k < count; ++k) place[col[k]] = k + 1;
                std::fill(sums, sums + ptrdiff_t(count) * bs * bs, 0.);
                row(c, [&](const idx_t to, const idx_t i, const idx_t j, const count_t k, const double w) {
                    const float *const a   = &values[ptrdiff_t(k) * bs * bs];
                    double *const      sum = &sums[ptrdiff_t(place[to] - 1) * bs * bs];
                    for (int d = 0; d < bs; ++d) {
                        // The 1 that A has for a held dof is not its own.
                        if (i == j && mask_get(ptrdiff_t(i) * bs + d, mask)) continue;
                        for (int e = 0; e < bs; ++e) sum[d * bs + e] += w * a[d * bs + e];
                    }
                });
                float *const out = &vals->data()[ptrdiff_t(rows[c]) * bs * bs];
                for (count_t k = 0; k < count; ++k) {
                    for (int d = 0; d < bs; ++d) {
                        for (int e = 0; e < bs; ++e) {
                            const bool zero = mask_get(c * bs + d, coarse) || mask_get(ptrdiff_t(col[k]) * bs + e, coarse);
                            const auto sum  = zero ? 0.f : float(sums[(ptrdiff_t(k) * bs + d) * bs + e]);
                            out[(ptrdiff_t(k) * bs + d) * bs + e] = sum == 0 && col[k] == c && d == e ? 1.f : sum;
                        }
                    }
                    place[col[k]] = 0;
                }
            }
        }
        return h_bsr_spmv<count_t, idx_t, float, real_t>(nc, columns, bs, bs, rows_, cols, vals, real_t(1));
    }

}  // namespace sfem
