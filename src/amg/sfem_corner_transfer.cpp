#include "sfem_corner_transfer.hpp"

#include <algorithm>
#include <limits>

#include "sfem_FunctionSpace.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_amg_halo.hpp"
#include "sfem_fresh_buffer.hpp"
#include "sfem_mask.hpp"
#include "smesh_node_graph.hpp"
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

        // row_ptr and col_idx, from the elements at each owned corner; and these where all are TET10.
        void create_pattern(const Mesh &mesh, const std::vector<ElementCorners> &types, const bool tets, CornerTransfer &t) {
            struct Block {
                int          count{0};
                const idx_t *at[8]{};  // the elements' corners, as nodes of the mesh
            };
            const count_t *const              begin    = t.corners_begin->data();
            const idx_t *const                corners  = t.corners->data();
            const ptrdiff_t                   nc       = t.n_corners();
            const size_t                      n_blocks = types.size();
            std::vector<Block>                blocks(n_blocks);
            std::vector<const idx_t *const *> arrays(n_blocks);
            std::vector<ptrdiff_t>            n_elements(n_blocks);
            int                               most = 0;
            for (size_t b = 0; b < n_blocks; ++b) {
                for (int i = 0; i < types[b].nodes; ++i) {
                    if (types[b].count[i] == 1) blocks[b].at[blocks[b].count++] = mesh.elements(b)->data()[i];
                }
                arrays[b]     = blocks[b].at;
                n_elements[b] = mesh.n_elements(b);
                most          = std::max(most, blocks[b].count);
            }

            block_idx_t   *block_at_node    = nullptr;
            count_t       *elements_begin   = nullptr;
            element_idx_t *elements_at_node = nullptr;
            smesh::create_node_elements<idx_t, count_t, element_idx_t>(
                    block_idx_t(n_blocks),
                    [&](const block_idx_t b) { return blocks[b].count; },
                    n_elements.data(),
                    arrays.data(),
                    t.n_nodes(),
                    &block_at_node,
                    &elements_begin,
                    &elements_at_node);
            const auto of_node  = manage_host_buffer<count_t>(t.n_nodes() + 1, elements_begin);
            const auto elements = manage_host_buffer<element_idx_t>(elements_begin[t.n_nodes()], elements_at_node);
            const auto block_of = manage_host_buffer<block_idx_t>(elements_begin[t.n_nodes()], block_at_node);

            // A node between corners has no elements there: those of the corners follow each other.
            const auto     from_ = create_host_buffer<count_t>(nc + 1);
            count_t *const from  = from_->data();
            for (ptrdiff_t i = 0, c = 0; i < t.owned_nodes; ++i) {
                if (begin[i + 1] - begin[i] == 1) from[c++] = elements_begin[i];
            }
            from[nc] = elements_begin[t.owned_nodes];

            count_t *rows    = nullptr;
            idx_t   *columns = nullptr;
            smesh::create_node_rows<idx_t, count_t>(
                    nc,
                    from,
                    most,
                    [&](const ptrdiff_t c, idx_t *const out) {
                        ptrdiff_t n = 0;
                        for (count_t s = from[c]; s < from[c + 1]; ++s) {
                            const Block &block = blocks[block_at_node[s]];
                            for (int o = 0; o < block.count; ++o) out[n++] = corners[begin[block.at[o][elements_at_node[s]]]];
                        }
                        return n;
                    },
                    &rows,
                    &columns);
            t.row_ptr = manage_host_buffer<count_t>(nc + 1, rows);
            t.col_idx = manage_host_buffer<idx_t>(rows[nc], columns);
            if (!tets) return;

            t.tets             = create_fresh_buffer<idx_t>(4 * mesh.n_elements());
            t.tets_begin       = from_;
            t.tets_at          = create_fresh_buffer<idx_t>(from[nc]);
            idx_t *const tet   = t.tets->data();
            idx_t *const at    = t.tets_at->data();
            const auto   first = create_host_buffer<ptrdiff_t>(n_blocks);
            for (size_t b = 1; b < n_blocks; ++b) first->data()[b] = first->data()[b - 1] + n_elements[b - 1];
            for (size_t b = 0; b < n_blocks; ++b) {
#pragma omp parallel for schedule(static)
                for (ptrdiff_t e = 0; e < n_elements[b]; ++e) {
                    for (int c = 0; c < 4; ++c) tet[4 * (first->data()[b] + e) + c] = corners[begin[blocks[b].at[c][e]]];
                }
            }
#pragma omp parallel for schedule(static)
            for (ptrdiff_t c = 0; c < nc; ++c) {
                for (count_t s = from[c]; s < from[c + 1]; ++s) {
                    const ptrdiff_t place = 4 * (first->data()[block_at_node[s]] + elements_at_node[s]);
                    int             v     = 0;
                    while (tet[place + v] != c) ++v;
                    at[s] = idx_t(place + v);
                }
            }
        }

    }  // namespace

    std::shared_ptr<CornerTransfer> create_corner_transfer(FunctionSpace &fs) {
        auto                       &mesh         = *fs.mesh();
        bool                        second_order = false;
        std::vector<ElementCorners> types;
        for (size_t b = 0; b < mesh.n_blocks(); ++b) {
            types.push_back(element_corners(fs.element_type(int(b)), second_order));
            if (types.back().nodes == 0) return nullptr;
        }
        if (!second_order || fs.micro_elements()) return nullptr;

        SFEM_TRACE_SCOPE("amg::element_corners");
        const ptrdiff_t n    = mesh.n_nodes();
        const auto      halo = AMGHalo::create(fs);
        auto            ret  = std::make_shared<CornerTransfer>();
        ret->block_size      = fs.block_size();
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

        bool tets = 4 * mesh.n_elements() <= std::numeric_limits<idx_t>::max();
        for (size_t b = 0; b < mesh.n_blocks(); ++b) tets = tets && fs.element_type(int(b)) == smesh::TET10;
        create_pattern(mesh, types, tets, *ret);
        return ret;
    }

    std::shared_ptr<CornerTransfer> create_corner_transfer(FunctionSpace              &fs,
                                                           const SharedBuffer<mask_t> &mask,
                                                           NearNullSpace              &space) {
        const auto of_mesh = fs.corner_transfer();
        if (!of_mesh) return nullptr;
        SFEM_TRACE_SCOPE("amg::corner_transfer");
        auto                 ret     = std::make_shared<CornerTransfer>(*of_mesh);
        const int            bs      = ret->block_size;
        const ptrdiff_t      nc      = ret->local_corners;
        const count_t *const begin   = ret->corners_begin->data();
        const idx_t *const   corners = ret->corners->data();
        ret->held                    = mask;
        ret->held_corners            = create_host_buffer<mask_t>(mask_count(nc * bs));
        const auto points            = space.points ? create_host_buffer<geom_t>(space.points->extent(0), nc) : nullptr;
#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < ret->n_nodes(); ++i) {
            for (int d = 0; d < bs; ++d) {
                if (!mask_get(i * bs + d, mask->data())) continue;
                for (count_t k = begin[i]; k < begin[i + 1]; ++k)
                    mask_set(ptrdiff_t(corners[k]) * bs + d, ret->held_corners->data());
            }
            if (begin[i + 1] - begin[i] != 1) continue;
            const ptrdiff_t c = corners[begin[i]];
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
            ret->row_ptr       = smesh::to_device(transfer->row_ptr);
            ret->col_idx       = smesh::to_device(transfer->col_idx);
            if (transfer->tets) {
                ret->tets       = smesh::to_device(transfer->tets);
                ret->tets_begin = smesh::to_device(transfer->tets_begin);
                ret->tets_at    = smesh::to_device(transfer->tets_at);
            }
            return ret;
        }
#endif
        return transfer;
    }

    std::shared_ptr<Operator<real_t>> prolongation_op(const std::shared_ptr<CornerTransfer> &transfer,
                                                      const std::shared_ptr<HeldNormals>    &normals) {
#ifdef SFEM_ENABLE_CUDA
        if (transfer->corners->mem_space() == smesh::MEMORY_SPACE_DEVICE) return d_prolongation_op(transfer, normals);
#endif
        const int bs = transfer->block_size;
        return make_team_lambda_op<real_t>(transfer->owned_nodes * bs,
                                           transfer->local_corners * bs,
                                           false,
                                           [transfer, normals, bs](const Team &team, const real_t *const x, real_t *const y) {
                                               const CornerView t(*transfer, normals.get());
                                               for (ptrdiff_t i = team.begin / bs; i < team.end / bs; ++i)
                                                   t.prolongate(i, bs, x, y);
                                           });
    }

    std::shared_ptr<Operator<real_t>> restriction_op(const std::shared_ptr<CornerTransfer> &transfer,
                                                     const std::shared_ptr<HeldNormals>    &normals) {
#ifdef SFEM_ENABLE_CUDA
        if (transfer->corners->mem_space() == smesh::MEMORY_SPACE_DEVICE) return d_restriction_op(transfer, normals);
#endif
        const int bs = transfer->block_size;
        return make_team_lambda_op<real_t>(transfer->n_corners() * bs,
                                           transfer->n_nodes() * bs,
                                           false,
                                           [transfer, normals, bs](const Team &team, const real_t *const x, real_t *const y) {
                                               const CornerView t(*transfer, normals.get());
                                               for (ptrdiff_t c = team.begin / bs; c < team.end / bs; ++c)
                                                   t.restrict_to(c, bs, x, y);
                                           });
    }

    std::shared_ptr<HeldNormals> create_corner_normals(const CornerTransfer &transfer, const HeldNormals &normals) {
        const bool      device  = transfer.corners->mem_space() == smesh::MEMORY_SPACE_DEVICE;
        const auto      begin   = copy_to_host(transfer.corners_begin);
        const auto      corners = copy_to_host(transfer.corners);
        const auto      nodes   = copy_to_host(normals.nodes);
        const ptrdiff_t nc      = transfer.n_corners();
        auto            ret     = std::make_shared<HeldNormals>();
        ret->of_node            = create_host_buffer<idx_t>(nc);
        idx_t *const place      = ret->of_node->data();
        idx_t        count      = 0;
        std::fill(place, place + nc, SFEM_IDX_INVALID);
        for (size_t k = 0; k < nodes->size(); ++k) {
            const idx_t i = nodes->data()[k];
            for (count_t s = begin->data()[i]; s < begin->data()[i + 1]; ++s) place[corners->data()[s]] = 0;
        }
        for (ptrdiff_t c = 0; c < nc; ++c) {
            if (place[c] != SFEM_IDX_INVALID) place[c] = count++;
        }
        ret->nodes = create_host_buffer<idx_t>(count);
        for (ptrdiff_t c = 0; c < nc; ++c) {
            if (place[c] != SFEM_IDX_INVALID) ret->nodes->data()[place[c]] = idx_t(c);
        }
        ret->normal = create_buffer<real_t>(3 * ptrdiff_t(count), device ? EXECUTION_SPACE_DEVICE : EXECUTION_SPACE_HOST);
#ifdef SFEM_ENABLE_CUDA
        if (device) {
            ret->nodes   = smesh::to_device(ret->nodes);
            ret->of_node = smesh::to_device(ret->of_node);
        }
#endif
        return ret;
    }

    void update_corner_normals(const CornerTransfer &transfer, const HeldNormals &normals, HeldNormals &corners) {
        if (transfer.block_size != 3) SFEM_ERROR("update_corner_normals: %d components\n", transfer.block_size);
#ifdef SFEM_ENABLE_CUDA
        if (transfer.corners->mem_space() == smesh::MEMORY_SPACE_DEVICE)
            return d_update_corner_normals(transfer, normals, corners);
#endif
        const CornerView   t(transfer, &normals);
        const idx_t *const nodes = corners.nodes->data();
        real_t *const      out   = corners.normal->data();
#pragma omp parallel for schedule(static)
        for (ptrdiff_t k = 0; k < ptrdiff_t(corners.nodes->size()); ++k) {
            real_t n[3];
            t.corner_normal(nodes[k], n);
            for (int d = 0; d < 3; ++d) out[3 * k + d] = n[d];
        }
    }

    std::shared_ptr<AMGMatrix> galerkin(const CornerTransfer &transfer, const AMGMatrix &A) {
#ifdef SFEM_ENABLE_CUDA
        if (transfer.corners->mem_space() == smesh::MEMORY_SPACE_DEVICE) return d_galerkin(transfer, A);
#endif
        SFEM_TRACE_SCOPE("amg::corner_galerkin");
        const int            bs = transfer.block_size;
        const ptrdiff_t      nc = transfer.n_corners();
        const CornerView     t(transfer);
        const count_t *const rows   = transfer.row_ptr->data();
        const idx_t *const   cols   = transfer.col_idx->data();
        const count_t *const rowptr = A.row_ptr->data();
        const idx_t *const   colidx = A.col_idx->data();
        const float *const   values = A.values->data();
        count_t              widest = 0;
        for (ptrdiff_t c = 0; c < nc; ++c) widest = std::max(widest, rows[c + 1] - rows[c]);
        auto vals = create_fresh_buffer<float>(ptrdiff_t(rows[nc]) * bs * bs);
#pragma omp parallel
        {
            auto           place_ = create_host_buffer<count_t>(transfer.local_corners);  // of a column in the row
            auto           sums_  = create_host_buffer<double>(ptrdiff_t(widest) * bs * bs);
            count_t *const place  = place_->data();
            double *const  sums   = sums_->data();
#pragma omp for schedule(static)
            for (ptrdiff_t c = 0; c < nc; ++c) {
                const idx_t *const col   = &cols[rows[c]];
                const count_t      count = rows[c + 1] - rows[c];
                for (count_t k = 0; k < count; ++k) place[col[k]] = k;
                std::fill(sums, sums + ptrdiff_t(count) * bs * bs, 0.);
                for (count_t s = t.nodes_begin[c]; s < t.nodes_begin[c + 1]; ++s) {
                    const ptrdiff_t i    = t.nodes[s];
                    const double    mean = 1 / double(t.corners_begin[i + 1] - t.corners_begin[i]);
                    for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                        const ptrdiff_t    j = colidx[k];
                        const double       w = mean / double(t.corners_begin[j + 1] - t.corners_begin[j]);
                        const float *const a = &values[ptrdiff_t(k) * bs * bs];
                        for (count_t p = t.corners_begin[j]; p < t.corners_begin[j + 1]; ++p) {
                            double *const sum = &sums[ptrdiff_t(place[t.corners[p]]) * bs * bs];
                            for (int d = 0; d < bs; ++d) {
                                // The 1 that A has for a held dof is not its own.
                                if (i == j && t.get(t.held, i * bs + d)) continue;
                                for (int e = 0; e < bs; ++e) sum[d * bs + e] += w * a[d * bs + e];
                            }
                        }
                    }
                }
                float *const out = &vals->data()[ptrdiff_t(rows[c]) * bs * bs];
                for (count_t k = 0; k < count; ++k) {
                    for (int d = 0; d < bs; ++d) {
                        for (int e = 0; e < bs; ++e) {
                            const bool zero =
                                    t.get(t.held_corners, c * bs + d) || t.get(t.held_corners, ptrdiff_t(col[k]) * bs + e);
                            const auto sum  = zero ? 0.f : float(sums[(ptrdiff_t(k) * bs + d) * bs + e]);
                            out[(ptrdiff_t(k) * bs + d) * bs + e] = sum == 0 && col[k] == c && d == e ? 1.f : sum;
                        }
                    }
                }
            }
        }
        return h_bsr_spmv<count_t, idx_t, float, real_t>(
                nc, transfer.local_corners, bs, bs, transfer.row_ptr, transfer.col_idx, vals, real_t(1));
    }

}  // namespace sfem
