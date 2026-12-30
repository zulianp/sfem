#include "sfem_amg.hpp"

#include <cstdio>
#include <type_traits>

#include "sfem_API.hpp"
#include "sfem_BSRTangent.hpp"
#include "sfem_Chebyshev3.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_MemoryLedger.hpp"
#include "sfem_ParallelOperator.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_affine_aggregation.hpp"
#include "sfem_amg_codes.hpp"
#include "sfem_amg_halo.hpp"
#include "sfem_blas_factory.hpp"
#include "sfem_corner_transfer.hpp"
#include "sfem_fresh_buffer.hpp"
#include "sfem_joined_nodes.hpp"
#include "sfem_mask.hpp"
#include "sfem_node_bounds.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#include "sfem_amg_cuda.hpp"
#include "sfem_dense_inverse_cuda.hpp"
#include "sfem_joined_nodes_cuda.hpp"
#endif

namespace sfem {

    namespace {

        // Of the largest eigenvalue, for the smoother of an operator that the caller gives: a stored tangent moves on with
        // the state while the levels stay, and past its bound a smoother amplifies. In bars bent far one of 30 solves took
        // 20 to 30 iterations more with 1.06, none with 1.25, for as many in the others.
        constexpr real_t GIVEN_ALLOWANCE = real_t(1.25);

        // The matrix itself where its arrays are in `es`.
        std::shared_ptr<AMGMatrix> to_space(const std::shared_ptr<AMGMatrix> &A, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE && A->values->mem_space() != smesh::MEMORY_SPACE_DEVICE) {
                const int rb = A->row_block_size(), cb = A->col_block_size();
                return d_amg_matrix(
                        A->rows() / rb, A->cols() / cb, rb, cb, smesh::to_device(A->row_ptr), smesh::to_device(A->col_idx), smesh::to_device(A->values));
            }
#endif
            return A;
        }

        // y += A x
        std::shared_ptr<Operator<real_t>> product_op(const std::shared_ptr<AMGMatrix> &A, const ExecutionSpace es) {
            if (es == EXECUTION_SPACE_DEVICE) return to_space(A, es);
            const int rb = A->row_block_size(), cb = A->col_block_size();
            return make_team_lambda_op<real_t>(
                    A->rows(), A->cols(), false, [A, rb, cb](const Team &team, const real_t *const x, real_t *const y) {
                        const count_t *const rowptr = A->row_ptr->data();
                        bsr_spmv_rows(team.begin / rb,
                                      team.end / rb,
                                      rb,
                                      cb,
                                      rowptr,
                                      rowptr + 1,
                                      A->col_idx->data(),
                                      A->values->data(),
                                      real_t(1),
                                      x,
                                      y);
                    });
        }

        AMGTranspose to_space(const AMGTranspose &R, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) return {smesh::to_device(R.row_ptr), smesh::to_device(R.row), smesh::to_device(R.entry)};
#endif
            return R;
        }

        // y += P^T x, R the transpose of P, in blocks of 1 x 1.
        std::shared_ptr<Operator<real_t>> transposed_op(const std::shared_ptr<AMGMatrix> &P, const AMGTranspose &R, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) return d_transposed_op(P, R);
#endif
            return make_team_lambda_op<real_t>(
                    R.rows(), P->rows(), false, [P, R](const Team &team, const real_t *const x, real_t *const y) {
                        const count_t *const rowptr = R.row_ptr->data(), *const entry = R.entry->data();
                        const idx_t *const row    = R.row->data();
                        const float *const values = P->values->data();
                        for (ptrdiff_t c = team.begin; c < team.end; ++c) {
                            real_t sum = 0;
                            for (count_t k = rowptr[c]; k < rowptr[c + 1]; ++k) sum += real_t(values[entry[k]]) * x[row[k]];
                            y[c] += sum;
                        }
                    });
        }

        template <int B>
        void add_block_diagonal(const ptrdiff_t begin, const ptrdiff_t end, const float *const D, const real_t *const x, real_t *const y) {
            for (ptrdiff_t i = begin; i < end; ++i) {
                for (int d = 0; d < B; ++d) {
                    real_t sum = 0;
                    for (int e = 0; e < B; ++e) sum += real_t(D[(i * B + d) * B + e]) * x[i * B + e];
                    y[i * B + d] += sum;
                }
            }
        }

        // y += D x, D in blocks and with what `joined`, if given, adds to them
        std::shared_ptr<Operator<real_t>> block_diagonal_op(const ptrdiff_t                     rows,
                                                            const int                           bs,
                                                            const SharedBuffer<float>          &D,
                                                            const std::shared_ptr<JoinedNodes> &joined,
                                                            const ExecutionSpace                es) {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                const auto  d_D    = smesh::to_device(D);
                void *const stream = default_device_stream();
                return make_op<real_t>(
                        rows,
                        rows,
                        [=](const real_t *const x, real_t *const y) {
                            if (d_block_diagonal_apply(rows / bs, bs, d_D->data(), x, y, stream) != SFEM_SUCCESS) {
                                SFEM_ERROR("create_amg: no device kernel for diagonal blocks of %d\n", bs);
                            }
                            if (joined) d_add_joined(*joined, x, y, stream);
                        },
                        EXECUTION_SPACE_DEVICE);
            }
#endif
            return make_team_lambda_op<real_t>(
                    rows,
                    rows,
                    false,
                    [bs, D, joined](const Team &team, const real_t *const x, real_t *const y) {
                        const ptrdiff_t begin = team.begin / bs, end = team.end / bs;
                        if (joined) add_joined(*joined, begin, end, x, y);
                        switch (bs) {
                            case 1:
                                return add_block_diagonal<1>(begin, end, D->data(), x, y);
                            case 2:
                                return add_block_diagonal<2>(begin, end, D->data(), x, y);
                            case 3:
                                return add_block_diagonal<3>(begin, end, D->data(), x, y);
                            case 4:
                                return add_block_diagonal<4>(begin, end, D->data(), x, y);
                            case 6:
                                return add_block_diagonal<6>(begin, end, D->data(), x, y);
                            default:
                                return add_block_diagonal<12>(begin, end, D->data(), x, y);
                        }
                    },
                    {},
                    !joined);
        }

        // y += M x, M dense
        std::shared_ptr<Operator<real_t>> dense_op(const ptrdiff_t n, const SharedBuffer<float> &M, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                return d_dense_op(n, M->mem_space() == smesh::MEMORY_SPACE_DEVICE ? M : smesh::to_device(M));
            }
#endif
            return make_team_lambda_op<real_t>(n, n, false, [n, M](const Team &team, const real_t *const x, real_t *const y) {
                for (ptrdiff_t i = team.begin; i < team.end; ++i) {
                    const float *const row = &M->data()[i * n];
                    real_t             sum = 0;
#pragma omp simd reduction(+ : sum)
                    for (ptrdiff_t j = 0; j < n; ++j) sum += real_t(row[j]) * x[j];
                    y[i] += sum;
                }
            });
        }

        // `cheb` for A and the inverses of its diagonal blocks, of bs x bs.
        void set_operator(Chebyshev3<real_t>                      &cheb,
                          const std::shared_ptr<Operator<real_t>> &A,
                          const SharedBuffer<float>               &inverse_diagonal,
                          const std::shared_ptr<JoinedNodes>      &joined,
                          const int                                bs,
                          const ExecutionSpace                     es) {
            const real_t bound = cheb.eig_max;
            cheb.set_op(A);
            cheb.set_preconditioner_op(
                    block_diagonal_op(ptrdiff_t(inverse_diagonal->size()) / bs, bs, inverse_diagonal, joined, es));
            cheb.eig_max = bound;
#ifdef SFEM_ENABLE_CUDA
            if (const auto product = std::dynamic_pointer_cast<SmoothedProduct>(A)) {
                const auto D      = smesh::to_device(inverse_diagonal);
                const auto r      = joined ? d_level_buffer<real_t>(A->rows()) : nullptr;
                const auto stream = default_device_stream();
                cheb.preconditioned_residual =
                        [=](const real_t *const rhs, const real_t *const x, const real_t beta, real_t *const p) {
                            product->smooth(D->data(), rhs, x, beta, p, r ? r->data() : nullptr);
                            if (joined) d_add_joined(*joined, r->data(), p, stream);
                        };
            }
#endif
        }

        std::shared_ptr<Chebyshev3<real_t>> smoother(const std::shared_ptr<Operator<real_t>> &A,
                                                     const SharedBuffer<float>               &inverse_diagonal,
                                                     const std::shared_ptr<JoinedNodes>      &joined,
                                                     const int                                bs,
                                                     const real_t                             lambda,
                                                     const AMGOptions                        &options,
                                                     const ExecutionSpace                     es) {
            auto ret = create_cheb3<real_t>(A, es);
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) ret->blas = d_level_blas();
#endif
            set_operator(*ret, A, inverse_diagonal, joined, bs, es);
            ret->scale_eig_max = 1;
            ret->scale_eig_min = options.resolved(es).smoother_band;
            ret->set_max_it(options.smoothing_steps);
            ret->set_verbose(false);
            if (ret->init_with_max_eigen_value(lambda) != SFEM_SUCCESS) {
                SFEM_ERROR("create_amg: the largest eigenvalue of a level of %td dofs is %g\n",
                           ptrdiff_t(inverse_diagonal->size()) / bs,
                           double(lambda));
            }
            return ret;
        }

        std::shared_ptr<Chebyshev3<real_t>> smoother(const std::shared_ptr<Operator<real_t>> &A,
                                                     const AMGLevel                          &level,
                                                     const AMGOptions                        &options,
                                                     const ExecutionSpace                     es) {
            return smoother(A, level.inverse_diagonal, level.joined, level.A->block_size(), level.lambda, options, es);
        }

        // The nodes of a level's vectors on this rank, `block` entries each.
        struct Layout {
            std::shared_ptr<AMGHalo> halo;
            int                      block{1};

            ptrdiff_t owned() const { return halo->owned() * block; }
            ptrdiff_t local() const { return halo->local() * block; }
        };

        // y += op x for the nodes of y owned here, once the ghosts' entries of x have come from their owners.
        std::shared_ptr<Operator<real_t>> with_ghosts(const std::shared_ptr<Operator<real_t>> &op,
                                                      const Layout                            &y,
                                                      const Layout                            &x) {
            if (!x.halo) return op;
            if (op->execution_space() == EXECUTION_SPACE_DEVICE) {
                return make_parallel_op<real_t>(
                        x.halo->comm(),
                        y.owned(),
                        x.owned(),
                        y.local(),
                        x.local(),
                        [=](const real_t *const in, real_t *const out) {
                            x.halo->gather(const_cast<real_t *>(in), x.block, EXECUTION_SPACE_DEVICE);
                            op->apply(in, out);
                        },
                        EXECUTION_SPACE_DEVICE);
            }
            const auto team_op = std::dynamic_pointer_cast<TeamOperator<real_t>>(op);
            return make_team_op<real_t>(
                    x.halo->comm(),
                    y.owned(),
                    x.owned(),
                    y.local(),
                    x.local(),
                    false,
                    [=](const Team &team, const real_t *const in, real_t *const out) {
                        if (team.tid == 0) x.halo->gather(const_cast<real_t *>(in), x.block);
                        team.barrier();
                        team_op->team_apply(team, in, out);
                    },
                    [team_op]() { return team_op->prepare(); });
        }

        // y += the owned part of what a cycle over the gathered levels makes of x.
        std::shared_ptr<Operator<real_t>> gathered_op(const Layout                             &level,
                                                      const std::shared_ptr<Multigrid<real_t>> &cycle,
                                                      const ExecutionSpace                      es) {
            const auto      comm   = level.halo->comm();
            const int       ranks  = comm->size();
            const ptrdiff_t total  = level.halo->offsets()[ranks] * level.block,
                            first  = level.halo->offsets()[comm->rank()] * level.block;
            auto            counts = create_host_buffer<int>(ranks), offsets = create_host_buffer<int>(ranks);
            for (int r = 0; r < ranks; ++r) {
                offsets->data()[r] = int(level.halo->offsets()[r] * level.block);
                counts->data()[r]  = int(level.halo->offsets()[r + 1] * level.block) - offsets->data()[r];
            }
            auto rhs = create_host_buffer<real_t>(total);
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                auto here     = create_host_buffer<real_t>(level.owned());
                auto d_rhs    = smesh::create_device_buffer<real_t>(total);
                auto solution = smesh::create_device_buffer<real_t>(total);
                return make_parallel_op<real_t>(
                        comm,
                        level.owned(),
                        level.owned(),
                        level.local(),
                        level.local(),
                        [=](const real_t *const x, real_t *const y) {
                            device_to_host(level.owned(), x, here->data());
                            comm->allgatherv(here->data(), int(level.owned()), rhs->data(), counts->data(), offsets->data());
                            host_to_device(total, rhs->data(), d_rhs->data());
                            d_memset(solution->data(), 0, total * sizeof(real_t));
                            cycle->apply(d_rhs->data(), solution->data());
                            d_axpy(level.owned(), 1, solution->data() + first, y);
                        },
                        EXECUTION_SPACE_DEVICE);
            }
#endif
            auto solution = create_host_buffer<real_t>(total);
            return make_team_op<real_t>(
                    comm,
                    level.owned(),
                    level.owned(),
                    level.local(),
                    level.local(),
                    false,
                    [=](const Team &team, const real_t *const x, real_t *const y) {
                        if (team.tid == 0) {
                            comm->allgatherv(x, int(level.owned()), rhs->data(), counts->data(), offsets->data());
                            std::fill(solution->data(), solution->data() + total, real_t(0));
                        }
                        team.barrier();
                        cycle->team_apply(team, rhs->data(), solution->data());
                        team.barrier();
                        const real_t *const own = solution->data() + first;
                        for (ptrdiff_t i = team.begin; i < team.end; ++i) y[i] += own[i];
                    },
                    [cycle]() { return cycle->prepare(); });
        }

        // The constrained dofs, of the ghosts too.
        // Of a level, of any value.
        template <typename T>
        SharedBuffer<T> level_buffer(const ptrdiff_t n, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) return d_level_buffer<T>(n);
#endif
            return create_buffer<T>(n, es);
        }

        SharedBuffer<mask_t> constrained_dofs(const std::shared_ptr<Function> &f, const ExecutionSpace es) {
            const auto      fs   = f->space();
            const ptrdiff_t n    = fs->n_dofs();
            auto            mask = create_buffer<mask_t>(mask_count(n), es);
            f->constraints_mask(mask->data());
            if (fs->mesh()->comm()->size() == 1) return mask;
            const auto own  = copy_to_host(mask);
            auto       held = create_host_buffer<real_t>(n);
            for (ptrdiff_t i = 0; i < fs->n_dofs_owned(); ++i) held->data()[i] = mask_get(i, own->data());
            if (fs->synchronize(held->data(), EXECUTION_SPACE_HOST) != SFEM_SUCCESS)
                SFEM_ERROR("create_amg: the space's exchange failed\n");
            auto ret = create_host_buffer<mask_t>(mask_count(n));
            for (ptrdiff_t i = 0; i < n; ++i) {
                if (held->data()[i] != 0) mask_set(i, ret->data());
            }
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) return smesh::to_device(ret);
#endif
            return ret;
        }

        // The first n entries.
        template <typename T>
        SharedBuffer<T> part_of(const SharedBuffer<T> &buffer, const ptrdiff_t n) {
            if (ptrdiff_t(buffer->size()) == n) return buffer;
            return smesh::Buffer<T>::own(n, buffer->data(), [buffer](void *) {}, buffer->mem_space());
        }

        // One cycle from zero, a preconditioner.
        std::shared_ptr<Multigrid<real_t>> one_cycle(const ExecutionSpace es) {
            auto ret = create_mg<real_t>(es);
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) ret->blas() = d_level_blas();
#endif
            ret->set_max_it(1);
            ret->set_atol(0);
            ret->set_initial_guess_zero(true);
            ret->verbose = false;
            return ret;
        }

        // Blocks in 16 bits; the single entries of a scalar problem stay as they are.
        std::shared_ptr<Operator<real_t>> operator_of(const AMGLevel &level, const ExecutionSpace es) {
            const auto matrix = to_space(level.A, es);
            return matrix->block_size() > 1 ? product_op(encode(*matrix, true)) : product_op(matrix, es);
        }

        bool add_node_blocks(const ptrdiff_t      n,
                             const int            bs,
                             const count_t *const rowptr,
                             const idx_t *const   colidx,
                             const AddNodeBlocks &add,
                             float *const         values,
                             const ExecutionSpace es) {
            if (bs != 3) SFEM_ERROR("amg_matrix: blocks of %d to add\n", bs);
            const auto blocks = level_buffer<real_t>(6 * n, es);
            blas<real_t>(es)->zeros(6 * n, blocks->data());
            if (add(blocks->data()) != SFEM_SUCCESS) return false;
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                d_add_node_blocks(n, rowptr, colidx, blocks->data(), values, default_device_stream());
                return true;
            }
#endif
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                if (float *const D = bsr_diagonal_block(i, rowptr, colidx, bs, values)) add_node_block(&blocks->data()[6 * i], D);
            }
            return true;
        }

        // Over the ranks the ghosts' rows are there too, of the elements here.
        std::shared_ptr<AMGMatrix> assemble(const std::shared_ptr<BSRTangent> &tangent,
                                            const real_t *const                x,
                                            const mask_t *const                constrained,
                                            const AddNodeBlocks               &add    = {},
                                            const bool                         stored = false) {
            SFEM_TRACE_SCOPE("amg::assemble");
            if (!tangent || tangent->assemble(x, stored) != SFEM_SUCCESS) return nullptr;
            const auto      es     = tangent->execution_space();
            const int       bs     = tangent->block_size();
            const auto      graph  = tangent->graph();
            const ptrdiff_t n      = graph->n_nodes();
            const auto      rowptr = graph->rowptr();
            const auto      colidx = graph->colidx();
            const ptrdiff_t nnz    = graph->nnz();
            // The tangent lives as long as the buffer that shows its values.
            const auto values = smesh::Buffer<float>::own(
                    nnz * bs * bs,
                    static_cast<float *>(tangent->values()),
                    [tangent](void *) {},
                    es == EXECUTION_SPACE_DEVICE ? smesh::MEMORY_SPACE_DEVICE : smesh::MEMORY_SPACE_HOST);
            if (add && !add_node_blocks(n, bs, rowptr->data(), colidx->data(), add, values->data(), es)) return nullptr;
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                const auto ret = d_amg_matrix(n, n, bs, bs, rowptr, colidx, values);
                d_constrain(*ret, constrained, default_device_stream());
                return ret;
            }
#endif
            const count_t *const row = rowptr->data();
            const idx_t *const   col = colidx->data();
            float *const         v   = values->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                for (count_t k = row[i]; k < row[i + 1]; ++k) {
                    const ptrdiff_t j = col[k];
                    for (int d = 0; d < bs; ++d) {
                        for (int e = 0; e < bs; ++e) {
                            if (!mask_get(j * bs + e, constrained) && !mask_get(i * bs + d, constrained)) continue;
                            v[(ptrdiff_t(k) * bs + d) * bs + e] = i == j && d == e;
                        }
                    }
                }
            }
            return h_bsr_spmv<count_t, idx_t, float, real_t>(n, n, bs, bs, rowptr, colidx, values, real_t(1));
        }

        // The rows of the nodes owned here, which come first.
        std::shared_ptr<AMGMatrix> owned_rows(const std::shared_ptr<AMGMatrix> &A, const std::shared_ptr<AMGHalo> &halo) {
            if (!halo) return A;
            const ptrdiff_t n = halo->owned(), columns = halo->local();
            const int       bs     = A->block_size();
            const auto      rowptr = part_of(A->row_ptr, n + 1);
            const ptrdiff_t nnz    = copy_to_host(rowptr)->data()[n];
            const auto      colidx = part_of(A->col_idx, nnz);
            const auto      values = part_of(A->values, nnz * bs * bs);
#ifdef SFEM_ENABLE_CUDA
            if (rowptr->mem_space() == smesh::MEMORY_SPACE_DEVICE)
                return d_amg_matrix(n, columns, bs, bs, rowptr, colidx, values);
#endif
            return h_bsr_spmv<count_t, idx_t, float, real_t>(n, columns, bs, bs, rowptr, colidx, values, real_t(1));
        }

        // The levels of a hierarchy, which `cycle` may have some of already; `prolongation` to the last of those.
        void add_levels(AMGHierarchy                            &hierarchy,
                        const AMGOptions                        &options,
                        const ExecutionSpace                     es,
                        const std::shared_ptr<Operator<real_t>> &A,
                        std::shared_ptr<Operator<real_t>>        prolongation,
                        Multigrid<real_t>                       &cycle) {
            SFEM_TRACE_SCOPE("amg::add_levels");
            const int last = int(hierarchy.levels.size()) - 1;
            for (int l = 0; l <= last; ++l) {
                auto        &level = hierarchy.levels[l];
                const Layout here{level.halo, level.A->row_block_size()};
                const auto   op = l == 0 && A ? A : with_ghosts(operator_of(level, es), here, here);
                if (l == last) {
                    std::shared_ptr<Operator<real_t>> solver;
                    if (hierarchy.gathered) {
                        auto rest = one_cycle(es);
                        add_levels(*hierarchy.gathered, options, es, nullptr, nullptr, *rest);
                        solver = gathered_op(here, rest, es);
                    } else if (hierarchy.coarsest_inverse) {
                        solver = dense_op(level.A->rows(), hierarchy.coarsest_inverse, es);
                    } else {
                        solver = smoother(op, level, options, es);
                    }
                    cycle.add_level(op, solver, prolongation, nullptr);
                    break;
                }
                const auto                        P = to_space(level.prolongation, es);
                const auto                        R = to_space(level.restriction, es);
                const Layout                      coarse{hierarchy.levels[l + 1].halo, P->col_block_size()};
                std::shared_ptr<Operator<real_t>> restriction, to_here;
                if (here.block > 1) {
                    const auto codes = encode(*P, false);
                    restriction      = transposed_op(codes, R);
                    to_here          = product_op(codes);
                } else {
                    restriction = transposed_op(P, R, es);
                    to_here     = product_op(P, es);
                }
                cycle.add_level(op, smoother(op, level, options, es), prolongation, with_ghosts(restriction, coarse, here));
                prolongation = with_ghosts(to_here, here, coarse);
                level        = {};  // before the next level's codes
            }
        }

    }  // namespace

    void prepare_amg(const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) d_prepare_dense_inverse();
#endif
    }

    std::shared_ptr<AMGMatrix> amg_matrix(const std::shared_ptr<Function> &f,
                                          const real_t *const              x,
                                          const ExecutionSpace             es,
                                          const AddNodeBlocks             &add) {
        return amg_matrix(BSRTangent::create(f, es, sizeof(float)), x, constrained_dofs(f, es), add);
    }

    std::shared_ptr<AMGMatrix> amg_matrix(const std::shared_ptr<BSRTangent> &tangent,
                                          const real_t *const                x,
                                          const SharedBuffer<mask_t>        &constrained,
                                          const AddNodeBlocks               &add,
                                          const bool                         stored) {
        if (tangent && tangent->values_type() != smesh::SMESH_FLOAT32) SFEM_ERROR("amg_matrix: a tangent in single precision\n");
        return assemble(tangent, x, constrained->data(), add, stored);
    }

    class AffineMultigrid::Impl {
    public:
        std::shared_ptr<AffineSpaces>                    spaces;
        AMGOptions                                       options;
        ExecutionSpace                                   es;
        std::shared_ptr<Multigrid<real_t>>               cycle;
        std::vector<std::shared_ptr<Chebyshev3<real_t>>> smoothers;
        std::shared_ptr<Operator<real_t>>                prolongation;  // to the last level so far
        // The levels before that of the first groups' nodes: one, where they are the corners of elements of order two.
        int before{0};
        // Kept for other normals: the matrix whose nodes the groups are of, and the inverse blocks of the levels with normals,
        // none held.
        std::shared_ptr<AMGMatrix> finest;
        struct HeldBlocks {
            std::shared_ptr<HeldNormals> normals;
            SharedBuffer<float>          free, now;
            std::shared_ptr<JoinedNodes> joined;
        };
        std::vector<HeldBlocks> held;
        std::vector<std::shared_ptr<JoinedNodes>> joins;  // of the levels that have some
        // What the levels' operators read, for `account`.
        std::vector<AMGCodes> codes;

        // The operator that applies the matrix of level l, or `given`.
        std::shared_ptr<Operator<real_t>> op_of(const int                                l,
                                                const std::shared_ptr<AMGMatrix>        &matrix,
                                                const std::shared_ptr<Operator<real_t>> &given = nullptr) {
            if (given) return given;
            if (matrix->block_size() == 1) return product_op(matrix, es);
            codes.resize(std::max(codes.size(), size_t(l + 1)));
            codes[l] = encode(*matrix, true, l > before ? spaces->levels[l - before - 1].frame : nullptr);
            auto op  = product_op(codes[l]);
            // The codes' product is the only one for these blocks on the device.
            matrix->apply_ = [op](const real_t *const x, real_t *const y) { op->apply(x, y); };
            return op;
        }

        // The coarsest level's: the inverse, or the smoother where a large number of separate bodies leaves too many
        // unknowns for one.
        std::shared_ptr<Operator<real_t>> solver_of(const std::shared_ptr<Operator<real_t>> &op,
                                                    const std::shared_ptr<AMGMatrix>        &matrix) const {
            constexpr ptrdiff_t LARGEST = 5000;
            if (matrix->rows() > std::max(LARGEST, options.resolved(es).coarsest_dofs)) {
                return smoother(op, smoothed_level(matrix), options, es);
            }
            return dense_op(matrix->rows(), dense_inverse(*matrix, rigid_modes(*spaces)), es);
        }

        // The inverse blocks with the normals held, if there are any.
        SharedBuffer<float> hold(const std::shared_ptr<HeldNormals> &normals,
                                 const SharedBuffer<float>          &inverse_diagonal,
                                 const std::shared_ptr<JoinedNodes> &joined) {
            if (!normals) return inverse_diagonal;
            held.push_back({normals, inverse_diagonal, level_buffer<float>(inverse_diagonal->size(), es), joined});
            blas<float>(es)->copy(held.back().now->size(), held.back().free->data(), held.back().now->data());
            hold_blocks(held.back());
            return held.back().now;
        }

        void start(const std::shared_ptr<AffineSpaces> &s, const AMGOptions &o, const ExecutionSpace space) {
            spaces  = s;
            options = o;
            es      = space;
            cycle   = one_cycle(es);
            cycle->set_cycle_type(Multigrid<real_t>::CycleType::K);
        }

        void add_level(const std::shared_ptr<HeldNormals>      &normals,
                       const std::shared_ptr<Operator<real_t>> &op,
                       const SharedBuffer<float>               &inverse_diagonal,
                       const std::shared_ptr<JoinedNodes>      &joined,
                       const int                                bs,
                       const real_t                             lambda,
                       const std::shared_ptr<Operator<real_t>> &restriction) {
            if (joined) joins.push_back(joined);
            smoothers.push_back(smoother(op, hold(normals, inverse_diagonal, joined), joined, bs, lambda, options, es));
            cycle->add_level(op, smoothers.back(), prolongation, restriction);
        }

        // The finest level of Multigrid::correct, which reads its rows and restriction.
        void add_unsmoothed(const ptrdiff_t rows, const std::shared_ptr<Operator<real_t>> &restriction) {
            const auto none =
                    make_team_lambda_op<real_t>(rows, rows, false, [](const Team &, const real_t *const, real_t *const) {
                        SFEM_ERROR("AffineMultigrid: made for Multigrid::correct alone\n");
                    });
            cycle->add_level(none, none, nullptr, restriction);
        }

        // The level of a mesh of elements of order two and those that follow from its corners.
        void add_mesh(const ElementLevel &mesh) {
            const auto &corners     = spaces->corners;
            const auto &normals     = spaces->normals;
            const auto  restriction = restriction_op(corners, normals);
            before                  = 1;
            if (mesh.inverse_diagonal) {
                add_level(normals, mesh.op, mesh.inverse_diagonal, mesh.joined, spaces->components, mesh.lambda, restriction);
            } else {
                add_unsmoothed(mesh.op->rows(), restriction);
            }
            prolongation = prolongation_op(corners, normals);
            if (normals) {
                if (!spaces->corner_normals) spaces->corner_normals = create_corner_normals(*corners, *normals);
                update_corner_normals(*corners, *normals, *spaces->corner_normals);
            }
            add_levels(mesh.corners);
        }

        // The levels of the groups' nodes, whose matrix is A, and of the groups.
        void add_levels(std::shared_ptr<AMGMatrix>               A,
                        const std::shared_ptr<Operator<real_t>> &given    = nullptr,
                        bool                                     smoothed = true) {
            const int last = before + int(spaces->levels.size());
            for (int l = before; l <= last; ++l) {
                if (options.verbose) {
                    printf("amg level %d: %td dofs, %.1f blocks per row\n",
                           l,
                           A->rows(),
                           double(A->col_idx->size()) * A->block_size() / double(A->rows()));
                }
                const int g = l - before;
                if (!smoothed && l < last) {
                    add_unsmoothed(A->rows(), restriction_op(spaces, g));
                    prolongation = prolongation_op(spaces, g);
                    A            = galerkin(*spaces, g, *A);
                    smoothed     = true;
                    continue;
                }
                const auto op      = op_of(l, A, l == before ? given : nullptr);
                const auto normals = g == 0 ? spaces->group_normals() : nullptr;
                if (l == last && g > 0) {
                    cycle->add_level(op, solver_of(op, A), prolongation, nullptr);
                    break;
                }
                const auto   level  = smoothed_level(A);
                const real_t lambda = (given && l == before ? GIVEN_ALLOWANCE : 1) * level.lambda;
                // Of too few nodes for groups there is but this one.
                const auto restriction = l == last ? nullptr : restriction_op(spaces, g);
                add_level(normals, op, level.inverse_diagonal, level.joined, A->block_size(), lambda, restriction);
                if (l == last) break;
                if (normals) finest = A;
                prolongation = prolongation_op(spaces, g);
                A            = galerkin(*spaces, g, *A);
            }
        }

        std::shared_ptr<void> shared_work() const {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) return d_shared_work();
#endif
            return nullptr;
        }

        void hold_blocks(const HeldBlocks &h) const {
            hold_normals(*h.normals, spaces->components, h.free->data(), h.now->data(), es);
            if (h.joined) hold_joined(*h.joined, h.normals.get(), h.now);
        }
    };

    AffineMultigrid::AffineMultigrid() : impl_(std::make_unique<Impl>()) {}
    AffineMultigrid::~AffineMultigrid() = default;

    const std::shared_ptr<Multigrid<real_t>> &AffineMultigrid::cycle() const { return impl_->cycle; }

    std::shared_ptr<AffineMultigrid> AffineMultigrid::create(const std::shared_ptr<AffineSpaces>     &spaces,
                                                             const std::shared_ptr<AMGMatrix>        &A,
                                                             const AMGOptions                        &options,
                                                             const std::shared_ptr<Operator<real_t>> &finest,
                                                             const bool                               smoothed) {
        SFEM_TRACE_SCOPE("AffineMultigrid::create");
        std::shared_ptr<AffineMultigrid> ret(new AffineMultigrid());
        auto                            &impl = *ret->impl_;
        impl.start(spaces,
                   options,
                   A->values->mem_space() == smesh::MEMORY_SPACE_DEVICE ? EXECUTION_SPACE_DEVICE : EXECUTION_SPACE_HOST);
        const auto work = impl.shared_work();
        if (spaces->corners && !smoothed) {
            impl.add_mesh({A, nullptr, nullptr, 0, galerkin(*spaces->corners, *A)});
        } else if (spaces->corners) {
            const auto   level  = smoothed_level(A);
            const real_t lambda = (finest ? GIVEN_ALLOWANCE : 1) * level.lambda;
            impl.add_mesh(
                    {impl.op_of(0, A, finest), level.inverse_diagonal, level.joined, lambda, galerkin(*spaces->corners, *A)});
        } else {
            impl.add_levels(A, finest, smoothed);
        }
        return ret;
    }

    std::shared_ptr<AffineMultigrid> AffineMultigrid::create(const std::shared_ptr<AffineSpaces> &spaces,
                                                             const ElementLevel                  &mesh,
                                                             const AMGOptions                    &options) {
        SFEM_TRACE_SCOPE("AffineMultigrid::create");
        std::shared_ptr<AffineMultigrid> ret(new AffineMultigrid());
        ret->impl_->start(spaces, options, mesh.op->execution_space());
        const auto work = ret->impl_->shared_work();
        ret->impl_->add_mesh(mesh);
        return ret;
    }

    void AffineMultigrid::update_normals(const bool coarse) {
        SFEM_TRACE_SCOPE("AffineMultigrid::update_normals");
        auto &impl = *impl_;
        if (!impl.spaces->normals) SFEM_ERROR("AffineMultigrid: made for spaces without normals\n");
        if (impl.spaces->corners)
            update_corner_normals(*impl.spaces->corners, *impl.spaces->normals, *impl.spaces->corner_normals);
        for (const auto &h : impl.held) impl.hold_blocks(h);
        if (!coarse || impl.spaces->levels.empty()) return;
        if (!impl.finest) SFEM_ERROR("AffineMultigrid: made for Multigrid::correct alone\n");
        const auto work   = impl.shared_work();
        const int last   = impl.before + int(impl.spaces->levels.size());
        auto      matrix = impl.finest;
        for (int l = impl.before + 1; l <= last; ++l) {
            matrix        = galerkin(*impl.spaces, l - impl.before - 1, *matrix);
            const auto op = impl.op_of(l, matrix);
            if (l == last) {
                impl.cycle->set_level(l, op, impl.solver_of(op, matrix));
                break;
            }
            set_operator(*impl.smoothers[l], op, inverse_diagonal_blocks(*matrix), nullptr, matrix->block_size(), impl.es);
            impl.cycle->set_level(l, op, impl.smoothers[l]);
        }
    }

    void AffineMultigrid::account(MemoryLedger &ledger) const {
        const auto add = [&](const auto &...buffers) { (ledger.add(MemoryLedger::STEP, buffers), ...); };
        for (const auto &c : impl_->codes) add(c.row_ptr, c.col_idx, c.codes, c.rest);
        for (const auto &level : impl_->spaces->levels) add(level.of_node, level.first, level.nodes, level.frame);
        for (const auto &h : impl_->held) add(h.free, h.now);
        for (const auto &j : impl_->joins) add(j->nodes, j->place, j->inverse, j->beside);
        if (impl_->finest) add(impl_->finest->values);
    }

    std::shared_ptr<AffineSpaces> create_affine_spaces(const std::shared_ptr<Function> &f,
                                                       const ExecutionSpace             es,
                                                       const AMGOptions                &options) {
        const auto fs = f->space();
        if (fs->mesh()->comm()->size() > 1) SFEM_ERROR("create_affine_spaces: on one rank only\n");
        const auto held  = copy_to_host(constrained_dofs(f, es));
        const int  bs = fs->block_size(), dim = fs->mesh()->spatial_dimension();
        auto       space = near_null_space(bs, fs->points(), held, nullptr);
        if (const auto corners = create_corner_transfer(*fs, held, space)) {
            auto ret = create_affine_spaces(
                    bs, dim, space.points, corners->held_corners, corners->row_ptr, corners->col_idx, options.resolved(es));
            ret->corners = corners;
            return to_space(ret, es);
        }
        const auto graph = fs->element_node_graph(es);
        return to_space(create_affine_spaces(bs,
                                             dim,
                                             fs->points(),
                                             held,
                                             copy_to_host(graph->rowptr()),
                                             copy_to_host(graph->colidx()),
                                             options.resolved(es)),
                        es);
    }

    std::shared_ptr<Multigrid<real_t>> create_amg(const std::shared_ptr<Function>         &f,
                                                  const SharedBuffer<real_t>              &x,
                                                  const ExecutionSpace                     es,
                                                  const AMGOptions                        &options,
                                                  const std::shared_ptr<Operator<real_t>> &A,
                                                  const std::shared_ptr<AffineSpaces>     &spaces) {
        SFEM_TRACE_SCOPE("create_amg");
        prepare_amg(es);
        const auto fs = f->space();
        const int  bs = fs->block_size();
        if (bs > 3 || (bs > 1 && bs != fs->mesh()->spatial_dimension())) {
            SFEM_ERROR("create_amg: a scalar or a displacement, not %d components in %dD\n", bs, fs->mesh()->spatial_dimension());
        }

        const auto          halo  = AMGHalo::create(*fs);
        const auto          mask  = constrained_dofs(f, es);
        const real_t *const state = x ? x->data() : nullptr;
        // Null: with no operator given, or of elements that have none.
        const auto by_elements = [&](const std::shared_ptr<CornerTransfer> &corners) -> std::shared_ptr<ElementLevel> {
            if (!A || !element_level_supported(*f, corners.get())) return nullptr;
            auto ret = create_element_level(f, state, A, *corners);
            if (!ret) SFEM_ERROR("create_amg: the elements' tangents could not be made\n");
            ret->lambda *= GIVEN_ALLOWANCE;
            return ret;
        };
        const auto assembled = [&]() {
            auto ret = assemble(BSRTangent::create(f, es, sizeof(float)), state, mask->data());
            if (!ret) SFEM_ERROR("create_amg: the Hessian could not be assembled\n");
            return ret;
        };

        if (options.coarse_space == AMGCoarseSpace::AFFINE) {
            const auto affine = spaces ? spaces : create_affine_spaces(f, es, options);
            if (const auto mesh = by_elements(affine->corners)) return AffineMultigrid::create(affine, *mesh, options)->cycle();
            return AffineMultigrid::create(affine, assembled(), options, A)->cycle();
        }

        auto space   = near_null_space(bs, fs->points(), copy_to_host(mask), halo.get());
        auto corners = to_space(create_corner_transfer(*fs, space.held, space), es);
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            if (space.points) space.points = corners ? smesh::to_device(space.points) : fs->mesh()->device_points_SoA();
            space.held = corners ? corners->held_corners : mask;
        }
#endif

        auto                              ret = one_cycle(es);
        std::shared_ptr<Operator<real_t>> prolongation, finest = A;
        std::shared_ptr<AMGMatrix>        matrix;
        if (corners) {
            const Layout here{halo, bs}, coarse{corners->halo, bs};
            const auto   restriction = with_ghosts(restriction_op(corners), coarse, here);
            real_t       lambda      = 0;
            if (const auto mesh = by_elements(corners)) {
                lambda = mesh->lambda;
                ret->add_level(
                        A, smoother(A, mesh->inverse_diagonal, mesh->joined, bs, lambda, options, es), nullptr, restriction);
                matrix = mesh->corners;
            } else {
                matrix           = assembled();
                auto       level = smoothed_level(owned_rows(matrix, halo), halo);
                const auto op    = A ? A : with_ghosts(operator_of(level, es), here, here);
                level.lambda *= A ? GIVEN_ALLOWANCE : 1;
                lambda = level.lambda;
                matrix = galerkin(*corners, *matrix);
                ret->add_level(op, smoother(op, level, options, es), nullptr, restriction);
            }
            prolongation = with_ghosts(prolongation_op(corners), here, coarse);
            finest       = nullptr;
            // The sums on every rank, whichever of them prints.
            const auto comm = fs->mesh()->comm();
            const auto dofs = comm->sum(fs->n_dofs_owned()), corner_dofs = comm->sum(matrix->rows());
            if (options.verbose && comm->rank() == 0) {
                printf("amg: %td dofs, lambda %g, to the %td of the corners\n", dofs, double(lambda), corner_dofs);
            }
        } else {
            matrix = owned_rows(assembled(), halo);
        }

        auto hierarchy = smoothed_aggregation(matrix, space, options, corners ? corners->halo : halo);
        matrix         = nullptr;
        if (finest) hierarchy.levels[0].lambda *= GIVEN_ALLOWANCE;
        add_levels(hierarchy, options, es, finest, prolongation, *ret);
        return ret;
    }

}  // namespace sfem
