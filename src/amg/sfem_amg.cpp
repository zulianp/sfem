#include "sfem_amg.hpp"

#include <cstdio>
#include <type_traits>

#include "sfem_API.hpp"
#include "sfem_BSRTangent.hpp"
#include "sfem_Chebyshev3.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_corner_transfer.hpp"
#include "sfem_fresh_buffer.hpp"
#include "sfem_mask.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_amg_cuda.hpp"
#endif

namespace sfem {

    namespace {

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

        // y += P^T x for the coarse nodes [begin, end), blocks of B x M.
        template <int B, int M>
        void add_transposed(const ptrdiff_t begin, const ptrdiff_t end, const AMGMatrix &P, const AMGTranspose &R, const real_t *const x, real_t *const y) {
            const count_t *const rowptr = R.row_ptr->data(), *const entry = R.entry->data();
            const idx_t *const   row    = R.row->data();
            const float *const   values = P.values->data();
            for (ptrdiff_t c = begin; c < end; ++c) {
                real_t sum[M] = {0};
                for (count_t k = rowptr[c]; k < rowptr[c + 1]; ++k) {
                    const float *const  p  = &values[ptrdiff_t(entry[k]) * B * M];
                    const real_t *const xi = &x[ptrdiff_t(row[k]) * B];
#pragma GCC unroll 6
                    for (int b = 0; b < B; ++b) {
#pragma omp simd
                        for (int m = 0; m < M; ++m) sum[m] += real_t(p[b * M + m]) * xi[b];
                    }
                }
                for (int m = 0; m < M; ++m) y[c * M + m] += sum[m];
            }
        }

        // y += P^T x, R the transpose of P.
        std::shared_ptr<Operator<real_t>> transposed_op(const std::shared_ptr<AMGMatrix> &P, const AMGTranspose &R, const ExecutionSpace es) {
            const int rb = P->row_block_size(), cb = P->col_block_size();
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) return d_transposed_op(P, {smesh::to_device(R.row_ptr), smesh::to_device(R.row), smesh::to_device(R.entry)});
#endif
            return make_team_lambda_op<real_t>(P->cols(), P->rows(), false, [P, R, rb, cb](const Team &team, const real_t *const x, real_t *const y) {
                const ptrdiff_t begin = team.begin / cb, end = team.end / cb;
                switch (rb * 10 + cb) {
                    case 11: return add_transposed<1, 1>(begin, end, *P, R, x, y);
                    case 23: return add_transposed<2, 3>(begin, end, *P, R, x, y);
                    case 33: return add_transposed<3, 3>(begin, end, *P, R, x, y);
                    case 36: return add_transposed<3, 6>(begin, end, *P, R, x, y);
                    default: return add_transposed<6, 6>(begin, end, *P, R, x, y);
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

        // y += D x, D in blocks
        std::shared_ptr<Operator<real_t>> block_diagonal_op(const ptrdiff_t            rows,
                                                            const int                  bs,
                                                            const SharedBuffer<float> &D,
                                                            const ExecutionSpace       es) {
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
                        },
                        EXECUTION_SPACE_DEVICE);
            }
#endif
            return make_team_lambda_op<real_t>(
                    rows,
                    rows,
                    false,
                    [bs, D](const Team &team, const real_t *const x, real_t *const y) {
                        const ptrdiff_t begin = team.begin / bs, end = team.end / bs;
                        switch (bs) {
                            case 1: return add_block_diagonal<1>(begin, end, D->data(), x, y);
                            case 2: return add_block_diagonal<2>(begin, end, D->data(), x, y);
                            case 3: return add_block_diagonal<3>(begin, end, D->data(), x, y);
                            default: return add_block_diagonal<6>(begin, end, D->data(), x, y);
                        }
                    },
                    {},
                    true);
        }

        // y += M x, M dense
        std::shared_ptr<Operator<real_t>> dense_op(const ptrdiff_t n, const SharedBuffer<float> &M, const ExecutionSpace es) {
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                // As a matrix with full rows: too small for its indices to cost anything.
                auto rowptr = create_host_buffer<count_t>(n + 1);
                auto colidx = create_host_buffer<idx_t>(n * n);
                for (ptrdiff_t i = 0; i < n; ++i) {
                    rowptr->data()[i + 1] = count_t((i + 1) * n);
                    for (ptrdiff_t j = 0; j < n; ++j) colidx->data()[i * n + j] = idx_t(j);
                }
                return d_amg_matrix(n, n, 1, 1, smesh::to_device(rowptr), smesh::to_device(colidx), smesh::to_device(M));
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

        std::shared_ptr<Operator<real_t>> smoother(const std::shared_ptr<Operator<real_t>> &A,
                                                   const AMGLevel                          &level,
                                                   const AMGOptions                        &options,
                                                   const ExecutionSpace                     es) {
            auto ret = create_cheb3<real_t>(A, es);
            ret->set_preconditioner_op(block_diagonal_op(level.A->rows(), level.A->block_size(), level.inverse_diagonal, es));
            ret->scale_eig_max = 1;
            ret->scale_eig_min = options.smoother_band;
            ret->set_max_it(options.smoothing_steps);
            ret->set_verbose(false);
            if (ret->init_with_max_eigen_value(level.lambda) != SFEM_SUCCESS) {
                SFEM_ERROR("create_amg: the largest eigenvalue of a level of %td dofs is %g\n", level.A->rows(), double(level.lambda));
            }
            return ret;
        }

        // The Hessian in `es`; the rows and columns of the constrained dofs are those of the identity.
        std::shared_ptr<AMGMatrix> assemble(const std::shared_ptr<Function> &f,
                                            const real_t *const              x,
                                            const mask_t *const              constrained,
                                            const ExecutionSpace             es) {
            SFEM_TRACE_SCOPE("amg::assemble");
            const auto      fs      = f->space();
            const int       bs      = fs->block_size();
            const ptrdiff_t n       = fs->n_dofs() / bs;
            const auto      tangent = BSRTangent::create(f, es, sizeof(float));
            if (!tangent || tangent->assemble(x) != SFEM_SUCCESS) return nullptr;
            const auto graph  = tangent->graph();
            const auto rowptr = graph->rowptr();
            const auto colidx = graph->colidx();
            // The tangent lives as long as the buffer that shows its values.
            const auto values = smesh::Buffer<float>::own(graph->nnz() * bs * bs,
                                                          static_cast<float *>(tangent->values()),
                                                          [tangent](void *) {},
                                                          es == EXECUTION_SPACE_DEVICE ? smesh::MEMORY_SPACE_DEVICE : smesh::MEMORY_SPACE_HOST);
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

    }  // namespace

    std::shared_ptr<Multigrid<real_t>> create_amg(const std::shared_ptr<Function>         &f,
                                                  const SharedBuffer<real_t>              &x,
                                                  const ExecutionSpace                     es,
                                                  const AMGOptions                        &options,
                                                  const std::shared_ptr<Operator<real_t>> &A) {
        SFEM_TRACE_SCOPE("create_amg");
        const auto fs = f->space();
        const int  bs = fs->block_size();
        if (fs->mesh()->comm()->size() > 1) SFEM_ERROR("create_amg: on one process only\n");
        if (bs > 3 || (bs > 1 && bs != fs->mesh()->spatial_dimension())) {
            SFEM_ERROR("create_amg: a scalar or a displacement, not %d components in %dD\n", bs, fs->mesh()->spatial_dimension());
        }

        const ptrdiff_t n    = fs->n_dofs();
        auto            mask = create_buffer<mask_t>(mask_count(n), es);
        f->constraints_mask(mask->data());
        auto matrix = assemble(f, x ? x->data() : nullptr, mask->data(), es);
        if (!matrix) SFEM_ERROR("create_amg: the Hessian could not be assembled\n");

        auto space   = near_null_space(bs, fs->points(), copy_to_host(mask));
        auto corners = to_space(create_corner_transfer(*fs, space.held, space), es);
#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            if (space.points) space.points = corners ? smesh::to_device(space.points) : fs->mesh()->device_points_SoA();
            space.held = corners ? corners->held_corners : mask;
        }
#endif

        auto ret = create_mg<real_t>(es);
        ret->set_max_it(1);
        ret->set_atol(0);
        ret->set_initial_guess_zero(true);
        ret->verbose = false;

        std::shared_ptr<Operator<real_t>> prolongation;
        const auto operator_of = [&](const AMGLevel &level) { return ret->n_levels() == 0 && A ? A : product_op(level.A, es); };
        if (corners) {
            const auto level = smoothed_level(matrix);
            const auto op    = operator_of(level);
            matrix           = galerkin(*corners, *matrix);
            if (!matrix) SFEM_ERROR("create_amg: a corner has too many neighbours for the device\n");
            ret->add_level(op, smoother(op, level, options, es), nullptr, restriction_op(corners));
            prolongation = prolongation_op(corners);
            if (options.verbose) {
                printf("amg: %td dofs, lambda %g, to the %td of the corners\n", n, double(level.lambda), matrix->rows());
            }
        }

        const auto hierarchy = smoothed_aggregation(matrix, space, options);
        const int  last      = int(hierarchy.levels.size()) - 1;
        for (int l = 0; l <= last; ++l) {
            const auto &level = hierarchy.levels[l];
            const auto  op    = operator_of(level);
            const bool  dense = l == last && hierarchy.coarsest_inverse;
            const auto  s = dense ? dense_op(level.A->rows(), hierarchy.coarsest_inverse, es) : smoother(op, level, options, es);
            const auto  P = l < last ? to_space(level.prolongation, es) : nullptr;
            ret->add_level(op, s, prolongation, P ? transposed_op(P, level.restriction, es) : nullptr);
            prolongation = P ? product_op(P, es) : nullptr;
        }
        return ret;
    }

}  // namespace sfem
