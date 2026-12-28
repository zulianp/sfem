#include "sfem_amg.hpp"

#include <cstdio>

#include "sfem_API.hpp"
#include "sfem_BSRTangent.hpp"
#include "sfem_Chebyshev3.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_fresh_buffer.hpp"
#include "sfem_mask.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "sfem_BSR_cuda.hpp"
#include "smesh_device_arrays.hpp"
#include "sfem_amg_cuda.hpp"
#endif

namespace sfem {

    namespace {

#ifdef SFEM_ENABLE_CUDA
        std::shared_ptr<Operator<real_t>> device_product_op(const ptrdiff_t              block_rows,
                                                            const ptrdiff_t              block_cols,
                                                            const int                    rb,
                                                            const int                    cb,
                                                            const SharedBuffer<count_t> &h_rowptr,
                                                            const SharedBuffer<idx_t>   &h_colidx,
                                                            const SharedBuffer<float>   &h_values) {
            const auto   rowptr = smesh::to_device(h_rowptr);
            const auto   colidx = smesh::to_device(h_colidx);
            const auto   values = smesh::to_device(h_values);
            const double mean   = double(h_rowptr->data()[block_rows]) / double(block_rows);
            // Threads per block row: about two blocks for each.
            int group = 1;
            while (group < 32 && 2 * group < mean) group *= 2;
            void *const stream = default_device_stream();
            return make_op<real_t>(
                    block_rows * rb,
                    block_cols * cb,
                    [=](const real_t *const x, real_t *const y) {
                        if (d_bsr_spmv_rectangular<count_t, idx_t, float, real_t>(block_rows,
                                                                                  rb,
                                                                                  cb,
                                                                                  rowptr->data(),
                                                                                  colidx->data(),
                                                                                  values->data(),
                                                                                  real_t(1),
                                                                                  x,
                                                                                  y,
                                                                                  group,
                                                                                  stream) != SFEM_SUCCESS) {
                            SFEM_ERROR("create_amg: no device product for blocks of %d x %d\n", rb, cb);
                        }
                    },
                    EXECUTION_SPACE_DEVICE);
        }
#endif

        // y += A x
        std::shared_ptr<Operator<real_t>> product_op(const std::shared_ptr<AMGMatrix> &A, const ExecutionSpace es) {
            const int rb = A->row_block_size(), cb = A->col_block_size();
#ifdef SFEM_ENABLE_CUDA
            if (es == EXECUTION_SPACE_DEVICE) {
                return device_product_op(A->rows() / rb, A->cols() / cb, rb, cb, A->row_ptr, A->col_idx, A->values);
            }
#endif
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
                return device_product_op(n, n, 1, 1, rowptr, colidx, M);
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

        template <typename T>
        SharedBuffer<T> on_host(const SharedBuffer<T> &buffer) {
#ifdef SFEM_ENABLE_CUDA
            if (buffer->mem_space() == smesh::MEMORY_SPACE_DEVICE) {
                const ptrdiff_t n   = buffer->size();
                auto            ret = create_fresh_buffer<T>(n);
                T *const        to  = ret->data();
                // The pages, by all threads: the copy would fault them in one after the other.
#pragma omp parallel for schedule(static)
                for (ptrdiff_t i = 0; i < n; ++i) to[i] = 0;
                smesh::device::device_to_host(n, buffer->data(), to);
                return ret;
            }
#endif
            return buffer;
        }

        // The Hessian on the host, assembled in `es`; the rows and columns of the constrained dofs are those
        // of the identity.
        std::shared_ptr<AMGMatrix> assemble(const std::shared_ptr<Function> &f,
                                            const real_t *const              x,
                                            const mask_t *const              constrained,
                                            const ExecutionSpace             es) {
            SFEM_TRACE_SCOPE("amg::assemble");
            const auto      fs      = f->space();
            const int       bs      = fs->block_size();
            const ptrdiff_t n       = fs->n_dofs() / bs;
            const auto      graph   = fs->element_node_graph();
            const ptrdiff_t nnz     = graph->nnz();
            const auto      tangent = BSRTangent::create(f, es, sizeof(float));
            if (!tangent || tangent->assemble(x) != SFEM_SUCCESS) return nullptr;
            // The tangent lives as long as the buffer that shows its values.
            const auto values =
                    on_host(smesh::Buffer<float>::own(nnz * bs * bs,
                                                      static_cast<float *>(tangent->values()),
                                                      [tangent](void *) {},
                                                      es == EXECUTION_SPACE_DEVICE ? smesh::MEMORY_SPACE_DEVICE : smesh::MEMORY_SPACE_HOST));
            const auto   rowptr = graph->rowptr()->data();
            const auto   colidx = graph->colidx()->data();
            float *const v      = values->data();
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const ptrdiff_t j = colidx[k];
                    for (int d = 0; d < bs; ++d) {
                        for (int e = 0; e < bs; ++e) {
                            if (!mask_get(j * bs + e, constrained) && !mask_get(i * bs + d, constrained)) continue;
                            v[(ptrdiff_t(k) * bs + d) * bs + e] = i == j && d == e;
                        }
                    }
                }
            }
            return h_bsr_spmv<count_t, idx_t, float, real_t>(n, n, bs, bs, graph->rowptr(), graph->colidx(), values, real_t(1));
        }

    }  // namespace

    SharedBuffer<real_t> rigid_body_modes(const ptrdiff_t n_nodes, const int dim, const geom_t *const *const points) {
        const int     m      = dim == 2 ? 3 : 6;
        auto          ret    = create_host_buffer<real_t>(n_nodes * dim * m);
        real_t *const modes  = ret->data();
        double        at[3]  = {0, 0, 0};
        for (int d = 0; d < dim; ++d) {
            double sum = 0;
#pragma omp parallel for schedule(static) reduction(+ : sum)
            for (ptrdiff_t i = 0; i < n_nodes; ++i) sum += points[d][i];
            at[d] = sum / double(n_nodes);
        }
#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n_nodes; ++i) {
            real_t *const v = &modes[i * dim * m];
            real_t        p[3];
            for (int d = 0; d < dim; ++d) {
                p[d]         = real_t(points[d][i] - at[d]);
                v[d * m + d] = 1;
            }
            // Rotations of the plane (a, b).
            for (int r = 0; r < m - dim; ++r) {
                const int a = r == 2 ? 2 : r, b = (a + 1) % dim;
                v[a * m + dim + r] = -p[b];
                v[b * m + dim + r] = p[a];
            }
        }
        return ret;
    }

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
        mask        = on_host(mask);
        auto matrix = assemble(f, x ? x->data() : nullptr, mask->data(), es);
        if (!matrix) SFEM_ERROR("create_amg: the Hessian could not be assembled\n");

        const int            modes = bs == 1 ? 1 : (bs == 2 ? 3 : 6);
        SharedBuffer<real_t> near_null;
        if (bs == 1) {
            near_null = create_host_buffer<real_t>(n);
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) near_null->data()[i] = 1;
        } else {
            near_null = rigid_body_modes(n / bs, bs, fs->points()->data());
        }
#pragma omp parallel for schedule(static)
        for (ptrdiff_t i = 0; i < n; ++i) {
            if (!mask_get(i, mask->data())) continue;
            for (int m = 0; m < modes; ++m) near_null->data()[i * modes + m] = 0;
        }

        const auto hierarchy = smoothed_aggregation(matrix, near_null, modes, options);

        auto ret = create_mg<real_t>(es);
        ret->set_max_it(1);
        ret->set_atol(0);
        ret->set_initial_guess_zero(true);
        ret->verbose = false;

        const int                         last = int(hierarchy.levels.size()) - 1;
        std::shared_ptr<Operator<real_t>> prolongation;
        for (int l = 0; l <= last; ++l) {
            const auto &level = hierarchy.levels[l];
            auto        op    = l == 0 && A ? A : product_op(level.A, es);
            const bool  dense = l == last && hierarchy.coarsest_inverse;
            auto        s     = dense ? dense_op(level.A->rows(), hierarchy.coarsest_inverse, es) : smoother(op, level, options, es);
            ret->add_level(op, s, prolongation, l < last ? product_op(level.restriction, es) : nullptr);
            prolongation = l < last ? product_op(level.prolongation, es) : nullptr;
        }
        return ret;
    }

}  // namespace sfem
