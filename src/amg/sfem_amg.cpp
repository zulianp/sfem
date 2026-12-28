#include "sfem_amg.hpp"

#include <cstdio>

#include "sfem_API.hpp"
#include "sfem_Chebyshev3.hpp"
#include "sfem_Function.hpp"
#include "sfem_LinearOperatorFactory.hpp"
#include "sfem_TangentValues.hpp"
#include "sfem_TeamOperator.hpp"
#include "sfem_mask.hpp"

namespace sfem {

    namespace {

        // y += A x
        std::shared_ptr<Operator<real_t>> product_op(const std::shared_ptr<AMGMatrix> &A) {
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
        std::shared_ptr<Operator<real_t>> block_diagonal_op(const ptrdiff_t rows, const int bs, const SharedBuffer<float> &D) {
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
        std::shared_ptr<Operator<real_t>> dense_op(const ptrdiff_t n, const SharedBuffer<float> &M) {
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
            ret->set_preconditioner_op(block_diagonal_op(level.A->rows(), level.A->block_size(), level.inverse_diagonal));
            ret->scale_eig_max = 1;
            ret->scale_eig_min = options.smoother_band;
            ret->set_max_it(options.smoothing_steps);
            ret->set_verbose(false);
            if (ret->init_with_max_eigen_value(level.lambda) != SFEM_SUCCESS) {
                SFEM_ERROR("create_amg: the largest eigenvalue of a level of %td dofs is %g\n", level.A->rows(), double(level.lambda));
            }
            return ret;
        }

        // The Hessian, the rows and columns of the constrained dofs those of the identity.
        std::shared_ptr<AMGMatrix> assemble(Function &f, const real_t *const x, const mask_t *const constrained) {
            SFEM_TRACE_SCOPE("amg::assemble");
            const auto      fs     = f.space();
            const int       bs     = fs->block_size();
            const ptrdiff_t n      = fs->n_dofs() / bs;
            const auto      graph  = bs == 1 ? f.crs_graph() : fs->node_to_node_graph();
            const ptrdiff_t nnz    = graph->nnz();
            const auto      values = create_host_buffer<float>(nnz * bs * bs);
            const auto      rowptr = graph->rowptr()->data();
            const auto      colidx = graph->colidx()->data();
            float *const    v      = values->data();
            if (bs == 1) {
                auto wide = create_host_buffer<real_t>(nnz);
                if (f.hessian_crs(x, rowptr, colidx, wide->data()) != SFEM_SUCCESS) return nullptr;
#pragma omp parallel for schedule(static)
                for (ptrdiff_t k = 0; k < nnz; ++k) v[k] = float(wide->data()[k]);
            } else if (f.hessian_bsr(x, rowptr, colidx, smesh::SMESH_FLOAT32, v) != SFEM_SUCCESS) {
                return nullptr;
            }
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i = 0; i < n; ++i) {
                for (count_t k = rowptr[i]; k < rowptr[i + 1]; ++k) {
                    const ptrdiff_t j = colidx[k];
                    for (int e = 0; e < bs; ++e) {
                        if (!mask_get(j * bs + e, constrained)) continue;
                        for (int d = 0; d < bs; ++d) v[(ptrdiff_t(k) * bs + d) * bs + e] = i == j && d == e;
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
                                                  const std::shared_ptr<Operator<real_t>> &A,
                                                  const ExecutionSpace                     es,
                                                  const AMGOptions                        &options) {
        SFEM_TRACE_SCOPE("create_amg");
        const auto fs = f->space();
        const int  bs = fs->block_size();
        if (fs->mesh()->comm()->size() > 1) SFEM_ERROR("create_amg: on one process only\n");
        if (es != EXECUTION_SPACE_HOST) SFEM_ERROR("create_amg: on the host only\n");
        if (bs > 3 || (bs > 1 && bs != fs->mesh()->spatial_dimension())) {
            SFEM_ERROR("create_amg: a scalar or a displacement, not %d components in %dD\n", bs, fs->mesh()->spatial_dimension());
        }

        const ptrdiff_t n    = fs->n_dofs();
        auto            mask = create_host_buffer<mask_t>(mask_count(n));
        f->constraints_mask(mask->data());
        auto matrix = assemble(*f, x ? x->data() : nullptr, mask->data());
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
            auto        op    = l > 0 ? product_op(level.A) : (A ? A : create_linear_operator(op_type::MATRIX_FREE, f, x, es));
            const bool  dense = l == last && hierarchy.coarsest_inverse;
            auto        s     = dense ? dense_op(level.A->rows(), hierarchy.coarsest_inverse) : smoother(op, level, options, es);
            ret->add_level(op, s, prolongation, l < last ? product_op(level.restriction) : nullptr);
            prolongation = l < last ? product_op(level.prolongation) : nullptr;
        }
        return ret;
    }

}  // namespace sfem
