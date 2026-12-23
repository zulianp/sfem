#include "sfem_CholmodSolver.hpp"

#include <cholmod.h>

#include <cmath>
#include <cstring>
#include <type_traits>

namespace sfem {

    static_assert(std::is_same<count_t, int>::value && std::is_same<idx_t, int>::value,
                  "CholmodSolver uses CHOLMOD's int interface");
    static_assert(std::is_same<real_t, double>::value, "CholmodSolver requires double precision");

    class CholmodSolver::Impl {
    public:
        cholmod_common  common;
        cholmod_sparse* A{nullptr};
        cholmod_factor* LL{nullptr};   // supernodal LL^T
        cholmod_factor* LDL{nullptr};  // simplicial LDL^T, same ordering
        cholmod_factor* last{nullptr};
        ptrdiff_t       n{0};
        ptrdiff_t       negative_pivots{-1};  // DEBUG(hexfine)

        Impl() {
            cholmod_start(&common);
            common.print                      = 0;
            common.supernodal                 = CHOLMOD_SUPERNODAL;
            common.quick_return_if_not_posdef = 1;
        }

        ~Impl() {
            clear();
            cholmod_finish(&common);
        }

        void clear() {
            if (LL) cholmod_free_factor(&LL, &common);
            if (LDL) cholmod_free_factor(&LDL, &common);
            if (A) cholmod_free_sparse(&A, &common);
            last = nullptr;
        }

        void set_values(const real_t* const SFEM_RESTRICT values) {
            const count_t nnz = ((const count_t*)A->p)[n];
            std::memcpy(A->x, values, sizeof(real_t) * nnz);
        }
    };

    CholmodSolver::CholmodSolver() : impl_(std::make_unique<Impl>()) {}
    CholmodSolver::~CholmodSolver() = default;

    std::shared_ptr<CholmodSolver> CholmodSolver::create() { return std::make_shared<CholmodSolver>(); }

    int CholmodSolver::analyse(const ptrdiff_t n, const SharedBuffer<count_t>& rowptr, const SharedBuffer<idx_t>& colidx) {
        SFEM_TRACE_SCOPE("CholmodSolver::analyse");

        auto& impl = *impl_;
        impl.clear();
        impl.n = n;

        const count_t nnz = rowptr->data()[n];

        // Symmetric (stype 1: the upper triangle is used), CSR of a symmetric pattern = CSC
        impl.A = cholmod_allocate_sparse(n, n, nnz, /*sorted*/ 1, /*packed*/ 1, /*stype*/ 1, CHOLMOD_REAL, &impl.common);
        if (!impl.A) {
            SFEM_ERROR("CholmodSolver: cholmod_allocate_sparse failed\n");
        }

        std::memcpy(impl.A->p, rowptr->data(), sizeof(count_t) * (n + 1));
        std::memcpy(impl.A->i, colidx->data(), sizeof(idx_t) * nnz);
        std::memset(impl.A->x, 0, sizeof(real_t) * nnz);

        impl.common.supernodal = CHOLMOD_SUPERNODAL;
        impl.LL                = cholmod_analyze(impl.A, &impl.common);

        impl.common.supernodal = CHOLMOD_SIMPLICIAL;
        impl.common.final_ll   = 0;
        impl.LDL               = cholmod_analyze(impl.A, &impl.common);
        impl.common.supernodal = CHOLMOD_SUPERNODAL;

        if (!impl.LL || !impl.LDL) {
            SFEM_ERROR("CholmodSolver: cholmod_analyze failed\n");
        }

        return SFEM_SUCCESS;
    }

    real_t* CholmodSolver::values() { return impl_->A ? (real_t*)impl_->A->x : nullptr; }

    bool CholmodSolver::factorise_cholesky(const real_t* const SFEM_RESTRICT values) {
        impl_->set_values(values);
        return factorise_cholesky();
    }

    bool CholmodSolver::factorise_ldlt(const real_t* const SFEM_RESTRICT values) {
        impl_->set_values(values);
        return factorise_ldlt();
    }

    bool CholmodSolver::factorise_cholesky() {
        SFEM_TRACE_SCOPE("CholmodSolver::factorise_cholesky");

        auto& impl = *impl_;
        impl.last  = nullptr;

        const int ok = cholmod_factorize(impl.A, impl.LL, &impl.common);
        if (!ok || impl.common.status != CHOLMOD_OK || impl.LL->minor != (size_t)impl.n) return false;

        impl.last            = impl.LL;
        impl.negative_pivots = -1;  // DEBUG(hexfine)
        return true;
    }

    bool CholmodSolver::factorise_ldlt() {
        SFEM_TRACE_SCOPE("CholmodSolver::factorise_ldlt");

        auto& impl = *impl_;
        impl.last  = nullptr;

        impl.common.supernodal                 = CHOLMOD_SIMPLICIAL;
        impl.common.final_ll                   = 0;
        impl.common.quick_return_if_not_posdef = 0;

        const int ok = cholmod_factorize(impl.A, impl.LDL, &impl.common);

        impl.common.supernodal                 = CHOLMOD_SUPERNODAL;
        impl.common.quick_return_if_not_posdef = 1;

        if (!ok || impl.LDL->minor != (size_t)impl.n) return false;

        // A zero or non-finite pivot leaves the factor unusable: D is the first entry of each column
        const count_t* const Lp = (const count_t*)impl.LDL->p;
        const real_t* const  Lx = (const real_t*)impl.LDL->x;
        ptrdiff_t neg = 0;  // DEBUG(hexfine)
        for (ptrdiff_t j = 0; j < impl.n; ++j) {
            const real_t d = Lx[Lp[j]];
            if (!std::isfinite(d) || d == 0) return false;
            neg += d < 0;  // DEBUG(hexfine)
        }
        impl.negative_pivots = neg;  // DEBUG(hexfine)

        impl.last = impl.LDL;
        return true;
    }

    int CholmodSolver::solve(const real_t* const SFEM_RESTRICT b, real_t* const SFEM_RESTRICT x) {
        SFEM_TRACE_SCOPE("CholmodSolver::solve");

        auto& impl = *impl_;
        if (!impl.last) {
            SFEM_ERROR("CholmodSolver::solve: no factorisation\n");
        }

        cholmod_dense* B = cholmod_allocate_dense(impl.n, 1, impl.n, CHOLMOD_REAL, &impl.common);
        std::memcpy(B->x, b, sizeof(real_t) * impl.n);

        cholmod_dense* X = cholmod_solve(CHOLMOD_A, impl.last, B, &impl.common);
        std::memcpy(x, X->x, sizeof(real_t) * impl.n);

        cholmod_free_dense(&X, &impl.common);
        cholmod_free_dense(&B, &impl.common);
        return SFEM_SUCCESS;
    }

}  // namespace sfem

namespace sfem {
    ptrdiff_t CholmodSolver::negative_pivots() const { return impl_->negative_pivots; }  // DEBUG(hexfine)
}  // namespace sfem
