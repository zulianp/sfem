#include "sfem_ssgmg.hpp"

#include "sfem_GeometricMultigrid.hpp"

#include "sfem_Function.hpp"
#include "sfem_Multigrid.hpp"
#include "smesh_env.hpp"
#ifdef SFEM_ENABLE_CUDA
#include "sfem_BLAS_cuda.hpp"
#endif

namespace sfem {

    SSGMGOptions SSGMGOptions::from_env() {
        SSGMGOptions ret;
        ret.smoothing_steps = smesh::Env::read("SFEM_MG_SMOOTHING_STEPS", ret.smoothing_steps);
        ret.max_it          = smesh::Env::read("SFEM_MG_MAX_IT", ret.max_it);
        ret.atol            = smesh::Env::read("SFEM_MG_ATOL", ret.atol);
        return ret;
    }

    std::shared_ptr<Multigrid<real_t>> create_ssgmg(const std::shared_ptr<Function> &f,
                                                    const enum ExecutionSpace        es,
                                                    const SSGMGOptions              &options) {
        SFEM_UNUSED(es);
        SFEM_TRACE_SCOPE("create_ssgmg");

        auto data = sfem::create_gmg_data(f);
        if (!data) {
            return nullptr;
        }

        const bool chebyshev = options.smoother == "chebyshev";
        if (!chebyshev && options.smoother != "jacobi") {
            SFEM_ERROR("create_ssgmg: unknown smoother \"%s\" (jacobi or chebyshev)\n", options.smoother.c_str());
        }

        const int nlevels             = data->functions.size();
        auto      operators           = sfem::create_gmg_operators(data, op_type::MATRIX_FREE, options.coarse_format.c_str());
        auto      smoothers_or_solver = sfem::create_gmg_default_smoothers_and_solver(
                data, operators, options.smoothing_steps, false, chebyshev ? GMGSmoother::CHEBYSHEV : GMGSmoother::JACOBI);

        auto mg = std::make_shared<Multigrid<real_t>>();

        for (int i = 0; i < nlevels; i++) {
            auto restriction  = (i < nlevels - 1) ? data->restrictions[i] : nullptr;
            auto prolongation = data->prolongations[i];
            mg->add_level(operators[i], smoothers_or_solver[i], prolongation, restriction);
        }

#ifdef SFEM_ENABLE_CUDA
        if (es == EXECUTION_SPACE_DEVICE) {
            // FIXME this should not be here!
            mg->blas() = GPUBLAS<real_t>::create();
        } else
#endif
        {
            mg->default_init();
        }

        mg->verbose = options.verbose;
        mg->set_cycle_type(static_cast<Multigrid<real_t>::CycleType>(options.cycle));
        mg->set_max_it(options.max_it);
        mg->set_atol(options.atol);
        mg->set_rtol(options.rtol);
        return mg;
    }

}  // namespace sfem
