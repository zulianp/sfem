#include "spectral_hex_laplacian.hpp"

#include "sfem_defs.hpp"
#include "sfem_macros.hpp"

#include "hex8_laplacian_inline_cpu.hpp"
#include "hex8_quadrature.hpp"
#include "lagrange.hpp"
#include "lagrange_legendre_gauss_lobatto.hpp"
#include "line_quadrature.hpp"
#include "line_quadrature_gauss_lobatto.hpp"

#include "sshex8.hpp"
#include "tet4_inline_cpu.hpp"
#include "spectral_hex_laplacian_inline.hpp"
#include "lagrange_hex_laplacian_inline.hpp"

#include <cstdio>

// 2*3*MAX(N, Q)^4


extern "C" int spectral_hex_laplacian_apply_team(const int                         order,
                                            const ptrdiff_t                   nelements,
                                            const ptrdiff_t                   nnodes,
                                            idx_t** const SFEM_RESTRICT       elements,
                                            geom_t** const SFEM_RESTRICT      points,
                                            const real_t* const SFEM_RESTRICT u,
                                            real_t* const SFEM_RESTRICT       values) {
    int SFEM_USE_GLL = 0;
    SFEM_READ_ENV(SFEM_USE_GLL, atoi);

    if (SFEM_USE_GLL) {
        switch (order) {
            case 2: {
                return spectral_hex_laplacian_apply_team_tpl<2>(nelements, nnodes, elements, points, u, values);
            }
            case 4: {
                return spectral_hex_laplacian_apply_team_tpl<4>(nelements, nnodes, elements, points, u, values);
            }
            case 8: {
                return spectral_hex_laplacian_apply_team_tpl<8>(nelements, nnodes, elements, points, u, values);
            }
            case 16: {
                return spectral_hex_laplacian_apply_team_tpl<16>(nelements, nnodes, elements, points, u, values);
            }
            default: {
                SFEM_ERROR("spectral_hex_laplacian_apply Unsupported order!");
            }
        }

    } else {
        switch (order) {
            case 2: {
                return lagrange_hex_laplacian_apply_team_tpl<2>(nelements, nnodes, elements, points, u, values);
            }
            case 4: {
                return lagrange_hex_laplacian_apply_team_tpl<4>(nelements, nnodes, elements, points, u, values);
            }
            case 8: {
                return lagrange_hex_laplacian_apply_team_tpl<8>(nelements, nnodes, elements, points, u, values);
            }
            // case 16: {
            //     return lagrange_hex_laplacian_apply_team_tpl<16>(nelements, nnodes, elements, points, u, values);
            // }
            default: {
                SFEM_ERROR("spectral_hex_laplacian_apply Unsupported order!");
            }
        }
    }

    return SFEM_SUCCESS;
}

// The plain entry point: one region around spectral_hex_laplacian_apply_team.
extern "C" int spectral_hex_laplacian_apply(const int                         order,
                                            const ptrdiff_t                   nelements,
                                            const ptrdiff_t                   nnodes,
                                            idx_t** const SFEM_RESTRICT       elements,
                                            geom_t** const SFEM_RESTRICT      points,
                                            const real_t* const SFEM_RESTRICT u,
                                            real_t* const SFEM_RESTRICT       values) {
    SFEM_TRACE_SCOPE("spectral_hex_laplacian_apply");

    int ret = SFEM_SUCCESS;
#pragma omp parallel
    {
        const int err = spectral_hex_laplacian_apply_team(order, nelements, nnodes, elements, points, u, values);
        if (err != SFEM_SUCCESS) {
#pragma omp atomic write
            ret = err;
        }
    }
    return ret;
}
