#include "sfem_MultistepStrainRate.hpp"

#include "sfem_MultiDomainOp.hpp"
#include "sfem_Op.hpp"
#include "sfem_PointFields.hpp"
#include "sfem_TimeScheme.hpp"
#include "sfem_multistep_strain_rate_kernels.hpp"
#include "smesh_mesh.hpp"

#ifdef SFEM_ENABLE_CUDA
#include "cuda/sfem_MultistepStrainRate_cuda.hpp"
#endif

#include <cstdio>
#include <string>

namespace sfem {

    namespace {

        const char *const FIELD = "kv_rate_offset";

        // H = sum_k c_k C(x_k) of a block on the host (msr_tet4_element, msr_hex8_element)
        int host_block(const smesh::ElemType type, const MSRView &v) {
            int err = 0;
            if (type == smesh::HEX8) {
#pragma omp parallel for reduction(+ : err)
                for (ptrdiff_t e = 0; e < v.n_elements; ++e) err += msr_hex8_element(v, e);
            } else {
#pragma omp parallel for reduction(+ : err)
                for (ptrdiff_t e = 0; e < v.n_elements; ++e) err += msr_tet4_element(v, e);
            }
            return err;
        }

    }  // namespace

    bool has_multistep_strain_rate(Op &material, Mesh &mesh) {
        auto *fields = dynamic_cast<PointFields *>(&material);
        if (!fields) return false;
        for (size_t b = 0; b < mesh.n_blocks(); ++b) {
            PointFields::View view;
            if (fields->point_field(FIELD, mesh.block(b)->name(), view) == SFEM_SUCCESS) return true;
        }
        return false;
    }

    int set_multistep_strain_rate(Op &material, const TimeScheme &scheme, Mesh &mesh) {
        SFEM_TRACE_SCOPE("set_multistep_strain_rate");

        auto     *fields = dynamic_cast<PointFields *>(&material);
        const int terms  = scheme.multistep_terms();
        if (!fields || terms < 1) {
            fprintf(stderr, "set_multistep_strain_rate: the material's strain rate needs a multistep time scheme (bdf2, backward_euler)\n");
            return SFEM_FAILURE;
        }

        if (terms > MSR_MAX_TERMS) {
            fprintf(stderr, "set_multistep_strain_rate: %d multistep states (at most %d)\n", terms, MSR_MAX_TERMS);
            return SFEM_FAILURE;
        }

        // The material's field is where it computes: the mesh and the states there too
        const bool device = material.execution_space() == smesh::EXECUTION_SPACE_DEVICE;
#ifndef SFEM_ENABLE_CUDA
        if (device) {
            fprintf(stderr, "set_multistep_strain_rate: a device material in a build without CUDA\n");
            return SFEM_FAILURE;
        }
#endif
        const smesh::geom_t *const *const pts = device ? mesh.device_points_SoA()->data() : mesh.points()->data();
        for (size_t b = 0; b < mesh.n_blocks(); ++b) {
            const auto        blk   = mesh.block(b);
            const std::string block = blk->name();
            PointFields::View H;
            if (fields->point_field(FIELD, block, H) != SFEM_SUCCESS) continue;
            // A semi-structured block: its micro elements, one of every element at a time
            const int             n_micro = H.n_micro_elements;
            const bool            micro   = smesh::is_semistructured_type(blk->element_type()) &&
                               n_micro == micro_elements_per_element(blk->element_type());
            const smesh::ElemType type    = micro ? micro_element_type(blk->element_type()) : blk->element_type();
            if (H.n_components != 6 || !(type == smesh::TET4 || (type == smesh::HEX8 && H.n_qp == 8))) {
                fprintf(stderr, "set_multistep_strain_rate: block %s: TET4, HEX8 or its micro elements only\n", block.c_str());
                return SFEM_FAILURE;
            }
            material.set_value_in_block(block, "kv_shift", scheme.shift());

            // H = sum_k c_k C(x_k) per quadrature point, symmetric: xx, yy, zz, xy, xz, yz
            const auto elements = device ? blk->device_elements_SoA() : blk->elements();
            MSRView    v;
            v.pts = pts;
            v.terms = terms;
            for (int k = 0; k < terms; ++k) {
                v.u[k] = scheme.multistep_state(k);
                v.c[k] = scheme.multistep_coefficient(k);
            }
            v.n_qp       = H.n_qp;
            v.n_elements = H.n_elements;

            int err = 0;
            for (int m = 0; m < n_micro; ++m) {
                const auto rows = micro ? micro_element_rows(blk->element_type(), m, elements) : elements;
                v.ev            = rows->data();
                v.H             = H.data + (ptrdiff_t)m * H.n_components * H.n_qp * H.n_elements;
                if (device) {
#ifdef SFEM_ENABLE_CUDA
                    int bad = 0;
                    if (cu_multistep_strain_rate(type, v, &bad, material.execution_context().stream()) != SFEM_SUCCESS)
                        return SFEM_FAILURE;
                    err += bad;
#endif
                } else {
                    err += host_block(type, v);
                }
            }
            if (err) {
                fprintf(stderr, "set_multistep_strain_rate: block %s: %d elements not positively oriented\n", block.c_str(), err);
                return SFEM_FAILURE;
            }
        }
        return SFEM_SUCCESS;
    }

}  // namespace sfem
