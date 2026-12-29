#pragma once

#include <string>

#include "sfem_config.h"
#include "smesh_elem_type.hpp"
#include "smesh_spaces.hpp"

// Not in device code: nvcc cannot read what ryml includes on some hosts (arm_neon.h on Grace),
// and nothing on the device reads the options from YAML.
#if defined(SFEM_ENABLE_RYAML) && !defined(__CUDACC__)
#define SFEM_INEXACT_OPTIONS_YAML
#include <ryml.hpp>
#endif

namespace sfem {

    /// What the stored-tangent (INEXACT) operator stores and how it applies it.
    ///
    /// The tangent is stored at the points of the rule the exact operator integrates with, so
    /// the stored operator is the exact Jacobian up to the encoding's rounding; nothing here
    /// trades accuracy except the encoding.
    ///
    ///   store     points          the weighted, pulled-back tangent at every point (moments on
    ///                             TET10), contracted with the increment's reference gradients
    ///             element_matrix  the element matrices in difference form
    ///             bsr             the operator's assembled tangent, encoded (algebra/sell/sfem_SELL.hpp on the host)
    ///   encoding  points:         f64, f32, f16, i8md (int8 deviations from an f32 element mean)
    ///             element_matrix: f64, f32, f16, i8pair (int8 with an 8-bit factor per node pair)
    ///             bsr:            f32, f16 (one scale), i8 (a scale per block)
    ///   fold      auto, on, off   the folded point store of the tensor-product elements (exact)
    ///   traversal auto, packed, atomic
    ///   layout    bsr:            auto, sell, rows -- SELL-C-sigma (the host's, and the device's with
    ///                             sell) or the node graph's rows, a few threads each (the device's
    ///                             with auto or rows); `solver.linear.format: SELL` is this store with sell
    ///   inertia   auto, fused, separate -- a time scheme's inertia beside the stored tangent, which holds
    ///                             the material alone (its difference form exact): bsr adds a diagonal
    ///                             (lumped) inertia in its own pass (auto, fused) or applies it as a pass
    ///                             of its own (separate; always for a consistent mass); the other stores
    ///                             apply it as a pass of their own
    ///
    /// store and encoding `auto` (both or neither) take the format measured fastest to a Newton
    /// solution for the element and the execution space (`resolve`).
    ///
    /// int8 with one scale per element is not offered: it is not a usable Newton operator
    /// (xsesfsi_papers/quantized_ops, RESULTS_QP.md).
    ///
    /// ELEMENT_SUM is not a format to apply, and no key names it: its set-up adds the points' tangents of each
    /// tetrahedron to SetupInput::sums (Op::element_tangents).
    struct InexactOptions {
        enum class Store { AUTO, POINTS, ELEMENT_MATRIX, BSR, ELEMENT_SUM };
        enum class Encoding { AUTO, F64, F32, F16, I8_MEAN_DEVIATION, I8_PAIR_SCALE, I8_BLOCK };
        enum class Switch { AUTO, ON, OFF };
        enum class Traversal { AUTO, PACKED, ATOMIC };
        enum class Layout { AUTO, ROWS, SELL };
        enum class Inertia { AUTO, FUSED, SEPARATE };

        Store     store{Store::POINTS};
        Encoding  encoding{Encoding::F32};
        Switch    fold{Switch::AUTO};
        Traversal traversal{Traversal::AUTO};
        Layout    layout{Layout::AUTO};
        Inertia   inertia{Inertia::AUTO};
        /// For `auto`, set by who solves with it: a set-up serves the tens of products of a solve by algebraic multigrid
        /// rather than hundreds or thousands.
        bool few_products{false};

        /// Refuses a combination the stores do not offer.
        void validate() const;

        bool is_auto() const { return store == Store::AUTO; }
        /// `auto` made concrete for an element and an execution space: the fastest format to a
        /// Newton solution at about 1e7 dof (xsesfsi_papers/quantized_ops, tables/summary*.tex):
        ///
        ///                  host (Grace)          device (H100)
        ///   TET4           bsr f16               bsr f16
        ///   TET10          bsr f16               bsr i8
        ///   HEX8           bsr i8                bsr i8
        ///   HEX27          element_matrix f16    points f16
        ///
        /// Device TET10 was points i8md, the fastest to one Newton solution with its set-up; a
        /// contact QP applies the tangent thousands of times per set-up, and there bsr i8 is 15%
        /// faster per QP iteration with the same Newton counts and utopia metrics (LDP
        /// FF200_mesh_refined on TET10, 8.5M dof).  points f32 for any other element. Options that are not `auto` are returned as
        /// they are.
        ///
        /// With `few_products` the set-up counts as much as the products, and TET10 and HEX8 are points f16 on the device,
        /// points i8md on the host. Newton's time in seconds against that of the format above, on a GH200:
        ///
        ///                                      host            device
        ///   TET10, valve with contact, 3.3M dof    8.4 for 10.2    1.41 for 1.63
        ///   TET10, bent bar, 1.6M and 3.1M dof     3.0 for 3.5     1.11 for 1.75
        ///   HEX8, valve with contact, 0.2M dof     0.52 for 0.98   0.47 for 0.60
        ///   HEX8, bent bar, 0.8M and 1.6M dof      1.6 for 1.9     0.63 for 1.38
        ///
        /// TET4 stays bsr f16, and semi-structured HEX8, not measured, bsr i8.
        InexactOptions resolve(const smesh::ElemType element, const smesh::ExecutionSpace space) const;

        static InexactOptions from_strings(const std::string &store,
                                           const std::string &encoding,
                                           const std::string &fold      = "auto",
                                           const std::string &traversal = "auto",
                                           const std::string &layout    = "auto",
                                           const std::string &inertia   = "auto");
        std::string describe() const;
    };

#ifdef SFEM_INEXACT_OPTIONS_YAML
    /// `solver.linear.inexact: {store, encoding, fold, traversal, layout, inertia}`; absent keys keep the defaults.
    InexactOptions inexact_options_from_yaml(const ryml::ConstNodeRef &node);
#endif

}  // namespace sfem
