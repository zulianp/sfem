#include "sfem_base.hpp"

#include "inexact_proteus_hex27_q64.hpp"
#include "inexact_contract_d3.hpp"
#include "sfem_InexactTangentStore.hpp"

// The stored tangents of every material on this element and packing.
namespace sfem {

using layout = inexact::TangentLayout<codegen::inexact_proteus_hex27_q64, codegen::inexact_contract_d3<true>, true>;

template std::unique_ptr<InexactStore> inexact::create_tangent_store<layout>(
    const ptrdiff_t, const int, const InexactOptions &, const inexact::TangentSetup<layout>);

}  // namespace sfem
