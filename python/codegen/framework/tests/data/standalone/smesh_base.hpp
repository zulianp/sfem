// What smesh's inline formulas take from smesh_base.hpp, for a test that compiles a generated source without SFEM's
// headers.  Their types stay out, so the source keeps its own, in double precision.
#pragma once

#define SMESH_INLINE inline
#define SMESH_HOST_DEVICE
#define SMESH_RESTRICT __restrict__
