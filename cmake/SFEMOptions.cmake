# SFEMOptions

# ##############################################################################
# libsfem and the libraries built with it (smesh, sresample, SCCD, SSDF, ryml) are shared by
# default: every driver and test links them at run time instead of carrying its own copy.
option(BUILD_SHARED_LIBS "build shared libraries" ON)
option(SFEM_ENABLE_AMG "Enable AMG solver" ON)
option(SFEM_ENABLE_AVX2 "Enable AVX2 intrinsics" OFF)
option(SFEM_ENABLE_AVX512 "Enable AVX512 intrinsics" OFF)
option(SFEM_ENABLE_AVX512_SORT "Enable AVX512 sort" OFF)
option(SFEM_ENABLE_BLAS "Enable BLAS" OFF)
option(SFEM_ENABLE_CUDA "Enable CUDA support" OFF)
option(SFEM_ENABLE_CUDA_LINEINFO "Enable cuda line info for profiling" OFF)
# With SFEM_ENABLE_CUDA=ON, which turns the device path on, SFEM_ENABLE_HIP=ON compiles the same
# device sources with HIP instead of CUDA, for AMD GPUs (base/hip/sfem_gpu_runtime.hpp). gfx942 is
# MI300A. smesh, SCCD, SSDF and sresample follow. With -DCMAKE_HIP_PLATFORM=spirv (CMake 4.3 or later)
# the HIP compiler is chipStar's, for Intel GPUs (Aurora), and SFEM_HIP_ARCHITECTURES is not used.
option(SFEM_ENABLE_HIP "Build the device path with HIP, for AMD GPUs" OFF)
set(SFEM_HIP_ARCHITECTURES "gfx942" CACHE STRING "HIP (AMD GPU) architectures to build for")
# The vendor libraries' sparse products and BLAS (hipSPARSE and hipBLAS under HIP) instead of SFEM's
# own kernels.
option(SFEM_ENABLE_CUSPARSE "cuSPARSE (hipSPARSE) for the device CRS and BSR products" OFF)
option(SFEM_ENABLE_CUBLAS "cuBLAS (hipBLAS) for the device vector operations" OFF)
option(SFEM_ENABLE_DEV_MODE "Add additional flags for more strict compilation" OFF)
option(SFEM_ENABLE_EXPLICIT_VECTORIZATION "Enable explicit vectorization kernels" ON)
option(SFEM_ENABLE_GLIBCXX_DEBUG "uses flags -D_GLIBCXX_DEBUG when compiling in debug mode" OFF)
option(SFEM_ENABLE_LAPACK "Enable Lapck support" OFF)
option(SFEM_ENABLE_MEM_DIAGNOSTICS "Enable mem diagonstics" ON)
option(SFEM_ENABLE_METIS "Enable METIS graph-partitioning" OFF)
option(SFEM_ENABLE_MINIMAL "Build only the SFEM library (no drivers, no tests)" OFF)
option(SFEM_ENABLE_MPI "Enable MPI support" ON)
option(SFEM_ENABLE_NCCL "NCCL for device communication within a node, in builds with MPI and CUDA (off when not found)" ON)
option(SFEM_ENABLE_OPENMP "Enable OpenMP support" OFF)
option(SFEM_ENABLE_ZSTD "zstd stage for compressed mesh/field files (smesh .smz; off when not found)" ON)
option(SFEM_ENABLE_LZ4 "lz4 stage for compressed mesh/field files (smesh .smz; off when not found)" OFF)
option(SFEM_ENABLE_PYTHON "Enable python bindings for SFEM" OFF)
option(SFEM_ENABLE_RYAML "Enable YAML input files with RapidYAML" ON)
option(SFEM_ENABLE_AGGRESSIVE_OPT "Enable aggressive optimizations" OFF)
option(SFEM_ENABLE_SCCD "Enable SCCD library" OFF)
option(SFEM_ENABLE_CHOLMOD "Enable CHOLMOD (SuiteSparse) sparse Cholesky: solver.linear.type cholmod and the augmented-Lagrangian self-contact (frontend/al_contact)" OFF)
option(SFEM_SCCD_BUILD_SHARED_LIBS "Build bundled SCCD as a shared library" ${BUILD_SHARED_LIBS})
option(SFEM_ENABLE_SSDF "Enable SSDF library" OFF)
option(SFEM_ENABLE_SRESAMPLE "Enable the sresample library: SDF obstacles and grid/mesh transfer" ON)
set(_SFEM_ENABLE_CUBIQL_DEFAULT ${SFEM_ENABLE_SSDF})
option(SFEM_ENABLE_CUBIQL "Enable cuBQL acceleration in SSDF" ${_SFEM_ENABLE_CUBIQL_DEFAULT})
unset(_SFEM_ENABLE_CUBIQL_DEFAULT)
if(SFEM_ENABLE_SSDF AND NOT SFEM_ENABLE_CUBIQL)
    message(STATUS "SFEM_ENABLE_CUBIQL enabled because SFEM_ENABLE_SSDF is ON")
    set(SFEM_ENABLE_CUBIQL ON CACHE BOOL "Enable cuBQL acceleration in SSDF" FORCE)
endif()

if(WIN32)        
    set(SFEM_ENABLE_EXPLICIT_VECTORIZATION
        OFF
        CACHE STRING "Enable explicit vectorization kernels" FORCE)
endif()


option(SFEM_USE_OCCUPANCY_MAX_POTENTIAL "Enable usage of cudaOccupancyMaxPotentialBlockSize" OFF)
option(SFEM_ENABLE_RESAMPLING "Enable resampling features" OFF)
option(SFEM_ENABLE_TRACE "Enable trace facilities: smesh writes smesh.trace.csv (override with SMESH_TRACE_FILE in the env)" ON)
option(SFEM_ENABLE_TRACE_MUTEX "Trace the scopes run on threads of their own (SFEM_TRACE_SCOPE_MUTEX: the field export's writer), every trace event then under a mutex; off, they are not traced" OFF)
option(SFEM_ENABLE_PRONY_DIAGNOSTICS "Count the Prony history updates the storage format rounds away (host loops; the prony probe reports them)" OFF)

get_directory_property(HAS_PARENT PARENT_DIRECTORY)

if(HAS_PARENT)
    option(SFEM_ENABLE_TESTING "Build the tests" OFF)
    option(SFEM_ENABLE_BENCHMARK "enable benchmark suite" OFF)
else()
    option(SFEM_ENABLE_TESTING "Build the tests" ON)
    option(SFEM_ENABLE_BENCHMARK "enable benchmark suite" OFF)
endif()

if(SFEM_ENABLE_MINIMAL)
    set(SFEM_ENABLE_TESTING OFF)
    set(SFEM_ENABLE_BENCHMARK OFF)
endif()
message(STATUS "SFEM_ENABLE_MINIMAL: ${SFEM_ENABLE_MINIMAL}")

# ##############################################################################
# Handle xSDK defaults
# ##############################################################################

include(CMakeDependentOption)
# cmake_dependent_option(BUILD_SHARED_LIBS "Build shared libraries" OFF
#                        "NOT USE_XSDK_DEFAULTS" ON)

# MPI is required cmake_dependent_option(SFEM_ENABLE_MPI "Enable MPI
# support" ON "NOT TPL_ENABLE_MPI" OFF)

if(NOT CMAKE_BUILD_TYPE)
    # if(USE_XSDK_DEFAULTS)
    #     set(CMAKE_BUILD_TYPE
    #         "Debug"
    #         CACHE STRING "Choose the type of build, options are: Debug Release
    #     RelWithDebInfo MinSizeRel." FORCE)

    #     message(
    #         STATUS
    #             "[Status] Since USE_XSDK_DEFAULTS=ON then CMAKE_BUILD_TYPE=Debug"
    #     )

    # else()
        set(CMAKE_BUILD_TYPE
            "Release"
            CACHE STRING "Choose the type of build, options are: Debug Release
RelWithDebInfo MinSizeRel." FORCE)

        message(STATUS "[Status] CMAKE_BUILD_TYPE=Release")

    # endif()
endif(NOT CMAKE_BUILD_TYPE)

# ##############################################################################
# ##############################################################################
# ##############################################################################

if(SFEM_ENABLE_DEV_MODE)
    set(SFEM_DEV_FLAGS
        "-Wall -Wextra -pedantic -Werror -Werror=enum-compare -Werror=delete-non-virtual-dtor -Werror=reorder -Werror=return-type" # -Werror=uninitialized
    )
    # Two exceptions to -pedantic, as in smesh: unknown pragmas warn without failing (#pragma unroll
    # under GCC, #pragma omp without OpenMP), and designated initializers, the C++20 feature the
    # sources use throughout in C++17 (every compiler here accepts it as an extension), whose
    # members left out take their defaults by design (GCC's missing-field-initializers).
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        set(SFEM_DEV_DESIGNATOR_FLAG -Wno-c++20-designator)
    else()
        set(SFEM_DEV_DESIGNATOR_FLAG -Wno-c++20-extensions)
    endif()
    set(SFEM_DEV_FLAGS "${SFEM_DEV_FLAGS} -Wno-error=unknown-pragmas ${SFEM_DEV_DESIGNATOR_FLAG} -Wno-missing-field-initializers")
    # The same for C, without the C++-only checks, and for CUDA: nvcc's own warnings and the host
    # compiler's on the code nvcc hands it.
    set(SFEM_DEV_C_FLAGS -Wall -Wextra -pedantic -Werror -Werror=return-type -Wno-error=unknown-pragmas)
    set(SFEM_DEV_CUDA_FLAGS --Werror=all-warnings
        "-Xcompiler=-Wall,-Wextra,-Werror,-Wno-error=unknown-pragmas,${SFEM_DEV_DESIGNATOR_FLAG},-Wno-missing-field-initializers")
endif()

if(SFEM_ENABLE_GLIBCXX_DEBUG)
    set(SFEM_SPECIAL_DEBUG_FLAGS
        "${SFEM_SPECIAL_DEBUG_FLAGS} -D_GLIBCXX_DEBUG")
endif()


set(CMAKE_CXX_FLAGS_DEBUG
    "${CMAKE_CXX_FLAGS_DEBUG} ${SFEM_SPECIAL_DEBUG_FLAGS}")

if(SFEM_ENABLE_AVX2)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -march=core-avx2 -DSFEM_ENABLE_AVX2_SORT")
    set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -march=core-avx2 -DSFEM_ENABLE_AVX2_SORT")
endif()


option(SFEM_TET4_CUDA "Use CUDA for TET4" OFF)
message(STATUS "SFEM_TET4_CUDA: ${SFEM_TET4_CUDA}")

option(SFEM_TET10_CUDA "Use CUDA for TET10" OFF)
message(STATUS "SFEM_TET10_CUDA: ${SFEM_TET10_CUDA}")

option(SFEM_TET10_WENO "Use WENO for TET10" ON)
message(STATUS "SFEM_TET10_WENO: ${SFEM_TET10_WENO}")