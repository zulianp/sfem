# SFEMDependencies.cmake

set(SFEM_SMESH_PATH "${CMAKE_CURRENT_LIST_DIR}/../external/smesh")

if(SFEM_ENABLE_HIP AND NOT SFEM_ENABLE_CUDA)
    message(FATAL_ERROR "SFEM_ENABLE_HIP=ON selects the backend of the device path, "
                        "which SFEM_ENABLE_CUDA=ON turns on: set both.")
endif()

# CUDA must be enabled before add_subdirectory(smesh): otherwise CMake does not
# treat .cu sources as CUDA and smesh CUDA kernels (e.g. macrotet4 prolongation)
# are never compiled into libsmesh.
if(SFEM_ENABLE_HIP)
    if(CMAKE_VERSION VERSION_LESS 3.21)
        message(FATAL_ERROR "SFEM_ENABLE_HIP needs CMake 3.21 or later (enable_language(HIP)); this is ${CMAKE_VERSION}")
    endif()
    # The platform as given (enable_language may detect it later, below).
    set(_sfem_hip_platform_given "${CMAKE_HIP_PLATFORM}")
    if(NOT CMAKE_HIP_PLATFORM)
        # Not given: enable_language takes it from `hipconfig --platform`, run as here (CMake's
        # CMakeDetermineHIPCompiler.cmake), which on chipStar reports spirv. Checked before the AMD
        # set-up below forces SFEM_HIP_ARCHITECTURES (gfx...) into CMAKE_HIP_ARCHITECTURES, on which
        # CMake's own compiler test would fail first.
        execute_process(COMMAND hipconfig --platform
            OUTPUT_VARIABLE _sfem_hipconfig_platform OUTPUT_STRIP_TRAILING_WHITESPACE
            RESULT_VARIABLE _sfem_hipconfig_result
            ERROR_QUIET)
        if(_sfem_hipconfig_result EQUAL 0 AND _sfem_hipconfig_platform STREQUAL "spirv")
            message(FATAL_ERROR "The HIP installation is chipStar's (hipconfig --platform: spirv), but the platform "
                                "was not given: configure with -DCMAKE_HIP_PLATFORM=spirv")
        endif()
    endif()
    if(CMAKE_HIP_PLATFORM STREQUAL "spirv")
        # chipStar (Intel GPUs, e.g. Aurora's PVC): HIP compiled to SPIR-V, one portable binary with
        # no architecture list. CMake knows this platform from 4.3. smesh, SCCD, SSDF and sresample
        # see the same CMAKE_HIP_PLATFORM.
        if(CMAKE_VERSION VERSION_LESS 4.3)
            message(FATAL_ERROR "CMAKE_HIP_PLATFORM=spirv (chipStar) needs CMake 4.3 or later; this is ${CMAKE_VERSION}")
        endif()
        if(CMAKE_HIP_ARCHITECTURES MATCHES "gfx")
            message(FATAL_ERROR "CMAKE_HIP_ARCHITECTURES (${CMAKE_HIP_ARCHITECTURES}) are AMD targets, left in the cache by "
                                "a configure for the AMD platform: configure a new build directory with -DCMAKE_HIP_PLATFORM=spirv")
        endif()
    else()
        # The .cu sources are compiled as HIP (CMakeLists.txt); the architectures must be set before
        # enable_language. SFEM_HIP_ARCHITECTURES is the one setting, for SFEM and its subprojects alike:
        # a reconfigure with another value takes it.
        foreach(arch IN LISTS SFEM_HIP_ARCHITECTURES)
            if(NOT arch MATCHES "^gfx[0-9a-f]+(:.*)?$")
                message(FATAL_ERROR "SFEM_HIP_ARCHITECTURES: '${arch}' is not an AMD GPU target (gfx...)")
            endif()
        endforeach()
        set(CMAKE_HIP_ARCHITECTURES "${SFEM_HIP_ARCHITECTURES}" CACHE STRING "HIP architectures (from SFEM_HIP_ARCHITECTURES)" FORCE)
    endif()
    enable_language(HIP)
    if(CMAKE_HIP_PLATFORM STREQUAL "spirv" AND NOT _sfem_hip_platform_given STREQUAL "spirv")
        # CMake detected spirv after the AMD set-up above had forced SFEM_HIP_ARCHITECTURES (gfx...)
        # into CMAKE_HIP_ARCHITECTURES: the two do not mix. The hipconfig check above catches this
        # first; this one stays for a CMake that detects the platform by other means.
        message(FATAL_ERROR "The HIP compiler is chipStar's (CMAKE_HIP_PLATFORM detected as spirv), but the "
                            "platform was not given: configure a new build directory with -DCMAKE_HIP_PLATFORM=spirv")
    endif()
    if(CMAKE_HIP_PLATFORM STREQUAL "spirv")
        # CMake compiles HIP for chipStar with -nogpulib, which leaves chipStar's device library
        # (lib/hip-device-lib: __syncthreads, atomics, shuffles) out of the device code: the kernels
        # then fail to load ("Unresolved Symbol"). Without the flag clang links it, as hipcc does.
        string(REPLACE " -nogpulib" "" CMAKE_HIP_COMPILE_OBJECT "${CMAKE_HIP_COMPILE_OBJECT}")
    endif()
    if(NOT DEFINED CMAKE_HIP_STANDARD)
        set(CMAKE_HIP_STANDARD 17)
        set(CMAKE_HIP_STANDARD_REQUIRED ON)
    endif()
    # Executables made of C++ sources are linked by the C++ compiler, as smesh's and SCCD's are.
    set(CMAKE_HIP_LINKER_PREFERENCE_PROPAGATES OFF)

    # The null stream is the calling thread's default stream (hipStreamPerThread), as in the CUDA
    # build below: what is issued without a stream (a device operator's null stream) joins the
    # context's work, and a graph capturing that stream takes it (MPRGP's run). On the legacy null
    # stream HIP neither orders such work with the capture nor refuses it, so a captured product
    # would be missing from the graph. The compiler takes the flag, host compilers the definition;
    # set before smesh is added. The symbol copies then take the symbol's address
    # (cudaMemcpyToSymbol in base/hip/sfem_gpu_runtime.hpp and SCCD's runtime header).
    string(APPEND CMAKE_HIP_FLAGS " -fgpu-default-stream=per-thread")
    add_compile_definitions(HIP_API_PER_THREAD_DEFAULT_STREAM)
    if(CMAKE_HIP_PLATFORM STREQUAL "spirv")
        # With the per-thread default stream clang lowers a launch to hipLaunchKernel_spt, which
        # chipStar implements and declares in hip/spirv_spt.h, but no header of its includes that
        # one: every HIP source, smesh's and the other subprojects' included, takes it here, with the
        # default arguments its declarations leave out (src/base/hip/sfem_chipstar_spt.h). SFEM's
        # host sources, built by the C++ compiler, include it through base/hip/sfem_gpu_runtime.hpp.
        string(APPEND CMAKE_HIP_FLAGS " -include \"${CMAKE_CURRENT_LIST_DIR}/../src/base/hip/sfem_chipstar_spt.h\"")
    endif()
elseif(SFEM_ENABLE_CUDA)
    if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER AND DEFINED CMAKE_CXX_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}" CACHE FILEPATH "CUDA host compiler")
    endif()

    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 90 CACHE STRING "CUDA architectures")
    endif()

    enable_language(CUDA)
    if(NOT DEFINED CMAKE_CUDA_STANDARD)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    endif()

    # The null stream is the calling thread's default stream (cudaStreamPerThread), not the legacy
    # one: a graph can capture it, and every launch, copy and thrust call issued without a stream
    # stays in one order on it. nvcc takes the flag, host compilers the definition; set before smesh
    # is added so that its kernels share the stream (sfem_execution_context.hpp).
    string(APPEND CMAKE_CUDA_FLAGS " --default-stream per-thread")
    add_compile_definitions(CUDA_API_PER_THREAD_DEFAULT_STREAM)
endif()

if(EXISTS "${SFEM_SMESH_PATH}/CMakeLists.txt")
    set(SMESH_ENABLE_AVX2 ${SFEM_ENABLE_AVX2} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_AVX512 ${SFEM_ENABLE_AVX512} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_AVX512_SORT ${SFEM_ENABLE_AVX512_SORT} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_BLAS ${SFEM_ENABLE_BLAS} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_CUDA ${SFEM_ENABLE_CUDA} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_CUDA_LINEINFO ${SFEM_ENABLE_CUDA_LINEINFO} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_HIP ${SFEM_ENABLE_HIP} CACHE BOOL "" FORCE)
    set(SMESH_HIP_ARCHITECTURES ${SFEM_HIP_ARCHITECTURES} CACHE STRING "" FORCE)
    set(SMESH_ENABLE_DEV_MODE ${SFEM_ENABLE_DEV_MODE} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_LAPACK ${SFEM_ENABLE_LAPACK} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_METIS ${SFEM_ENABLE_METIS} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_MPI ${SFEM_ENABLE_MPI} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_NCCL ${SFEM_ENABLE_NCCL} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_OPENMP ${SFEM_ENABLE_OPENMP} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_RYAML ${SFEM_ENABLE_RYAML} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_ZSTD ${SFEM_ENABLE_ZSTD} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_LZ4 ${SFEM_ENABLE_LZ4} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_TRACE ${SFEM_ENABLE_TRACE} CACHE BOOL "" FORCE)
    set(SMESH_ENABLE_TRACE_MUTEX ${SFEM_ENABLE_TRACE_MUTEX} CACHE BOOL "" FORCE)
    set(SMESH_USE_OCCUPANCY_MAX_POTENTIAL ${SFEM_USE_OCCUPANCY_MAX_POTENTIAL} CACHE BOOL "" FORCE)

    if(SFEM_ENABLE_MINIMAL)
        set(SMESH_ENABLE_DRIVERS OFF CACHE BOOL "" FORCE)
        set(SMESH_ENABLE_DEMO OFF CACHE BOOL "" FORCE)
        set(SMESH_ENABLE_TESTING OFF CACHE BOOL "" FORCE)
    else()
        set(SMESH_ENABLE_DRIVERS ON CACHE BOOL "" FORCE)
        set(SMESH_ENABLE_DEMO ON CACHE BOOL "" FORCE)
    endif()

    foreach(_type_name
            REAL_TYPE
            SCALAR_TYPE
            GEOM_TYPE
            JACOBIAN_CPU_TYPE
            JACOBIAN_GPU_TYPE
            ACCUMULATOR_TYPE
            IDX_TYPE
            COUNT_TYPE
            ELEMENT_IDX_TYPE
            LOCAL_IDX_TYPE)
        set(SMESH_${_type_name} ${SFEM_${_type_name}} CACHE STRING "" FORCE)
    endforeach()

    add_subdirectory("${SFEM_SMESH_PATH}" "${CMAKE_CURRENT_BINARY_DIR}/external/smesh")

    

    if(TARGET smesh::smesh)
        list(APPEND SFEM_SUBMODULES smesh::smesh)
    endif()
else()
    message(FATAL_ERROR "Missing mandatory submodule external/smesh. Run: git submodule update --init --recursive")
endif()

if(SFEM_ENABLE_OPENMP)
    if(OPENMP_DIR)
        set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -Xpreprocessor -fopenmp")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Xpreprocessor -fopenmp")
        list(APPEND SFEM_DEP_INCLUDES "${OPENMP_DIR}/include")
        list(APPEND SFEM_DEP_LIBRARIES "-L${OPENMP_DIR}/lib -lomp" )
    else()
        find_package(OpenMP REQUIRED)
        if(OpenMP_FOUND)
            message(STATUS "OpenMP: ${OpenMP_INCLUDES}")
            set(SFEM_DEP_LIBRARIES "${SFEM_DEP_LIBRARIES};OpenMP::OpenMP_C;OpenMP::OpenMP_CXX")
            set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
        endif()
    endif()
endif()

# ##############################################################################

if(SFEM_ENABLE_METIS)
  find_package(METIS REQUIRED)
  if(METIS_FOUND)
    list(APPEND SFEM_BUILD_INCLUDES ${METIS_INCLUDES})
    list(APPEND SFEM_DEP_LIBRARIES ${METIS_LIBRARIES})
    set(SFEM_ENABLE_METIS ON)
  else()
    message(FATAL_ERROR "[Warning] Metis not found")
  endif()
endif()

# ##############################################################################


if(SFEM_ENABLE_MPI)
    find_package(MPI REQUIRED)

    if(MPI_FOUND)
        set(SFEM_HAVE_MPI TRUE)

        if(MPI_C_INCLUDE_PATH)
            set(SFEM_DEP_INCLUDES
                "${SFEM_DEP_INCLUDES};${MPI_C_INCLUDE_PATH}")
        endif()

        if(MPI_CXX_INCLUDE_PATH)
            set(SFEM_DEP_INCLUDES
                "${SFEM_DEP_INCLUDES};${MPI_CXX_INCLUDE_PATH}")
        endif()

        if(MPI_LIBRARIES)
            set(SFEM_DEP_LIBRARIES
                "${SFEM_DEP_LIBRARIES};${MPI_LIBRARIES}")
        endif()

        if(MPI_C_LIBRARIES)
            set(SFEM_DEP_LIBRARIES
                "${SFEM_DEP_LIBRARIES};${MPI_C_LIBRARIES}")
        endif()

        if(MPI_CXX_LIBRARIES)
            set(SFEM_DEP_LIBRARIES
                "${SFEM_DEP_LIBRARIES};${MPI_CXX_LIBRARIES}")
        endif()
        
    else()
        message(
            FATAL_ERROR
                "We should never end up here, because find_package above is REQUIRED"
        )
    endif()
endif()

# ##############################################################################

find_package(Doxygen QUIET)

if(DOXYGEN_FOUND)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/Doxyfile.txt ${CMAKE_BINARY_DIR}
                   @ONLY IMMEDIATE)
    if(TARGET docs)
        message(STATUS "Skipping SFEM docs target: target 'docs' already exists")
    else()
        add_custom_target(
            docs
            COMMAND ${DOXYGEN_EXECUTABLE} ${CMAKE_BINARY_DIR}/Doxyfile.txt
            SOURCES ${CMAKE_BINARY_DIR}/Doxyfile.txt)
    endif()

endif()

# ##############################################################################

if(CMAKE_BUILD_TYPE MATCHES "[Cc][Oo][Vv][Ee][Rr][Aa][Gg][Ee]")
    include(cmake/CodeCoverage.cmake)
    add_codecov(sfem_coverage sfem_test coverage)
endif()

# ##############################################################################

if(SFEM_ENABLE_HIP)
    # hip::host carries the runtime and the platform define that host code including the
    # base/hip/compat headers needs. SFEM_ENABLE_CUSPARSE and SFEM_ENABLE_CUBLAS take hipSPARSE and
    # hipBLAS (base/hip/compat/cusparse.h, cublas_v2.h); NVTX has no counterpart.
    if(NOT TARGET hip::host)
        find_package(hip REQUIRED)
    endif()
    list(APPEND SFEM_DEP_LIBRARIES hip::host)
    if(SFEM_ENABLE_CUSPARSE)
        # On chipStar too: its hipSPARSE (CHIP-SPV/hipSPARSE, on rocSPARSE) exports roc::hipsparse.
        find_package(hipsparse REQUIRED)
        list(APPEND SFEM_DEP_LIBRARIES roc::hipsparse)
    endif()
    if(SFEM_ENABLE_CUBLAS AND CMAKE_HIP_PLATFORM STREQUAL "spirv")
        # chipStar's hipBLAS is H4I's, on oneMKL, installed with chipStar (CMAKE_HIP_COMPILER_ROCM_ROOT,
        # which CMake sets on this platform too, from clang, hipconfig or HIP_PATH) or under
        # CMAKE_PREFIX_PATH: find_path searches each of its prefixes, the variable's and the
        # environment's, under include/ and then as given, both with the suffixes below. Its package
        # config includes a file it does not install (hipblas.cmake): the targets are read from
        # hipblasTargets.cmake, after the MKLShim they need, installed next to it. The library is
        # H4I::hipblas.
        find_path(SFEM_CHIPSTAR_HIPBLAS_CMAKE_DIR
            NAMES hipblas/hipblasTargets.cmake
            HINTS "${CMAKE_HIP_COMPILER_ROCM_ROOT}"
            PATH_SUFFIXES lib64/cmake lib/cmake
            DOC "The directory holding H4I's hipblas/ and MKLShim/ CMake packages (chipStar)")
        if(NOT SFEM_CHIPSTAR_HIPBLAS_CMAKE_DIR)
            message(FATAL_ERROR "SFEM_ENABLE_CUBLAS on chipStar needs H4I-HipBLAS: hipblas/hipblasTargets.cmake was not "
                                "found in lib64/cmake or lib/cmake under ${CMAKE_HIP_COMPILER_ROCM_ROOT} or a prefix of "
                                "CMAKE_PREFIX_PATH; set SFEM_CHIPSTAR_HIPBLAS_CMAKE_DIR or SFEM_ENABLE_CUBLAS=OFF")
        endif()
        find_package(MKLShim REQUIRED PATHS "${SFEM_CHIPSTAR_HIPBLAS_CMAKE_DIR}/MKLShim" NO_DEFAULT_PATH)
        if(NOT TARGET H4I::hipblas)
            include("${SFEM_CHIPSTAR_HIPBLAS_CMAKE_DIR}/hipblas/hipblasTargets.cmake")
        endif()
        list(APPEND SFEM_DEP_LIBRARIES H4I::hipblas)
    elseif(SFEM_ENABLE_CUBLAS)
        find_package(hipblas REQUIRED)
        list(APPEND SFEM_DEP_LIBRARIES roc::hipblas)
    endif()
elseif(SFEM_ENABLE_CUDA)
    enable_language(CUDA)

    if(NOT DEFINED CMAKE_CUDA_STANDARD)
      set(CMAKE_CUDA_STANDARD 17)
      set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    endif()

    set(SFEM_DEP_INCLUDES "${SFEM_DEP_INCLUDES};${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}")
    #set(SFEM_DEP_LIBRARIES "${SFEM_DEP_LIBRARIES};${CMAKE_CUDA_IMPLICIT_LINK_DIRECTORIES}")

    include(CheckLanguage)
    check_language(CUDA)

    find_package(CUDAToolkit REQUIRED)

    list(APPEND SFEM_DEP_LIBRARIES "CUDA::cudart")

    set(_SFEM_CUDA_MODULES "CUDA::cusparse;CUDA::cublas;CUDA::nvToolsExt")

    set(SFEM_CUDA_MATH_LIBS_FOUND FALSE)

    foreach(CUDA_MODULE ${_SFEM_CUDA_MODULES})
        if(TARGET ${CUDA_MODULE})
            list(APPEND SFEM_DEP_LIBRARIES "${CUDA_MODULE}")
            set(SFEM_CUDA_MATH_LIBS_FOUND TRUE)
        else()
            message(WARNING "[Warning] CUDAToolkit does not have module ${CUDA_MODULE} in a standard location!")
            
        endif()
    endforeach()

    if(NOT SFEM_CUDA_MATH_LIBS_FOUND)
        message("Trying with: CRAY_CUDATOOLKIT_POST_LINK_OPTS=$ENV{CRAY_CUDATOOLKIT_POST_LINK_OPTS}")
        message("Trying with: CRAY_CUDATOOLKIT_INCLUDE_OPTS=$ENV{CRAY_CUDATOOLKIT_INCLUDE_OPTS}")
        list(APPEND SFEM_DEP_LIBRARIES "$ENV{CRAY_CUDATOOLKIT_POST_LINK_OPTS} -lcublas -lcusparse")
        include_directories($ENV{CRAY_CUDATOOLKIT_INCLUDE_OPTS})
    endif()

endif()



if(SFEM_ENABLE_RYAML)
    set(RYML_REPO_URL https://github.com/biojppm/rapidyaml CACHE STRING "")
    set(RYML_BRANCH_NAME v0.16.0 CACHE STRING "")
    include(FetchContent)
    FetchContent_Declare(ryml
        GIT_REPOSITORY ${RYML_REPO_URL}
        GIT_TAG ${RYML_BRANCH_NAME}
        GIT_SHALLOW FALSE  # ensure submodules are checked out
    )
    FetchContent_MakeAvailable(ryml)
    list(APPEND SFEM_SUBMODULES ryml::ryml)
endif()

if(WIN32)
    set(GLOB_REPO_URL https://github.com/p-ranav/glob.git CACHE STRING "")
    set(GLOB_BRANCH_NAME master CACHE STRING "")
    include(FetchContent)
    FetchContent_Declare(Glob
        GIT_REPOSITORY ${GLOB_REPO_URL}
        GIT_TAG ${GLOB_BRANCH_NAME}
        GIT_SHALLOW FALSE  # ensure submodules are checked out
    )
    FetchContent_MakeAvailable(Glob)
    list(APPEND SFEM_SUBMODULES Glob)
endif()

if(SFEM_ENABLE_BLAS)
    if(APPLE)
        # Add Accelerate framework for macOS BLAS/LAPACK
        find_library(ACCELERATE_FRAMEWORK Accelerate REQUIRED)
        list(APPEND SFEM_DEP_LIBRARIES ${ACCELERATE_FRAMEWORK})
    else()
        find_package(BLAS REQUIRED)
        list(APPEND SFEM_DEP_LIBRARIES BLAS::BLAS)
    endif()
endif()

if(SFEM_ENABLE_CHOLMOD)
    # SuiteSparse (e.g. brew install suite-sparse, apt install libsuitesparse-dev): headers in include/suitesparse
    find_path(CHOLMOD_INCLUDE_DIR cholmod.h PATH_SUFFIXES suitesparse REQUIRED)
    find_library(CHOLMOD_LIBRARY cholmod REQUIRED)
    find_library(SUITESPARSE_CONFIG_LIBRARY suitesparseconfig REQUIRED)
    include_directories(${CHOLMOD_INCLUDE_DIR})
    list(APPEND SFEM_DEP_LIBRARIES ${CHOLMOD_LIBRARY} ${SUITESPARSE_CONFIG_LIBRARY})
    message(STATUS "CHOLMOD: ${CHOLMOD_LIBRARY} (${CHOLMOD_INCLUDE_DIR})")
endif()

if(SFEM_ENABLE_LAPACK)
    find_package(LAPACK REQUIRED)
    list(APPEND SFEM_DEP_LIBRARIES  LAPACK::LAPACK)
endif()


# ##############################################################################


if(SFEM_ENABLE_AVX512_SORT)
	include_directories("${CMAKE_CURRENT_SOURCE_DIR}/external/x86-simd-sort/src") 
endif()


if(SFEM_ENABLE_SCCD)
    set(SCCD_ENABLE_OPENMP ${SFEM_ENABLE_OPENMP} CACHE BOOL "" FORCE)
    set(SCCD_ENABLE_MPI ${SFEM_ENABLE_MPI} CACHE BOOL "" FORCE)
    set(SCCD_ENABLE_CUDA ${SFEM_ENABLE_CUDA} CACHE BOOL "" FORCE)
    set(SCCD_ENABLE_HIP ${SFEM_ENABLE_HIP} CACHE BOOL "" FORCE)
    set(SCCD_HIP_ARCHITECTURES ${SFEM_HIP_ARCHITECTURES} CACHE STRING "" FORCE)
    set(SCCD_ENABLE_SMESH ON CACHE BOOL "" FORCE)
    set(SCCD_BUILD_SHARED_LIBS ${SFEM_SCCD_BUILD_SHARED_LIBS} CACHE BOOL "" FORCE)
    if(SFEM_ENABLE_MINIMAL)
        set(SCCD_ENABLE_EXECUTABLES OFF CACHE BOOL "" FORCE)
    else()
        set(SCCD_ENABLE_EXECUTABLES ON CACHE BOOL "" FORCE)
    endif()

    set(SFEM_SCCD_PATH "${CMAKE_CURRENT_LIST_DIR}/../external/sccd")
    add_subdirectory("${SFEM_SCCD_PATH}" "${CMAKE_CURRENT_BINARY_DIR}/external/sccd")
    # SCCD is header templates instantiated in sfem's sources: its headers are system headers
    # there, so SFEM_ENABLE_DEV_MODE judges sfem's code, not SCCD's (CMake 3.25 and later).
    if(TARGET sccd)
        set_target_properties(sccd PROPERTIES SYSTEM ON)
    endif()

    if(TARGET SCCD::sccd)
        list(APPEND SFEM_SUBMODULES SCCD::sccd)
    elseif(TARGET sccd::sccd)
        list(APPEND SFEM_SUBMODULES sccd::sccd)
    else()
        message(FATAL_ERROR "Failed to build SCCD library, make sure to run: git submodule update --init --recursive")
    endif()
endif()

if(SFEM_ENABLE_SSDF)
    set(SSDF_ENABLE_OPENMP ${SFEM_ENABLE_OPENMP} CACHE BOOL "" FORCE)
    set(SSDF_ENABLE_MPI ${SFEM_ENABLE_MPI} CACHE BOOL "" FORCE)
    set(SSDF_ENABLE_CUDA ${SFEM_ENABLE_CUDA} CACHE BOOL "" FORCE)
    set(SSDF_ENABLE_HIP ${SFEM_ENABLE_HIP} CACHE BOOL "" FORCE)
    set(SSDF_HIP_ARCHITECTURES ${SFEM_HIP_ARCHITECTURES} CACHE STRING "" FORCE)
    set(SSDF_ENABLE_CUBIQL ${SFEM_ENABLE_CUBIQL} CACHE BOOL "" FORCE)
    # cuBQL enables CUDA whenever it finds nvcc; a build without CUDA tells it not to, and so does
    # a HIP build, where ssdf compiles cuBQL's GPU builder as HIP.
    if(SFEM_ENABLE_CUDA AND NOT SFEM_ENABLE_HIP)
        set(CUBQL_DISABLE_CUDA OFF CACHE BOOL "" FORCE)
    else()
        set(CUBQL_DISABLE_CUDA ON CACHE BOOL "" FORCE)
    endif()
    set(SSDF_ENABLE_SMESH ON CACHE BOOL "" FORCE)
    
    set(SSDF_PATH "${CMAKE_CURRENT_LIST_DIR}/../external/ssdf")
    add_subdirectory("${SSDF_PATH}" "${CMAKE_CURRENT_BINARY_DIR}/external/ssdf")

    if(TARGET ssdf)
        list(APPEND SFEM_SUBMODULES ssdf)
    elseif(TARGET SSDF::ssdf)
        list(APPEND SFEM_SUBMODULES SSDF::ssdf)
    elseif(TARGET ssdf::ssdf)
        list(APPEND SFEM_SUBMODULES ssdf::ssdf)
    else()
        message(FATAL_ERROR "Failed to build SSDF library, make sure to run: git submodule update --init --recursive")
    endif()
endif()

if(SFEM_ENABLE_SRESAMPLE)
    set(SRESAMPLE_ENABLE_OPENMP ${SFEM_ENABLE_OPENMP} CACHE BOOL "" FORCE)
    set(SRESAMPLE_ENABLE_MPI ${SFEM_ENABLE_MPI} CACHE BOOL "" FORCE)
    set(SRESAMPLE_ENABLE_CUDA ${SFEM_ENABLE_CUDA} CACHE BOOL "" FORCE)
    set(SRESAMPLE_ENABLE_HIP ${SFEM_ENABLE_HIP} CACHE BOOL "" FORCE)
    set(SRESAMPLE_HIP_ARCHITECTURES ${SFEM_HIP_ARCHITECTURES} CACHE STRING "" FORCE)
    set(SRESAMPLE_ENABLE_TESTING ${SFEM_ENABLE_TESTING} CACHE BOOL "" FORCE)
    set(SRESAMPLE_BUILD_SHARED_LIBS ${BUILD_SHARED_LIBS} CACHE BOOL "" FORCE)
    # sresample is ours: sfem's DEV_MODE judges it too, through its own option.
    set(SRESAMPLE_ENABLE_DEV_MODE ${SFEM_ENABLE_DEV_MODE} CACHE BOOL "" FORCE)
    # Its demos read meshes with smesh, which sfem always has.
    if(SFEM_ENABLE_MINIMAL)
        set(SRESAMPLE_ENABLE_SMESH OFF CACHE BOOL "" FORCE)
    else()
        set(SRESAMPLE_ENABLE_SMESH ON CACHE BOOL "" FORCE)
    endif()
    # The templates are instantiated for sfem's real_t, geom_t and idx_t too, and for double
    # coordinates (sresample's mesh-mesh intersection, whose callers pass double meshes).
    set(SRESAMPLE_INSTANTIATIONS
        "float64,float32,int32,float32;float64,float32,int32,float64;float32,float32,int32,float32;float64,float64,int32,float64;${SFEM_REAL_TYPE},${SFEM_GEOM_TYPE},${SFEM_IDX_TYPE},${SFEM_GEOM_TYPE}"
        CACHE STRING "" FORCE)

    set(SFEM_SRESAMPLE_PATH "${CMAKE_CURRENT_LIST_DIR}/../external/sresample")
    add_subdirectory("${SFEM_SRESAMPLE_PATH}" "${CMAKE_CURRENT_BINARY_DIR}/external/sresample")

    if(TARGET sresample)
        list(APPEND SFEM_SUBMODULES sresample)
    else()
        message(FATAL_ERROR "Failed to build sresample, make sure to run: git submodule update --init --recursive")
    endif()
endif()

# After the subprojects: SCCD creates its own imported Thrust target, which would clash with one
# created here first (a subdirectory sees its parent's imported targets).
if(SFEM_ENABLE_HIP)
    # hipCUB (the Prony store's device scan, through base/hip/compat/cub), rocThrust (amg/cuda) and the
    # rocPRIM under both are header-only and used by the .cu files only; CMakeLists.txt adds their
    # include directories to the HIP sources. Their targets are not linked, because through rocPRIM
    # they bring hip::device, which compiles every C++ source as HIP.
    if(NOT TARGET hip::hipcub)
        find_package(hipcub REQUIRED)
    endif()
    if(SFEM_ENABLE_AMG AND NOT TARGET roc::rocthrust)
        find_package(rocthrust REQUIRED)
    endif()
elseif(SFEM_ENABLE_CUDA)
    # Thrust is header-only (ships with the CUDA toolkit). Do not add it to
    # SFEM_DEP_LIBRARIES: install(EXPORT) serializes the INTERFACE target as
    # -lThrust, which does not exist and breaks downstream links.
    find_package(Thrust CONFIG)
    if(Thrust_FOUND)
        if(NOT TARGET Thrust)
            thrust_create_target(Thrust)
        endif()
        get_target_property(_SFEM_THRUST_INCLUDES Thrust INTERFACE_INCLUDE_DIRECTORIES)
        if(_SFEM_THRUST_INCLUDES)
            list(APPEND SFEM_DEP_INCLUDES ${_SFEM_THRUST_INCLUDES})
        endif()
        unset(_SFEM_THRUST_INCLUDES)
    else()
        message(STATUS "Thrust CMake package not found; using CUDA toolkit includes")
    endif()
endif()
