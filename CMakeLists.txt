cmake_minimum_required(VERSION 3.5...3.19)
cmake_policy(SET CMP0048 NEW)

project(
    sfem
    VERSION 0.1.0
    LANGUAGES "C" "CXX"
    HOMEPAGE_URL "https://github.com/zulianp/sfem"
    DESCRIPTION
    "SFEM: Simple FEM"
    )

# Std CMake imports
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

# Our CMake imports
include(cmake/SFEMCompilerFeatures.cmake)
include(cmake/SFEMVersion.cmake)
include(cmake/SFEMDefaults.cmake)
include(cmake/SFEMOptions.cmake) 
include(cmake/SFEMNumbers.cmake) # More options here
include(cmake/SFEMBuildTypes.cmake)
include(cmake/SFEMCMakeFunctions.cmake)
include(cmake/SFEMDependencies.cmake)

# SFEM_ENABLE_DEV_MODE: warnings are errors in SFEM's own sources (the library, drivers, tests and
# bindings added below), in C, C++ and CUDA; not in the dependencies added above.
if(SFEM_ENABLE_DEV_MODE)
    separate_arguments(SFEM_DEV_CXX_FLAGS UNIX_COMMAND "${SFEM_DEV_FLAGS}")
    add_compile_options(
        "$<$<COMPILE_LANGUAGE:CXX>:${SFEM_DEV_CXX_FLAGS}>"
        "$<$<COMPILE_LANGUAGE:C>:${SFEM_DEV_C_FLAGS}>"
        "$<$<COMPILE_LANGUAGE:CUDA>:${SFEM_DEV_CUDA_FLAGS}>")
endif()

if(SFEM_ENABLE_PYTHON)
    include(cmake/SFEMPython.cmake)
endif()

######################################################
######################################################
# Library
######################################################

# smesh provides matrixio (fetched when SMESH_ENABLE_MPI=ON) but links it
# privately, so link it here as well. Fall back to a local matrix.io checkout.
# Its interface is MPI's: a build without MPI has none.
if(TARGET matrixio::matrixio)
    list(APPEND SFEM_SUBMODULES matrixio::matrixio)
elseif(SFEM_ENABLE_MPI)
    find_package(MatrixIO REQUIRED)
endif()

set(SFEM_MODULES
    algebra base matrix 
    algebra/coo
    algebra/bsr
    algebra/bsr_soa
    algebra/crs
    algebra/dia
    algebra/crs_x_bsr
    algebra/ell
    algebra/sell
    algebra/mg
    algebra/openmp
    algebra/parallel
    operators 
    operators/beam2 
    operators/boundary_conditions
    operators/contact
    operators/cvfem 
    operators/edgeshell2
    operators/edgeshell3
    operators/generic
    operators/hex8
    operators/macro_tet4
    operators/macro_tri3
    operators/navier_stokes
    operators/quad4
    operators/quadshell4
    operators/spectral_hex
    operators/sshex8
    operators/ssquad4
    operators/sstet4
    operators/stencil
    operators/tet10
    operators/tet4
    operators/tri3
    operators/tri6
    operators/trishell3
    operators/trishell6
    solver
    ssmg
)

if(SFEM_ENABLE_AMG)
    list(APPEND SFEM_MODULES amg)
endif()

if(SFEM_ENABLE_MPI)
    # Their interfaces take MPI communicators.
    list(APPEND SFEM_MODULES mesh pizzastack)
endif()

list(APPEND SFEM_MODULES 
    frontend
    frontend/constraints
    frontend/ops
    frontend/ops/prony
    frontend/ops/inexact
    frontend/nonlinear
    frontend/cases
    frontend/mech
    frontend/poisson
)

if(SFEM_ENABLE_SCCD AND SFEM_ENABLE_SSDF)
    list(APPEND SFEM_MODULES frontend/collisions)
endif()

if(SFEM_ENABLE_SSDF)
    list(APPEND SFEM_MODULES frontend/distances frontend/contact)
endif()

# CHOLMOD (SuiteSparse): the sparse direct solver of solver.linear.type cholmod
if(SFEM_ENABLE_CHOLMOD)
    list(APPEND SFEM_MODULES algebra/cholmod)
endif()

# Augmented-Lagrangian self-contact with CCD (TET4, HEX8, friction): sccd for the times of impact. Its
# Newton systems by CG, or CHOLMOD where enabled; the standalone solver of the al_twist driver
# (sfem_ALSelfContact.cpp) needs CHOLMOD and is left out without it.
if(SFEM_ENABLE_SCCD)
    list(APPEND SFEM_MODULES frontend/al_contact)
endif()

if(SFEM_ENABLE_SRESAMPLE)
    list(APPEND SFEM_MODULES frontend/sdf_contact)
endif()

if(SFEM_ENABLE_CUDA)
     list(APPEND SFEM_MODULES
        algebra/cuda
        algebra/bsr/cuda
        frontend/cuda
        operators/boundary_conditions/cuda
        operators/contact/cuda
        operators/cuda
        operators/hex8/cuda
        operators/macro_tet4/cuda
        operators/sshex8/cuda
        operators/sstet4/cuda
        operators/tet10/cuda
        operators/tet4/cuda
        ssmg/cuda
        frontend/ops/cuda
        frontend/ops/prony/cuda
        frontend/ops/inexact/cuda
    )

    if(SFEM_ENABLE_SCCD)
        list(APPEND SFEM_MODULES frontend/al_contact/cuda)
    endif()

    if(SFEM_ENABLE_AMG)
        list(APPEND SFEM_MODULES amg/cuda amg/vector_amg)
    endif()

    if(SFEM_ENABLE_HIP)
        list(APPEND SFEM_MODULES base/hip)
    endif()
endif()

# The library's sources live under src/.
set(SFEM_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")

foreach(MODULE ${SFEM_MODULES})
    scan_directories(${SFEM_SRC_DIR}/${MODULE} "." SFEM_BUILD_INCLUDES
       SFEM_HEADERS SFEM_SOURCES)

    if(SFEM_ENABLE_CUDA)
        file(GLOB SFEM_MODULE_KERNEL_SOURCES CONFIGURE_DEPENDS "${SFEM_SRC_DIR}/${MODULE}/*.cu")
        file(GLOB SFEM_MODULE_KERNEL_HEADERS CONFIGURE_DEPENDS "${SFEM_SRC_DIR}/${MODULE}/*.cuh")
        # message(STATUS "${MODULE} : ${SFEM_MODULE_KERNEL_SOURCES}")
    endif()

    if(SFEM_MODULE_KERNEL_SOURCES)
        list(APPEND SFEM_KERNEL_SOURCES "${SFEM_MODULE_KERNEL_SOURCES}")
    endif()

    if(SFEM_MODULE_KERNEL_HEADERS)
        list(APPEND SFEM_KERNEL_HEADERS "${SFEM_MODULE_KERNEL_HEADERS}")
    endif()
endforeach(MODULE)

if(NOT SFEM_ENABLE_CHOLMOD)
    list(FILTER SFEM_SOURCES EXCLUDE REGEX "/sfem_ALSelfContact\\.cpp$")
    list(FILTER SFEM_HEADERS EXCLUDE REGEX "/sfem_ALSelfContact\\.hpp$")
endif()

if(NOT SFEM_ENABLE_MPI)
    list(FILTER SFEM_SOURCES EXCLUDE REGEX "/boundary_condition_io\\.cpp$")
    list(FILTER SFEM_HEADERS EXCLUDE REGEX "/boundary_condition_io\\.hpp$")
endif()

file(GLOB_RECURSE SFEM_GENERATED_SOURCES CONFIGURE_DEPENDS
     "${SFEM_SRC_DIR}/frontend/ops/generated/*.cpp")
file(GLOB_RECURSE SFEM_GENERATED_HEADERS CONFIGURE_DEPENDS
     "${SFEM_SRC_DIR}/frontend/ops/generated/*.hpp")

# The device tree's wrappers are `.cpp` -- host C++ that launches device kernels
# -- so this glob sweeps them up whether or not CUDA is enabled.  They cannot do
# anything in a build without it: they allocate device buffers, stage to the
# device and dispatch to `cu_` entry points that live in the `.cu` files the
# glob below only collects when CUDA is on.  Compiling them anyway meant a
# host-only build depended on the device runtime being on the include path.
if(NOT SFEM_ENABLE_CUDA)
    list(FILTER SFEM_GENERATED_SOURCES EXCLUDE REGEX "/generated/(.*/)?cuda/")
    list(FILTER SFEM_GENERATED_HEADERS EXCLUDE REGEX "/generated/(.*/)?cuda/")
endif()
list(APPEND SFEM_SOURCES ${SFEM_GENERATED_SOURCES})
list(APPEND SFEM_HEADERS ${SFEM_GENERATED_HEADERS})

# The generated device tree.  The per-module glob above walks SFEM_MODULES and
# the generated tree is not one of them, so without this no generated `.cu`
# reaches the build however correct it is.  Recursive, because the generated
# tree nests by dimension and element rather than by module.
if(SFEM_ENABLE_CUDA)
    file(GLOB_RECURSE SFEM_GENERATED_KERNEL_SOURCES CONFIGURE_DEPENDS
         "${SFEM_SRC_DIR}/frontend/ops/generated/*.cu")
    file(GLOB_RECURSE SFEM_GENERATED_KERNEL_HEADERS CONFIGURE_DEPENDS
         "${SFEM_SRC_DIR}/frontend/ops/generated/*.cuh")
    list(APPEND SFEM_KERNEL_SOURCES ${SFEM_GENERATED_KERNEL_SOURCES})
    list(APPEND SFEM_KERNEL_HEADERS ${SFEM_GENERATED_KERNEL_HEADERS})
endif()

# Generated files include each other by file name alone, because install copies
# every header into one flat `include/` (`plans/conventions.py
# generated_include`).  So the build tree puts every generated folder that holds
# a header on the include path -- derived from the headers rather than listed,
# so a new material or element needs no edit here -- and file names must be
# unique, or the flat install would let one header overwrite another.
set(SFEM_GENERATED_INCLUDE_DIRS)
set(SFEM_GENERATED_HEADER_NAMES)
foreach(header ${SFEM_GENERATED_HEADERS} ${SFEM_GENERATED_KERNEL_HEADERS})
    get_filename_component(header_dir "${header}" DIRECTORY)
    get_filename_component(header_name "${header}" NAME)
    list(APPEND SFEM_GENERATED_INCLUDE_DIRS "${header_dir}")
    list(FIND SFEM_GENERATED_HEADER_NAMES "${header_name}" seen)
    if(NOT seen EQUAL -1)
        message(FATAL_ERROR
            "Two generated headers are named ${header_name}; one is ${header}. "
            "Generated headers are included by file name and installed flat, "
            "so their names must be unique.")
    endif()
    list(APPEND SFEM_GENERATED_HEADER_NAMES "${header_name}")
endforeach()
list(REMOVE_DUPLICATES SFEM_GENERATED_INCLUDE_DIRS)
list(APPEND SFEM_BUILD_INCLUDES ${SFEM_GENERATED_INCLUDE_DIRS})

list(REMOVE_DUPLICATES SFEM_SOURCES)
list(REMOVE_DUPLICATES SFEM_HEADERS)

if(SFEM_ENABLE_CUDA)
    list(APPEND SFEM_SOURCES "${SFEM_KERNEL_SOURCES}")
    list(APPEND SFEM_HEADERS "${SFEM_KERNEL_HEADERS}")
endif()

# A HIP build compiles the same device sources with the HIP compiler (base/hip/sfem_gpu_runtime.hpp).
if(SFEM_ENABLE_HIP)
    set_source_files_properties(${SFEM_KERNEL_SOURCES} PROPERTIES LANGUAGE HIP)
endif()

# The stored tangent's device stores (frontend/ops/inexact/cuda and each unit's generated
# `_inexact_store.cu`) keep IEEE single precision under the build's -use_fast_math: flush-to-zero
# puts a denormal test on every double-to-float conversion of an increment difference (18 per
# element in the TET4 element-matrix apply, 18% slower), and the set-up then rounds as the host's.
# HIP's defaults are IEEE already (below).
if(SFEM_ENABLE_CUDA AND NOT SFEM_ENABLE_HIP)
    set(SFEM_INEXACT_DEVICE_SOURCES ${SFEM_KERNEL_SOURCES})
    list(FILTER SFEM_INEXACT_DEVICE_SOURCES INCLUDE REGEX "(_inexact_store|/frontend/ops/inexact/cuda/[^/]*)\\.cu$")
    set_source_files_properties(${SFEM_INEXACT_DEVICE_SOURCES} PROPERTIES
        COMPILE_OPTIONS "--ftz=false;--prec-div=true;--prec-sqrt=true")
endif()

list(REMOVE_ITEM SFEM_SOURCES
    "${SFEM_SRC_DIR}/frontend/sfem_Communicator.cpp"
    "${SFEM_SRC_DIR}/frontend/sfem_CRSGraph.cpp")
list(FILTER SFEM_SOURCES EXCLUDE REGEX "sfem_(Communicator|CRSGraph)\\.cpp$")

# message(STATUS "SFEM_BUILD_INCLUDES: ${SFEM_BUILD_INCLUDES}")
# message(STATUS "SFEM_HEADERS: ${SFEM_HEADERS}") 
# message(STATUS "SFEM_SOURCES: ${SFEM_SOURCES}")
# message(STATUS "SFEM_KERNEL_SOURCES: ${SFEM_KERNEL_SOURCES}")

message(STATUS "CMAKE_CXX_FLAGS: ${CMAKE_CXX_FLAGS}")
message(STATUS "CMAKE_C_FLAGS: ${CMAKE_C_FLAGS}")




add_library(sfem ${SFEM_SOURCES} ${SFEM_HEADERS})

######################################################
# SFEM_LOG_LEVEL
set(SFEM_LOG_LEVEL 5 CACHE STRING "Set the default log level for SFEM")
message(STATUS "SFEM_LOG_LEVEL: ${SFEM_LOG_LEVEL}")

######################################################
# include

foreach(include ${SFEM_BUILD_INCLUDES})
    target_include_directories(sfem BEFORE
     PUBLIC $<BUILD_INTERFACE:${include}>)
endforeach()

target_include_directories(sfem BEFORE
     PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/external>)

target_include_directories(
    sfem BEFORE
    PUBLIC $<BUILD_INTERFACE:${CMAKE_BINARY_DIR}>
    $<BUILD_INTERFACE:${SFEM_SRC_DIR}>
    $<INSTALL_INTERFACE:include>)


target_include_directories(sfem PUBLIC ${SFEM_DEP_INCLUDES})

######################################################
# link

target_link_libraries(sfem PUBLIC ${SFEM_DEP_LIBRARIES} ${CMAKE_DL_LIBS})

if(SFEM_ENABLE_HIP)
    # The CUDA headers' names resolve to base/hip/compat, ahead of everything else.
    target_include_directories(sfem BEFORE PUBLIC
        $<BUILD_INTERFACE:${SFEM_SRC_DIR}/base/hip/compat>
        $<INSTALL_INTERFACE:include/hip_compat>)
    # hipCUB, rocThrust and rocPRIM headers, for the .cu files only (see SFEMDependencies.cmake).
    set(_SFEM_HIP_HEADER_TARGETS hip::hipcub roc::rocprim)
    if(SFEM_ENABLE_AMG)
        list(APPEND _SFEM_HIP_HEADER_TARGETS roc::rocthrust)
    endif()
    foreach(hdr_target ${_SFEM_HIP_HEADER_TARGETS})
        target_include_directories(sfem PRIVATE
            "$<$<COMPILE_LANGUAGE:HIP>:$<TARGET_PROPERTY:${hdr_target},INTERFACE_INCLUDE_DIRECTORIES>>")
    endforeach()
    # The HIP build keeps IEEE arithmetic: division and square root correctly rounded (the compiler's
    # default) and subnormals kept (stated here, flushing being a per-target choice). The CUDA build
    # differs: -use_fast_math (SFEMBuildTypes.cmake) takes approximate division and square root and
    # flushes subnormals to zero, so the two vendors' results differ in their last digits, the HIP
    # build's being the more accurate.
    target_compile_options(sfem PRIVATE $<$<COMPILE_LANGUAGE:HIP>:-fno-gpu-flush-denormals-to-zero>)
    # nvcc includes cuda_runtime.h into every .cu before its first line; base/hip/compat's does here.
    target_compile_options(sfem PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include cuda_runtime.h>")
    # Code built against the installed library shares its default stream (SFEMDependencies.cmake).
    target_compile_definitions(sfem INTERFACE $<INSTALL_INTERFACE:HIP_API_PER_THREAD_DEFAULT_STREAM>)
    target_compile_options(sfem INTERFACE $<INSTALL_INTERFACE:$<$<COMPILE_LANGUAGE:HIP>:-fgpu-default-stream=per-thread>>)
elseif(SFEM_ENABLE_CUDA)
    # Code built against the installed library shares its default stream (SFEMDependencies.cmake).
    target_compile_definitions(sfem INTERFACE $<INSTALL_INTERFACE:CUDA_API_PER_THREAD_DEFAULT_STREAM>)
    target_compile_options(sfem INTERFACE $<INSTALL_INTERFACE:$<$<COMPILE_LANGUAGE:CUDA>:--default-stream=per-thread>>)
endif()
# message(STATUS "SFEM_DEP_LIBRARIES: ${SFEM_DEP_LIBRARIES}")

######################################################
# properties

set_compiler_features(sfem)
set_target_properties(
    sfem PROPERTIES VERSION ${SFEM_VERSION}
    SOVERSION ${SFEM_VERSION_MAJOR})

set(SFEM_TARGETS sfem)

if(SFEM_ENABLE_CUDA)
    message(STATUS "CMAKE_CUDA_ARCHITECTURES: ${CMAKE_CUDA_ARCHITECTURES}")
endif()

######################################################
######################################################
# Executables

if(NOT SFEM_ENABLE_MINIMAL)
    list(APPEND SFEM_DRIVER_MODULES . postprocess bench ale simulations mech verification)

    foreach(DRIVER_MODULE ${SFEM_DRIVER_MODULES})
        file(GLOB MODULE_C_DRIVERS CONFIGURE_DEPENDS "drivers/${DRIVER_MODULE}/*.c")
        file(GLOB MODULE_CPP_DRIVERS CONFIGURE_DEPENDS "drivers/${DRIVER_MODULE}/*.cpp")
        list(APPEND CPP_DRIVERS ${MODULE_CPP_DRIVERS})
        list(APPEND C_DRIVERS ${MODULE_C_DRIVERS})
    endforeach()

    set(DRIVERS "${C_DRIVERS};${CPP_DRIVERS}")

    if(NOT SFEM_ENABLE_MPI)
        # These drivers depend on distributed/MPI-only headers (e.g. smesh_distributed_aura.hpp)
        list(APPEND SFEM_EXCLUDED_EXEC "partition")
    endif()

    if(NOT SFEM_ENABLE_RYAML)
        # They read their case from YAML.
        list(APPEND SFEM_EXCLUDED_EXEC "playground" "poisson")
    endif()

    if(NOT (SFEM_ENABLE_SCCD AND SFEM_ENABLE_CHOLMOD))
        # The augmented-Lagrangian self-contact drivers need frontend/al_contact.
        list(APPEND SFEM_EXCLUDED_EXEC "al_twist")
    endif()

    if(SFEM_ENABLE_SRESAMPLE AND SFEM_ENABLE_MPI)
        # They sample an SDF with sresample, and are written against MPI communicators
        # (Communicator::wrap, distributed reads).
        file(GLOB RESAMPLING_CXX_EXAMPLES CONFIGURE_DEPENDS "drivers/resampling/*.cpp")
        list(APPEND DRIVERS "${RESAMPLING_CXX_EXAMPLES}")
    endif()

    if(SFEM_ENABLE_CUDA)
        file(GLOB CUDA_C_EXAMPLES CONFIGURE_DEPENDS "drivers/cuda/*.c")
        file(GLOB CUDA_CXX_EXAMPLES CONFIGURE_DEPENDS "drivers/cuda/*.cpp")

        list(APPEND DRIVERS "${CUDA_C_EXAMPLES}")
        list(APPEND DRIVERS "${CUDA_CXX_EXAMPLES}")
    endif()



    foreach(DRIVER ${DRIVERS})
        get_filename_component(DRIVER_NAME ${DRIVER} NAME_WE)
        list(FIND SFEM_EXCLUDED_EXEC "${DRIVER_NAME}" LIST_INDEX)

        if(TARGET ${DRIVER_NAME})
            message(
                STATUS
                    "Skipping DRIVER_NAME (already provided): ${DRIVER_NAME}")
        elseif (${LIST_INDEX} GREATER -1)
            message(STATUS "Skipped DRIVER_NAME: ${DRIVER_NAME}")
        else()
            add_executable(${DRIVER_NAME} ${DRIVER})
            target_link_libraries(${DRIVER_NAME} PRIVATE sfem)
            list(APPEND SFEM_TARGETS ${DRIVER_NAME})
        endif()
    endforeach()

    if(SFEM_ENABLE_CUDA)
        add_executable(bench_packed_laplacian_cuda
            bench/cuda/bench_packed_laplacian.cpp
            bench/cuda/bench_packed_laplacian.cu)
        if(SFEM_ENABLE_HIP)
            set_source_files_properties(bench/cuda/bench_packed_laplacian.cu PROPERTIES LANGUAGE HIP)
            target_compile_options(bench_packed_laplacian_cuda PRIVATE
                "$<$<COMPILE_LANGUAGE:HIP>:SHELL:-include cuda_runtime.h>")
        endif()
        target_link_libraries(bench_packed_laplacian_cuda PRIVATE sfem)
        # if(SFEM_ENABLE_OPENMP)
        #     if(OPENMP_DIR)
        #         target_compile_options(bench_packed_laplacian_cuda PRIVATE
        #             $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fopenmp>)
        #     elseif(OpenMP_CXX_FLAGS)
        #         separate_arguments(SFEM_OPENMP_CXX_OPTIONS NATIVE_COMMAND "${OpenMP_CXX_FLAGS}")
        #         foreach(SFEM_OPENMP_CXX_OPTION ${SFEM_OPENMP_CXX_OPTIONS})
        #             target_compile_options(bench_packed_laplacian_cuda PRIVATE
        #                 $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${SFEM_OPENMP_CXX_OPTION}>)
        #         endforeach()
        #     endif()
        # endif()
        list(APPEND SFEM_TARGETS bench_packed_laplacian_cuda)

        # The device assembly strategies of the stored tangent (coop, patch) on a TET10 mesh.
        if(NOT SFEM_ENABLE_HIP)
            add_executable(bench_patch_assembly_cuda
                bench/cuda/bench_patch_assembly.cpp
                bench/cuda/bench_patch_assembly.cu)
            target_link_libraries(bench_patch_assembly_cuda PRIVATE sfem)
            target_include_directories(bench_patch_assembly_cuda PRIVATE $<TARGET_PROPERTY:sfem,INCLUDE_DIRECTORIES>)
            list(APPEND SFEM_TARGETS bench_patch_assembly_cuda)
        endif()
    endif()
endif()

# if(TARGET bench_hyperelasticity)
#     target_sources(
#         bench_hyperelasticity
#         PRIVATE
#             python/codegen/framework/prova/generated_neohookean_ogden_hex8_operator.cpp)
#     target_include_directories(
#         bench_hyperelasticity
#         PRIVATE python/codegen/framework/prova)
#     if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
#         target_compile_options(bench_hyperelasticity PRIVATE -O3)
#     endif()
# endif()

if(SFEM_ENABLE_TESTING)
    enable_testing()

    list(APPEND SFEM_UNIT_TESTS
        algebra/crs/tests
        algebra/bsr/tests
        algebra/sell/tests
        algebra/crs_x_bsr/tests
        operators/stencil/tests
        frontend/tests
        ssmg/tests
    )

    if(SFEM_ENABLE_AMG)
        list(APPEND SFEM_UNIT_TESTS amg/tests)
    endif()

    if(SFEM_ENABLE_CUDA)
        list(APPEND SFEM_UNIT_TESTS
            frontend/tests/cuda
        )
    endif()

    if(SFEM_ENABLE_SCCD AND SFEM_ENABLE_SSDF)
        list(APPEND SFEM_UNIT_TESTS
            frontend/collisions/tests
        )
    endif()


    if(SFEM_ENABLE_SSDF)
        list(APPEND SFEM_UNIT_TESTS
            frontend/distances/tests
        )
    endif()

    foreach(UNIT_TEST ${SFEM_UNIT_TESTS})
        file(GLOB CXX_UNIT_TESTS CONFIGURE_DEPENDS "${SFEM_SRC_DIR}/${UNIT_TEST}/*.cpp")

        list(APPEND TEST_DRIVERS "${CXX_UNIT_TESTS}")

    endforeach(UNIT_TEST)

    message(STATUS "TEST_DRIVERS=${TEST_DRIVERS}")

    foreach(TEST_DRIVER ${TEST_DRIVERS})
        get_filename_component(TEST_DRIVER_NAME ${TEST_DRIVER} NAME_WE)
        if(TEST_DRIVER_NAME STREQUAL "sfem_MaMALTest" AND NOT SFEM_ENABLE_SSDF)
            continue()
        endif()
        if(TEST_DRIVER_NAME STREQUAL "sfem_TwoBodyContactTest" AND NOT SFEM_ENABLE_SCCD)
            continue()
        endif()
        # Its sheet folds solve with CHOLMOD (on CG the HEX8 sheet's buckling step stalls)
        if(TEST_DRIVER_NAME STREQUAL "sfem_ALSelfContactTest" AND NOT (SFEM_ENABLE_SCCD AND SFEM_ENABLE_CHOLMOD AND SFEM_ENABLE_RYAML))
            continue()
        endif()
        if(TEST_DRIVER_NAME STREQUAL "sfem_CudaALPairOpsTest" AND NOT SFEM_ENABLE_SCCD)
            continue()
        endif()
        if(TEST_DRIVER_NAME STREQUAL "sfem_CudaALSelfContactTest" AND NOT (SFEM_ENABLE_SCCD AND SFEM_ENABLE_RYAML))
            continue()
        endif()
        # Tests that sample SDF obstacles (sresample).
        if(NOT SFEM_ENABLE_SRESAMPLE AND TEST_DRIVER_NAME MATCHES
           "^sfem_(SDFSampling|NodeObstacleContact|PlaygroundContact|MGSDFContact|CudaContact)Test$")
            continue()
        endif()
        # Tests whose cases are YAML.
        if(NOT SFEM_ENABLE_RYAML AND TEST_DRIVER_NAME MATCHES
           "^sfem_(ElasticityCase|PlaygroundCases|PlaygroundContact|LoadProfile|CudaEnergyBSRAssembly|CudaMatrixCoreApply|InexactViscous|CudaInexactViscous)Test$")
            continue()
        endif()
        if(TEST_DRIVER_NAME STREQUAL "sfem_ALSelfContactCheckpointTest" AND NOT (SFEM_ENABLE_SCCD AND SFEM_ENABLE_CHOLMOD))
            continue()
        endif()
        add_executable(${TEST_DRIVER_NAME} ${TEST_DRIVER})
        target_link_libraries(${TEST_DRIVER_NAME} PRIVATE sfem)
        add_test(NAME ${TEST_DRIVER_NAME} COMMAND ${TEST_DRIVER_NAME})
        list(APPEND SFEM_TARGETS ${TEST_DRIVER_NAME})
    endforeach(TEST_DRIVER ${TEST_DRIVERS})

    # The same applies with the matrix-core path turned off: the generated kernels answer.
    if(TARGET sfem_CudaMatrixCoreApplyTest)
        add_test(NAME sfem_CudaMatrixCoreApplyTest_generated COMMAND sfem_CudaMatrixCoreApplyTest)
        set_tests_properties(sfem_CudaMatrixCoreApplyTest_generated PROPERTIES ENVIRONMENT "SFEM_MATRIX_CORE_APPLY=0")
    endif()

    # Every device launch names its stream (scripts/testing/check_streams.py): a scan of the
    # sources, run in every configuration.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(Python3_Interpreter_FOUND)
        add_test(NAME sfem_StreamGate
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/testing/check_streams.py ${CMAKE_CURRENT_SOURCE_DIR})
    endif()

    # The documentation's Playground cases pass the schema and run, and its links resolve
    # (scripts/testing/check_docs.py).
    if(Python3_Interpreter_FOUND AND TARGET playground)
        add_test(NAME sfem_DocsCasesTest
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/testing/check_docs.py
                         ${CMAKE_CURRENT_SOURCE_DIR} --playground $<TARGET_FILE:playground> --run)
    endif()

    if(TARGET sfem_MaMALTest)
        target_include_directories(sfem_MaMALTest PRIVATE external/ssdf/serial ${CMAKE_CURRENT_BINARY_DIR}/external/ssdf)
        if(TARGET ssdf)
            target_link_libraries(sfem_MaMALTest PRIVATE ssdf)
        endif()
    endif()

    if(SFEM_ENABLE_MPI)
        add_executable(sfem_ParallelLaplacianApplyTest ${SFEM_SRC_DIR}/frontend/tests/mpi/sfem_ParallelLaplacianApplyTest.cpp)
        target_link_libraries(sfem_ParallelLaplacianApplyTest PRIVATE sfem)
        add_test(
            NAME sfem_ParallelLaplacianApplyTest
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 $<TARGET_FILE:sfem_ParallelLaplacianApplyTest>)
        set_tests_properties(sfem_ParallelLaplacianApplyTest PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        list(APPEND SFEM_TARGETS sfem_ParallelLaplacianApplyTest)

        add_executable(sfem_ParallelCGTest ${SFEM_SRC_DIR}/frontend/tests/mpi/sfem_ParallelCGTest.cpp)
        target_link_libraries(sfem_ParallelCGTest PRIVATE sfem)
        add_test(
            NAME sfem_ParallelCGTest
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 $<TARGET_FILE:sfem_ParallelCGTest>)
        set_tests_properties(sfem_ParallelCGTest PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        list(APPEND SFEM_TARGETS sfem_ParallelCGTest)

        add_executable(sfem_ParallelFunctionSpaceTest ${SFEM_SRC_DIR}/frontend/tests/mpi/sfem_ParallelFunctionSpaceTest.cpp)
        target_link_libraries(sfem_ParallelFunctionSpaceTest PRIVATE sfem)
        add_test(
            NAME sfem_ParallelFunctionSpaceTest
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 $<TARGET_FILE:sfem_ParallelFunctionSpaceTest>)
        set_tests_properties(sfem_ParallelFunctionSpaceTest PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        list(APPEND SFEM_TARGETS sfem_ParallelFunctionSpaceTest)

        add_executable(sfem_ParallelSSGMGTest ${SFEM_SRC_DIR}/frontend/tests/mpi/sfem_ParallelSSGMGTest.cpp)
        target_link_libraries(sfem_ParallelSSGMGTest PRIVATE sfem)
        add_test(
            NAME sfem_ParallelSSGMGTest
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 $<TARGET_FILE:sfem_ParallelSSGMGTest>)
        set_tests_properties(sfem_ParallelSSGMGTest PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
        list(APPEND SFEM_TARGETS sfem_ParallelSSGMGTest)

        # Loads, contact surfaces, conditions and files on the boundary, against one rank's.
        add_executable(sfem_ParallelBoundaryTest ${SFEM_SRC_DIR}/frontend/tests/mpi/sfem_ParallelBoundaryTest.cpp)
        target_link_libraries(sfem_ParallelBoundaryTest PRIVATE sfem)
        foreach(np 2 3 4 7)
            add_test(
                NAME sfem_ParallelBoundaryTest_np${np}
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} $<TARGET_FILE:sfem_ParallelBoundaryTest>)
            set_tests_properties(sfem_ParallelBoundaryTest_np${np} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" TIMEOUT 120 PROCESSORS ${np})
        endforeach()
        list(APPEND SFEM_TARGETS sfem_ParallelBoundaryTest)

        if(SFEM_ENABLE_CUDA)
            add_executable(sfem_ParallelExchangeStreamTest ${SFEM_SRC_DIR}/frontend/tests/mpi/sfem_ParallelExchangeStreamTest.cpp)
            target_link_libraries(sfem_ParallelExchangeStreamTest PRIVATE sfem)
            add_test(
                NAME sfem_ParallelExchangeStreamTest
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 $<TARGET_FILE:sfem_ParallelExchangeStreamTest>)
            set_tests_properties(sfem_ParallelExchangeStreamTest PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" TIMEOUT 120)
            list(APPEND SFEM_TARGETS sfem_ParallelExchangeStreamTest)
        endif()

        if(SFEM_ENABLE_RYAML AND SFEM_ENABLE_SRESAMPLE)
            add_executable(sfem_ParallelObstacleTest ${SFEM_SRC_DIR}/frontend/tests/mpi/sfem_ParallelObstacleTest.cpp)
            target_link_libraries(sfem_ParallelObstacleTest PRIVATE sfem)
            add_test(
                NAME sfem_ParallelObstacleTest
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4 $<TARGET_FILE:sfem_ParallelObstacleTest>)
            set_tests_properties(sfem_ParallelObstacleTest PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" TIMEOUT 300)
            list(APPEND SFEM_TARGETS sfem_ParallelObstacleTest)
        endif()

        if(SFEM_ENABLE_RYAML)
            # Decisions all ranks take alike: a regression hangs, so each run has a timeout.
            add_executable(sfem_ParallelCollectivesTest ${SFEM_SRC_DIR}/frontend/tests/mpi/sfem_ParallelCollectivesTest.cpp)
            target_link_libraries(sfem_ParallelCollectivesTest PRIVATE sfem)
            foreach(np 2 4)
                add_test(
                    NAME sfem_ParallelCollectivesTest_np${np}
                    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} $<TARGET_FILE:sfem_ParallelCollectivesTest>)
                set_tests_properties(sfem_ParallelCollectivesTest_np${np} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" TIMEOUT 120 PROCESSORS ${np})
            endforeach()
            list(APPEND SFEM_TARGETS sfem_ParallelCollectivesTest)

            # Lists of nodes in the numbering of the mesh file, however the mesh was read.
            add_executable(sfem_ParallelNodeListTest ${SFEM_SRC_DIR}/frontend/tests/mpi/sfem_ParallelNodeListTest.cpp)
            target_link_libraries(sfem_ParallelNodeListTest PRIVATE sfem)
            foreach(np 1 2 3)
                add_test(
                    NAME sfem_ParallelNodeListTest_np${np}
                    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} $<TARGET_FILE:sfem_ParallelNodeListTest>)
                set_tests_properties(sfem_ParallelNodeListTest_np${np} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" TIMEOUT 120 PROCESSORS ${np})
            endforeach()
            list(APPEND SFEM_TARGETS sfem_ParallelNodeListTest)

            foreach(np 2 4)
                add_test(
                    NAME sfem_NewmarkStartTest_np${np}
                    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} $<TARGET_FILE:sfem_NewmarkStartTest>)
                set_tests_properties(sfem_NewmarkStartTest_np${np} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" TIMEOUT 120 PROCESSORS ${np})
            endforeach()
            # On 7 ranks some nodes have an owner without an element at them.
            foreach(np 2 4 7)
                add_test(
                    NAME sfem_PoissonCaseTest_np${np}
                    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} $<TARGET_FILE:sfem_PoissonCaseTest>)
                set_tests_properties(sfem_PoissonCaseTest_np${np} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1" TIMEOUT 120 PROCESSORS ${np})
            endforeach()
        endif()

        # A team prepare that fails on one rank stops the job at once, with the solver's message:
        # the test passes on that message; a hang fails it at the timeout.
        add_executable(sfem_ParallelTeamPrepareAbortTest ${SFEM_SRC_DIR}/frontend/tests/mpi/sfem_ParallelTeamPrepareAbortTest.cpp)
        target_link_libraries(sfem_ParallelTeamPrepareAbortTest PRIVATE sfem)
        set(sfem_abort_test_message_cg "ConjugateGradient: the operator failed its checks")
        set(sfem_abort_test_message_bcgs "BiCGStab: the operator failed its checks")
        foreach(solver cg bcgs)
            foreach(np 2 4)
                add_test(
                    NAME sfem_ParallelTeamPrepareAbortTest_${solver}_np${np}
                    COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np} $<TARGET_FILE:sfem_ParallelTeamPrepareAbortTest> ${solver})
                set_tests_properties(sfem_ParallelTeamPrepareAbortTest_${solver}_np${np} PROPERTIES
                    ENVIRONMENT "OMP_NUM_THREADS=1" TIMEOUT 120 PROCESSORS ${np}
                    PASS_REGULAR_EXPRESSION "${sfem_abort_test_message_${solver}}")
            endforeach()
        endforeach()
        list(APPEND SFEM_TARGETS sfem_ParallelTeamPrepareAbortTest)
    endif()
endif()

# if(SFEM_ENABLE_BENCHMARK)
#     include(benchmarks/benchmarks.cmake)
# endif()

if(SFEM_ENABLE_PYTHON)
    add_subdirectory(python/bindings)
    set(SFEM_TARGETS ${SFEM_TARGETS} pysfem)
    if(SFEM_ENABLE_TESTING)
        add_test(NAME pysfem_BSRTangentTest
                 COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/bindings/tests/test_bsr_tangent.py)
        set_tests_properties(pysfem_BSRTangentTest PROPERTIES ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:pysfem>")
        add_test(NAME pysfem_Test
                 COMMAND ${Python_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/python/bindings/tests/test_pysfem.py)
        set_tests_properties(pysfem_Test PROPERTIES ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:pysfem>")
    endif()
endif()

# message(STATUS "SFEM_TARGETS: ${SFEM_TARGETS}")

if(SFEM_SUBMODULES)
    target_link_libraries(sfem PUBLIC ${SFEM_SUBMODULES})
endif()

######################################################
######################################################
######################################################
# Installation
######################################################

install(
    TARGETS ${SFEM_TARGETS}
    EXPORT SFEMTargets
    RUNTIME DESTINATION bin
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib)

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/configuration/sfem_config.h.in
    ${CMAKE_BINARY_DIR}/sfem_config.h)

install(FILES ${CMAKE_BINARY_DIR}/sfem_config.h DESTINATION include)

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/configuration/sfem_config.py.in
    ${CMAKE_BINARY_DIR}/sfem_config.py)

configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/configuration/sfem_config.sh.in
    ${CMAKE_BINARY_DIR}/sfem_config.sh)

install(FILES ${CMAKE_BINARY_DIR}/sfem_config.py DESTINATION scripts/sfem)
install(FILES ${CMAKE_BINARY_DIR}/sfem_config.sh DESTINATION workflows)

install(FILES ${SFEM_HEADERS} DESTINATION include)

if(SFEM_ENABLE_HIP)
    install(DIRECTORY ${SFEM_SRC_DIR}/base/hip/compat/ DESTINATION include/hip_compat)
endif()

install(
    EXPORT SFEMTargets
    FILE SFEMTargets.cmake
    NAMESPACE SFEM::
    DESTINATION lib/cmake)

######################################################
# Python scripts
######################################################

install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/python/sfem DESTINATION scripts USE_SOURCE_PERMISSIONS)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/python/requirements.txt DESTINATION scripts)


######################################################
######################################################

# generate the config file that is includes the exports
configure_package_config_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/SFEMConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/SFEMConfig.cmake"
    INSTALL_DESTINATION "lib/cmake")

# generate the version file for the config file
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/SFEMConfigVersion.cmake"
    VERSION "${SFEM_VERSION}"
    COMPATIBILITY AnyNewerVersion)

# install the configuration file
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/SFEMConfig.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/SFEMConfigVersion.cmake
  DESTINATION lib/cmake/)


if(NOT SFEM_ENABLE_SUBMODULE)
    include(cmake/PostInstall.cmake)
endif()

######################################################
######################################################
# Extra targets
######################################################

######################################################

if(TARGET bench_spmv)
    add_custom_command(TARGET bench_spmv POST_BUILD
                       COMMAND ${CMAKE_COMMAND} -E copy
                           $<TARGET_FILE:bench_spmv>
                           spmv
                       COMMENT "Copying 'bench_spmv' executable to 'spmv'")
endif()
