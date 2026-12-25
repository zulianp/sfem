cmake_minimum_required(VERSION 3.20)

# A standalone project against an installed SFEM and LibTorch (scripts/setup_laptop.sh, scripts/setup_alps.sh):
#
#   cmake -S spikes/ml -B build -DSFEM_DIR=<sfem install>/lib/cmake -DTorch_DIR=<torch>/share/cmake/Torch
project(sfem_ml LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)  # LibTorch's headers
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(SFEM CONFIG REQUIRED)
find_package(Torch CONFIG REQUIRED)

# SFEM exports header-only Thrust as -lThrust in a CUDA build.
if(NOT TARGET Thrust)
    add_library(Thrust INTERFACE IMPORTED)
endif()

add_library(sfem_ml STATIC
    src/ml_CascadeSolver.cpp
    src/ml_FusedNetwork.cpp
    src/ml_Muon.cpp
    src/ml_Network.cpp
    src/ml_NeuralSolver.cpp
    src/ml_Problem.cpp
    src/ml_StepStart.cpp
    src/ml_Trainer.cpp)
target_include_directories(sfem_ml PUBLIC src)
target_link_libraries(sfem_ml PUBLIC SFEM::sfem ${TORCH_LIBRARIES})

# The fused kernels, where SFEM and LibTorch both have CUDA. LibTorch enables the language and adds its own
# architecture flags. The kernels use sm_90a's tensor core instructions; on another GPU they are not called.
if(TORCH_CUDA_LIBRARIES AND CMAKE_CUDA_COMPILER AND TARGET CUDA::cudart)
    set(CMAKE_CUDA_FLAGS "")
    add_library(sfem_ml_fused STATIC src/cuda/ml_fused_kernels.cu)
    set_target_properties(sfem_ml_fused PROPERTIES CUDA_ARCHITECTURES OFF CUDA_STANDARD 17)
    target_compile_options(sfem_ml_fused PRIVATE -arch=sm_90a)
    target_link_libraries(sfem_ml_fused PUBLIC CUDA::cudart)
    target_link_libraries(sfem_ml PUBLIC sfem_ml_fused)
    target_compile_definitions(sfem_ml PUBLIC SFEM_ML_ENABLE_CUDA)
endif()

# The CUDA wheel is built against the NCCL it installs beside itself, newer than a cluster's.
file(GLOB SFEM_ML_NCCL "${TORCH_INSTALL_PREFIX}/../nvidia/nccl/lib/libnccl.so.2")
if(SFEM_ML_NCCL)
    target_link_libraries(sfem_ml PUBLIC ${SFEM_ML_NCCL})
endif()

foreach(driver ml_train ml_run ml_compare)
    add_executable(${driver} drivers/${driver}.cpp)
    target_link_libraries(${driver} PRIVATE sfem_ml)
endforeach()

enable_testing()
add_executable(ml_test tests/ml_test.cpp)
target_link_libraries(ml_test PRIVATE sfem_ml)
add_test(NAME ml_test COMMAND ml_test)
