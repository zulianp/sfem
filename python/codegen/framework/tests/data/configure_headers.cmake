# The two headers CMake configures and every generated source includes, without
# configuring a build: the library's own templates and number types, no options.
#   cmake -DROOT=<repository> -DOUT=<folder> -P configure_headers.cmake
include(${ROOT}/external/smesh/cmake/SMESHNumbers.cmake)
set(SFEM_LOG_LEVEL 0)
set(SMESH_LOG_LEVEL 0)
configure_file(${ROOT}/configuration/sfem_config.h.in ${OUT}/sfem_config.h)
configure_file(${ROOT}/external/smesh/src/base/smesh_config.hpp.in
               ${OUT}/external/smesh/smesh_config.hpp @ONLY)
