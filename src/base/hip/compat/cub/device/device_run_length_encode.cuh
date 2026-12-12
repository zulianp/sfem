#ifndef SFEM_HIP_COMPAT_CUB_DEVICE_RUN_LENGTH_ENCODE_CUH
#define SFEM_HIP_COMPAT_CUB_DEVICE_RUN_LENGTH_ENCODE_CUH

// CUB's DeviceRunLengthEncode under HIP: hipCUB, whose cub::DeviceRunLengthEncode calls take the same arguments in the same order.
#include <hipcub/device/device_run_length_encode.hpp>

namespace cub = hipcub;

#endif  // SFEM_HIP_COMPAT_CUB_DEVICE_RUN_LENGTH_ENCODE_CUH
