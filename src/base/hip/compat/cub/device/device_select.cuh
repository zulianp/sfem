#ifndef SFEM_HIP_COMPAT_CUB_DEVICE_SELECT_CUH
#define SFEM_HIP_COMPAT_CUB_DEVICE_SELECT_CUH

// CUB's DeviceSelect under HIP: hipCUB, whose cub::DeviceSelect calls take the same arguments in the same order.
#include <hipcub/device/device_select.hpp>

namespace cub = hipcub;

#endif  // SFEM_HIP_COMPAT_CUB_DEVICE_SELECT_CUH
