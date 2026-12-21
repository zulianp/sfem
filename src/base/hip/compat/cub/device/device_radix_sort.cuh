#ifndef SFEM_HIP_COMPAT_CUB_DEVICE_RADIX_SORT_CUH
#define SFEM_HIP_COMPAT_CUB_DEVICE_RADIX_SORT_CUH

// CUB's DeviceRadixSort under HIP: hipCUB, whose cub::DeviceRadixSort calls take the same arguments in the same order.
#include <hipcub/device/device_radix_sort.hpp>

namespace cub = hipcub;

#endif  // SFEM_HIP_COMPAT_CUB_DEVICE_RADIX_SORT_CUH
