#pragma once

#if defined(__HIPCC__) || defined(PARADOX_BACKEND_HIP)
#include "hip/api.hiph"
#elif defined(__CUDACC__) || defined(PARADOX_BACKEND_CUDA)
#include "cuda/api.cuh"
#else
#error "Exactly one of PARADOX_BACKEND_CUDA or PARADOX_BACKEND_HIP must be active"
#endif
