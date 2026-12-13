#include "weights.cuh"
#include <cuda_fp4.h>
#include <cuda_fp8.h>

__device__ float decode_fp4(Byte code) {
    return __half2float(__half(__nv_cvt_fp4_to_halfraw(code, __NV_E2M1)));
}

__device__ float decode_fp8(Byte code) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)));
}

__device__ float decode_scale(Byte exponent) {
    return __uint_as_float(unsigned(exponent) << 23);
}

#include "recurrent.cuh"

extern "C" __global__ void check_formats(float *output) {
    int code = threadIdx.x;
    output[code] = decode_fp4(code) * decode_fp8(0x40) * 0.25f;
    output[16 + code] = decode_fp8(0x38 + code) * decode_scale(126);
    output[32 + code] = recurrent_value(1.0f, 0.5f, float(code - 8));
}

extern "C" __global__ void check_weights(const Model *model, int *invalid) {
    int layer = blockIdx.x;
    int expert = threadIdx.x;
    for (int projection = 0; projection < 3; ++projection) {
        ExpertMatrix weights = model->layers[layer].experts[expert][projection];
        float scale = *weights.scale;
        float input = *weights.input_scale;
        if (!isfinite(scale) || scale <= 0 || !isfinite(input) || input <= 0) {
            atomicAdd(invalid, 1);
        }
    }
    if (layer == 0 && expert == 0) {
        float scale = *model->phrase.scale;
        if (!isfinite(scale) || scale <= 0) {
            atomicAdd(invalid, 1);
        }
    }
}

#include "residual.cuh"
#include "experts.cuh"
#include "phrase.cuh"
#include "attention.cuh"
