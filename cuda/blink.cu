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

#include "phrase.cuh"
#include "experts.cuh"

extern "C" __global__ void check_formats(float *output) {
    int code = threadIdx.x;
    __shared__ BF vector[128];
    for (int column = code; column < 128; column += 32) {
        vector[column] = float(column == 1 || column == 3);
    }
    if (code == 0) {
        vector[0] = 4096.0f;
    }
    __syncwarp();
    output[120 + code] = recurrent_squared_norm(vector);
    __shared__ Byte scales[4];
    const float inputs[16] = {0, 0.25f, 0.5f, 0.75f, 1, 1.25f, 1.5f, 1.75f, 2, 2.5f, 3, 3.5f, 4, 5, 6, -6};
    float factor = 0;
    if (code < 16) {
        factor = code < 8 ? 1 : -0.5f;
    }
    int column = (code % 8) * 2;
    Byte packed = encode_pair(inputs[column] * factor, inputs[column + 1] * factor, 0.25f, scales, code);
    __syncthreads();
    float scale = 0.25f * decode_fp8(scales[code / 8]);
    output[48 + 2 * code] = decode_fp4(packed & 15) * scale;
    output[49 + 2 * code] = decode_fp4(packed >> 4) * scale;
    if (code < 8) {
        const float dots[8] = {-1024, -512, -341, -96, 0, 3, 96, 1024};
        output[112 + code] = phrase_strength(dots[code]);
    }
    if (code >= 16) {
        return;
    }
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
    const auto &experts = model->layers[layer].experts;
    float gate_input = *experts[0][0].input_scale;
    if (*experts[expert][0].input_scale != gate_input || *experts[expert][1].input_scale != gate_input ||
        *experts[expert][0].scale != *experts[expert][1].scale) {
        atomicAdd(invalid, 1);
    }
    if (layer == 11 && *experts[expert][2].input_scale > *experts[193][2].input_scale) {
        atomicAdd(invalid, 1);
    }
    if (layer == 0 && expert == 0) {
        float scale = *model->phrase.scale;
        if (!isfinite(scale) || scale <= 0) {
            atomicAdd(invalid, 1);
        }
    }
}

#include "residual.cuh"
#include "attention.cuh"
