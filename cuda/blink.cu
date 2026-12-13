#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

using Byte = unsigned char;

__device__ float decode_fp4(Byte code) {
    return __half2float(__half(__nv_cvt_fp4_to_halfraw(code, __NV_E2M1)));
}

__device__ float decode_fp8(Byte code) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(code, __NV_E4M3)));
}

__device__ float decode_scale(Byte exponent) {
    return __uint_as_float(unsigned(exponent) << 23);
}

extern "C" __global__ void check_formats(float *output) {
    int code = threadIdx.x;
    output[code] = decode_fp4(code) * decode_fp8(0x40) * 0.25f;
    output[16 + code] = decode_fp8(0x38 + code) * decode_scale(126);
}
