#pragma once
#include "runtime.cuh"

__device__ unsigned word(const Byte *data) {
    return *reinterpret_cast<const unsigned *>(data);
}

struct Accumulator {
    float values[4];
};

template<int Columns>
__device__ Accumulator multiply_fp4(Matrix weights, int first, Matrix input) {
    int lane = threadIdx.x % 32;
    int row = first + lane / 4;
    int scale_row = row + (lane % 2) * 8;
    Accumulator product = {};
    #pragma unroll 4
    for (int column = 0; column < Columns; column += 64) {
        int offset = column / 2 + (lane % 4) * 4;
        const Byte *weight = weights.data + row * (Columns / 2) + offset;
        const Byte *activation = input.data + offset;
        unsigned weight_scales = word(weights.scales + (scale_row * Columns + column) / 16);
        unsigned input_scales = word(input.scales + column / 16);
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(product.values[0]), "+f"(product.values[1]), "+f"(product.values[2]), "+f"(product.values[3])
            : "r"(word(weight)), "r"(word(weight + 4 * Columns)),
              "r"(word(weight + 16)), "r"(word(weight + 4 * Columns + 16)),
              "r"(word(activation)), "r"(word(activation + 16)), "r"(weight_scales), "r"(input_scales));
    }
    return product;
}

__device__ void store_check(Accumulator result, float *values) {
    int lane = threadIdx.x;
    for (int index = 0; index < 4; ++index) {
        int row = lane / 4 + (index / 2) * 8;
        int column = (lane % 4) * 2 + index % 2;
        values[row * 8 + column] = result.values[index];
    }
}

extern "C" __global__ void check_matrix(const Byte *weights, const Byte *input, float *values) {
    int lane = threadIdx.x;
    Matrix left = {weights, weights + 16 * 64};
    Matrix right = {input + (lane / 4) * 64, input + 8 * 64 + (lane / 4) * 8};
    Accumulator result = multiply_fp4<128>(left, 0, right);
    store_check(result, values);
}

__device__ unsigned scaled_pair(const Byte *data, float scale) {
    unsigned short packed = *reinterpret_cast<const unsigned short *>(data);
    __half2 values = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    float2 pair = __half22float2(values);
    return __bfloat16_as_ushort(BF(pair.x * scale)) |
           (unsigned(__bfloat16_as_ushort(BF(pair.y * scale))) << 16);
}

__device__ unsigned pair_word(const BF *data) {
    return word(reinterpret_cast<const Byte *>(data));
}

template<int Columns>
__device__ Accumulator multiply_mx(Matrix weights, int first, const BF *input) {
    int lane = threadIdx.x % 32;
    int row = first + lane / 4;
    Accumulator product = {};
    #pragma unroll 4
    for (int column = 0; column < Columns; column += 16) {
        int offset = column + (lane % 4) * 2;
        const Byte *data = weights.data + row * Columns + offset;
        int group = (row * Columns + column) / 32;
        float lower = decode_scale(weights.scales[group]);
        float upper = decode_scale(weights.scales[group + 8 * Columns / 32]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(product.values[0]), "+f"(product.values[1]), "+f"(product.values[2]), "+f"(product.values[3])
            : "r"(scaled_pair(data, lower)), "r"(scaled_pair(data + 8 * Columns, upper)),
              "r"(scaled_pair(data + 8, lower)), "r"(scaled_pair(data + 8 * Columns + 8, upper)),
              "r"(pair_word(input + offset)), "r"(pair_word(input + offset + 8)));
    }
    return product;
}

template<int Columns, int Width>
__device__ void project(Run run, int projection, int first, BF (Row::*source)[Columns],
                        BF (Row::*target)[Width], int base = 0) {
    int lane = threadIdx.x % 32;
    int start = blockIdx.y * 8;
    int token = min(start + lane / 4, run.count - 1);
    Matrix matrix = run.block().attention.projections[projection];
    Accumulator result = multiply_mx<Columns>(matrix, first, run.rows[token].*source);
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        int destination = start + 2 * (lane % 4) + index % 2;
        if (destination < run.count) {
            int channel = base + first + lane / 4 + (index / 2) * 8;
            (run.rows[destination].*target)[channel] = result.values[index];
        }
    }
}

extern "C" __global__ void check_mx(const Byte *weights, const BF *input, float *values) {
    int lane = threadIdx.x;
    Matrix matrix = {weights, weights + 16 * 128};
    Accumulator result = multiply_mx<128>(matrix, 0, input + (lane / 4) * 128);
    store_check(result, values);
}
