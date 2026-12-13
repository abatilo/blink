#pragma once
#include "matrix.cuh"

__device__ float recurrent_squared_norm(const BF *vector) {
    float sum = 0;
    #pragma unroll
    for (int index = threadIdx.x % 32; index < 128; index += 32) {
        float value = float(vector[index]);
        sum += value * value;
    }
    return sum_warp(sum);
}

extern "C" __global__ void recurrent_filter(Run run) {
    int token = blockIdx.y;
    Row &row = run.rows[token];
    int index = blockIdx.x * 128 + threadIdx.x;
    const auto &attention = run.block().attention;
    auto history = run.history->convolution[run.recurrent()];
    float value = 0;
    for (int tap = 0; tap < 4; ++tap) {
        int source = token + tap - 3;
        float input = source >= 0 ? float(run.rows[source].query[index]) : float(history[3 + source][index]);
        value += input * float(attention.parameters[0][index * 4 + tap]);
    }
    value = rounded(silu(value));
    if (index < 4096) {
        __shared__ BF vector[128];
        vector[threadIdx.x] = value;
        __syncthreads();
        value *= rsqrtf(recurrent_squared_norm(vector) + 1e-6f);
        if (index < 2048) {
            value *= rsqrtf(128.0f);
        }
    }
    row.filtered[index] = value;
}

template<int Width>
__device__ void save_history(Run run, BF (*history)[8192], bool phrase) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    for (int index = 0; index < Width; ++index) {
        int source = run.count + index - Width;
        if (source < 0) {
            history[index][column] = history[Width + source][column];
        } else {
            const Row &row = run.rows[source];
            history[index][column] = phrase ? row.normalized[column] : row.query[column];
        }
    }
}

extern "C" __global__ void recurrent_history(Run run) {
    save_history<3>(run, run.history->convolution[run.recurrent()], false);
}

__device__ float state_sum(float partial) {
    int channel = threadIdx.x % 4;
    float total = 0;
    #pragma unroll
    for (int offset = 0; offset < 16; offset += 4) {
        total += __shfl_sync(0xffffffff, partial, channel + offset, 16);
    }
    total += __shfl_xor_sync(0xffffffff, total, 2);
    total += __shfl_xor_sync(0xffffffff, total, 1);
    return total;
}

extern "C" __global__ void recurrence(Run run) {
    int head = blockIdx.x / 8;
    int lane = threadIdx.x % 16;
    int channel = (blockIdx.x % 8) * 16 + threadIdx.x / 16;
    int key_base = (head / 2) * 128 + lane;
    int output = head * 128 + channel;
    float *memory = run.history->recurrent[run.recurrent()][head][channel];
    float state[8];
    #pragma unroll
    for (int index = 0; index < 8; ++index) {
        state[index] = memory[index * 16 + lane];
    }
    const auto &attention = run.block().attention;
    float decay_scale = -expf(float(attention.parameters[2][head]));
    float bias = float(attention.parameters[3][head]);
    for (int token = 0; token < run.count; ++token) {
        Row &row = run.rows[token];
        float rate = float(row.parameters[head]) + bias;
        float decay = expf(decay_scale * (rate > 20 ? rate : log1pf(expf(rate))));
        float beta = rounded(sigmoid(float(row.parameters[head + 32])));
        float predicted = 0;
        #pragma unroll
        for (int index = 0; index < 8; ++index) {
            state[index] *= decay;
            predicted += __fmul_rn(state[index], row.filtered[2048 + key_base + index * 16]);
        }
        float delta = (row.filtered[4096 + output] - state_sum(predicted)) * beta;
        float result = 0;
        #pragma unroll
        for (int index = 0; index < 8; ++index) {
            int position = key_base + index * 16;
            state[index] += __fmul_rn(delta, row.filtered[2048 + position]);
            result += __fmul_rn(state[index], row.filtered[position]);
        }
        result = state_sum(result);
        if (lane == 0) {
            row.attended[output] = result;
        }
    }
    #pragma unroll
    for (int index = 0; index < 8; ++index) {
        memory[index * 16 + lane] = state[index];
    }
}

__device__ float recurrent_value(float normalized, float weight, float gate) {
    return rounded(rounded(normalized) * weight) * sigmoid(gate);
}

extern "C" __global__ void recurrent_gate(Run run) {
    Row &row = run.rows[blockIdx.y];
    int index = blockIdx.x * 128 + threadIdx.x;
    float value = float(row.attended[index]);
    float inverse = rms_inverse<128>(row.attended + blockIdx.x * 128);
    float norm = float(run.block().attention.parameters[1][threadIdx.x]);
    row.attended[index] = recurrent_value(value * inverse, norm, float(row.extra[index]));
}
