#pragma once
#include "matrix.cuh"

extern "C" __global__ void recurrent_project(Run run) {
    int output = warp_row() * 16;
    if (output < 8192) {
        project(run, 0, output, &Row::input, &Row::query);
    } else if (output < 12288) {
        project(run, 1, output - 8192, &Row::input, &Row::extra);
    } else {
        int parameter = (output - 12288) / 32;
        project(run, 2 + parameter, output % 32, &Row::input, &Row::parameters, parameter * 32);
    }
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
        value *= rsqrtf(sum_block<128>(value * value) + 1e-6f);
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

extern "C" __global__ void recurrence(Run run) {
    int head = blockIdx.x / 16;
    int lane = threadIdx.x % 32;
    int channel = (blockIdx.x % 16) * 8 + threadIdx.x / 32;
    int key_base = (head / 2) * 128 + lane;
    int output = head * 128 + channel;
    float *memory = run.history->recurrent[run.recurrent()][head][channel];
    float state[4];
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        state[index] = memory[index * 32 + lane];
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
        for (int index = 0; index < 4; ++index) {
            state[index] *= decay;
            predicted += __fmul_rn(state[index], row.filtered[2048 + key_base + index * 32]);
        }
        float delta = (row.filtered[4096 + output] - sum_warp(predicted)) * beta;
        float result = 0;
        #pragma unroll
        for (int index = 0; index < 4; ++index) {
            int position = key_base + index * 32;
            state[index] += __fmul_rn(delta, row.filtered[2048 + position]);
            result += __fmul_rn(state[index], row.filtered[position]);
        }
        result = sum_warp(result);
        if (lane == 0) {
            row.attended[output] = result;
        }
    }
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        memory[index * 32 + lane] = state[index];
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

extern "C" __global__ void project_output(Run run) {
    project(run, 4, warp_row() * 16, &Row::attended, &Row::output);
}
