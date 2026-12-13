#pragma once
#include "recurrent.cuh"

extern "C" __global__ void phrase_lookup(Run run) {
    const Phrase &phrase = run.model->phrase;
    int position = run.start + blockIdx.y;
    int head = blockIdx.x;
    unsigned long long hash = 0;
    bool boundary = false;
    for (int shift = 0; shift < (head < 8 ? 2 : 3); ++shift) {
        int token = (position < shift || boundary) ? 248044 : run.tokens[position - shift];
        hash ^= static_cast<unsigned long long>(phrase.multipliers[shift]) * token;
        boundary = shift > 0 && token == 248044;
    }
    long long size = phrase.sizes[head];
    long long relative = static_cast<long long>(hash) % size;
    int index = int(phrase.offsets[head] + (relative < 0 ? relative + size : relative));
    Matrix shard = phrase.shards[index / 1250028];
    float value = fp4_at(shard, (index % 1250028) * 128 + threadIdx.x);
    run.rows[blockIdx.y].input[head * 128 + threadIdx.x] = value * *phrase.scale;
}

extern "C" __global__ void phrase_project(Run run) {
    DenseTile tile;
    bool key = tile.first < 8192;
    const auto &phrase = run.model->phrase;
    const BF *weights = key ? phrase.key : phrase.value;
    if (!key) {
        tile.first -= 8192;
    }
    const BF *input = run.rows[tile.source(run.count)].input;
    Accumulator result = multiply_dense<2048>(weights + tile.first * 2048, input);
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        int token = tile.destination(index);
        if (token < run.count) {
            Row &row = run.rows[token];
            BF *target = key ? row.query : row.output;
            target[tile.channel(index)] = result.values[index];
        }
    }
}

__device__ float phrase_strength(float dot) {
    float score = rounded(rounded(dot) * rsqrtf(2048.0f));
    float root = rounded(sqrtf(fmaxf(1e-6f, fabsf(score))));
    return rounded(sigmoid(score == 0 ? 0 : copysignf(root, score)));
}

extern "C" __global__ void phrase_gate(Run run) {
    Row &row = run.rows[blockIdx.y];
    const Phrase &phrase = run.model->phrase;
    int base = blockIdx.x * 2048;
    float key_inverse = rms_inverse<2048>(row.query + base);
    float query_inverse = rms_inverse<2048>(row.residual + base);
    float dot = 0;
    for (int column = threadIdx.x; column < 2048; column += 256) {
        int index = base + column;
        float key = rounded(float(row.query[index]) * key_inverse * (1 + phrase.key_norm[index]));
        float query = rounded(float(row.residual[index]) * query_inverse * (1 + phrase.query_norm[index]));
        dot += rounded(key * query);
    }
    float gate = phrase_strength(sum_block<256>(dot));
    for (int column = threadIdx.x; column < 2048; column += 256) {
        float value = rounded(float(row.output[column]) * gate);
        row.mixed[base + column] = value;
    }
    __syncthreads();
    float inverse = rms_inverse<2048>(row.mixed + base);
    for (int column = threadIdx.x; column < 2048; column += 256) {
        int index = base + column;
        row.normalized[index] = float(row.mixed[index]) * inverse * (1 + phrase.conv_norm[index]);
    }
}

extern "C" __global__ void phrase_filter(Run run) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int token = blockIdx.y;
    Row &row = run.rows[token];
    float sum = 0;
    for (int tap = 0; tap < 4; ++tap) {
        int source = token + tap * 3 - 9;
        float value = source >= 0 ? float(run.rows[source].normalized[column])
                                  : float(run.history->phrase[9 + source][column]);
        sum += value * float(run.model->phrase.conv[column * 4 + tap]);
    }
    float output = rounded(float(row.mixed[column]) + rounded(silu(sum)));
    row.residual[column] = float(row.residual[column]) + output;
}

extern "C" __global__ void phrase_history(Run run) {
    save_history<9>(run, run.history->phrase, true);
}
