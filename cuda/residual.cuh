#pragma once
#include "matrix.cuh"

extern "C" __global__ void embed(Run run) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int id = run.tokens[run.start + blockIdx.y];
    run.rows[blockIdx.y].residual[column] = run.model->embedding[id * 2048 + column % 2048];
}

extern "C" __global__ void normalize(Run run) {
    Row &row = run.rows[blockIdx.y];
    int base = blockIdx.x * 2048;
    float inverse = rms_inverse<2048>(row.residual + base);
    for (int index = threadIdx.x; index < 2048; index += 256) {
        int column = base + index;
        row.normalized[column] = float(row.residual[column]) * inverse * (1 + run.mixer().norm[column]);
    }
}

extern "C" __global__ void mix_down(Run run) {
    DenseTile tile;
    bool injection = tile.first == 256;
    if (injection && run.stage == 2) {
        return;
    }
    const BF *input = run.rows[tile.source(run.count)].normalized;
    Accumulator result;
    if (run.stage == 2) {
        result = multiply_dense<8192>(run.mixer().down + tile.first * 8192, input);
    } else {
        const uint4 *weights = run.expanded[run.layer].mixer[run.stage] + tile.first * (8192 / 8);
        result = injection ? multiply_dense<8192, 4, 4, 2048>(weights, input)
                           : multiply_dense<8192>(weights, input);
    }
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        int token = tile.destination(index);
        int channel = tile.channel(index);
        if (token >= run.count || channel >= 260) {
            continue;
        }
        Row &row = run.rows[token];
        float value = rounded(result.values[index]) * 0.25f;
        if (injection) {
            row.inject[channel - 256] = 2 * rounded(sigmoid(value));
        } else {
            row.compressed[channel] = silu(value);
        }
    }
}

extern "C" __global__ void mix_up(Run run) {
    DenseTile tile;
    const BF *input = run.rows[tile.source(run.count)].compressed;
    Accumulator sum = {};
    for (int group = 0; group < 4; ++group) {
        int base = group * 2048;
        const BF *weights = run.mixer().up + (base + tile.first) * 256;
        Accumulator result = multiply_dense<256>(weights, input);
        #pragma unroll
        for (int index = 0; index < 4; ++index) {
            int token = tile.destination(index);
            if (token < run.count) {
                float gate = rounded(sigmoid(rounded(result.values[index])));
                float value = float(run.rows[token].normalized[base + tile.channel(index)]);
                sum.values[index] += rounded(value * gate);
            }
        }
    }
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        int token = tile.destination(index);
        if (token < run.count) {
            run.rows[token].input[tile.channel(index)] = sum.values[index] * 0.25f;
        }
    }
}

extern "C" __global__ void inject(Run run) {
    Row &row = run.rows[blockIdx.y];
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    float update = float(row.inject[column / 2048]) * float(row.output[column % 2048]);
    row.residual[column] = float(row.residual[column]) + rounded(update);
}

extern "C" __global__ void vocabulary(Run run) {
    DenseTile tile;
    int first = run.count - run.outputs;
    const BF *input = run.rows[first + tile.source(run.outputs)].input;
    Projection projection = {run.model->head, tile.first};
    Accumulator scores = multiply_dense<2048>(&projection, input);
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        int token = tile.destination(index);
        if (token < run.outputs) {
            run.logits[token * 248320 + tile.channel(index)] = rounded(scores.values[index]);
        }
    }
}

extern "C" __global__ void choose_token(Run run) {
    using Candidate = cub::KeyValuePair<int, float>;
    using Reduce = cub::BlockReduce<Candidate, 512>;
    __shared__ typename Reduce::TempStorage storage;
    const float *scores = run.logits + blockIdx.y * 248320;
    Candidate best(0, -CUDART_INF_F);
    for (int index = threadIdx.x; index < 248320; index += 512) {
        float score = scores[index];
        if (!isfinite(score)) {
            best = Candidate(-1, CUDART_INF_F);
            break;
        }
        if (score > best.value) {
            best = Candidate(index, score);
        }
    }
    Candidate winner = Reduce(storage).Reduce(best, cub::ArgMax());
    if (threadIdx.x == 0) {
        run.predictions[blockIdx.y] = winner.key;
    }
}
