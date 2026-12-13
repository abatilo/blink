#pragma once
#include "runtime.cuh"

extern "C" __global__ void embed(Run run) {
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    int id = run.tokens[run.start + blockIdx.y];
    run.rows[blockIdx.y].residual[column] = run.model->embedding[id * 2048 + column % 2048];
}

extern "C" __global__ void normalize(Run run) {
    Row &row = run.rows[blockIdx.y];
    int base = blockIdx.x * 2048;
    float partial = 0;
    for (int index = threadIdx.x; index < 2048; index += 256) {
        float value = float(row.residual[base + index]);
        partial += value * value;
    }
    float inverse = rsqrtf(sum_block<256>(partial) / 2048 + 1e-6f);
    for (int index = threadIdx.x; index < 2048; index += 256) {
        int column = base + index;
        row.normalized[column] = float(row.residual[column]) * inverse * (1 + run.mixer().norm[column]);
    }
}

extern "C" __global__ void mix_down(Run run) {
    Row &row = run.rows[blockIdx.y];
    int output = warp_row();
    if (output >= 260 || (run.stage == 2 && output >= 256)) {
        return;
    }
    bool injection = output >= 256;
    auto weights = injection ? run.connection().inject + (output - 256) * 8192 : run.mixer().down + output * 8192;
    float value = rounded(dot_bf(weights, row.normalized, 8192)) * 0.25f;
    if (leader()) {
        if (injection) {
            row.inject[output - 256] = 2 * sigmoid(value);
        } else {
            row.compressed[output] = silu(value);
        }
    }
}

extern "C" __global__ void mix_up(Run run) {
    Row &row = run.rows[blockIdx.y];
    int column = warp_row();
    float value = 0;
    for (int group = 0; group < 4; ++group) {
        int index = column + group * 2048;
        float gate = dot_bf(run.mixer().up + index * 256, row.compressed, 256);
        value += rounded(rounded(sigmoid(rounded(gate))) * float(row.normalized[index]));
    }
    if (leader()) {
        row.input[column] = value * 0.25f;
    }
}

extern "C" __global__ void inject(Run run) {
    Row &row = run.rows[blockIdx.y];
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    float update = float(row.inject[column / 2048]) * float(row.output[column % 2048]);
    row.residual[column] = float(row.residual[column]) + rounded(update);
}

extern "C" __global__ void vocabulary(Run run) {
    int id = warp_row();
    int row = run.count - run.outputs + blockIdx.y;
    float score = dot_mx(run.model->head, id, 2048, run.rows[row].input);
    if (leader()) {
        run.logits[blockIdx.y * 248320 + id] = score;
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
