#pragma once
#include "runtime.cuh"

extern "C" __global__ void route_logits(Run run) {
    Row &row = run.rows[blockIdx.y];
    int expert = warp_row();
    if (expert > 256) {
        return;
    }
    const BF *weights = expert == 256 ? run.block().shared_gate : run.block().router + expert * 2048;
    float score = dot_bf(weights, row.input, 2048);
    if (leader()) {
        if (expert == 256) {
            row.shared_gate = sigmoid(rounded(score));
        } else {
            row.router[expert] = score;
        }
    }
}

extern "C" __global__ void route(Run run) {
    Row &row = run.rows[blockIdx.y];
    using Reduce = cub::BlockReduce<unsigned, 256>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ unsigned selected;
    unsigned bits = __bfloat16_as_ushort(row.router[threadIdx.x]);
    unsigned ordered = bits ^ ((bits & 0x8000) ? 0xffff : 0x8000);
    unsigned key = (ordered << 16) | (255 - threadIdx.x);
    float total = 0;
    for (int rank = 0; rank < 8; ++rank) {
        unsigned best = Reduce(storage).Reduce(key, cuda::maximum<unsigned>());
        if (threadIdx.x == 0) {
            selected = 255 - (best & 0xffff);
            row.experts[rank] = selected;
            float score = __expf(float(row.router[selected]) - float(row.router[row.experts[0]]));
            row.scores[rank] = score;
            total += score;
        }
        __syncthreads();
        if (threadIdx.x == selected) {
            key = 0;
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        for (int rank = 0; rank < 8; ++rank) {
            row.scores[rank] = rounded(row.scores[rank] / total);
        }
    }
}

template<int Projection>
__device__ float expert_dot(Run run, Row &row, int rank, int output, const BF *input) {
    constexpr int columns = Projection == 2 ? 512 : 2048;
    if (rank == 8) {
        return dot_mx(run.block().shared[Projection], output, columns, input);
    }
    auto weights = run.block().experts[row.experts[rank]][Projection];
    return dot_fp4(weights, output, columns, input);
}

extern "C" __global__ void expert_up(Run run) {
    Row &row = run.rows[blockIdx.y];
    int output = warp_row() % 512;
    int rank = warp_row() / 512;
    float gate = expert_dot<0>(run, row, rank, output, row.input);
    float up = expert_dot<1>(run, row, rank, output, row.input);
    if (leader()) {
        row.intermediate[rank][output] = rounded(silu(rounded(gate))) * rounded(up);
    }
}

extern "C" __global__ void expert_down(Run run) {
    Row &row = run.rows[blockIdx.y];
    int column = warp_row() % 2048;
    int rank = warp_row() / 2048;
    float value = expert_dot<2>(run, row, rank, column, row.intermediate[rank]);
    if (leader()) {
        row.expert_output[rank][column] = value;
    }
}

extern "C" __global__ void combine(Run run) {
    Row &row = run.rows[blockIdx.y];
    int column = blockIdx.x * blockDim.x + threadIdx.x;
    float value = 0;
    for (int rank = 0; rank < 8; ++rank) {
        value += rounded(row.scores[rank] * float(row.expert_output[rank][column]));
    }
    float shared = float(row.shared_gate) * float(row.expert_output[8][column]);
    row.output[column] = rounded(value) + rounded(shared);
}
