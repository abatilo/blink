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

__device__ Byte encode_pair(float first, float second, float global, Byte *scales, int pair) {
    float peak = fmaxf(fabsf(first), fabsf(second));
    #pragma unroll
    for (int step = 4; step > 0; step /= 2) {
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, step, 8));
    }
    Byte code = __nv_cvt_float_to_fp8(peak / (6 * global), __NV_SATFINITE, __NV_E4M3);
    if (pair % 8 == 0) {
        scales[pair / 8] = code;
    }
    float divisor = decode_fp8(code) * global;
    if (divisor == 0) {
        return 0;
    }
    return __nv_cvt_float2_to_fp4x2(make_float2(first / divisor, second / divisor), __NV_E2M1, cudaRoundNearest);
}

template<int Columns>
__device__ void quantize(const BF *input, Activations<Columns> &output, float scale, int pair) {
    output.data[pair] = encode_pair(float(input[pair * 2]), float(input[pair * 2 + 1]), scale, output.scales, pair);
}

extern "C" __global__ void pack_gate_input(Run run) {
    Row &row = run.rows[blockIdx.y];
    float scale = *run.block().experts[0][0].input_scale;
    quantize(row.input, row.routed, scale, blockIdx.x * 256 + threadIdx.x);
}

extern "C" __global__ void pack_down_input(Run run) {
    Row &row = run.rows[blockIdx.y];
    int rank = blockIdx.x;
    float scale = *run.block().experts[row.experts[rank]][2].input_scale;
    quantize(row.intermediate[rank], row.down[rank], scale, threadIdx.x);
}

template<int Projection>
__device__ float expert_dot(Run run, Row &row, int rank, int output, const BF *input) {
    constexpr int columns = Projection == 2 ? 512 : 2048;
    if (rank == 8) {
        return dot_mx(run.block().shared[Projection], output, columns, input);
    }
    auto weights = run.block().experts[row.experts[rank]][Projection];
    Matrix packed = Projection == 2 ? row.down[rank].matrix() : row.routed.matrix();
    return dot_fp4(weights, output, columns, packed);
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
