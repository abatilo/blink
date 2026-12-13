#pragma once
#include "matrix.cuh"
#include <cub/block/block_scan.cuh>

extern "C" __global__ void route_logits(Run run) {
    DenseTile tile;
    const BF *input = run.rows[tile.source(run.count)].input;
    bool shared = tile.first == 256;
    Accumulator result = shared
        ? multiply_dense<2048, 1>(run.block().shared_gate, input)
        : multiply_dense<2048>(run.block().router + tile.first * 2048, input);
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        int token = tile.destination(index);
        int expert = tile.channel(index);
        if (token >= run.count || expert > 256) {
            continue;
        }
        Row &row = run.rows[token];
        if (shared) {
            row.shared_gate = sigmoid(rounded(result.values[index]));
        } else {
            row.router[expert] = result.values[index];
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
            float score = expf(float(row.router[selected]) - float(row.router[row.experts[0]]));
            row.scores[rank] = score;
            total += score;
        }
        __syncthreads();
        if (threadIdx.x == selected) {
            key = 0;
        }
        __syncthreads();
    }
    if (threadIdx.x < 8 && run.count > 1) {
        Routing &routing = run.history->routing;
        int expert = row.experts[threadIdx.x];
        int slot = atomicAdd(&routing.counts[expert], 1);
        routing.assignments[expert][slot] = blockIdx.y * 8 + threadIdx.x;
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

extern "C" __global__ void group_experts(Run run) {
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage storage;
    int expert = threadIdx.x;
    Routing &routing = run.history->routing;
    int count = routing.counts[expert];
    int start, total;
    Scan(storage).ExclusiveSum((count + 7) / 8, start, total);
    for (int offset = 0; offset < count; offset += 8) {
        routing.tiles[start + offset / 8] = {expert, offset, min(8, count - offset)};
    }
    if (expert == 0) {
        routing.total = total;
    }
    routing.counts[expert] = 0;
}

__device__ int assignment(Run run, ExpertTile tile, int column) {
    if (run.count == 1) {
        return blockIdx.y;
    }
    return run.history->routing.assignments[tile.expert][tile.offset + column];
}

__device__ float gated_product(float gate, float up) {
    return rounded(silu(rounded(gate))) * rounded(up);
}

template<bool Down>
__device__ void routed_projection(Run run) {
    int lane = threadIdx.x % 32;
    int first = warp_row() * 16;
    ExpertTile tile;
    if (run.count == 1) {
        tile = {run.rows[0].experts[blockIdx.y], 0, 1};
    } else {
        const Routing &routing = run.history->routing;
        if (blockIdx.y >= routing.total) {
            return;
        }
        tile = routing.tiles[blockIdx.y];
    }
    int source = assignment(run, tile, min(lane / 4, tile.length - 1));
    const Row &row = run.rows[source / 8];
    Matrix input = Down ? row.down[source % 8].matrix() : row.routed.matrix();
    const auto &weights = run.block().experts[tile.expert];
    ExpertMatrix projection = weights[Down ? 2 : 0];
    float scale = *projection.scale * *projection.input_scale;
    Accumulator result = multiply_fp4<Down ? 512 : 2048>(projection.matrix, first, input);
    if constexpr (!Down) {
        Accumulator up = multiply_fp4<2048>(weights[1].matrix, first, input);
        for (int index = 0; index < 4; ++index) {
            result.values[index] = gated_product(result.values[index] * scale, up.values[index] * scale);
        }
    }
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        int column = 2 * (lane % 4) + index % 2;
        if (column < tile.length) {
            int destination = assignment(run, tile, column);
            Row &target = run.rows[destination / 8];
            int rank = destination % 8;
            int channel = first + lane / 4 + (index / 2) * 8;
            if constexpr (Down) {
                target.expert_output[rank][channel] = result.values[index] * scale;
            } else {
                target.intermediate[rank][channel] = result.values[index];
            }
        }
    }
}

extern "C" __global__ void expert_up(Run run) {
    routed_projection<false>(run);
}

extern "C" __global__ void expert_down(Run run) {
    routed_projection<true>(run);
}

extern "C" __global__ void shared_up(Run run) {
    DenseTile tile;
    const BF *input = run.rows[tile.source(run.count)].input;
    const auto &weights = run.expanded[run.layer].shared;
    int offset = tile.first * (2048 / 8);
    Accumulator gate = multiply_dense<2048>(weights[0] + offset, input);
    Accumulator up = multiply_dense<2048>(weights[1] + offset, input);
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        int token = tile.destination(index);
        if (token < run.count) {
            run.rows[token].intermediate[8][tile.channel(index)] =
                gated_product(gate.values[index], up.values[index]);
        }
    }
}

extern "C" __global__ void shared_down(Run run) {
    DenseTile tile;
    const BF *input = run.rows[tile.source(run.count)].intermediate[8];
    const uint4 *weights = run.expanded[run.layer].shared[2];
    Accumulator result = multiply_dense<512>(weights + tile.first * (512 / 8), input);
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        int token = tile.destination(index);
        if (token < run.count) {
            run.rows[token].expert_output[8][tile.channel(index)] = result.values[index];
        }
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
