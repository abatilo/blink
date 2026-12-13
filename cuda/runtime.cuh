#pragma once
#include "weights.cuh"
#include <math_constants.h>
#include <cub/block/block_reduce.cuh>

template<int Columns>
struct alignas(16) Activations {
    Byte data[Columns / 2];
    Byte scales[Columns / 16];

    __device__ Matrix matrix() const { return {data, scales}; }
};

struct alignas(128) Row {
    BF residual[8192];
    BF normalized[8192];
    BF compressed[256];
    BF mixed[8192];
    BF input[2048];
    BF inject[4];
    BF output[2048];
    BF query[8192];
    BF extra[4096];
    BF parameters[64];
    float filtered[8192];
    BF attended[4096];
    BF router[256];
    BF shared_gate;
    int experts[8];
    float scores[8];
    BF intermediate[9][512];
    BF expert_output[9][2048];
    int selected[512];
    Activations<2048> routed;
    Activations<512> down[8];
    alignas(16) BF probabilities[16][2064];
};

struct ExpertTile {
    int expert;
    int offset;
    int length;
};

struct Routing {
    int counts[256];
    int assignments[256][1024];
    ExpertTile tiles[1024 + 224];
    int total;
};

struct History {
    float recurrent[30][32][128][128];
    BF convolution[30][3][8192];
    BF phrase[9][8192];
    Routing routing;
};

struct Cache {
    BF key[512][32];
    BF value[512][32];
    BF index[32][128];
};

struct ExpandedLayer {
    static constexpr int input_tiles = (12352 / 16) * (2048 / 16);
    static constexpr int output_tiles = (2048 / 16) * (4096 / 16);
    static constexpr int shared_tiles = (512 / 16) * (2048 / 16);
    uint4 input[input_tiles * 32];
    uint4 output[output_tiles * 32];
    uint4 shared[3][shared_tiles * 32];
};

struct Run {
    const Model *model;
    Row *rows;
    History *history;
    Cache *cache;
    const int *tokens;
    float *logits;
    float *importance;
    int start;
    int count;
    int capacity;
    int layer;
    int stage;
    int outputs;
    int *predictions;
    const ExpandedLayer *expanded;

    __device__ const Layer &block() const { return model->layers[layer]; }
    __device__ int recurrent() const { return layer - layer / 4; }
    __device__ Cache &at(int position) const {
        return cache[((layer / 4) * capacity + position) / 32];
    }
    __device__ BF *index_key(int position) const {
        return at(position).index[position % 32];
    }
    __device__ const Connection &connection() const {
        return stage == 0 ? block().attention_input : block().expert_input;
    }
    __device__ const Mixer &mixer() const {
        return stage == 2 ? model->output : connection().mixer;
    }
};

static_assert(sizeof(Run) == 96);
extern "C" __global__ void workspace_sizes(unsigned long long *sizes) {
    sizes[0] = sizeof(Row);
    sizes[1] = sizeof(History);
    sizes[2] = sizeof(Cache) / 32;
    sizes[3] = sizeof(ExpandedLayer);
}

__device__ float rounded(float value) {
    return __bfloat162float(__float2bfloat16(value));
}

__device__ float sigmoid(float value) {
    return 1.0f / (1.0f + expf(-value));
}

__device__ float silu(float value) {
    return value / (1.0f + expf(-value));
}

__device__ float sum_warp(float value) {
    #pragma unroll
    for (int step = 16; step; step /= 2) {
        value += __shfl_xor_sync(0xffffffff, value, step);
    }
    return value;
}

template<int Threads>
__device__ float sum_block(float value) {
    using Reduce = cub::BlockReduce<float, Threads>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float sum;
    float total = Reduce(storage).Sum(value);
    if (threadIdx.x == 0) {
        sum = total;
    }
    __syncthreads();
    float result = sum;
    __syncthreads();
    return result;
}

template<int Width>
__device__ float squared_norm(const BF *input) {
    static_assert(Width == 128 || Width == 256 || Width == 2048);
    constexpr int warps = Width < 512 ? Width / 128 : 4;
    __shared__ float totals[warps];
    int thread = threadIdx.x;
    if (thread < warps * 32) {
        float value = 0;
        #pragma unroll
        for (int base = 0; base < Width; base += 512) {
            #pragma unroll
            for (int index = 0; index < 4; ++index) {
                float element = float(input[base + thread * 4 + index]);
                value += element * element;
            }
        }
        float total = sum_warp(value);
        if (thread % 32 == 0) {
            totals[thread / 32] = total;
        }
    }
    __syncthreads();
    float sum = totals[0];
    if constexpr (warps == 2) {
        sum += totals[1];
    }
    if constexpr (warps == 4) {
        sum = (sum + totals[2]) + (totals[1] + totals[3]);
    }
    __syncthreads();
    return sum;
}

template<int Width>
__device__ float rms_inverse(const BF *input) {
    return rsqrtf(squared_norm<Width>(input) / Width + 1e-6f);
}

__device__ float dot_bf(const BF *weights, const BF *input, int columns) {
    float value = 0;
    for (int index = threadIdx.x % 32; index < columns; index += 32) {
        value = fmaf(float(weights[index]), float(input[index]), value);
    }
    return sum_warp(value);
}

__device__ float dot_mx(Matrix weights, int row, int columns, const BF *input) {
    const Byte *data = weights.data + row * columns;
    const Byte *scales = weights.scales + row * (columns / 32);
    float value = 0;
    for (int index = threadIdx.x % 32; index < columns; index += 32) {
        float weight = decode_fp8(data[index]) * decode_scale(scales[index / 32]);
        value = fmaf(weight, float(input[index]), value);
    }
    return sum_warp(value);
}

__device__ float fp4_at(Matrix weights, int index) {
    Byte code = weights.data[index / 2];
    code = (index & 1) ? code >> 4 : code & 15;
    return decode_fp4(code) * decode_fp8(weights.scales[index / 16]);
}

__device__ int warp_row() {
    return (blockIdx.x * blockDim.x + threadIdx.x) / 32;
}

__device__ bool leader() {
    return threadIdx.x % 32 == 0;
}
