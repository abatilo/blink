#pragma once
#include "runtime.cuh"

__device__ unsigned word(const Byte *data) {
    return *reinterpret_cast<const unsigned *>(data);
}

struct Accumulator {
    float values[4];

    template<int Partitions>
    __device__ void merge(Accumulator partial) {
        if constexpr (Partitions == 1) {
            *this = partial;
        } else {
            #pragma unroll
            for (int index = 0; index < 4; ++index) {
                values[index] += partial.values[index];
            }
        }
    }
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

struct Projection {
    Matrix matrix;
    int first;
};

__device__ Projection input_projection(const Model *model, int layer, int first) {
    const auto &matrices = model->layers[layer].attention.projections;
    if (first < 8192) {
        return {matrices[0], first};
    }
    if (layer % 4 == 3) {
        if (first < 9216) {
            return {matrices[1 + (first - 8192) / 512], first % 512};
        }
        return {matrices[3], first - 9216};
    }
    if (first < 12288) {
        return {matrices[1], first - 8192};
    }
    return {matrices[2 + (first - 12288) / 32], first % 32};
}

template<int Columns>
__device__ uint4 expand_fragment(Matrix matrix, int first, int column) {
    int lane = threadIdx.x % 32;
    int row = first + lane / 4;
    int offset = column + (lane % 4) * 2;
    const Byte *data = matrix.data + row * Columns + offset;
    int group = (row * Columns + column) / 32;
    float lower = decode_scale(matrix.scales[group]);
    float upper = decode_scale(matrix.scales[group + 8 * Columns / 32]);
    return make_uint4(scaled_pair(data, lower), scaled_pair(data + 8 * Columns, upper),
                      scaled_pair(data + 8, lower), scaled_pair(data + 8 * Columns + 8, upper));
}

template<int Columns, int Rows>
__device__ uint4 fragment_at(const BF *weights, int column);

extern "C" __global__ void prepare_projections(const Model *model, ExpandedLayer *layers) {
    int layer = blockIdx.y;
    int tile = warp_row();
    int lane = threadIdx.x % 32;
    if (tile < ExpandedLayer::input_tiles) {
        int first = tile / 128 * 16;
        if (layer % 4 == 3 && first >= 9856) {
            return;
        }
        Projection projection = input_projection(model, layer, first);
        layers[layer].input[tile * 32 + lane] =
            expand_fragment<2048>(projection.matrix, projection.first, tile % 128 * 16);
        return;
    }
    tile -= ExpandedLayer::input_tiles;
    if (tile < ExpandedLayer::output_tiles) {
        Matrix matrix = model->layers[layer].attention.projections[4];
        layers[layer].output[tile * 32 + lane] =
            expand_fragment<4096>(matrix, tile / 256 * 16, tile % 256 * 16);
        return;
    }
    tile -= ExpandedLayer::output_tiles;
    if (tile >= 3 * ExpandedLayer::shared_tiles) {
        tile -= 3 * ExpandedLayer::shared_tiles;
        int stage = tile / ExpandedLayer::mixer_tiles;
        tile %= ExpandedLayer::mixer_tiles;
        const Connection &connection = model->layers[layer].connection(stage);
        int first = tile / 512 * 16;
        int column = tile % 512 * 16;
        layers[layer].mixer[stage][tile * 32 + lane] = first == 256
            ? fragment_at<8192, 4>(connection.inject, column)
            : fragment_at<8192, 16>(connection.mixer.down + first * 8192, column);
        return;
    }
    int projection = tile / ExpandedLayer::shared_tiles;
    tile %= ExpandedLayer::shared_tiles;
    Matrix matrix = model->layers[layer].shared[projection];
    layers[layer].shared[projection][tile * 32 + lane] = projection == 2
        ? expand_fragment<512>(matrix, tile / 32 * 16, tile % 32 * 16)
        : expand_fragment<2048>(matrix, tile / 128 * 16, tile % 128 * 16);
}

extern "C" __global__ void verify_projections(const Model *model, const ExpandedLayer *layers, int *invalid) {
    int layer = blockIdx.y;
    int row = blockIdx.x;
    Projection source = {};
    const BF *original = nullptr;
    const uint4 *tiles;
    int columns;
    if (row < 12352) {
        if (layer % 4 == 3 && row >= 9856) {
            return;
        }
        source = input_projection(model, layer, row);
        tiles = layers[layer].input;
        columns = 2048;
    } else if (row < 14400) {
        row -= 12352;
        source = {model->layers[layer].attention.projections[4], row};
        tiles = layers[layer].output;
        columns = 4096;
    } else if (row < 17472) {
        row -= 14400;
        int projection = min(2, row / 512);
        row -= projection * 512;
        source = {model->layers[layer].shared[projection], row};
        tiles = layers[layer].shared[projection];
        columns = projection == 2 ? 512 : 2048;
    } else {
        row -= 17472;
        int stage = row / 272;
        row %= 272;
        const Connection &connection = model->layers[layer].connection(stage);
        columns = 8192;
        original = row < 256 ? connection.mixer.down + row * columns
                             : connection.inject + (row % 4) * columns;
        tiles = layers[layer].mixer[stage];
    }
    const BF *expanded = reinterpret_cast<const BF *>(tiles);
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        float value;
        if (original) {
            value = float(original[column]);
        } else {
            int index = source.first * columns + column;
            value = decode_fp8(source.matrix.data[index]) * decode_scale(source.matrix.scales[index / 32]);
        }
        int tile = (row / 16) * (columns / 16) + column / 16;
        int lane = (row % 8) * 4 + (column % 8) / 2;
        int element = ((row % 16) / 8) * 2 + ((column % 16) / 8) * 4 + column % 2;
        float actual = float(expanded[tile * 256 + lane * 8 + element]);
        if (!isfinite(value) || actual != value) {
            atomicMax(invalid, layer + 1);
            return;
        }
    }
}

template<int Columns, int Rows>
__device__ uint4 fragment_at(const BF *weights, int column) {
    int lane = threadIdx.x % 32;
    int offset = column + (lane % 4) * 2;
    const BF *lower = weights + (lane / 4 % Rows) * Columns + offset;
    const BF *upper = weights + ((lane / 4 + 8) % Rows) * Columns + offset;
    return make_uint4(pair_word(lower), pair_word(upper), pair_word(lower + 8), pair_word(upper + 8));
}

template<int Columns, int Rows>
__device__ uint4 fragment_at(const uint4 *weights, int column) {
    return weights[2 * column + threadIdx.x % 32];
}

template<int Columns, int Rows>
__device__ uint4 fragment_at(const Projection *projection, int column) {
    static_assert(Rows == 16);
    return expand_fragment<Columns>(projection->matrix, projection->first, column);
}

__device__ void accumulate(Accumulator &product, uint4 fragment, const BF *input) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(product.values[0]), "+f"(product.values[1]), "+f"(product.values[2]), "+f"(product.values[3])
        : "r"(fragment.x), "r"(fragment.y), "r"(fragment.z), "r"(fragment.w),
          "r"(pair_word(input)), "r"(pair_word(input + 8)));
}

template<int Columns, int Rows = 16, int Partitions = 1, int Stripe = Columns, class Weight>
__device__ Accumulator multiply_dense(const Weight *weights, const BF *input) {
    static_assert(Columns % Stripe == 0 && Stripe % 16 == 0);
    int lane = threadIdx.x % 32;
    Accumulator product = {};
    for (int partition = 0; partition < Partitions; ++partition) {
        Accumulator partial = {};
        for (int base = partition * Stripe; base < Columns; base += Stripe * Partitions) {
            #pragma unroll 8
            for (int column = base; column < base + Stripe; column += 16) {
                int offset = column + (lane % 4) * 2;
                uint4 fragment = fragment_at<Columns, Rows>(weights, column);
                accumulate(partial, fragment, input + offset);
            }
        }
        product.merge<Partitions>(partial);
    }
    return product;
}

struct DenseTile {
    int first;
    int start;
    int lane;

    __device__ DenseTile(int row, int token) : first(row), start(token), lane(threadIdx.x % 32) {}
    __device__ DenseTile() : DenseTile(warp_row() * 16, blockIdx.y * 8) {}

    __device__ int source(int count) const { return min(start + lane / 4, count - 1); }
    __device__ int destination(int index) const { return start + 2 * (lane % 4) + index % 2; }
    __device__ int channel(int index) const { return first + lane / 4 + (index / 2) * 8; }
};

template<int Columns>
__device__ void project(Run run) {
    DenseTile tile;
    int token = tile.source(run.count);
    const auto &weights = run.expanded[run.layer];
    const BF *input = Columns == 2048 ? run.rows[token].input : run.rows[token].attended;
    const uint4 *tiles = Columns == 2048 ? weights.input : weights.output;
    Accumulator result = multiply_dense<Columns>(tiles + tile.first * (Columns / 8), input);
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        int destination = tile.destination(index);
        if (destination < run.count) {
            int channel = tile.channel(index);
            Row &row = run.rows[destination];
            if constexpr (Columns == 4096) {
                row.output[channel] = result.values[index];
            } else if (channel < 8192) {
                row.query[channel] = result.values[index];
            } else if (channel < 12288) {
                row.extra[channel - 8192] = result.values[index];
            } else {
                row.parameters[channel - 12288] = result.values[index];
            }
        }
    }
}

extern "C" __global__ void project_input(Run run) {
    project<2048>(run);
}

extern "C" __global__ void project_output(Run run) {
    project<4096>(run);
}

extern "C" __global__ void check_mx(const Byte *weights, const BF *input, float *values) {
    int lane = threadIdx.x;
    Matrix matrix = {weights, weights + 16 * 128};
    __shared__ uint4 fragments[8 * 32];
    for (int tile = 0; tile < 8; ++tile) {
        fragments[tile * 32 + lane] = expand_fragment<128>(matrix, 0, tile * 16);
    }
    __shared__ BF rows[16 * 128];
    for (int index = lane; index < 16 * 128; index += 32) {
        rows[index] = decode_fp8(weights[index]) * decode_scale(matrix.scales[index / 32]);
    }
    __syncwarp();
    const BF *vector = input + (lane / 4) * 128;
    Accumulator result = multiply_dense<128>(fragments, vector);
    Accumulator dense = multiply_dense<128>(rows, vector);
    Accumulator injection = multiply_dense<128, 4>(rows, vector);
    Accumulator gate = multiply_dense<128, 1>(rows, vector);
    for (int index = 0; index < 4; ++index) {
        int row = lane / 4 + (index / 2) * 8;
        float expected = result.values[index];
        if (dense.values[index] != expected ||
            (row < 4 && injection.values[index] != expected) ||
            (row == 0 && gate.values[index] != expected)) {
            result.values[index] = CUDART_NAN_F;
        }
    }
    store_check(result, values);
}
