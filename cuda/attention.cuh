#pragma once
#include "matrix.cuh"
#include <cub/block/block_scan.cuh>

template<int Width>
__device__ BF rotary(float value, const BF *norm, int position) {
    int column = threadIdx.x;
    __shared__ BF input[Width];
    input[column] = value;
    __syncthreads();
    float inverse = rms_inverse<Width>(input);
    float normalized = rounded(value * inverse * (1 + float(norm[column])));
    __shared__ float first[64];
    if (column < 64) {
        first[column] = normalized;
    }
    __syncthreads();
    if (column >= 64) {
        return normalized;
    }
    float frequency = 1.0f / powf(1e7f, float(column % 32) / 32);
    float angle = position * frequency;
    float other = column < 32 ? -first[column + 32] : first[column - 32];
    return rounded(normalized * rounded(cosf(angle))) + rounded(other * rounded(sinf(angle)));
}

extern "C" __global__ void attention_cache(Run run) {
    Row &row = run.rows[blockIdx.y];
    int head = blockIdx.x;
    int position = run.start + blockIdx.y;
    const auto &attention = run.block().attention;
    if (head < 16) {
        int column = head * 512 + threadIdx.x;
        row.query[column] = rotary<256>(float(row.query[column]), attention.parameters[0], position);
    } else {
        int column = (head - 16) * 256 + threadIdx.x;
        Cache &cache = run.at(position);
        cache.key[column][position % 32] = rotary<256>(float(row.extra[column]), attention.parameters[1], position);
        cache.value[column][position % 32] = row.extra[column + 512];
        if (column < 128) {
            cache.index[position % 32][column] = row.extra[column + 1536];
        }
    }
}

extern "C" __global__ void index_keys(Run run) {
    int position = run.start + blockIdx.y;
    const auto &attention = run.block().attention;
    if (blockIdx.x < 4) {
        BF *query = run.rows[blockIdx.y].extra + 1024 + blockIdx.x * 128;
        query[threadIdx.x] = rotary<128>(float(query[threadIdx.x]), attention.parameters[2], position);
    } else if (position % 4 == 3) {
        float sum = 0;
        for (int offset = 0; offset < 4; ++offset) {
            sum += float(run.index_key(position - offset)[threadIdx.x]);
        }
        run.index_key(position - 3)[threadIdx.x] = rotary<128>(rounded(sum * 0.25f), attention.parameters[3], position - 3);
    }
}

extern "C" __global__ void index_scores(Run run) {
    int first = blockIdx.x * 64;
    int start = blockIdx.y * 16;
    int available = (run.start + min(start + 16, run.count)) / 4;
    if (first >= available || available <= 512) {
        return;
    }
    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;
    __shared__ float keys[32][65];
    __shared__ float queries[16][4][32];
    float dots[2][2][4] = {};
    for (int base = 0; base < 128; base += 32) {
        for (int offset = warp; offset < 64; offset += 8) {
            int group = min(first + offset, available - 1);
            int token = min(start + offset / 4, run.count - 1);
            keys[lane][offset] = float(run.index_key(group * 4)[base + lane]);
            const BF *query = run.rows[token].extra + 1024 + (offset % 4) * 128;
            queries[offset / 4][offset % 4][lane] = float(query[base + lane]);
        }
        __syncthreads();
        #pragma unroll 8
        for (int column = 0; column < 32; ++column) {
            #pragma unroll
            for (int row = 0; row < 2; ++row) {
                #pragma unroll
                for (int head = 0; head < 4; ++head) {
                    float query = queries[warp + row * 8][head][column];
                    #pragma unroll
                    for (int side = 0; side < 2; ++side) {
                        float key = keys[column][lane + side * 32];
                        dots[row][side][head] = fmaf(query, key, dots[row][side][head]);
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int row = 0; row < 2; ++row) {
        int token = start + warp + row * 8;
        int groups = (run.start + token + 1) / 4;
        #pragma unroll
        for (int side = 0; side < 2; ++side) {
            int group = first + lane + side * 32;
            if (token < run.count && groups > 512 && group < groups) {
                float score = 0;
                for (int head = 0; head < 4; ++head) {
                    score += fmaxf(0, dots[row][side][head]);
                }
                run.importance[token * (run.capacity / 4) + group] = score * rsqrtf(128.0f);
            }
        }
    }
}

extern "C" __global__ void select_groups(Run run) {
    int groups = (run.start + blockIdx.y + 1) / 4;
    if (groups <= 512) {
        return;
    }
    const float *scores = run.importance + blockIdx.y * (run.capacity / 4);
    int *selected = run.rows[blockIdx.y].selected;
    __shared__ unsigned histogram[256];
    __shared__ unsigned threshold;
    __shared__ unsigned needed;
    if (threadIdx.x == 0) {
        threshold = 0;
        needed = 512;
    }
    __syncthreads();
    unsigned mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        histogram[threadIdx.x] = 0;
        __syncthreads();
        for (int index = threadIdx.x; index < groups; index += 256) {
            unsigned key = __float_as_uint(scores[index]);
            if ((key & mask) == threshold) {
                atomicAdd(&histogram[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int bucket = 255; bucket >= 0; --bucket) {
                if (histogram[bucket] >= needed) {
                    threshold |= unsigned(bucket) << shift;
                    break;
                }
                needed -= histogram[bucket];
            }
        }
        mask |= 255u << shift;
        __syncthreads();
    }
    using Scan = cub::BlockScan<int, 256>;
    __shared__ typename Scan::TempStorage storage;
    int written = 0;
    int ties = 0;
    for (int base = 0; base < groups; base += 256) {
        int index = base + threadIdx.x;
        unsigned key = index < groups ? __float_as_uint(scores[index]) : 0;
        bool tie = index < groups && key == threshold;
        int before, total;
        Scan(storage).ExclusiveSum(int(tie), before, total);
        __syncthreads();
        bool keep = index < groups && (key > threshold || (tie && ties + before < int(needed)));
        ties += total;
        Scan(storage).ExclusiveSum(int(keep), before, total);
        __syncthreads();
        if (keep) {
            selected[written + before] = index;
        }
        written += total;
    }
}

__device__ int token_position(const Row &row, int tokens, int index) {
    if (tokens / 4 <= 512) {
        return index;
    }
    if (index < 2048) {
        return row.selected[index / 4] * 4 + index % 4;
    }
    return (tokens / 4) * 4 + index - 2048;
}

__device__ int attention_length(int tokens) {
    return min(tokens / 4, 512) * 4 + tokens % 4;
}

// The dense reference reduces an eight-key tile first. Keep its position independent of future tokens.
constexpr int attention_padding = 8;
static_assert((2051 + attention_padding + 15) / 16 * 16 <= 2064);

__device__ void attention_probabilities(Row &row, int head, int length, float *scores, float maximum) {
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float peak;
    float best = Reduce(storage).Reduce(maximum, cuda::maximum<float>());
    if (threadIdx.x == 0) {
        peak = best;
    }
    __syncthreads();
    for (int index = threadIdx.x; index < length; index += 256) {
        scores[index] = expf(scores[index] - peak);
    }
    __syncthreads();
    __shared__ float total;
    if (threadIdx.x < 32) {
        float sum = 0;
        for (int index = threadIdx.x; index < length; index += 32) {
            sum += scores[index];
        }
        float denominator = sum_warp(sum);
        if (threadIdx.x == 0) {
            total = denominator;
        }
    }
    __syncthreads();
    int padded = (length + attention_padding + 15) / 16 * 16;
    for (int slot = threadIdx.x; slot < padded; slot += 256) {
        int index = slot - attention_padding;
        row.probabilities[head][slot] = index >= 0 && index < length ? scores[index] / total : 0.0f;
    }
}

template<int Heads>
__device__ void score_heads(Run run) {
    int first = blockIdx.x * Heads;
    Row &row = run.rows[blockIdx.y];
    int tokens = run.start + blockIdx.y + 1;
    int length = attention_length(tokens);
    int base = (first / 8) * 256;
    __shared__ float products[Heads][2052];
    float maxima[Heads];
    __shared__ float queries[Heads][256];
    for (int group = 0; group < Heads; ++group) {
        maxima[group] = -CUDART_INF_F;
        queries[group][threadIdx.x] = float(row.query[(first + group) * 512 + threadIdx.x]);
    }
    __syncthreads();
    for (int index = threadIdx.x; index < length; index += 256) {
        int position = token_position(row, tokens, index);
        const Cache &entry = run.at(position);
        float dots[Heads] = {};
        #pragma unroll 8
        for (int column = 0; column < 256; ++column) {
            float key = float(entry.key[base + column][position % 32]);
            #pragma unroll
            for (int group = 0; group < Heads; ++group) {
                dots[group] += key * queries[group][column];
            }
        }
        for (int group = 0; group < Heads; ++group) {
            float score = dots[group] * 0.0625f;
            products[group][index] = score;
            maxima[group] = fmaxf(score, maxima[group]);
        }
    }
    for (int group = 0; group < Heads; ++group) {
        attention_probabilities(row, first + group, length, products[group], maxima[group]);
        __syncthreads();
    }
}

extern "C" __global__ void attention_scores(Run run) {
    score_heads<1>(run);
}

extern "C" __global__ void attention_prompt(Run run) {
    score_heads<4>(run);
}

__device__ uint2 value_pairs(Run run, const Row &row, int tokens, int index, int channel) {
    int length = attention_length(tokens);
    if (index < 0 || index >= length) {
        return make_uint2(0, 0);
    }
    int position = token_position(row, tokens, index);
    const auto &values = run.at(position).value;
    const BF *lower = values[channel] + position % 32;
    const BF *upper = values[channel + 8] + position % 32;
    if (index + 1 == length) {
        return make_uint2(__bfloat16_as_ushort(*lower), __bfloat16_as_ushort(*upper));
    }
    return make_uint2(pair_word(lower), pair_word(upper));
}

extern "C" __global__ void attention_values(Run run) {
    Row &row = run.rows[blockIdx.y];
    int tokens = run.start + blockIdx.y + 1;
    int length = attention_length(tokens);
    int lane = threadIdx.x % 32;
    int first = (threadIdx.x / 32) * 16;
    int base = blockIdx.x * 256;
    int head = blockIdx.x * 8;
    const BF *probabilities = row.probabilities[head + lane / 4];
    int channel = base + first + lane / 4;
    Accumulator result = {};
    for (int column = 0; column < length + attention_padding; column += 16) {
        int slot = column + 2 * (lane % 4);
        int index = slot - attention_padding;
        uint2 lower = value_pairs(run, row, tokens, index, channel);
        uint2 upper = value_pairs(run, row, tokens, index + 8, channel);
        uint4 fragment = make_uint4(lower.x, lower.y, upper.x, upper.y);
        accumulate(result, fragment, probabilities + slot);
    }
    #pragma unroll
    for (int index = 0; index < 4; ++index) {
        int target = head + (lane % 4) * 2 + index % 2;
        int output = first + lane / 4 + (index / 2) * 8;
        float gate = rounded(sigmoid(float(row.query[target * 512 + 256 + output])));
        row.attended[target * 256 + output] = rounded(result.values[index]) * gate;
    }
}
