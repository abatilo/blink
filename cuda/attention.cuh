#pragma once
#include "runtime.cuh"
#include <cub/block/block_scan.cuh>

extern "C" __global__ void attention_project(Run run) {
    Row &row = run.rows[blockIdx.y];
    int output = warp_row();
    int projection = 0;
    BF *destination = row.query;
    if (output >= 8192) {
        output -= 8192;
        if (output < 1024) {
            projection = 1 + output / 512;
            destination = row.extra + (output / 512) * 512;
            output %= 512;
        } else {
            projection = 3;
            destination = row.extra + 1024;
            output -= 1024;
        }
    }
    float result = dot_mx(run.block().attention.projections[projection], output, 2048, row.input);
    if (leader()) {
        destination[output] = result;
    }
}

template<int Width>
__device__ BF rotary(float value, const BF *norm, int position) {
    int column = threadIdx.x;
    float inverse = rsqrtf(sum_block<Width>(value * value) / Width + 1e-6f);
    float normalized = rounded(value * inverse * (1 + float(norm[column])));
    __shared__ float first[64];
    if (column < 64) {
        first[column] = normalized;
    }
    __syncthreads();
    if (column >= 64) {
        return normalized;
    }
    float angle = position * powf(1e7f, -float(column % 32) / 32);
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
        cache.key[column] = rotary<256>(float(row.extra[column]), attention.parameters[1], position);
        cache.value[column] = row.extra[column + 512];
        if (column < 128) {
            cache.index[column] = row.extra[column + 1536];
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
            sum += float(run.at(position - offset).index[threadIdx.x]);
        }
        run.at(position - 3).index[threadIdx.x] = rotary<128>(rounded(sum * 0.25f), attention.parameters[3], position - 3);
    }
}

extern "C" __global__ void index_scores(Run run) {
    int group = warp_row();
    int groups = (run.start + blockIdx.y + 1) / 4;
    if (groups <= 512 || group >= groups) {
        return;
    }
    const BF *key = run.at(group * 4).index;
    float score = 0;
    for (int head = 0; head < 4; ++head) {
        const BF *query = run.rows[blockIdx.y].extra + 1024 + head * 128;
        score += fmaxf(0, dot_bf(key, query, 128));
    }
    if (leader()) {
        run.importance[blockIdx.y * (run.capacity / 4) + group] = score * rsqrtf(128.0f);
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

extern "C" __global__ void attention(Run run) {
    int head = blockIdx.x;
    Row &row = run.rows[blockIdx.y];
    int tokens = run.start + blockIdx.y + 1;
    int length = min(tokens / 4, 512) * 4 + tokens % 4;
    int start = (head / 8) * 256;
    BF *query = row.query + head * 512;
    __shared__ float scores[2052];
    float maximum = -CUDART_INF_F;
    for (int index = threadIdx.x / 32; index < length; index += 8) {
        const auto &entry = run.at(token_position(row, tokens, index));
        float score = dot_bf(entry.key + start, query, 256) * 0.0625f;
        if (leader()) {
            scores[index] = score;
        }
        maximum = fmaxf(score, maximum);
    }
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage storage;
    __shared__ float peak;
    float best = Reduce(storage).Reduce(maximum, cuda::maximum<float>());
    if (threadIdx.x == 0) {
        peak = best;
    }
    __syncthreads();
    float total = 0;
    for (int index = threadIdx.x; index < length; index += 256) {
        scores[index] = __expf(scores[index] - peak);
        total += scores[index];
    }
    float inverse = 1.0f / sum_block<256>(total);
    float value = 0;
    for (int index = 0; index < length; ++index) {
        const auto &entry = run.at(token_position(row, tokens, index));
        value += float(entry.value[start + threadIdx.x]) * rounded(scores[index] * inverse);
    }
    float gate = rounded(sigmoid(float(query[threadIdx.x + 256])));
    row.attended[head * 256 + threadIdx.x] = rounded(value) * gate;
}
