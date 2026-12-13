#pragma once

#include <cuda_bf16.h>

using Byte = unsigned char;
using BF = __nv_bfloat16;

struct Matrix {
    const Byte *data;
    const Byte *scales;
};

struct ExpertMatrix {
    Matrix matrix;
    const float *scale;
    const float *input_scale;
};

struct Mixer {
    const float *norm;
    const BF *down;
    const BF *up;
};

struct Connection {
    Mixer mixer;
    const BF *inject;
};

struct Phrase {
    const BF *key;
    const BF *value;
    const float *key_norm;
    const float *query_norm;
    const float *conv_norm;
    const BF *conv;
    const long long *multipliers;
    const long long *offsets;
    const long long *sizes;
    const float *scale;
    Matrix shards[128];
};

struct Attention {
    Matrix projections[5];
    const BF *parameters[4];
};

struct Layer {
    Connection attention_input;
    Connection expert_input;
    Attention attention;
    const BF *router;
    const BF *shared_gate;
    Matrix shared[3];
    ExpertMatrix experts[256][3];

    __device__ const Connection &connection(int stage) const {
        return stage == 0 ? attention_input : expert_input;
    }
};

struct Model {
    const BF *embedding;
    Mixer output;
    Matrix head;
    Phrase phrase;
    Layer layers[40];
};

static_assert(sizeof(Model) == 124352 * sizeof(void *));
