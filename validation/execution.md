# Trace a request through Blink

One Rust process owns the model and one active conversation on the
first graphics processing unit (GPU).
The [build](../cuda/build.sh) compiles kernels ahead of time for
`sm_120a`. [Device setup](../src/gpu.rs) checks for compute capability
12.0 and loads the binary with the CUDA driver. The specialized CUDA kernels use NVIDIA’s
[CUB reduction primitives](../cuda/runtime.cuh) and Tensor Core instructions.
The guest needs no Python or compiler.

## Follow a weight range

The [release map](../model/README.md) fixes the shard revision, headers,
tensor shapes and byte offsets. The 124,352 offsets are distinct. All
are multiples of four bytes, including the packed four-bit matrices.
The three arrays of 64-bit integers start at multiples of eight. A
16-byte load at an arbitrary tensor offset can be misaligned.

The default [loader](../src/loader.rs) makes up to 32 simultaneous
requests. The 14 text spans yield 258 requests of up to 128 MiB each.
For a full request a worker uses its 8 MiB pinned buffer 16 times.
Two successive 8 MiB reads share one 16 MiB SHA-256 check. The last
check in a span can cover fewer bytes. The entire plan takes 3,994
host-to-device copies and 2,002 checks without retries.

The worker can upload part of a hash block before checking the entire
block. The allocation remains private until every worker succeeds.
The worker records a CUDA event after the copy, releases the submission
lock and waits for its event before it overwrites the buffer. On an
event recording failure it synchronizes the stream. A retried request
starts at the original offset and must pass every check again.
[HTTP handling](../src/download.rs) allows up to three attempts on
transport and I/O failures, HTTP 408, 429 and 5xx responses. A bad
digest or Content-Range fails the load.

The [scale checks](../cuda/blink.cu) require positive, finite global
scales, common input calibration for gate and up matrices in a layer
and matching gate and up weight scales within each routed expert.
The [projection checks](../cuda/matrix.cuh) compare prepared tiles
to the original values and reject nonfinite or different entries.
Run `/blink load` for a separate readback of the complete text payload.
Serving skips this extra readback.

## Follow one prompt chunk

[Engine::forward](../src/engine.rs) submits kernels on the default
stream and synchronizes before advancing the token count. The Rust
and CUDA definitions of `Run` each require 96 bytes. The model uses a
table of 64-bit device pointers in the [layout order](../model/layout.py).
A row in [device memory](../cuda/runtime.cuh) starts on a 128-byte
boundary. The server processes up to 256, 512 or 1,024 rows per chunk.
A decode step processes one.

The 16-bit bfloat16 format (BF16) stores the residual streams,
the attention cache and most intermediate vectors. The model stores many
dense weights as microscaled eight-bit floats (MXFP8), with one exponent
per 32 values.
The prepared projections use BF16 tiles. The [matrix code](../cuda/matrix.cuh)
also reads the MXFP8 vocabulary weights directly. FP32 denotes
single-precision arithmetic.

| Stage | Inputs and outputs | State or constraint |
| --- | --- | --- |
| [Embed and mix](../cuda/residual.cuh) | A 2,048-wide embedding initializes four streams. The mixer compresses 8,192 values to 256 and returns a 2,048-wide input. | The two connections in each block have separate parameters. The final mixer feeds the vocabulary projection. |
| [Phrase lookup](../cuda/phrase.cuh) | In zero-based layer 1, 16 lookups of 128 values supply a 2,048-wide vector. | The model hashes pairs and triples of token IDs into 128 resident shards. The filter retains nine prior positions. |
| [Recurrence](../cuda/recurrent.cuh) | In 30 blocks, 32 heads each maintain a 128 by 128 FP32 matrix. | The convolution retains three 8,192-wide BF16 inputs per block. State advances in token order. |
| [Attention](../cuda/attention.cuh) | Every fourth block uses 16 query heads and two key and value heads of width 256. Each query has a separate gate. | For each complete group of four, the pooled 128-wide index key replaces the first raw index key. A query reads at most 512 groups plus three tail tokens. |
| [Experts](../cuda/experts.cuh) | Eight of 256 routed experts and one shared expert use 512 intermediate values each. | NVIDIA four-bit floating point (NVFP4) inputs and weights use two values per byte and one eight-bit scale per 16 values. Routed products accumulate in FP32. A tile groups up to eight assignments to the same expert. The shared path takes BF16 inputs. |
| [Select](../cuda/residual.cuh) | The final projection yields 248,320 scores rounded to BF16 and stored as FP32. | The GPU returns the winning token ID. A nonfinite score produces an invalid ID that the host rejects. |

## Budget device memory

The table gives allocation sizes in bytes for `serve`. Let `C` be the
configured total token capacity and `B` the maximum chunk size.
`workspace_sizes` obtains the sizes of the compiled CUDA structures.
The attention layers share the same score workspace. The full vocabulary
buffer holds one row during serving. The separate `score` command can
enlarge it to one row per prompt position in a chunk.

| Allocation | Bytes |
| --- | ---: |
| Original text weights | 33,421,621,788 |
| Device pointers | 994,816 |
| Projection tiles across 40 layers | 3,303,014,400 |
| History, including routing scratch | 65,601,156 |
| Attention keys, values and index for ten layers | 23,040 × C |
| Token history | 4 × C |
| Sparse selection scores | B × C |
| Working rows | 241,792 × B |
| Predictions | 4 × B |
| Vocabulary scores | 993,280 |

With 1,024 positions per chunk, the sum is 37.43 GiB at 131,072 tokens,
40.37 GiB at 262,144, 46.25 GiB at 524,288 and 58.00 GiB at 1,048,576.
These calculations exclude driver overhead, allocator rounding and
temporary allocations. Compare them with `used_bytes` in the server log.
The 256 MiB pool of pinned host buffers is separate.

## Finish or cancel a turn

The [server](../src/server.rs) allows one generation at a time.
It checks the request before starting the stream. The
[session](../src/chat.rs) takes the previous prefix out of circulation
before generation. It reuses an exact extension with the same session
key. Otherwise it clears the history and resets the count. Attention
reads only positions written for the current history. A stopped turn
can save its prefix after the terminal marker enters the queue.

The queue holds 16 events. A send waits at most 15 seconds for space.
The server checks for cancellation between chunks and decode steps.
A device error withdraws readiness. A malformed model response ends
the affected stream. The [client](../client/sandbox.py) checks both
the terminal event and the relay exit before accepting a result.

Use the [prediction tests](README.md), [chunk tests](prefill.md)
and [protocol checks](protocol.md) to verify changes to these paths.
