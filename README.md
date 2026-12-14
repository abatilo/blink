# Blink

Blink is an experiment in reducing the time from a fresh GPU sandbox request
to the first useful response from Qwen4-35B-A3B. The target is a single
RTX PRO 6000 Blackwell GPU, with a Rust server and CUDA kernels.

Blink serves streaming text and function calls on loopback. It uses the
[pinned NVFP4 checkpoint](model/README.md) and the model's MXFP8 and BF16
tensors. Blink is experimental. In the [task evaluation](quality/results.md),
Blink passed 150 of 164 HumanEval tasks, 188 of 256 additional Python
tasks and all 200 synthetic tool tasks.
The coding results leave open a loss of more than two percentage points
relative to the official FP8 checkpoint. The [prediction test](validation)
checks the engine against the same NVFP4 weights.

On [two new 5,000-token histories](validation/sparse.md), Blink agreed
with PyTorch at all 10,000 positions when both used the same attention
arithmetic. The default masked calculation agreed at 8,676 positions
and missed the 99.9% target.

## Cold starts on one RTX PRO 6000

Direct loading from Hugging Face was faster in 53 of 60 pairs of
fresh sandboxes. All 120 attempts passed. The client measured from
the request for a new sandbox, including scheduling and image pull.

| Useful event | File median | Direct median | Reduction | File 90th | Direct 90th |
| --- | ---: | ---: | ---: | ---: | ---: |
| First visible text | 60.53 s | 32.11 s | 46.9% | 110.61 s | 67.63 s |
| Validated tool call | 69.28 s | 32.78 s | 52.7% | 84.14 s | 68.89 s |

The [paired results](validation/startup.md) include all trials,
confidence intervals and the cost of each stage. The median gains
held in both launch orders. The text result at the 90th percentile
remains uncertain. Physical placement and upstream cache state were
outside our control.

Blink loads 33.42 GB of text weights into GPU memory through pinned
host buffers. The default path skips the temporary file. The
benchmark image has 15.27 MiB of compressed layers and contains no
model weights.

## Check a published build

```sh
docker run --rm --platform linux/amd64 --read-only --network none ghcr.io/abatilo/blink:latest --version
```

Each push to `main` builds and tests one Linux x86-64 image. A successful
build publishes it to GitHub Container Registry under the full Git commit
SHA and `latest`. For a repeatable run, use the image digest in the
[workflow summary](https://github.com/abatilo/blink/actions/workflows/image.yml).

## Measure a fresh sandbox

The [Python client](client/probe.py) uses the OpenAI SDK and CoreWeave
Sandbox SDK. Each command creates one billable RTX PRO 6000 sandbox. The
client requests eight CPU cores and 20 GiB of host memory. It starts the
clock immediately before requesting the sandbox. The default trial
deadline is 180 seconds and the sandbox lifetime is 15 minutes.

1. Install [uv](https://docs.astral.sh/uv/).
2. Configure `CWSANDBOX_API_KEY` on the controller using your approved credential provider.
3. Set `DIGEST` to the `sha256:…` value from a successful workflow run.
4. Run one of the following commands from the repository root.

```sh
uv run --locked --project client client/probe.py "$DIGEST" text
uv run --locked --project client client/probe.py "$DIGEST" tool
uv run --locked --project client client/probe.py "$DIGEST" tool-error
```

The text trial checks a seven-digit answer to a 128-token prompt. The tool
trial validates the function name, file path and terminal event. It returns
a synthetic file and checks the answer and prefix reuse. The `tool-error`
trial returns a read error and checks the exact error code in the answer.
The client requires the `[DONE]` event and a successful relay exit, even
if it already received the usage report.

Each command prints the sandbox ID and terminal status on standard
error. A successful trial prints timings and token counts as JSON on
standard output. The follow-up timer starts when the client submits the
tool result. Add `--file` to stage weights in an unlinked temporary file.
Use `--sync-file` to wait for the filesystem to flush the file before reading it.
Use `--uncached-file` on Linux to request direct disk I/O with `O_DIRECT`
and flush the file before reading. This mode fails if the filesystem
rejects direct I/O. It uses aligned blocks in the temporary file and
excludes padding from the hashes and GPU copies. All three file modes
need at least 34 GB of temporary space. The reported transfer time
includes staging, any requested flush and the upload. Direct disk I/O
was the fastest file path in the [loader comparison](model/storage.md).

The [streaming checks](validation/protocol.md) give measured timings and
show how the server handled cancellation, reordered tool results and
a prompt that the model refused.

The client sends only the request body through authenticated process
execution. The OpenAI SDK uses an in-process HTTP transport. It connects
to the relay without exposing a port or sending credentials to the guest.
Closing an unfinished stream sends a second line containing `cancel`
to the relay. The server checks for disconnects between prompt chunks
and generated tokens.

If cleanup fails, set `SANDBOX_ID` to the recorded ID for that trial.
From the `client` directory, run the same stop and verification routine
before starting another trial.

```sh
uv run --locked python -c 'import sys
from sandbox import API, Sandbox, terminate
terminate(Sandbox.from_id(sys.argv[1], base_url=API).result())' "$SANDBOX_ID"
```

## Send a prompt from your machine

Use the same controller setup and `DIGEST` as [the benchmark](#measure-a-fresh-sandbox).
Run this example in the `client` directory. Replace the question with
your own. The command starts one billable sandbox, prints the answer
as it arrives and stops the sandbox when the block exits.

```sh
uv run --locked python - "$DIGEST" "What is 2 + 2? Reply with just the digit." <<'PY'
import sys

from sandbox import connect, launch

with launch(sys.argv[1]) as (sandbox, start):
    with connect(sandbox, start + 180) as client:
        with client.chat.completions.create(
            model="blink",
            messages=[{"role": "user", "content": sys.argv[2]}],
            stream=True,
            max_completion_tokens=128,
        ) as stream:
            finish = None
            for event in stream:
                for choice in event.choices:
                    if choice.delta.content:
                        print(choice.delta.content, end="", flush=True)
                    finish = choice.finish_reason
            print()
            if finish != "stop":
                raise RuntimeError(f"Unexpected finish reason {finish!r}")
PY
```

The [tool example](client/probe.py) validates a synthetic file read
and submits the result in a second request to the same server.

## Read the timing log

The server logs timestamps in seconds since the process entered `main`.
It uses a monotonic clock. Earlier builds measured `ready` from entry to
the server loop. Keep these times separate from the client's clock.

| Field | Event in the guest |
| --- | --- |
| `listening` | The loopback socket is bound. |
| `first_byte` | A worker completes the first nonempty read of a weight response. |
| `last_byte` | A worker finishes the last range payload. This precedes the final integrity checks. |
| `uploaded_at` | All ranges passed their hashes and all upload copies completed. |
| `prepared_at` | The weight scales and expanded projections passed validation. |
| `ready` | The model finished a warmup pass and the server accepts chat requests. |
| `prompt_at` | A validated request begins generation. |
| `useful_at` | The server queued the first visible text of a completed answer or the finish event of a validated tool turn. |

A value of `None` for `useful_at` means there was no such event.
The server logs timing for a completed stream after queuing the terminal
marker. Check the returned answer or action on the client before counting
a success. For a cold start, measure from the client's sandbox request
through receipt of the useful event. This includes scheduling, image
pull, preparation and the relay. Those intervals can overlap.

The `prefill` and `total` durations start at `prompt_at`. The first
includes selection of the initial token. The second covers generation and
queueing the complete stream. All log fields ending in `bytes` are counts,
including `used_bytes`, which samples device memory usage at that stage.

## Check a context window

The [window results](validation/windows.md) cover four context limits on
one GPU. At the default 131,072 tokens, Blink passed 100 of 100 single
lookups and four of four two-file questions. At 1,048,576 tokens, it
passed 99 of 100 single lookups, with one delivery timeout. It passed
two of four two-file questions. Longer windows remain experimental.

Run a single retrieval case at 95% of the default context window.

```sh
uv run --locked --project client client/retrieval.py "$DIGEST" --seed 0 --depth 95
```

The test puts one named build among other records. It checks that an extra
token exceeds the limit. It then allows 16 tokens for the answer and fills
the rest of the window with the request. It rejects a prefix cache hit.
It prints one JSON record per trial, including the prompt hash and the
time to the first visible text after submitting the request.

Use `--project` in place of `--depth` to check a two-file lookup. The
model must read a service name from the active configuration and find
its build ID in another file. Both files have obsolete alternatives.

Omit both flags to try 5%, 25%, 50%, 75% and 95% in one sandbox. Use
`--seed` values 0 through 19 for 100 different prompts at each window.
The default window is 131,072 tokens. Set `--window` to 262144, 524288
or 1048576 for a longer experiment. The `--timeout` deadline covers
the whole sandbox, including startup. Five lookups at 1,048,576 tokens
take about 22 minutes after loading, longer than the default 1,200 seconds.

Use a 2,400-second deadline for all five depths at that window.
To run just the deepest lookup, append `--depth 95`.

```sh
uv run --locked --project client client/retrieval.py "$DIGEST" --window 1048576 --seed 0 --timeout 2400
```

## Check the GPU

Run this command on a Linux host with a compatible NVIDIA driver and
container runtime. Blink checks the device and executes a precompiled CUDA
kernel to verify NVFP4 and MXFP8 decoding against known values.

```sh
docker run --rm --gpus 1 ghcr.io/abatilo/blink:latest check
```

In a private sandbox, use `/blink standby` as the main process to run
`/blink check` through authenticated process execution. The image includes BusyBox
because the sandbox uses a shell for remote commands. No public port is needed.

## Check token predictions

Start `/blink predict` in a private GPU sandbox. It loads the verified text
weights once. Send one JSON object per line on standard input. For example,
the following prompt asks for the answer to a simple addition problem.

```json
{"ids":[248045,8678,198,24342,286,4879,369,716,310,974,13,248046,198,248045,846,198,3710,369,220,17,478,220,17,30,17308,440,1132,279,4087,13,248046,198,248045,74455,198,248068,248069],"max_tokens":10}
```

Each line of output includes the generated IDs, the highest eight initial
logits, prompt processing time and total generation time in seconds. Each
input starts a fresh sequence. Set `"chunk": 1` to process prompt tokens
individually for comparison. Append `--file` to the command to use the file
control. The default path downloads the selected ranges into pinned host
buffers and copies them to the GPU.

Run `/blink score` to compare next-token predictions on fixed histories.
Send one JSON array of token IDs per line. At position `i`, the result
contains the greedy prediction after reading input IDs through `i`.
The next step always consumes the supplied input. The model selects
tokens on the GPU and copies just the chosen IDs back to the host.

Add `"profile": true` to one prediction to record elapsed milliseconds
per CUDA kernel. Blink reports totals for the prompt and for subsequent
decode steps separately on standard error. Run again without profiling
to measure latency because CUDA timing events add overhead.

The [execution guide](validation/execution.md) traces a request through
the kernels and lists the device memory each stage needs.

The reference for layer order, normalization and cache behavior is the
[Transformers implementation](https://github.com/huggingface/transformers/blob/2f1c5dc47ad0f1e3f3456cd6925f070258a54f0b/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py).
Blink reads the low-precision weights in place. It quantizes the routed
expert inputs to NVFP4 in groups of 16 using the checkpoint's calibration.
Blink groups up to eight tokens that select the same expert. Blackwell
Tensor Cores multiply their packed values with the packed weights. The
shared experts and attention projections take BF16 inputs. Blink uses
floating-point accumulation and greedy selection.

## Serve a conversation

Start `/blink serve` inside the GPU sandbox. The HTTP server listens on
`127.0.0.1:8080` inside the sandbox. It loads the checkpoint once. Keep
the listener private because Blink does not authenticate HTTP clients.

- `GET /health` checks the process. `GET /ready` returns 200 after the
  weights load and a forward pass succeeds.
- `GET /v1/models` lists the model ID `blink`.
- `POST /v1/chat/completions` returns a stream of server-sent events.
  The server returns 503 during startup, 429 during an active generation
  and 400 for malformed requests or a prompt that exceeds the token budget.

Use authenticated sandbox execution to run the following command in the
same sandbox. The relay waits up to 180 seconds for readiness. It prints
the HTTP status on the first line and then the response body.

```sh
echo '{"model":"blink","messages":[{"role":"user","content":"What is 2 + 2?"}],"stream":true,"max_completion_tokens":64}' | /blink relay --wait
```

Set `stream` to `true`. Omit `temperature` or set it to zero. The
default completion budget is 512 tokens. The server caps the prompt and
completion together at 131,072 tokens by default. Set `stream_options.include_usage` to `true` to receive the
token counts. Send the same `prompt_cache_key` only for turns from one
session. Blink can reuse the last completed turn when the new prompt
extends the exact token sequence. Omitting the key starts fresh.

In [four follow-up comparisons near 128K](validation/prefix.md), reusing
the prefix reduced median time to first text from 26.70 to 1.04 seconds
for a 28-token extension. The guide includes a complete example that
submits a second question in the same session.

Pass OpenAI function definitions in `tools`. Use `tool_choice` of `auto`
or `none`. Parameters must use an object schema. Blink supports nested
properties, arrays, single types, required fields, boolean
`additionalProperties`, enumerations and common size and number bounds.
It rejects references and schema composition. The server validates each
function and its arguments before emitting `delta.tool_calls`.

Collect argument fragments by index. Only dispatch tools after the
`tool_calls` finish reason and a complete stream. Check permissions and
validate arguments in the caller. Append the assistant turn and one
`tool` message per call with the matching `tool_call_id`. Blink does
not execute tools.

## Test longer prompts

Pass `--context=131072`, `--context=262144`, `--context=524288` or
`--context=1048576` to `serve`, `score` or `predict` to allocate the
attention cache. Include the output budget in that length. The larger
allocations are experimental. A successful allocation alone says
nothing about retrieval accuracy.

Use `--chunk=256` (the default), `--chunk=512` or `--chunk=1024` to
set the maximum number of prompt positions processed between cancellation
checks. Each group of four tokens enters the sparse index once complete.
After 512 groups, the attention kernel uses the top 512 eligible groups
and up to three tokens from the incomplete group.

## Build locally

Use Linux x86-64 with [rustup](https://rustup.rs/), Docker, GCC 13, curl,
xz and Bash. From the repository root, run the following commands.

```sh
cargo build --locked --release
bash cuda/build.sh
docker build --platform linux/amd64 -t blink:local .
docker run --rm --platform linux/amd64 --read-only --network none blink:local --version
```

The build downloads and verifies NVIDIA compiler components and compiles
native SM120a code. The runtime uses a distroless base with the dynamic
loader for the host driver. It contains no compiler or model weights.
