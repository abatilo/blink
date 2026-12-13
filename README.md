# Blink

Blink is an experiment in reducing the time from a fresh GPU sandbox request
to the first useful response from Qwen4-35B-A3B. The target is a single
RTX PRO 6000 Blackwell GPU, with a Rust server and CUDA kernels.

The image runs a text-only Qwen4 forward pass from token IDs. It uses the
[pinned NVFP4 checkpoint](model/README.md) and the model's MXFP8 and BF16
tensors. This is experimental. Quality and long-context behavior are under test.

## Check a published build

```sh
docker run --rm --platform linux/amd64 --read-only --network none ghcr.io/abatilo/blink:latest --version
```

Each push to `main` builds and tests one Linux x86-64 image. A successful
build publishes it to GitHub Container Registry under the full Git commit
SHA and `latest`. For a repeatable run, use the image digest in the
[workflow summary](https://github.com/abatilo/blink/actions/workflows/image.yml).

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

The reference for layer order, normalization and cache behavior is the
[Transformers implementation](https://github.com/huggingface/transformers/blob/2f1c5dc47ad0f1e3f3456cd6925f070258a54f0b/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py).
Blink reads the low-precision weights in place and uses BF16 activations
with floating-point accumulation. It uses greedy selection.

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
native SM120 code. The runtime uses a distroless base with the dynamic
loader for the host driver. It contains no compiler or model weights.

## Inference plan

- Load text-only NVFP4 weights from Hugging Face at startup. Keep model
  weights out of the image.
- Stream text and structured tool calls through OpenAI Chat Completions.
- Validate 131,072 total tokens first, then test up to 1,048,576.
- Measure scheduling, image pulls, weight loading and inference together.
