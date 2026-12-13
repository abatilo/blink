# Blink

Blink is an experiment in reducing the time from a fresh GPU sandbox request
to the first useful response from Qwen4-35B-A3B. The target is a single
RTX PRO 6000 Blackwell GPU, with a Rust server and CUDA kernels.

The image includes a CUDA diagnostic for the SM120 GPU. Inference is still planned.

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
