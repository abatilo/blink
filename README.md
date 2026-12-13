# Blink

Blink is an experiment in reducing the time from a fresh GPU sandbox request
to the first useful response from Qwen4-35B-A3B. The target is a single
RTX PRO 6000 Blackwell GPU, with a Rust server and CUDA kernels.

The current image runs a version check and exits. Inference is still planned.

## Check a published build

```sh
docker run --rm --platform linux/amd64 --read-only --network none ghcr.io/abatilo/blink:latest --version
```

Each push to `main` builds and tests one Linux x86-64 image. A successful
build publishes it to GitHub Container Registry under the full Git commit
SHA and `latest`. For a repeatable run, use the image digest in the
[workflow summary](https://github.com/abatilo/blink/actions/workflows/image.yml).

## Build locally

Install [rustup](https://rustup.rs/) and Docker with Linux container support.
From the repository root, run the following commands.

```sh
cargo build --locked --release --target x86_64-unknown-linux-musl
docker build --platform linux/amd64 -t blink:local .
docker run --rm --platform linux/amd64 --read-only --network none blink:local --version
```

The pinned Rust toolchain provides the musl target and linker. The build
produces a stripped, static binary. Docker copies only that binary into
a `scratch` image and runs it as a non-root user.

## Inference plan

- Load text-only NVFP4 weights from Hugging Face at startup. Keep model
  weights out of the image.
- Stream text and structured tool calls through OpenAI Chat Completions.
- Validate 131,072 total tokens first, then test up to 1,048,576.
- Measure scheduling, image pulls, weight loading and inference together.

The current image size measures the version check alone. GPU support will
require validating the CUDA driver libraries and HTTPS trust roots in the
runtime image.
