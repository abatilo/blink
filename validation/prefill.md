# Check attention across prompt chunks

Blink [f30caef](https://github.com/abatilo/blink/commit/f30caef42be258958f6103d9de86567f0527b5fd)
processed an 8,192-token prompt in 1.58 and 1.56 seconds on one RTX PRO
6000 Blackwell Server Edition. Each run used a fresh sequence with
1,024 tokens per chunk. The weights were already on the GPU.

The baseline [4f48f05](https://github.com/abatilo/blink/commit/4f48f0582329202db87186d01419a22dc4e706f0)
used a separate CUDA block per attention head. The updated kernel shares
keys across four heads for more than eight prompt positions. Both paths
keep queries in shared memory on the new build.

| Tokens per chunk | Baseline in seconds | Four heads in seconds |
| ---: | ---: | ---: |
| 256 | 2.313 | 2.025 |
| 127 | 3.031 | 2.776 |
| 512 | 1.995 | 1.703 |
| 1,024 | 1.873 | 1.576 |
| 257 | 2.305 | 2.028 |
| 512 | 1.906 | 1.693 |
| 1,024 | 1.772 | 1.564 |

The table preserves run order within each image. The two builds ran in
different sandboxes. A separate instrumented pass with 256-token chunks
measured 438.7 ms and 134.2 ms in the attention score kernels,
respectively. That time excludes the sparse selector and the application
of attention probabilities to values. CUDA events add overhead. These
observations show the effect on one prompt and do not estimate tail latency.

The generated digit IDs and stop token matched on every trial. Within
each prompt, the highest eight initial scores and their IDs were identical.
The smaller prompts cover the last dense position and the first sparse
position. Both builds also matched the [pinned reference](README.md)
at all 10,000 fixed positions, with the same compact prediction file digest.

## Reproduce the inputs and timings

Install Python 3.11 or newer, Rust and Docker with GPU support on Linux. Use the
repository root as the working directory. Loading either image downloads
33.42 GB of weights. Allow outbound access to Hugging Face.

1. Build the encoder and generate the requests.

```sh
cargo build --locked
work=$(mktemp -d)
python3 - > "$work/requests.jsonl" <<'PY'
import json
import random
import subprocess

header = "The following lines list build IDs for a software project. Each line has a unique build name.\n"
question = "\nWhat is the build ID for LavenderCanary? Reply with the seven digits only."
generator = random.Random(3905)
answer = "".join(str(generator.randrange(10)) for _ in range(7))
records = {}
while len(records) < 473:
    name = "".join(generator.choice("abcdefghjkmnprtuvwxz") for _ in range(5)).title()
    if name not in records:
        records[name] = generator.randrange(1_000_000, 9_999_999)
for count, padding in [(25, 17), (115, 12), (115, 15), (115, 16), (473, 12)]:
    lines = [f"{name} | build id {value} | verified\n" for name, value in records.items()]
    lines[count // 2] = f"LavenderCanary | build id {answer} | verified\n"
    text = header + "".join(lines[:count]) + " x" * padding + question
    chat = {"messages": [{"role": "user", "content": text}]}
    encoded = subprocess.check_output(
        ["target/debug/blink", "encode"], input=json.dumps(chat).encode()
    )
    tokens = json.loads(encoded)["ids"]
    sizes = [256, 127, 512, 1024, 257, 512, 1024] if count == 473 else [256]
    for size in sizes:
        print(json.dumps({"ids": tokens, "max_tokens": 11, "chunk": size}))
PY
```

2. Run each published image. Use a separate process per digest.

```sh
for digest in \
  sha256:4e7b17c1f8674f348aca069116b5cd05a1a50f959e65a78ded3afbf24152e865 \
  sha256:34e6e8284546a56c792ecd4a587ddf730d1babefc655470a0986b5673e43a8fe
do
  docker run --rm --gpus 1 -i "ghcr.io/abatilo/blink@$digest" predict --chunk=1024 \
    < "$work/requests.jsonl" > "$work/$digest.jsonl"
done
```

3. Verify the predicted IDs and scores. The original trial also ran three
   short calibration requests and a profiled pass at 8,192 tokens before
   the timed series. Expect times to vary with the host and warmup.

```sh
python3 - "$work"/sha256:*.jsonl <<'PY'
import json
import sys
from pathlib import Path

assert len(sys.argv) == 3
first = {}
for file in sys.argv[1:]:
    lines = Path(file).read_bytes().splitlines()
    sizes = [511, 2048, 2051, 2052] + [8192] * 7
    for length, line in zip(sizes, lines, strict=True):
        row = json.loads(line)
        assert row["prompt"] == length
        assert row["ids"] == [20, 20, 24, 21, 20, 21, 21, 248046]
        assert row["top"] == first.setdefault(length, row["top"])
        print(Path(file).stem[:15], length, row["prefill"])
PY
```
