# Reuse a conversation after a long prompt

At nearly 131,072 tokens, reusing the previous turn reduced the median
time to first text from 26.70 to 1.04 seconds. Both paths returned the
same correct answer in all 12 pairs. Each reused turn added 28 new
input tokens. The client sent the full history on every request.

## What Blink saves

After a turn ends with a stop token, Blink can retain the GPU state for
the prompt and generated tokens before the stop token. It requires the
same `prompt_cache_key` and an exact extension of those token IDs.
It keeps one prefix. Give each session a unique key. A different key
forces the server to process the whole prompt again. The
[session implementation](../src/chat.rs) handles reuse for both text
and tool turns.

These measurements start with the server loaded and ready. The
[cold start](startup.md) includes provisioning and model download.

## Results on one RTX PRO 6000 Blackwell

Each row shows the median of four pairs. The client measured from
request submission through the private OpenAI SDK transport. It
verified each complete response before counting the time to the first
nonempty text. Each answer had seven digits and a stop token.

| Follow-up prompt tokens | Reused tokens | Fresh first text | Reuse first text | Reduction | Fresh complete | Reuse complete |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8,173–8,176 | 8,145–8,148 | 2.55 s | 1.02 s | 59.9% | 3.19 s | 1.65 s |
| 32,749–32,752 | 32,721–32,724 | 7.15 s | 1.03 s | 85.6% | 7.80 s | 1.66 s |
| 131,053–131,056 | 131,025–131,028 | 26.70 s | 1.04 s | 96.1% | 27.35 s | 1.69 s |

The reduction compares the two medians before rounding. Reuse was
faster in all 12 pairs. The server spent a median 25.69 seconds
processing a fresh prompt in the largest group and 33.05 milliseconds
processing the extension. The client still paid for sending the history,
tokenizing it, checking the prefix and delivering the reply. Other
prompts, longer continuations or a different transport can change the
savings. One sandbox cannot characterize differences between machines.

The first request asked for one build ID. The follow-up asked for
a different ID in the same records. We compared that exact history
with matching and different keys. At each size we varied the second
record's position and ended the saved prefix at each of the four
possible offsets in an attention group. We sent the fresh comparison
first for seeds 1 and 3. The initial turn always immediately preceded
the reused turn. All 36 requests returned their expected IDs. A final
fresh session returned `blue` with zero cached tokens.

The [records](prefix.csv) list all 36 requests in order. Each
`token_ids_le32` field is a SHA-256 digest of the full formatted
history as little-endian 32-bit token IDs. Both encoders agreed on all
24 distinct histories. The `window` field identifies the target size.
The sandbox used a 131,072-token allocation and 1,024-token chunks for
all three sizes. The final GPU reading was 38,897 MiB. The host memory
peak was 868,888,576 bytes.

## Reproduce the pairs

Follow the [sandbox setup](../README.md#measure-a-fresh-sandbox). Set
`DIGEST` to the following value and run the command in the `client`
directory. This creates one billable GPU sandbox. The 1,050-second
deadline covers all three sizes, including the initial warmup.

```sh
DIGEST=sha256:fea6e9745ff2d1a4094baca0b378c434709bd5628a950859c9c4340512f25a02
uv run --locked python - "$DIGEST" <<'PY'
import json
import random
import sys
import time
from dataclasses import asdict

from probe import generate, probe
from retrieval import build_records
from sandbox import connect, launch


def fixture(window, seed, padding):
    count = (window - 144) // 22
    generator = random.Random(217309 + window + seed)
    numbers = generator.sample(range(1_000_000, 10_000_000), count)
    lines = build_records(numbers)
    first = count // 2
    second = count * (10, 35, 90, 65)[seed] // 100
    for name, index in (("LavenderCanary", first), ("Cobalt", second)):
        lines[index] = name + " |" + lines[index].partition(" |")[2]
    question = "What is the build ID for {}? Reply with the seven digits only."
    header = "The following lines list build IDs for a software project. Each line has a unique build name.\n"
    records = header + "".join(lines) + " x" * (padding - seed) + "\n"
    messages = [
        {"role": "user", "content": records + question.format("LavenderCanary")},
        {"role": "assistant", "content": str(numbers[first])},
        {"role": "user", "content": question.format("Cobalt")},
    ]
    return messages, str(numbers[second])


options = ["--context=131072", "--chunk=1024"]
with launch(sys.argv[1], options, timeout=1050) as (sandbox, start):
    with connect(sandbox, start + 1050) as client:
        probe(client, start, "text")
        for window, padding in [(8192, 58), (32768, 60), (131072, 46)]:
            for seed in range(4):
                messages, expected = fixture(window, seed, padding)
                order = ["initial", "extended", "fresh"]
                if seed % 2:
                    order = ["fresh", "initial", "extended"]
                for mode in order:
                    first = mode == "initial"
                    session = "new" if mode == "fresh" else "session"
                    key = f"prefix-{window}-{seed}-{session}"
                    history = messages[:1] if first else messages
                    timing, reply = generate(
                        client, history, time.monotonic(), key=key, limit=16
                    )
                    assert reply["content"] == (messages[1]["content"] if first else expected)
                    reuse = timing.prompt_tokens - 28 if mode == "extended" else 0
                    assert timing.cached_tokens == reuse
                    print(window, seed, mode, json.dumps(asdict(timing)), flush=True)
        timing, reply = generate(
            client,
            [{"role": "user", "content": "Reply with just the word blue."}],
            time.monotonic(),
            key="fresh",
            limit=16,
        )
        assert timing.cached_tokens == 0 and reply["content"].strip() == "blue"
PY
```

The command prints the client timings. Use the
[server logs](../README.md#read-the-timing-log) for the prompt and
generation durations.
