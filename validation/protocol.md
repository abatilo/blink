# Streaming and isolation checks

A fresh GPU sandbox returned a validated `read_file` call in **67.678 s**
from the request for a new sandbox. The client supplied the synthetic file and
received an answer containing `node tests/orchid.mjs`. A prior check
found a separate failure to follow a short copying instruction.
The [isolation check](#check-for-stale-state) reproduced it without a cache hit.

These are diagnostic results on a single RTX PRO 6000 Blackwell Server
Edition. The [timing build](https://github.com/abatilo/blink/commit/2d89c8d1849557107c628d14c33223bc53970b91)
used 256-token chunks, the default 131,072-token window and a direct
transfer. The client requested eight CPU cores and 20 GiB of host memory.
The [locked client](../client) used OpenAI 3.68.0, HTTPX 0.29.0 and
CoreWeave Sandbox 1.30.0. The relay ran over authenticated process
execution. The server listened only on loopback. The sandbox reached
`completed` after the client stopped it.

```text
ghcr.io/abatilo/blink@sha256:bd798673f3c4b2d79c2e5c1b59e731621ab7437ec5fa398dacca1ccb12536f6e
```

## Trace the first call

The [client](../client/probe.py) started its clock immediately before
requesting the sandbox. The server started its clock on process entry.
The server could begin loading before the client observed the running
state. Do not add the two columns.

| Event | Client seconds | Server seconds |
| --- | ---: | ---: |
| Client observed a running sandbox | 59.179 | |
| Listener bound | | 0.001 |
| First weight bytes read | | 0.282 |
| Last weight bytes read | | 10.493 |
| Hashes checked and copies completed | | 10.497 |
| Projection preparation complete | | 10.508 |
| Model ready | | 10.533 |
| First prompt started | | 10.555 |
| Valid tool request complete | 67.678 | 11.103 |
| Client finished reading the stream | 68.176 | |

Blink read 33,421,621,788 bytes from Hugging Face and made no retries.
The transfer took 10.234 s at 3.266 GB/s. The server processed 185 prompt
tokens in 53.3 ms. It generated 26 tokens including the stop token. The
client assembled the call by index. It required a single `read_file`
with the argument `{"path":"package.json"}` and a finish reason of
`tool_calls`. It waited for a complete stream before returning a result.

The first follow-up started a separate client clock. It used 210 cached
tokens out of 236. The first visible text arrived after 1.030 s and
the full answer arrived after 2.583 s.

For this diagnostic a separate process sampled GPU memory every 100 ms
for 24 seconds. The largest of 237 readings was 38,641 MiB. The sampler
started after the client saw a running sandbox. The peak can be higher
between samples or outside the measurement period.

## Repeat a tool result

The same server then answered the text, tool and failed-tool probes.
It returned `5596566` for the text question and the exact error code
`ERR_ORCHID_9341` for the failed read. Run those probes separately
using the [launch instructions](../README.md#measure-a-fresh-sandbox).

A separate comparison in the running sandbox repeated the same 236-token
history with a matching and a different cache key. Both returned the
same 55-token answer in 54 content fragments.

| Session | Cached tokens | Server prompt in ms | First text in s | Complete in s | Largest gap in ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Matching key | 210 | 28.1 | 1.017 | 2.573 | 34.9 |
| Fresh key | 0 | 61.9 | 1.047 | 2.749 | 477.3 |

The gap measures time between visible fragments at the client. The
comparison uses one pair. Client timings include relay overhead.

## Check request handling

The following additional checks used the same running server.

- Four requests returned HTTP 400. They set a nonzero temperature,
  requested the whole context for output, supplied an unknown option
  or used a schema reference.
- Four invalid histories returned HTTP 400. They omitted a result,
  repeated the first result in place of the second, supplied a third
  result or repeated the history with the same IDs.
- Reversing the order of two valid tool results preserved the answer.
  The model also requested `package.json` and `README.md` in one response.
  The two calls had distinct IDs and the stream ended with `tool_calls`.
- A second request while the model was generating returned HTTP 429.
  The client closed the first stream after receiving text. The server
  logged the interruption. The next request used the cancelled session's
  key, had no cached tokens and completed with `blue` in 1.53 s.

The [stream tests](../client/test_stream.py) check fragmentation and
an incomplete terminal marker. The [Rust tests](../src/tools.rs) also
exercise malformed outputs and the difference between a string and
an integer in arguments. A client still needs to authorize actions
before dispatch.

### Failure cases that informed the client

In an earlier GPU trial, cancelling only the SDK operation left the
server busy for over 12 seconds. The next request got HTTP 429. The
[relay and client](../client/sandbox.py) now use an explicit cancellation
line over standard input. A separate local test supplied a complete
choice and usage followed by an early end of stream. The SDK alone
allowed that response. The client now requires the final `[DONE]`
marker. The checks above used both fixes.

## Check for stale state

The prompt `Reply with the exact text ORCHID-291` produced a refusal.
The first diagnostic stopped at the 48-token limit and rejected the
answer. A separate run of the [earlier build](https://github.com/abatilo/blink/commit/4f48f0582329202db87186d01419a22dc4e706f0)
returned identical output in a fresh session and after several other
conversations. At a limit of 192 tokens the reply was still a refusal
and stopped after 83 tokens. The timing build reproduced the same
48-token result. All of those requests reported zero cached tokens.
The simpler request `Reply with just the word blue.` returned `blue`
before and after the intervening turns. The copying failure remains.
These checks found no evidence of stale state in the tested sequences.
