# Test the context window

Blink returned the exact ID in all 100 single lookups at each of
131,072, 262,144 and 524,288 tokens. At 1,048,576 tokens the client
received 99 correct answers and timed out once. All 20 deepest lookups
passed at each window. Two-file questions were harder. Blink passed
four of four at the two smaller windows, three of four at 524,288 and
two of four at 1,048,576. The default stays at 131,072 tokens.

The main retrieval series used the [same published build](https://github.com/abatilo/blink/commit/0208cb735a4c61cc110422ce87fd8ee1d35f4ac8)
and the [client with the relay exit check](https://github.com/abatilo/blink/tree/548a9d852bdce6ed97d3c668977ca15c79d7a994/client).
We requested one RTX PRO 6000 Blackwell, eight CPU cores and 20 GiB of
host memory per sandbox. Each server listened on loopback. The server read the
verified text weights directly from Hugging Face. These prompts used
`--chunk=1024`. The server default is 256.

```text
ghcr.io/abatilo/blink@sha256:fea6e9745ff2d1a4094baca0b378c434709bd5628a950859c9c4340512f25a02
```

## Test one lookup

The [fixture](../client/retrieval.py) places one named build among
records with distinct seven-digit IDs. The key is at 5%, 25%, 50%,
75% or 95% of the way through those records, measured from the start.
A pass requires exactly the seven digits after trimming whitespace,
a stop token and a complete stream. A response with extra prose fails.

Each prompt leaves 16 tokens for the answer. This tests the total
budget at admission. A correct answer typically uses eight tokens
including the stop token. The model can finish before it fills the
budget. Each sequence starts with zero cached tokens.

| Total budget | Distractors | Correct at 5% | 25% | 50% | 75% | 95% | Total correct |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 5,953 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 100/100 |
| 262,144 | 11,911 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 100/100 |
| 524,288 | 23,826 | 20/20 | 20/20 | 20/20 | 20/20 | 20/20 | 100/100 |
| 1,048,576 | 47,658 | 20/20 | 20/20 | 20/20 | 19/20 | 20/20 | 99/100 |

The target per window is at least 99 of 100 correct, including all
20 at 95%. For each seed, the client also asks for one token beyond
the limit by reserving 17 tokens for the same prompt. It requires HTTP
400 with the context limit error. After the five depths the client
asks for `blue` and checks for the exact word with zero prefix reuse.

### Account for the timeout at 1,048,576 tokens

At 75% depth for seed 11, the guest logged 1,048,560 uncached input
tokens, eight generated tokens and `finish=stop` after 262.253 seconds.
The SDK reported `SandboxTimeoutError` for `/blink relay --wait` after
1,246.38 seconds. That was the remaining time in a 3,400-second trial
that covered two seeds. We did not record a complete client response.
The answer is unknown. The attempt counts as a failure.

A separate command to read CPU and GPU statistics also timed out.
The server log and sandbox status remained available. We could not
determine what caused the delivery failure. The [trial file](retrieval.csv)
retains the error and the guest timings. Fields without a measurement
are empty.

We replayed the same user text in a separate sandbox. The SHA-256
digest matched. With zero reused tokens, the replay delivered the
correct ID in seven fragments. First text arrived after 264.79 seconds
and the stream completed after 265.48 seconds. A fresh request then
returned `blue` with zero cached tokens. We excluded this sandbox from
the tables. The failed trial keeps its original score.

The last depth for seed 11 and its fresh request ran in a new sandbox.
We used one seed per sandbox for the rest of this window.

## Measure the time after loading

The client clock starts when the client submits the prompt to the
OpenAI SDK. The first text and completion times include request transfer
and the relay. The server measures prompt processing through selection
of the first generated token. The median averages the two center
observations for even samples. The 90th percentile uses nearest rank.
The timeout ranks after all delivered replies for client latency.
Server metrics use every logged generation, including that attempt.

| Budget | Median first text, s | 90th percentile, s | Median complete, s | Median prompt, s | Prompt tokens/s | Decode tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 26.73 | 26.76 | 27.39 | 25.73 | 5,094 | 44.4 |
| 262,144 | 54.69 | 54.78 | 55.35 | 53.65 | 4,885 | 42.6 |
| 524,288 | 116.57 | 117.11 | 117.25 | 115.47 | 4,540 | 39.1 |
| 1,048,576 | 263.30 | 264.39 | 264.01 | 261.95 | 4,003 | 33.5 |

Each rate is the median of the individual trial rates. We divided
the prompt length by the time the server took to process it. The decode rate
uses tokens after the first, including the stop token, divided by the
remaining generation time. Only a few tokens contribute to that rate.
The longest client gap between visible fragments appears in the
[trial records](retrieval.csv).

## Check memory and session boundaries

| Budget | Sandboxes | Overflows rejected | Fresh checks passed | Cache, GiB | Peak host, GiB | GPU samples | Highest sample, MiB | Free at sample |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 3 | 20 | 20 | 2.81 | 0.88 | 360 | 38,897 | 60.3% |
| 262,144 | 5 | 20 | 20 | 5.62 | 0.77 | 360 | 41,905 | 57.2% |
| 524,288 | 6 | 20 | 20 | 11.25 | 0.95 | 360 | 47,921 | 51.0% |
| 1,048,576 | 17 | 20 | 20 | 22.50 | 0.94 | 360 | 59,953 | 38.8% |

The [sandbox records](context-usage.csv) cover the main series.
The `timeout_s` column gives the client deadline for the entire sandbox.
The controller measured `request_to_running_s` from the launch request
to the running state. It measured `running_to_closed_s` from that state
to confirmed teardown, including any diagnostic work in the same guest.
The `duration_s` column measures from the launch request through the
final hardware query, before teardown. In total the primary sandboxes
spent 0.83, 1.65, 3.44 and 8.07 hours from running state to confirmed
teardown, in increasing order of context size. These are elapsed times.
We do not have a billing measurement.

We measured host memory through the container control group.
In one sandbox per budget the controller
started `nvidia-smi` after the sandbox reached running state and sampled
once per second for six minutes. The highest sample can miss a peak
between readings or later in the run. The final hardware query succeeded
in every sandbox except the one that timed out. Host peaks cover only
the available readings. The [memory calculation](execution.md#budget-device-memory)
includes the score workspace and projection tiles.

## Look up a service across two files

The first question reads `current/app.toml`, selects one of four
services and asks for the build ID in the matching file. An obsolete
configuration and an obsolete copy of that service contain distractors.
The same strict answer rule applies.

| Total budget | First attempt | First content, s | Complete, s | Additional seeds correct |
| ---: | --- | ---: | ---: | ---: |
| 512 | Fail | Unavailable | Unavailable | None |
| 2,048 | Pass | 1.34 | 1.99 | None |
| 8,192 | Pass | 2.54 | 3.20 | None |
| 32,768 | Fail | 7.55 | 8.37 | None |
| 131,072 | Pass | 27.24 | 27.88 | 3/3 |
| 262,144 | Pass | 56.00 | 56.66 | 3/3 |
| 524,288 | Pass | 117.95 | 118.62 | 2/3 |
| 1,048,576 | Pass | 264.07 | 264.78 | 1/3 |

The first 512-token request hit the output limit. The harness discarded
the answer and did not save the client times. A replay returned the
right ID followed by formatting and an explanation. Raising the budget
to 192 also yielded extra prose. The 32,768-token reply included the
right digits with formatting and reached the 16-token limit. Both
short cases failed the strict test.

After observing the formatting issue, we added seeds 4, 5 and 6 at the
long windows. Together with seed 0, they cover service records near 25%,
44%, 63% and 82%. The [project records](project-checks.csv) keep these
separate from the original seed, the 512-token replays and the repeat
at 131,072. The short probes and the first 131,072-token two-file check
used the pilot image with a 131,072-token capacity.

At 524,288 tokens, the additional case with seed 4 ended after the
model began explaining which service the configuration named. The
16-token response cut off in the service name. It did not reach the
requested build ID. We counted it as a failure. The first case and
the other two additional cases returned exactly the requested IDs.

We replayed the same 524,272 prompt tokens for seed 4 with a 192-token
answer budget and a 1,048,576-token allocation. The replay had the
same prompt hash and began with the full text from the failed trial. The model stopped
after 48 tokens. It identified the correct active service (`svc-6557`)
and build ID (`1838016`) but returned an explanation and Markdown.
The replay also failed the exact answer rule. It does not replace the
original trial or enter the cases at 1,048,576 tokens.

### Separate the two lookups at 1,048,576 tokens

For seed 4 the model returned the four digits of the active service
name, `7963`. The question asked for its seven-digit build ID, `1838016`.
The stream ended with `stop` after five tokens. The answer was wrong.

We repeated the combined question in a fresh sandbox and asked each
step separately. We kept all the records, zero prefix reuse and a
16-token answer budget. Each request contained 1,048,560 input tokens.
Blink and the Qwen encoder agreed on all three prompts.

| Question | Expected | Received | First text, s | Complete, s |
| --- | --- | --- | ---: | ---: |
| Combined replay | 1838016 | 7963 | 264.36 | 264.97 |
| Service number only | 7963 | 7963 | 263.40 | 264.01 |
| Build ID with the service named | 1838016 | 1838016 | 263.46 | 264.15 |

Both separate lookups passed. The same model failed to combine them
twice. This test does not identify why. The two extra questions and
the replay do not enter the primary scores.

To regenerate these prompts, call `project(1048576, 4)` in
[retrieval.py](../client/retrieval.py). For the combined replay,
keep the original user text. For each separate question, keep all
text before the last newline. Append the specified number of copies
of `" x"`, one newline and the question.

| Copies | Question |
| ---: | --- |
| 12 | Which service does current/app.toml name? Ignore obsolete files. Reply with the four digits only. |
| 4 | What is the build_id in current/svc-7963.toml? Ignore obsolete files. Reply with the seven digits only. |

Use the same `generate` call as the main test with a fresh cache key
per request. The SHA-256 digests cover the UTF-8 user text.

| Question | SHA-256 |
| --- | --- |
| Combined replay | `e52229c84dd6a1d0fbe62f0d12f248b6ffeee7eb367ba1895dd51776e7828572` |
| Service number only | `d75f8722a73aca377ce434eda19dfba21c7b375541942ddbb58755438ec82a92` |
| Build ID with the service named | `54804755ec3ccae383456601c4ce6e62c573219b6118003ce7ca5117c93b0317` |

### Reserve more answer space at 1,048,576 tokens

At seed 5 the original model response began an explanation and
exhausted its 16-token limit during the service name. To investigate
both failures, we shortened each of the four inputs. We removed the
last eight unrelated build records and increased the answer budget
to 192 tokens. Each resulting prompt had 1,048,384 tokens. All service
files, obsolete files and questions stayed intact. Both encoders
agreed on the new inputs.

| Seed | Original exact | Shorter input exact | Contains correct ID | Output tokens | Complete, s |
| ---: | --- | --- | --- | ---: | ---: |
| 0 | Yes | Yes | Yes | 8 | 264.86 |
| 4 | No | No | Yes | 65 | 267.55 |
| 5 | No | Yes | Yes | 8 | 265.49 |
| 6 | Yes | Yes | Yes | 8 | 265.58 |

These times and output counts cover the shorter inputs. All four
replies stopped normally. At seed 4 the model included the correct
build ID in an explanation and repeated it with Markdown formatting.
The strict score was three of four. Both the input and the answer
budget changed, so we cannot attribute the difference to either alone.
The original score remains two of four.

Use these steps to rebuild the shorter user text for each seed.

```python
text, expected = project(1048576, seed)
lines = text.splitlines(keepends=True)
assert all(line.startswith("Batch") for line in lines[-10:-2])
shorter = "".join(lines[:-10] + lines[-2:])
```

## Account for the pilot failure

The [earlier image](https://github.com/abatilo/blink/commit/2d89c8d1849557107c628d14c33223bc53970b91)
and the previous client delivered 49 correct answers in 50 trials at
131,072 tokens. That pilot stopped on seed 9 at 95% depth. The guest
logged eight generated tokens and `finish=stop`. The client failed
while trying to cancel the relay during close. It never recorded the
answer. The trial counts as a delivery failure with unknown content.

We reproduced the failure with the pinned OpenAI and CoreWeave SDKs.
The [fix](https://github.com/abatilo/blink/commit/548a9d852bdce6ed97d3c668977ca15c79d7a994)
requires the relay to exit successfully before handing the terminal
event to the SDK. We started a new set of 100 after the fix. The
previously lost prompt passed. The [trial file](retrieval.csv) includes
both series. Filter by `image` to reproduce each one. Only rows for
`0208cb735a` contribute to the retrieval tables.

## Reproduce a case

Follow the [sandbox setup](../README.md#measure-a-fresh-sandbox).
Run the [retrieval client](../README.md#check-a-context-window) with
the digest above. Keep one total budget per sandbox. The evaluation
grouped multiple seeds per sandbox and warmed the server with the
short text probe. The standalone command runs one seed per launch.

Each row records the SHA-256 digest of the UTF-8 user text and of
the formatted input IDs as consecutive little-endian 32-bit integers.
Before the GPU runs, we checked Blink against the pinned
[Qwen encoder](../model/README.md#check-the-tokenizer) for 420 different
histories across all four capacities. All 204,509,120 input IDs matched.
That comparison checks the input representation. The retrieval test
checks a specific use of the input. Neither establishes performance on
arbitrary long conversations or long-form generation.
