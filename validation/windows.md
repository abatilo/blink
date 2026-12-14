# Test the context window

Blink passed all 100 exact retrievals at each of 131,072, 262,144
and 524,288 total tokens. At 524,288 tokens the median time to first
text was 116.57 seconds with weights resident. The two-file task
passed in three of four cases at that size. The model used its entire
answer budget on an explanation in the fourth case.

The main retrieval series used the [same published build](https://github.com/abatilo/blink/commit/0208cb735a4c61cc110422ce87fd8ee1d35f4ac8)
and the [client with the relay exit check](https://github.com/abatilo/blink/tree/548a9d852bdce6ed97d3c668977ca15c79d7a994/client).
Each sandbox had one RTX PRO 6000 Blackwell, eight requested CPU cores,
20 GiB of host memory and a private listener. The server read the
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

The target per window is at least 99 of 100 correct, including all
20 at 95%. For each seed, the client also asks for one token beyond
the limit by reserving 17 tokens for the same prompt. It requires HTTP
400 with the context limit error. After the five depths the client
asks for `blue` and checks for the exact word with zero prefix reuse.

## Measure the time after loading

The client clock starts when the client submits the prompt to the
OpenAI SDK. The first text and completion times include request transfer
and the relay. The server measures prompt processing through selection
of the first generated token. The median averages the two center
observations for even samples. The 90th percentile uses nearest rank.

| Budget | Median first text, s | 90th percentile, s | Median complete, s | Median prompt, s | Prompt tokens/s | Decode tokens/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 131,072 | 26.73 | 26.76 | 27.39 | 25.73 | 5,094 | 44.4 |
| 262,144 | 54.69 | 54.78 | 55.35 | 53.65 | 4,885 | 42.6 |
| 524,288 | 116.57 | 117.11 | 117.25 | 115.47 | 4,540 | 39.1 |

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

The [sandbox records](context-usage.csv) cover the main series.
We measured host memory through the container control group.
In one sandbox per budget the controller
started `nvidia-smi` after the sandbox reached running state and sampled
once per second for six minutes. The highest sample can miss a peak
between readings or later in the run. Other sandboxes provide a single
post-run reading. The [memory calculation](execution.md#budget-device-memory)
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
