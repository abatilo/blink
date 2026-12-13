# Measure the first useful response from a new sandbox

Direct loading cut median client time from **60.53 to 32.11 seconds**
for the first visible text and from **69.28 to 32.78 seconds** for a
validated tool call. All 120 attempts succeeded within the deadline.
Direct loading was faster in 27 of 30 text pairs and 26 of 30 tool
pairs. Keep the direct path as the default for this workload.

Direct loading skipped the second pass through the weights on disk.
The effect at the 90th percentile for text remains uncertain.
These trials compare two ways to load Blink. They do not compare
Blink with another inference server.

The client starts a monotonic clock immediately before requesting a
sandbox. Queueing, scheduling, image pull, process launch, weight
transfer, verification, preparation, the first inference and delivery
all count. The client checks the whole stream before it credits the
earlier useful event. A timeout, missing terminator, bad action or
incorrect answer counts as a failure.

## Compare the two loaders

| Prompt | Percentile | File (s) | Direct (s) | Gain | Paired 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Text | Median | 60.53 | 32.11 | 46.9% | 32.8% to 51.1% |
| Text | 90th | 110.61 | 67.63 | 38.9% | −6.7% to 63.2% |
| Tool | Median | 69.28 | 32.78 | 52.7% | 44.7% to 56.7% |
| Tool | 90th | 84.14 | 68.89 | 18.1% | 6.7% to 52.2% |

A positive gain means the direct path took less time. For each
percentile we divide the direct latency by the file latency, subtract
that ratio from one and multiply by 100. The median averages the two
middle observations. The 90th percentile uses nearest rank. Each
failure ranks after every successful response. The trial deadline is
180 seconds. An unreached percentile means there were too few successful
responses to time it.

The target was at least 10% lower median time in **both** workloads,
with no more than a 5% regression at the 90th percentile in either.
For each workload we sampled whole pairs with replacement 20,000 times
using Python `random.Random(823610)`. The table reports the 500th and
19,500th sorted gains. A confidence interval that includes zero leaves
the direction uncertain.

Both median intervals clear the target. Both observed 90th percentiles
improved. For tool calls the 90th percentile interval excludes zero.
For text it allows a regression of 6.7%, which exceeds the 5% limit.
This sample cannot establish that the text tail meets the limit.

The fastest direct text response took 24.00 seconds (`pair019`). The
fastest validated call took 22.92 seconds (`pair042`). These single
observations include provisioning. On the guest clock Blink reached its useful
event within 20 seconds on 27 direct text trials and 26 direct tool
trials. No file trial reached that mark.
All attempts took place on 2026-12-13 between 17:40 and 19:45 UTC.

## Count a useful event

- The 128-token text prompt asks for a specific build ID. We record the
  first visible nonblank text and require the entire seven-digit answer
  to match. The limit is 32 output tokens.
- The 185-token coding prompt asks for a test command. The client waits
  for one complete `read_file` call with an ID, the argument
  `{"path":"package.json"}` and the `tool_calls` finish reason. The
  caller returns a synthetic file. The follow-up must include the
  correct command and reuse 210 of the 236 prompt tokens. We measure the
  follow-up from the submission of that file. Each turn allows 192 output
  tokens.

The [client](../client/probe.py) uses greedy decoding with reasoning
disabled. The [private relay](protocol.md) passes the body of a single
request through authenticated process execution. The server listens on
loopback. Neither the server nor the benchmark executes a generated
tool command.

## Locate the time

The guest measures elapsed time from process entry. Its first useful
event is the server queueing the first visible text or the finish event
of the validated call. The client can learn that the sandbox is running
after the guest has already started loading. Do not add the client and
guest clocks. The platform did not provide a separate duration for
image pull or scheduling.

Where a cell contains two numbers, they give the median and the 90th
percentile, in that order. The other durations and throughput are
medians. Running is the time until the client observed a running
sandbox. Ready and guest useful start at process entry. Client complete
ends after the first stream closes, before any follow-up.

| Workload and path | Valid | Running (s) | Transfer (s) | GB/s | Ready (s) | Guest useful (s) | Client complete (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text · File | 30/30 | 23.19 / 63.42 | 45.31 / 49.29 | 0.74 | 45.61 | 45.67 / 49.68 | 61.16 |
| Text · Direct | 30/30 | 21.48 / 49.29 | 11.17 / 18.09 | 2.99 | 11.46 | 11.51 / 18.44 | 32.74 |
| Tool · File | 30/30 | 22.49 / 34.22 | 48.27 / 51.23 | 0.69 | 48.56 | 49.12 / 52.14 | 69.77 |
| Tool · Direct | 30/30 | 22.01 / 52.43 | 10.50 / 22.23 | 3.18 | 10.81 | 11.39 / 23.07 | 33.28 |

Transfer time includes hash checks and host-to-device copies. For the
file path it also includes the write, flush and reread. Throughput uses
decimal gigabytes per second. Each completed load verifies
33,421,621,788 selected bytes in 2,002 SHA-256 blocks.

The fastest transfer took 8.686 seconds at 3.848 GB/s (`pair003`).
The transfer ended before the model could serve a request. That
trial reached its validated call at the client in 29.87 seconds.

For text, the file path took a median 17.03 seconds to download and
write, 0.006 seconds to flush and 28.59 seconds for the remaining
reread, checks and upload. For tools these medians were 17.17, 0.009
and 31.02 seconds. We computed the remainder within each trial before
taking the median. The flush accounted for little of the difference.

## Measure the first turn and follow-up

| Workload and path | Output tokens | Prompt (ms) | Prompt tokens/s | Decode tokens/s | Text gap (ms) | Follow-up useful (s) | Follow-up complete (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Text · File | 8 | 45.1 | 2,838 | 51.0 | 36.4 | — | — |
| Text · Direct | 8 | 45.0 | 2,848 | 50.9 | 34.1 | — | — |
| Tool · File | 26 | 53.4 | 3,464 | 50.9 | — | 1.02 | 2.58 |
| Tool · Direct | 26 | 53.2 | 3,474 | 51.0 | — | 1.02 | 2.57 |

The text gap is the 90th percentile of the largest gap between client
content fragments per trial. Each text answer arrived in seven
fragments. Tool calls have no visible content before the action. Each
follow-up answer arrived in 54 fragments. The other values are medians
across responses. Each follow-up reused 210 tokens. The final stream
ended a median of 35.85 seconds after requesting a direct sandbox and
73.26 seconds after requesting a file sandbox.

The prompt time includes selection of the first token. The decode
rate divides the remaining output count, including the stop token,
by the server time after prompt processing. These first turns are
short. The [coding results](../quality/results.md#check-a-separate-set-of-python-tasks)
cover longer generations.

## Compare resource use

| Workload and path | CPU (s) | Host peak (MiB) | GPU sample (MiB) | Observed GPU-s per success | Request to cleanup (s) per success |
| --- | ---: | ---: | ---: | ---: | ---: |
| Text · File | 42.1 | 1,427.7 | 38,641 | 41.27 | 70.90 |
| Text · Direct | 66.0 | 1,177.5 | 38,641 | 16.01 | 44.85 |
| Tool · File | 43.6 | 1,423.0 | 38,641 | 51.67 | 78.89 |
| Tool · Direct | 66.4 | 1,153.6 | 38,641 | 18.72 | 47.71 |

CPU time is the median across attempts. Host and device memory are
the largest reported values. Each GPU had 97,887 MiB. The last two
columns sum all intervals for that workload and path, then divide by
the number of successes. Direct loading used more CPU time across the
eight cores and fewer observed GPU-seconds per success.

Across the 120 trials we observed 3,830.36 GPU-seconds. The request
through cleanup intervals totaled 7,270.62 seconds. All 120 sandboxes
reported `completed`. No trial timed out. The server requested 30,960
ranges with no retries and verified 4,010,594,614,560 payload bytes.

The host peak comes from the control group. The device sample comes
from `nvidia-smi` after the response. It can miss peaks. CPU time covers
the container through sampling. We count one GPU per sandbox. The
observed interval runs from the client seeing a running sandbox until
just before cleanup. The longer interval runs from the client request
through confirmation of cleanup. Both include diagnostic work. Neither
is a billing record.

## Control the comparison

Both paths use the same [published server](https://github.com/abatilo/blink/commit/0208cb735a4c61cc110422ce87fd8ee1d35f4ac8)
on a single RTX PRO 6000 Blackwell with eight requested CPU cores,
20 GiB of host memory and a 900-second hard lifetime. The
[pinned client](https://github.com/abatilo/blink/tree/548a9d852bdce6ed97d3c668977ca15c79d7a994/client)
uses OpenAI 3.68.0 and CoreWeave Sandbox 1.30.0.

```text
ghcr.io/abatilo/blink@sha256:fea6e9745ff2d1a4094baca0b378c434709bd5628a950859c9c4340512f25a02
```

The image targets Linux x86-64. Its 25 compressed layers total
16,011,747 bytes (15.27 MiB). The regular files in the merged image
total 38,213,084 bytes. We verified the public digest, the revision
label and both runtime binaries. The model weights stay out of the image.

The server uses 32 readers, 128 MiB ranges, one 8 MiB pinned buffer
per worker, a 131,072-token budget and 256-token prompt chunks. Both
paths fetch the same 258 ranges from Hugging Face. The
[fastest verified file control](../model/storage.md) stages the
ranges in an unlinked temporary file with direct disk I/O and flushes
it before upload. The direct loader streams verified data through
pinned host memory into GPU allocations. It skips the temporary file.

The [trial records](startup.csv) are in launch order. Each of 30
blocks includes one text pair and one tool pair. We shuffled workload
order within each block. Separately for each workload we shuffled 15
file-first and 15 direct-first pairs. We fixed the order before
starting the paired trials. Each attempt gets a fresh sandbox. No model
file cache is mounted. Both the image cache and upstream weight cache
are unknown.

The records label each arm as `direct` or `uncached-file`. For a workload, join the two records with the same
`block`. The `position` column gives the launch order within the pair.
The `runner` column assigns an opaque label to each distinct runner
identifier. The label does not identify a physical host.
The `location_hint` column groups matching location strings in those
identifiers. We could not establish the physical zone or hold placement
fixed. We had no location hint for 63 of 120 launches. All guests
reported the same driver (615.71.09) and CPU model (Intel Xeon
Platinum 8562Y+).

### Check launch order and placement

| Prompt | Subset | Pairs | Direct faster | Median gain | 90th gain |
| --- | --- | ---: | ---: | ---: | ---: |
| Text | Same runner | 10 | 8 | 46.6% | −1.6% |
| Text | Direct first | 15 | 13 | 32.0% | 4.5% |
| Text | File first | 15 | 14 | 48.6% | 41.9% |
| Tool | Same runner | 14 | 12 | 51.1% | 24.6% |
| Tool | Direct first | 15 | 13 | 54.0% | 17.6% |
| Tool | File first | 15 | 13 | 45.9% | 24.6% |

The direct median was lower in both launch orders. In the 24 pairs
with the same runner label, the direct median was lower for each
workload. These subsets are small and overlap. Treat their estimates
as descriptive.

| Runner | Location hint | Path | Valid | Running (s) | Transfer (s) | Useful (s) | 90th (s) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| runner1 | location_hint1 | File | 8/8 | 24.15 | 26.19 | 48.90 | 51.41 |
| runner1 | location_hint1 | Direct | 7/7 | 23.65 | 9.15 | 31.80 | 32.49 |
| runner2 | unknown | File | 37/37 | 22.78 | 48.53 | 69.40 | 111.88 |
| runner2 | unknown | Direct | 26/26 | 21.82 | 11.39 | 32.27 | 70.67 |
| runner3 | location_hint2 | File | 14/14 | 22.20 | 30.71 | 52.68 | 76.43 |
| runner3 | location_hint2 | Direct | 25/25 | 21.16 | 11.01 | 33.24 | 60.97 |
| runner4 | location_hint3 | Direct | 2/2 | 35.37 | 46.97 | 82.60 | 108.92 |
| runner5 | location_hint4 | File | 1/1 | 24.61 | 46.65 | 70.92 | 70.92 |

The runner table combines both workloads. Running, transfer and
useful are medians. The last column gives the 90th percentile of
client time to the useful event. Two labels occurred with only one
path. That limits a comparison by runner.

Of the seven pairs where the direct client took longer, five still
favored direct loading on the guest clock. In `pair031`, the slowest
direct text case, the client saw the sandbox running at 49.29 seconds,
the guest took 60.22 seconds to transfer and the client saw the first
text at 108.92 seconds. The slowest direct tool case (`pair070`)
took 83.11 seconds, of which 69.54 elapsed before the client saw a
running sandbox.

### Read the measurements

The [timing fields](../README.md#read-the-timing-log) use seconds.
The CSV suffix `_s` marks times or durations. The suffix `_tps` marks
tokens per second. The `model` column identifies the CPU and `gpu`
identifies the GPU. The `service_start_s` column uses the platform
creation and start timestamps when available. It is distinct from
the client's `running_s`. The `first_delta_s` column gives server time
from prompt start to the first text or call fragment. For tool trials
`client_wall_s` includes the follow-up. A blank field means that a
measurement did not apply or was unavailable. Times in the CSV retain
up to six decimal places.

## Reproduce one pair

Follow the [client setup](../README.md#measure-a-fresh-sandbox). Use the
digest above. Test a text pair with these commands. Run the second
command after the first sandbox reaches a terminal state.

```sh
uv run --locked --project client client/probe.py "$DIGEST" text --uncached-file
uv run --locked --project client client/probe.py "$DIGEST" text
```

Use `tool` in place of `text` for a coding task. To repeat the full
schedule, follow the workload and storage columns of the trial file in
row order. The full schedule uses 120 billable sandboxes and about
4.01 TB of selected weight payload before retries. The one-pair
commands report the client times. The evaluation also collected the
guest [timing log](../README.md#read-the-timing-log) and resource
samples before stopping each sandbox.

## Separate pilot launches

Before the paired series we ran three successful checks on this
image. The file text check took 114.18 seconds and the direct tool
checks took 60.83 and 47.46 seconds. The last used the
[updated relay client](https://github.com/abatilo/blink/commit/548a9d852bdce6ed97d3c668977ca15c79d7a994). The pilots used different
workloads or collected extra diagnostics. We excluded them from
the 120 trials above.
