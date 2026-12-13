# Qwen4 task results

Blink passed 94 of the first 100 coding tasks. The official FP8 model
passed 97. Both models passed all 100 tool tasks.

Blink ran the pinned [NVFP4 checkpoint](../model) with
[code at f30caef](https://github.com/abatilo/blink/commit/f30caef42be258958f6103d9de86567f0527b5fd)
on a single RTX PRO 6000 Blackwell Server Edition. The
[FP8 run](reference.md) used vLLM on a separate GPU of the same class.
The results compare two checkpoints and two engines together. The
[same-checkpoint test](../validation) checks implementation fidelity.

## Paired results

The target was a lower 95% confidence bound of at least −2 percentage
points in each category. The difference is Blink minus FP8. We used a
paired bootstrap with 20,000 draws, resampling whole tasks and keeping
both tool turns together.

| Sample | Task | Blink | FP8 | Difference in points | 95% interval |
| --- | --- | ---: | ---: | ---: | ---: |
| Primary | Coding | 94/100 | 97/100 | −3.00 | −7.00 to 0.00 |
| Primary | Tool | 100/100 | 100/100 | 0.00 | 0.00 to 0.00 |
| Expanded | Coding | 150/164 | 153/164 | −1.83 | −4.88 to +1.22 |
| Expanded | Tool | 200/200 | 200/200 | 0.00 | 0.00 to 0.00 |

Coding remains inconclusive. The expanded estimate is within two points,
but neither interval rules out a larger loss. Tool use met the numeric
criterion in both samples. Both models also passed every call and answer
check separately.

## Coding disagreements

We replayed a small example against both generated solutions for each
disagreement. Only the model named in the second column passed it.

| HumanEval task | Passed | Example | Expected |
| ---: | --- | --- | --- |
| 32 | FP8 | Find a root for coefficients `[-10, -2]`. | −5 within 0.0001 |
| 76 | FP8 | Is 1 a simple power of 1? | `True` |
| 93 | FP8 | Encode `"TEST"`. | `"tgst"` |
| 118 | Blink | Find an interior vowel in `"ba"`. | `""` |
| 127 | FP8 | Intersect `(1, 2)` with itself and test for prime length. | `"NO"` |
| 134 | FP8 | Is the last letter in `"A"` a word on its own? | `True` |
| 147 | Blink | Count qualifying triples for `n = 5`. | 1 |

The first three disagreements occurred in the primary sample. Both models
failed tasks 75, 91, 97, 101, 108, 120, 130, 132 and 145. Blink reached
the 768-token limit on 130 and 132. We counted both attempts as failures.
All other Blink attempts and all FP8 attempts ended at a stop token.

## What the tests cover

The [evaluation instructions](README.md) specify the prompts, token
budgets and grading rules. Every input used the same token IDs in both
engines. Each model made one greedy attempt. Neither received task tests,
retry feedback or a selection of candidate answers.

The primary sample includes the first 100 HumanEval tasks and 100
synthetic tool tasks. The expanded sample keeps those results and adds
the remaining 64 HumanEval tasks and 100 more tool tasks. We fixed both
input files before scoring either model. The samples overlap. Treat the
second interval as descriptive.

We ran the code tests in isolated WebAssembly instances. The grader
accepted all 164 canonical solutions and rejected 168 negative controls.
The prompt, interpreter and grading rules differ from standard HumanEval.

A tool pass requires the correct function and typed arguments in one
turn and an exact answer in the next. Each model receives the same
canonical call history for the second turn. The tools cover five families
of requests, including failures. Repeated templates limit the variety.
A zero-width interval means no differences appeared in these pairs.
It cannot show that the models agree on every possible tool interaction.

## Reproduce the HumanEval and tool comparison

Use the following digest for Blink. Follow the [grader instructions](README.md)
and the [FP8 recipe](reference.md). Set `DIGEST` to the part after `@`.

```text
ghcr.io/abatilo/blink@sha256:34e6e8284546a56c792ecd4a587ddf730d1babefc655470a0986b5673e43a8fe
```

The [individual observations](observations.csv) give one row per task.
Each binary score is 1 for a pass and 0 for a failure. The four columns
for the individual tool turns are empty for coding tasks.

The first 300 prompt records include both turns for each primary tool task.
The expanded file has 564 records. The response digests below hash only
the generated token IDs, including any stop token. Convert the original
prediction files with `jq -c '.ids'` and pipe the output to `sha256sum`.
Each array occupies one line with a trailing newline.

| Model | Records | Output tokens | SHA-256 |
| --- | ---: | ---: | --- |
| Blink | 300 | 21,929 | `73fd0edaa2ddeb578e1320bec46f4ccc8d2df8e47ab06e467c313db92af089d1` |
| FP8 | 300 | 22,336 | `51a3fcb1761697b22b2b83ab1d320bbc482ec0740a6f67f1cabf4d0c782e9066` |
| Blink | 564 | 41,353 | `45e3d5986b50341503ad3b71d2b4c55f1e075c90e23f5c54e4004105cac2137e` |
| FP8 | 564 | 41,997 | `585c325d57644728b90f951d30fd5f98b077528f6a7fa6c9ad1e5217932637bd` |

## Check a separate set of Python tasks

On [Mostly Basic Python Problems](README.md#check-a-separate-set-of-python-tasks)
(MBPP), Blink passed 188 of 256 and FP8 passed 189.
The paired difference was −0.39 percentage points.
The 95% interval was −3.13 to +2.34 points.
The interval allows a loss of more than two points.
We added this separate test after the expanded HumanEval comparison.
We did not pool the two datasets.

| Outcome | Tasks |
| --- | ---: |
| Both passed | 183 |
| Only Blink passed | 5 |
| Only FP8 passed | 6 |
| Both failed | 62 |

The [task records](mbpp.csv) give the scores, output lengths and stop
conditions for each disagreement and each matching outcome. Blink
reached the 768-token budget on tasks 138 and 440. FP8 reached the limit on task 286.
We counted all truncated responses as failures.

Before either run, we excluded task 123 because the published solution
exhausted the interpreter budget. The isolated grader accepted the
other 256 published solutions and rejected all 260 negative controls.
Both models received the same 21,104 prompt tokens in total.
The SHA-256 digest of the prompt file was
`2d1d534993d6f6761c3746c4247405d84ab3adac28ee06f32b4019ad0b26471b`.

We used [Blink at 0208cb7](https://github.com/abatilo/blink/commit/0208cb735a4c61cc110422ce87fd8ee1d35f4ac8)
and the [FP8 reference](reference.md) on separate RTX PRO 6000
sandboxes. The following digest identifies the Blink image for MBPP.

```text
ghcr.io/abatilo/blink@sha256:fea6e9745ff2d1a4094baca0b378c434709bd5628a950859c9c4340512f25a02
```

Use the same one-array-per-line method above for the response hashes.

| Model | Records | Output tokens | SHA-256 |
| --- | ---: | ---: | --- |
| Blink | 256 | 21,740 | `3fda60a827490dc1cc01e0429b17fb656bc5cb5019702653a7c2b2d68f51b0d4` |
| FP8 | 256 | 21,159 | `b979c8728fc89627434bba306fb6027f26e12998f8843c759f60f8ea3202142a` |

With weights resident, Blink generated a median of 50.7 tokens per
second. For each response we divided the number of tokens after the
first by the elapsed seconds after prompt processing. The median
response contained 61 tokens. These timings include the first
score check in `blink predict`. They exclude network delivery.

## Resources during coding

The Blink run requested eight CPU cores and 20 GiB of host memory. The
model used the default 131,072-token cache and 256-token prompt chunks.
A one-minute sample during the primary coding tasks gave these readings.
The driver was 615.71.09.

| Measurement | Value |
| --- | ---: |
| GPU memory in use at all 120 half-second samples | 38,641 of 97,887 MiB |
| GPU utilization, minimum / median / maximum | 98% / 100% / 100% |
| GPU power, minimum / median / maximum | 151.77 / 167.98 / 188.65 W |
| Host memory high-water mark through the last sample | 904.03 MiB |
| CPU time during the sample, including the sampler | 59.88 seconds |

The host readings came from the sandbox control group. The GPU readings
came from `nvidia-smi`. Peaks between samples can be higher.
