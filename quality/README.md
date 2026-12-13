# Paired coding and tool evaluation

Read the [results and disagreements](results.md) and the
[FP8 reference instructions](reference.md).

Compare one greedy response per task from two models. Use the same 300
histories, reasoning disabled, with no sampling, retries or answer selection.
Score coding and tool use separately. Keep these cases out of tuning.

- **Coding** uses the first 100 [HumanEval problems](https://github.com/openai/human-eval/tree/b9453e8f1865df0a0057a1383767caa400acfbcf).
  Each task has a 768-token budget. Accept a single Python code block
  or plain Python. Require a complete function and all supplied tests to
  pass. The grader supplies the prompt's helpers and removes the stub.
  The prompt format, subset and interpreter differ from standard HumanEval.
- **Tools** uses 100 synthetic tasks. Each task offers two read-only
  functions. Require one exact function name and typed argument within
  128 tokens. Supply the canonical history to both models for the second
  turn and require the exact value or error code within 96 tokens. The
  combined score requires both passes. The two component scores measure
  failures independently. The grader never executes a requested tool.
  Use the [sandbox client](../client) to test a live conversation.

## Prepare and verify the grader

From the repository root, install uv and the Rust toolchain. Use a
disposable environment without credentials. The grader checks both file
digests. It runs generated code only in a fresh instance of Python for
WebAssembly. The instance has no preopened directories or inherited
environment. It has a 160 MiB memory limit, a 12 billion fuel limit and
no blocking waits. A trap, missing success marker or extra stdout fails
the task. Do not run generated Python directly.

```sh
cargo build --locked
work=$(mktemp -d)
curl -fLsS https://raw.githubusercontent.com/openai/human-eval/b9453e8f1865df0a0057a1383767caa400acfbcf/data/HumanEval.jsonl.gz -o "$work/HumanEval.jsonl.gz"
curl -fLsS https://github.com/vmware-labs/webassembly-language-runtimes/releases/download/python%2F3.12.0%2B20231211-040d5a6/python-3.12.0.wasm -o "$work/python-3.12.0.wasm"
uv run --locked --project quality quality/test_grader.py "$work"
python3 quality/fixtures.py target/debug/blink "$work" "$work/prompts.jsonl"
```

Expect 164 passing canonical solutions and 168 failing controls. The
fixture generator checks a digest of all inputs and output budgets against
the IDs verified with Qwen's encoder. The longest total budget is 1,153
tokens. Each line contains only the prompt IDs and the output limit.

## Generate and score

Pass the prompts to `blink predict` in the CI image on the GPU. Set
`DIGEST` to the published digest, including `sha256:`. Use a new
sequence for each input. Preserve the order and terminal token. The
reference must write one JSON object per line with an `ids` array of
generated tokens under the same rules.

```sh
docker run --rm -i --gpus 1 "ghcr.io/abatilo/blink@$DIGEST" predict < "$work/prompts.jsonl" > "$work/candidate.jsonl"
uv run --locked --project quality quality/evaluate.py target/debug/blink "$work" "$work/candidate.jsonl" "$work/reference.jsonl"
```

Omit the reference path for per-task pass flags. With both files the
report gives pass counts, disagreement IDs and a 95% percentile interval
for the difference in percentage points. It resamples 100 paired tasks
20,000 times with a fixed seed. These intervals describe variation across
the supplied tasks. A low number of disagreements and repeated tool
templates limit their use for predicting results on new tasks. A
zero-width interval cannot establish general equivalence.

## Expand an inconclusive comparison

Keep the first 100 tasks in each category as the primary comparison.
The expanded set appends the remaining 64 HumanEval tasks, then both
turns for tool tasks 100 through 199. The first 300 histories and their
budgets stay identical. The longest total budget becomes 1,227 tokens.

1. Add `--expanded` to the `fixtures.py` command. Give the output a new name.
2. Generate predictions for all 564 histories with the same settings.
   When the reference uses batches, start a new batch after line 300.
   To reuse an existing primary run, generate only lines 301 through 564
   and append those responses to a copy of the primary predictions.
3. Add `--expanded` to the `evaluate.py` command and pass the two expanded
   files. Expect 164 paired coding tasks and 200 paired tool tasks.
4. Report both sample sizes and both sets of results. A second look at
   the data makes the expanded interval descriptive.
