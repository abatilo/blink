# Compare next-token predictions

The test uses ten code-review prompts. Each contains 1,000 token IDs from
a fixed Git revision. The test supplies every input ID to both engines.
A different prediction at one position cannot change later inputs.

The [PyTorch evaluator](reference.py) checks all nine file digests and
opens named tensors with Safetensors. It implements the four residual
streams, phrase lookup, gated recurrence, causal attention and routed
experts. It rounds NVFP4 activation groups explicitly. It makes no calls
to Blink and uses none of Blink's device offsets or CUDA code. Its
[architecture reference](https://github.com/huggingface/transformers/blob/2f1c5dc47ad0f1e3f3456cd6925f070258a54f0b/src/transformers/models/qwen4_moe/modeling_qwen4_moe.py)
and [calibration contract](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/blob/79ff2f57e1debb9133b79db88fccacb63019268c/README.md)
define the intended model. This is a second implementation of that model.
It does not measure the quality of the original checkpoint.

The short test uses dense attention. The [sparse comparison](sparse.md)
extends the evaluator to 5,000 tokens and checks the effect of operation
order. Routing ties go to the lower expert index. The evaluator rounds
head logits to BF16 and uses the first maximum for token ties. The report
gives the difference between the two highest reference logits for each
disagreement.

## Reproduce the test

Use a checkout that includes the Git history. Install uv and the Rust
toolchain. Use a Linux x86-64 GPU host with enough memory for the reference
and [verified local checkpoint shards](../model/README.md). Set
`SHARDS` to their directory. Set `DIGEST` to the CI image digest.

1. Create the fixed histories from the repository root. The script compares the token IDs with a digest from the Python encoder.

```sh
cargo build --locked
python3 validation/positions.py target/debug/blink fixed.json
jq -c '.[].ids' fixed.json > ids.jsonl
```

2. Run two passes of the evaluator on the same GPU.

```sh
uv run --locked --project validation validation/reference.py "$SHARDS" fixed.json --repeat 2 > reference.jsonl
```

3. Run the published image. This command downloads the public text weights again.

```sh
docker run --rm -i --gpus 1 "ghcr.io/abatilo/blink@$DIGEST" score < ids.jsonl > blink.jsonl
```

4. Compare the predictions. The command rejects missing rows and differences between reference passes. It exits with a failure if the two engines agree at fewer than 9,990 positions.

```sh
python3 validation/compare.py reference.jsonl blink.jsonl > agreement.json
jq 'del(.disagreements)' agreement.json
```

## Results on one RTX PRO 6000 Blackwell

Blink [6465408](https://github.com/abatilo/blink/commit/64654087bd0e6f84e727e09b56e0f5b9fe054d41)
matched the highest-scoring token at all 10,000 positions with PyTorch
2.15.0. The evaluator processed the ten histories together. Blink
processed them separately. Both passes of the evaluator agreed on all
five candidates and their scores. A second sandbox reproduced the
reference file byte for byte.

| File | SHA-256 |
| --- | --- |
| `fixed.json` | `d9fe009889cab8d8b90f256e883af2ed2c25b91000e79e059be6bfa5ad204ec6` |
| `reference.jsonl` | `6972018483a4d5891c5612b4df5663f5f8c2a7d2cb249587fb30d37186741bda` |
| `blink.jsonl` | `5f5d5f0ab4cf367cb39121d8ae92d68963b7af037dc7542afd1bfa8e4b283bba` |

The image for this run was
`ghcr.io/abatilo/blink@sha256:b28e67cdb0faf9088bc22c134a0bcd740e9a538b6588eee58be131e45f2eff4b`.
The history suite helped identify and correct rounding differences. Use
the [coding and tool evaluation](../quality) to assess task quality.

Keep the reference batch shape and software versions fixed. With the same
inputs and checkpoint, PyTorch 2.9.1 agreed with PyTorch 2.15.0 at 8,625
positions. Blink also agreed with 2.9.1 at 8,625 positions. Running the
first history alone under 2.15.0 agreed with the batched run at 875
of its 1,000 positions. Small changes in reduction order can affect routing
and later predictions.

The [prompt chunk comparison](prefill.md) repeats this agreement test on
two later builds. It also checks the generated IDs and initial scores
at 2,051 and 2,052 tokens and across five chunk sizes at 8,192 tokens.

### Additional GPU checks

These were one-off diagnostics. They used the compiled kernels from
published images through the CUDA driver. The commands above reproduce
the prediction comparison only.

- On [0a8f18a](https://github.com/abatilo/blink/commit/0a8f18a1deadd39cbcceae0b4aca1b5fbab89acb),
  ten more histories of 1,000 random ordinary token IDs matched the
  reference at all 10,000 positions. The generator made 10,000 calls to
  `randrange(248044)` on a single Python `random.Random(670315)` instance.
- On the first fixed history, all 248,320,000 vocabulary scores matched.
  The trace also compared intermediate outputs, expert choices and the
  30 final recurrent states. Expert 193 in layer 11 never appeared
  in the ten fixed histories. A separate test routed eight inputs through
  each of the 256 experts in each of 40 layers. The 41,943,040 intermediate and
  167,772,160 final values matched the unpacked calculation.
- On 6465408, an 8,192-token retrieval prompt produced 61,410 queries
  that needed sparse selection. A PyTorch check used the queries and
  keys from Blink and accumulated the 128 columns in order with
  `addcmul_` in FP32. All 78,612,480 eligible scores matched. Sorting by
  decreasing score with smaller group IDs first reproduced every selection.

The last check isolates the selector. It does not validate the entire
long-context model. A general FP32 matrix multiply on the same queries and
keys changed the selected set for three queries. In zero-based numbering
these were position 5,952 at layer 35 and positions 7,403 and 7,906 at
layer 23. Each involved a tie or a difference smaller than 0.000002 at
the cutoff. Replaying the earlier parallel sum changed four selections
and reproduced the earlier final scores. Both builds returned the correct
seven-digit answer.

## Inspect generated tokens

Use `blink decode` on the generated tokens from either engine. Supply
one JSON object per line with `ids` and, for function calls, the original
`tools` array. Include the terminal token. The decoder uses the same
UTF-8 handling, reasoning filter and argument validation as chat.

```sh
echo '{"ids":[19,248046]}' | target/debug/blink decode
```

The output contains the text `4`, the finish reason `stop` and no calls.
An unfinished turn returns no executable calls. A malformed sequence
produces an error for that row so that later trials can still be scored.
