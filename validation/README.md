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

The evaluator uses dense attention up to 2,048 tokens. It cannot verify
the sparse selector used for longer contexts. Routing ties go to the
lower expert index. The evaluator rounds head logits to BF16 and uses the
first maximum for token ties. The report gives the difference between the
two highest reference logits for each disagreement.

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
