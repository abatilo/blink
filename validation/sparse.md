# Compare sparse attention on fixed histories

On [two new histories](#check-new-histories-after-fixing-both-methods),
Blink matched the best token at 10,000 of 10,000 positions when PyTorch
used the same attention arithmetic. With masked attention in PyTorch it
matched 8,676. Only the first calculation met the 99.9% target.

We used a separate pair of histories to diagnose the differences and
develop the compact calculation. Those results follow first.

## Keep the inputs fixed

The [short histories](README.md) come from ten code review prompts.
We joined the first five lists of token IDs into one history of 5,000
tokens. We joined the other five into a second history. Neither engine
can change a later input by predicting a different token.

The first 2,051 positions in each history can attend to all previous
tokens and the current token. The next position completes group 513.
The model can keep only 512 complete groups of four. It also keeps the
current incomplete group. The test exercises 4,102 positions with dense
attention and 5,898 with sparse selection.

## Change one calculation at a time

The [evaluator](reference.py) reads all nine verified shards by tensor
name. It builds the selector from the index projections, averages each
complete group of four keys, and rotates each pooled key at the first
position in its group. Ties go to the earlier group. Future tokens stay
hidden. Both modes use these same decisions.

| PyTorch calculation | Dense matches | Sparse matches | Best token matches | Blink token in top five |
| --- | ---: | ---: | ---: | ---: |
| Masked, default | 3,638 | 5,189 | 8,827 | 9,794 |
| Fixed normalization order | 4,102 | 5,177 | 9,279 | 9,844 |
| Also compact the active keys | 4,102 | 5,897 | 9,999 | 10,000 |
| Also pad the last query tile, `--compact` | 4,102 | 5,898 | 10,000 | 10,000 |

The endpoints each used two identical passes of PyTorch 2.15.0.
The middle rows are single diagnostic passes. Blink used the same
[image](https://github.com/abatilo/blink/commit/0208cb735a4c61cc110422ce87fd8ee1d35f4ac8)
throughout. The server and CUDA kernels did not change.

1. The first discrepancy was at position 78 of the first history,
   before sparse selection. Even PyTorch changed 213 predictions on
   the 2,000 positions shared with the shorter prompts. Blink preserved
   those predictions. The first three blocks agreed across the PyTorch
   shapes. In block four, equal attention scores produced 122 different
   BF16 probabilities on the common prefixes. Summing the exponentials
   in 32 columns and reducing those columns in pairs restored all
   4,102 dense predictions.
2. Leaving zeroes in the matrix for skipped keys changed the positions
   of the remaining products in the sum. Packing active keys in
   chronological order and keeping the first eight entries of each
   probability row at zero reduced the differences to one. Computing
   the selector dot products one column at a time gave the same result.
3. The final query tile held eight rows instead of 96. The first
   difference in the attention output appeared in that tile in block
   four. At position 4,998 in the second history, Blink chose token 413
   and PyTorch chose 328. Padding the last tile to 96 rows changed 218
   BF16 values across the ten attention blocks and restored the last
   prediction. The padding never enters the model history.

A separate trace ran the published CUDA kernels and reloaded the
reference weights independently. It reproduced both prediction hashes.
With the compact calculation, the block inputs, updates and residuals
agreed after both stages of every block. All 3,200,000 expert choices
and all 58,980 sparse group selections agreed. These checks cover the
joined histories. They do not establish agreement for arbitrary prompts,
devices or PyTorch versions.

## Check new histories after fixing both methods

Before scoring a second pair of histories we froze the [inputs and both
calculations](https://github.com/abatilo/blink/commit/81ec017552242447b247e6044cccc66e1743b73c).
The first history contains 5,000 tokens from the sandbox client and
its tests. The second contains 5,000 tokens from the task evaluation
code. Each starts with a request for a code review. The tokenizer in
Blink and the checkpoint encoder produced the same input IDs.

| PyTorch calculation | Client code | Evaluation code | Dense matches | Sparse matches | Best token matches | Blink token in top five |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Masked, default | 4,403 | 4,273 | 3,599 | 5,077 | 8,676 | 9,736 |
| Compact | 5,000 | 5,000 | 4,102 | 5,898 | 10,000 | 10,000 |

The source columns divide the 10,000 positions by history. The dense
and sparse columns divide those same positions by attention type.
Two passes of each calculation in PyTorch 2.15.0
gave identical results. Blink produced identical output files at 256 and
1,024 tokens per chunk. Both tests used the same RTX PRO 6000 Blackwell.
We checked that the SHA-256 digests of the executable and CUDA kernels
matched those in the earlier image.

The compact calculation passed the 9,990-match threshold. The masked
calculation failed it. The first disagreement occurred at position 49
of the client history, before sparse selection. Of 1,324 disagreements,
88 involved a tie at the highest masked score. The median difference
between its two best scores on disagreements was 0.5. These differences
extend beyond tie breaking. The compact result shows agreement under a
particular numerical procedure. It does not establish that another
attention implementation will generate the same answers.

The checker uses the first maximum from `argmax` for the best token.
The first entry of `topk(5)` can be a different token with the same
score. The last column counts membership in that list of five tokens.

## Reproduce both comparisons

Use the [reference setup](README.md#reproduce-the-test) and a single
RTX PRO 6000 Blackwell. The first pair of inputs helped identify the
causes of disagreement. The second pair uses separate client and grading
source files. We fixed these histories before scoring them. Keep both
sets separate and apply the same threshold of 9,990 best-token matches
per 10,000 positions to each comparison.

```sh
uv run --locked --project validation validation/test_reference.py
python3 validation/positions.py target/debug/blink fixed.json
jq -c '[map(.ids) | add | {ids: .[:5000]}, {ids: .[5000:]}]' fixed.json > joined.json
python3 validation/positions.py target/debug/blink heldout.json --sparse
```

Set `name=joined` for the first pair. After checking both reports,
repeat this step and the comparisons with `name=heldout`. Each
`docker run` downloads the text weights again.

```sh
name=joined
case "$name" in
    joined) DIGEST=sha256:fea6e9745ff2d1a4094baca0b378c434709bd5628a950859c9c4340512f25a02 ;;
    heldout) DIGEST=sha256:672fcec8708525ad5614fc99c4f03cbcfe79768ac911fec8f964ad0d992f838f ;;
esac
jq -c '.[].ids' "$name.json" > "$name-ids.jsonl"
for chunk in 256 1024
do
  docker run --rm -i --gpus 1 "ghcr.io/abatilo/blink@$DIGEST" score --chunk="$chunk" \
    < "$name-ids.jsonl" > "$name-$chunk.jsonl"
done
cmp "$name-256.jsonl" "$name-1024.jsonl"
uv run --locked --project validation validation/reference.py "$SHARDS" "$name.json" --repeat 2 > "$name-masked.jsonl"
uv run --locked --project validation validation/reference.py "$SHARDS" "$name.json" --repeat 2 --compact > "$name-compact.jsonl"
```

Run each comparison separately. The checker writes its report before
returning a failure for agreement below 99.9%. The masked calculation
fails that threshold on both pairs of histories.

```sh
python3 validation/compare.py --sparse "$name-masked.jsonl" "$name-256.jsonl" > "$name-masked-report.json"
python3 validation/compare.py --sparse "$name-compact.jsonl" "$name-256.jsonl" > "$name-compact-report.json"
```

| File | SHA-256 |
| --- | --- |
| `joined.json` | `7463c9811d0065fac9090739d694d2179ea2f002365cc412ecbe1436290d0ff1` |
| `joined-masked.jsonl` | `a5a81073bff83d08074430ee9045d8d57cd0b7077beb4fe7b9c7302403fcd5ed` |
| `joined-compact.jsonl` | `f323b6b8c56456c7c0ab6d90bcbf4787a385f7884d007f29d898b9b4edfdeef9` |
| `joined-256.jsonl` and `joined-1024.jsonl` | `89408e18b068489d3cec4f9f89f5afda7a816584bfe5b971861db25dcf60435a` |
| `heldout.json` | `69e6fd984531cde3371e95536fae2114a936b4b44550a33ead8198846c29fbc7` |
| `heldout-masked.jsonl` | `8d4bf77c1c9471272a276c9b7b48f3d7c95ec678e33041aac965a9cf9e92617d` |
| `heldout-compact.jsonl` | `df1f29d86da7ddd6c909379ce4ca8df89e66e1903d5fe3126bb30054f5409740` |
| `heldout-256.jsonl` and `heldout-1024.jsonl` | `0410020e84bee8b8a062d12303dd033855d5e615b944be9b2377203847384b00` |
