# Rebuild the release manifest

Blink reads the [published checkpoint](https://huggingface.co/local-inference-lab/Qwen4-35B-A3B-NVFP4/tree/79ff2f57e1debb9133b79db88fccacb63019268c) at the revision in `checkpoint.json`. The publisher labels this checkpoint a work in progress. The manifest selects the language model and output head. All offsets and lengths are byte counts. All end offsets are exclusive.

## Verify the original files

Run the following commands in the repository root. The first command downloads all nine files, including the unused tensors. It checks each full file against its published SHA-256 and verifies each header. Allow space in memory for the largest shard. The command writes a digest for each 16 MiB block in span order. Each span starts a new block.

```sh
cargo run --locked --release -- index > /tmp/blink-sha256.txt
xxd -r -p /tmp/blink-sha256.txt | cmp - model/sha256.bin
```

A successful comparison prints nothing. The 2,002 digests cover 33,421,621,788 bytes. A 128 MiB HTTP request can carry eight complete blocks. The final block of each span can be shorter.

## Verify the GPU layout

Put the nine original files or their exact header prefixes in one directory. Keep the original filenames. Include the eight-byte length field in each prefix. Pass that directory to the layout generator.

```sh
python3 model/layout.py /path/to/shards | cmp - model/offsets.bin
```

The generator checks header digests, duplicate names, bounds, shapes, types and text spans. It writes one little-endian 64-bit offset per tensor in the order of the fields in `cuda/weights.cuh`. Blink adds the address of the GPU allocation to each offset. A successful comparison prints nothing.

## Check the transfers on an RTX PRO 6000

Run `/blink load` inside the image for the direct path. Run `/blink load --file` to stage the same bytes in a temporary file before copying them to the GPU. The file path needs at least 34 GB of writable temporary space. Both commands copy the complete payload back from GPU memory for a second hash check after reporting load time.

The [transfer measurements](transfer.md) use `--workers=32`, `--range-mib=128` and `--slot-mib=8` for the file comparison. These are the defaults. Use `--range-mib=64` for the original configuration. The direct path uses 256 MiB of pinned host buffers. Smaller buffers can transfer a partial block before its hash is available. A failed check discards the attempt before the model becomes usable.

## Check the tokenizer

Put `tiktoken.model` and `tokenizer_config.json` from the pinned revision in the same directory. Run the following command from the repository root.

```sh
python3 model/vocabulary.py /path/to/tokenizer | cmp - model/vocabulary.bin
```

The generator verifies both source hashes and stores each token as one length byte followed by its bytes in vocabulary order. The image carries the resulting 248,320 entries and the [upstream license](LICENSE).

The reference IDs in `chat.jsonl` came from the checkpoint's `Qwen4ChatEncoder.render_tokens` with `reasoning_effort="off"` and `add_generation_prompt=True`. The `encode` command accepts a JSON object with messages and optional tools per line. It emits token IDs and the rendered prompt. Run it on the fixtures without a GPU.

```sh
cargo run --locked -- encode < model/chat.jsonl
```
