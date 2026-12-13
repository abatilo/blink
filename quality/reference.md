# Generate the official FP8 responses

Use the [official FP8 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e)
with a separate GPU environment. The reference measures the effect of
using this checkpoint and its engine together. To test the arithmetic of
Blink on the same weights, use the [NVFP4 comparison](../validation).

1. Follow the [grader setup](README.md#prepare-and-verify-the-grader) to
   create the prompt file and set `work`.
2. Download all 33 Safetensors files from the linked revision. Verify
   each file against its published SHA-256. Expect 60,165,780,266 bytes.
   Copy `config.json`, `model.safetensors.index.json`, `tiktoken.model` and
   `tokenizer_config.json` from that revision into the same directory.
   Set `FP8` to that directory.
3. Use a separate Linux x86-64 environment with Python 3.12, a CUDA driver
   and a C compiler. Install the [vLLM build](https://wheels.vllm.ai/58278924a4cff1ab6389818995d9d6c6c8d87fe5/vllm-0.35.0rc1.dev907%2Bg58278924a-cp311-abi3-manylinux_2_28_x86_64.whl)
   for [5827892](https://github.com/vllm-project/vllm/commit/58278924a4cff1ab6389818995d9d6c6c8d87fe5).
   The reference run used PyTorch 2.14.0, Transformers 5.27.1 and
   Triton 3.8.0. It requested eight CPU cores, 60 GiB of host memory
   and one RTX PRO 6000 Blackwell. The compiler targeted glibc 2.36.
   Blink ships none of the reference packages.
4. Generate the response file from the verified prompt IDs. Keep the
   model's tokenizer disabled. The input already includes all chat
   delimiters. Explicit stop IDs preserve terminal tokens in the output.
   Use different paths for the primary and expanded responses when
   running both.

```sh
cat > "$work/reference.py" <<'PY'
import json
import sys
from pathlib import Path

from vllm import LLM, SamplingParams


def main() -> None:
    model, prompts, output = sys.argv[1:]
    rows = [json.loads(line) for line in Path(prompts).read_bytes().splitlines()]
    if len(rows) not in (300, 564):
        raise ValueError("expected the primary or expanded histories")
    engine = LLM(
        model=model,
        skip_tokenizer_init=True,
        enforce_eager=True,
        max_model_len=2048,
        enable_prefix_caching=False,
        max_num_batched_tokens=4096,
        max_num_seqs=16,
        language_model_only=True,
        enable_flashinfer_autotune=False,
        seed=1226,
        gpu_memory_utilization=0.9,
        generation_config="vllm",
        trust_remote_code=False,
    )
    with Path(output).open("x") as file:
        for group in (rows[:300], rows[300:]):
            for index in range(0, len(group), 16):
                batch = group[index : index + 16]
                inputs = [{"prompt_token_ids": row["ids"]} for row in batch]
                settings = [
                    SamplingParams(
                        temperature=0.0,
                        max_tokens=row["max_tokens"],
                        detokenize=False,
                        stop_token_ids=[248044, 248046],
                    )
                    for row in batch
                ]
                results = engine.generate(
                    inputs, sampling_params=settings, use_tqdm=False
                )
                for row, result in zip(batch, results, strict=True):
                    if result.prompt_token_ids != row["ids"]:
                        raise ValueError("prompt changed")
                    tokens = list(result.outputs[0].token_ids)
                    if not 0 < len(tokens) <= row["max_tokens"]:
                        raise ValueError("invalid length")
                    if len(tokens) < row["max_tokens"] and tokens[-1] not in (
                        248044,
                        248046,
                    ):
                        raise ValueError("missing stop token")
                    print(json.dumps({"ids": tokens}, separators=(",", ":")), file=file)


if __name__ == "__main__":
    main()
PY
HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn \
  python "$work/reference.py" "$FP8" "$work/prompts.jsonl" "$work/reference.jsonl"
```

The engine may log a tokenizer warning in this mode. Each request
provides the prompt and stop IDs directly. Check the process exit code
and response count before scoring.
