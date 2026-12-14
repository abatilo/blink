import hashlib
import json
import math
import struct
import sys
from pathlib import Path


def unique(pairs: list[tuple]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate key")
    return result


def inventory(directory: Path) -> dict:
    checkpoint = json.loads(Path(__file__).with_name("checkpoint.json").read_bytes())
    widths = {"BF16": 2, "F32": 4, "I64": 8, "F8_E4M3": 1, "U8": 1}
    selected = {}
    destination = 0
    for shard in checkpoint["shards"]:
        with (directory / shard["name"]).open("rb") as file:
            header = file.read(shard["header_bytes"])
        if hashlib.sha256(header).hexdigest() != shard["header_sha256"] or len(
            header
        ) != 8 + int.from_bytes(header[:8], "little"):
            raise ValueError(shard["name"])
        tensors = json.loads(header[8:], object_pairs_hook=unique)
        tensors.pop("__metadata__", None)
        spans = []
        cursor = 0
        for name, tensor in sorted(
            tensors.items(), key=lambda item: item[1]["data_offsets"]
        ):
            begin, end = tensor["data_offsets"]
            size = math.prod(tensor["shape"]) * widths[tensor["dtype"]]
            if begin != cursor or end - begin != size or size <= 0:
                raise ValueError(name)
            cursor = end
            if not name.startswith(("model.language_model.", "lm_head.")):
                continue
            name = name.removeprefix("model.language_model.")
            if name in selected or destination % widths[tensor["dtype"]]:
                raise ValueError(name)
            selected[name] = (tensor["dtype"], tensor["shape"], destination)
            destination += size
            start = len(header) + begin
            if spans and start == spans[-1][1]:
                spans[-1][1] += size
            else:
                spans.append([start, start + size])
        if cursor + len(header) != shard["bytes"] or spans != shard["spans"]:
            raise ValueError(shard["name"])
    return selected


def layout(tensors: dict) -> bytes:
    offsets = bytearray()

    def take(name: str, dtype: str, *shape: int) -> None:
        actual, dimensions, offset = tensors.pop(name)
        if actual != dtype or dimensions != list(shape):
            raise ValueError(f"{name} has type {actual} and shape {dimensions}")
        offsets.extend(struct.pack("<Q", offset))

    def mxfp8(name: str, rows: int, columns: int) -> None:
        take(name + ".weight", "F8_E4M3", rows, columns)
        take(name + ".weight_scale", "U8", rows, columns // 32)

    def mixer(name: str, inject: bool) -> None:
        take(name + ".hc_norm.weight", "F32", 8192)
        take(name + ".input_mix_weight_down.weight", "BF16", 256, 8192)
        take(name + ".input_mix_weight_up.weight", "BF16", 8192, 256)
        if inject:
            take(name + ".block_inject_weight.weight", "BF16", 4, 8192)

    take("embed_tokens.weight", "BF16", 248320, 2048)
    mixer("hyper_connection_mixer", False)
    mxfp8("lm_head", 248320, 2048)
    prefix = "layers.1.ple."
    take(prefix + "key_proj.weight", "BF16", 8192, 2048)
    take(prefix + "value_proj.weight", "BF16", 2048, 2048)
    for name in ("norm_key", "norm_query", "norm_conv"):
        take(prefix + name + ".weight", "F32", 8192)
    take(prefix + "conv1d.weight", "BF16", 8192, 1, 4)
    prefix += "ple_embedding."
    take(prefix + "layer_multipliers", "I64", 3)
    take(prefix + "ngram_heads_offsets", "I64", 16)
    take(prefix + "ngram_heads_vocab_sizes", "I64", 16)
    prefix += "ngram_embedding."
    take(prefix + "weight_scale_2", "F32", 1)
    for shard in range(128):
        take(f"{prefix}shard_{shard}.weight", "U8", 1250028, 64)
        take(f"{prefix}shard_{shard}.weight_scale", "F8_E4M3", 1250028, 8)

    for index in range(40):
        layer = f"layers.{index}."
        mixer(layer + "attn_hyper_connection", True)
        mixer(layer + "mlp_hyper_connection", True)
        if index % 4 == 3:
            prefix = layer + "self_attn."
            mxfp8(prefix + "q_proj", 8192, 2048)
            mxfp8(prefix + "k_proj", 512, 2048)
            mxfp8(prefix + "v_proj", 512, 2048)
            mxfp8(prefix + "indexer.index_qk_proj", 640, 2048)
            mxfp8(prefix + "o_proj", 2048, 4096)
            for name in (
                "q_norm",
                "k_norm",
                "indexer.q_layernorm",
                "indexer.k_layernorm",
            ):
                take(
                    prefix + name + ".weight",
                    "BF16",
                    128 if name.startswith("indexer") else 256,
                )
        else:
            prefix = layer + "linear_attn."
            for name, rows in (("qkv", 8192), ("z", 4096), ("a", 32), ("b", 32)):
                mxfp8(prefix + "in_proj_" + name, rows, 2048)
            mxfp8(prefix + "out_proj", 2048, 4096)
            take(prefix + "conv1d.weight", "BF16", 8192, 1, 4)
            take(prefix + "norm.weight", "BF16", 128)
            take(prefix + "A_log", "BF16", 32)
            take(prefix + "dt_bias", "BF16", 32)
        prefix = layer + "mlp."
        take(prefix + "gate.weight", "BF16", 256, 2048)
        take(prefix + "shared_expert_gate.weight", "BF16", 1, 2048)
        projections = [("gate", 512, 2048), ("up", 512, 2048), ("down", 2048, 512)]
        for name, rows, columns in projections:
            mxfp8(prefix + "shared_expert." + name + "_proj", rows, columns)
        for expert in range(256):
            for name, rows, columns in projections:
                projection = f"{prefix}experts.{expert}.{name}_proj."
                take(projection + "weight", "U8", rows, columns // 2)
                take(projection + "weight_scale", "F8_E4M3", rows, columns // 16)
                take(projection + "weight_scale_2", "F32")
                take(projection + "input_scale", "F32")
    if tensors or len(offsets) != 124352 * 8:
        raise ValueError("incomplete text model")
    return bytes(offsets)


if __name__ == "__main__":
    sys.stdout.buffer.write(layout(inventory(Path(sys.argv[1]))))
