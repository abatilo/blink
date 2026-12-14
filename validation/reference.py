import argparse
import hashlib
import json
import math
import sys
from collections.abc import Iterator
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor
from torch.nn import functional

BF16 = torch.bfloat16
FP8 = torch.float8_e4m3fn
MANIFEST = Path(__file__).resolve().parent.parent / "model" / "checkpoint.json"


def load(directory: Path) -> dict[str, Tensor]:
    weights = {}
    for shard in json.loads(MANIFEST.read_bytes())["shards"]:
        path = directory / shard["name"]
        with path.open("rb") as source:
            if hashlib.file_digest(source, "sha256").hexdigest() != shard["sha256"]:
                raise ValueError(f"invalid digest for {path.name}")
        with safe_open(path, framework="pt", device="cpu") as tensors:
            for name in sorted(tensors.keys()):
                if name.startswith(("model.language_model.", "lm_head.")):
                    key = name.removeprefix("model.language_model.")
                    if key in weights:
                        raise ValueError(f"duplicate tensor {key}")
                    weights[key] = tensors.get_tensor(name).cuda()
    if len(weights) != 124352:
        raise ValueError("incomplete checkpoint")
    return weights


def normalize(values: Tensor, weight: Tensor) -> Tensor:
    scaled = functional.rms_norm(values.float(), (values.size(-1),), eps=1e-6)
    return (scaled * (1 + weight.float())).to(BF16)


def rotate(values: Tensor, stride: int = 1) -> Tensor:
    positions = torch.arange(values.size(1), device=values.device).float() * stride
    powers = torch.arange(32, device=values.device).float() / 32
    angles = torch.outer(positions, 1 / (1e7**powers)).repeat(1, 2)[None, :, None]
    part = values[..., :64]
    swapped = torch.cat([-part[..., 32:], part[..., :32]], -1)
    result = part * angles.cos().to(BF16) + swapped * angles.sin().to(BF16)
    return torch.cat([result, values[..., 64:]], -1)


def normalized_scores(scores: Tensor) -> Tensor:
    numerators = torch.exp(scores - scores.amax(-1, keepdim=True))
    padding = (-scores.size(-1)) % 32
    blocks = functional.pad(numerators, (0, padding)).unflatten(-1, (-1, 32))
    totals = blocks[..., 0, :].clone()
    for block in blocks.unbind(-2)[1:]:
        totals.add_(block)
    while totals.size(-1) > 1:
        lower, upper = totals.chunk(2, dim=-1)
        totals = lower + upper
    return (numerators / totals).to(BF16)


def compact_attention(scores: Tensor, mask: Tensor, values: Tensor) -> Tensor:
    batch, length, heads, _ = values.shape
    positions = torch.arange(length, device=values.device, dtype=torch.int32)
    invalid = mask.expand(batch, 1, length, length)
    indices = (
        torch.where(invalid, length, positions)
        .topk(min(2051, length), largest=False, sorted=True)
        .values
    )
    unused = indices == length
    indices = indices.masked_fill(unused, 0).long()
    selected = scores.gather(-1, indices.expand_as(scores[..., :2051]))
    probabilities = normalized_scores(selected.masked_fill_(unused, -torch.inf))
    queries = 96
    padding = (0, 0, 0, (-length) % queries)
    indices = functional.pad(indices[:, 0], padding)
    probabilities = functional.pad(probabilities, padding)
    weights = probabilities.unflatten(1, (heads, -1)).permute(0, 3, 1, 2, 4)
    batches = torch.arange(batch, device=values.device)[:, None, None]
    products = []
    leading = 8
    trailing = (-(weights.size(-1) + leading)) % 16
    for start in range(0, length, queries):
        region = slice(start, start + queries)
        taken = values[batches, indices[:, region]].permute(0, 1, 3, 2, 4)
        coefficients = functional.pad(
            weights[:, region].contiguous(), (leading, trailing)
        )
        vectors = functional.pad(taken.contiguous(), (0, 0, leading, trailing))
        products.append((coefficients @ vectors).flatten(2, 3))
    return torch.cat(products, dim=1)[:, :length]


def activation_groups(values: Tensor, scale: Tensor) -> Tensor:
    groups = values.float().unflatten(-1, (-1, 16))
    maxima = groups.abs().amax(-1, keepdim=True)
    local = (maxima / (6 * scale)).clamp(max=448).to(FP8).float()
    normalized = groups / (local * scale).clamp_min(1e-30)
    absolute = normalized.abs()
    magnitude = torch.zeros_like(absolute)
    for threshold, upper, inclusive in (
        (0.25, 0.5, False),
        (0.75, 1, True),
        (1.25, 1.5, False),
        (1.75, 2, True),
        (2.5, 3, False),
        (3.5, 4, True),
        (5, 6, False),
    ):
        mask = absolute >= threshold if inclusive else absolute > threshold
        magnitude.masked_fill_(mask, upper)
    return (magnitude * normalized.sign() * local).flatten(-2)


class Reference:
    def __init__(self, weights: dict[str, Tensor], *, compact: bool = False) -> None:
        self.weights = weights
        self.compact = compact
        device = next(iter(weights.values())).device
        positive = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=device)
        codes = torch.cat([positive, -positive])
        byte = torch.arange(256, device=device)
        self.pairs = codes[torch.stack([byte % 16, byte // 16], dim=1)]

    def unpack(self, packed: Tensor, scales: Tensor) -> Tensor:
        values = self.pairs.index_select(0, packed.flatten().int())
        return (values.view(*scales.shape, 16) * scales.float().unsqueeze(-1)).flatten(
            -2
        )

    def linear(self, name: str, values: Tensor) -> Tensor:
        weight = self.weights[name + ".weight"]
        if weight.dtype == BF16:
            return functional.linear(values, weight)
        scales = self.weights[name + ".weight_scale"]
        if weight.dtype == FP8:
            groups = weight.float().view(*scales.shape, 32)
            decoded = groups * torch.exp2(scales.float() - 127).unsqueeze(-1)
            return functional.linear(values, decoded.flatten(-2).to(BF16))
        if weight.dtype != torch.uint8:
            raise ValueError(f"unexpected projection {name}")
        calibration = self.weights[name + ".input_scale"]
        global_scale = self.weights[name + ".weight_scale_2"] * calibration
        inputs = activation_groups(values, calibration)
        product = functional.linear(inputs, self.unpack(weight, scales))
        return (product * global_scale).to(BF16)

    def mix(self, prefix: str, residual: Tensor) -> Tensor:
        weights = self.weights[prefix + ".hc_norm.weight"].view(4, 2048)
        return normalize(residual, weights)

    def compress(self, prefix: str, normalized: Tensor) -> Tensor:
        down = functional.silu(
            self.linear(prefix + ".input_mix_weight_down", normalized.flatten(-2)) / 4
        )
        gate = self.linear(prefix + ".input_mix_weight_up", down).sigmoid()
        return (gate.view_as(normalized) * normalized).mean(-2)

    def phrases(self, tokens: Tensor, residual: Tensor) -> Tensor:
        prefix = "layers.1.ple."
        embedding = prefix + "ple_embedding."
        multipliers = self.weights[embedding + "layer_multipliers"]
        offsets = self.weights[embedding + "ngram_heads_offsets"]
        sizes = self.weights[embedding + "ngram_heads_vocab_sizes"]
        history = functional.pad(tokens, (2, 0), value=248044)
        previous = history[:, 1:-1]
        bigram = (tokens * multipliers[0]) ^ (previous * multipliers[1])
        prior = torch.where(previous != 248044, history[:, :-2], 248044)
        trigram = bigram ^ (prior * multipliers[2])
        hashes = torch.stack([bigram, trigram], dim=-1).repeat_interleave(8, -1)
        rows = hashes % sizes + offsets
        table = embedding + "ngram_embedding."
        vectors = residual.new_empty((*tokens.shape, 16, 128))
        shard_ids = rows // 1250028
        for shard in shard_ids.unique().tolist():
            mask = shard_ids == shard
            indices = rows[mask] % 1250028
            name = table + "shard_" + str(shard)
            codes = self.weights[name + ".weight"][indices]
            scales = (
                self.weights[name + ".weight_scale"]
                .view(torch.uint8)[indices]
                .view(FP8)
            )
            vectors[mask] = (
                self.unpack(codes, scales) * self.weights[table + "weight_scale_2"]
            ).to(BF16)
        values = vectors.flatten(-2)

        def normalized(source: Tensor, role: str) -> Tensor:
            weight = self.weights[prefix + "norm_" + role + ".weight"].view(4, -1)
            return normalize(source.view_as(residual), weight)

        key = normalized(self.linear(prefix + "key_proj", values), "key")
        query = normalized(residual, "query")
        similarity = (key * query).sum(-1, keepdim=True) / math.sqrt(2048)
        gate = (similarity.abs().clamp_min(1e-6).sqrt() * similarity.sign()).sigmoid()
        gated = gate * self.linear(prefix + "value_proj", values).unsqueeze(-2)
        signal = normalized(gated, "conv").flatten(-2).transpose(1, 2)
        kernel = self.weights[prefix + "conv1d.weight"].float()
        convolution = functional.conv1d(
            signal.float(), kernel, groups=8192, padding=9, dilation=3
        )
        update = functional.silu(convolution[:, :, : tokens.size(1)]).to(BF16)
        return residual + (gated + update.transpose(1, 2).reshape_as(residual))

    def recurrent(self, prefix: str, values: Tensor) -> Tensor:
        batch, length = values.shape[:2]
        projection = self.linear(prefix + ".in_proj_qkv", values)
        output_gate = self.linear(prefix + ".in_proj_z", values).float().sigmoid()
        rate = self.linear(prefix + ".in_proj_a", values).float()
        strength = self.linear(prefix + ".in_proj_b", values).sigmoid().float()
        decay = (
            -self.weights[prefix + ".A_log"].float().exp()
            * functional.softplus(rate + self.weights[prefix + ".dt_bias"])
        ).exp()
        kernel = self.weights[prefix + ".conv1d.weight"].float()
        conv = functional.conv1d(
            projection.transpose(1, 2).float(), kernel, groups=8192, padding=3
        )
        heads = functional.silu(conv[:, :, :length].transpose(1, 2)).to(BF16).float()
        query, key, value = heads.view(batch, length, 64, 128).split(
            (16, 16, 32), dim=2
        )

        def unit(vector: Tensor) -> Tensor:
            inverse = torch.rsqrt(vector.square().sum(-1, keepdim=True) + 1e-6)
            return (vector * inverse).repeat_interleave(2, dim=2)

        query = unit(query) / math.sqrt(128)
        key = unit(key)
        memory = torch.zeros((batch, 32, 128, 128), device=values.device)
        results = []
        for index in range(length):
            active = key[:, index, :, :, None]
            memory = memory * decay[:, index, :, None, None]
            estimate = (memory * active).sum(dim=2)
            update = strength[:, index, :, None] * (value[:, index] - estimate)
            memory = memory + active * update[:, :, None, :]
            results.append((memory * query[:, index, :, :, None]).sum(dim=2))
        result = torch.stack(results, dim=1).to(BF16)
        scale = self.weights[prefix + ".norm.weight"]
        normalized = (
            functional.rms_norm(result.float(), (128,), eps=1e-6).to(BF16) * scale
        )
        output = (normalized.flatten(-2) * output_gate).to(BF16)
        return self.linear(prefix + ".out_proj", output)

    def attention_mask(self, prefix: str, values: Tensor) -> Tensor:
        batch, length, _ = values.shape
        positions = torch.arange(length, device=values.device)
        causal = positions[None, :] > positions[:, None]
        groups = length // 4
        if groups <= 512:
            return causal
        projection = self.linear(prefix + ".indexer.index_qk_proj", values)
        queries, keys = projection.split([512, 128], dim=-1)
        queries = queries.unflatten(-1, (4, 128))
        queries = rotate(
            normalize(queries, self.weights[prefix + ".indexer.q_layernorm.weight"])
        )
        keys = keys[:, : groups * 4].unflatten(1, (groups, 4))
        pooled = keys.float().mean(2, keepdim=True).to(BF16)
        keys = rotate(
            normalize(pooled, self.weights[prefix + ".indexer.k_layernorm.weight"]),
            stride=4,
        )
        scores = torch.einsum(
            "bthd,bgd->bthg", queries.float(), keys.squeeze(2).float()
        )
        importance = scores.relu().sum(2) / math.sqrt(128)
        complete = (positions[:, None] + 1) // 4
        eligible = torch.arange(groups, device=values.device) < complete
        importance.masked_fill_(~eligible, -torch.inf)
        selected = importance.argsort(dim=-1, descending=True, stable=True)[..., :512]
        skipped = eligible.expand(batch, -1, -1).clone()
        skipped.scatter_(-1, selected, False)
        suppressed = functional.pad(
            skipped.repeat_interleave(4, dim=-1), (0, length % 4)
        )
        return (causal | suppressed).unsqueeze(1)

    def attention(self, prefix: str, values: Tensor) -> Tensor:
        query, gate = (
            self.linear(prefix + ".q_proj", values)
            .unflatten(-1, (16, 512))
            .chunk(2, -1)
        )
        key = self.linear(prefix + ".k_proj", values).unflatten(-1, (2, 256))
        value = self.linear(prefix + ".v_proj", values).unflatten(-1, (2, 256))
        query = rotate(normalize(query, self.weights[prefix + ".q_norm.weight"]))
        key = rotate(normalize(key, self.weights[prefix + ".k_norm.weight"]))
        keys = key.repeat_interleave(8, dim=2).float()
        scores = torch.einsum("bthd,bshd->bhts", query.float(), keys) / 16
        mask = self.attention_mask(prefix, values)
        if self.compact:
            result = compact_attention(scores, mask, value)
        else:
            probabilities = scores.masked_fill_(mask, -torch.inf).softmax(-1).to(BF16)
            result = torch.einsum(
                "bhts,bshd->bthd", probabilities, value.repeat_interleave(8, dim=2)
            )
        return self.linear(prefix + ".o_proj", (result * gate.sigmoid()).flatten(-2))

    def expert(self, prefix: str, values: Tensor) -> Tensor:
        gate = functional.silu(self.linear(prefix + ".gate_proj", values))
        return self.linear(
            prefix + ".down_proj", gate * self.linear(prefix + ".up_proj", values)
        )

    def experts(self, prefix: str, inputs: Tensor) -> Tensor:
        values = inputs.flatten(0, 1)
        router = self.linear(prefix + ".gate", values).float()
        chosen = router.argsort(dim=-1, descending=True, stable=True)[:, :8]
        scores = router.gather(1, chosen).softmax(-1).to(BF16)
        outputs = values.new_empty((len(values), 8, 2048))
        indices = chosen.flatten().argsort(stable=True)
        counts = chosen.flatten().bincount(minlength=256).tolist()
        for expert, assignments in enumerate(indices.split(counts)):
            if not len(assignments):
                continue
            rows = assignments // 8
            projected = self.expert(f"{prefix}.experts.{expert}", values[rows])
            outputs[rows, assignments % 8] = projected
        shared = self.expert(prefix + ".shared_expert", values)
        gate = self.linear(prefix + ".shared_expert_gate", values).sigmoid()
        combined = (outputs * scores.unsqueeze(-1)).sum(1) + gate * shared
        return combined.view_as(inputs)

    def forward(self, tokens: Tensor) -> Tensor:
        if tokens.ndim != 2 or not 1 <= tokens.size(1) <= 5000:
            raise ValueError("the reference requires 1 to 5000 positions per sequence")
        embeddings = self.weights["embed_tokens.weight"][tokens]
        residual = embeddings.unsqueeze(-2).expand(-1, -1, 4, -1)
        for layer in range(40):
            prefix = f"layers.{layer}."
            if layer == 1:
                residual = self.phrases(tokens, residual)
            for stage in ("attn", "mlp"):
                connection = prefix + stage + "_hyper_connection"
                normalized = self.mix(connection, residual)
                hidden = self.compress(connection, normalized)
                injection = (
                    2
                    * (
                        self.linear(
                            connection + ".block_inject_weight", normalized.flatten(-2)
                        )
                        / 4
                    ).sigmoid()
                )
                if stage == "mlp":
                    update = self.experts(prefix + "mlp", hidden)
                elif layer % 4 == 3:
                    update = self.attention(prefix + "self_attn", hidden)
                else:
                    update = self.recurrent(prefix + "linear_attn", hidden)
                residual = residual + (update.unsqueeze(-2) * injection.unsqueeze(-1))
            if layer % 4 == 3:
                print("completed", layer + 1, "blocks", flush=True, file=sys.stderr)
        mixed = self.mix("hyper_connection_mixer", residual)
        return self.compress("hyper_connection_mixer", mixed)

    def predictions(self, ids: list[list[int]]) -> Iterator[dict]:
        tokens = torch.tensor(ids, device="cuda", dtype=torch.long)
        hidden = self.forward(tokens)
        for sequence in hidden:
            logits = self.linear("lm_head", sequence).float()
            if not logits.isfinite().all():
                raise ValueError("nonfinite logit")
            best = logits.argmax(dim=-1)
            scores, indices = logits.topk(5, dim=-1)
            yield {
                "ids": best.tolist(),
                "top": indices.tolist(),
                "scores": scores.tolist(),
            }


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("input", type=Path)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--compact", action="store_true")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cudnn.allow_tf32 = False
    examples = json.loads(args.input.read_bytes())
    model = Reference(load(args.directory), compact=args.compact)
    print("loaded", len(model.weights), "tensors", file=sys.stderr, flush=True)
    for _ in range(args.repeat):
        output = list(model.predictions([example["ids"] for example in examples]))
        print(json.dumps(output, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
