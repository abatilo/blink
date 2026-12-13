import argparse
import hashlib
import json
import subprocess
from pathlib import Path

REVISION = "84e020627e5214ced953de58f8ba1844c87f8a5e"
FILES = (
    "src/engine.rs",
    "src/gpu.rs",
    "src/chat.rs",
    "src/output.rs",
    "src/tools.rs",
    "src/server.rs",
    "cuda/experts.cuh",
    "cuda/attention.cuh",
    "src/loader.rs",
    "src/tokenizer.rs",
)
SHA256 = "d9fe009889cab8d8b90f256e883af2ed2c25b91000e79e059be6bfa5ad204ec6"


def examples(binary: Path) -> bytes:
    prompts = []
    for name in FILES:
        source = subprocess.check_output(
            ["git", "show", f"{REVISION}:{name}"],
            cwd=Path(__file__).resolve().parent.parent,
        ).decode()
        messages = [
            {"role": "system", "content": "You are an experienced code reviewer."},
            {
                "role": "user",
                "content": f"Review {name}. Explain one concrete risk in this code and how to test it.\n\n{source}",
            },
        ]
        prompts.append(json.dumps({"messages": messages}) + "\n")
    encoded = subprocess.check_output(
        [binary.resolve(), "encode"], input="".join(prompts).encode()
    )
    rows = [
        {"path": name, "ids": json.loads(line)["ids"][:1000]}
        for name, line in zip(FILES, encoded.splitlines(), strict=True)
    ]
    payload = json.dumps(rows, separators=(",", ":")).encode()
    if hashlib.sha256(payload).hexdigest() != SHA256:
        raise ValueError("token IDs differ from the pinned Python encoder")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_bytes(examples(args.binary))


if __name__ == "__main__":
    main()
