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
SPARSE_REVISION = "0208cb735a4c61cc110422ce87fd8ee1d35f4ac8"
SPARSE_FILES = (
    (
        "client/probe.py",
        "client/sandbox.py",
        "client/retrieval.py",
        "client/test_stream.py",
        "README.md",
    ),
    (
        "quality/fixtures.py",
        "quality/evaluate.py",
        "quality/grader.py",
        "quality/test_grader.py",
        "quality/README.md",
        "quality/results.md",
    ),
)
SPARSE_SHA256 = "69e6fd984531cde3371e95536fae2114a936b4b44550a33ead8198846c29fbc7"


def source(revision: str, name: str) -> str:
    return subprocess.check_output(
        ["git", "show", f"{revision}:{name}"],
        cwd=Path(__file__).resolve().parent.parent,
    ).decode()


def sparse_prompts() -> list[list[dict[str, str]]]:
    prompts = []
    for files in SPARSE_FILES:
        text = "Review this Python code and its tests. Identify one concrete defect and propose a regression test.\n"
        for name in files:
            text += f"\n{name}\n{source(SPARSE_REVISION, name)}"
        prompts.append([{"role": "user", "content": text}])
    return prompts


def dense_prompts() -> list[list[dict[str, str]]]:
    return [
        [
            {"role": "system", "content": "You are an experienced code reviewer."},
            {
                "role": "user",
                "content": f"Review {name}. Explain one concrete risk in this code and how to test it.\n\n{source(REVISION, name)}",
            },
        ]
        for name in FILES
    ]


def examples(binary: Path, *, sparse: bool = False) -> bytes:
    prompts = sparse_prompts() if sparse else dense_prompts()
    requests = "".join(json.dumps({"messages": history}) + "\n" for history in prompts)
    encoded = subprocess.check_output(
        [binary.resolve(), "encode"], input=requests.encode()
    )
    lines = encoded.splitlines()
    if sparse:
        rows = [{"ids": json.loads(line)["ids"][:5000]} for line in lines]
        digest = SPARSE_SHA256
    else:
        rows = [
            {"path": name, "ids": json.loads(line)["ids"][:1000]}
            for name, line in zip(FILES, lines, strict=True)
        ]
        digest = SHA256
    payload = json.dumps(rows, separators=(",", ":")).encode()
    if sparse:
        payload += b"\n"
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("token IDs differ from the pinned Python encoder")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sparse", action="store_true")
    args = parser.parse_args()
    args.output.write_bytes(examples(args.binary, sparse=args.sparse))


if __name__ == "__main__":
    main()
