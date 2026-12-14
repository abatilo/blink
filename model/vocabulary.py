import base64
import hashlib
import json
import sys
from pathlib import Path


def read(path: Path, expected: str) -> bytes:
    contents = path.read_bytes()
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"unexpected digest for {path.name}")
    return contents


def vocabulary(directory: Path) -> bytes:
    model = read(
        directory / "tiktoken.model",
        "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    )
    config = read(
        directory / "tokenizer_config.json",
        "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    )
    tokens = []
    for line in model.splitlines():
        encoded, rank = line.split()
        if int(rank) != len(tokens):
            raise ValueError("unexpected token order")
        tokens.append(base64.b64decode(encoded, validate=True))
    if len(tokens) != 248044:
        raise ValueError("unexpected number of ranks")
    special = json.loads(config)["added_tokens_decoder"]
    for index in range(len(tokens), 248320):
        name = special.get(str(index), {}).get("content", f"<|reserved_token_{index}|>")
        tokens.append(name.encode())
    return b"".join(bytes([len(token)]) + token for token in tokens)


if __name__ == "__main__":
    sys.stdout.buffer.write(vocabulary(Path(sys.argv[1])))
