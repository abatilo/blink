import argparse
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

HUMAN_EVAL = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
FUNCTIONS = (
    ("read_file", "Read a package file.", "path", "string"),
    ("lookup_symbol", "Look up a symbol definition.", "name", "string"),
    ("get_issue", "Read an issue.", "number", "integer"),
    ("lookup_mirror", "Find a mirror by postal code.", "postal_code", "string"),
    ("get_job", "Inspect a build job.", "job_id", "integer"),
)


def verified(path: Path, digest: str) -> bytes:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"wrong checksum for {path.name}")
    return content


def problems(directory: Path) -> list[dict]:
    data = verified(directory / "HumanEval.jsonl.gz", HUMAN_EVAL)
    rows = list(map(json.loads, gzip.decompress(data).splitlines()))
    if [row["task_id"] for row in rows] != [f"HumanEval/{i}" for i in range(164)]:
        raise ValueError("unexpected HumanEval tasks")
    return rows[:100]


def definition(index: int) -> dict:
    name, description, field, kind = FUNCTIONS[index]
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {field: {"type": kind}},
                "required": [field],
                "additionalProperties": False,
            },
        },
    }


def tool_case(index: int) -> tuple[dict, dict, dict, str]:
    seed, family = divmod(index, len(FUNCTIONS))
    tag = hashlib.sha256(f"blink-{index}".encode()).hexdigest()[:8]
    label, value, request, result = (
        (
            "package file",
            f"packages/app-{seed}/package.json",
            "scripts.test",
            f"node tests/{tag}.mjs",
        ),
        ("symbol", f"parse_record_{seed}", "source file", f"src/{tag}.rs"),
        ("issue", 75001 + seed, "target branch", f"fix/{tag}"),
        ("mirror at postal code", str(75001 + seed), "mirror name", f"mirror-{tag}"),
        ("build job", 9300 + seed, "failing test", f"test_{tag}"),
    )[family]
    name, _, field, _ = FUNCTIONS[family]
    other = (family + 1 + seed % 4) % 5
    tools = [definition(family), definition(other)]
    if seed % 2:
        tools.reverse()
    instruction = (
        f"Use one tool to inspect the {label} {value}. "
        f"Return only the {request} as plain text. "
        "On error, return only the error code."
    )
    user = {"role": "user", "content": instruction}
    call = {
        "name": name,
        "arguments": json.dumps({field: value}, separators=(",", ":")),
    }
    assistant = {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "id": "call_1", "function": call}],
    }
    payload = {"scripts": {"test": result}} if family == 0 else {request: result}
    if seed % 5 == 4:
        result = f"ERR_{tag.upper()}"
        payload = {"error": {"code": result, "message": "Resource unavailable"}}
    reply = {"role": "tool", "tool_call_id": "call_1", "content": json.dumps(payload)}
    question = {"messages": [user], "tools": tools}
    follow_up = {"messages": [user, assistant, reply], "tools": tools}
    return question, follow_up, call, result


def chats(tasks: list[dict]) -> list[tuple[dict, int]]:
    prompts = []
    for task in tasks:
        instruction = (
            "Complete this Python function. Return one Python code block with the full "
            "function, signature, imports and any required helpers. Omit examples and prose.\n\n"
        )
        user = {"role": "user", "content": instruction + task["prompt"]}
        prompts.append(({"messages": [user]}, 768))
    for index in range(100):
        question, follow_up, _, _ = tool_case(index)
        prompts.extend([(question, 128), (follow_up, 96)])
    return prompts


def blink(binary: Path, command: str, inputs: list[dict]) -> list[dict]:
    data = "".join(json.dumps(row) + "\n" for row in inputs)
    raw = subprocess.check_output([binary.resolve(), command], input=data.encode())
    results = [json.loads(line) for line in raw.splitlines()]
    if len(results) != len(inputs):
        raise ValueError(f"missing responses from blink {command}")
    return results


def inputs(binary: Path, directory: Path) -> bytes:
    prompts = chats(problems(directory))
    encoded = blink(binary, "encode", [chat for chat, _ in prompts])
    records = []
    for prompt, (_, budget) in zip(encoded, prompts, strict=True):
        row = {"ids": prompt["ids"], "max_tokens": budget}
        records.append(json.dumps(row, separators=(",", ":")) + "\n")
    return "".join(records).encode()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    payload = inputs(arguments.binary, arguments.directory)
    if (
        hashlib.sha256(payload).hexdigest()
        != "13f4145a13458cf3966abbe6906d4cab6117e87e0545e9b34a8670c305138d0c"
    ):
        raise ValueError("prompt IDs or output budgets differ from the fixed histories")
    arguments.output.write_bytes(payload)
