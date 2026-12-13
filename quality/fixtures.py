import argparse
import ast
import gzip
import hashlib
import json
import subprocess
from pathlib import Path

HUMAN_EVAL = "b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef"
MBPP = "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"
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


def problems(directory: Path, expanded: bool = False) -> list[dict]:
    data = verified(directory / "HumanEval.jsonl.gz", HUMAN_EVAL)
    rows = list(map(json.loads, gzip.decompress(data).splitlines()))
    if [row["task_id"] for row in rows] != [f"HumanEval/{i}" for i in range(164)]:
        raise ValueError("unexpected HumanEval tasks")
    return rows if expanded else rows[:100]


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


def mbpp(directory: Path) -> list[dict]:
    data = verified(directory / "sanitized-mbpp.json", MBPP)
    tasks = []
    for row in sorted(json.loads(data), key=lambda item: item["task_id"]):
        number = row["task_id"]
        if not 11 <= number <= 510 or number == 123:
            continue
        identifier = f"MBPP/{number}"
        tests = "\n".join(row["test_list"])
        imports = "\n".join(row["test_imports"])
        names = {
            node.id
            for node in ast.walk(ast.parse(tests, identifier))
            if isinstance(node, ast.Name)
        }
        (entry,) = [
            node
            for node in ast.parse(row["code"], identifier).body
            if isinstance(node, ast.FunctionDef) and node.name in names
        ]
        signature = f"def {entry.name}({ast.unparse(entry.args)}):"
        tasks.append(
            {
                "task_id": identifier,
                "prompt": f"{signature}\n    {row['prompt'].strip()!r}\n",
                "entry_point": entry.name,
                "canonical_solution": row["code"],
                "test": f"{imports}\n{tests}\n\ndef check(candidate):\n    assert callable(candidate)\n",
            }
        )
    if len(tasks) != 256:
        raise ValueError("unexpected number of MBPP tasks")
    return tasks


def parse_suite(parser: argparse.ArgumentParser) -> argparse.Namespace:
    group = parser.add_mutually_exclusive_group()
    parser.set_defaults(suite="primary")
    for suite in ("expanded", "mbpp"):
        group.add_argument(
            "--" + suite, dest="suite", action="store_const", const=suite
        )
    return parser.parse_args()


def batches(directory: Path, suite: str) -> list[tuple[list[dict], range]]:
    if suite == "mbpp":
        return [(mbpp(directory), range(0))]
    if suite not in ("primary", "expanded"):
        raise ValueError("unknown evaluation suite")
    tasks = problems(directory, expanded=suite == "expanded")
    result = [(tasks[:100], range(100))]
    if len(tasks) > 100:
        result.append((tasks[100:], range(100, 200)))
    return result


def chats(cases: list[tuple[list[dict], range]]) -> list[tuple[dict, int]]:
    prompts = []
    for coding, tools in cases:
        for task in coding:
            instruction = (
                "Complete this Python function. Return one Python code block with the full "
                "function, signature, imports and any required helpers. Omit examples and prose.\n\n"
            )
            user = {"role": "user", "content": instruction + task["prompt"]}
            prompts.append(({"messages": [user]}, 768))
        for index in tools:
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


def inputs(binary: Path, directory: Path, suite: str) -> bytes:
    prompts = chats(batches(directory, suite))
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
    arguments = parse_suite(parser)
    payload = inputs(arguments.binary, arguments.directory, arguments.suite)
    expected = {
        "primary": "13f4145a13458cf3966abbe6906d4cab6117e87e0545e9b34a8670c305138d0c",
        "expanded": "b8197a27a4e8c6a62f2740bb334164f8c9e463ca0c3a75cb2a1c04e2e0831501",
        "mbpp": "2d1d534993d6f6761c3746c4247405d84ab3adac28ee06f32b4019ad0b26471b",
    }[arguments.suite]
    if hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("prompt IDs or output budgets differ from the fixed histories")
    arguments.output.write_bytes(payload)
