import argparse
import json
import random
from pathlib import Path

from fixtures import blink, chats, problems, tool_case
from grader import Grader


def valid_call(completion: dict, expected: dict) -> bool:
    if completion.get("finish_reason") != "tool_calls" or len(completion["calls"]) != 1:
        return False
    call = completion["calls"][0]
    actual = json.loads(call["arguments"])
    target = json.loads(expected["arguments"])
    return call["name"] == expected["name"] and json.dumps(
        actual, sort_keys=True
    ) == json.dumps(target, sort_keys=True)


def score(binary: Path, directory: Path, responses: Path) -> dict[str, dict[str, bool]]:
    cases = problems(directory)
    prompts = chats(cases)
    inputs = []
    for line, (chat, limit) in zip(
        responses.read_bytes().splitlines(), prompts, strict=True
    ):
        tokens = json.loads(line)["ids"]
        if not isinstance(tokens, list) or not 0 < len(tokens) <= limit:
            raise ValueError("invalid response length")
        if not all(type(token) is int and 0 <= token < 248320 for token in tokens):
            raise ValueError("invalid token")
        inputs.append({"ids": tokens, "tools": chat.get("tools", [])})
    completions = iter(blink(binary, "decode", inputs))
    grader = Grader(directory)
    coding = {}
    for case in cases:
        result = next(completions)
        coding[case["task_id"]] = result.get(
            "finish_reason"
        ) == "stop" and grader.passed(case, result["text"])
    calls = {}
    answers = {}
    tools = {}
    for index in range(100):
        _, _, call, answer = tool_case(index)
        first = next(completions)
        second = next(completions)
        key = f"tool/{index}"
        calls[key] = valid_call(first, call)
        answers[key] = (
            second.get("finish_reason") == "stop" and second["text"].strip() == answer
        )
        tools[key] = calls[key] and answers[key]
    return {"coding": coding, "tools": tools, "calls": calls, "answers": answers}


def paired(candidate: dict[str, bool], reference: dict[str, bool]) -> dict:
    if candidate.keys() != reference.keys() or len(reference) != 100:
        raise ValueError("paired benchmark requires the same 100 task IDs")
    differences = [candidate[key] - reference[key] for key in candidate]
    generator = random.Random(20261213)
    gains = sorted(sum(generator.choices(differences, k=100)) for _ in range(20000))
    return {
        "count": len(differences),
        "candidate": sum(candidate.values()),
        "reference": sum(reference.values()),
        "gain_points": sum(differences),
        "paired_bootstrap_95_points": [gains[499], gains[19499]],
        "candidate_only": [
            key for key in candidate if candidate[key] and not reference[key]
        ],
        "reference_only": [
            key for key in candidate if reference[key] and not candidate[key]
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("binary", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("reference", type=Path, nargs="?")
    arguments = parser.parse_args()
    candidate = score(arguments.binary, arguments.directory, arguments.candidate)
    if not arguments.reference:
        print(json.dumps(candidate))
        return
    reference = score(arguments.binary, arguments.directory, arguments.reference)
    print(
        json.dumps(
            {name: paired(rows, reference[name]) for name, rows in candidate.items()}
        )
    )


if __name__ == "__main__":
    main()
