import argparse
import json
import random
from pathlib import Path

from fixtures import batches, blink, chats, parse_suite, tool_case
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


def score(
    binary: Path, directory: Path, responses: Path, suite: str
) -> dict[str, dict[str, bool]]:
    cases = batches(directory, suite)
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
    calls = {}
    answers = {}
    tools = {}
    for tasks, indices in cases:
        for case in tasks:
            result = next(completions)
            coding[case["task_id"]] = result.get(
                "finish_reason"
            ) == "stop" and grader.passed(case, result["text"])
        for index in indices:
            _, _, call, answer = tool_case(index)
            first = next(completions)
            second = next(completions)
            key = f"tool/{index}"
            calls[key] = valid_call(first, call)
            answers[key] = (
                second.get("finish_reason") == "stop"
                and second["text"].strip() == answer
            )
            tools[key] = calls[key] and answers[key]
    if not tools:
        return {"coding": coding}
    return {"coding": coding, "tools": tools, "calls": calls, "answers": answers}


def paired(candidate: dict[str, bool], reference: dict[str, bool]) -> dict:
    count = len(reference)
    if candidate.keys() != reference.keys() or count not in (100, 164, 200, 256):
        raise ValueError("paired benchmark requires the same complete set of task IDs")
    differences = [candidate[key] - reference[key] for key in candidate]
    generator = random.Random(20261213)
    gains = sorted(sum(generator.choices(differences, k=count)) for _ in range(20000))

    def points(gain: int) -> float:
        return 100 * gain / count

    return {
        "count": count,
        "candidate": sum(candidate.values()),
        "reference": sum(reference.values()),
        "gain_points": points(sum(differences)),
        "paired_bootstrap_95_points": [points(gains[499]), points(gains[19499])],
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
    arguments = parse_suite(parser)
    candidate = score(
        arguments.binary, arguments.directory, arguments.candidate, arguments.suite
    )
    if not arguments.reference:
        print(json.dumps(candidate))
        return
    reference = score(
        arguments.binary, arguments.directory, arguments.reference, arguments.suite
    )
    print(
        json.dumps(
            {name: paired(rows, reference[name]) for name, rows in candidate.items()}
        )
    )


if __name__ == "__main__":
    main()
