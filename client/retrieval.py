import argparse
import hashlib
import json
import random
import sys
import time
from dataclasses import asdict

from cwsandbox import CWSandboxError
from openai import BadRequestError, OpenAI, OpenAIError
from probe import generate
from sandbox import connect, launch

WINDOWS = (131072, 262144, 524288, 1048576)
DEPTHS = (5, 25, 50, 75, 95)
BUDGET = 16


def build_records(numbers: list[int]) -> list[str]:
    return [
        f"Batch{number:07} | build id {value} | verified\n"
        for number, value in enumerate(numbers)
    ]


def project(window: int, seed: int) -> tuple[str, str]:
    if window < 512 or window > WINDOWS[-1] or not 0 <= seed < 20:
        raise ValueError("invalid project case")
    count, padding = divmod(window - BUDGET - 222, 22)
    generator = random.Random(725983 + seed)
    chosen = generator.randrange(4)
    numbers = generator.sample(range(1_000_000, 10_000_000), count + 5)
    names = generator.sample(range(1000, 10000), 4)
    lines = build_records(numbers[5:])
    files = [
        (5, f'current/app.toml | service = "svc-{names[chosen]}"\n'),
        (16, f'archive/app.toml | service = "svc-{names[chosen - 1]}"\n'),
        (93, f"archive/svc-{names[chosen]}.toml | build_id = {numbers[4]}\n"),
    ]
    for index, name in enumerate(names):
        record = f"current/svc-{name}.toml | build_id = {numbers[index]}\n"
        files.append((25 + index * 19, record))
    for depth, record in sorted(files, reverse=True):
        lines.insert(count * depth // 100, record)
    text = (
        "The following excerpt contains project files and build records. Files under archive/ are obsolete.\n"
        + "".join(lines)
        + " x" * (1 + padding)
        + "\nFind the service in current/app.toml and look up its build_id in the corresponding current service file. Ignore obsolete files. Reply with the seven digits only."
    )
    return text, str(numbers[chosen])


def records(window: int, seed: int, depth: int) -> tuple[str, str]:
    if window not in WINDOWS or depth not in DEPTHS or not 0 <= seed < 20:
        raise ValueError("invalid retrieval case")
    count, padding = divmod(window - BUDGET - 81, 22)
    generator = random.Random(100 * seed + depth)
    numbers = generator.sample(range(1_000_000, 10_000_000), count + 1)
    answer = str(numbers.pop())
    lines = build_records(numbers)
    lines.insert(
        count * depth // 100, f"LavenderCanary | build id {answer} | verified\n"
    )
    text = (
        "The following lines list build IDs for a software project. Each line has a unique build name.\n"
        + "".join(lines)
        + " x" * (1 + padding)
        + "\nWhat is the build ID for LavenderCanary? Reply with the seven digits only."
    )
    return text, answer


def reject_overflow(client: OpenAI, messages: list[dict]) -> None:
    try:
        stream = client.chat.completions.create(
            model="blink",
            messages=messages,
            stream=True,
            max_completion_tokens=BUDGET + 1,
        )
    except BadRequestError as error:
        if "prompt and completion exceed context window" in str(error):
            return
        raise
    stream.close()
    raise ValueError("one token over the limit was accepted")


def measure(
    client: OpenAI, window: int, seed: int, depth: int | None, check_limit: bool
) -> dict:
    if depth is None:
        text, expected = project(window, seed)
    else:
        text, expected = records(window, seed, depth)
    messages = [{"role": "user", "content": text}]
    if check_limit:
        reject_overflow(client, messages)
    timing, reply = generate(
        client,
        messages,
        time.monotonic(),
        key=f"retrieval-{seed}-{depth}",
        limit=BUDGET,
    )
    if timing.prompt_tokens + BUDGET != window or timing.cached_tokens:
        raise ValueError("wrong prompt length or unexpected prefix reuse")
    return {
        "window": window,
        "seed": seed,
        "case": "project" if depth is None else "retrieval",
        "depth_percent": depth,
        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "rejected_overflow": check_limit,
        "correct": reply["content"].strip() == expected,
        **asdict(timing),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("digest")
    parser.add_argument("--window", choices=WINDOWS, type=int, default=WINDOWS[0])
    parser.add_argument("--seed", choices=range(20), type=int, required=True)
    case = parser.add_mutually_exclusive_group()
    case.add_argument("--project", action="store_true")
    case.add_argument("--depth", choices=DEPTHS, type=int)
    parser.add_argument("--timeout", type=int, default=1200)
    args = parser.parse_args()
    depths = (args.depth,) if args.project or args.depth else DEPTHS
    options = [f"--context={args.window}", "--chunk=1024"]
    passed = True
    with (
        launch(args.digest, options, timeout=args.timeout) as (sandbox, start),
        connect(sandbox, start + args.timeout) as client,
    ):
        for index, depth in enumerate(depths):
            result = measure(client, args.window, args.seed, depth, index == 0)
            print(json.dumps({"digest": args.digest, **result}), flush=True)
            passed = passed and result["correct"]
    if not passed:
        raise SystemExit("incorrect retrieval")


if __name__ == "__main__":
    try:
        main()
    except (CWSandboxError, OpenAIError, OSError, RuntimeError, ValueError) as error:
        print(f"retrieval failed: {type(error).__name__}", file=sys.stderr)
        sys.exit(1)
