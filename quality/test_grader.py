import argparse
from pathlib import Path

from fixtures import mbpp, problems
from grader import Grader


def check(directory: Path, reviewed: bool) -> None:
    grader = Grader(directory)
    tasks = mbpp(directory) if reviewed else problems(directory, expanded=True)
    for problem in tasks:
        answer = problem["canonical_solution"]
        if not reviewed:
            answer = problem["prompt"] + answer
        assert grader.passed(problem, "```python\n" + answer + "\n```"), problem[
            "task_id"
        ]
        broken = f"def {problem['entry_point']}(*args, **kwargs): raise ValueError"
        assert not grader.passed(problem, broken), problem["task_id"]
    for code in (
        "raise SystemExit(0)",
        "while True: pass",
        "import time; time.sleep(10)",
        "data = bytearray(256 << 20)",
    ):
        assert not grader.passed(tasks[0], code)
    print(
        f"All {len(tasks)} canonical solutions passed and all {len(tasks) + 4} negative controls failed."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--mbpp", action="store_true")
    arguments = parser.parse_args()
    check(arguments.directory, arguments.mbpp)
