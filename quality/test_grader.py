import sys
from pathlib import Path

from fixtures import problems
from grader import Grader


def check(directory: Path) -> None:
    grader = Grader(directory)
    tasks = problems(directory, expanded=True)
    for problem in tasks:
        answer = problem["prompt"] + problem["canonical_solution"]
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
    print("All 164 canonical solutions passed and all 168 negative controls failed.")


if __name__ == "__main__":
    check(Path(sys.argv[1]))
