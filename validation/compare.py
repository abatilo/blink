import argparse
import json
from pathlib import Path

from positions import FILES


def compare(reference: Path, predictions: Path, *, sparse: bool = False) -> dict:
    first, second = (json.loads(line) for line in reference.read_bytes().splitlines())
    if first != second:
        raise ValueError("reference passes disagree")
    outputs = [json.loads(line) for line in predictions.read_bytes().splitlines()]
    matches = 0
    top_five = 0
    errors = []
    histories = ("history 0", "history 1") if sparse else FILES
    length = 5000 if sparse else 1000
    for history, expected, output in zip(histories, first, outputs, strict=True):
        if len(output) != length:
            raise ValueError(f"wrong count in {history}")
        rows = zip(
            expected["ids"], expected["top"], expected["scores"], output, strict=True
        )
        for index, (target, candidates, scores, actual) in enumerate(rows):
            if type(actual) is not int or not 0 <= actual < 248320:
                raise ValueError("invalid prediction")
            if actual in candidates:
                top_five += 1
            if target == actual:
                matches += 1
            else:
                errors.append(
                    {
                        "history" if sparse else "file": history,
                        "position": index,
                        "expected": target,
                        "actual": actual,
                        "margin": scores[0] - scores[1],
                    }
                )
    return {
        "count": matches + len(errors),
        "top_one": matches,
        "top_five": top_five,
        "disagreements": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("reference", type=Path)
    parser.add_argument("blink", type=Path)
    parser.add_argument("--sparse", action="store_true")
    arguments = parser.parse_args()
    result = compare(arguments.reference, arguments.blink, sparse=arguments.sparse)
    print(json.dumps(result))
    if result["top_one"] < 9990:
        raise SystemExit("top-one agreement below 99.9%")


if __name__ == "__main__":
    main()
