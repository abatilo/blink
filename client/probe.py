import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from cwsandbox import CWSandboxError
from openai import OpenAI, OpenAIError
from sandbox import connect, launch

TEXT = """The following records list build IDs for a software project. Each line has a unique build name.
Cobalt | build id 9351712 | verified
LavenderCanary | build id 5596566 | verified
Fern | build id 8783901 | verified
Marigold | build id 3425496 | verified
What is the build ID for LavenderCanary? Reply with the seven digits only."""
COMMAND = "node tests/orchid.mjs"
ERROR_CODE = "ERR_ORCHID_9341"
CASES = Path(__file__).resolve().parent.parent / "model" / "chat.jsonl"


@dataclass
class Timing:
    useful_seconds: float
    complete_seconds: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    content_chunks: int
    max_content_gap_seconds: float


def generate(
    client: OpenAI,
    messages: list[dict],
    start: float,
    *,
    tools: list[dict] | None = None,
    expect_call: bool = False,
    key: str = "probe",
    limit: int = 192,
) -> tuple[Timing, dict]:
    text = ""
    name = ""
    arguments = ""
    identifier = None
    finished = None
    useful = None
    usage = None
    previous = None
    gap = 0.0
    chunks = 0
    stream_id = None
    with client.chat.completions.create(
        model="blink",
        messages=messages,
        tools=tools,
        stream=True,
        stream_options={"include_usage": True},
        prompt_cache_key=key,
        temperature=0,
        max_completion_tokens=limit,
    ) as stream:
        for event in stream:
            now = time.monotonic()
            if stream_id is None:
                stream_id = event.id
            if event.id != stream_id:
                raise ValueError("stream ID changed")
            if event.usage:
                usage = event.usage
            if not event.choices:
                continue
            if finished or len(event.choices) != 1:
                raise ValueError("unexpected additional choice")
            choice = event.choices[0]
            if choice.delta.content:
                chunks += 1
                text += choice.delta.content
                if previous is not None:
                    gap = max(gap, now - previous)
                previous = now
                if not expect_call and useful is None and text.strip():
                    useful = now
            for call in choice.delta.tool_calls or []:
                if not expect_call or call.index != 0 or call.function is None:
                    raise ValueError("unexpected tool call")
                if call.id:
                    if identifier or call.type != "function":
                        raise ValueError("invalid tool identity")
                    identifier = call.id
                if not identifier:
                    raise ValueError("missing tool ID")
                name += call.function.name or ""
                arguments += call.function.arguments or ""
            finished = choice.finish_reason
            if finished == "tool_calls":
                if not identifier or name != "read_file":
                    raise ValueError("expected a read_file call")
                if json.loads(arguments) != {"path": "package.json"}:
                    raise ValueError("requested file is outside the fixture")
                useful = time.monotonic()
    if finished != ("tool_calls" if expect_call else "stop") or useful is None:
        raise ValueError("no complete and useful response")
    if not usage or not usage.prompt_tokens_details:
        raise ValueError("missing usage")
    timing = Timing(
        useful - start,
        time.monotonic() - start,
        usage.prompt_tokens,
        usage.prompt_tokens_details.cached_tokens,
        usage.completion_tokens,
        chunks,
        gap,
    )
    reply = {"role": "assistant", "content": text or None}
    if expect_call:
        reply["tool_calls"] = [
            {
                "type": "function",
                "id": identifier,
                "function": {"name": name, "arguments": arguments},
            }
        ]
    return timing, reply


def probe(client: OpenAI, start: float, workload: str) -> dict:
    if workload == "text":
        messages = [{"role": "user", "content": TEXT}]
        timing, reply = generate(client, messages, start, limit=32)
        if reply["content"].strip() != "5596566" or timing.prompt_tokens != 128:
            raise ValueError("incorrect answer or prompt encoding")
        return {"text": asdict(timing)}
    fixture = json.loads(CASES.read_text().splitlines()[3])
    messages = fixture["messages"]
    tools = fixture["tools"]
    failure = workload == "tool-error"
    if failure:
        messages[0]["content"] += (
            " If the file cannot be read, reply with only the error code from read_file."
        )
    timing, reply = generate(client, messages, start, tools=tools, expect_call=True)
    messages.append(reply)
    payload = (
        {"error": {"code": ERROR_CODE}} if failure else {"scripts": {"test": COMMAND}}
    )
    messages.append(
        {
            "role": "tool",
            "tool_call_id": reply["tool_calls"][0]["id"],
            "content": json.dumps(payload, separators=(",", ":")),
        }
    )
    followup, result = generate(client, messages, time.monotonic(), tools=tools)
    answer = result["content"].strip()
    valid = answer == ERROR_CODE if failure else COMMAND in answer
    if not valid or followup.cached_tokens == 0:
        raise ValueError("incorrect continuation or missing prefix reuse")
    return {"tool": asdict(timing), "followup": asdict(followup)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("digest")
    parser.add_argument("workload", choices=["text", "tool", "tool-error"])
    storage = parser.add_mutually_exclusive_group()
    storage.add_argument("--file", action="store_true")
    storage.add_argument("--sync-file", action="store_true")
    storage.add_argument("--uncached-file", action="store_true")
    arguments = parser.parse_args()
    options = ["--file"] if arguments.file else []
    if arguments.sync_file:
        options.append("--sync-file")
    if arguments.uncached_file:
        options.append("--uncached-file")
    with launch(arguments.digest, options) as (sandbox, start):
        running = time.monotonic() - start
        with connect(sandbox, start + 180) as client:
            results = probe(client, start, arguments.workload)
    print(json.dumps({"running_seconds": running, **vars(arguments), **results}))


if __name__ == "__main__":
    try:
        main()
    except (CWSandboxError, OpenAIError, OSError, RuntimeError, ValueError) as error:
        print(f"trial failed: {type(error).__name__}", file=sys.stderr)
        sys.exit(1)
