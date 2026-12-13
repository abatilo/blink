import time
import unittest
from concurrent.futures import Future
from unittest.mock import Mock

from cwsandbox import (
    Process,
    ProcessResult,
    Sandbox,
    SandboxExecutionError,
    StreamWriter,
)
from sandbox import cancel, connect, events


def read_response(body: str, returncode: int) -> list:
    completed = Future()
    completed.set_result(ProcessResult(body, "", returncode))
    writer = Mock(spec=StreamWriter)
    writer.writeline.side_effect = SandboxExecutionError(
        "Cannot write to stdin: stream has failed"
    )
    process = Process(
        completed, ["/blink", "relay"], iter(["200\n", body]), iter([]), writer
    )
    sandbox = Mock(spec=Sandbox)
    sandbox.exec.return_value = process
    with (
        connect(sandbox, time.monotonic() + 5) as client,
        client.chat.completions.create(
            model="blink", messages=[{"role": "user", "content": "hello"}], stream=True
        ) as stream,
    ):
        return list(stream)


class StreamTests(unittest.TestCase):
    def test_early_close_requires_the_relay_to_exit(self) -> None:
        process = Mock(spec=Process)
        process.poll.return_value = None
        process.stdin = Mock(spec=StreamWriter)
        process.stdin.writeline.side_effect = SandboxExecutionError("closed")
        process.result.return_value = ProcessResult("", "", 2)
        with self.assertRaisesRegex(RuntimeError, "did not acknowledge cancellation"):
            cancel(process)
        process.stdin.writeline.assert_called_once_with("cancel")

    def test_completed_relay_accepts_no_further_input(self) -> None:
        self.assertEqual(read_response("data: [DONE]\n\n", 0), [])

    def test_nonzero_exit_invalidates_a_terminal_marker(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "relay exited with 2"):
            read_response("data: [DONE]\n\n", 2)

    def test_closed_input_does_not_hide_a_missing_marker(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "stream closed before"):
            read_response("", 0)

    def test_a_fragmented_terminal_marker_completes_a_turn(self) -> None:
        message = 'data: {"value":"雪 \\"[DONE]\\""}\n\n'
        marker = "data: [DONE]\n\n"
        original = (": ping\n\n" + message + marker).replace("\n", "\r\n")
        for offset in range(len(original) + 1):
            parts = original[:offset], original[offset:]
            self.assertEqual(list(events(parts)), [message.encode()])

    def test_tool_finish_and_usage_without_a_marker_are_incomplete(self) -> None:
        data = 'data: {"finish_reason":"tool_calls"}\n\ndata: {"usage":{}}\n\n'
        for suffix in ("", "data: [DO", "data: [DONE]\n"):
            with self.assertRaisesRegex(RuntimeError, "stream closed"):
                list(events([data, suffix]))

    def test_invalid_marker_does_not_authorize_a_call(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid Blink payload"):
            list(events(["data: [DONE]extra\n\n"]))
