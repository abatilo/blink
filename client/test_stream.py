import unittest

from sandbox import events


class StreamTests(unittest.TestCase):
    def test_a_fragmented_terminal_marker_completes_a_turn(self) -> None:
        message = 'data: {"value":"雪 \\"[DONE]\\""}\n\n'
        marker = "data: [DONE]\n\n"
        original = (": ping\n\n" + message + marker).replace("\n", "\r\n")
        for offset in range(len(original) + 1):
            parts = original[:offset], original[offset:]
            self.assertEqual(list(events(parts)), [message.encode(), marker.encode()])

    def test_tool_finish_and_usage_without_a_marker_are_incomplete(self) -> None:
        data = 'data: {"finish_reason":"tool_calls"}\n\ndata: {"usage":{}}\n\n'
        for suffix in ("", "data: [DO", "data: [DONE]\n"):
            with self.assertRaisesRegex(RuntimeError, "stream closed"):
                list(events([data, suffix]))

    def test_invalid_marker_does_not_authorize_a_call(self) -> None:
        with self.assertRaisesRegex(ValueError, "invalid Blink payload"):
            list(events(["data: [DONE]extra\n\n"]))
