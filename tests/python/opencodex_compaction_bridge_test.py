"""Regression checks for a cacheable prompt and a resumable Codex checkpoint."""
import base64
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import opencodex_compaction_bridge as bridge


def message(text):
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


class CompactionTest(unittest.TestCase):
    def test_preserves_prefix_and_smaller_requested_budget(self):
        request = {
            "input": [{"role": "user", "content": "use x"}, {"type": "compaction_trigger"}],
            "tools": [{"name": "x", "type": "function"}], "instructions": "record the result",
            "reasoning": {"effort": "high"}, "max_output_tokens": 2048,
        }
        before = copy.deepcopy(request)
        marker = bridge.prepare_summary(request)
        for key in ("tools", "instructions", "reasoning", "max_output_tokens"):
            self.assertEqual(request[key], before[key])
        self.assertEqual(request["input"][:-1], before["input"][:-1])
        self.assertIn(marker, request["input"][-1]["content"][0]["text"])

    def test_only_complete_visible_handoffs_can_replace_history(self):
        marker = "END-HANDOFF-123"
        valid = message("remember the control\n" + marker)
        response = {"status": "completed", "output": [{"type": "reasoning"}, valid]}
        item = bridge.make_checkpoint(response, marker)
        self.assertEqual(item["type"], "compaction")
        self.assertTrue(item["encrypted_content"].startswith("ocx1:"))
        self.assertEqual(base64.b64decode(item["encrypted_content"][5:]), b"remember the control")
        for invalid in (dict(response, status="incomplete"), dict(response, output=[]),
                        dict(response, output=[message("partial")]),
                        dict(response, output=[valid, {"type": "function_call"}])):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                bridge.make_checkpoint(invalid, marker)

    def test_upstream_comment_becomes_downstream_progress_event(self):
        server = Mock()
        created = {"id": "resp_1", "status": "in_progress", "output": []}
        complete = dict(created, status="completed", output=[message("handoff\nEND")])

        def data(kind, response):
            return b"data: " + json.dumps({"type": kind, "response": response}).encode() + b"\n"

        lines = [data("response.created", created), b": upstream heartbeat\n", data("response.completed", complete)]
        with patch.object(bridge.time, "monotonic", side_effect=[0, 0, 6, 6, 7]):
            bridge.Bridge.stream_checkpoint(server, lines, "END")
        kinds = [call.args[0] for call in server.event.call_args_list]
        self.assertEqual(kinds, ["response.created", "response.in_progress", "response.output_item.added",
                                 "response.output_item.done", "response.completed"])
        self.assertEqual(server.event.call_args.kwargs["response"]["output"][0]["type"], "compaction")


if __name__ == "__main__":
    unittest.main()
