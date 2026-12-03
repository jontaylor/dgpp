"""The wrappers must preserve the original trainer's option separator."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import probe_layer_backward
import trace_training
from compare_gradient_receipts import metrics


class DiagnosticArguments(unittest.TestCase):
    def test_forward_original_trainer_arguments(self):
        forwarded = [
            "spark_trainer.py",
            "upstream",
            "tools/loop_sft_train.py",
            "--expert-peers",
            "peers.json",
            "--",
            "--pack",
            "model",
            "--resume",
            "checkpoint",
            "--steps",
            "617",
        ]
        for module in (probe_layer_backward, trace_training):
            with self.subTest(module=module.__name__):
                args = module.parse_arguments(
                    [
                        "--upstream",
                        "upstream",
                        "--output",
                        "capture",
                        "--run",
                        *forwarded,
                    ]
                )
                self.assertEqual(args.run, forwarded)

    def test_signed_zero_is_not_bitwise_equal(self):
        result = metrics(
            {"x": np.array([0.0], dtype=np.float32)},
            {"x": np.array([-0.0], dtype=np.float32)},
        )
        self.assertEqual(result["error_l2"], 0)
        self.assertFalse(result["bitwise_equal"])

    def test_standalone_capture(self):
        args = probe_layer_backward.parse_arguments(
            [
                "--upstream",
                "upstream",
                "--output",
                "replay",
                "--capture",
                "capture",
                "--pack",
                "model",
            ]
        )
        self.assertEqual(args.capture, Path("capture"))
        self.assertIsNone(args.run)


if __name__ == "__main__":
    unittest.main()
