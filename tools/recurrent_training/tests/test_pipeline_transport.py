"""Stage boundary tensors must survive transport without changing rounded values."""

import socket
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import mlx.core as mx
import numpy as np
from pipeline_transport import Connection, receive_message, send_message


class StageTransportTest(unittest.TestCase):
    def test_async_gradient_consumed_on_training_stream(self):
        if not mx.cuda.is_available():
            self.skipTest("CUDA backend required for stream ownership check")
        mx.set_default_device(mx.gpu)
        gradient = mx.arange(192).reshape(8, 24).astype(mx.bfloat16)
        with ExitStack() as stack:
            client, server = [stack.enter_context(s) for s in socket.socketpair()]
            connection = Connection.__new__(Connection)
            connection.sock = client
            connection.reset_meters()
            worker = stack.enter_context(ThreadPoolExecutor(1))
            pending = connection.submit(worker, "backward", {"dh": gradient})
            meta, payload = receive_message(server)
            self.assertEqual(meta["op"], "backward")
            send_message(server, {}, payload)
            _, result = pending.result()
            dx = (result["dh"].astype(mx.float32) * 2).sum()
            mx.eval(dx)
            self.assertEqual(dx.item(), 2 * sum(range(192)))
            self.assertIs(pending.result()[1]["dh"], result["dh"])

    def test_exact_round_trip(self):
        mx.set_default_device(mx.cpu)
        values = {
            "hidden": mx.arange(42).reshape(7, 6).T.astype(mx.bfloat16),
            "selection": mx.array([[-1, 0, 7]], dtype=mx.int32),
            "mask": mx.array([1, 0], dtype=mx.uint8),
            "empty": mx.zeros((3, 0), dtype=mx.float32),
            "scalar": mx.array(-0.0, dtype=mx.float32),
        }
        with ExitStack() as stack:
            pair = [stack.enter_context(s) for s in socket.socketpair()]
            send_message(pair[0], {"op": "probe"}, values)
            meta, decoded = receive_message(pair[1])
        self.assertEqual(meta, {"op": "probe"})
        self.assertEqual(set(values), set(decoded))
        for name, original in values.items():
            actual = decoded[name]
            self.assertEqual(actual.dtype, original.dtype)
            self.assertEqual(actual.shape, original.shape)
            dtype = mx.uint16 if original.dtype == mx.bfloat16 else original.dtype
            self.assertEqual(
                np.asarray(original.view(dtype)).tobytes(),
                np.asarray(actual.view(dtype)).tobytes(),
            )


if __name__ == "__main__":
    unittest.main()
