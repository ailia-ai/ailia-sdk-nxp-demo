"""Check integer ROI accumulation in the Detic converter."""

import sys
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from detic_convert import roi_product


class DeticTests(unittest.TestCase):
    def test_roi_product(self):
        rng = np.random.default_rng(0)
        for k in (128, 12544):
            with self.subTest(k=k):
                a = rng.integers(0, 256, (7, k), dtype=np.uint8)
                b = rng.integers(-127, 128, (k, 16), dtype=np.int8)
                zero = np.uint8(145)
                constants = [
                    nh.from_array(np.asarray(zero), "za"),
                    nh.from_array(np.array(0, np.int8), "zb"),
                ]
                mm = h.make_node("MatMulInteger", ["x", "w", "za", "zb"], ["y"], name="projection")
                nodes = roi_product(mm, nh.from_array(b, "w"), constants)
                graph = h.make_graph(
                    nodes,
                    "projection",
                    [h.make_tensor_value_info("x", T.UINT8, ["rows", k])],
                    [h.make_tensor_value_info("y", T.INT32, ["rows", 16])],
                    constants,
                )
                model = h.make_model(graph, opset_imports=[h.make_opsetid("", 16)], ir_version=8)
                net = ort.InferenceSession(
                    model.SerializeToString(), providers=["CPUExecutionProvider"]
                )
                expected = (a.astype(np.int32) - int(zero)) @ b.astype(np.int32)
                np.testing.assert_array_equal(net.run(None, {"x": a})[0], expected)
