"""Convert the ailia-models Detic SwinB LVIS export for the i.MX95."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from calibrate_detic import SOURCE_SHA256, load_source, targets
from depth_convert import quantize_convolutions
from grounding_convert import save_sharded
from onnx import helper as h
from onnx import numpy_helper as nh
from onnxruntime.quantization import QuantType, quantize_dynamic


def roi_product(node, weight, constants):
    """Represent the ROI linear layers as batch-one products for Neutron EP."""
    x, _, za, zb = node.input
    k, width = weight.dims
    # Unsplit 7x7x256 projections produced empty detections on the i.MX95 EP.
    # Split after quantization and sum in INT32 before applying either scale.
    parts = 4 if k == 12544 else 1
    tag = node.name + "_"
    inputs = [x]
    nodes = []
    if parts > 1:
        inputs = [tag + f"part{i}" for i in range(parts)]
        nodes.append(h.make_node("Split", [x], inputs, axis=1))
    constants.extend(
        [
            nh.from_array(np.array([1, -1, k // parts], np.int64), tag + "in_shape"),
            nh.from_array(np.array([-1, width], np.int64), tag + "out_shape"),
        ]
    )
    for i, block in enumerate(np.split(nh.to_array(weight), parts)):
        name = tag + str(i)
        constants.append(nh.from_array(block, name + "_weight"))
        nodes.append(h.make_node("Reshape", [inputs[i], tag + "in_shape"], [name + "_x"]))
        nodes.append(
            h.make_node(
                "MatMulInteger",
                [name + "_x", name + "_weight", za, zb],
                [name + "_product"],
                name=name,
            )
        )
        if i == 0:
            total = name + "_product"
        else:
            nodes.append(h.make_node("Add", [total, name + "_product"], [name + "_sum"]))
            total = name + "_sum"
    nodes.append(h.make_node("Reshape", [total, tag + "out_shape"], list(node.output)))
    return nodes


def adapt_matmuls(graph):
    """Preserve ONNX quantization while removing multi-batch integer products."""
    weights = {v.name: v for v in graph.initializer}
    users = {}
    for node in graph.node:
        for name in node.input:
            users.setdefault(name, []).append(node)
    nodes, restore = [], {}
    constants = [nh.from_array(np.array([0, 1], np.int64), "detic_prefix")]
    for node in graph.node:
        if node.op_type != "MatMulInteger":
            nodes.append(node)
            if node.name in restore:
                tag = restore[node.name]
                output = node.output[0]
                node.output[0] = tag + "out"
                nodes.append(h.make_node("Reshape", [tag + "out", tag + "target"], [output]))
            continue

        # ailia accepts a scalar weight zero point. Every channel is symmetric.
        zp = weights[node.input[3]]
        if np.any(nh.to_array(zp)):
            raise ValueError(f"Expected symmetric weights for {node.name}")
        zp.CopyFrom(nh.from_array(np.asarray(0, np.int8), zp.name))
        weight = weights[node.input[1]]
        if node.name.startswith("Gemm_"):
            nodes.extend(roi_product(node, weight, constants))
            continue

        # Flatten the Swin windows, then restore the batch after rescaling.
        # Preserve the Cast/Mul sequence so both runtimes can fuse it.
        k, width = weight.dims
        tag = node.name + "_"
        (cast,) = users[node.output[0]]
        (mul,) = users[cast.output[0]]
        if cast.op_type != "Cast" or mul.op_type != "Mul":
            raise ValueError(f"Unexpected rescaling sequence for {node.name}")
        restore[mul.name] = tag
        constants.extend(
            [
                nh.from_array(np.array([width], np.int64), tag + "width"),
                nh.from_array(np.array([1, -1, k], np.int64), tag + "flat"),
            ]
        )
        x = node.input[0]
        nodes.extend(
            [
                h.make_node("Shape", [x], [tag + "shape"]),
                h.make_node("Gather", [tag + "shape", "detic_prefix"], [tag + "hw"], axis=0),
                h.make_node("Concat", [tag + "hw", tag + "width"], [tag + "target"], axis=0),
                h.make_node("Reshape", [x, tag + "flat"], [tag + "a"]),
            ]
        )
        node.input[0] = tag + "a"
        nodes.append(node)
    if len(restore) != 99 or sum(n.op_type == "MatMulInteger" for n in nodes) != 123:
        raise ValueError("Unexpected Detic matrix layout")
    del graph.node[:]
    graph.node.extend(nodes)
    graph.initializer.extend(constants)
    del graph.value_info[:]


def fold_shapes(model, directory):
    """Specialize the Swin grid and fold shape calculations into constants."""
    for dim, size in zip(model.graph.input[0].type.tensor_type.shape.dim, (1, 3, 600, 800)):
        dim.dim_value = size
    options = ort.SessionOptions()
    options.optimized_model_filepath = str(directory / "folded.onnx")
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    options.intra_op_num_threads = 2
    ort.InferenceSession(
        model.SerializeToString(),
        options,
        providers=["CPUExecutionProvider"],
        disabled_optimizers=["QDQPropagationTransformer"],
    )
    folded = onnx.load(options.optimized_model_filepath)
    # Folding materializes identical ROI buffers and shared convolution weights.
    unique, aliases = {}, {}
    for value in folded.graph.initializer:
        if len(value.raw_data) >= 1024:
            key = (value.data_type, tuple(value.dims), hashlib.sha256(value.raw_data).digest())
            first = unique.setdefault(key, value.name)
            if first != value.name:
                aliases[value.name] = first
    for node in folded.graph.node:
        for i, x in enumerate(node.input):
            if x in aliases:
                node.input[i] = aliases[x]
    keep = sorted(
        (v for v in folded.graph.initializer if v.name not in aliases), key=lambda v: v.name
    )
    del folded.graph.initializer[:]
    folded.graph.initializer.extend(keep)
    onnx.checker.check_model(folded)
    return folded


def convert(source, calibration, output):
    if calibration["source_sha256"] != SOURCE_SHA256:
        raise ValueError("Calibration source mismatch")
    ranges = calibration["ranges"]
    expected = {n.input[0] for n in targets(load_source(source).graph)}
    if set(ranges) != expected:
        raise ValueError("Incomplete or mismatched calibration ranges")
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        intermediate = directory / "dynamic.onnx"
        quantize_dynamic(
            str(source),
            str(intermediate),
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            weight_type=QuantType.QInt8,
        )
        model = onnx.load(intermediate)
        adapt_matmuls(model.graph)
        conv = [n for n in model.graph.node if n.op_type == "Conv" and n.input[0] in ranges]
        if len(conv) != 25:
            raise ValueError("Expected 25 feature pyramid and proposal convolutions")
        quantize_convolutions(model, ranges, selected=conv, prefix="detic_conv_")
        model = fold_shapes(model, directory)
    return save_sharded(model, output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--ranges", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    calibration = json.loads(args.ranges.read_text())
    if calibration["images"] != 5000 or calibration["dataset"] != "COCO val2017":
        parser.error("Expected a completed COCO val2017 calibration")
    convert(args.source, calibration, args.output)


if __name__ == "__main__":
    main()
