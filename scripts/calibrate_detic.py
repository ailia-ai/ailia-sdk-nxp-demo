"""Collect Detic activation ranges on COCO val2017 using the original FP32 graph."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto as T
from onnx import helper as h
from PIL import Image

SOURCE_SHA256 = "e424ca554920757eb6c5b9dd4710ff8ed512153f9ce6fcf4b6de6f6efde92fdd"


def load_source(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx")
    return onnx.load(path)


def targets(graph):
    weights = {t.name: tuple(t.dims) for t in graph.initializer}
    for node in graph.node:
        if node.op_type == "MatMul" and node.input[1] in weights:
            yield node
        elif (
            node.op_type == "Conv"
            and weights[node.input[1]] == (256, 256, 3, 3)
            and not node.input[1].startswith("roi_heads.")
        ):
            yield node


def instrument(model):
    graph = model.graph
    names = list(dict.fromkeys(n.input[0] for n in targets(graph)))
    # Stop after the last proposal feature. The ROI and mask heads are downstream.
    last = max(i for i, n in enumerate(graph.node) if n.output[0] in names)
    del graph.node[last + 1 :]
    del graph.output[:]
    for idx, name in enumerate(names):
        for op in ("ReduceMin", "ReduceMax"):
            out = f"range_{idx}_{op}"
            graph.node.append(h.make_node(op, [name], [out], keepdims=0))
            graph.output.append(h.make_tensor_value_info(out, T.FLOAT, []))
    return names


def preprocess(path):
    with Image.open(path) as image:
        w, h = image.size
        scale = 800 / max(w, h)
        size = (int(w * scale + 0.5), int(h * scale + 0.5))
        rgb = image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
    return np.asarray(rgb, dtype=np.float32).transpose(2, 0, 1)[None], np.array([h, w], np.int64)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--coco-images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--count", type=int, default=5000)
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()
    paths = sorted(args.coco_images.glob("????????????.jpg"))
    if len(paths) != 5000 or not 1 <= args.count <= 5000:
        parser.error("Provide all 5000 COCO val2017 JPEGs and a count between 1 and 5000")
    model = load_source(args.source)
    names = instrument(model)
    options = ort.SessionOptions()
    options.intra_op_num_threads = args.threads
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    session = ort.InferenceSession(
        model.SerializeToString(), options, providers=["CPUExecutionProvider"]
    )
    del model
    low = np.zeros(len(names))
    high = np.zeros(len(names))
    digest = hashlib.sha256()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    start = 0
    if args.output.exists():
        checkpoint = json.loads(args.output.read_text())
        start = checkpoint["images"]
        for path in paths[:start]:
            digest.update(path.name.encode())
            digest.update(hashlib.sha256(path.read_bytes()).digest())
        if (
            checkpoint["source_sha256"] != SOURCE_SHA256
            or start > args.count
            or checkpoint["dataset_sha256"] != digest.hexdigest()
            or set(checkpoint["ranges"]) != set(names)
        ):
            raise ValueError("Calibration checkpoint does not match model or dataset")
        low, high = np.array([checkpoint["ranges"][n] for n in names]).T
    for i, path in enumerate(paths[start : args.count], start + 1):
        img, size = preprocess(path)
        data = session.run(None, {"img": img, "im_hw": size})
        values = np.asarray(data).reshape(-1, 2)
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid range on {path}")
        low = np.minimum(low, values[:, 0])
        high = np.maximum(high, values[:, 1])
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
        if i % 16 == 0 or i == args.count:
            record = dict(
                source_sha256=SOURCE_SHA256,
                dataset="COCO val2017",
                images=i,
                dataset_sha256=digest.hexdigest(),
                ranges=dict(zip(names, np.column_stack((low, high)).tolist())),
            )
            temp = args.output.with_suffix(".tmp")
            temp.write_text(json.dumps(record, indent=2) + "\n")
            temp.replace(args.output)
        if i <= 3 or i % 16 == 0:
            print(i, path.name, flush=True)


if __name__ == "__main__":
    main()
