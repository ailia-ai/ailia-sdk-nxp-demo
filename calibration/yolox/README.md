# YOLOX-S INT8 conversion

Run these commands on the host from the repository root. Both reports use
MinMax calibration on all 5,000 COCO val2017 images. Each resolution has
its own activation scales and zero points.

| Input | Calibration report | Output shape |
| --- | --- | --- |
| 320 × 320 (demo) | [report.json](report.json) | 1 × 2,100 × 85 |
| 640 × 640 ([i.MX95 benchmark](https://github.com/ailia-ai/ailia-models/pull/1985)) | [report_640.json](report_640.json) | 1 × 8,400 × 85 |

## Rebuild the benchmark model

The saved parameters are sufficient. The converter checks the original
model and the generated ONNX file against the SHA-256 hashes in the report.

```sh
python3 -m pip install -r scripts/requirements-calibration.txt
curl -fL https://storage.googleapis.com/ailia-models/yolox/yolox_s.opt.onnx -o yolox_s.opt.onnx
python3 scripts/calibrate_yolox.py --source yolox_s.opt.onnx --size 640 \
  --from-report calibration/yolox/report_640.json \
  --output yolox_s_640_int8.onnx
```

For the demo model, use `--size 320`, `--from-report calibration/yolox/report.json`
and `--output yolox_s_320_int8.onnx`.

## Recalibrate from COCO

To compute fresh ranges, use the COCO val2017 images and instance annotations
with the same source model. This writes a separate report.

```sh
python3 scripts/calibrate_yolox.py --source yolox_s.opt.onnx --size 640 \
  --coco-images /path/to/val2017 \
  --coco-annotations /path/to/annotations/instances_val2017.json \
  --output yolox_s_640_int8.onnx --report report_640.json
```
