# Detic SwinB LVIS on i.MX95

## Convert on the host

The converter uses dynamic UINT8 activations and per-channel INT8 weights for fixed-weight matrix products. Swin windows share a single batch dimension during each product. The three largest ROI projections split the inner dimension into four parts and add INT32 results before rescaling.

The feature pyramid and proposal network use 25 calibrated `ConvInteger` operations. The calibration record includes Swin ranges for comparison. Only the convolution ranges are fixed in the exported model.

```sh
python3 -m pip install -r scripts/requirements-calibration.txt
src=Detic_C2_SwinB_896_4x_IN-21K+COCO_lvis_op16.onnx
curl -fLO "https://storage.googleapis.com/ailia-models/detic/$src"
python3 scripts/detic_convert.py --source "$src" \
  --ranges calibration/detic/ranges.json \
  --output models/detic_swinb_lvis_600x800_int8.onnx
```

To regenerate the calibration record, run the following on all 5,000 COCO val2017 images. Repeat the command to resume. Pass the resulting file to the converter with `--ranges`.

```sh
python3 scripts/calibrate_detic.py --source "$src" \
  --coco-images /path/to/val2017 --output /tmp/detic-ranges.json
```
