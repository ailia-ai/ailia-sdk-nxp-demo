# ailia Vision, Speech and LLM / i.MX95 Demo

Run vision, speech recognition and on-device chat demos on the i.MX95.
Choose a model from the upper-left menu. The demo opens with YOLOX-S 320 on the ailia NPU.

| YOLOX-S 320 | SAM 2.1 Tiny |
| --- | --- |
| ![YOLOX-S 320 detection](screenshot/yolox.png) | ![SAM 2.1 Tiny segmentation](screenshot/sam2.png) |
| **Grounding DINO** | **Depth Anything V2** |
| ![Grounding DINO detection](screenshot/grounding-dino.png) | ![Depth Anything V2 metric depth](screenshot/depth-anything-v2.png) |
| **ViT-B/16 INT4** | **Whisper** |
| ![ViT-B/16 INT4 classification](screenshot/vit.png) | ![Whisper speech recognition](screenshot/speech.png) |
| **Gemma 4 E2B** | |
| ![Gemma 4 E2B answering a question on the i.MX95 Neutron NPU](screenshot/llm.png) | |

## Requirements

- i.MX95, HDMI display, and mouse
- NXP i.MX Distro `6.18-wrynose` (Linux ARM64, Weston/Wayland)
- Python 3, NumPy, OpenCV, GTK3, PyGObject, and Cairo
- `ailia==1.7.0.0`, `ailia-llm==1.5.3`, `ailia-speech==1.6.1`, `ailia-tokenizer==1.7.0`, and a valid ailia license
- NXP ONNX Runtime `1.24.3` and the Neutron driver supplied with the BSP

The bundled SDK targets this BSP (`GLIBC_2.43`, `GLIBCXX_3.4.32`, and `CXXABI_1.3.15`).
Keep the NXP-provided ORT installation; do not replace it with the PyPI version.

## Setup

Stop the demo before updating. Run these commands on the device.

```sh
git clone https://github.com/ailia-ai/ailia-sdk-nxp-demo.git
cd ailia-sdk-nxp-demo
sha256sum -c SHA256SUMS
python3 scripts/download_models.py

python3 -m pip install --target ./python --no-deps ailia==1.7.0.0 ailia-llm==1.5.3 ailia-speech==1.6.1 ailia-tokenizer==1.7.0
```

To save the original pip libraries, run this before the NPU installation:

```sh
python3 scripts/copy_sdk.py --export-pip --package-dir ./python/ailia
# Saved to: sdk/from-pip/linux/arm64-v8a/
```

Install the bundled NPU libraries:

```sh
python3 scripts/copy_sdk.py --install-npu --package-dir ./python/ailia
```

The launcher downloads missing SAM 2.1 auxiliary files and the ViT INT4 model from ailia-models, verifies their SHA-256 hashes and caches them in `models/`.
Whisper and Gemma download their weights on first use. Keep Grounding DINO's ONNX file and its `.dataNN` weight files together.
See [calibration records](calibration/) for the four calibrated vision models.

### License

Obtaining an evaluation license for the first time requires an internet connection and the correct system date and time.
For offline use or an expired license, obtain a valid license separately.
Licenses are managed per user account. See the [bundled license](licenses/LICENSE_AILIA_EN.pdf) for terms of use.

## Launch and controls

Run `sh launch.sh` as the Weston user. The app opens in a maximized window.
Use the title bar to close it. When launching over SSH, set `XDG_RUNTIME_DIR` and `WAYLAND_DISPLAY` to match the Weston session.

| Model | Launch command | Task |
| --- | --- | --- |
| [YOLOX-S 320](#yolox-s-320) | `sh launch.sh --model yolox` | Detect objects in 80 COCO categories. |
| [SAM 2.1 Tiny](#sam-21-tiny) | `sh launch.sh --model sam` | Segment a selected object or track it across five frames. |
| [Grounding DINO](#grounding-dino) | `sh launch.sh --model grounding` | Detect objects using an English prompt. |
| [Depth Anything V2](#depth-anything-v2) | `sh launch.sh --model depth` | Estimate indoor distances in meters. |
| [ViT-B/16 INT4](#vit-b16-int4) | `sh launch.sh --model vit` | Show the top five ImageNet predictions. |
| [Whisper](#ailia-speech--whisper) | `sh launch.sh --model speech` | Transcribe a WAV file or microphone input. |
| [Gemma 4 E2B / E4B](#ailia-llm--gemma-4) | `sh launch.sh --model llm` | Chat, analyze images or audio, and use tools. |

### Vision controls

Choose **ailia CPU**, **ailia NPU**, **ORT CPU** or **ORT NPU**. To select a backend at launch, use `--backend` with `ailia_cpu`, `ailia_npu`, `ort_cpu` or `ort_npu`.

- **Image** — Use the sample image, choose **Open image…** or pass `--image /path/to/image.jpg`. Press **Detect**, **Estimate depth** or **Classify** to run inference. For SAM 2.1, click the target.
- **Video** — For SAM 2.1, select a target in the first Bedroom frame and press **Track 5 frames**. The demo returns to the first frame when tracking finishes. Use `sh launch.sh --model sam --bedroom` to open this mode directly.
- **Camera** — Preview a USB camera, press **Run** for continuous inference and **Stop** to return to preview. Use **Reconnect** to reset the input or `--camera INDEX` to select a camera. SAM 2.1 applies the selected points independently to each frame.

The camera processes the latest available frame and displays inference time and FPS.
To test without a camera, use `--video-input /tmp/test.avi` for looping playback or run
`PYTHONPATH=./python python3 scripts/test_live_video.py` for an automated two-frame test on ailia NPU and ORT CPU.

### Vision benchmarks

Switching models, backends or input modes clears the table. Models stay loaded until you switch models or backends.
Both runtimes run one warm-up inference when opening a model. The app excludes it from the timings.

Press **Compare all 4** to benchmark the same input on all four backends.
Still-image comparisons report the median of three runs, excluding model loading and drawing.
Video and camera timings update per frame. **Compare current frame** holds one camera frame for comparison, then resumes continuous inference.

**Measurement history** stores results by model across restarts in `benchmark_history.jsonl`.
Live camera timings update the table without adding history entries. Application logs are in `demo.log`.

The vision benchmarks below used i.MX95 on 2026-11-22 with ailia SDK 1.7 (`c8e3d217e`), NXP ONNX Runtime 1.24.3, six CPU threads and profiling disabled.
ORT NPU selects the Neutron execution provider. Each benchmark excludes one warm-up inference per model.
Run the benchmark commands from the repository root on the device and the conversion commands on a host PC.

### Launcher icon

```sh
python3 scripts/install_desktop.py
```

This installs an ailia-logo shortcut in the application menu and copies
`ailia-sdk-nxp-demo.desktop` to your desktop (detected with `xdg-user-dir`,
or `~/Desktop`). Double-click the shortcut; if prompted, allow it to launch.
Do not copy `launch.sh` itself: keep the repository in its original location.
After moving the repository, rerun the installer to update the absolute paths.

For a different desktop folder:

```sh
python3 scripts/install_desktop.py --desktop-dir /path/to/Desktop
```

Weston's default desktop shell does not display desktop file icons.
On that shell, use a file manager to open the shortcut or add a panel launcher.
To add a launcher to the Weston panel, append the following to `weston.ini`:

```ini
[launcher]
icon=/path/to/ailia-sdk-nxp-demo/ailia-logo.png
path=/bin/sh /path/to/ailia-sdk-nxp-demo/launch.sh --windowed
```

## YOLOX-S 320

Press **Detect** to locate objects in the selected image.

The bundled `models/yolox_s_320_int8.onnx` uses all 5,000 COCO val2017 images
for MinMax calibration. Convolution weights are per-channel INT8; feature maps
are UINT8. Swish uses lookup tables; final detection formatting remains FP32.
ailia NPU automatically uses device requantization for supported operations.
This uses different rounding from the CPU path, so outputs are not bit-identical.

### Benchmark

All four backends used the same INT8 model and `images/yolox/input.jpg`.
The table shows the median of ten runs at batch size 1, excluding preprocessing, NMS and rendering.

| Runtime | Median inference | FPS |
| --- | ---: | ---: |
| ailia CPU | 436.9 ms | 2.29 |
| ailia NPU | 114.8 ms | 8.71 |
| NXP ORT CPU | 793.9 ms | 1.26 |
| NXP ORT NPU | 795.7 ms | 1.26 |

These CPU figures measure the same ConvInteger graph, not an optimized FP32
model. ailia uses tiled NEON INT8 kernels with cached fixed weights on CPU.

To measure one backend on the device:

```sh
PYTHONPATH=./python python3 scripts/benchmark_yolox.py \
  --models models --image images/yolox/input.jpg --backend ailia_npu \
  --output /tmp/yolox_ailia_npu.json
```

### Accuracy

COCO val2017, all 5,000 images, score threshold 0.001, class-agnostic NMS 0.65,
evaluated with the COCO bbox evaluator:

| Model / execution | AP | AP50 | AP75 |
| --- | ---: | ---: | ---: |
| FP32 / host ORT CPU 1.23.2 | 30.42 | 45.79 | 32.05 |
| INT8 / ailia NPU | 29.00 | 44.77 | 30.59 |

AP decreases by 1.42 points. This is the calibration dataset, not an independent
test set. Device requantization changes rounding; the model is not lossless.
The demo uses a higher display threshold of 0.4 and NMS 0.45.

For accuracy evaluation, use `scripts/evaluate_yolox.py --annotations ...
--images ... --detections detections.json`. Score saved detections on the host
with the same script's `--score-only --annotations ... --detections detections.json`.

### Model conversion

Run on the host PC with the COCO val2017 images and annotations extracted:

```sh
python3 -m pip install -r scripts/requirements-calibration.txt
curl -L https://storage.googleapis.com/ailia-models/yolox/yolox_s.opt.onnx -o yolox_s.opt.onnx
python3 scripts/calibrate_yolox.py \
  --source yolox_s.opt.onnx \
  --coco-images /path/to/val2017 \
  --coco-annotations /path/to/annotations/instances_val2017.json \
  --output models/yolox_s_320_int8.onnx \
  --report calibration/yolox/report.json
```

The converter requires all 5,000 images and writes the calibration report to
the requested location.

## SAM 2.1 Tiny

- Left-click: foreground point; right-click: background point
- **Undo point / Clear points**: undo or clear points
- **Track 5 frames**: track the selected object, then return to frame 1 to accept new clicks

The five 512-pixel models use the name `sam2.1_tiny_<component>_512_<precision>.onnx`.
The INT8 Image Encoder mixes integer MatMul, QDQ Conv, and FP32 operations. Softmax and LayerNorm compute in FP32 with quantized inputs and outputs.
Memory Attention uses integer MatMul with FP32 RoPE. Auxiliary models remain FP32.

### Benchmark

The `coco-val2017-v1` benchmark uses the same two points on the five-frame Bedroom sequence for all backends.
After one full warm-up sequence, the benchmark reports the median of three runs.

| Component | Calls / video | ailia CPU | ailia NPU | NXP ORT CPU | NXP ORT NPU |
|---|---:|---:|---:|---:|---:|
| Image Encoder (ms / call) | 5 | 1,807.7 | 886.4 | 2,282.1 | 2,199.6 |
| Mask Decoder (ms / call) | 5 | 126.5 | 126.3 | 172.3 | 178.7 |
| Memory Attention (ms / call) | 4 | 882.2 | 516.5 | 1,502.5 | 1,497.7 |
| Memory Encoder (ms / call) | 5 | 236.8 | 236.7 | 309.7 | 300.9 |
| Full five-frame sequence (s) | — | 14.81 | 8.71 | 20.32 | 19.81 |

Per-model values are medians of each run's average time per call. Full-sequence timing includes image loading and pre/post-processing, but excludes model loading, rendering, and saving results.
All four backends use the same models. NPU mode selects the NPU backend for Image Encoder and Memory Attention; other models use the CPU backend.

Neutron EP still produced incorrect tracking masks in this measurement. These timing measurements are not an accuracy qualification.

Earlier mean mask IoU measurements against the FP32 reference on Bedroom were 96.07% for host ORT CPU and 95.71% for ailia NPU on the device.
These are comparisons with reference outputs, not ground-truth accuracy scores.

The app's **Sum** column totals inference time.

```sh
PYTHONPATH=./python python3 scripts/benchmark_sam2.py --backend ailia_npu --output /tmp/sam-results.json
```

### Model conversion

On a host PC, convert the public SAM 2.1 Tiny ONNX models from
[SAM2 in ailia-models](https://github.com/ailia-ai/ailia-models/tree/master/image_segmentation/segment-anything-2).
Extract the [COCO 2017 validation images and annotations](https://cocodataset.org/#download), then run:

```sh
python3 -m pip install -r scripts/requirements-calibration.txt
python3 scripts/calibrate_sam2.py \
  --source-dir /path/to/ailia-models/image_segmentation/segment-anything-2 \
  --download-sources \
  --coco-images /path/to/coco/val2017 \
  --coco-annotations /path/to/coco/annotations/instances_val2017.json \
  --output /path/to/sam2-calibrated \
  --workers 2 --threads 2
```

Min/Max calibration uses all 5,000 images, with tensor-wise UINT8 activations and channel-wise INT8 constant weights.
Memory Attention uses a synthetic five-frame sequence generated from each image.

Generated models are saved under `models/` in the output directory. Calibration records are saved as `manifest.json`, `ranges_*.json`, and `completion.json`.
Run the same command to resume an interrupted conversion. Generated models are not automatically copied over the bundled models.

## Grounding DINO

Choose a preset or enter English category names separated by periods, then press **Detect**.
Use `--caption` to override the default prompt (`Horse. Clouds. Grasses. Sky. Hill.`) at launch. Changing prompts keeps the model loaded. With ailia, the demo pads text inputs to 256 tokens and updates them only when the tokenized prompt changes.
Bounding boxes, labels, and confidence scores appear on the image. **Compare all 4** measures the same image and prompt on each backend.

The Swin-T model uses a 400×599 letterboxed image and up to 256 text tokens.
Its 347 fixed-weight MatMuls use COCO-calibrated tensor-wise UINT8 activations and channel-wise INT8 weights.
All 109 dynamic-input MatMuls explicitly quantize both operands with standard ONNX
`QuantizeLinear`, followed by `MatMulInteger`, FP32 Cast and scale multiplication.
Their fixed activation ranges use a second full 5,000-image COCO pass, with
both the 80-category and default demo captions on every image.
The graph contains 456 `MatMulInteger` nodes and no floating-point `MatMul` nodes. Other operations remain FP32.
The graph is rearranged to use the SDK's existing DeformableAttention fusion.
Quantization is defined by the ONNX model, not applied implicitly by the runtime.
The current dynamic products use fused NEON integer MatMul/Cast/scaling to
avoid NPU dispatch and padding overhead; fixed-weight products retain the NPU path.
ORT NPU outputs may vary between inferences.

### Benchmark

The `grounding-coco-val2017-ql-v3` benchmark uses `images/grounding_dino/demo.jpg` and the default prompt.
The table shows the median of three runs, excluding loading and pre/post-processing.

| Runtime | Median inference |
| --- | ---: |
| ailia CPU | 6,104.4 ms |
| ailia NPU | 3,840.2 ms |
| NXP ORT CPU | 7,531.2 ms |
| NXP ORT NPU | 6,979.8 ms |

ailia CPU, ailia NPU and ORT CPU produced 15 detections; ORT NPU produced 14.
In an earlier comparison with the previous dynamic-quantization model on ailia NPU,
all seven horses were retained;
mean best-matching horse-box IoU was 0.987 (minimum 0.978).
This is a demo-image output comparison, not a ground-truth mAP evaluation.
Model hashes and calibration provenance are in `models/grounding_manifest.json`.

```sh
PYTHONPATH=./python python3 scripts/benchmark_grounding.py --output /tmp/grounding-results.json
```

### Model conversion

Convert the public `groundingdino_swint_ogc.onnx` from
[Grounding DINO example in ailia-models](https://github.com/ailia-ai/ailia-models/tree/master/object_detection/groundingdino).
Use the same complete COCO val2017 image and annotation directories as SAM:

```sh
curl --fail --location --output groundingdino_swint_ogc.onnx \
  https://storage.googleapis.com/ailia-models/groundingdino/groundingdino_swint_ogc.onnx
python3 -m pip install -r scripts/requirements-calibration.txt
python3 scripts/calibrate_grounding.py \
  --source groundingdino_swint_ogc.onnx \
  --coco-images /path/to/coco/val2017 \
  --coco-annotations /path/to/coco/annotations/instances_val2017.json \
  --output /path/to/grounding-calibrated \
  --workers 3 --threads 3
```

Global Min/Max calibration processes all 5,000 images with the 80 COCO category names as the text prompt.
Image preprocessing and tokenization are shared with the demo. The input model is promoted to FP32 before collecting activation ranges.
The output is `models/groundingdino_swint_ogc_400x599_int8.onnx` with external weight shards.
`manifest.json`, `ranges.json`, and `completion.json` record the calibration inputs, ranges, and artifact hashes.
Next, calibrate attention with both the COCO and default demo captions on all 5,000 images:

```sh
python3 scripts/calibrate_attention.py --model grounding \
  --source /path/to/grounding-calibrated/models/groundingdino_swint_ogc_400x599_int8.onnx \
  --vocab models/grounding_tokenizer/vocab.txt \
  --coco-images /path/to/coco/val2017 \
  --coco-annotations /path/to/coco/annotations/instances_val2017.json \
  --output /path/to/grounding-fixed-attention
```

Rerun the same command to resume an interrupted pass. After validation, copy the final ONNX file and its weight shards into `models/`.

To regenerate the model using the bundled, completed COCO calibration ranges:

```sh
python3 scripts/grounding_convert.py --source groundingdino_swint_ogc.onnx \
  --ranges calibration/grounding_dino/ranges.json \
  --attention-ranges calibration/grounding_dino/attention/ranges.json \
  --output models/groundingdino_swint_ogc_400x599_int8.onnx
```

## Depth Anything V2

The Metric Depth Small model uses the indoor Hypersim weights. Press **Estimate depth** to process the sample image or your own photo.
Toggle **Show depth map** to see the
original image; click a pixel to read its estimated distance.
All backends share the selected display range (0–5 m by default; 10 m and
20 m are also available). Dark means near, bright means far. Changing the
display range only changes colors, not the estimated distances.

Input is RGB, square-resized to 518 × 518 with ImageNet normalization.
COCO val2017 global Min/Max calibration quantizes the 48 fixed-weight MatMuls
to static tensor-wise UINT8 activations and channel-wise INT8 weights, expressed
as standard ONNX QuantizeLinear / MatMulInteger / Cast / Mul nodes.
The 24 dynamic-input Attention MatMuls explicitly quantize **both** operands with
fixed QuantizeLinear (tensor-wise UINT8), compute MatMulInteger with both
zero points, then Cast to FLOAT and multiply by the two scales.
Attention activation ranges use a second full 5,000-image COCO calibration pass.
ailia NPU keeps fixed weights compressed and uses uncompressed tiles for dynamic weights.
Ordinary FP32 MatMul is not silently quantized by the runtime.
An additional full 5,000-image COCO pass quantizes 28 convolutions using standard
QuantizeLinear / ConvInteger / Cast / scale / bias nodes. Activations are
tensor-wise UINT8; channel-wise 8-bit weights use UINT8 storage with zero point
128 for ORT compatibility, preserving the centered integer weights exactly.
The three narrow, high-resolution output-head convolutions remain FP32 because
NPU execution was slower. Softmax and ConvTranspose also remain FP32;
the graph is not fully INT8.
The explicit model quantization can change depth estimates;
this demo does not validate absolute distance accuracy.

### Benchmark

The demo opens `images/depth_anything_v2/demo1.png`. The published `depth-coco-val2017-conv-v4` benchmark used `images/bedroom/00000.jpg` at 518 × 518.
The table shows the median of three runs, excluding loading, preprocessing and drawing.

| Runtime | Median inference |
| --- | ---: |
| ailia CPU | 3,125.7 ms |
| ailia NPU | 2,045.1 ms |
| NXP ORT CPU | 2,796.2 ms |
| NXP ORT NPU | 2,575.9 ms |

In the earlier five-frame Bedroom output comparison, the ailia NPU output differed from the
preceding NPU model by 4.90 cm mean absolute difference (59.79 cm maximum).
The ailia CPU/NPU difference is 1.14 cm mean (23.84 cm maximum); against ORT CPU
it is 4.55 cm mean (50.15 cm maximum). These are output comparisons, not
ground-truth depth accuracy.

```sh
PYTHONPATH=./python python3 scripts/benchmark_depth.py --image images/bedroom/00000.jpg --output /tmp/depth-results.json
```

### Model conversion

Download the original ailia-models ONNX, then calibrate with **all 5,000 COCO
val2017 images** on the development host:

```sh
python3 -m pip install -r scripts/requirements-calibration.txt
curl -fL https://storage.googleapis.com/ailia-models/depth_anything_v2/depth_anything_v2_metric_hypersim_vits.onnx \
  -o /path/to/depth_anything_v2_metric_hypersim_vits.onnx
python3 scripts/calibrate_depth.py \
  --source /path/to/depth_anything_v2_metric_hypersim_vits.onnx \
  --coco-images /path/to/coco/val2017 \
  --coco-annotations /path/to/coco/annotations/instances_val2017.json \
  --output /path/to/depth-calibrated
```

After `completion.json` confirms 5,000 images, calibrate attention and then the 28 convolutions:

```sh
python3 scripts/calibrate_attention.py --model depth \
  --source /path/to/depth-calibrated/depth_anything_v2_metric_hypersim_vits_518_int8.onnx \
  --coco-images /path/to/coco/val2017 \
  --coco-annotations /path/to/coco/annotations/instances_val2017.json \
  --output /path/to/depth-fixed-attention
python3 scripts/calibrate_attention.py --model depth-conv \
  --source /path/to/depth-fixed-attention/depth_anything_v2_metric_hypersim_vits_518_int8.onnx \
  --coco-images /path/to/coco/val2017 \
  --coco-annotations /path/to/coco/annotations/instances_val2017.json \
  --output /path/to/depth-conv-calibrated
```

Rerun the same command to resume. Image hashes, ranges and completion checks
are saved in the output folder; no COCO images are bundled with the demo.

To regenerate the model using the already completed COCO calibration ranges:

```sh
python3 scripts/depth_convert.py \
  --source /path/to/depth_anything_v2_metric_hypersim_vits.onnx \
  --ranges calibration/depth_anything_v2/ranges.json \
  --attention-ranges calibration/depth_anything_v2/attention/ranges.json \
  --conv-ranges calibration/depth_anything_v2/convolution/ranges.json \
  --output models/depth_anything_v2_metric_hypersim_vits_518_int8.onnx
```

## ViT-B/16 INT4

Uses the public ailia-models `ViT-B_16-224-int4.onnx`, cached as
`models/vit_b16_224_int4.onnx`. Fixed MatMul weights use 4-bit MatMulNBits;
other operations remain floating point. No activation calibration is required.
Input is RGB, resized to 224 × 224 and normalized to [-1, 1].
Select **Classify** for a still image; press **Run** in Camera mode to classify incoming frames.
The published graph is unchanged, including its attention-map outputs.

### Benchmark

The benchmark uses `images/vit/input.jpg` and the public INT4 model.
The table shows the median of ten runs at batch size 1, excluding preprocessing, postprocessing and rendering.

| Runtime | Median inference | FPS |
| --- | ---: | ---: |
| ailia CPU | 780.7 ms | 1.28 |
| ailia NPU | 328.8 ms | 3.04 |
| NXP ORT CPU | 670.2 ms | 1.49 |
| NXP ORT NPU | 385.9 ms | 2.59 |

The demo fixes NXP ORT's CMA allocation to 512 MiB for this 960 MiB-CMA board.
Without this board setting, the vendor's 2 GiB default fails and falls back to CPU.
A separate profiling run confirmed all 72 MatMulNBits nodes execute on Neutron;
the measurements above have profiling disabled. ailia does not use this setting.

All four backends classified the example as **Labrador retriever** in all ten runs.

To reproduce each backend measurement:

```sh
PYTHONPATH=./python python3 scripts/benchmark_vit.py --backend ailia_npu --output /tmp/vit-ailia-npu.json
```

## ailia Speech / Whisper

Choose **Speech2Text** or run `sh launch.sh --model speech`. The default is **Large V3 Turbo** on **Neutron NPU**. You can also select Tiny, Base, Small, Medium, Large or Large V3 and switch to **NEON CPU** or **ailia SDK CPU**.
The first run downloads the selected weights and Silero VAD to `models/whisper/`. Large needs about 13 GB of free storage and Large V3 needs 6.5 GB.

- **WAV file** — Press **Transcribe** for the bundled sample or open a 16 kHz, 16-bit mono WAV up to 30 seconds long.
- **Microphone** — Press **Record** and then **Stop**. Recording ends automatically after 30 seconds. A USB microphone and `arecord` are required.

Select a language or use **Auto**. Enable **Diarization** for speaker labels. The waveform and partial transcript update during recognition. The final transcript includes timestamps. Processing time excludes downloads, model loading and idle time between audio chunks.

### Benchmark

The standard ailia Speech benchmark on i.MX95 used a 39.743-second Japanese recording (`ax.wav`).
Large V3 Turbo transcribed it in **23.727 seconds** on the Neutron NPU.

| Model | NXP ORT CPU (s) | ailia SDK CPU (s) | Neutron NPU (s) | NPU speedup vs. ailia SDK CPU |
| --- | ---: | ---: | ---: | ---: |
| Tiny | 36.899 | 24.506 | **2.614** | 9.37× |
| Base | 84.207 | 48.927 | **4.296** | 11.39× |
| Small | 324.350 | 149.467 | **10.793** | 13.85× |
| Medium | 1264.431 | 259.049 | **31.479** | 8.23× |
| Large V3 Turbo | 436.995 | 198.228 | **23.727** | 8.35× |

Times are averages of three runs after one warm-up with automatic language detection,
VAD off and diarization off. Both benchmarks exclude model loading and WAV file I/O.

- ailia Speech (`c10b3038`) measures `ailiaSpeechTranscribe` with greedy decoding.
- NXP ONNX Runtime 1.24.3 uses `CPUExecutionProvider`. The [ailia-models Whisper sample](https://github.com/ailia-ai/ailia-models/blob/35a19ec2ed4db1bfa6bcb10334f93fa74b471b17/audio_processing/whisper/whisper.py) reports total prediction time with `--onnx --ailia_audio -b`, including mel preprocessing and Python decoding. Medium and Large V3 Turbo also use `--fp16`. Tiny, Base and Small use the sample's default ORT exports (`.opt` encoder and `.opt2` decoder), while ailia uses `.opt3`.

## ailia LLM / Gemma 4

Run `sh launch.sh --model llm` or choose a Gemma scene in the model menu.
Select **E2B** or **E4B** and choose **llama.cpp** (CPU) or **ailia LLM NPU**.
**MTP** is off by default. Enable it to try speculative decoding.
The first message downloads the
required files to `models/gemma/` for offline use.

- **LLM** — Chat using a preset or your own prompt.
- **VLM** — Ask about the sample image or open your own.
- **ALM** — Transcribe or summarize the [sample audio](audio/demo.wav) or a microphone recording.
- **Tool Use** — Calculate, check the time or free disk space, or adjust a simulated air conditioner.

### Benchmark

Gemma 4 IT Q4_K_M on i.MX95, in tokens per second. Prefill used 256 input
tokens. Decode used 1,000 output tokens and excludes the first token.

| Runtime | MTP | E2B prefill | E2B decode | E4B prefill | E4B decode |
| --- | --- | ---: | ---: | ---: | ---: |
| llama.cpp | Off | 6.487 | 2.884 | 3.088 | 1.584 |
| ailia LLM NPU | Off | 90.718 | **3.324** | 36.145 | **2.006** |
| llama.cpp | On | 6.291 | 2.008 | 2.998 | 1.117 |
| ailia LLM NPU | On | **94.381** | 2.430 | **37.208** | 1.515 |

Each configuration ran once after warm-up with four threads and greedy sampling.
The CPU results are from December 16, 2026, and the NPU results from December 18.
The interactive demo uses six threads.

## Sample images and licenses

See [images/LICENSE.md](images/LICENSE.md) for the official sample images and Pixabay photo credits.
See [NOTICE.md](NOTICE.md) for third-party notices and licenses.

## Source layout

- `app.py` and `runtime.py` manage the interface, inference sessions and worker requests.
- `scenes/` contains the model-specific controls and inference code.
- `scripts/` contains setup, conversion and benchmark tools.
- `models/`, `images/` and `audio/` hold the models and sample inputs.
