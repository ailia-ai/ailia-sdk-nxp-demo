# ailia Vision, Speech, Voice and LLM / i.MX95 Demo

Run vision, speech recognition, text-to-speech and chat demos on the i.MX95.
Choose a model from the upper-left menu. The demo opens with YOLOX-S 320 on the ailia NPU.

| YOLOX-S 320 | SAM 2.1 Tiny |
| --- | --- |
| ![YOLOX-S 320 detection](screenshot/yolox.png) | ![SAM 2.1 Tiny segmentation](screenshot/sam2.png) |
| **Grounding DINO** | **Depth Anything V2** |
| ![Grounding DINO detection](screenshot/grounding-dino.png) | ![Depth Anything V2 metric depth](screenshot/depth-anything-v2.png) |
| **ViT-B/16 INT4** | **Whisper** |
| ![ViT-B/16 INT4 classification](screenshot/vit.png) | ![Whisper speech recognition](screenshot/speech.png) |
| **GPT-SoVITS V2 Pro** | **Qwen3-TTS 0.6B** |
| ![GPT-SoVITS Japanese speech synthesis](screenshot/gpt-sovits.png) | ![Qwen3-TTS Japanese speech synthesis](screenshot/qwen3-tts.png) |
| **Gemma 4 E2B** | |
| ![Gemma 4 E2B answering a question on the i.MX95 Neutron NPU](screenshot/llm.png) | |

## Requirements

- i.MX95, HDMI display, and mouse
- NXP i.MX Distro `6.18-wrynose` (Linux ARM64, Weston/Wayland)
- Python 3, NumPy, OpenCV, GTK3, PyGObject, and Cairo
- `ailia==1.7.0.0`, `ailia-llm==1.5.3`, `ailia-speech==1.6.1`, `ailia-voice==1.7.0.0`, `ailia-tokenizer==1.7.0`, and a valid ailia license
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

python3 -m pip install --target ./python --no-deps ailia==1.7.0.0 ailia-llm==1.5.3 ailia-speech==1.6.1 ailia-voice==1.7.0.0 ailia-tokenizer==1.7.0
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
Whisper, SenseVoice, Voice and Gemma download their weights on first use. Keep Grounding DINO's ONNX file and its `.dataNN` weight files together.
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
| [Whisper / SenseVoice](#ailia-speech--whisper-and-sensevoice) | `sh launch.sh --model speech` | Transcribe a WAV file or microphone input. |
| [GPT-SoVITS V2 Pro](#ailia-voice) | `sh launch.sh --model gpt-sovits` | Synthesize Japanese text at 32 kHz. |
| [Qwen3-TTS 0.6B](#ailia-voice) | `sh launch.sh --model qwen3-tts` | Synthesize Japanese text at 24 kHz. |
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

The 320 × 320 model uses INT8 convolution weights and UINT8 activations. CPU and NPU rounding can differ.

### Benchmark

All four backends used the same INT8 model and `images/yolox/input.jpg`.
The table shows the median of ten runs at batch size 1, excluding preprocessing, NMS and rendering.

| Runtime | Median inference | FPS |
| --- | ---: | ---: |
| ailia CPU | 436.9 ms | 2.29 |
| ailia NPU | 114.8 ms | 8.71 |
| NXP ORT CPU | 793.9 ms | 1.26 |
| NXP ORT NPU | 795.7 ms | 1.26 |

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

Evaluation used the calibration images. The demo uses a score threshold of 0.4 and NMS of 0.45.

For accuracy evaluation, use `scripts/evaluate_yolox.py --annotations ...
--images ... --detections detections.json`. Score saved detections on the host
with the same script's `--score-only --annotations ... --detections detections.json`.

<details>
<summary>Model conversion</summary>

Use all 5,000 COCO val2017 images and their annotations.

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

</details>

## SAM 2.1 Tiny

Left-click to mark the foreground and right-click to mark the background.
In Video mode, press **Track 5 frames** to follow the selected object.

In NPU mode, the 512 × 512 model runs the quantized image encoder and memory attention on the NPU. The remaining components run on the CPU.

### Benchmark

Median of three five-frame Bedroom runs after one warm-up sequence, using the same two points. Component times are averages per call within each run.

| Component | Calls / video | ailia CPU | ailia NPU | NXP ORT CPU | NXP ORT NPU |
|---|---:|---:|---:|---:|---:|
| Image Encoder (ms / call) | 5 | 1,807.7 | 886.4 | 2,282.1 | 2,199.6 |
| Mask Decoder (ms / call) | 5 | 126.5 | 126.3 | 172.3 | 178.7 |
| Memory Attention (ms / call) | 4 | 882.2 | 516.5 | 1,502.5 | 1,497.7 |
| Memory Encoder (ms / call) | 5 | 236.8 | 236.7 | 309.7 | 300.9 |
| Full five-frame sequence (s) | — | 14.81 | 8.71 | 20.32 | 19.81 |

Sequence time includes image loading and pre/post-processing. ORT NPU produced incorrect tracking masks in this test.

In an earlier Bedroom comparison against FP32 masks, mean IoU was 96.07% for host ORT CPU and 95.71% for ailia NPU.

```sh
PYTHONPATH=./python python3 scripts/benchmark_sam2.py --backend ailia_npu --output /tmp/sam-results.json
```

<details>
<summary>Model conversion</summary>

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

The converter saves models under `models/` in the output directory. Rerun the command to resume.

</details>

## Grounding DINO

Choose a preset or enter English categories separated by periods, then press **Detect**.
Use `--caption` to set the prompt at launch.

The 400 × 599 Swin-T model uses 8-bit matrix multiplication. In ailia NPU mode, Neutron handles fixed-weight products and the CPU handles dynamic products with NEON.

### Benchmark

Median inference time over three runs with `images/grounding_dino/demo.jpg` and the default prompt (`Horse. Clouds. Grasses. Sky. Hill.`).

| Runtime | Median inference |
| --- | ---: |
| ailia CPU | 6,104.4 ms |
| ailia NPU | 3,840.2 ms |
| NXP ORT CPU | 7,531.2 ms |
| NXP ORT NPU | 6,979.8 ms |

ORT NPU returned 14 detections and results may vary between runs. The other three backends returned 15.

```sh
PYTHONPATH=./python python3 scripts/benchmark_grounding.py --output /tmp/grounding-results.json
```

<details>
<summary>Model conversion</summary>

Calibrate the [Grounding DINO model](https://github.com/ailia-ai/ailia-models/tree/master/object_detection/groundingdino) on all 5,000 COCO val2017 images.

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

Next, calibrate attention using both the 80 COCO categories and the default prompt.

```sh
python3 scripts/calibrate_attention.py --model grounding \
  --source /path/to/grounding-calibrated/models/groundingdino_swint_ogc_400x599_int8.onnx \
  --vocab models/grounding_tokenizer/vocab.txt \
  --coco-images /path/to/coco/val2017 \
  --coco-annotations /path/to/coco/annotations/instances_val2017.json \
  --output /path/to/grounding-fixed-attention
```

Copy the validated ONNX model and its weight shards into `models/`.
To reuse the bundled calibration ranges, run the following command.

```sh
python3 scripts/grounding_convert.py --source groundingdino_swint_ogc.onnx \
  --ranges calibration/grounding_dino/ranges.json \
  --attention-ranges calibration/grounding_dino/attention/ranges.json \
  --output models/groundingdino_swint_ogc_400x599_int8.onnx
```

</details>

## Depth Anything V2

Press **Estimate depth**, then click a pixel to read its estimated distance in meters.
Toggle **Show depth map** to switch between the original image and the depth map.

The indoor Metric Depth Small model uses 518 × 518 inputs. It combines 8-bit matrix multiplications and 28 quantized convolutions with FP32 operations.

### Benchmark

The benchmark used `images/bedroom/00000.jpg` (median of three runs, inference only). The demo opens `images/depth_anything_v2/demo1.png`.

| Runtime | Median inference |
| --- | ---: |
| ailia CPU | 3,125.7 ms |
| ailia NPU | 2,045.1 ms |
| NXP ORT CPU | 2,796.2 ms |
| NXP ORT NPU | 2,575.9 ms |

Across five Bedroom frames, ailia CPU and NPU depth estimates differed by 1.14 cm on average (23.84 cm maximum). Absolute distance accuracy was not evaluated.

```sh
PYTHONPATH=./python python3 scripts/benchmark_depth.py --image images/bedroom/00000.jpg --output /tmp/depth-results.json
```

<details>
<summary>Model conversion</summary>

Download the original ONNX model and calibrate it on all 5,000 COCO val2017 images.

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

To reuse the bundled calibration ranges, run the following command.

```sh
python3 scripts/depth_convert.py \
  --source /path/to/depth_anything_v2_metric_hypersim_vits.onnx \
  --ranges calibration/depth_anything_v2/ranges.json \
  --attention-ranges calibration/depth_anything_v2/attention/ranges.json \
  --conv-ranges calibration/depth_anything_v2/convolution/ranges.json \
  --output models/depth_anything_v2_metric_hypersim_vits_518_int8.onnx
```

</details>

## ViT-B/16 INT4

Press **Classify** to see the top five ImageNet predictions.
The demo uses the original 224 × 224 INT4 model from ailia-models with 4-bit MatMulNBits weights.

### Benchmark

The benchmark uses `images/vit/input.jpg` and the public INT4 model.
The table shows the median of ten runs at batch size 1, excluding preprocessing, postprocessing and rendering.

| Runtime | Median inference | FPS |
| --- | ---: | ---: |
| ailia CPU | 780.7 ms | 1.28 |
| ailia NPU | 328.8 ms | 3.04 |
| NXP ORT CPU | 670.2 ms | 1.49 |
| NXP ORT NPU | 385.9 ms | 2.59 |

All four backends identified the **Labrador retriever** in all ten runs.
With a 512 MiB CMA allocation, a separate ORT profile confirmed that all 72 MatMulNBits nodes ran on Neutron.

```sh
PYTHONPATH=./python python3 scripts/benchmark_vit.py --backend ailia_npu --output /tmp/vit-ailia-npu.json
```

## ailia Speech / Whisper and SenseVoice

Choose **Speech2Text** to transcribe audio with **Large V3 Turbo** on **Neutron NPU** by default.
Select **SenseVoice Small** for an alternative to Whisper. The first run downloads its FP16 model and tokenizer (about 470 MB).
Speech and Voice share the [same quantization settings](sdk/README.md#speech-and-voice-quantization).
Use `--backend ailia_npu` for automatic INT8 acceleration, `--backend neon` for
CPU-only INT8, or `--backend ailia_cpu` for the standard SDK CPU path.
Earlier versions of the Speech demo used `ailia_cpu` for NEON CPU.

When upgrading, rerun `python3 scripts/copy_sdk.py --install-npu --package-dir ./python/ailia`
to install the matching Speech and Voice libraries. Keep the pip Python bindings unchanged.

The first run downloads the selected model and Silero VAD. Allow 13 GB for Large or 6.5 GB for Large V3.

- **WAV file** — Press **Transcribe** for the bundled sample or open a 16 kHz, 16-bit mono WAV. The demo streams the file in real time until the end or until you press **Stop**.
- **Microphone** — Press **Record** to transcribe continuously until you press **Stop**. A USB microphone and `arecord` are required.

Both inputs support continuous transcription without a time limit. The waveform shows the last 30 seconds. **Live Transcribe** (off by default) lets the recognizer process shorter buffers. Use **Auto** for language detection and **Diarization** for speaker labels.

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
- NXP ONNX Runtime 1.24.3 uses `CPUExecutionProvider`. The [ailia-models Whisper sample](https://github.com/ailia-ai/ailia-models/blob/35a19ec2ed4db1bfa6bcb10334f93fa74b471b17/audio_processing/whisper/whisper.py) uses `--onnx --ailia_audio -b` plus `--fp16` for Medium and Large V3 Turbo. ORT timings include mel preprocessing and Python decoding.

## ailia Voice

Select **GPT-SoVITS V2 Pro** or **Qwen3-TTS 0.6B**. Choose **Short**, **Medium**
or **Long**, or enter Japanese text. Press **Synthesize** to generate audio.
**Play** uses the default ALSA output through `aplay`. **Save WAV…** works
without an audio device. The display shows the generated audio duration,
synthesis time and real-time factor (RTF). RTF below 1 means synthesis
took less time than playback.

The first request downloads the [model files](models/voice_manifest.json)
to `models/voice/`. Allow 1.6 GB for GPT-SoVITS including the Open JTalk
dictionary and 2.4 GB for Qwen3-TTS. Both use the same Japanese reference
recording and transcript. If the model does not fit on the SD card, the demo
tries the system temporary directory instead. On i.MX95 this uses RAM and
requires a new download after reboot. Use `--models` with a larger storage
device for a persistent cache.

The first synthesis includes reference processing.
Repeated requests reuse the loaded model and reference until you cancel,
change the backend, switch models or close the demo.

| Backend | Launch option | Environment | Quantization |
| --- | --- | --- | --- |
| Neutron NPU (default) | `--backend ailia_npu` | AUTO | INT8 |
| NEON CPU | `--backend neon` | CPU | INT8 |
| ailia CPU | `--backend ailia_cpu` | CPU | NONE |

Neutron accelerates selected prefill projections and waveform convolutions
in GPT-SoVITS V2 Pro and Qwen3-TTS. The remaining operations run on the CPU.
If Neutron is unavailable, INT8 inference falls back to NEON. See
[Neutron CMA memory](#neutron-cma-memory) if memory is limited.

To upgrade an existing installation, install the Voice package, then copy
the bundled libraries. The final command also starts synthesis.

```sh
python3 -m pip install --target ./python --no-deps ailia-voice==1.7.0.0
python3 scripts/copy_sdk.py --install-npu --package-dir ./python/ailia
sh launch.sh --model gpt-sovits --synthesize 'こんにちは。'
```

## ailia LLM / Gemma 4

Choose **E2B** or **E4B** with **llama.cpp** (CPU) or **ailia LLM NPU**. Speculative decoding (**MTP**) is off by default.
The first message downloads the model to `models/gemma/` for offline use.

- **LLM** — Chat using a preset or your own prompt.
- **VLM** — Ask about the sample image or open your own. Neutron preserves the aspect ratio and uses up to 256 image tokens. Larger images can take longer to process.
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

## Neutron CMA memory

Each ailia library reserves one contiguous DMA buffer per process when it
first uses Neutron. Instances of the same library share the buffer.
For one library, the default of 512 MiB usually works without configuration.

| Environment variable | Library | Default |
| --- | --- | ---: |
| `AILIA_NEUTRON_CMA_MIB` | ailia SDK (vision) | 512 MiB |
| `AILIA_LLM_NEUTRON_CMA_MIB` | ailia LLM (Gemma) | 512 MiB |
| `AILIA_VOICE_NEUTRON_CMA_MIB` | ailia Voice (text to speech) | 192 MiB for GPT-SoVITS, 320 MiB for Qwen3-TTS |
| `AILIA_SPEECH_NEUTRON_CMA_MIB` | ailia Speech (Whisper) | 512 MiB |

The Voice worker uses smaller buffers than the library default of 512 MiB
to reduce allocation failures on the board. Projections that do not fit
run on the CPU.

Set the variables before launching the demo or opening the first model.
When using multiple libraries in one process, set a size for each so that
each library loads its own driver instance. The following example allocates
320 MiB for Gemma 4 E2B and 192 MiB for Whisper Tiny.

```sh
export AILIA_LLM_NEUTRON_CMA_MIB=320
export AILIA_SPEECH_NEUTRON_CMA_MIB=192
```

Use decimal integers in MiB without a unit suffix. The accepted range is
25–512. **Use 129–512 MiB on this BSP.** With 128 MiB or less the driver
can reserve an extra 512 MiB and stall inference. The SDK uses the CPU
for these small budgets. Avoid them for Speech and LLM.

Check `grep -E 'CmaTotal|CmaFree' /proc/meminfo` before choosing sizes.
Each allocation needs a contiguous region. Smaller buffers leave less
space for resident weights. The SDK runs layers that do not fit on the
CPU. Speech and LLM may need to copy weights during inference.
