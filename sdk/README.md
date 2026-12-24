# ailia SDK binary

`linux/arm64-v8a/libailia.so`: ailia SDK 1.7 (NXP NPU対応版), Linux ARM64.
Includes NEON INT8 MatMul packing and 4×4/4×8 tiles, plus the batched FP32
2×2 MatMul path used by SAM 2 RoPE.
Also includes spatial ConvInteger, packed fixed weights, fused UINT8
epilogues/lookup tables, and native integer feature-map operations.
CPU 2D ConvInteger uses bounded spatial tiles, shared NEON SDOT kernels and
cached fixed weights, with exact INT32 accumulation and zero-point correction.
SDK revision `8c46edade2` uses dynamic integer fusion, direct SDOT packing
and shape-based dispatch. The SDK shares a bounded Neutron buffer across
networks and runs layers that exceed its capacity on the CPU.
See [Neutron CMA memory](../README.md#neutron-cma-memory) for configuration.
Floating MatMul and fused floating Attention are not implicitly quantized.
Dynamic integer execution requires explicit ONNX quantization operators.
Small or narrow dynamic integer products use fused NEON MatMul/Cast/scaling
with parallel direct RHS packing; sufficiently large products use NPU tiles.
Constant and dynamic quantization coefficients share this execution policy
and CPU kernel, including ordered FLOAT/FP16/UINT8 output conversion.
Standalone CPU MatMulInteger caches packed constant weights and shares the direct
NEON RHS packer; dynamic weights and zero points remain per-inference inputs.
Neutron uses four streams of 32 rows each for INT8 and INT4 weights.
Each reduction tile covers at most 2048 columns. Row batches are sized
to keep each quantized input tile within 192 KiB. Split products are
accumulated in INT32 before applying the output multiplier.
Mixed Attention segments retain exact FP32 Softmax/QuantizeLinear fusion.
The Depth Anything V2 and Grounding DINO manifests record the SDK revision and binary SHA-256.
The bundled integer models require this runtime; replace models and library
together. Dedicated static-QDQ MatMul/Conv NPU pattern recognition was removed.
This is not the public pip SDK binary. See `../NOTICE.md` and the SDK terms
in `../licenses/`. No license key, Python binding or Neutron driver is bundled here.

Tested on NXP i.MX Distro 6.18-wrynose. The bundled libraries
require GLIBC_2.43, GLIBCXX_3.4.32 and CXXABI_1.3.15. Older BSP images
require a compatible rebuild.
Unneeded symbols have been stripped from this distribution copy.

With the demo stopped, run these commands from the repository root on the i.MX95:

```sh
python3 -m pip install --target ./python --no-deps ailia==1.7.0.0 ailia-llm==1.5.3 ailia-speech==1.6.1 ailia-tokenizer==1.7.0
python3 scripts/copy_sdk.py --install-npu --package-dir ./python/ailia
```

To save the original pip libraries, run this before installing the NPU libraries:

```sh
python3 scripts/copy_sdk.py --export-pip --package-dir ./python/ailia
# Writes sdk/from-pip/linux/arm64-v8a/ (ignored by Git).
```

The installer replaces `libailia.so` in `ailia` and `libailia_llm.so` in `ailia_llm`.
It adds `libailia_llm_neutron.so` alongside the latter. The Python bindings stay unchanged.
For a virtual environment, omit `--package-dir` and use that environment's Python.

## ailia Speech

The installer also replaces `libailia_speech.so` in `ailia_speech`.
The i.MX95 binary was built from `ailia-speech` revision `5d396a93` with
GCC 15.2 and `BUILD_NEUTRON=ON`. It retains configurable CMA allocation.
Whisper uses fixed environment IDs independent of SDK enumeration.

| Backend | `env_id` |
| --- | ---: |
| ailia SDK CPU | 0 |
| NEON CPU | 99 |
| Neutron NPU | 100 |

Install the updated Speech library together with the demo code.
Earlier builds derived the Whisper IDs from the highest SDK environment ID.

## ailia LLM

The Gemma scenes use the standard ailia LLM Python binding (`ailia_llm`)
and `linux/arm64-v8a/libailia_llm.so`. Keep `libailia_llm_neutron.so` next
to the main library for the Neutron backend. The CPU backend uses llama.cpp.
Both backends support streaming, MTP, images, audio and tool calls through the same API.
The GGUF downloads are pinned in `models/gemma_manifest.json`.

The ARM64 core and Neutron plug-in use the variable-resolution build from
`ailia-llm` revision `cb5355b2`. The plug-in also includes the CMA driver
changes from `ff489f01`. Install both libraries together.
The core links llama.cpp statically. The plug-in includes the Gemma 4
audio and vision encoders and supports mixed text and media prefill.

For E2B and E4B, Neutron fits each image into at most 256 tokens, preserving
its aspect ratio and padding to multiples of 48 pixels. The chat preview
size does not affect inference.

## ailia Voice

`linux/arm64-v8a/libailia_voice.so` was built from ailia Voice revision
`632d4269` with `BUILD_NEUTRON=ON` for Linux ARM64. Use the ailia Voice
1.7.0.0 Python package with the bundled ailia SDK. Voice uses environment
IDs 0 (ailia CPU), 99 (NEON CPU) and 100 (Neutron NPU).
