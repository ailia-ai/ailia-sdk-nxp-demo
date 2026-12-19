# ailia SDK binary

`linux/arm64-v8a/libailia.so`: ailia SDK 1.7 (NXP NPU対応版), Linux ARM64.
Includes NEON INT8 MatMul packing and 4×4/4×8 tiles, plus the batched FP32
2×2 MatMul path used by SAM 2 RoPE.
Also includes spatial ConvInteger, compressed fixed weights, fused UINT8
epilogues/lookup tables, and native integer feature-map operations.
CPU 2D ConvInteger uses bounded spatial tiles, shared NEON SDOT kernels and
cached fixed weights, with exact INT32 accumulation and zero-point correction.
Runtime source revision: `c8e3d217e`, including dynamic-integer fusion and
direct SDOT packing, refactored into shared CPU execution, ordered output
conversion and shape-based dispatch, with the automatic NXP execution policy
(standard ONNX integer-operator backend). NPU placement, weight staging and
device requantization no longer read tuning environment variables. The former
CPU LayerNorm tuning overrides are also removed.
Floating MatMul and fused floating Attention are not implicitly quantized.
Dynamic integer execution requires explicit ONNX quantization operators.
Small or narrow dynamic integer products use fused NEON MatMul/Cast/scaling
with parallel direct RHS packing; sufficiently large products use NPU tiles.
Constant and dynamic quantization coefficients share this execution policy
and CPU kernel, including ordered FLOAT/FP16/UINT8 output conversion.
Standalone CPU MatMulInteger caches packed constant weights and shares the direct
NEON RHS packer; dynamic weights and zero points remain per-inference inputs.
This build includes persistent compressed fixed INT8 weights
and exact FP32 Softmax/QuantizeLinear fusion inside mixed Attention segments.
Source-file hashes are recorded in the model manifests.
The bundled integer models require this runtime; replace models and library
together. Dedicated static-QDQ MatMul/Conv NPU pattern recognition was removed.
This is not the public pip SDK binary. See `../NOTICE.md` and the SDK terms
in `../licenses/`. No license key, Python binding or Neutron driver is bundled here.

Built/tested on NXP i.MX Distro 6.18-wrynose. Required ELF symbol versions
include GLIBC_2.43, GLIBCXX_3.4.32 and CXXABI_1.3.15. Older BSP images require
a compatible rebuild; replacing the library alone is not sufficient.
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
The ARM64 library includes the i.MX95 model loading optimizations from `ailia-speech` revision `9304fbfd`.
Whisper uses the highest SDK environment ID plus one for Neutron and plus two for NEON.
The standard SDK CPU option uses environment 0.

## ailia LLM

The Gemma scenes use the standard ailia LLM Python binding (`ailia_llm`)
and `linux/arm64-v8a/libailia_llm.so`. Keep `libailia_llm_neutron.so` next
to the main library for the Neutron backend. The CPU backend uses llama.cpp.
Both backends support streaming, MTP, images, audio and tool calls through the same API.
The GGUF downloads are pinned in `models/gemma_manifest.json`.

The ARM64 core comes from `ailia-llm` revision `4e737e79` on the `nxp` branch.
It speeds up greedy Tool Use sampling (`top_k=1`) with and without MTP.
The Neutron plug-in is unchanged from `1aa1e1a0`.
Both support mixed text and media prefill for Gemma 4 E2B and E4B.
The plug-in reserves space for MTP assistant weights and groups attention
heads when verifying four tokens.
Update both libraries together to process up to 256 tokens in each block.
The Neutron plug-in includes the Gemma 4 audio and vision encoders. The ARM64 core was built on
i.MX95 with the CPU and Neutron backends and statically linked llama.cpp.
