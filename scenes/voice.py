"""Japanese text-to-speech with the ailia Voice ONNX models on i.MX95."""

import hashlib
import io
import json
import os
import shutil
import tempfile
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

from scenes import ROOT, quantization

MODELS = {"gpt-sovits": "GPT-SoVITS V2 Pro", "qwen3-tts": "Qwen3-TTS 0.6B"}
BACKENDS = {"npu": "Neutron NPU", "neon": "NEON CPU", "sdk": "ailia CPU"}
PRESETS = {
    "Short": "こんにちは。今日はいい天気ですね。",
    "Medium": "こんにちは。今日は新しいAIエンジンであるアイリアSDKを紹介します。",
    "Long": "音声合成は、テキストから自然な音声を生成する技術です。"
    "読み上げやアシスタント、ゲームのキャラクターなど、さまざまな用途で使われています。",
}
REFERENCE = "gpt-sovits/reference_audio_girl.wav"
TRANSCRIPT = "水をマレーシアから買わなくてはならない。"
DICTIONARY = "open_jtalk/open_jtalk_dic_utf_8-1.11"
ASSETS = json.loads((ROOT / "models/voice_manifest.json").read_text())
BASE = "https://storage.googleapis.com/ailia-models/"


def assets(model):
    prefixes = {
        "gpt-sovits": ("gpt-sovits-v2-pro/", DICTIONARY + "/"),
        "qwen3-tts": ("qwen3-tts/", "qwen3-tts-streaming/"),
    }[model]
    return [REFERENCE] + [name for name in ASSETS if name.startswith(prefixes)]


def missing_assets(folder, model):
    missing = []
    for name in assets(model):
        path = folder / name
        if not path.is_file() or path.stat().st_size != ASSETS[name]["bytes"]:
            missing.append(name)
    return missing, sum(ASSETS[name]["bytes"] for name in missing)


def prepare(folder, model, report):
    folder.mkdir(parents=True, exist_ok=True)
    missing, total = missing_assets(folder, model)
    if total > shutil.disk_usage(folder).free:
        # Keep the SD card usable on boards with a small root partition.
        folder = Path(tempfile.gettempdir()) / f"ailia-voice-{os.getuid()}"
        folder.mkdir(mode=0o700, exist_ok=True)
        info = folder.lstat()
        if folder.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise OSError(f"Unsafe temporary directory: {folder}")
        report(f"Using temporary storage: {folder}")
        missing, total = missing_assets(folder, model)
    if total > shutil.disk_usage(folder).free:
        raise OSError(f"Not enough space in {folder}. Download needs {total / 1e9:.2f} GB.")
    received = 0
    for name in missing:
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        digest = hashlib.sha256()
        try:
            report(f"Downloading {path.name}…")
            with urllib.request.urlopen(BASE + name, timeout=60) as response, tmp.open("wb") as out:
                while chunk := response.read(2**20):
                    digest.update(chunk)
                    out.write(chunk)
                    received += len(chunk)
                    if received % (8 * 2**20) < len(chunk):
                        report(f"Downloading {MODELS[model]}  {received / total:.0%}")
            if (
                tmp.stat().st_size != ASSETS[name]["bytes"]
                or digest.hexdigest() != ASSETS[name]["sha256"]
            ):
                raise ValueError(f"Download check failed for {path.name}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return folder


def open_model(folder, model, backend, report):
    import ailia_voice as voice

    folder = prepare(folder, model, report)
    report(f"Loading {MODELS[model]}…")
    with wave.open(str(folder / REFERENCE), "rb") as wav:
        if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
            raise ValueError("Invalid reference WAV")
        rate = wav.getframerate()
        pcm = (
            np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2").astype(np.float32) / 32768
        )
    is_gpt = model == "gpt-sovits"
    factory = voice.GPTSoVITSV2Pro if is_gpt else voice.Qwen3TTS
    env_id, mode = quantization.BACKENDS[backend]
    engine = factory(env_id=env_id, num_thread=6, memory_mode=11)
    try:
        quantization.set_quantization_mode(voice, engine, "ailiaVoiceSetQuantizationMode", mode)
        if is_gpt:
            gpt = folder / "gpt-sovits-v2-pro"
            engine.open(
                gpt / "t2s_encoder.onnx",
                gpt / "t2s_fsdec.onnx",
                gpt / "t2s_sdec.opt.onnx",
                gpt / "cnhubert.onnx",
                gpt / "vits.onnx",
                gpt / "sv.onnx",
            )
            engine.open_dictionary(
                folder / DICTIONARY, voice.AILIA_VOICE_DICTIONARY_TYPE_OPEN_JTALK
            )
            engine.set_reference_audio(
                TRANSCRIPT, voice.AILIA_VOICE_G2P_TYPE_GPT_SOVITS_JA, pcm, rate
            )
        else:
            qwen = folder / "qwen3-tts-streaming"
            tokenizer = folder / "qwen3-tts"
            engine.open(
                qwen / "qwen3_tts_encoder_0.6B.onnx",
                qwen / "qwen3_tts_prompt_0.6B_fp16.onnx",
                qwen / "qwen3_tts_codec_embedding_0.6B_fp16.onnx",
                qwen / "qwen3_tts_talker_0.6B_static_fp16.onnx",
                qwen / "qwen3_tts_code_predictor_0.6B_fp16.onnx",
                qwen / "qwen3_tts_decoder_window_0.6B_fp16.onnx",
                tokenizer / "vocab.json",
                tokenizer / "merges.txt",
            )
            engine.set_reference_audio(TRANSCRIPT, pcm, rate)
        return engine
    except Exception:
        engine.close()
        raise


def synthesize(engine, model, text):
    import ailia_voice as voice

    if not text.strip():
        raise ValueError("Enter Japanese text")
    language = voice.AILIA_VOICE_G2P_TYPE_GPT_SOVITS_JA if model == "gpt-sovits" else "ja"
    start = time.perf_counter()
    samples, rate = engine.synthesize_voice(text.strip(), language)
    elapsed = time.perf_counter() - start
    if samples is None or not rate or not np.isfinite(samples).all() or not np.any(samples):
        raise ValueError("No usable audio generated")
    pcm = np.rint(np.clip(samples, -1, 1) * 32767).astype("<i2")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", ""))
        wav.writeframes(pcm.tobytes())
    return stream.getvalue(), elapsed, pcm.size / rate


def worker(folder, model, backend, pipe):
    """Keep models and reference features resident until the scene or backend changes."""
    engine = None
    try:

        def report(message):
            pipe.send(("status", message))

        if backend == "npu":
            os.environ.setdefault(
                "AILIA_VOICE_NEUTRON_CMA_MIB", "192" if model == "gpt-sovits" else "320"
            )
        engine = open_model(folder, model, backend, report)
        while (text := pipe.recv()) is not None:
            report("Synthesizing…")
            pipe.send(("audio", synthesize(engine, model, text)))
    except EOFError:
        pass
    except Exception as exc:
        pipe.send(("error", str(exc) or type(exc).__name__))
    finally:
        if engine is not None:
            engine.close()
        pipe.close()
