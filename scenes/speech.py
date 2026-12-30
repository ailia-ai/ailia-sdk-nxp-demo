"""Speech model assets and a persistent, isolated ailia Speech session."""

import hashlib
import json
import shutil
import time
import urllib.request
from pathlib import Path

import numpy as np

from scenes import ROOT, audio, quantization

MODELS = {
    "tiny": "Tiny",
    "base": "Base",
    "small": "Small",
    "medium": "Medium",
    "large": "Large",
    "large_v3": "Large V3",
    "turbo": "Large V3 Turbo",
    "sensevoice": "SenseVoice Small",
}
ASSETS = json.loads((ROOT / "models/whisper_manifest.json").read_text())
VAD = "silero-vad/silero_vad_v6_2.onnx"


def whisper_assets(model):
    suffix = {
        "medium": "_fp16.opt3",
        "turbo": "_fp16.opt",
        "large": "",
        "large_v3": "",
    }.get(model, ".opt3")
    paths = [
        f"whisper/encoder_{model}{suffix}.onnx",
        f"whisper/decoder_{model}_fix_kv_cache{suffix}.onnx",
        VAD,
    ]
    if not suffix:
        paths.extend([name.replace(".onnx", "_weights.pb") for name in paths[:2]])
    return paths


def assets(model, speakers):
    if model == "sensevoice":
        paths = ["sensevoice/sensevoice_small_fp16.onnx", "sensevoice/sensevoice_small.model", VAD]
    else:
        paths = whisper_assets(model)
    if speakers:
        paths.extend(["pyannote-audio/segmentation.onnx", "pyannote-audio/speaker-embedding.onnx"])
    return paths


def prepare(folder, paths, report):
    folder.mkdir(parents=True, exist_ok=True)
    files = [folder / Path(name).name for name in paths]
    missing = [
        (name, path)
        for name, path in zip(paths, files)
        if not path.is_file() or path.stat().st_size != ASSETS[name]["bytes"]
    ]
    total = sum(ASSETS[name]["bytes"] for name, _ in missing)
    if total > shutil.disk_usage(folder).free:
        raise OSError(f"Insufficient space. Download needs {total / 1e9:.2f} GB.")
    received = 0
    for name, path in missing:
        tmp = path.with_suffix(path.suffix + ".tmp")
        digest = hashlib.md5(usedforsecurity=False)
        url = "https://storage.googleapis.com/ailia-models/" + name
        try:
            report(f"Downloading {path.name}")
            with urllib.request.urlopen(url, timeout=60) as response, tmp.open("wb") as out:
                while chunk := response.read(2**20):
                    out.write(chunk)
                    digest.update(chunk)
                    received += len(chunk)
                    if received % (8 * 2**20) < len(chunk):
                        report(f"Downloading speech model  {received / total:.0%}")
            if (
                digest.hexdigest() != ASSETS[name]["etag"]
                or tmp.stat().st_size != ASSETS[name]["bytes"]
            ):
                raise ValueError(f"Download check failed for {path.name}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    return [str(path) for path in files]


def open_model(folder, model, backend, live, speakers, send):
    import ailia_speech as speech

    if model == "sensevoice":
        engine_class = speech.SenseVoice
        model_type = speech.AILIA_SPEECH_MODEL_TYPE_SENSEVOICE_SMALL
    else:
        engine_class = speech.Whisper
        suffix = "LARGE_V3_TURBO" if model == "turbo" else model.upper()
        model_type = getattr(speech, "AILIA_SPEECH_MODEL_TYPE_WHISPER_MULTILINGUAL_" + suffix)

    files = prepare(folder, assets(model, speakers), lambda msg: send(("status", msg)))
    send(("status", f"Loading {MODELS[model]}…"))
    env_id, mode = quantization.BACKENDS[backend]
    engine = engine_class(
        env_id=env_id,
        memory_mode=11,
        flags=speech.AILIA_SPEECH_FLAG_LIVE if live else 0,
        callback=lambda text: send(("preview", text)),
    )
    quantization.set_quantization_mode(speech, engine, "ailiaSpeechSetQuantizationMode", mode)
    options = dict(segmentation_path=files[-2], embedding_path=files[-1]) if speakers else {}
    engine.open(
        files[0],
        files[1],
        model_type=model_type,
        vad_path=files[2],
        **options,
    )
    return engine


def segment(result):
    def stamp(t):
        return f"{int(t) // 60:02d}:{int(t) % 60:02d}.{int(t * 10) % 10}"

    speaker = result.get("speaker_id")
    label = f"Speaker {speaker}   " if speaker is not None else ""
    return f"{stamp(result['time_stamp_begin'])} – {stamp(result['time_stamp_end'])}    {label}{result['text'].strip()}"


def worker(config, requests, events):
    """Keep weights loaded across recordings. Only this process owns the native session."""
    try:
        engine = open_model(*config, events.send)
        events.send(("ready", None))
        elapsed = 0
        while True:
            message = requests.get()
            if message is None:
                return
            pcm, complete, language = message
            data = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            start = time.perf_counter()
            for result in engine.transcribe_step(data, audio.RATE, complete, lang=language):
                events.send(("segment", segment(result)))
            elapsed += time.perf_counter() - start
            if complete:
                events.send(("done", round(elapsed * 1000)))
                elapsed = 0
            else:
                events.send(("consumed", None))
    except Exception as exc:
        events.send(("error", str(exc) or type(exc).__name__))
    finally:
        events.close()
