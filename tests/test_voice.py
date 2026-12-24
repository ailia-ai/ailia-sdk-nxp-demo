"""Model selection, verified assets and repeated synthesis without a native SDK."""

import hashlib
import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from scenes import voice


class VoiceTests(unittest.TestCase):
    def test_assets(self):
        gpt = set(voice.assets("gpt-sovits"))
        qwen = set(voice.assets("qwen3-tts"))
        self.assertEqual(gpt & qwen, {voice.REFERENCE})
        self.assertEqual(gpt | qwen, set(voice.ASSETS))
        for paths in (gpt, qwen):
            self.assertEqual(sum(p.endswith(".onnx") for p in paths), 6)
        for record in voice.ASSETS.values():
            self.assertGreater(record["bytes"], 0)
            self.assertRegex(record["sha256"], "^[0-9a-f]{64}$")

    @patch("scenes.voice.urllib.request.urlopen")
    def test_download_and_reuse(self, get):
        record = {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(voice, "ASSETS", {voice.REFERENCE: record}),
        ):
            folder = Path(tmp)
            path = folder / voice.REFERENCE
            get.side_effect = [io.BytesIO(b"bad"), io.BytesIO(b"abc")]
            with self.assertRaisesRegex(ValueError, "Download check failed"):
                voice.prepare(folder, "gpt-sovits", Mock())
            self.assertFalse(path.exists())
            self.assertFalse(list(folder.rglob("*.tmp")))
            voice.prepare(folder, "gpt-sovits", Mock())
            voice.prepare(folder, "gpt-sovits", Mock())
            self.assertEqual(get.call_count, 2)
            self.assertEqual(path.read_bytes(), b"abc")

    @patch("scenes.voice.urllib.request.urlopen")
    def test_low_disk_space(self, get):
        record = {"bytes": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(voice, "ASSETS", {voice.REFERENCE: record}),
            patch("tempfile.gettempdir", return_value=tmp),
            patch("shutil.disk_usage") as disk,
        ):
            folder = Path(tmp) / "models"
            disk.side_effect = lambda p: Mock(free=0 if p == folder else 100)
            get.return_value = io.BytesIO(b"abc")
            cache = voice.prepare(folder, "gpt-sovits", Mock())
            self.assertNotEqual(cache, folder)
            self.assertEqual(voice.prepare(folder, "gpt-sovits", Mock()), cache)
            get.assert_called_once()
            self.assertEqual((cache / voice.REFERENCE).read_bytes(), b"abc")

    @patch("scenes.voice.prepare")
    def test_open_and_synthesize(self, prepare):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            prepare.return_value = folder
            reference = folder / voice.REFERENCE
            reference.parent.mkdir()
            with wave.open(str(reference), "wb") as wav:
                wav.setparams((1, 2, 40000, 0, "NONE", ""))
                wav.writeframes(b"\x10\x00" * 16)
            for model in voice.MODELS:
                gpt = model == "gpt-sovits"
                rate = 32000 if gpt else 24000
                for backend, env_id, mode in (("sdk", 0, 0), ("neon", 0, 1), ("npu", -1, 1)):
                    api = Mock()
                    factory = api.GPTSoVITSV2Pro if gpt else api.Qwen3TTS
                    with (
                        self.subTest(model=model, backend=backend),
                        patch.dict("sys.modules", {"ailia_voice": api}),
                    ):
                        engine = voice.open_model(folder, model, backend, Mock())
                        factory.assert_called_once_with(env_id=env_id, num_thread=6, memory_mode=11)
                        engine.set_quantization_mode.assert_called_once_with(mode)
                        self.assertEqual(
                            [c[0] for c in engine.method_calls[:2]],
                            ["set_quantization_mode", "open"],
                        )
                        self.assertEqual(engine.open_dictionary.called, gpt)
                        self.assertTrue(
                            all(
                                str(p.relative_to(folder)) in voice.assets(model)
                                for p in engine.open.call_args.args
                            )
                        )
                        engine.set_reference_audio.assert_called_once()
                        engine.synthesize_voice.return_value = np.full(rate, 0.25), rate
                        data, elapsed, duration = voice.synthesize(engine, model, " こんにちは。 ")
                        language = api.AILIA_VOICE_G2P_TYPE_GPT_SOVITS_JA if gpt else "ja"
                        engine.synthesize_voice.assert_called_once_with("こんにちは。", language)
                        self.assertEqual(duration, 1)
                        self.assertGreaterEqual(elapsed, 0)
                        with wave.open(io.BytesIO(data)) as output:
                            self.assertEqual(output.getparams()[:4], (1, 2, rate, rate))

    def test_invalid_output(self):
        engine = Mock()
        with patch.dict("sys.modules", {"ailia_voice": Mock()}):
            for samples in (None, np.zeros(12), np.array([np.nan]), np.array([np.inf])):
                engine.synthesize_voice.return_value = samples, 24000
                with self.assertRaises(ValueError):
                    voice.synthesize(engine, "qwen3-tts", "こんにちは。")

    @patch("scenes.voice.synthesize")
    @patch("scenes.voice.open_model")
    def test_worker_reuses_and_releases_model(self, open_model, synthesize):
        pipe = Mock()
        pipe.recv.side_effect = ["一回目", "二回目", None]
        with patch.dict(voice.os.environ, clear=True):
            voice.worker(Path("."), "gpt-sovits", "npu", pipe)
            self.assertEqual(voice.os.environ["AILIA_VOICE_NEUTRON_CMA_MIB"], "192")
        open_model.assert_called_once()
        self.assertEqual(synthesize.call_count, 2)
        open_model.return_value.close.assert_called_once()
        pipe.close.assert_called_once()
