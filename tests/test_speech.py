import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from unittest.mock import Mock, patch

from scenes import speech


class SpeechTests(unittest.TestCase):
    def test_assets(self):
        paths = set()
        for model in speech.MODELS:
            names = speech.assets(model, True)
            self.assertIn("encoder_", names[0])
            self.assertIn("decoder_", names[1])
            self.assertEqual(names[:-2], speech.assets(model, False))
            self.assertEqual(
                sum(p.endswith(".pb") for p in names), 2 if model in ("large", "large_v3") else 0
            )
            paths.update(names)
        self.assertEqual(paths, set(speech.ASSETS))

    @patch("scenes.speech.prepare", return_value=["encoder", "decoder", "vad"])
    def test_whisper_backends(self, prepare):
        api = Mock()
        with patch.dict("sys.modules", {"ailia_speech": api}):
            for backend, env_id, mode in (("sdk", 0, 0), ("neon", 0, 1), ("npu", -1, 1)):
                with self.subTest(backend=backend):
                    api.reset_mock()
                    engine = speech.open_model(Path("."), "tiny", backend, False, False, Mock())
                    engine.set_quantization_mode.assert_called_once_with(mode)
                    self.assertEqual(
                        [c[0] for c in engine.method_calls], ["set_quantization_mode", "open"]
                    )
                    self.assertEqual(api.Whisper.call_args.kwargs["env_id"], env_id)

    @patch("scenes.speech.urllib.request.urlopen")
    def test_cache_and_incomplete_download(self, request):
        data = b"model"
        manifest = {
            "whisper/test": {
                "bytes": len(data),
                "etag": hashlib.md5(data, usedforsecurity=False).hexdigest(),
            }
        }
        with tempfile.TemporaryDirectory() as d, patch.dict(speech.ASSETS, manifest):
            folder = Path(d)
            request.side_effect = [io.BytesIO(b"bad"), io.BytesIO(data)]
            with self.assertRaises(ValueError):
                speech.prepare(folder, list(manifest), Mock())
            self.assertEqual(list(folder.iterdir()), [])
            for _ in range(2):
                speech.prepare(folder, list(manifest), Mock())
            self.assertEqual(request.call_count, 2)
            self.assertEqual((folder / "test").read_bytes(), data)

    @patch("scenes.speech.open_model")
    def test_stream_and_reuse(self, load):
        events = Mock()
        queue = Queue()
        text = {"time_stamp_begin": 1, "time_stamp_end": 2.5, "speaker_id": 0, "text": " テスト"}
        load.return_value.transcribe_step.side_effect = [[text], [text]]
        for done in (False, True, True):
            queue.put((bytes(128), done, "ja"))
        queue.put(None)
        speech.worker((), queue, events)
        load.assert_called_once()
        calls = load.return_value.transcribe_step.call_args_list
        self.assertEqual([(len(c.args[0]), c.args[2]) for c in calls], [(128, True), (64, True)])
        self.assertEqual(
            [call.args[0][0] for call in events.send.call_args_list],
            ["ready", "segment", "done", "segment", "done"],
        )
        self.assertEqual(
            events.send.call_args_list[1].args[0][1], "00:01.0 – 00:02.5    Speaker 0   テスト"
        )

    @patch("scenes.speech.open_model")
    def test_backlog_preserves_audio_and_finalizes_once(self, load):
        requests = Queue()
        for i in range(23):
            requests.put((i.to_bytes(2, "little"), i == 22, "en"))
        requests.put(None)
        load.return_value.transcribe_step.return_value = []
        events = Mock()
        speech.worker((), requests, events)
        calls = load.return_value.transcribe_step.call_args_list
        self.assertEqual([len(c.args[0]) for c in calls], [10, 10, 3])
        self.assertEqual([c.args[2] for c in calls], [False, False, True])
        samples = [int(x * 32768) for c in calls for x in c.args[0]]
        self.assertEqual(samples, list(range(23)))
        self.assertEqual([c.args[0][0] for c in events.send.call_args_list], ["ready", "done"])
