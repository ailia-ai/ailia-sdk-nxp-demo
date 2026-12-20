import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from queue import Queue
from types import SimpleNamespace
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

    def test_environments_follow_highest_id(self):
        sdk = SimpleNamespace(
            get_environment_count=lambda: 3,
            get_environment=lambda i: SimpleNamespace(id=[0, 7, 2][i]),
        )
        self.assertEqual([speech.environment(sdk, b) for b in ("sdk", "npu", "neon")], [0, 8, 9])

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
        load.return_value.transcribe_step.side_effect = [[], [text], [text]]
        for done in (False, True, True):
            queue.put((bytes(128), done, "ja"))
        queue.put(None)
        speech.worker((), queue, events)
        load.assert_called_once()
        self.assertEqual(
            [call.args[0][0] for call in events.send.call_args_list],
            ["ready", "segment", "done", "segment", "done"],
        )
        self.assertEqual(
            events.send.call_args_list[1].args[0][1], "00:01.0 – 00:02.5    Speaker 0   テスト"
        )
