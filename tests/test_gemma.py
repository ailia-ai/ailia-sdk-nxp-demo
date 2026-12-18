"""Offline tests of the chat runtime boundary and its local tool dispatch."""

import hashlib
import io
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from scenes.gemma import FILES, Cancelled, Generation, ToolResponseError, call_tool


class GemmaTests(unittest.TestCase):
    def test_verified_download_and_cache(self):
        payload = b"test model"
        spec = ("test.gguf", len(payload), hashlib.sha256(payload).hexdigest())
        with tempfile.TemporaryDirectory() as directory, patch.dict(FILES["E2B"], text=spec):
            job = Generation(directory, lambda _: None)
            with patch("urllib.request.urlopen", return_value=io.BytesIO(payload)) as request:
                path = job.model("text")
                self.assertEqual(path.read_bytes(), payload)
                self.assertEqual(job.model("text"), path)
                request.assert_called_once()
            path.write_bytes(b"wrong data")
            with patch("urllib.request.urlopen", return_value=io.BytesIO(b"bad")):
                with self.assertRaises(ValueError):
                    job.model("text")
            self.assertEqual(path.read_bytes(), b"wrong data")
            self.assertFalse(list(path.parent.glob("*.tmp")))
            job.cancel()
            with self.assertRaises(Cancelled):
                job.model("text")

    def test_tool_allowlist(self):
        self.assertEqual(call_tool('{"tool":"multiply","a":37,"b":24}'), "888")
        self.assertIn(
            "20 °C", call_tool('{"tool":"set_air_conditioner_temperature","temperature":20}')
        )
        for value in (
            '{"tool":"shell"}',
            '{"tool":"divide","a":2,"b":0}',
            '{"tool":"clock","arg":"x"}',
            '{"tool":"add","a":true,"b":2}',
            '{"tool":"set_air_conditioner_temperature","temperature":99}',
            "[]",
        ):
            with self.assertRaises(ValueError):
                call_tool(value)

    def setUp(self):
        self.job = Generation(".", lambda _: None)
        self.sdk = MagicMock()
        self.sdk.AiliaLLMError = RuntimeError
        self.factory = self.sdk.AiliaLLM
        self.factory.get_backend_list.return_value = [
            {"idx": 2, "backend_name": "Neutron"},
            {"idx": 4, "backend_name": "CPU"},
        ]
        self.llm = self.factory.return_value
        self.llm.token_count.return_value = 2
        self.llm.prompt_token_count.return_value = 8
        self.llm.generated_token_count.return_value = 2
        self.llm.context_full.return_value = False
        self.llm.generate.return_value = ["Hello ", "猫"]
        module = patch.dict("sys.modules", {"sdk.ailia_llm": self.sdk})
        module.start()
        self.addCleanup(module.stop)
        self.job.model = lambda name: name

    def test_variant_files(self):
        for variant in ("E2B", "E4B"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as folder:
                job = Generation(folder, lambda _: None, variant)
                for role in ("text", "assistant", "vision"):
                    name, size, digest = FILES[variant][role]
                    self.assertIn(f"-{variant}-", name)
                    self.assertGreater(size, 0)
                    self.assertRegex(digest, r"^[0-9a-f]{64}$")
                    with patch("shutil.disk_usage", return_value=MagicMock(free=0)):
                        with self.assertRaisesRegex(OSError, name):
                            job.model(role)

    def test_variant_switch_releases_previous_model(self):
        self.job.open("vlm", "npu", True)
        self.job.variant = "E4B"
        self.job.open("vlm", "npu", True)
        self.llm.close.assert_called_once()
        self.assertEqual(self.llm.open.call_count, 2)
        self.assertEqual(self.llm.open_multimodal_projector.call_count, 2)
        self.assertEqual(self.llm.open_mtp_model.call_count, 2)

    def test_stream_and_reuse(self):
        output = []
        answer, _, pair, _ = self.job.run("llm", "Hi", None, [], output.append)
        self.assertEqual(output, ["Hello", "Hello 猫"])
        self.assertEqual(answer, "Hello 猫")
        self.job.run("llm", "Again", None, [pair], output.append)
        self.llm.open.assert_called_once_with("text", n_ctx=8192)
        self.llm.set_backend.assert_called_once_with(2)
        self.llm.open_mtp_model.assert_called_once_with("assistant", 3)
        self.assertEqual(self.llm.generate.call_args.args[0][:2], list(pair))
        self.job.close()
        self.llm.close.assert_called_once()

    def test_backend_and_image_switch(self):
        self.job.run("llm", "Hi", None, [], lambda _: None, "cpu", False)
        self.llm.set_backend.assert_called_once_with(4)
        self.llm.open_mtp_model.assert_not_called()
        _, _, pair, _ = self.job.run("vlm", "Hi", "a.jpg", [], lambda _: None)
        self.llm.close.assert_called_once()
        self.llm.open_multimodal_projector.assert_called_once_with("vision")
        self.job.run("vlm", "Again", "a.jpg", [pair], lambda _: None)
        messages = self.llm.generate.call_args.args[0]
        self.assertEqual(sum("media_data" in m for m in messages), 1)
        self.assertEqual(messages[0]["media_data"][0]["file_path"], "a.jpg")
        self.assertNotIn("media_data", pair[0])

    def test_audio_once_after_first_question(self):
        self.llm.get_multimodal_capabilities.return_value = {"audio": True}
        _, _, pair, _ = self.job.run("alm", "Listen", b"wav", [], lambda _: None, "cpu")
        self.job.run("alm", "Repeat", b"wav", [pair], lambda _: None, "cpu")
        messages = self.llm.generate.call_args.args[0]
        self.assertEqual(messages[0]["content"], "Listen\n<__media__>")
        self.assertEqual(messages[0]["media_data"], [{"media_type": "audio", "data": b"wav"}])
        self.assertNotIn("media_data", messages[-1])
        self.llm.open_multimodal_projector.assert_called_once_with("vision")
        self.llm.open_mtp_model.assert_called_once_with("assistant", 3)
        self.job.run("alm", "Listen", b"wav", [], lambda _: None, "npu", False)
        self.llm.set_backend.assert_called_with(2)
        self.llm.get_multimodal_capabilities.return_value = {"audio": False}
        with self.assertRaisesRegex(RuntimeError, "audio"):
            self.job.run("alm", "Listen", b"wav", [], lambda _: None, "npu", True)

    def test_structured_call(self):
        self.llm.generate_json.return_value = [
            "<|tool_call>", "call", ":", "multiply", "{a:37", ",b:24}", "<tool_call|>"
        ]
        self.llm.get_response_json.return_value = {
            "role": "assistant",
            "tool_calls": [
                {"id": "call_0", "function": {"name": "multiply", "arguments": '{"a":37,"b":24}'}}
            ],
        }
        previews = []
        result = self.job.run("tool", "37 x 24", None, [], previews.append)
        self.assertEqual(previews[:2], ["multiply", "multiply{a:37"])
        self.assertEqual(previews[-1], "multiply{a:37,b:24}")
        self.assertEqual(result[0], '{"tool": "multiply", "a": 37, "b": 24}')
        self.assertEqual(result[-1], "888")
        self.llm.set_tools.assert_called_once()
        self.llm.generate.assert_not_called()
        self.llm.get_response_json.return_value = {"tool_calls": []}
        turn = result[2]
        self.assertEqual(turn[2], {"role": "tool", "tool_call_id": "call_0", "content": "888"})
        self.assertEqual(turn[3], {"role": "assistant", "content": "888"})
        with self.assertRaises(ToolResponseError):
            self.job.run("tool", "Unsupported", None, [turn], lambda _: None)
        self.assertEqual(self.llm.generate_json.call_args.args[0][:-1], list(turn))
        self.llm.get_response_json.return_value = turn[1]
        self.job.run("tool", "Again", None, [turn], lambda _: None)
        self.llm.open.assert_called_once()
        self.llm.close.assert_not_called()

    def test_cancel_and_missing_device(self):
        self.factory.get_backend_list.return_value = []
        with self.assertRaisesRegex(RuntimeError, "Neutron"):
            self.job.run("llm", "Hi", None, [], lambda _: None)
        self.llm.open.assert_not_called()
        self.job.cancel()
        with self.assertRaises(Cancelled):
            self.job.run("llm", "Hi", None, [], lambda _: None)
