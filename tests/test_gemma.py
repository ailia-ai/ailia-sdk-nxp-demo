"""Offline tests of the chat runtime boundary and its local tool dispatch."""

import hashlib
import io
import tempfile
import unittest
from unittest.mock import patch

from scenes.gemma import FILES, Cancelled, Generation, TokenStream, call_tool


class GemmaTests(unittest.TestCase):
    def test_verified_download_and_cache(self):
        payload = b"test model"
        spec = ("test.gguf", len(payload), hashlib.sha256(payload).hexdigest())
        with tempfile.TemporaryDirectory() as directory, patch.dict(FILES, text=spec):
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

    def test_token_fragments_and_turn_end(self):
        stream = TokenStream()
        for i, piece in enumerate(["Hello", "▁", "<0xE7>", "<0x8C>", "<0xAB>"]):
            stream.feed(f"token {200 + i} {piece.encode().hex()}\n")
        stream.feed("token 106 3c7475726e7c3e\n")
        self.assertEqual(stream.feed("token 201 78\n"), "Hello 猫")
        self.assertTrue(stream.done)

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

    def test_history_and_optional_models(self):
        job = Generation(".", lambda _: None)

        def command(args, receive):
            receive("token 543 6869\n")
            receive("token 106 00\n")

        with (
            patch.object(job, "model", side_effect=lambda name: name) as model,
            patch.object(job, "tokenize", return_value=["789"]),
            patch.object(job, "command", side_effect=command) as run,
        ):
            answer, _, pair, _ = job.run("llm", "Hi", None, [], lambda _: None, "cpu", False)
            self.assertEqual(answer, "hi")
            model.assert_called_once_with("text")
            self.assertNotIn("--mtp", run.call_args.args[0])
            self.assertEqual(run.call_args.args[0][2], "cpu")
            job.run("vlm", "Test", "image.png", [pair], lambda _: None)
            args = run.call_args.args[0]
            self.assertEqual(args[2], "split8")
            self.assertIn("--mtp", args)
            self.assertIn("--image", args)
            self.assertIn("543", args)

            for mode in ("vlm", "tool"):
                with patch("scenes.gemma.call_tool", return_value="ok"):
                    job.run(mode, "Test", "image.png", [], lambda _: None, "cpu", True)
                args = run.call_args.args[0]
                self.assertEqual(args[2], "cpu")
                self.assertIn("--mtp", args)
                self.assertEqual("--image" in args, mode == "vlm")

    def test_retry_only_before_first_neutron_token(self):
        job = Generation(".", lambda _: None)
        calls = []

        def command(args, receive):
            calls.append(args[2])
            if len(calls) == 1:
                raise RuntimeError("Neutron unavailable")
            receive("token 543 6869\n")
            receive("token 106 00\n")

        with (
            patch.object(job, "model", side_effect=lambda name: name),
            patch.object(job, "tokenize", return_value=["789"]),
            patch.object(job.stop, "wait", return_value=False),
            patch.object(job, "command", side_effect=command),
        ):
            job.run("llm", "Hi", None, [], lambda _: None)
            self.assertEqual(calls, ["split8", "split8"])
            calls.clear()
            with self.assertRaisesRegex(RuntimeError, "Neutron unavailable"):
                job.run("llm", "Hi", None, [], lambda _: None, "cpu")
            self.assertEqual(calls, ["cpu"])

            def interrupted(args, receive):
                receive("token 543 6869\n")
                raise RuntimeError("Neutron unavailable")

            with patch.object(job, "command", side_effect=interrupted) as process:
                with self.assertRaisesRegex(RuntimeError, "Neutron unavailable"):
                    job.run("llm", "Hi", None, [], lambda _: None)
                process.assert_called_once()
