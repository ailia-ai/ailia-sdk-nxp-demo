"""Gemma 4 E2B demos using the standalone i.MX95 runtime."""

import codecs
import hashlib
import json
import math
import operator
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from scenes import ROOT

SDK = ROOT / "sdk/linux/arm64-v8a"
FILES = json.loads((ROOT / "models/gemma_manifest.json").read_text())
BASE = "https://storage.googleapis.com/ailia-models/gemma/"
MODES = {"llm": "Gemma · LLM", "vlm": "Gemma · VLM", "tool": "Gemma · Tool Use"}
PRESETS = {
    "llm": [
        ("What is an NPU?", "Explain what an NPU does in one short sentence."),
        ("CPU vs. GPU", "What is the difference between a CPU and a GPU? Give one example."),
        ("Write a haiku", "Write a haiku about the sea."),
        ("Translate to Japanese", "Translate this into Japanese: Welcome to our AI demo!"),
    ],
    "vlm": [
        ("Describe the image", "Describe the picture in one short sentence."),
        ("Main subject", "What is the main subject of this image?"),
        ("Colors", "What colors stand out in this image?"),
        ("Write a caption", "Write a caption for this photo in five words or fewer."),
    ],
    "tool": [
        ("Set AC to 20 °C", "Set the air conditioner to 20 degrees Celsius."),
        ("Calculate 37 × 24", "What is 37 times 24?"),
        ("Local time", "What time is it?"),
        ("Free disk space", "How much free disk space is available?"),
    ],
}
TOOL_PROMPT = """Select one local tool. Reply with exactly one JSON object and nothing else. Examples:
Set the air conditioner to 22 degrees -> {"tool":"set_air_conditioner_temperature","temperature":22}
What is 12 plus 4? -> {"tool":"add","a":12,"b":4}
What is 100 minus 35? -> {"tool":"subtract","a":100,"b":35}
What is 6 times 7? -> {"tool":"multiply","a":6,"b":7}
What is 18 divided by 3? -> {"tool":"divide","a":18,"b":3}
What time is it? -> {"tool":"clock"}
How much free disk space is available? -> {"tool":"disk"}
Unsupported request -> {"tool":"unknown"}
Request: """
OPERATIONS = {
    "add": operator.add,
    "subtract": operator.sub,
    "multiply": operator.mul,
    "divide": operator.truediv,
}


def call_tool(text):
    """Only dispatch validated local operations. Never evaluate generated code."""
    try:
        call = json.loads(text)
    except ValueError:
        raise ValueError("Invalid tool request: " + text) from None
    if not isinstance(call, dict) or not isinstance(call.get("tool"), str):
        raise ValueError("Expected a tool name.")
    name = call["tool"]
    if name == "set_air_conditioner_temperature" and set(call) == {"tool", "temperature"}:
        value = call["temperature"]
        if type(value) not in (float, int) or not 16 <= value <= 30:
            raise ValueError("Choose an air conditioner temperature from 16 to 30 °C.")
        return f"Simulated AC set to {value:g} °C"
    if call == {"tool": "clock"}:
        return datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    if call == {"tool": "disk"}:
        return f"{shutil.disk_usage(ROOT).free / 2**30:.2f} GiB free"
    if name not in OPERATIONS or set(call) != {"tool", "a", "b"}:
        raise ValueError("Unsupported tool request: " + text)
    a, b = call["a"], call["b"]
    if not all(type(v) in (int, float) and abs(v) <= 10**12 for v in (a, b)):
        raise ValueError("Expected two finite numbers within ±10¹².")
    if name == "divide" and b == 0:
        raise ValueError("Cannot divide by zero.")
    result = OPERATIONS[name](a, b)
    if isinstance(result, float) and not math.isfinite(result):
        raise ValueError("Result out of range.")
    return str(result)


class TokenStream:
    """Decode verified tokens, including byte fallback sequences split across rows."""

    def __init__(self):
        self.utf8 = codecs.getincrementaldecoder("utf-8")("replace")
        self.text = ""
        self.ids = []
        self.channel = False
        self.done = False

    def feed(self, line):
        _, token, data = line.rstrip("\n").split(" ", 2)
        token = int(token)
        if token in (1, 106):
            self.done = True
        elif token in (100, 101):
            self.channel = token == 100
        elif not self.channel and not self.done:
            self.ids.append(str(token))
            piece = bytes.fromhex(data)
            if re.fullmatch(rb"<0x[0-9A-Fa-f]{2}>", piece):
                piece = bytes.fromhex(piece[3:5].decode())
            self.text += self.utf8.decode(piece).replace("▁", " ")
        return self.text.strip()


class Cancelled(Exception):
    pass


def signature(path, expected):
    stat = path.stat()
    return f"{expected} {stat.st_ino} {stat.st_size} {stat.st_mtime_ns} {stat.st_ctime_ns}"


class Generation:
    def __init__(self, models, progress):
        self.folder = Path(models) / "gemma"
        self.progress = progress
        self.stop = threading.Event()

    def check(self):
        if self.stop.is_set():
            raise Cancelled

    def model(self, role):
        name, size, expected = FILES[role]
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / name
        marker = path.with_suffix(".sha256")
        self.check()
        if path.exists() and path.stat().st_size == size:
            # Avoid re-reading several GiB from the SD card on every launch.
            key = signature(path, expected)
            if marker.is_file() and marker.read_bytes() == key.encode():
                return path
            with path.open("rb") as stream:
                if self.transfer(stream, name, size) == expected:
                    marker.write_text(key)
                    return path
        if shutil.disk_usage(self.folder).free < size:
            raise OSError(f"Need {size / 2**30:.2f} GiB free to download {name}")
        self.progress("Connecting · " + name)
        with tempfile.NamedTemporaryFile(dir=self.folder, suffix=".tmp", delete=False) as target:
            tmp = Path(target.name)
            try:
                with urllib.request.urlopen(BASE + name, timeout=60) as stream:
                    digest = self.transfer(stream, name, size, target)
                target.close()
                if digest != expected or tmp.stat().st_size != size:
                    raise ValueError("Incomplete or corrupt download: " + name)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
        marker.write_text(signature(path, expected))
        return path

    def transfer(self, stream, name, size, target=None):
        digest = hashlib.sha256()
        done, last = 0, -1
        action = "Downloading" if target else "Verifying"
        while block := stream.read(1024 * 1024):
            self.check()
            done += len(block)
            if done > size:
                raise ValueError("Unexpected file size: " + name)
            digest.update(block)
            if target:
                target.write(block)
            percent = 100 * done // size
            if percent != last:
                self.progress(f"{action} · {name} · {percent}%")
                last = percent
        return digest.hexdigest()

    def cancel(self):
        self.stop.set()
        process = getattr(self, "process", None)
        if process is not None:
            process.kill()

    def command(self, args, on_line):
        self.check()
        env = dict(os.environ, OMP_NUM_THREADS="6", OMP_WAIT_POLICY="PASSIVE")
        with subprocess.Popen(
            args,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
            text=True,
            errors="replace",
        ) as process:
            self.process = process
            try:
                self.check()
                last = ""
                for line in process.stdout:
                    self.check()
                    last = line.strip()
                    on_line(line)
                self.check()
                if process.wait():
                    raise RuntimeError(last or f"Runtime exited ({process.returncode})")
            finally:
                if process.poll() is None:
                    process.kill()
                self.process = None

    def tokenize(self, model, message):
        ids = []

        def collect(line):
            if re.fullmatch(r"2(?: [0-9]+)*\s*", line):
                ids.extend(line.split()[1:])

        self.command([SDK / "nxp-tokenize", model, message], collect)
        if not ids:
            raise ValueError("Cannot tokenize the message.")
        return ids

    def run(self, mode, prompt, image, history, update, backend="split8", mtp=True):
        text = self.model("text")
        extra = []
        if mtp:
            extra += ["--mtp", self.model("assistant")]
        if mode == "vlm":
            extra += ["--image", self.model("vision"), image, "384", "240"]
        self.progress("Tokenizing…")
        if mode == "tool":
            prompt = TOOL_PROMPT + prompt
        # Pinned Gemma 4 vocabulary. The tokenizer treats user input as literal
        # text, so generated and user messages cannot inject turn delimiters.
        turn = [
            "105",
            "2364",
            "107",
            *self.tokenize(text, prompt),
            "106",
            "107",
            "105",
            "4368",
            "107",
        ]
        previous = []
        for pair in reversed(history):
            if len(previous) + len(pair) + len(turn) > 768:
                break
            previous[:0] = pair
        ids = ["2", *previous, *turn]
        if len(ids) > 1024:
            raise ValueError("Use a shorter question (up to 1024 tokens).")
        steps = 48 if mode == "tool" else 192
        self.progress("Loading Gemma 4 E2B…")
        start = time.monotonic()
        stream = TokenStream()
        metrics = []

        def receive(line):
            if line.startswith("token "):
                message = stream.feed(line)
                if message:
                    update(message)
            elif "load_s=" in line:
                self.progress("Generating…")
            elif timing := re.search(r"pp=([\d.]+) tg=([\d.]+)", line):
                metrics.append(
                    f"Prefill {float(timing[1]):.1f} tok/s   ·   Decode {float(timing[2]):.2f} tok/s"
                )

        args = [SDK / "gemma-nxp", text, backend, str(steps), "--stream", *extra, *ids]
        # After a large CPU model exits, the driver may temporarily fail to
        # allocate its contiguous slot. Never replay a partially emitted turn.
        for attempt in range(3):
            try:
                self.command(args, receive)
                break
            except RuntimeError as error:
                if (
                    backend != "split8"
                    or stream.ids
                    or attempt == 2
                    or str(error) != "Neutron unavailable"
                ):
                    raise
                self.progress("Waiting for Neutron memory…")
                if self.stop.wait(1 + attempt):
                    raise Cancelled from error
        answer = stream.text.strip()
        if not answer:
            raise ValueError("No answer returned. Try another question.")
        status = f"{time.monotonic() - start:.1f} s including load"
        if metrics:
            status += "   ·   " + metrics[0]
        if not stream.done:
            status += "   ·   Token limit"
        result = call_tool(answer) if mode == "tool" else None
        pair = turn + stream.ids + ["106", "107"]
        return answer, status, pair, result
