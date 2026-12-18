"""Gemma 4 demos using the ailia LLM Python API."""

import hashlib
import json
import math
import operator
import shutil
import tempfile
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from scenes import ROOT
from settings import CPU_THREADS

FILES = json.loads((ROOT / "models/gemma_manifest.json").read_text())
BASE = "https://storage.googleapis.com/ailia-models/gemma/"
MODES = {
    "llm": "Gemma · LLM",
    "vlm": "Gemma · VLM",
    "alm": "Gemma · ALM",
    "tool": "Gemma · Tool Use",
}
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
    "alm": [
        ("Transcribe", "Transcribe this audio in its original language."),
        ("Summarize", "Summarize this audio in one short sentence."),
        ("Language", "Which language is spoken in this recording?"),
        ("Translate", "Translate the speech into English."),
    ],
    "tool": [
        ("Set AC to 20 °C", "Set the air conditioner to 20 degrees Celsius."),
        ("Calculate 37 × 24", "What is 37 times 24?"),
        ("Local time", "What time is it?"),
        ("Free disk space", "How much free disk space is available?"),
    ],
}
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


def tool(name, description, *arguments):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {key: {"type": "number"} for key in arguments},
                "required": list(arguments),
            },
        },
    }


TOOLS = [
    tool("set_air_conditioner_temperature", "Set the AC to 16–30 degrees Celsius.", "temperature"),
    tool("clock", "Get the current local time."),
    tool("disk", "Get available disk space."),
    *(tool(name, f"{name.capitalize()} two numbers, a and b.", "a", "b") for name in OPERATIONS),
]


class ToolResponseError(ValueError):
    """The generated call was unusable, but the inference session is still valid."""


def tool_preview(text):
    """Show Gemma's call as it streams. Only the final SDK response can run a tool."""
    _, marker, call = text.partition("<|tool_call>")
    if not marker:
        return ""
    call = call.partition("<tool_call|>")[0].strip()
    if call in ("", "call"):
        return ""
    return call.removeprefix("call:").replace('<|"|>', '"').strip()


def tool_response(llm):
    from sdk.ailia_llm import AILIA_LLM_STATUS_INVALID_STATE, AiliaLLMError

    try:
        response = llm.get_response_json()
        calls = response.get("tool_calls", [])
        if len(calls) != 1:
            raise ValueError("Please request one supported tool at a time.")
        call = calls[0]
        function = call["function"]
        args = json.loads(function["arguments"])
        if not isinstance(args, dict) or "tool" in args or not call["id"]:
            raise ValueError("Invalid tool arguments.")
        answer = json.dumps({"tool": function["name"], **args})
        result = call_tool(answer)
    except AiliaLLMError as error:
        if error.code != AILIA_LLM_STATUS_INVALID_STATE:
            raise
        raise ToolResponseError("Incomplete tool call. Try another question.") from error
    except (KeyError, TypeError, ValueError) as error:
        raise ToolResponseError(str(error)) from error
    reply = {"role": "tool", "tool_call_id": call["id"], "content": result}
    return answer, response, reply


class Cancelled(Exception):
    pass


def signature(path, expected):
    stat = path.stat()
    return f"{expected} {stat.st_ino} {stat.st_size} {stat.st_mtime_ns} {stat.st_ctime_ns}"


class Generation:
    def __init__(self, models, progress, variant="E2B"):
        self.variant = variant
        self.folder = Path(models) / "gemma"
        self.progress = progress
        self.stop = threading.Event()
        self.llm = None
        self.config = None

    def check(self):
        if self.stop.is_set():
            raise Cancelled

    def model(self, role):
        name, size, expected = FILES[self.variant][role]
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

    def close(self):
        if self.llm is not None:
            self.llm.close()
            self.llm = self.config = None

    def open(self, mode, backend, mtp):
        config = (self.variant, mode, backend, mtp)
        if self.config == config:
            return self.llm
        self.close()
        from sdk.ailia_llm import AiliaLLM

        name = {"npu": "Neutron", "cpu": "CPU"}[backend]
        devices = AiliaLLM.get_backend_list()
        index = next((d["idx"] for d in devices if d["backend_name"] == name), None)
        if index is None:
            raise RuntimeError(f"{name} backend is unavailable.")
        text = self.model("text")
        assistant = self.model("assistant") if mtp else None
        projector = self.model("vision") if mode in ("vlm", "alm") else None
        self.progress(f"Loading Gemma 4 {self.variant}…")
        llm = AiliaLLM()
        try:
            llm.set_backend(index)
            llm.set_num_threads(CPU_THREADS)
            llm.open(str(text), n_ctx=8192)
            self.check()
            if assistant:
                llm.open_mtp_model(str(assistant), 3)
            if projector:
                llm.open_multimodal_projector(str(projector))
                if mode == "alm" and not llm.get_multimodal_capabilities()["audio"]:
                    raise RuntimeError("The selected projector does not support audio.")
            llm.set_thinking(False)
            if mode == "tool":
                llm.set_tools(TOOLS)
        except Exception:
            llm.close()
            raise
        self.llm, self.config = llm, config
        return llm

    def run(self, mode, prompt, media, history, update, backend="npu", mtp=True):
        self.check()
        start = time.monotonic()
        reused = self.config == (self.variant, mode, backend, mtp)
        llm = self.open(mode, backend, mtp)
        self.check()
        count = llm.token_count(prompt)
        if count > 1024:
            raise ValueError("Use a shorter question (up to 1024 tokens).")
        user = {"role": "user", "content": prompt}
        messages = [user]
        for turn in reversed(history):
            for message in turn:
                if message.get("content"):
                    count += llm.token_count(message["content"])
                if message.get("tool_calls"):
                    count += llm.token_count(json.dumps(message["tool_calls"], ensure_ascii=False))
            if count > 768:
                break
            messages[:0] = turn
        if mode == "vlm":
            # Include the selected picture once, even on follow-up turns.
            messages[0] = dict(
                messages[0],
                content="<__media__>\n" + messages[0]["content"],
                media_data=[{"media_type": "image", "file_path": str(media)}],
            )
        elif mode == "alm":
            messages[0] = dict(
                messages[0],
                content=messages[0]["content"] + "\n<__media__>",
                media_data=[{"media_type": "audio", "data": media}],
            )
        self.progress("Generating…")
        generate = llm.generate_json if mode == "tool" else llm.generate
        limit = 96 if mode == "tool" else 192
        answer = ""
        first = None
        begin = time.monotonic()
        for delta in generate(messages, top_k=1, top_p=1.0, temp=0.0):
            self.check()
            if first is None:
                first = time.monotonic()
            answer += delta
            if delta:
                preview = tool_preview(answer) if mode == "tool" else answer.strip()
                if preview:
                    update(preview)
            if llm.generated_token_count() >= limit:
                break
        end = time.monotonic()
        self.check()
        tokens = llm.generated_token_count()
        status = f"{end - start:.1f} s"
        if first is not None and first > begin:
            # Cached history counts toward prompt tokens without being re-evaluated.
            if reused or mode in ("alm", "vlm"):
                status += f"   ·   First token {first - begin:.2f} s"
            else:
                status += f"   ·   Prefill {llm.prompt_token_count() / (first - begin):.1f} tok/s"
            if tokens > 1 and end > first:
                status += f"   ·   Decode {(tokens - 1) / (end - first):.2f} tok/s"
        if tokens >= limit or llm.context_full():
            status += "   ·   Token limit"
        if mode == "tool":
            answer, response, reply = tool_response(llm)
            # Close the tool turn with the same result displayed in the UI.
            # Otherwise Gemma may answer the previous call on the next request.
            final = {"role": "assistant", "content": reply["content"]}
            return answer, status, (user, response, reply, final), reply["content"]
        answer = answer.strip()
        if not answer:
            raise ValueError("No answer returned. Try another question.")
        return answer, status, (user, {"role": "assistant", "content": answer}), None
