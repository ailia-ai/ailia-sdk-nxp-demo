"""Bounded, in-memory WAV input for the Gemma audio scene."""

import io
import os
import subprocess
import wave
from pathlib import Path

import numpy as np

from scenes import ROOT

SAMPLE = ROOT / "audio/demo.wav"
RATE = 16000
SECONDS = 30


def microphone(pcm=Path("/proc/asound/pcm")):
    """Prefer the USB camera's capture device over the Bluetooth sound card."""
    if pcm.is_file():
        for line in pcm.read_text().splitlines():
            if "USB" in line and "capture" in line:
                card, device = line.split(":")[0].split("-")
                return f"plughw:{int(card)},{int(device)}"
    return "default"


def encode(pcm):
    if len(pcm) < 2:
        raise ValueError("No audio captured. Check the microphone and try again.")
    stream = io.BytesIO()
    with wave.open(stream, "wb") as wav:
        wav.setparams((1, 2, RATE, 0, "NONE", ""))
        wav.writeframes(pcm[: 2 * min(len(pcm) // 2, RATE * SECONDS)])
    return stream.getvalue()


def samples(data):
    with wave.open(io.BytesIO(data)) as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1 or wav.getframerate() != RATE:
            raise ValueError("Use a 16 kHz, 16-bit mono WAV.")
        return wav.readframes(RATE * SECONDS)


def peaks(pcm, bars):
    data = np.frombuffer(pcm, dtype="<i2", count=len(pcm) // 2)
    if not data.size:
        return []
    stride = (len(data) + bars - 1) // bars
    data = np.pad(data, (0, -len(data) % stride)).astype(np.float32)
    return np.abs(data).reshape(-1, stride).max(axis=1) / 32768


class Recorder:
    """Drain arecord from the GTK timer without blocking the UI."""

    def __init__(self):
        self.pcm = bytearray()
        self.process = subprocess.Popen(
            [
                "arecord",
                "-q",
                "-D",
                microphone(),
                "-t",
                "raw",
                "-f",
                "S16_LE",
                "-r",
                str(RATE),
                "-c",
                "1",
                "-d",
                str(SECONDS),
            ],
            stdout=subprocess.PIPE,
        )
        os.set_blocking(self.process.stdout.fileno(), False)

    def poll(self):
        chunk = self.process.stdout.read()
        if chunk:
            self.pcm.extend(chunk)
        return chunk != b"" and len(self.pcm) < 2 * RATE * SECONDS

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
