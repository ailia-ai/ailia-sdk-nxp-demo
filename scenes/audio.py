"""WAV input and microphone capture for Gemma and Whisper."""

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
    return read_pcm(io.BytesIO(data))


def read_pcm(stream, *, strict=False):
    with wave.open(stream) as wav:
        if wav.getsampwidth() != 2 or wav.getnchannels() != 1 or wav.getframerate() != RATE:
            raise ValueError("Use a 16 kHz, 16-bit mono WAV.")
        if strict and not 0 < wav.getnframes() <= RATE * SECONDS:
            raise ValueError(f"Choose a WAV file up to {SECONDS} seconds long.")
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

    def __init__(self, *, continuous=False):
        self.continuous = continuous
        self.pcm = bytearray()
        self.total_bytes = 0
        self.pending = bytearray()
        self.busy = False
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
                *([] if continuous else ["-d", str(SECONDS)]),
            ],
            stdout=subprocess.PIPE,
        )
        os.set_blocking(self.process.stdout.fileno(), False)

    def poll(self):
        chunk = self.process.stdout.read()
        if chunk:
            self.pcm.extend(chunk)
            self.total_bytes += len(chunk)
            if self.continuous:
                self.pending.extend(chunk)
                # Limit the waveform independently of audio waiting for Whisper.
                excess = len(self.pcm) // 2 - RATE * SECONDS
                if excess > 0:
                    del self.pcm[: 2 * excess]
        return chunk != b"" and (self.continuous or self.total_bytes < 2 * RATE * SECONDS)

    def speech_input(self, final):
        """Submit the entire backlog together when the worker is available."""
        end = len(self.pending) // 2 * 2
        if not final:
            if self.busy or end <= 2 * RATE:
                return None
            # transcribe_step rejects empty input, even on Stop between reads.
            end -= 2
            self.busy = True
        pcm = bytes(self.pending[:end])
        del self.pending[:end]
        return pcm

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()


def draw(widget, cr, pcm):
    width, height = widget.get_allocated_width(), widget.get_allocated_height()
    bars = peaks(pcm, max(1, width // 3))
    cr.set_source_rgb(0.04, 0.52, 0.60)
    cr.set_line_width(2)
    for i, peak in enumerate(bars):
        x = (i + 0.5) * width / len(bars)
        amplitude = max(1, peak * height / 2)
        cr.move_to(x, height / 2 - amplitude)
        cr.line_to(x, height / 2 + amplitude)
    cr.stroke()
