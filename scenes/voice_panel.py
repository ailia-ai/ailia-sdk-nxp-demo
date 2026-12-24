"""GTK controls for the Japanese ailia Voice demos."""

import io
import multiprocessing
import subprocess
import tempfile
import wave
from pathlib import Path

from gi.repository import GLib, Gtk

from scenes import audio, voice
from scenes.speech_panel import choice


class VoicePanel(Gtk.Box):
    def __init__(self, window, models, snapshot):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        self.window, self.folder, self.snapshot = window, models / "voice", snapshot
        self.process = self.pipe = self.timer = None
        self.player = self.play_timer = None
        self.model = None
        self.wav = self.pcm = b""
        self.settings = Gtk.Box(spacing=12)
        self.backend = choice(voice.BACKENDS)
        self.settings.pack_start(self.backend, True, True, 0)
        for name, text in voice.PRESETS.items():
            preset = Gtk.Button(label=name)
            preset.connect("clicked", lambda _, value=text: self.buffer.set_text(value))
            self.settings.pack_start(preset, True, True, 0)
        self.pack_start(self.settings, False, False, 0)
        self.pack_start(Gtk.Label(label="Japanese text", xalign=0), False, False, 0)
        self.editor = Gtk.TextView(wrap_mode=Gtk.WrapMode.WORD_CHAR)
        self.editor.set_left_margin(18)
        self.editor.set_right_margin(18)
        self.editor.set_top_margin(12)
        self.editor.set_bottom_margin(12)
        self.buffer = self.editor.get_buffer()
        self.buffer.set_text(voice.PRESETS["Short"])
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.add(self.editor)
        self.pack_start(scroll, True, True, 0)
        self.wave = Gtk.DrawingArea()
        self.wave.set_size_request(-1, 96)
        self.wave.connect("draw", lambda widget, cr: audio.draw(widget, cr, self.pcm))
        self.pack_start(self.wave, False, False, 0)
        self.status = Gtk.Label(xalign=0)
        self.status.set_ellipsize(3)
        self.pack_start(self.status, False, False, 0)
        buttons = Gtk.Box(spacing=12)
        self.action = Gtk.Button(label="Synthesize")
        self.action.get_style_context().add_class("primary")
        self.play = Gtk.Button(label="Play")
        self.save = Gtk.Button(label="Save WAV…")
        for button, callback in (
            (self.action, self.run),
            (self.play, self.play_audio),
            (self.save, self.save_audio),
        ):
            button.connect("clicked", callback)
            buttons.pack_start(button, True, True, 0)
        self.pack_start(buttons, False, False, 0)
        self.backend.connect("changed", lambda _: self.close())
        self.buffer.connect("changed", lambda _: self.clear())
        self.clear()

    def select(self, model):
        self.close()
        self.model = model

    def message(self, text):
        self.status.set_text(text)
        self.status.set_tooltip_text(text)

    def clear(self):
        self.stop_audio()
        self.wav = self.pcm = b""
        self.wave.queue_draw()
        self.play.set_sensitive(False)
        self.save.set_sensitive(False)
        self.message("Ready")

    def busy(self, active):
        self.settings.set_sensitive(not active)
        self.editor.set_sensitive(not active)
        self.action.set_label("Cancel" if active else "Synthesize")

    def run(self, *_):
        if self.timer:
            self.close()
            self.message("Cancelled")
            return False
        text = self.buffer.get_text(*self.buffer.get_bounds(), False).strip()
        if not text:
            self.message("Enter Japanese text")
            return False
        self.clear()
        self.busy(True)
        try:
            if not self.process:
                self.message("Loading…")
                ctx = multiprocessing.get_context("spawn")
                self.pipe, child = ctx.Pipe()
                config = (self.folder, self.model, self.backend.get_active_id(), child)
                self.process = ctx.Process(target=voice.worker, args=config, daemon=True)
                self.process.start()
                child.close()
            self.pipe.send(text)
            self.timer = GLib.timeout_add(50, self.poll)
        except Exception as exc:
            self.close()
            self.message(str(exc) or "Could not start voice synthesis")
        return False

    def poll(self):
        try:
            while self.pipe.poll():
                kind, value = self.pipe.recv()
                if kind == "error":
                    raise RuntimeError(value)
                if kind == "status":
                    self.message(value)
                elif kind == "audio":
                    self.wav, elapsed, duration = value
                    with wave.open(io.BytesIO(self.wav), "rb") as wav:
                        self.pcm = wav.readframes(wav.getnframes())
                    self.wave.queue_draw()
                    self.timing = f"Audio {duration:.2f} s   ·   Synthesis {elapsed:.2f} s   ·   RTF {elapsed / duration:.3f}"
                    self.message(self.timing)
                    self.play.set_sensitive(True)
                    self.save.set_sensitive(True)
                    self.busy(False)
                    self.timer = None
                    if self.snapshot:
                        GLib.timeout_add(300, self.snapshot)
                    return False
            return True
        except Exception as exc:
            self.timer = None
            self.close()
            self.message(str(exc) or "Voice worker stopped unexpectedly")
            return False

    def save_audio(self, *_):
        dialog = Gtk.FileChooserDialog(
            title="Save WAV", transient_for=self.window, action=Gtk.FileChooserAction.SAVE
        )
        dialog.add_buttons("Cancel", Gtk.ResponseType.CANCEL, "Save", Gtk.ResponseType.OK)
        dialog.set_do_overwrite_confirmation(True)
        dialog.set_current_name(self.model + ".wav")
        try:
            if dialog.run() == Gtk.ResponseType.OK:
                Path(dialog.get_filename()).write_bytes(self.wav)
                self.message(self.timing + "   ·   Saved")
        except OSError as exc:
            self.message(str(exc))
        finally:
            dialog.destroy()

    def play_audio(self, *_):
        if self.player:
            self.stop_audio()
            return
        try:
            with tempfile.TemporaryFile() as stream:
                stream.write(self.wav)
                stream.seek(0)
                self.player = subprocess.Popen(["aplay", "-q"], stdin=stream)
            self.play.set_label("Stop")
            self.message(self.timing)
            self.play_timer = GLib.timeout_add(100, self.check_audio)
        except OSError as exc:
            self.message(str(exc))

    def check_audio(self):
        code = self.player.poll()
        if code is None:
            return True
        self.play_timer = self.player = None
        self.play.set_label("Play")
        if code:
            self.message("Playback failed. Check the ALSA output or save the WAV file.")
        return False

    def stop_audio(self):
        if self.play_timer:
            GLib.source_remove(self.play_timer)
            self.play_timer = None
        if self.player:
            self.player.terminate()
            try:
                self.player.wait(timeout=0.3)
            except subprocess.TimeoutExpired:
                self.player.kill()
                self.player.wait()
            self.player = None
            self.play.set_label("Play")

    def close(self):
        if self.timer:
            GLib.source_remove(self.timer)
            self.timer = None
        if self.pipe:
            self.pipe.close()
            self.pipe = None
        if self.process and self.process.pid:
            self.process.join(0.15)
            if self.process.is_alive():
                self.process.terminate()
                self.process.join(0.3)
            if self.process.is_alive():
                self.process.kill()
                self.process.join()
        self.process = None
        self.busy(False)
        self.clear()
