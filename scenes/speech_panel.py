"""GTK Speech2Text scene with a live microphone or a streaming WAV file."""

import multiprocessing
from pathlib import Path

from gi.repository import GLib, Gtk

from scenes import audio, speech


def choice(items):
    box = Gtk.ComboBoxText()
    for key, label in items.items():
        box.append(key, label)
    box.set_active(0)
    return box


class SpeechPanel(Gtk.Box):
    def __init__(self, window, models, snapshot):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=12)
        self.window, self.folder, self.snapshot = window, models / "whisper", snapshot
        self.process = self.recorder = self.timer = None
        self.path = audio.SAMPLE
        self.preview, self.duration = audio.wav_preview(str(self.path))
        self.model = choice(speech.MODELS)
        self.model.set_active_id("turbo")
        self.backend = choice({"npu": "Neutron NPU", "neon": "NEON CPU", "sdk": "ailia SDK CPU"})
        self.language = Gtk.ComboBoxText()
        self.update_languages()
        self.speakers = Gtk.CheckButton(label="Diarization")
        self.settings = Gtk.Box(spacing=12)
        for item in (self.model, self.backend, self.language, self.speakers):
            self.settings.pack_start(item, True, True, 0)
        self.pack_start(self.settings, False, False, 0)
        self.source = choice({"wav": "WAV file", "mic": "Microphone"})
        self.browse = Gtk.Button(label="Open WAV…")
        self.browse.connect("clicked", self.choose)
        self.live_transcribe = Gtk.CheckButton(label="Live Transcribe")
        self.live_transcribe.set_active(False)
        self.browse.set_no_show_all(True)
        self.browse.get_child().show()
        self.filename = Gtk.Label(xalign=0)
        self.filename.set_ellipsize(3)
        self.action = Gtk.Button(label="Transcribe")
        self.action.get_style_context().add_class("primary")
        self.action.connect("clicked", self.run)
        self.inputs = Gtk.Box(spacing=12)
        for item in (self.source, self.browse, self.live_transcribe, self.filename, self.action):
            self.inputs.pack_start(item, item == self.filename, item == self.filename, 0)
        self.pack_start(self.inputs, False, False, 0)
        self.wave = Gtk.DrawingArea()
        self.wave.set_size_request(-1, 96)
        self.wave.connect("draw", lambda w, cr: audio.draw(w, cr, self.pcm))
        self.pack_start(self.wave, False, False, 0)
        heading = Gtk.Box(spacing=12)
        self.status = Gtk.Label(xalign=0)
        self.status.set_ellipsize(3)
        self.timing = Gtk.Label()
        heading.pack_start(self.status, True, True, 0)
        heading.pack_end(self.timing, False, False, 0)
        self.pack_start(heading, False, False, 0)
        self.result = Gtk.Label(xalign=0, yalign=0)
        self.result.set_line_wrap(True)
        self.result.set_line_wrap_mode(2)
        self.result.set_selectable(True)
        self.result.get_style_context().add_class("reply")
        scroll = Gtk.ScrolledWindow()
        scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        scroll.add(self.result)
        self.pack_start(scroll, True, True, 0)
        self.model.connect("changed", self.update_languages)
        for item in (self.backend, self.language, self.source):
            item.connect("changed", self.reset)
        self.live_transcribe.connect("toggled", self.reset)
        self.speakers.connect("toggled", self.reset)
        self.reset()

    def update_languages(self, *_):
        selected = self.language.get_active_id()
        languages = {
            "auto": "Auto",
            "ja": "Japanese",
            "en": "English",
            "zh": "Chinese",
            "ko": "Korean",
        }
        if self.model.get_active_id() == "sensevoice":
            languages["yue"] = "Cantonese"
        else:
            languages.update(fr="French", de="German", es="Spanish")
        self.language.remove_all()
        for key, label in languages.items():
            self.language.append(key, label)
        self.language.set_active_id(selected if selected in languages else "auto")

    @property
    def microphone(self):
        return self.source.get_active_id() == "mic"

    def choose(self, *_):
        dialog = Gtk.FileChooserDialog(
            title="Open WAV", transient_for=self.window, action=Gtk.FileChooserAction.OPEN
        )
        dialog.add_buttons("Cancel", Gtk.ResponseType.CANCEL, "Open", Gtk.ResponseType.OK)
        try:
            if dialog.run() == Gtk.ResponseType.OK:
                path = Path(dialog.get_filename())
                self.preview, self.duration = audio.wav_preview(str(path))
                self.path = path
                self.clear()
        except Exception as exc:
            self.status.set_text(str(exc) or "Invalid WAV file")
        finally:
            dialog.destroy()

    def reset(self, *_):
        self.close()
        self.clear()

    def clear(self):
        self.pcm = b"" if self.microphone else self.preview
        self.filename.set_text(
            "0.0 s" if self.microphone else f"{self.path.name}   {self.duration:.1f} s"
        )
        self.wave.queue_draw()
        self.result.set_text("")
        self.status.set_text("Ready")
        self.status.set_tooltip_text(None)
        self.timing.set_text("")
        self.idle()

    def idle(self):
        self.settings.set_sensitive(True)
        self.source.set_sensitive(True)
        self.browse.set_visible(not self.microphone)
        self.live_transcribe.set_sensitive(True)
        self.browse.set_sensitive(True)
        self.action.set_label("Record" if self.microphone else "Transcribe")
        self.action.set_sensitive(True)

    def run(self, *_):
        try:
            if self.recorder:
                self.capture(stop=True)
                return
            if self.timer:
                self.close()
                self.status.set_text("Cancelled")
                return
            self.clear()
            self.lines = []
            self.settings.set_sensitive(False)
            self.source.set_sensitive(False)
            self.browse.set_sensitive(False)
            self.live_transcribe.set_sensitive(False)
            self.action.set_label("Cancel")
            self.timer = GLib.timeout_add(40, self.poll)
            if self.process:
                self.start()
                return
            self.status.set_text("Loading…")
            ctx = multiprocessing.get_context("spawn")
            self.events, writer = ctx.Pipe(duplex=False)
            self.requests = ctx.Queue()
            config = (
                self.folder,
                self.model.get_active_id(),
                self.backend.get_active_id(),
                self.live_transcribe.get_active(),
                self.speakers.get_active(),
            )
            self.process = ctx.Process(
                target=speech.worker, args=(config, self.requests, writer), daemon=True
            )
            self.process.start()
            writer.close()
        except Exception as exc:
            self.fail(exc)

    def start(self):
        self.recorder = (
            audio.Recorder(continuous=True) if self.microphone else audio.WavStream(self.path)
        )
        self.pcm = self.recorder.pcm
        self.status.set_text("Recording…" if self.microphone else "Transcribing…")
        self.action.set_label("Stop")

    def submit(self, pcm, complete):
        if not pcm:
            raise ValueError("No audio captured")
        if complete:
            self.status.set_text("Transcribing…")
            self.action.set_label("Cancel")
        language = self.language.get_active_id()
        self.requests.put((bytes(pcm), complete, None if language == "auto" else language))

    def capture(self, stop=False):
        recorder = self.recorder
        final = not recorder.poll() or stop
        self.wave.queue_draw()
        elapsed = recorder.total_bytes / (2 * audio.RATE)
        self.filename.set_text(
            f"{elapsed:.1f} s" if self.microphone else f"{elapsed:.1f} / {self.duration:.1f} s"
        )
        if final:
            recorder.close()
            self.recorder = None
        pcm = recorder.speech_input(final)
        if pcm is not None:
            self.submit(pcm, final)

    def poll(self):
        try:
            if self.recorder:
                self.capture()
            while self.events.poll():
                kind, value = self.events.recv()
                if kind == "error":
                    raise RuntimeError(value)
                if kind == "ready":
                    self.start()
                elif kind == "consumed":
                    if self.recorder:
                        self.recorder.busy = False
                elif kind == "status":
                    self.status.set_text(value)
                elif kind == "preview":
                    self.result.set_text("\n".join([*self.lines, value]))
                elif kind == "segment":
                    self.lines.append(value)
                    self.result.set_text("\n".join(self.lines))
                elif kind == "done":
                    self.result.set_text("\n".join(self.lines) or "No speech detected")
                    self.status.set_text("Transcript")
                    self.timing.set_text(f"{value:,} ms")
                    self.timer = None
                    self.idle()
                    if self.snapshot:
                        GLib.timeout_add(300, self.snapshot)
                    return False
        except Exception as exc:
            self.timer = None
            self.fail(exc)
            return False
        return True

    def fail(self, exc):
        self.close()
        self.status.set_text(str(exc) or "Speech worker stopped unexpectedly")
        self.status.set_tooltip_text(self.status.get_text())

    def close(self):
        if self.timer:
            GLib.source_remove(self.timer)
            self.timer = None
        if self.recorder:
            self.recorder.close()
            self.recorder = None
        if self.process:
            self.requests.put(None)
            self.requests.cancel_join_thread()
            self.requests.close()
            if self.process.pid:
                self.process.join(0.15)
                if self.process.is_alive():
                    self.process.terminate()
                    self.process.join(0.3)
                    if self.process.is_alive():
                        self.process.kill()
                        self.process.join()
            self.events.close()
            self.process = None
        self.idle()
