"""GTK chat panel shared by the text, image and local tool demos."""

import threading
from pathlib import Path

from gi.repository import GdkPixbuf, GLib, Gtk

from scenes import audio, default_image, image_source
from scenes.gemma import FILES, PRESETS, Cancelled, Generation, ToolResponseError


class ChatPanel(Gtk.Box):
    def __init__(self, window, models, image, snapshot=None, variant="E2B"):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.window, self.models, self.snapshot = window, models, snapshot
        self.image = image or default_image("vit")
        self.job = None
        self.session = Generation(models, self.progress, variant)
        self.history = []
        self.toolbar = Gtk.Box(spacing=10)
        self.pack_start(self.toolbar, False, False, 0)
        self.variant = Gtk.ComboBoxText()
        for name in FILES:
            self.variant.append(name, name)
        self.variant.set_active_id(variant)
        self.variant.connect("changed", self.change_variant)
        self.backend = Gtk.ComboBoxText()
        self.backend.append("npu", "ailia LLM NPU")
        self.backend.append("cpu", "llama.cpp")
        self.backend.set_active(0)
        self.mtp = Gtk.CheckButton(label="MTP")
        self.mtp.set_active(False)
        self.open_button = Gtk.Button(label="Open image…")
        self.open_button.connect("clicked", self.choose_image)
        self.ac = Gtk.Label(xalign=0)
        self.ac.set_ellipsize(3)
        self.clear = Gtk.Button(label="Clear chat")
        self.clear.connect("clicked", self.reset)
        for item in (self.variant, self.backend, self.mtp, self.open_button, self.ac):
            self.toolbar.pack_start(item, item == self.ac, item == self.ac, 0)
        self.toolbar.pack_end(self.clear, False, False, 0)

        self.recorder = self.wav = None
        self.audio_bar = Gtk.Box(spacing=10)
        self.pack_start(self.audio_bar, False, False, 0)
        self.source = Gtk.ComboBoxText()
        self.source.append("wav", "Sample WAV")
        self.source.append("mic", "Microphone")
        self.source.set_active(0)
        self.source.connect("changed", self.select_audio)
        self.record = Gtk.Button(label="Record")
        self.record.connect("clicked", self.toggle_record)
        self.waveform = Gtk.DrawingArea()
        self.waveform.set_size_request(100, 64)
        self.waveform.connect("draw", self.draw_audio)
        self.duration = Gtk.Label()
        for widget in (self.source, self.record, self.waveform, self.duration):
            self.audio_bar.pack_start(widget, widget == self.waveform, widget == self.waveform, 0)

        self.scroll = Gtk.ScrolledWindow()
        self.scroll.set_policy(Gtk.PolicyType.NEVER, Gtk.PolicyType.AUTOMATIC)
        self.messages = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.messages.set_border_width(8)
        self.scroll.add(self.messages)
        self.pack_start(self.scroll, True, True, 0)
        self.status = Gtk.Label(xalign=0)
        self.status.set_ellipsize(3)
        self.status.get_style_context().add_class("muted")
        self.pack_start(self.status, False, False, 0)
        row = Gtk.Box(spacing=10)
        self.presets = Gtk.FlowBox()
        self.presets.set_selection_mode(Gtk.SelectionMode.NONE)
        self.presets.set_homogeneous(True)
        self.presets.set_min_children_per_line(2)
        self.presets.set_max_children_per_line(4)
        self.presets.set_column_spacing(6)
        self.presets.set_row_spacing(4)
        self.pack_start(self.presets, False, False, 0)
        self.entry = Gtk.Entry()
        self.entry.set_max_length(2000)
        self.entry.set_placeholder_text("Ask Gemma…")
        self.entry.connect("activate", self.send)
        self.button = Gtk.Button(label="Send")
        self.button.get_style_context().add_class("primary")
        self.button.connect("clicked", self.send)
        row.pack_start(self.entry, True, True, 0)
        row.pack_end(self.button, False, False, 0)
        self.pack_end(row, False, False, 0)

    def progress(self, text):
        def apply():
            if self.job:
                self.status.set_text(text)

        GLib.idle_add(apply)

    def close(self):
        if self.recorder:
            self.finish_record(discard=True)
        self.wav = None
        if self.job:
            self.cancel()
        else:
            self.session.close()

    def change_variant(self, selector):
        self.session.close()
        self.session.variant = selector.get_active_id()
        self.reset()

    def select(self, mode):
        self.close()
        self.mode = mode
        self.audio_bar.set_visible(mode == "alm")
        if mode == "alm":
            if self.source.get_active_id() != "wav":
                self.source.set_active_id("wav")
            else:
                self.select_audio()
        self.open_button.set_visible(mode == "vlm")
        self.ac.set_visible(mode == "tool")
        for child in self.presets.get_children():
            child.destroy()
        for label, prompt in PRESETS[mode]:
            button = Gtk.Button(label=label)
            button.set_tooltip_text(prompt)
            button.connect("clicked", self.fill_prompt, prompt)
            self.presets.add(button)
        self.presets.show_all()
        self.entry.set_text(PRESETS[mode][0][1])
        if mode != "alm":
            self.reset()

    def fill_prompt(self, _button, prompt):
        self.entry.set_text(prompt)

    def select_audio(self, *_):
        sample = self.source.get_active_id() == "wav"
        self.record.set_visible(not sample)
        self.wav = audio.SAMPLE.read_bytes() if sample else None
        self.reset()

    def draw_audio(self, widget, cr):
        pcm = self.recorder.pcm if self.recorder else audio.samples(self.wav) if self.wav else b""
        width, height = widget.get_allocated_width(), widget.get_allocated_height()
        bars = audio.peaks(pcm, max(1, width // 3))
        cr.set_source_rgb(0.04, 0.52, 0.60)
        cr.set_line_width(2)
        for i, peak in enumerate(bars):
            x = (i + 0.5) * width / len(bars)
            amplitude = max(1, peak * height / 2)
            cr.move_to(x, height / 2 - amplitude)
            cr.line_to(x, height / 2 + amplitude)
        cr.stroke()

    def toggle_record(self, *_):
        if self.recorder:
            self.finish_record()
            return
        try:
            self.recorder = audio.Recorder()
        except OSError as error:
            self.status.set_text(str(error))
            return
        self.wav = None
        self.reset()
        self.record.set_label("Stop")
        self.source.set_sensitive(False)
        self.busy(True)
        self.status.set_text("Recording… Stop when ready (30 s maximum).")
        self.deadline = GLib.get_monotonic_time() + audio.SECONDS * 1_000_000
        self.timer = GLib.timeout_add(60, self.poll_record)

    def poll_record(self):
        if not self.recorder.poll() or GLib.get_monotonic_time() >= self.deadline:
            self.timer = None
            self.finish_record()
            return False
        self.duration.set_text(f"{len(self.recorder.pcm) / (2 * audio.RATE):.1f} s")
        self.waveform.queue_draw()
        return True

    def finish_record(self, discard=False):
        if self.timer:
            GLib.source_remove(self.timer)
        recorder, self.recorder = self.recorder, None
        recorder.close()
        self.record.set_label("Record")
        self.source.set_sensitive(True)
        self.busy(False)
        if not discard:
            try:
                self.wav = audio.encode(recorder.pcm)
                self.reset()
            except ValueError as error:
                self.reset()
                self.status.set_text(str(error))

    def choose_image(self, *_):
        dialog = Gtk.FileChooserDialog(
            title="Choose a picture", parent=self.window, action=Gtk.FileChooserAction.OPEN
        )
        dialog.add_buttons("Cancel", Gtk.ResponseType.CANCEL, "Open", Gtk.ResponseType.OK)
        images = Gtk.FileFilter()
        images.set_name("JPEG or PNG")
        for mime in ("image/jpeg", "image/png"):
            images.add_mime_type(mime)
        dialog.add_filter(images)
        if dialog.run() == Gtk.ResponseType.OK:
            self.image = Path(dialog.get_filename())
            self.reset()
        dialog.destroy()

    def reset(self, *_):
        self.history.clear()
        for widget in self.messages.get_children():
            widget.destroy()
        self.ac.set_text("Simulated AC · not set")
        self.status.set_text("Send a message to start. Missing models will download on first use.")
        self.button.set_sensitive(self.mode != "alm" or bool(self.wav))
        if self.mode == "alm":
            self.waveform.queue_draw()
            duration = len(audio.samples(self.wav)) / (2 * audio.RATE) if self.wav else 0
            self.duration.set_text(f"{duration:.1f} s")
            self.status.set_text(
                "Choose a prompt or enter a question. CPU audio processing may take several minutes."
            )
            self.bubble(
                "Ask a question about the audio and press Send."
                if self.wav
                else "Press Record to capture up to 30 seconds of audio."
            )
        elif self.mode == "vlm":
            try:
                pix = GdkPixbuf.Pixbuf.new_from_file_at_scale(str(self.image), 384, 240, True)
                picture = Gtk.Image.new_from_pixbuf(pix)
                picture.set_halign(Gtk.Align.START)
                self.messages.pack_start(picture, False, False, 0)
                picture.show()
                self.status.set_text(image_source(self.image) or self.image.name)
            except GLib.Error as error:
                self.status.set_text(str(error))
        elif self.mode == "tool":
            self.bubble(
                "Try setting the simulated AC (16–30 °C), arithmetic, the clock or free disk space."
            )
        else:
            self.bubble("Choose a prompt below or type a question, then press Send.")

    def bottom(self):
        adj = self.scroll.get_vadjustment()
        adj.set_value(adj.get_upper() - adj.get_page_size())

    def bubble(self, text, user=False):
        label = Gtk.Label(label=text, xalign=0, selectable=True)
        label.set_halign(Gtk.Align.END if user else Gtk.Align.START)
        label.set_line_wrap(True)
        label.set_line_wrap_mode(2)
        label.set_max_width_chars(56)
        label.get_style_context().add_class("question" if user else "reply")
        self.messages.pack_start(label, False, False, 0)
        label.show()
        GLib.idle_add(self.bottom)
        return label

    def cancel(self):
        if self.job:
            self.job.cancel()

    def send(self, *_):
        if self.job:
            self.cancel()
            self.button.set_sensitive(False)
            self.status.set_text("Stopping…")
            return
        if self.mode == "alm" and not self.wav:
            return
        question = self.entry.get_text().strip()
        if not question:
            return
        self.entry.set_text("")
        self.bubble(question, True)
        reply = self.bubble("…")
        self.button.set_label("Stop")
        self.busy(True)
        self.audio_bar.set_sensitive(False)
        self.status.set_text("Preparing…")

        def notify(callback, *args):
            def apply():
                if self.job is job:
                    callback(*args)

            GLib.idle_add(apply)

        def update(answer):
            reply.set_text("Tool preview  ·  " + answer if self.mode == "tool" else answer)
            GLib.idle_add(self.bottom)

        job = self.session
        job.stop.clear()
        self.job = job
        args = (
            self.mode,
            question,
            self.wav if self.mode == "alm" else self.image,
            list(self.history),
            lambda text: notify(update, text),
            self.backend.get_active_id(),
            self.mtp.get_active(),
        )

        def generate():
            try:
                result = job.run(*args)
                notify(self.finish, reply, result, None)
            except ToolResponseError as error:
                notify(self.finish, reply, None, str(error))
            except Cancelled:
                job.close()
                notify(self.finish, reply, None, "Stopped")
            except Exception as error:
                job.close()
                notify(self.finish, reply, None, str(error))

        threading.Thread(target=generate).start()

    def busy(self, active):
        for widget in (self.window.model_selector, self.entry, self.presets, self.toolbar):
            widget.set_sensitive(not active)

    def finish(self, reply, result, error):
        stopped = self.job.stop.is_set()
        self.job = None
        self.busy(False)
        self.audio_bar.set_sensitive(True)
        self.button.set_label("Send")
        self.button.set_sensitive(True)
        self.entry.grab_focus()
        if stopped or error:
            reply.set_text("Stopped" if stopped else error)
            self.status.set_text("Message excluded from conversation history.")
            return
        answer, status, turn, tool = result
        self.history.append(turn)
        self.history = self.history[-16:]
        self.status.set_text(f"{self.backend.get_active_text()}   ·   {status}")
        if tool:
            reply.set_text("Tool call  ·  " + answer)
            self.bubble(tool)
            if tool.startswith("Simulated AC"):
                self.ac.set_text(tool)
        if self.snapshot:
            GLib.timeout_add(300, self.snapshot)
