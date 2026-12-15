"""GTK chat panel shared by the text, image and local tool demos."""

import threading
from pathlib import Path

from gi.repository import GdkPixbuf, GLib, Gtk

from scenes import default_image, image_source
from scenes.gemma import PRESETS, Cancelled, Generation


class ChatPanel(Gtk.Box):
    def __init__(self, window, models, image, snapshot=None):
        super().__init__(orientation=Gtk.Orientation.VERTICAL, spacing=10)
        self.window, self.models, self.snapshot = window, models, snapshot
        self.image = image or default_image("vit")
        self.job = None
        self.history = []
        self.toolbar = Gtk.Box(spacing=10)
        self.pack_start(self.toolbar, False, False, 0)
        self.backend = Gtk.ComboBoxText()
        self.backend.append("split8", "ailia LLM NPU")
        self.backend.append("cpu", "llama.cpp")
        self.backend.set_active(0)
        self.mtp = Gtk.CheckButton(label="MTP")
        self.mtp.set_active(True)
        self.open_button = Gtk.Button(label="Open image…")
        self.open_button.connect("clicked", self.choose_image)
        self.ac = Gtk.Label(xalign=0)
        self.ac.set_ellipsize(3)
        self.clear = Gtk.Button(label="Clear chat")
        self.clear.connect("clicked", self.reset)
        for item in (self.backend, self.mtp, self.open_button, self.ac):
            self.toolbar.pack_start(item, item == self.ac, item == self.ac, 0)
        self.toolbar.pack_end(self.clear, False, False, 0)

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

    def select(self, mode):
        self.mode = mode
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
        self.reset()

    def fill_prompt(self, _button, prompt):
        self.entry.set_text(prompt)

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
        if self.mode == "vlm":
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
        question = self.entry.get_text().strip()
        if not question:
            return
        self.entry.set_text("")
        self.bubble(question, True)
        reply = self.bubble("…")
        self.button.set_label("Stop")
        self.busy(True)
        self.status.set_text("Preparing…")

        def notify(callback, *args):
            def apply():
                if self.job is job:
                    callback(*args)

            GLib.idle_add(apply)

        def update(answer):
            reply.set_text(answer)
            GLib.idle_add(self.bottom)

        job = Generation(self.models, lambda text: notify(self.status.set_text, text))
        self.job = job
        args = (
            self.mode,
            question,
            self.image,
            list(self.history),
            lambda text: notify(update, text),
            self.backend.get_active_id(),
            self.mtp.get_active(),
        )

        def generate():
            try:
                result = job.run(*args)
                notify(self.finish, reply, result, None)
            except Cancelled:
                notify(self.finish, reply, None, "Stopped")
            except Exception as error:
                notify(self.finish, reply, None, str(error))

        threading.Thread(target=generate, daemon=True).start()

    def busy(self, active):
        for widget in (self.window.model_selector, self.entry, self.presets, self.toolbar):
            widget.set_sensitive(not active)

    def finish(self, reply, result, error):
        stopped = self.job.stop.is_set()
        self.job = None
        self.busy(False)
        self.button.set_label("Send")
        self.button.set_sensitive(True)
        self.entry.grab_focus()
        if stopped or error:
            reply.set_text("Stopped" if stopped else error)
            self.status.set_text("Message excluded from conversation history.")
            return
        answer, status, pair, tool = result
        self.history.append(pair)
        self.status.set_text(f"{self.backend.get_active_text()}   ·   {status}")
        if tool:
            reply.set_text("Tool call  ·  " + answer)
            self.bubble(tool)
            if tool.startswith("Simulated AC"):
                self.ac.set_text(tool)
        if self.snapshot:
            GLib.timeout_add(300, self.snapshot)
