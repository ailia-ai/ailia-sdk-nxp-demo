import unittest
from unittest.mock import Mock, patch

from scenes import audio


class AudioTests(unittest.TestCase):
    def test_sample_and_limit(self):
        pcm = audio.samples(audio.SAMPLE.read_bytes())
        self.assertGreater(len(pcm), 0)
        self.assertEqual(audio.samples(audio.encode(pcm)), pcm)
        self.assertEqual(len(audio.samples(audio.encode(pcm * 4))), 2 * audio.RATE * 30)
        self.assertRaises(ValueError, audio.encode, b"")

    def test_waveform(self):
        peaks = audio.peaks(b"\x00\x80\x00\x00\x00\x40", 2)
        self.assertEqual(list(peaks), [1.0, 0.5])
        self.assertEqual(audio.peaks(b"", 2), [])

    def test_usb_capture_selection(self):
        pcm = Mock()
        pcm.read_text.return_value = "01-00: USB Audio : playback 1\n03-02: USB Audio : capture 1"
        self.assertEqual(audio.microphone(pcm), "plughw:3,2")
        pcm.read_text.return_value = "01-00: USB Audio : playback 1"
        self.assertEqual(audio.microphone(pcm), "default")

    @patch("scenes.audio.os.set_blocking")
    @patch("scenes.audio.subprocess.Popen")
    def test_nonblocking_recording(self, popen, _blocking):
        proc = popen.return_value
        proc.stdout.read.side_effect = [None, b"\x00\x01", b""]
        recorder = audio.Recorder()
        self.assertTrue(recorder.poll())
        self.assertTrue(recorder.poll())
        self.assertFalse(recorder.poll())
        self.assertEqual(recorder.pcm, b"\x00\x01")
        recorder.close()
        proc.stdout.close.assert_called_once()
