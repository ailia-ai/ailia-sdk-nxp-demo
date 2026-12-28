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

    @patch("scenes.audio.os.set_blocking")
    @patch("scenes.audio.subprocess.Popen")
    def test_continuous_speech(self, popen, _blocking):
        second = 2 * audio.RATE
        data = b"".join(bytes([i]) * second for i in range(95))
        # Split a sample between reads, then stop exactly on a second boundary.
        popen.return_value.stdout.read.side_effect = [
            data[:1],
            data[1 : second * 30],
            data[second * 30 : second * 61],
            data[second * 61 :],
            None,
        ]
        recorder = audio.Recorder(continuous=True)
        self.assertNotIn("-d", popen.call_args.args[0])
        self.assertTrue(recorder.poll())
        self.assertIsNone(recorder.speech_input(final=False))
        self.assertTrue(recorder.poll())
        first = recorder.speech_input(final=False)
        self.assertTrue(recorder.busy)
        for _ in range(2):
            self.assertTrue(recorder.poll())
            self.assertIsNone(recorder.speech_input(final=False))
            self.assertLessEqual(len(recorder.pcm), 30 * second)
        self.assertEqual(recorder.total_bytes, len(data))
        self.assertEqual(recorder.pcm, data[-30 * second :])
        recorder.busy = False
        backlog = recorder.speech_input(final=False)
        self.assertEqual(len(backlog), 65 * second)
        self.assertTrue(recorder.poll())
        last = recorder.speech_input(final=True)
        self.assertEqual(len(last), 2)
        self.assertEqual(first + backlog + last, data)
        recorder.close()

    @patch("scenes.audio.os.set_blocking")
    @patch("scenes.audio.subprocess.Popen")
    def test_stop_while_worker_is_busy(self, popen, _blocking):
        initial = bytes(2 * audio.RATE + 2)
        rest = b"ab" * (audio.RATE * 23)
        popen.return_value.stdout.read.side_effect = [initial, rest]
        recorder = audio.Recorder(continuous=True)
        recorder.poll()
        first = recorder.speech_input(final=False)
        recorder.poll()
        self.assertIsNone(recorder.speech_input(final=False))
        self.assertEqual(first + recorder.speech_input(final=True), initial + rest)
        recorder.close()

    @patch("scenes.audio.os.set_blocking")
    @patch("scenes.audio.subprocess.Popen")
    def test_default_recorder_still_stops_at_limit(self, popen, _blocking):
        popen.return_value.stdout.read.return_value = bytes(2 * audio.RATE * audio.SECONDS)
        recorder = audio.Recorder()
        self.assertEqual(popen.call_args.args[0][-2:], ["-d", "30"])
        self.assertFalse(recorder.poll())
        recorder.close()
