"""Compatibility with the pinned Speech and Voice Python bindings."""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from scenes.quantization import INT8, NONE, set_quantization_mode


class QuantizationTests(unittest.TestCase):
    def test_pip_binding_uses_the_instance_and_library_from_the_same_package(self):
        for symbol in ("ailiaSpeechSetQuantizationMode", "ailiaVoiceSetQuantizationMode"):
            with self.subTest(symbol=symbol):
                configure = Mock(return_value=0)
                module = SimpleNamespace(dll=SimpleNamespace(**{symbol: configure}))
                engine = SimpleNamespace(_instance=ctypes.c_void_p(123), _check=Mock())
                set_quantization_mode(module, engine, symbol, INT8)
                self.assertEqual(configure.argtypes, (ctypes.c_void_p, ctypes.c_int))
                self.assertIs(configure.restype, ctypes.c_int)
                configure.assert_called_once_with(engine._instance, 1)
                engine._check.assert_called_once_with(0)

    def test_native_error_propagates(self):
        module = Mock()
        module.dll.ailiaSpeechSetQuantizationMode.return_value = -15
        engine = SimpleNamespace(
            _instance=ctypes.c_void_p(123), _check=Mock(side_effect=RuntimeError)
        )
        with self.assertRaises(RuntimeError):
            set_quantization_mode(module, engine, "ailiaSpeechSetQuantizationMode", INT8)
        engine._check.assert_called_once_with(-15)

    def test_missing_symbol_allows_only_sdk(self):
        module = SimpleNamespace(dll=SimpleNamespace())
        engine = SimpleNamespace()
        set_quantization_mode(module, engine, "ailiaVoiceSetQuantizationMode", NONE)
        with self.assertRaisesRegex(RuntimeError, "copy_sdk.py"):
            set_quantization_mode(module, engine, "ailiaVoiceSetQuantizationMode", INT8)

    def test_prefer_python_method(self):
        engine = Mock()
        set_quantization_mode(None, engine, "ailiaSpeechSetQuantizationMode", INT8)
        engine.set_quantization_mode.assert_called_once_with(1)
