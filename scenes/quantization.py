"""INT8 selection for the Speech and Voice ONNX models."""

import ctypes

NONE = 0
INT8 = 1

# (ailia environment ID, quantization mode). AUTO permits NPU acceleration.
BACKENDS = {"sdk": (0, NONE), "neon": (0, INT8), "npu": (-1, INT8)}


def set_quantization_mode(module, engine, symbol, mode):
    setter = getattr(engine, "set_quantization_mode", None)
    if setter is not None:
        setter(mode)
        return

    # The pinned pip packages create the instance and own its library handle.
    configure = getattr(module.dll, symbol, None)
    if configure is None:
        if mode == NONE:
            return  # Older SDK-only libraries already default to NONE.
        raise RuntimeError(
            f"{symbol} is unavailable. Install the bundled libraries with "
            "python3 scripts/copy_sdk.py --install-npu --package-dir ./python/ailia"
        )
    configure.argtypes = (ctypes.c_void_p, ctypes.c_int)
    configure.restype = ctypes.c_int
    engine._check(configure(engine._instance, mode))
