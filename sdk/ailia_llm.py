import ctypes
import json
import os
import sys

import numpy
import ailia

import os
import platform

#### dependency check
if sys.platform == "win32":
    import ctypes
    if platform.machine() != "ARM64":
        try:
            for library in ["vcruntime140.dll", "vcruntime140_1.dll", "msvcp140.dll"]:
                ctypes.windll.LoadLibrary(library)
        except:
            print("  WARNING Please install MSVC 2015-2019 runtime from https://docs.microsoft.com/ja-jp/cpp/windows/latest-supported-vc-redist")


#### loading DLL / DYLIB / SO  ####
if sys.platform == "win32":
    if platform.machine() == "ARM64":
        dll_platform = "windows/arm64"
    else:
        dll_platform = "windows/x64"
    dll_name = "ailia_llm.dll"
    load_fn = ctypes.WinDLL
elif sys.platform == "darwin":
    dll_platform = "mac"
    dll_name = "libailia_llm.dylib"
    load_fn = ctypes.CDLL
else:
    is_arm = "arm" in platform.machine() or platform.machine() == "aarch64"
    if is_arm:
        if platform.architecture()[0] == "32bit":
            dll_platform = "linux/armeabi-v7a"
        else:
            dll_platform = "linux/arm64-v8a"
    else:
        dll_platform = "linux/x64"
    dll_name = "libailia_llm.so"
    load_fn = ctypes.CDLL

dll_found = False
candidate = ["", str(os.path.dirname(os.path.abspath(__file__))) + str(os.sep), str(os.path.dirname(os.path.abspath(__file__))) + str(os.sep) + dll_platform + str(os.sep)]

for dir in candidate:
    try:
        dll = load_fn(dir + dll_name) # Load gpu library first
        dll_found = True
    except:
        pass

if not dll_found:
    msg = "DLL load failed : \'" + dll_name + "\' is not found"
    raise ImportError(msg)

# ==============================================================================

from ctypes import *

AILIA_LLM_STATUS_SUCCESS = ( 0 )
AILIA_LLM_STATUS_INVALID_ARGUMENT = ( -1 )
AILIA_LLM_STATUS_INVALID_STATE = ( -7 )
AILIA_LLM_STATUS_CONTEXT_FULL = ( -8 )
AILIA_LLM_STATUS_PARSE_ERROR = ( -10 )
AILIA_LLM_STATUS_UNIMPLEMENTED = ( -15 )
AILIA_LLM_STATUS_OTHER_ERROR = ( -128 )

class AILIALLMChatMessage(ctypes.Structure):
    """Structure representing a single chat message for text-only prompts.

    Attributes
    ----------
    role : bytes
        The role of the message sender (e.g., b"system", b"user", b"assistant").
    content : bytes
        The text content of the message in UTF-8 encoding.
    """
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("content", ctypes.c_char_p)
    ]

class AILIALLMMediaData(ctypes.Structure):
    """Structure representing media data for multimodal prompts.

    Attributes
    ----------
    media_type : bytes
        The type of media (e.g., b"image").
    file_path : bytes
        File path to the media resource in UTF-8 encoding.
    data : ctypes.POINTER(ctypes.c_ubyte)
        Pointer to a media buffer (encoded file bytes, or raw RGB pixels when
        width and height are set). Takes precedence over file_path.
        Can be None if file_path is used.
    data_size : int
        Size of the media buffer in bytes.
    width : int
        Width of raw RGB image data in pixels (0 for files and encoded data).
    height : int
        Height of raw RGB image data in pixels (0 for files and encoded data).
    """
    _fields_ = [
        ("media_type", ctypes.c_char_p),
        ("file_path", ctypes.c_char_p),
        ("data", ctypes.POINTER(ctypes.c_ubyte)),
        ("data_size", ctypes.c_uint),
        ("width", ctypes.c_uint),
        ("height", ctypes.c_uint)
    ]

class AILIALLMMultimodalChatMessage(ctypes.Structure):
    """Structure representing a single chat message with optional media attachments.

    Attributes
    ----------
    role : bytes
        The role of the message sender (e.g., b"system", b"user", b"assistant").
    content : bytes
        The text content of the message in UTF-8 encoding.
    media_data : ctypes.POINTER(AILIALLMMediaData)
        Pointer to an array of media data attached to this message.
        Can be None if no media is attached.
    media_count : int
        Number of media data entries attached to this message.
    """
    _fields_ = [
        ("role", ctypes.c_char_p),
        ("content", ctypes.c_char_p),
        ("media_data", ctypes.POINTER(AILIALLMMediaData)),
        ("media_count", ctypes.c_uint)
    ]

# ==============================================================================

dll.ailiaLLMCreate.restype = c_int
dll.ailiaLLMCreate.argtypes = (POINTER(c_void_p), )

dll.ailiaLLMDestroy.restype = None
dll.ailiaLLMDestroy.argtypes = (c_void_p, )

dll.ailiaLLMGetBackendCount.restype = c_int
dll.ailiaLLMGetBackendCount.argtypes = (POINTER(c_uint32), )

dll.ailiaLLMGetBackendName.restype = c_int
dll.ailiaLLMGetBackendName.argtypes = (POINTER(c_char_p), c_uint32)

dll.ailiaLLMGetBackendDeviceName.restype = c_int
dll.ailiaLLMGetBackendDeviceName.argtypes = (POINTER(c_char_p), c_uint32)

dll.ailiaLLMSetNumThreads.restype = c_int
dll.ailiaLLMSetNumThreads.argtypes = (c_void_p, c_uint32)

dll.ailiaLLMSetQNNGraphSwitching.restype = c_int
dll.ailiaLLMSetQNNGraphSwitching.argtypes = (c_void_p, c_uint32)

dll.ailiaLLMSetBackend.restype = c_int
dll.ailiaLLMSetBackend.argtypes = (c_void_p, c_uint32)

dll.ailiaLLMGetQNNModelName.restype = c_int
dll.ailiaLLMGetQNNModelName.argtypes = (POINTER(c_char_p), )
dll.ailiaLLMGetModelName.restype = c_int
dll.ailiaLLMGetModelName.argtypes = (POINTER(c_char_p), )

dll.ailiaLLMOpenModelFileA.restype = c_int
dll.ailiaLLMOpenModelFileA.argtypes = (c_void_p, c_char_p, c_uint32)

dll.ailiaLLMOpenModelFileW.restype = c_int
dll.ailiaLLMOpenModelFileW.argtypes = (c_void_p, c_wchar_p, c_uint32)

dll.ailiaLLMOpenMtpModelFileA.restype = c_int
dll.ailiaLLMOpenMtpModelFileA.argtypes = (c_void_p, c_char_p, c_uint)

dll.ailiaLLMOpenMtpModelFileW.restype = c_int
dll.ailiaLLMOpenMtpModelFileW.argtypes = (c_void_p, c_wchar_p, c_uint)

dll.ailiaLLMGetDeltaTextSize.restype = c_int
dll.ailiaLLMGetDeltaTextSize.argtypes = (c_void_p, POINTER(c_uint32))

dll.ailiaLLMGetDeltaText.restype = c_int
dll.ailiaLLMGetDeltaText.argtypes = (c_void_p, numpy.ctypeslib.ndpointer(
                dtype=numpy.uint8, flags='CONTIGUOUS'
            ),                               # text
            ctypes.c_uint)

dll.ailiaLLMSetSamplingParams.restype = c_int
dll.ailiaLLMSetSamplingParams.argtypes = (c_void_p, ctypes.c_uint, ctypes.c_float, ctypes.c_float, ctypes.c_uint)

dll.ailiaLLMSetPromptJson.restype = c_int
dll.ailiaLLMSetPromptJson.argtypes = (c_void_p, c_char_p)
dll.ailiaLLMGetResponseJsonSize.restype = c_int
dll.ailiaLLMGetResponseJsonSize.argtypes = (c_void_p, POINTER(c_uint32))
dll.ailiaLLMGetResponseJson.restype = c_int
dll.ailiaLLMGetResponseJson.argtypes = (c_void_p, c_void_p, c_uint32)

dll.ailiaLLMSetPrompt.restype = c_int
dll.ailiaLLMSetPrompt.argtypes = (c_void_p, ctypes.POINTER(AILIALLMChatMessage), ctypes.c_uint)

dll.ailiaLLMGenerate.restype = c_int
dll.ailiaLLMGenerate.argtypes = (c_void_p, POINTER(c_uint32))

dll.ailiaLLMGetTokenCount.restype = c_int
dll.ailiaLLMGetTokenCount.argtypes = (c_void_p, POINTER(c_uint32), c_char_p)

dll.ailiaLLMGetPromptTokenCount.restype = c_int
dll.ailiaLLMGetPromptTokenCount.argtypes = (c_void_p, POINTER(c_uint32))

dll.ailiaLLMGetGeneratedTokenCount.restype = c_int
dll.ailiaLLMGetGeneratedTokenCount.argtypes = (c_void_p, POINTER(c_uint32))

dll.ailiaLLMOpenMultimodalProjectorFileA.restype = c_int
dll.ailiaLLMOpenMultimodalProjectorFileA.argtypes = (c_void_p, c_char_p)

dll.ailiaLLMOpenMultimodalProjectorFileW.restype = c_int
dll.ailiaLLMOpenMultimodalProjectorFileW.argtypes = (c_void_p, c_wchar_p)

dll.ailiaLLMGetMultimodalCapabilities.restype = c_int
dll.ailiaLLMGetMultimodalCapabilities.argtypes = (c_void_p, POINTER(c_uint32), POINTER(c_uint32))

dll.ailiaLLMSetMultimodalPrompt.restype = c_int
dll.ailiaLLMSetMultimodalPrompt.argtypes = (c_void_p, ctypes.POINTER(AILIALLMMultimodalChatMessage), ctypes.c_uint)

dll.ailiaLLMSetThinking.restype = c_int
dll.ailiaLLMSetThinking.argtypes = (c_void_p, ctypes.c_uint)

dll.ailiaLLMSetTools.restype = c_int
dll.ailiaLLMSetTools.argtypes = (c_void_p, c_char_p)

dll.ailiaLLMGetErrorDetail.restype = c_char_p
dll.ailiaLLMGetErrorDetail.argtypes = (c_void_p,)

# ==============================================================================
# base model class
# ==============================================================================

class AiliaLLMError(RuntimeError):
    """Exception raised when an ailia LLM operation fails.

    Attributes
    ----------
    code : int
        The native error code returned by the ailia LLM library.
    """
    def __init__(self, message, code):
        """Initialize AiliaLLMError.

        Parameters
        ----------
        message : str
            Human-readable error description.
        code : int
            Native error code from the ailia LLM library.
        """
        super().__init__(f"{message} code:{code}")
        self.code = code

class AiliaLLM():
    """Main class for ailia LLM inference.

    Provides text generation using large language models via the ailia LLM
    native backend. Supports both text-only and multimodal (vision/audio)
    generation.

    Notes
    -----
    When using QNN, call :meth:`close` explicitly on the same thread that
    created the instance, whether it is the main thread or a worker thread.
    For other backends, explicit cleanup is optional; resources are also
    released automatically by ``__del__``.

    Examples
    --------
    >>> import ailia_llm
    >>> llm = ailia_llm.AiliaLLM()
    >>> llm.open("model.gguf")
    >>> for delta in llm.generate([{"role": "user", "content": "Hello!"}]):
    ...     print(delta, end="", flush=True)
    """
    _instance = None
    _context_full = False
    _multimodal_projector_opened = False

    def _check(self, status):
        if status != AILIA_LLM_STATUS_SUCCESS:
            raise AiliaLLMError(self.get_error_detail() or "ailia LLM error", status)

    def get_error_detail(self):
        """Return the detail of the last failed native operation."""
        detail = dll.ailiaLLMGetErrorDetail(self._instance)
        return detail.decode('utf-8', errors='replace') if detail else ''

    def _string_buffer_aw(self, path):
        if sys.platform == "win32":
            return ctypes.create_unicode_buffer(path)
        else:
            return ctypes.create_string_buffer(path.encode("utf-8"))

    def _string_buffer(self, path):
        return ctypes.create_string_buffer(path.encode("utf-8"))

    def _string_to_c_char_p(self, s):
        return ctypes.c_char_p(s.encode('utf-8'))

    def __init__(self):
        """Create an ailia LLM instance.

        Allocates a native LLM context. Call :meth:`open` to load a model
        before generating text.
        When using QNN, call :meth:`close` on the same thread that creates
        this instance.

        Raises
        ------
        AiliaLLMError
            If the native context creation fails.
        """
        self._instance = ctypes.c_void_p(None)
        self._check(dll.ailiaLLMCreate(cast(pointer(self._instance), POINTER(c_void_p))))

    @staticmethod
    def get_backend_list():
        """Return all available backends and their selection indices.

        Returns
        -------
        list of dict
            Each item contains ``backend_name``, ``device_name``, and ``idx``.
            Use ``backend_name`` to select a backend type, then pass ``idx``
            to :meth:`set_backend` before opening a model.
        """
        count = c_uint32()
        status = dll.ailiaLLMGetBackendCount(byref(count))
        if status != AILIA_LLM_STATUS_SUCCESS:
            raise AiliaLLMError("Failed to get backend list", status)

        backends = []
        for index in range(count.value):
            backend_name = c_char_p()
            status = dll.ailiaLLMGetBackendName(
                byref(backend_name), c_uint32(index))
            if status != AILIA_LLM_STATUS_SUCCESS:
                raise AiliaLLMError("Failed to get backend name", status)

            device_name = c_char_p()
            status = dll.ailiaLLMGetBackendDeviceName(
                byref(device_name), c_uint32(index))
            if status != AILIA_LLM_STATUS_SUCCESS:
                raise AiliaLLMError("Failed to get backend device name", status)

            backends.append({
                "backend_name": backend_name.value.decode("utf-8"),
                "device_name": device_name.value.decode("utf-8"),
                "idx": index,
            })
        return backends

    @staticmethod
    def get_model_name():
        """Return the device's QNN or Neuron model identifier without opening a model."""
        name = c_char_p()
        status = dll.ailiaLLMGetModelName(byref(name))
        if status != AILIA_LLM_STATUS_SUCCESS:
            raise AiliaLLMError("Failed to get model name", status)
        if name.value is None:
            raise AiliaLLMError("Model name is null", AILIA_LLM_STATUS_OTHER_ERROR)
        return name.value.decode("utf-8")

    @staticmethod
    def get_qnn_model_name():
        """Return the QNN model name for the current device, e.g. ``"sm7635"``.

        The name is an artifact stem, not a numeric SoC ID. Use it to select
        a matching precompiled text ``.qnn`` and multimodal projector ``.qnn``.
        This method can be called on an instance or the class without opening
        a model. The returned native string is
        copied before this method returns; callers must not free it.

        Raises
        ------
        AiliaLLMError
            If QNN is unavailable, the plug-in is absent, or the SoC is
            unsupported. The native error code is available as ``code``.
        """
        name = c_char_p()
        status = dll.ailiaLLMGetQNNModelName(byref(name))
        if status != AILIA_LLM_STATUS_SUCCESS:
            raise AiliaLLMError("Failed to get QNN model name", status)
        if name.value is None:
            raise AiliaLLMError("QNN model name is null", AILIA_LLM_STATUS_OTHER_ERROR)
        return name.value.decode("utf-8")

    def set_num_threads(self, n_threads):
        """Set shared CPU threads before open; default/0 selects automatically.

        Android uses performance (big/prime) cores when topology is available.
        Applies to target decode/prefill, assistant and VLM/ALM CPU processing.
        """
        if not isinstance(n_threads, int) or not 0 <= n_threads <= 0x7fffffff:
            raise ValueError("n_threads must be between 0 and INT_MAX")
        self._check(dll.ailiaLLMSetNumThreads(self._instance, c_uint32(n_threads)))

    def set_qnn_graph_switching(self, enable):
        """Configure QNN graph switching before :meth:`open`; disabled by default.

        Applies to LLM, MTP, vision and audio graphs.
        When disabled (default), contexts are retained to prioritize speed. The LLM context is
        loaded with the MTP context when the MTP model is opened, or otherwise on the first
        generation or before the first vision or audio input. When enabled, contexts are loaded when
        needed and released when switching between media and the LLM to reduce memory usage,
        but reloading may increase processing time. In both modes, vision and audio contexts
        are loaded on first use. Enable this on devices with limited memory (e.g. VLM on SM8475).
        Disabling succeeds even when QNN is unavailable.

        Parameters
        ----------
        enable : bool
            True to enable graph switching, False to disable it (default: disabled).

        Raises
        ------
        AiliaLLMError
            If the operation fails. The native error code is
            ``AILIA_LLM_STATUS_UNIMPLEMENTED`` when enabling without QNN, or
            ``AILIA_LLM_STATUS_INVALID_STATE`` after opening a model.
        """
        self._check(dll.ailiaLLMSetQNNGraphSwitching(
            self._instance, c_uint32(1 if enable else 0)))

    def set_backend(self, index):
        """Select a backend before :meth:`open`.

        With no selection, model format selects the backend automatically.
        Select CPU/GPU for GGUF, HTP (QNN) for ``.qnn``, or Neuron Adapter
        for ``.neuron``.
        """
        self._check(dll.ailiaLLMSetBackend(self._instance, c_uint32(index)))

    def open(self, model_path, n_ctx = 0):
        """Open and load a language model file.

        Parameters
        ----------
        model_path : str
            Path to a GGUF model, a SoC-specific QNN package (``.qnn``), or a
            MediaTek Neuron Adapter package (``.neuron``). Use
            :meth:`open_multimodal_projector` with the matching projector for
            vision or audio.
        n_ctx : int, optional, default=0
            Context window size (number of tokens).
            When 0, the default context size of the model is used.

        Raises
        ------
        AiliaLLMError
            If the model file cannot be opened or loaded.

        Examples
        --------
        >>> import ailia_llm
        >>> llm = ailia_llm.AiliaLLM()
        >>> llm.open("path/to/model.gguf", n_ctx=4096)
        """
        if "time_license" in ailia.get_version():
            ailia.check_and_download_license()

        # Reset multimodal projector state when opening a new model
        self._multimodal_projector_opened = False

        p1 = self._string_buffer_aw(model_path)

        if sys.platform == "win32":
            self._check(dll.ailiaLLMOpenModelFileW(self._instance, p1, ctypes.c_uint32(n_ctx)))
        else:
            self._check(dll.ailiaLLMOpenModelFileA(self._instance, p1, ctypes.c_uint32(n_ctx)))

    def open_mtp_model(self, model_path, n_draft):
        """Open an MTP assistant and enable draft/target verification decoding.

        Use the matching Gemma 4 assistant in the target's format (GGUF,
        ``.qnn``, or ``.neuron``). Call after opening the target and before
        setting a prompt. Set n_draft to at least 1. Use 3 for the v1.6.0
        Neuron Adapter models. QNN supports up to 3 draft tokens.
        """
        if not isinstance(n_draft, int) or not 1 <= n_draft <= 0xffffffff:
            raise ValueError("n_draft must be a positive unsigned 32-bit integer")
        path = self._string_buffer_aw(model_path)
        if sys.platform == "win32":
            self._check(dll.ailiaLLMOpenMtpModelFileW(self._instance, path, n_draft))
        else:
            self._check(dll.ailiaLLMOpenMtpModelFileA(self._instance, path, n_draft))

    def open_multimodal_projector(self, mmproj_path):
        """Open a multimodal projector file for vision or audio support.

        Must be called after :meth:`open` to enable multimodal capabilities
        such as image or audio understanding.

        Parameters
        ----------
        mmproj_path : str
            Path to the matching multimodal projector in GGUF, ``.qnn``, or
            ``.neuron`` format.

        Raises
        ------
        AiliaLLMError
            If the projector file cannot be opened or loaded.

        Examples
        --------
        >>> import ailia_llm
        >>> llm = ailia_llm.AiliaLLM()
        >>> llm.open("model.gguf")
        >>> llm.open_multimodal_projector("mmproj-model.gguf")
        """
        p1 = self._string_buffer_aw(mmproj_path)

        if sys.platform == "win32":
            self._check(dll.ailiaLLMOpenMultimodalProjectorFileW(self._instance, p1))
        else:
            self._check(dll.ailiaLLMOpenMultimodalProjectorFileA(self._instance, p1))

        self._multimodal_projector_opened = True

    def get_multimodal_capabilities(self):
        """Query the multimodal capabilities of the loaded model.

        Returns
        -------
        dict
            A dictionary with the following keys:
                - ``"vision"`` (bool): Whether the model supports image input.
                - ``"audio"`` (bool): Whether the model supports audio input.

        Raises
        ------
        AiliaLLMError
            If the capability query fails.

        Examples
        --------
        >>> import ailia_llm
        >>> llm = ailia_llm.AiliaLLM()
        >>> llm.open("model.gguf")
        >>> llm.open_multimodal_projector("mmproj-model.gguf")
        >>> caps = llm.get_multimodal_capabilities()
        >>> caps["vision"]
        True
        """
        vision_support = ctypes.c_uint(0)
        audio_support = ctypes.c_uint(0)
        self._check(dll.ailiaLLMGetMultimodalCapabilities(self._instance, ctypes.byref(vision_support), ctypes.byref(audio_support)))
        return {"vision": bool(vision_support.value), "audio": bool(audio_support.value)}

    def _has_media_data(self, prompts):
        """Check if any message in prompts contains media_data.

        Parameters
        ----------
        prompts : list[dict]
            A list of message dictionaries.

        Returns
        -------
        bool
            True if any message contains a non-empty media_data key.
        """
        for prompt in prompts:
            if "media_data" in prompt and prompt["media_data"]:
                return True
        return False

    def set_thinking(self, enable):
        """Enable or disable thinking (reasoning output) for thinking models.

        Parameters
        ----------
        enable : bool
            True to enable thinking output, False to disable it.

        Raises
        ------
        AiliaLLMError
            If the operation fails.
        """
        self._check(dll.ailiaLLMSetThinking(self._instance, ctypes.c_uint(1 if enable else 0)))

    def set_tools(self, tools):
        """Set the tool (function) definitions for tool use (function calling).

        The tools are rendered into the prompt through the chat template on the
        next :meth:`generate` call, the model output is constrained to the tool
        call syntax, and the raw output can be converted into tool calls with
        :meth:`get_response_json`.
        Available for models whose chat template supports tool calling (e.g. Gemma 4).

        While tools are set, the legacy :meth:`generate` prompt path fails
        with INVALID_STATE. Use :meth:`generate_json` from the first turn and
        :meth:`get_response_json` afterwards.
        Deltas are optional streaming previews and need not be concatenated.

        Parameters
        ----------
        tools : list[dict] or None
            OpenAI-compatible tool definitions. None or an empty list clears the tools.

        Raises
        ------
        AiliaLLMError
            If the tool definitions are invalid or the operation fails.

        Examples
        --------
        >>> llm.set_tools([
        ...     {
        ...         "type": "function",
        ...         "function": {
        ...             "name": "get_weather",
        ...             "description": "Get the current weather of a city.",
        ...             "parameters": {
        ...                 "type": "object",
        ...                 "properties": {"city": {"type": "string"}},
        ...                 "required": ["city"],
        ...             },
        ...         },
        ...     }
        ... ])
        """
        if not tools:
            self._check(dll.ailiaLLMSetTools(self._instance, None))
            return
        tools_json = json.dumps(tools, ensure_ascii=False)
        self._check(dll.ailiaLLMSetTools(self._instance, self._string_to_c_char_p(tools_json)))

    def generate_json(self, messages, top_k=40, top_p=0.9, temp=0.4, dist=1234):
        """Generate from structured JSON-compatible message dictionaries.

        Required while tools are set. User content can be an array of text,
        image or audio parts with file_path or base64 data. Load a compatible
        projector first for media; submit image and audio in separate prompts.
        Retrieve history with get_response_json().
        Yielded deltas are optional display output; the SDK accumulates them.
        """
        yield from self._generate_text_internal(messages, top_k, top_p, temp, dist, structured=True)

    def get_response_json(self):
        """Return the buffered assistant object after generation.

        Raises AiliaLLMError for invalid state or incomplete calls/thinking.
        Does not require collecting the deltas. A new prompt resets the buffer.
        """
        size = c_uint32()
        self._check(dll.ailiaLLMGetResponseJsonSize(self._instance, ctypes.byref(size)))
        buffer = ctypes.create_string_buffer(size.value)
        self._check(dll.ailiaLLMGetResponseJson(self._instance, buffer, size))
        return json.loads(buffer.value.decode("utf-8"))


    def _message_content(self, prompt):
        """Return the content string passed to the native API for a message.

        For role "tool" a dict content is serialized as JSON.

        Parameters
        ----------
        prompt : dict
            A message dictionary.

        Returns
        -------
        str
            The content string.
        """
        content = prompt["content"]
        if prompt.get("role") == "tool" and not isinstance(content, str):
            return json.dumps(content, ensure_ascii=False)
        return content

    def generate(self, prompts, top_k = 40, top_p = 0.9, temp = 0.4, dist = 1234):
        """Generate text from chat-style prompts.

        This is a unified generator function that automatically detects whether
        the prompts contain media_data and routes to the appropriate internal
        API. It yields text fragments (delta tokens) as they are produced by
        the model.

        Parameters
        ----------
        prompts : list[dict]
            Message dictionaries contain ``"role"`` and ``"content"`` strings.
            Optional ``"media_data"`` is a list of entries with ``"media_type"``
            (``"image"`` or ``"audio"``), ``"file_path"`` or ``"data"``, and
            optional ``"width"``/``"height"``. ``"data"`` is a bytes-like
            object (bytes, bytearray or memoryview) that is copied for the
            call and takes precedence over ``"file_path"``. With width and
            height 0 it holds encoded file bytes (e.g. JPG/PNG); with both set
            it holds raw RGB pixels of exactly ``width * height * 3`` bytes.
            Audio data contains an encoded WAV/MP3/FLAC file, not raw PCM.
            Tool results use role ``"tool"`` and a string ``"content"``
            (see :meth:`set_tools`).
        top_k : int, optional, default=40
            Top-k sampling parameter. Limits the token candidates
            to the top-k most probable tokens.
        top_p : float, optional, default=0.9
            Top-p (nucleus) sampling parameter. Limits the token
            candidates to those within the cumulative probability p.
        temp : float, optional, default=0.4
            Sampling temperature. Higher values produce more random output.
        dist : int, optional, default=1234
            Random seed for reproducible generation.

        Yields
        ------
        str
            Delta text fragments as they are generated by the model.
            Concatenating all yielded strings produces the full response.

        Raises
        ------
        AiliaLLMError
            If prompt setting or generation fails.
        RuntimeError
            If media_data is provided but multimodal projector is not loaded.

        Notes
        -----
        If the context window becomes full during generation,
        the generator stops early. Use :meth:`context_full` to check
        whether the context was exhausted.

        For multimodal generation with media_data, you must first call
        :meth:`open_multimodal_projector` to load the projector file.

        The yielded text is for streaming previews. While tools are configured,
        this legacy method fails with INVALID_STATE. Use generate_json() and
        get_response_json(), and keep structured assistant messages in history.

        Examples
        --------
        Text-only generation:

        >>> import ailia_llm
        >>> llm = ailia_llm.AiliaLLM()
        >>> llm.open("model.gguf")
        >>> messages = [
        ...     {"role": "system", "content": "You are a helpful assistant."},
        ...     {"role": "user", "content": "What is Python?"}
        ... ]
        >>> for delta in llm.generate(messages):
        ...     print(delta, end="", flush=True)

        Multimodal generation with images:

        >>> import ailia_llm
        >>> llm = ailia_llm.AiliaLLM()
        >>> llm.open("model.gguf")
        >>> llm.open_multimodal_projector("mmproj-model.gguf")
        >>> messages = [
        ...     {"role": "user", "content": "Describe this image: <__media__>",
        ...      "media_data": [{"media_type": "image", "file_path": "photo.jpg"}]}
        ... ]
        >>> for delta in llm.generate(messages):
        ...     print(delta, end="", flush=True)

        Tool use (function calling) with Gemma 4:

        >>> llm.set_tools([{"type": "function", "function": {
        ...     "name": "get_weather", "description": "Get the current weather.",
        ...     "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
        ...                    "required": ["city"]}}}])
        >>> messages = [{"role": "user", "content": "What is the weather in Tokyo?"}]
        >>> list(llm.generate_json(messages))
        >>> response = llm.get_response_json()
        >>> messages.append(response)
        >>> for call in response.get("tool_calls", []):
        ...     messages.append({"role": "tool", "tool_call_id": call["id"], "content": "Sunny, 25C"})
        >>> for delta in llm.generate_json(messages):
        ...     print(delta, end="", flush=True)
        """
        has_media = self._has_media_data(prompts)

        # If media_data exists, check that the multimodal projector is loaded
        if has_media:
            if not self._multimodal_projector_opened:
                raise RuntimeError(
                    "media_data was provided but multimodal projector is not loaded. "
                    "Call open_multimodal_projector() first to enable multimodal generation."
                )
            # Use multimodal path
            yield from self._generate_multimodal_internal(prompts, top_k, top_p, temp, dist)
        else:
            # Use text-only path
            yield from self._generate_text_internal(prompts, top_k, top_p, temp, dist)

    def _generate_text_internal(self, prompts, top_k, top_p, temp, dist, structured=False):
        """Internal text-only generation implementation.

        Parameters
        ----------
        prompts : list[dict]
            A list of message dictionaries with role and content.
        top_k : int
            Top-k sampling parameter.
        top_p : float
            Top-p sampling parameter.
        temp : float
            Sampling temperature.
        dist : int
            Random seed.

        Yields
        ------
        str
            Delta text fragments.
        """
        if not structured:
            messages = (AILIALLMChatMessage * len(prompts))()
            for i in range(len(prompts)):
                messages[i].role = self._string_to_c_char_p(prompts[i]["role"])
                messages[i].content = self._string_to_c_char_p(self._message_content(prompts[i]))

        status = dll.ailiaLLMSetSamplingParams(self._instance, top_k, top_p, temp, dist)
        self._check(status)

        self._context_full = False
        if structured:
            status = dll.ailiaLLMSetPromptJson(self._instance, self._string_to_c_char_p(json.dumps(prompts, ensure_ascii=False)))
        else:
            status = dll.ailiaLLMSetPrompt(self._instance, messages, ctypes.c_uint32(len(prompts)))
        if status == AILIA_LLM_STATUS_CONTEXT_FULL:
            self._context_full = True
            return
        self._check(status)

        buf = numpy.zeros((0), dtype=numpy.uint8, order='C')
        before_text = ""

        while True:
            done = ctypes.c_uint(0)
            status = dll.ailiaLLMGenerate(self._instance, ctypes.byref(done))

            if status == AILIA_LLM_STATUS_CONTEXT_FULL:
                self._context_full = True
                break

            if done.value == 1:
                break

            self._check(status)

            count = ctypes.c_uint(0)
            self._check(dll.ailiaLLMGetDeltaTextSize(self._instance, ctypes.byref(count)))

            new_buf = numpy.zeros((count.value), dtype=numpy.uint8, order='C')

            self._check(dll.ailiaLLMGetDeltaText(self._instance, new_buf, count))

            buf = numpy.concatenate([buf[:-1], new_buf])

            text = bytes(buf[:- 1]).decode("utf-8", errors="ignore")
            delta_text = text[len(before_text):]

            yield delta_text
            before_text = text

    @staticmethod
    def _media_buffer(data):
        """Copy bytes-like media data into a native buffer.

        Parameters
        ----------
        data : bytes-like or None
            Encoded file bytes or raw RGB pixels, e.g. bytes, bytearray,
            memoryview or a C-contiguous uint8 numpy array.

        Returns
        -------
        ctypes.Array or None
            A ``c_ubyte`` array holding a copy of ``data``, or None when
            ``data`` is None or empty (the native API then uses ``file_path``).

        Raises
        ------
        TypeError
            If ``data`` does not support the buffer protocol.
        ValueError
            If ``data`` does not fit in the native 32-bit ``data_size``.
        """
        if data is None:
            return None
        try:
            view = memoryview(data)
        except TypeError:
            raise TypeError("media 'data' must be a bytes-like object "
                            "(bytes, bytearray or memoryview)") from None
        if view.nbytes == 0:
            return None
        if view.nbytes > 0xffffffff:
            raise ValueError("media 'data' must be smaller than 4 GiB")
        if not view.c_contiguous:
            view = memoryview(view.tobytes())
        return (ctypes.c_ubyte * view.nbytes).from_buffer_copy(view)

    def _generate_multimodal_internal(self, prompts, top_k, top_p, temp, dist):
        """Internal multimodal generation implementation.

        Parameters
        ----------
        prompts : list[dict]
            A list of message dictionaries with role, content, and optional media_data.
        top_k : int
            Top-k sampling parameter.
        top_p : float
            Top-p sampling parameter.
        temp : float
            Sampling temperature.
        dist : int
            Random seed.

        Yields
        ------
        str
            Delta text fragments.
        """
        messages = (AILIALLMMultimodalChatMessage * len(prompts))()

        # Keep references to prevent garbage collection
        media_data_arrays = []

        for i in range(len(prompts)):
            messages[i].role = self._string_to_c_char_p(prompts[i]["role"])
            messages[i].content = self._string_to_c_char_p(self._message_content(prompts[i]))

            if "media_data" in prompts[i] and prompts[i]["media_data"]:
                media_list = prompts[i]["media_data"]
                media_count = len(media_list)

                media_array = (AILIALLMMediaData * media_count)()
                media_data_arrays.append(media_array)  # Keep reference

                for j, media in enumerate(media_list):
                    media_array[j].media_type = self._string_to_c_char_p(media.get("media_type", "image"))
                    if media.get("file_path") is not None:
                        media_array[j].file_path = self._string_to_c_char_p(media["file_path"])
                    buffer = self._media_buffer(media.get("data"))
                    if buffer is not None:
                        # The native API reads the buffer during SetMultimodalPrompt;
                        # keep the copy referenced until generation finishes.
                        media_data_arrays.append(buffer)
                        media_array[j].data = ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte))
                        media_array[j].data_size = len(buffer)
                    media_array[j].width = media.get("width", 0)
                    media_array[j].height = media.get("height", 0)

                messages[i].media_data = ctypes.cast(media_array, ctypes.POINTER(AILIALLMMediaData))
                messages[i].media_count = media_count
            else:
                messages[i].media_data = None
                messages[i].media_count = 0

        status = dll.ailiaLLMSetSamplingParams(self._instance, top_k, top_p, temp, dist)
        self._check(status)

        self._context_full = False
        status = dll.ailiaLLMSetMultimodalPrompt(self._instance, messages, ctypes.c_uint32(len(prompts)))
        if status == AILIA_LLM_STATUS_CONTEXT_FULL:
            self._context_full = True
            return
        self._check(status)

        buf = numpy.zeros((0), dtype=numpy.uint8, order='C')
        before_text = ""

        while True:
            done = ctypes.c_uint(0)
            status = dll.ailiaLLMGenerate(self._instance, ctypes.byref(done))

            if status == AILIA_LLM_STATUS_CONTEXT_FULL:
                self._context_full = True
                break

            if done.value == 1:
                break

            self._check(status)

            count = ctypes.c_uint(0)
            self._check(dll.ailiaLLMGetDeltaTextSize(self._instance, ctypes.byref(count)))

            new_buf = numpy.zeros((count.value), dtype=numpy.uint8, order='C')

            self._check(dll.ailiaLLMGetDeltaText(self._instance, new_buf, count))

            buf = numpy.concatenate([buf[:-1], new_buf])

            text = bytes(buf[:- 1]).decode("utf-8", errors="ignore")
            delta_text = text[len(before_text):]

            yield delta_text
            before_text = text

    def context_full(self):
        """Check whether the context window is full.

        Returns
        -------
        bool
            True if the context window was exhausted during the last
            :meth:`generate` or :meth:`generate_multimodal` call.

        Examples
        --------
        >>> for delta in llm.generate(messages):
        ...     print(delta, end="")
        >>> if llm.context_full():
        ...     print("Warning: context window was full.")
        """
        return self._context_full

    def token_count(self, text):
        """Count the number of tokens in the given text.

        Parameters
        ----------
        text : str
            Input text to tokenize and count.

        Returns
        -------
        int
            Number of tokens in the text.

        Raises
        ------
        AiliaLLMError
            If the token counting operation fails.

        Examples
        --------
        >>> import ailia_llm
        >>> llm = ailia_llm.AiliaLLM()
        >>> llm.open("model.gguf")
        >>> llm.token_count("Hello, world!")
        4
        """
        count = ctypes.c_uint(0)
        text = self._string_to_c_char_p(text)
        self._check(dll.ailiaLLMGetTokenCount(self._instance, ctypes.byref(count), text))
        return count.value

    def prompt_token_count(self):
        """Get the token count of the most recently set prompt.

        Returns
        -------
        int
            Number of tokens in the prompt that was last passed to
            :meth:`generate` or :meth:`generate_multimodal`.

        Raises
        ------
        AiliaLLMError
            If the token count retrieval fails.

        Examples
        --------
        >>> for delta in llm.generate(messages):
        ...     print(delta, end="")
        >>> llm.prompt_token_count()
        42
        """
        count = ctypes.c_uint(0)
        self._check(dll.ailiaLLMGetPromptTokenCount(self._instance, ctypes.byref(count)))
        return count.value

    def generated_token_count(self):
        """Get the token count of the most recently generated output.

        Returns
        -------
        int
            Number of tokens generated in the last
            :meth:`generate` or :meth:`generate_multimodal` call.

        Raises
        ------
        AiliaLLMError
            If the token count retrieval fails.

        Examples
        --------
        >>> for delta in llm.generate(messages):
        ...     print(delta, end="")
        >>> llm.generated_token_count()
        128
        """
        count = ctypes.c_uint(0)
        self._check(dll.ailiaLLMGetGeneratedTokenCount(self._instance, ctypes.byref(count)))
        return count.value

    def close(self):
        """Release the native LLM instance.

        Explicit cleanup is only required when using QNN to ensure release
        on the same thread that created the instance. Call this method on that
        thread, whether it is the main thread or a worker thread.
        For other backends, explicit cleanup is optional; resources are also
        released automatically by ``__del__``.

        Repeated calls are safe; the instance cannot be used after closing.
        """
        if self._instance:
            dll.ailiaLLMDestroy(cast(self._instance, c_void_p))
            self._instance = None
            self._multimodal_projector_opened = False

    def __del__(self):
        self.close()
