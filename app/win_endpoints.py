"""Read Windows capture endpoint IDs. All native pointers stay inside this call."""
import ctypes as c
import hashlib
import os
import secrets

# Only short, process-local aliases reach the UI. Never log or persist device IDs.
_salt = secrets.token_bytes(32)

def _alias(value):
    return hashlib.blake2s(value.encode("utf-8"), key=_salt, digest_size=16).hexdigest()

def _wasapi(sd, inputs):
    # Use the very PortAudio module loaded by sounddevice. The IMMDevice
    # pointer returned by PaWasapi_GetIMMDevice belongs to PortAudio.
    path = sd._libname
    if not os.path.isabs(path):
        return {}
    lib = c.CDLL(path)
    get = lib.PaWasapi_GetIMMDevice
    ptr = c.c_void_p
    get.argtypes = [c.c_int, c.POINTER(ptr)]
    get.restype = c.c_int
    ole = c.WinDLL("ole32")
    ole.CoTaskMemFree.argtypes = [ptr]
    ole.CoTaskMemFree.restype = None
    get_id = c.WINFUNCTYPE(c.c_long, ptr, c.POINTER(ptr))
    result = {}
    hr = ole.CoInitializeEx(None, 0)
    if hr not in (0, 1, -2147417850):  # RPC_E_CHANGED_MODE means COM is already active
        return result
    try:
        for i in inputs:
            device = ptr()
            if get(i, c.byref(device)) != 0 or not device.value:
                continue
            vtable = c.cast(device, c.POINTER(c.POINTER(ptr)))[0]
            # IUnknown, Activate, OpenPropertyStore, IMMDevice::GetId.
            value = ptr()
            if get_id(vtable[5])(device, c.byref(value)) == 0 and value.value:
                try:
                    result[i] = _alias(c.wstring_at(value))
                finally:
                    ole.CoTaskMemFree(value)
    finally:
        if hr in (0, 1):
            ole.CoUninitialize()
    return result

class _Caps(c.Structure):
    _fields_ = [("mid", c.c_ushort), ("pid", c.c_ushort), ("version", c.c_uint),
                ("name", c.c_wchar * 32), ("formats", c.c_uint),
                ("channels", c.c_ushort), ("reserved", c.c_ushort)]

def _mme(devices, inputs):
    # PortAudio enumerates WAVE_MAPPER, then waveIn device IDs. Reject
    # incomplete/stale tables rather than shifting all the following IDs.
    mm = c.WinDLL("winmm")
    count = mm.waveInGetNumDevs()
    if not count or len(inputs) != count + 1:
        return {}
    msg = mm.waveInMessage
    msg.argtypes = [c.c_size_t, c.c_uint, c.c_void_p, c.c_size_t]
    mm.waveInGetDevCapsW.argtypes = [c.c_size_t, c.POINTER(_Caps), c.c_uint]
    result = {}
    for wave, idx in enumerate(inputs[1:]):
        caps = _Caps()
        if mm.waveInGetDevCapsW(wave, c.byref(caps), c.sizeof(caps)) or (
                caps.name != devices[idx]["name"]):
            return {}
        size = c.c_uint()
        if msg(wave, 0x812, c.byref(size), 0) or not 2 <= size.value <= 65536:
            continue
        buf = c.create_unicode_buffer(size.value // 2 + 1)
        if not msg(wave, 0x811, buf, size.value) and buf.value:
            result[idx] = _alias(buf.value)
    return result

def read(sd, devices, hosts):
    if os.name != "nt" or not getattr(sd, "_libname", None):
        return {}
    result = {}
    for name in ("Windows WASAPI", "MME"):
        inputs = [i for i, d in enumerate(devices)
                  if d.get("max_input_channels") and hosts.get(d.get("hostapi")) == name]
        if not inputs:
            continue
        try:
            result.update(_mme(devices, inputs) if name == "MME" else _wasapi(sd, inputs))
        except (OSError, AttributeError, TypeError, ValueError, c.ArgumentError):
            continue
    return result
