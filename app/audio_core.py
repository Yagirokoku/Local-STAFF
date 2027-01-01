"""Optional local x64 audio backend. Set LOCALSTAFF_RUST_AUDIO=0 before launch for reference runs."""
import os

core = None
if os.getenv("LOCALSTAFF_RUST_AUDIO", "1") != "0":
    try:
        from app.native import _staff_audio
        if _staff_audio.ABI == 1:
            core = _staff_audio
    except (ImportError, AttributeError, OSError):
        pass
