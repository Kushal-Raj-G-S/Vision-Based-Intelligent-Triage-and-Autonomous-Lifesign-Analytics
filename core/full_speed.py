"""Keep the measuring process at full speed on Windows.

Windows 11 can move background programs into "efficiency mode" (EcoQoS). On this laptop in the Silent power plan a background Python job ran
~11x slower until it opted out (2026-12-23). A minimised app window did NOT show the slowdown when tested (58 frames/s either way), so this is
a precaution, not a proven fix for the 3 frames/s seen at the expo. Exempts THIS process only; changes no system setting.
VITAL_FULL_SPEED=0 turns it off."""
import ctypes
import os
import sys


def keep_full_speed() -> bool:
    if sys.platform != "win32" or os.getenv("VITAL_FULL_SPEED", "1") == "0":
        return False
    try:
        class State(ctypes.Structure):
            _fields_ = [("Version", ctypes.c_ulong), ("ControlMask", ctypes.c_ulong), ("StateMask", ctypes.c_ulong)]
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
        s = State(1, 1, 0)                                  # control EXECUTION_SPEED, state 0 = never throttle
        return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))
    except Exception:                                       # noqa: BLE001  only ever a speed-up; never stop the app
        return False
