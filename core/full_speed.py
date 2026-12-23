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


def no_click_freeze() -> bool:
    """Clicking inside a Windows console selects text, which pauses the program at its next print: the whole API hung this way
    (2026-12-23, window title "Select VITAL backend"). Turn that click-to-select off for this window only."""
    if sys.platform != "win32":
        return False
    try:
        k = ctypes.WinDLL("kernel32")
        k.CreateFileW.restype = ctypes.c_void_p
        k.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p, ctypes.c_ulong, ctypes.c_ulong, ctypes.c_void_p]
        k.GetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong)]
        k.SetConsoleMode.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        h = k.CreateFileW("CONIN$", 0xC0000000, 3, None, 3, 0, None)
        mode = ctypes.c_ulong()
        ok = bool(k.GetConsoleMode(h, ctypes.byref(mode))) and bool(k.SetConsoleMode(h, (mode.value & ~0x40) | 0x80))
        k.CloseHandle(h)
        return ok
    except Exception:                                       # noqa: BLE001  no console (service, container): nothing to protect
        return False
