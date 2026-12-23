"""Opt THIS process out of Windows efficiency throttling (EcoQoS). Changes no system setting; no-op elsewhere."""
import ctypes, sys
def on():
    if sys.platform != "win32": return False
    class S(ctypes.Structure): _fields_ = [("v", ctypes.c_ulong), ("c", ctypes.c_ulong), ("s", ctypes.c_ulong)]
    k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p; k.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    s = S(1, 1, 0); return bool(k.SetProcessInformation(k.GetCurrentProcess(), 4, ctypes.byref(s), ctypes.sizeof(s)))
