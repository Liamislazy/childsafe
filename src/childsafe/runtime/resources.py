"""Process peak memory (not per-model or per-camera), and Windows speed settings for this process."""
import sys


def peak_memory_bytes():
    try:
        if sys.platform == 'win32':
            import ctypes
            from ctypes import wintypes
            class Counters(ctypes.Structure):
                _fields_=[('cb',wintypes.DWORD),('faults',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in
                           ('peak_working_set','working_set','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
            kernel=ctypes.WinDLL('kernel32'); kernel.GetCurrentProcess.restype=wintypes.HANDLE
            psapi=ctypes.WinDLL('psapi'); psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
            counters=Counters(); counters.cb=ctypes.sizeof(counters)
            if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
                return None
            return counters.peak_working_set
        import resource
        value=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform=='darwin' else value*1024)
    except (AttributeError,ImportError,OSError):
        return None


def prefer_speed():
    """Ask Windows not to slow this process down in the background. True when both settings took effect.

    The demo runs without a window, so Windows 11 saves power on it. Measured on the project laptop with
    other programs open (22/12/2026, i5-13420H): middle processing time 301 ms, 190 ms with these settings.
    Results older than runtime.stale_frame_s (0.25 s) are thrown away, so this decides if objects are seen.
    """
    if sys.platform != 'win32':
        return False
    try:
        import ctypes
        from ctypes import wintypes
        class Throttling(ctypes.Structure):
            _fields_ = [('version', wintypes.ULONG), ('control', wintypes.ULONG), ('state', wintypes.ULONG)]
        kernel = ctypes.WinDLL('kernel32')
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        me, full_speed = kernel.GetCurrentProcess(), Throttling(1, 1, 0)    # control execution speed, off
        priority = kernel.SetPriorityClass(me, 0x8000)                      # above normal; not high: the browser needs time too
        unthrottled = kernel.SetProcessInformation(me, 4, ctypes.byref(full_speed), ctypes.sizeof(full_speed))
        return bool(priority and unthrottled)
    except (AttributeError, ImportError, OSError):
        return False
