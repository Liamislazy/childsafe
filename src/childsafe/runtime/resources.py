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


def processor_speed():
    """Speed of a busy processor core as a percentage of its rated speed, or None where Windows does not tell.
    Healthy laptops run well above 100 under load. A weak charger or a quiet fan mode makes the firmware hold the
    processor far below it, which slows every frame (seen on the demo laptop on 23/12/2026: 64%)."""
    if sys.platform != 'win32':
        return None
    import ctypes
    import time
    from ctypes import wintypes

    class Value(ctypes.Structure):
        _fields_ = [('status', wintypes.DWORD), ('number', ctypes.c_double)]
    pdh, kernel = ctypes.WinDLL('pdh'), ctypes.WinDLL('kernel32')
    kernel.GetCurrentThread.restype = ctypes.c_void_p
    kernel.SetThreadAffinityMask.argtypes, kernel.SetThreadAffinityMask.restype = [ctypes.c_void_p, ctypes.c_size_t], ctypes.c_size_t
    query, counter, value = ctypes.c_void_p(), ctypes.c_void_p(), Value()
    if pdh.PdhOpenQueryW(None, None, ctypes.byref(query)):
        return None
    before = kernel.SetThreadAffinityMask(kernel.GetCurrentThread(), 1)      # keep core 0 busy and look at core 0
    try:
        if pdh.PdhAddEnglishCounterW(query, r'\Processor Information(0,0)\% Processor Performance', None, ctypes.byref(counter)):
            return None
        for _ in range(2):
            pdh.PdhCollectQueryData(query)
            end = time.perf_counter() + .3
            while time.perf_counter() < end:
                pass
        pdh.PdhCollectQueryData(query)
        if pdh.PdhGetFormattedCounterValue(counter, 0x200, None, ctypes.byref(value)):
            return None
        return value.number
    finally:
        if before:
            kernel.SetThreadAffinityMask(kernel.GetCurrentThread(), before)
        pdh.PdhCloseQuery(query)
