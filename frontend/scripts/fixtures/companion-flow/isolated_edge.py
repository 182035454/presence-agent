"""Launch this fixture's headless Edge only on a verified private Windows station."""

import ctypes as c
from ctypes import wintypes as w
import os
from pathlib import Path
import subprocess
import sys
from uuid import uuid4


class StartupInfo(c.Structure):
    _fields_ = [
        ("cb", w.DWORD), ("lpReserved", w.LPWSTR), ("lpDesktop", w.LPWSTR),
        ("lpTitle", w.LPWSTR), ("dwX", w.DWORD), ("dwY", w.DWORD),
        ("dwXSize", w.DWORD), ("dwYSize", w.DWORD), ("dwXCountChars", w.DWORD),
        ("dwYCountChars", w.DWORD), ("dwFillAttribute", w.DWORD), ("dwFlags", w.DWORD),
        ("wShowWindow", w.WORD), ("cbReserved2", w.WORD), ("lpReserved2", c.c_void_p),
        ("hStdInput", w.HANDLE), ("hStdOutput", w.HANDLE), ("hStdError", w.HANDLE),
    ]


class ProcessInfo(c.Structure):
    _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]


class BasicJobLimits(c.Structure):
    _fields_ = [("process_time", c.c_int64), ("job_time", c.c_int64), ("flags", w.DWORD),
                ("min_working_set", c.c_size_t), ("max_working_set", c.c_size_t),
                ("active_count", w.DWORD), ("affinity", c.c_size_t), ("priority", w.DWORD), ("schedule", w.DWORD)]


class ExtendedJobLimits(c.Structure):
    _fields_ = [("basic", BasicJobLimits), ("io_counters", c.c_uint64 * 6), ("memory_limits_and_peaks", c.c_size_t * 4)]


def api(dll, name, result_type, *args):
    func = getattr(dll, name)
    func.restype, func.argtypes = result_type, args

    def checked(*values):
        result = func(*values)
        if not result:
            raise c.WinError(c.get_last_error(), name)
        return result

    return checked


def launch(port, scratch, window_size, *, software_webgl=False):
    user = c.WinDLL("user32", use_last_error=True)
    kernel = c.WinDLL("kernel32", use_last_error=True)
    station_name = "PresenceFlow_" + uuid4().hex
    station = api(user, "CreateWindowStationW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD, c.c_void_p)(
        station_name, 0, 0xF037F, None)
    api(user, "SetProcessWindowStation", w.BOOL, w.HANDLE)(station)
    desktop = api(user, "CreateDesktopW", w.HANDLE, w.LPCWSTR, w.LPCWSTR, c.c_void_p, w.DWORD, w.DWORD, c.c_void_p)(
        "Fixture", None, None, 0, 0xF01FF, None)
    api(user, "SetThreadDesktop", w.BOOL, w.HANDLE)(desktop)

    # Verify the assigned objects, not just the names requested at creation.
    current_station = api(user, "GetProcessWindowStation", w.HANDLE)()
    tid = api(kernel, "GetCurrentThreadId", w.DWORD)()
    thread_desktop = api(user, "GetThreadDesktop", w.HANDLE, w.DWORD)
    current_desktop = thread_desktop(tid)
    get_info = api(user, "GetUserObjectInformationW", w.BOOL, w.HANDLE, c.c_int, c.c_void_p, w.DWORD, c.POINTER(w.DWORD))
    needed, name = w.DWORD(), c.create_unicode_buffer(256)
    for handle, expected in ((current_station, station_name), (current_desktop, "Fixture")):
        get_info(handle, 2, name, c.sizeof(name), c.byref(needed))  # UOI_NAME
        if name.value != expected:
            raise RuntimeError(f"Expected {expected}, found {name.value}")
    flags = (w.DWORD * 3)()  # USEROBJECTFLAGS: inherit, reserved, dwFlags
    get_info(current_station, 1, flags, c.sizeof(flags), c.byref(needed))
    if flags[2] & 1:  # WSF_VISIBLE
        raise RuntimeError("Window station is interactive")
    print(f"Verified {station_name}\\Fixture WSF_VISIBLE=0", flush=True)

    for key in ("ProgramFiles(x86)", "ProgramFiles"):
        if key in os.environ:
            edge = Path(os.environ[key]) / "Microsoft/Edge/Application/msedge.exe"
            if edge.is_file():
                break
    else:
        raise FileNotFoundError("Windows companion integration requires Microsoft Edge under Program Files")
    authority = f"127.0.0.1:{port}"
    args = [
        str(edge), "--headless=new", f"--window-size={window_size}", "--force-device-scale-factor=1",
        *(["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--enable-webgl"]
          if software_webgl else ["--disable-webgl", "--disable-gpu"]),
        "--mute-audio", "--no-first-run", "--no-default-browser-check",
        "--disable-sync", "--disable-background-networking", "--disable-component-update",
        "--disable-quic", "--disable-breakpad", "--disable-crash-reporter", "--do-not-de-elevate",
        f"--user-data-dir={scratch / 'profile'}", f"--proxy-server=http://{authority}",
        f"--proxy-bypass-list=<-loopback>;{authority}", "--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1",
        f"http://{authority}/",
    ]
    # Put the suspended browser in our job before it can start any child process.
    # The parent owns stdin. EOF (including parent exit) releases just this process tree.
    job = api(kernel, "CreateJobObjectW", w.HANDLE, c.c_void_p, w.LPCWSTR)(None, None)
    limits = ExtendedJobLimits()
    limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE, also covers abrupt helper exit.
    api(kernel, "SetInformationJobObject", w.BOOL, w.HANDLE, c.c_int, c.c_void_p, w.DWORD)(
        job, 9, c.byref(limits), c.sizeof(limits))
    info, process = StartupInfo(), ProcessInfo()
    info.cb, info.lpDesktop = c.sizeof(info), station_name + "\\Fixture"
    create = api(kernel, "CreateProcessW", w.BOOL, w.LPCWSTR, w.LPWSTR, c.c_void_p, c.c_void_p,
                 w.BOOL, w.DWORD, c.c_void_p, w.LPCWSTR, c.POINTER(StartupInfo), c.POINTER(ProcessInfo))
    create(str(edge), c.create_unicode_buffer(subprocess.list2cmdline(args)), None, None, False,
           0x08000004, None, str(scratch), c.byref(info), c.byref(process))  # NO_WINDOW | SUSPENDED
    try:
        api(kernel, "AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)(job, process.process)
        previous = api(kernel, "ResumeThread", w.DWORD, w.HANDLE)(process.thread)
        if previous != 1:
            raise RuntimeError(f"Unexpected suspend count {previous}")
        sys.stdin.buffer.read()
        # A thread on a different window station cannot be queried this way.
        get_info(thread_desktop(process.tid), 2, name, c.sizeof(name), c.byref(needed))
        if name.value != "Fixture":
            raise RuntimeError(f"Edge thread used an unexpected desktop: {name.value}")
        print(f"Edge thread {process.tid} verified on {station_name}\\{name.value}", flush=True)
    finally:
        api(kernel, "TerminateJobObject", w.BOOL, w.HANDLE, w.UINT)(job, 0)
        # Also handles an assignment failure before the browser ran.
        kernel.TerminateProcess(w.HANDLE(process.process), 0)
        kernel.WaitForSingleObject(w.HANDLE(process.process), 5000)


if __name__ == "__main__":
    if len(sys.argv) not in (4, 5) or (len(sys.argv) == 5 and sys.argv[4] != "--software-webgl"):
        raise SystemExit("Usage: isolated_edge.py PORT SCRATCH WIDTH,HEIGHT [--software-webgl]")
    launch(int(sys.argv[1]), Path(sys.argv[2]).resolve(strict=True), sys.argv[3], software_webgl=len(sys.argv) == 5)
