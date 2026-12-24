"""Common evidence format for one-host rehearsal measurements."""

import json
import os
from math import ceil
from pathlib import Path
from statistics import median
from time import get_clock_info, perf_counter_ns, process_time_ns


def clock_info():
    info = get_clock_info("perf_counter")
    return dict(name="time.perf_counter_ns", implementation=info.implementation,
                resolution_ns=info.resolution * 1e9, monotonic=info.monotonic,
                adjustable=info.adjustable, scope="same PC across processes")


def distribution(values):
    samples = sorted(v for v in values if v is not None)
    n = len(samples)
    return dict(n=n, median=median(samples) if n else None,
                p95=samples[ceil(.95 * n) - 1] if n else None,
                max=samples[-1] if n else None)


def process_sample():
    try:
        import psutil
    except ImportError:
        if os.name == "nt":
            rss = windows_rss()
        elif Path("/proc/self/statm").is_file():
            rss = int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
        else:
            rss = None
    else:
        rss = psutil.Process().memory_info().rss
    return dict(ns=perf_counter_ns(), cpu_ns=process_time_ns(), rss_bytes=rss)


def windows_rss():
    from ctypes import Structure, WinDLL, POINTER, byref, c_size_t, sizeof
    from ctypes.wintypes import BOOL, DWORD, HANDLE

    class Counters(Structure):
        _fields_ = [("cb", DWORD), ("page_faults", DWORD),
                    ("peak_working_set", c_size_t), ("working_set", c_size_t),
                    ("peak_paged_pool", c_size_t), ("paged_pool", c_size_t),
                    ("peak_nonpaged_pool", c_size_t), ("nonpaged_pool", c_size_t),
                    ("pagefile", c_size_t), ("peak_pagefile", c_size_t)]

    kernel = WinDLL("kernel32")
    kernel.GetCurrentProcess.restype = HANDLE
    query = WinDLL("psapi").GetProcessMemoryInfo
    query.argtypes = HANDLE, POINTER(Counters), DWORD
    query.restype = BOOL
    counters = Counters()
    counters.cb = sizeof(counters)
    if query(kernel.GetCurrentProcess(), byref(counters), counters.cb):
        return counters.working_set
    return None


def write_json(path, data):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
