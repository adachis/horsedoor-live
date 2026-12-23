"""Local overload diagnostics for live sessions and the standalone load probe."""

from __future__ import annotations

import ctypes
import json
import logging
import math
import ntpath
import os
import re
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field, fields, replace
from datetime import datetime
from pathlib import Path
from typing import Callable

logger = logging.getLogger(__name__)

CPU_START_PCT = 90
CPU_CLEAR_PCT = 80
MEMORY_FREE_GB = 1.5
VRAM_USED_RATIO = 0.97
GPU_THROTTLE_MASK = 0x8 | 0x20 | 0x40
STREAM_SKIP_PCT = 5
STREAM_CONGESTION = 0.5
CAPTION_LAG_SECONDS = 3
CAPTION_SLOW_LAG_SECONDS = 1
CAPTION_SLOW_RTF = 1
IMMEDIATE_MULTIPLIER = 3
HOLD_SECONDS = 10
CLEAR_SECONDS = 20
SAMPLE_SECONDS = 5
EPISODE_SAMPLE_SECONDS = 2
HISTORY_SECONDS = 60
CLOSE_TIMEOUT_SECONDS = 3.0
MAX_FAILURES = 5
MAX_FILES = 20
MAX_TOTAL_BYTES = 50 << 20
MAX_FILE_BYTES = 10 << 20
EVENT_RESERVE_BYTES = 64 << 10

_MIB = 1 << 20
_GIB = 1 << 30
_PROCESS_LIMITS = {"top_cpu": 8, "top_gpu": 8, "top_disk": 8, "top_vram": 6}
_LOG_NAME = re.compile(r"load-\d{8}-\d{6}(?:-\d+)?\.jsonl\Z")
_GPU_INSTANCE = re.compile(
    r"pid_(\d+)_(luid_0x[\da-f]+_0x[\da-f]+_phys_\d+)(?:_eng_(\d+)_engtype_(.+))?",
    re.IGNORECASE,
)
_GPU_ENGINES = {
    "3D", "Compute", "Copy", "VideoDecode", "VideoEncode", "VideoProcessing",
    "VideoCodec", "VR", "Overlay", "Security", "HighPriority3D", "HighPriorityCompute",
    "Timer", "OpticalFlow", "Other",
}

# Windows runs drivers, disk work, and memory compression in processes with no .exe suffix.
_WINDOWS_PROCESSES = {"system", "secure system", "registry", "memory compression", "vmmem"}

FrameCounts = tuple[int | None, int | None]


@dataclass(frozen=True)
class ObsLoadStats:
    render: FrameCounts = (None, None)
    encode: FrameCounts = (None, None)
    stream: FrameCounts = (None, None)
    congestion: float | None = None
    reconnecting: bool = False
    duration_ms: int | None = None


@dataclass(frozen=True)
class LoadSample:
    cpu: float | None = None
    ram_free_gb: float | None = None
    commit_free_gb: float | None = None
    dpc_pct: float | None = None
    clock_pct: float | None = None
    disk_queue: float | None = None
    disk_busy_pct: float | None = None
    gpu: float | None = None
    vram_used_gb: float | None = None
    vram_total_gb: float | None = None
    gpu_temp_c: float | None = None
    gpu_encoder_pct: float | None = None
    throttle_reasons: int | None = None
    top_cpu: dict[str, float] = field(default_factory=dict)
    top_gpu: dict[str, dict[str, float]] = field(default_factory=dict)
    top_disk: dict[str, float] = field(default_factory=dict)
    top_vram: dict[str, float] = field(default_factory=dict)
    gpu_engines: dict[str, float] = field(default_factory=dict)
    render_skip_pct: float | None = None
    encode_skip_pct: float | None = None
    stream_drop_frames: tuple[int, int] | None = None
    congestion: float | None = None
    reconnecting: bool = False
    audio_waiting_s: float = 0.0
    last_rtf: float = 0.0


def _exe_name(value: str) -> str:
    name = ntpath.basename(value)
    if name.lower() in _WINDOWS_PROCESSES:
        return name
    if not name.lower().endswith(".exe") or re.search(r'[:<>"/\\|?*\x00-\x1f]', name):
        return ""
    return name


def _engine_name(value: str) -> str:
    # WDDM providers may report engine names such as Video Decode 1 or VideoDecode.
    unnumbered = re.sub(r"[ _]+\d+$", "", value)
    base = unnumbered.replace(" ", "").replace("_", "")
    return base if base in _GPU_ENGINES else "Other"


def _top(values: dict, limit: int) -> dict:
    return dict(sorted(
        values.items(),
        key=lambda pair: sum(pair[1].values()) if isinstance(pair[1], dict) else pair[1],
        reverse=True,
    )[:limit])


def _sample_data(sample: LoadSample) -> dict:
    data = {item.name: getattr(sample, item.name) for item in fields(sample)}
    for key, limit in _PROCESS_LIMITS.items():
        clean = {}
        for raw_name, value in data[key].items():
            name = _exe_name(raw_name)
            if not name:
                continue
            if key == "top_gpu":
                engines = clean.setdefault(name, Counter())
                for engine, usage in value.items():
                    engines[_engine_name(engine)] += usage
            else:
                clean[name] = clean.get(name, 0) + value
        data[key] = _top(clean, limit)
    engines = Counter()
    for engine, usage in sample.gpu_engines.items():
        engines[_engine_name(engine)] += usage
    data["gpu_engines"] = dict(engines)
    return data


def frame_delta(previous: FrameCounts, current: FrameCounts) -> tuple[int, int] | None:
    old_skipped, old_total = previous
    skipped, total = current
    if old_skipped is None or old_total is None or skipped is None or total is None:
        return None
    missed, frames = skipped - old_skipped, total - old_total
    return (missed, frames) if frames > 0 and 0 <= missed <= frames else None


def _percent(counts: tuple[int, int] | None) -> float | None:
    return 100 * counts[0] / counts[1] if counts else None


class OverloadDetector:
    """Track sustained conditions using caller-supplied monotonic timestamps."""

    def __init__(self) -> None:
        self.active = False
        self._since: dict[str, float] = {}
        self._clear_since: float | None = None

    def update(self, s: LoadSample, now: float) -> tuple[str | None, set[str]]:
        cpu_threshold = CPU_CLEAR_PCT if "cpu" in self._since else CPU_START_PCT
        caption_threshold = (
            CAPTION_SLOW_LAG_SECONDS if s.last_rtf > CAPTION_SLOW_RTF else CAPTION_LAG_SECONDS
        )
        conditions = {
            "cpu": s.cpu is not None and s.cpu >= cpu_threshold,
            "memory": any(
                value is not None and value < MEMORY_FREE_GB
                for value in (s.ram_free_gb, s.commit_free_gb)
            ),
            "vram": bool(
                s.vram_total_gb and s.vram_used_gb is not None
                and s.vram_used_gb >= s.vram_total_gb * VRAM_USED_RATIO
            ),
            "gpu_throttle": bool((s.throttle_reasons or 0) & GPU_THROTTLE_MASK),
            "stream_render": (s.render_skip_pct or 0) >= STREAM_SKIP_PCT,
            "stream_encode": (s.encode_skip_pct or 0) >= STREAM_SKIP_PCT,
            "stream_network": (s.congestion or 0) >= STREAM_CONGESTION or s.reconnecting,
            "captions": s.audio_waiting_s >= caption_threshold,
        }
        self._since = {
            name: self._since.get(name, now) for name, is_hot in conditions.items() if is_hot
        }
        current = set(self._since)
        if self.active:
            if current:
                self._clear_since = None
            elif self._clear_since is None:
                self._clear_since = now
            elif now - self._clear_since >= CLEAR_SECONDS:
                self.active = False
                self._clear_since = None
                return "episode_end", current
        else:
            severe = (
                max(s.render_skip_pct or 0, s.encode_skip_pct or 0)
                >= STREAM_SKIP_PCT * IMMEDIATE_MULTIPLIER
                or s.audio_waiting_s >= caption_threshold * IMMEDIATE_MULTIPLIER
            )
            if severe or any(now - start >= HOLD_SECONDS for start in self._since.values()):
                self.active = True
                return "episode_start", current
        return None, current


@dataclass(frozen=True)
class _Process:
    name: str
    created: int
    cpu_ticks: int
    io_bytes: int


def _process_rates(previous, current, elapsed, processor_count):
    cpu, disk = Counter(), Counter()
    total = None
    for pid, process in current.items():
        old = previous.get(pid)
        if old is None or process.created != old.created:
            continue
        cpu_pct = (process.cpu_ticks - old.cpu_ticks) * 100 / (10_000_000 * elapsed * processor_count)
        if pid == 0:
            total = min(100, max(0, 100 - cpu_pct))
        elif process.name:
            name = process.name.lower()
            if cpu_pct > 0:
                cpu[name] += min(100, cpu_pct)
            if process.io_bytes > old.io_bytes:
                disk[name] += (process.io_bytes - old.io_bytes) / (_MIB * elapsed)
    return total, _top(cpu, 8), _top(disk, 8)


def _gpu_processes(processes, utilization, dedicated, reused_pids=frozenset()):
    by_exe, physical_engines, vram = {}, Counter(), Counter()
    for instance, value in utilization.items():
        match = _GPU_INSTANCE.fullmatch(instance)
        if match is None or match[4] is None:
            continue
        pid = int(match[1])
        engine = _engine_name(match[4])
        physical_engines[match[2], match[3], engine] += value
        process = processes.get(pid)
        if value >= 0.1 and process and process.name and pid not in reused_pids:
            by_exe.setdefault(process.name.lower(), Counter())[engine] += value
    engines = {}
    for (_, _, engine), utilization_pct in physical_engines.items():
        engines[engine] = min(100, max(engines.get(engine, 0), utilization_pct))
    for instance, value in dedicated.items():
        match = _GPU_INSTANCE.fullmatch(instance)
        process = processes.get(int(match[1])) if match else None
        if process and process.name and value > 0:
            vram[process.name.lower()] += value / _MIB
    return _top(by_exe, 8), engines, _top(vram, 6)


_U32 = ctypes.c_uint32
_U64 = ctypes.c_uint64
_PTR = ctypes.c_void_p
_OUT = ctypes.POINTER
_SYSTEM32 = 0x800
_SYSTEM_PROCESS_INFORMATION = 5
_STATUS_INFO_LENGTH_MISMATCH = 0xC0000004


def _bind(dll, name, restype, *argtypes):
    func = getattr(dll, name)
    func.restype = restype
    func.argtypes = argtypes
    return func


class _MemoryStatus(ctypes.Structure):
    _fields_ = [
        ("length", _U32), ("load", _U32), ("physical_total", _U64),
        ("physical_free", _U64), ("commit_total", _U64), ("commit_free", _U64),
        ("virtual_total", _U64), ("virtual_free", _U64), ("extended_free", _U64),
    ]


class _ProcessInfo64(ctypes.Structure):
    _fields_ = [
        ("next_offset", _U32), ("_threads", ctypes.c_byte * 28),
        ("created", _U64), ("user_ticks", _U64), ("kernel_ticks", _U64),
        ("name_bytes", ctypes.c_uint16), ("_name_capacity", ctypes.c_uint16),
        ("name_ptr", _U64), ("_priority", _U32), ("pid", _U64),
        ("_counters", ctypes.c_byte * 144), ("read_bytes", _U64), ("write_bytes", _U64),
    ]


class _PdhValue(ctypes.Structure):
    # The native union's double member sets its size and alignment.
    _fields_ = [("status", _U32), ("value", ctypes.c_double)]


class _PdhItem(ctypes.Structure):
    _fields_ = [("name", ctypes.c_wchar_p), ("counter", _PdhValue)]


class _Pdh:
    _PATHS = {
        "dpc_pct": r"\Processor(_Total)\% DPC Time",
        "clock_pct": r"\Processor Information(_Total)\% Processor Performance",
        "disk_queue": r"\PhysicalDisk(_Total)\Current Disk Queue Length",
        "disk_idle": r"\PhysicalDisk(_Total)\% Idle Time",
        "utilization": r"\GPU Engine(*)\Utilization Percentage",
        "dedicated": r"\GPU Process Memory(*)\Dedicated Usage",
    }
    _DOUBLE_NO_CAP = 0x00008200
    _MORE_DATA = 0x800007D2

    def __init__(self) -> None:
        dll = ctypes.WinDLL("pdh.dll", winmode=_SYSTEM32)
        open_query = _bind(dll, "PdhOpenQueryW", _U32, ctypes.c_wchar_p, _U64, _OUT(_PTR))
        add = _bind(dll, "PdhAddEnglishCounterW", _U32, _PTR, ctypes.c_wchar_p, _U64, _OUT(_PTR))
        self._collect = _bind(dll, "PdhCollectQueryData", _U32, _PTR)
        self._close = _bind(dll, "PdhCloseQuery", _U32, _PTR)
        self._scalar_value = _bind(
            dll, "PdhGetFormattedCounterValue", _U32, _PTR, _U32, _OUT(_U32), _OUT(_PdhValue),
        )
        self._array_values = _bind(
            dll, "PdhGetFormattedCounterArrayW", _U32, _PTR, _U32, _OUT(_U32), _OUT(_U32), _PTR,
        )
        self._query = _PTR()
        self._counters = {}
        self._buffers = {}
        if open_query(None, 0, ctypes.byref(self._query)) == 0:
            for key, path in self._PATHS.items():
                counter = _PTR()
                if add(self._query, path, 0, ctypes.byref(counter)) == 0:
                    self._counters[key] = counter

    def close(self) -> None:
        if self._query:
            self._close(self._query)
            self._query = _PTR()
        self._counters.clear()
        self._buffers.clear()

    @staticmethod
    def _valid(value: _PdhValue) -> bool:
        return value.status in (0, 1) and math.isfinite(value.value) and value.value >= 0

    def _scalar(self, key):
        handle = self._counters.get(key)
        value = _PdhValue()
        if handle and self._scalar_value(handle, self._DOUBLE_NO_CAP, None, ctypes.byref(value)) == 0:
            if self._valid(value):
                return value.value
        return None

    def _array(self, key):
        handle = self._counters.get(key)
        if not handle:
            return {}
        buffer = self._buffers.get(key)
        for _ in range(5):
            count = _U32()
            size = _U32(len(buffer) if buffer is not None else 0)
            result = self._array_values(
                handle, self._DOUBLE_NO_CAP, ctypes.byref(size), ctypes.byref(count), buffer,
            )
            if result == self._MORE_DATA and size.value > 0:
                buffer = self._buffers[key] = ctypes.create_string_buffer(size.value)
            elif result == 0 and buffer is not None:
                if count.value * ctypes.sizeof(_PdhItem) > len(buffer):
                    break
                items = (_PdhItem * count.value).from_buffer(buffer)
                return {
                    item.name: item.counter.value
                    for item in items
                    if item.name and self._valid(item.counter)
                }
            else:
                break
        return {}

    def sample(self):
        if not self._query or self._collect(self._query) != 0:
            return {}, {}, {}
        metrics = {key: self._scalar(key) for key in ("dpc_pct", "clock_pct", "disk_queue")}
        idle = self._scalar("disk_idle")
        if idle is not None:
            metrics["disk_busy_pct"] = min(100, max(0, 100 - idle))
        return metrics, self._array("utilization"), self._array("dedicated")


class _NvMemory(ctypes.Structure):
    _fields_ = [("total", _U64), ("free", _U64), ("used", _U64)]


class _NvUtilization(ctypes.Structure):
    _fields_ = [("gpu", _U32), ("memory", _U32)]


class _Nvml:
    def __init__(self) -> None:
        try:
            dll = ctypes.CDLL("nvml.dll", winmode=_SYSTEM32)
        except OSError:
            program_files = os.environ.get("ProgramW6432") or os.environ.get("ProgramFiles")
            if not program_files:
                raise
            dll = ctypes.CDLL(str(Path(program_files) / "NVIDIA Corporation" / "NVSMI" / "nvml.dll"))
        init = _bind(dll, "nvmlInit_v2", ctypes.c_int)
        self._shutdown = _bind(dll, "nvmlShutdown", ctypes.c_int)
        handle = _bind(dll, "nvmlDeviceGetHandleByIndex_v2", ctypes.c_int, _U32, _OUT(_PTR))
        self._utilization = self._optional(dll, "UtilizationRates", _OUT(_NvUtilization))
        self._memory = self._optional(dll, "MemoryInfo", _OUT(_NvMemory))
        self._temp = self._optional(dll, "Temperature", ctypes.c_int, _OUT(_U32))
        self._encoder = self._optional(dll, "EncoderUtilization", _OUT(_U32), _OUT(_U32))
        self._throttle = self._optional(dll, "CurrentClocksEventReasons", _OUT(_U64))
        if self._throttle is None:
            self._throttle = self._optional(dll, "CurrentClocksThrottleReasons", _OUT(_U64))
        self._device = _PTR()
        self._initialized = init() == 0
        if self._initialized and handle(0, ctypes.byref(self._device)) != 0:
            self.close()

    @staticmethod
    def _optional(dll, suffix, *args):
        try:
            return _bind(dll, "nvmlDeviceGet" + suffix, ctypes.c_int, _PTR, *args)
        except AttributeError:
            return None

    def close(self) -> None:
        if self._initialized:
            self._initialized = False
            self._device = _PTR()
            self._shutdown()

    def sample(self):
        if not self._device:
            return {}
        device = self._device
        result = {}
        util, mem, temperature, encoder, period, throttle = (
            _NvUtilization(), _NvMemory(), _U32(), _U32(), _U32(), _U64()
        )
        if self._utilization and self._utilization(device, ctypes.byref(util)) == 0:
            result["gpu"] = util.gpu
        if self._memory and self._memory(device, ctypes.byref(mem)) == 0 and mem.total:
            result.update(vram_used_gb=mem.used / _GIB, vram_total_gb=mem.total / _GIB)
        if self._temp and self._temp(device, 0, ctypes.byref(temperature)) == 0:
            result["gpu_temp_c"] = temperature.value
        if self._encoder and self._encoder(device, ctypes.byref(encoder), ctypes.byref(period)) == 0:
            result["gpu_encoder_pct"] = encoder.value
        if self._throttle and self._throttle(device, ctypes.byref(throttle)) == 0:
            result["throttle_reasons"] = throttle.value
        return result


class WindowsLoadSampler:
    """Take one system process snapshot per reading without opening processes."""

    def __init__(self) -> None:
        if os.name != "nt" or ctypes.sizeof(_PTR) != 8:
            raise OSError("Load sampling requires 64-bit Windows")
        ntdll = ctypes.WinDLL("ntdll.dll", winmode=_SYSTEM32)
        kernel = ctypes.WinDLL("kernel32.dll", winmode=_SYSTEM32, use_last_error=True)
        self._query = _bind(ntdll, "NtQuerySystemInformation", _U32, _U32, _PTR, _U32, _OUT(_U32))
        self._memory = _bind(kernel, "GlobalMemoryStatusEx", ctypes.c_int, _OUT(_MemoryStatus))
        processors = _bind(kernel, "GetActiveProcessorCount", _U32, ctypes.c_uint16)
        self.processor_count = processors(0xffff) or os.cpu_count() or 1
        self._buffer = ctypes.create_string_buffer(512 << 10)
        self._old_processes = {}
        self._old_time = None
        self._pdh = self._optional(_Pdh)
        self._nvml = self._optional(_Nvml)

    @staticmethod
    def _optional(provider):
        try:
            return provider()
        except (OSError, AttributeError):
            return None

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        try:
            if self._pdh:
                self._pdh.close()
        finally:
            if self._nvml:
                self._nvml.close()

    def _processes(self):
        used = _U32()
        while True:
            size = len(self._buffer)
            status = self._query(_SYSTEM_PROCESS_INFORMATION, self._buffer, size, ctypes.byref(used))
            if status != _STATUS_INFO_LENGTH_MISMATCH:
                break
            self._buffer = ctypes.create_string_buffer(max(size * 2, used.value, 65536))
        if status != 0:
            raise OSError(f"System process snapshot failed ({status:#x})")

        base = ctypes.addressof(self._buffer)
        limit = base + min(used.value, len(self._buffer))
        offset, processes = 0, {}
        while base + offset + ctypes.sizeof(_ProcessInfo64) <= limit:
            entry = _ProcessInfo64.from_buffer(self._buffer, offset)
            name = ""
            if entry.name_bytes and base <= entry.name_ptr <= limit - entry.name_bytes:
                name = _exe_name(ctypes.wstring_at(entry.name_ptr, entry.name_bytes // 2))
            processes[entry.pid] = _Process(
                name, entry.created, entry.user_ticks + entry.kernel_ticks, entry.read_bytes + entry.write_bytes,
            )
            if not entry.next_offset:
                break
            offset += entry.next_offset
        return processes

    def sample(self) -> LoadSample:
        processes = self._processes()
        now = time.monotonic()
        elapsed = now - self._old_time if self._old_time is not None else 0
        cpu, top_cpu, top_disk = None, {}, {}
        reused_pids = {
            pid for pid, process in processes.items()
            if pid in self._old_processes and process.created != self._old_processes[pid].created
        }
        if elapsed > 0:
            cpu, top_cpu, top_disk = _process_rates(
                self._old_processes, processes, elapsed, self.processor_count,
            )
        self._old_processes, self._old_time = processes, now
        memory = _MemoryStatus(length=ctypes.sizeof(_MemoryStatus))
        if not self._memory(ctypes.byref(memory)):
            raise ctypes.WinError()
        pdh, gpu_util, gpu_memory = self._pdh.sample() if self._pdh else ({}, {}, {})
        top_gpu, engines, top_vram = _gpu_processes(processes, gpu_util, gpu_memory, reused_pids)
        nvml = self._nvml.sample() if self._nvml else {}
        gpu = nvml.pop("gpu", max(engines.values(), default=None))
        return LoadSample(
            cpu=cpu, gpu=gpu, top_cpu=top_cpu, top_disk=top_disk, top_gpu=top_gpu, top_vram=top_vram,
            gpu_engines=engines, ram_free_gb=memory.physical_free / _GIB,
            commit_free_gb=memory.commit_free / _GIB, **pdh, **nvml,
        )


def _timestamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class LoadLog:
    """Write and retain load logs without touching other files in the directory."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.path: Path | None = None
        self._file = None
        self._size = 0
        self._other_bytes = 0
        self._events_only = False

    def __enter__(self):
        if self._file is not None:
            return self
        self.directory.mkdir(parents=True, exist_ok=True)
        if self.path is None:
            stem = datetime.now().strftime("load-%Y%m%d-%H%M%S")
            suffix = 0
            while True:
                ending = f"-{suffix}" if suffix else ""
                path = self.directory / f"{stem}{ending}.jsonl"
                try:
                    self._file = path.open("xb", buffering=0)
                except FileExistsError:
                    suffix += 1
                else:
                    self.path = path
                    break
        else:
            self._file = self.path.open("r+b", buffering=0)
            self._file.seek(self._size)
        try:
            self._prune(self._size)
        except Exception:
            self.__exit__()
            raise
        return self

    def __exit__(self, *_args):
        if self._file is not None:
            file, self._file = self._file, None
            file.close()

    def _prune(self, active_size: int) -> None:
        others = []
        for path in self.directory.iterdir():
            if path != self.path and _LOG_NAME.fullmatch(path.name) and path.is_file() and not path.is_symlink():
                try:
                    stat = path.stat()
                except OSError:
                    continue
                others.append((stat.st_mtime_ns, path, stat.st_size))
        others.sort()
        total = active_size + sum(size for _, _, size in others)
        count = 1 + len(others)
        for _, path, size in others:
            if count <= MAX_FILES and total <= MAX_TOTAL_BYTES:
                break
            try:
                path.unlink(missing_ok=True)
            except OSError:
                continue
            count -= 1
            total -= size
        self._other_bytes = total - active_size

    def write(self, kind: str, **data) -> None:
        line = (json.dumps({"kind": kind, **data}, separators=(",", ":"), allow_nan=False) + "\n").encode()
        size = self._size + len(line)
        if kind not in ("episode_start", "episode_end"):
            # Keep room for episode markers once regular sampling reaches the cap.
            self._events_only |= size > MAX_FILE_BYTES - EVENT_RESERVE_BYTES
            if self._events_only:
                return
        if size > MAX_FILE_BYTES:
            return
        if self._other_bytes + size > MAX_TOTAL_BYTES:
            self._prune(size)
            if self._other_bytes + size > MAX_TOTAL_BYTES:
                return
        try:
            if self._file.write(line) != len(line):
                raise OSError("Incomplete overload log write")
            self._file.flush()
        except OSError:
            # Discard a partial line before another attempt.
            self._file.seek(self._size)
            self._file.truncate()
            raise
        self._size = size


def _process_text(values: dict) -> str:
    return ", ".join(f"{name} {value:.0f}%" for name, value in list(values.items())[:2])


def _memory_text(values: dict, phrase: str) -> list[str]:
    parts = []
    for key, name in (("ram_free_gb", "free RAM"), ("commit_free_gb", "free commit")):
        value = values.get(key)
        if value is not None and value < MEMORY_FREE_GB:
            parts.append(f"{name} {phrase}{value:.2f} GB")
    return parts


def _sample_text(data: dict, conditions: set[str]) -> list[str]:
    parts = []
    if data["cpu"] is not None:
        processes = _process_text(data["top_cpu"])
        details = f" ({processes})" if processes else ""
        parts.append(f"CPU {data['cpu']:.0f}%{details}")
    if data["gpu"] is not None:
        parts.append(f"GPU {data['gpu']:.0f}%")
    parts.extend(_memory_text(data, ""))
    if "vram" in conditions:
        parts.append(f"VRAM {data['vram_used_gb']:.2f} of {data['vram_total_gb']:.2f} GB used")
    if "gpu_throttle" in conditions:
        parts.append(f"GPU slowdown flags {data['throttle_reasons']:#x}")
    if data["reconnecting"]:
        parts.append("stream reconnecting")
    elif "stream_network" in conditions:
        parts.append(f"stream congestion {data['congestion']:.0%}")
    if data["audio_waiting_s"]:
        parts.append(f"captions {data['audio_waiting_s']:.1f} s behind")
    for key, name in (("render_skip_pct", "render"), ("encode_skip_pct", "encoder")):
        if data[key]:
            parts.append(f"{name} skipped {data[key]:.1f}%")
    return parts


class _Episode:
    def __init__(self, started: float) -> None:
        self.started = started
        self.conditions: set[str] = set()
        self.peaks = {}
        self._minima = {}
        self._processes: dict[str, dict[str, float]] = {key: {} for key in _PROCESS_LIMITS}
        self._gpu_processes: dict[str, dict[str, float]] = {}
        self._weight = 0.0
        self._cpu_total = 0.0
        self._cpu_weight = 0.0
        self._stream_dropped = 0
        self._stream_frames = 0
        self._reconnecting = False

    def add(self, data: dict, conditions: set[str], weight: float = 1.0) -> None:
        self.conditions.update(conditions)
        self._reconnecting |= data["reconnecting"]
        sample_weight = weight if weight > 0 else 1.0
        self._weight += sample_weight
        for key, value in data.items():
            if type(value) not in (int, float):
                continue
            if key in ("ram_free_gb", "commit_free_gb"):
                self._minima[key] = min(value, self._minima.get(key, value))
            elif key == "throttle_reasons":
                self.peaks[key] = self.peaks.get(key, 0) | value
            else:
                self.peaks[key] = max(value, self.peaks.get(key, value))
        if data["cpu"] is not None:
            self._cpu_weight += sample_weight
            self._cpu_total += data["cpu"] * sample_weight
        for key, totals in self._processes.items():
            if key == "top_gpu":
                for name, engines in data[key].items():
                    target = self._gpu_processes.setdefault(name, {})
                    for engine, usage in engines.items():
                        target[engine] = target.get(engine, 0.0) + usage * sample_weight
            else:
                for name, usage in data[key].items():
                    totals[name] = totals.get(name, 0.0) + usage * sample_weight
        if data["stream_drop_frames"] is not None:
            dropped, total = data["stream_drop_frames"]
            self._stream_dropped += dropped
            self._stream_frames += total

    def summary(self, now: float) -> dict:
        average_cpu = self._cpu_total / self._cpu_weight if self._cpu_weight else None
        averages = {}
        for key, totals in self._processes.items():
            if key == "top_gpu":
                values = {
                    name: {engine: usage / self._weight for engine, usage in engines.items()}
                    for name, engines in self._gpu_processes.items()
                }
            else:
                values = {name: value / self._weight for name, value in totals.items()}
            averages[f"avg_{key}"] = _top(values, _PROCESS_LIMITS[key])
        return {
            "duration_s": round(now - self.started, 2), "conditions": sorted(self.conditions),
            "peaks": self.peaks, "minima": self._minima, "avg_cpu": average_cpu, **averages,
            "stream_reconnected": self._reconnecting,
            "stream_drop_pct": (
                _percent((self._stream_dropped, self._stream_frames)) if self._stream_frames else None
            ),
        }


def _end_message(summary: dict) -> str:
    minutes, seconds = divmod(round(summary["duration_s"]), 60)
    parts = []
    if summary["avg_cpu"] is not None:
        part = f"CPU averaged {summary['avg_cpu']:.0f}%"
        if summary["avg_top_cpu"]:
            name, value = next(iter(summary["avg_top_cpu"].items()))
            part += f", mostly {name} ({value:.0f}%)"
        parts.append(part)
    peaks = summary["peaks"]
    if "gpu" in peaks:
        parts.append(f"GPU peaked at {peaks['gpu']:.0f}%")
    parts.extend(_memory_text(summary["minima"], "fell to "))
    if "vram" in summary["conditions"]:
        parts.append(f"VRAM use peaked at {peaks['vram_used_gb']:.2f} GB")
    if "gpu_throttle" in summary["conditions"]:
        parts.append(f"GPU slowdown flags {peaks['throttle_reasons']:#x}")
    if peaks.get("audio_waiting_s"):
        parts.append(f"captions up to {peaks['audio_waiting_s']:.1f} s behind")
    if summary["stream_drop_pct"] is not None:
        parts.append(f"stream dropped {summary['stream_drop_pct']:.1f}% of frames")
    if summary["stream_reconnected"]:
        parts.append("stream went into reconnect")
    if peaks.get("congestion", 0) >= STREAM_CONGESTION:
        parts.append(f"stream congestion reached {peaks['congestion']:.0%}")
    for key, name in (("render_skip_pct", "render"), ("encode_skip_pct", "encoder")):
        if peaks.get(key):
            parts.append(f"{name} skipped up to {peaks[key]:.1f}%")
    return f"Overload ended after {minutes}m{seconds:02d}s: " + "; ".join(parts or summary["conditions"])


class _Recording:
    def __init__(self, output: LoadLog | None) -> None:
        self._output = output
        self.detector = OverloadDetector()
        self._history = deque()
        self._episode: _Episode | None = None
        self._baseline_at = -math.inf
        self._previous_obs: ObsLoadStats | None = None
        self._last_at = 0.0
        self._prev_at: float | None = None

    def with_obs(self, sample: LoadSample, stats: ObsLoadStats | None) -> LoadSample:
        previous, self._previous_obs = self._previous_obs, stats
        if stats is None:
            return sample
        render = encode = stream = None
        if previous is not None:
            render = frame_delta(previous.render, stats.render)
            encode = frame_delta(previous.encode, stats.encode)
            if stats.duration_ms is None or previous.duration_ms is None or stats.duration_ms >= previous.duration_ms:
                stream = frame_delta(previous.stream, stats.stream)
        return replace(
            sample, render_skip_pct=_percent(render), encode_skip_pct=_percent(encode),
            stream_drop_frames=stream, congestion=stats.congestion, reconnecting=stats.reconnecting,
        )

    def add(self, sample: LoadSample, now: float) -> None:
        gap = (
            now - self._prev_at
            if self._prev_at is not None and now > self._prev_at
            else float(EPISODE_SAMPLE_SECONDS)
        )
        self._prev_at = now
        self._last_at = now
        stamp = _timestamp()
        data = _sample_data(sample)
        record = {"t": stamp, **data}
        transition, conditions = self.detector.update(sample, now)
        while self._history and self._history[0][0] < now - HISTORY_SECONDS:
            self._history.popleft()
        before = list(self._history) if transition == "episode_start" else ()
        self._history.append((now, record))
        if transition == "episode_start":
            self._episode = _Episode(now)
            logger.info("Overload started: %s", "; ".join(_sample_text(data, conditions)))
        if self._episode is not None:
            weight = float(EPISODE_SAMPLE_SECONDS) if transition == "episode_start" else gap
            self._episode.add(data, conditions, weight)
        if transition == "episode_end":
            self.finish()
        if transition == "episode_start":
            self._output.write("episode_start", conditions=sorted(conditions), **record)
            for _, entry in before:
                self._output.write("before", **entry)
        if now - self._baseline_at >= HISTORY_SECONDS:
            self._output.write("baseline", **record)
            self._baseline_at = now
        elif self.detector.active:
            self._output.write("sample", **record)

    def finish(self) -> None:
        if self._episode is not None:
            episode, self._episode = self._episode, None
            summary = episode.summary(self._last_at)
            logger.info("%s", _end_message(summary))
            self._output.write("episode_end", t=_timestamp(), **summary)


class OverloadMonitor:
    """Own one sampler thread and hand off to the next live session on that thread."""

    def __init__(
        self,
        directory: Path,
        sampler_factory: Callable = WindowsLoadSampler,
        get_obs: Callable[[], ObsLoadStats | None] = lambda: None,
        get_captions: Callable[[], tuple[float, float]] = lambda: (0.0, 0.0),
    ) -> None:
        self._directory = directory
        self._sampler_factory = sampler_factory
        self._get_obs = get_obs
        self._get_captions = get_captions
        self._lock = threading.Lock()
        self._requested: threading.Event | None = None
        self._thread: threading.Thread | None = None
        self._retiring = True
        self._closed = False

    def start(self) -> None:
        with self._lock:
            if self._closed or self._requested is not None:
                return
            self._requested = threading.Event()
            if self._retiring:
                # A retiring thread already exited _record_session and is returning; do not join under lock.
                self._thread = threading.Thread(target=self._run, name="overload-monitor", daemon=True)
                self._retiring = False
                try:
                    self._thread.start()
                except RuntimeError:
                    self._requested = None
                    self._thread = None
                    self._retiring = True
                    logger.warning("Overload capture could not start")

    def stop(self) -> None:
        with self._lock:
            self._cancel()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._cancel()
            thread = None if self._retiring else self._thread
        if thread is not None and thread is not threading.current_thread():
            # Give the recorder time to finish the episode before the process exits.
            thread.join(CLOSE_TIMEOUT_SECONDS)

    def _cancel(self) -> None:
        if self._requested is not None:
            self._requested.set()
            self._requested = None

    def _run(self) -> None:
        previous = None
        while True:
            with self._lock:
                requested = self._requested
                if requested is None or requested is previous:
                    self._retiring = True
                    return
            try:
                self._record_session(requested)
            except Exception:
                # Keep diagnostic failures away from the live app.
                if not requested.is_set():
                    logger.warning("Overload capture stopped")
            previous = requested

    def _record_session(self, stopped: threading.Event) -> None:
        log = LoadLog(self._directory)
        recording = _Recording(log)
        sampler = None
        failures = 0
        try:
            while not stopped.is_set():
                began = time.monotonic()
                try:
                    log.__enter__()
                    if sampler is None:
                        sampler = self._sampler_factory().__enter__()
                    sample = sampler.sample()
                    now = time.monotonic()
                    if stopped.is_set():
                        break
                    obs = self._get_obs()
                    if stopped.is_set():
                        break
                    waiting, rtf = self._get_captions()
                    sample = recording.with_obs(
                        replace(sample, audio_waiting_s=waiting, last_rtf=rtf), obs,
                    )
                    if stopped.is_set():
                        break
                    recording.add(sample, now)
                except Exception:
                    failures += 1
                    if failures >= MAX_FAILURES:
                        if not stopped.is_set():
                            logger.warning("Overload capture stopped after %d failed samples", failures)
                        break
                else:
                    failures = 0
                interval = EPISODE_SAMPLE_SECONDS if recording.detector.active else SAMPLE_SECONDS
                stopped.wait(max(0, began + interval - time.monotonic()))
        finally:
            try:
                recording.finish()
            except Exception:
                pass
            try:
                log.__exit__()
            except Exception:
                pass
            if sampler is not None:
                try:
                    sampler.__exit__()
                except Exception:
                    pass


def run_load_probe(seconds: float) -> int:
    began, cpu_began = time.monotonic(), time.process_time()
    with WindowsLoadSampler() as sampler:
        sampler.sample()
        elapsed = 0.0
        while elapsed < seconds:
            elapsed = min(elapsed + SAMPLE_SECONDS, seconds)
            time.sleep(max(0, began + elapsed - time.monotonic()))
            data = _sample_data(sampler.sample())
            data["sampler_cpu_seconds"] = round(time.process_time() - cpu_began, 6)
            data["elapsed_seconds"] = round(time.monotonic() - began, 3)
            print(json.dumps({"t": _timestamp(), **data}, separators=(",", ":"), allow_nan=False), flush=True)
    return 0
