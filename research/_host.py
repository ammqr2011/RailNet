"""What CPU a measurement ran on: its model, logical CPUs and caches (Linux; L1d and L2 per
core, L3 shared)."""

from __future__ import annotations

import os
from pathlib import Path


def cpu_info() -> dict:
    info: dict = {"logical_cpus": os.cpu_count()}
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["model"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    caches = Path("/sys/devices/system/cpu/cpu0/cache")
    for d in sorted(caches.glob("index*")) if caches.is_dir() else []:
        try:
            level = (d / "level").read_text().strip()
            kind = (d / "type").read_text().strip()
            size = (d / "size").read_text().strip()
        except OSError:
            continue
        if kind != "Instruction":
            info[f"L{level}{'d' if kind == 'Data' else ''}"] = size  # L3: shared
    return info
