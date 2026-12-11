"""Runtime system capability discovery & dynamic tool registration."""

from __future__ import annotations

import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from hw_assistant.safety import ALLOW_LISTED_TOOLS, AllowListedToolSpec, is_running_as_root


@dataclass
class SystemCapabilities:
    """Discovered Linux binaries, proc/sys interfaces, and available tool names."""

    os_name: str
    running_as_root: bool
    fixture_mode: bool
    available_binaries: dict[str, Optional[str]] = field(default_factory=dict)
    proc_meminfo_readable: bool = False
    proc_cpuinfo_readable: bool = False
    sys_dmi_readable: bool = False
    registered_tools: list[str] = field(default_factory=list)
    missing_or_degraded: dict[str, str] = field(default_factory=dict)

    def to_prompt_summary(self) -> str:
        """Render capability status for system prompt transparency."""
        lines = [
            f"Host OS: {self.os_name} | Fixture mode: {self.fixture_mode} | Running as root: {self.running_as_root}",
            f"Registered tools: {', '.join(self.registered_tools) if self.registered_tools else 'none'}",
        ]
        if self.missing_or_degraded:
            degraded = "; ".join(f"{k}: {v}" for k, v in self.missing_or_degraded.items())
            lines.append(f"Unavailable/degraded tools: {degraded}")
        return "\n".join(lines)


def discover_capabilities(
    *,
    fixture_dir: Optional[Path] = None,
    simulate_no_root: bool = False,
) -> SystemCapabilities:
    """Probe PATH and /proc+/sys to register only supported hardware tools."""
    if fixture_dir is not None and fixture_dir.exists():
        has_dmi = not simulate_no_root and (fixture_dir / "dmidecode_memory.txt").exists()
        binaries = {
            "lscpu": str(fixture_dir / "lscpu.txt") if (fixture_dir / "lscpu.txt").exists() else None,
            "lsblk": str(fixture_dir / "lsblk.json") if (fixture_dir / "lsblk.json").exists() else None,
            "free": str(fixture_dir / "free_b.txt") if (fixture_dir / "free_b.txt").exists() else None,
            "lspci": str(fixture_dir / "lspci_vmm.txt") if (fixture_dir / "lspci_vmm.txt").exists() else None,
            "dmidecode": str(fixture_dir / "dmidecode_memory.txt") if has_dmi else None,
            "nvidia-smi": str(fixture_dir / "nvidia_smi.txt") if (fixture_dir / "nvidia_smi.txt").exists() else None,
        }
        proc_mem = (fixture_dir / "proc_meminfo.txt").exists()
        proc_cpu = (fixture_dir / "proc_cpuinfo.txt").exists()
        sys_dmi = (fixture_dir / "sys_dmi").exists()
    else:
        binaries = {
            name: shutil.which(name)
            for name in ("lscpu", "lsblk", "free", "lspci", "dmidecode", "nvidia-smi")
        }
        proc_mem = Path("/proc/meminfo").is_file() and os.access("/proc/meminfo", os.R_OK)
        proc_cpu = Path("/proc/cpuinfo").is_file() and os.access("/proc/cpuinfo", os.R_OK)
        sys_dmi = Path("/sys/class/dmi/id").exists()

    registered: list[str] = []
    degraded: dict[str, str] = {}

    # CPU tool available if lscpu or /proc/cpuinfo exists
    if binaries.get("lscpu") or proc_cpu:
        registered.append("get_cpu_info")
    else:
        degraded["get_cpu_info"] = "Neither lscpu nor /proc/cpuinfo available."

    # Memory summary available if free or /proc/meminfo exists
    if binaries.get("free") or proc_mem:
        registered.append("get_memory_summary")
    else:
        degraded["get_memory_summary"] = "Neither free nor /proc/meminfo available."

    # Memory topology registers even without dmidecode when fallback exists, but marks DMI limitation
    if binaries.get("dmidecode") and not simulate_no_root:
        registered.append("get_memory_topology")
    elif binaries.get("free") or proc_mem:
        registered.append("get_memory_topology")
        degraded["get_memory_topology"] = (
            "dmidecode unavailable or unprivileged; slot counts and max board RAM fall back to unavailable."
        )
    else:
        degraded["get_memory_topology"] = "No dmidecode or memory proc interface available."

    if binaries.get("lsblk"):
        registered.append("get_block_devices")
    else:
        degraded["get_block_devices"] = "lsblk binary missing."

    if binaries.get("lspci") or binaries.get("nvidia-smi"):
        registered.append("get_gpu_info")
    else:
        degraded["get_gpu_info"] = "Neither lspci nor nvidia-smi found."

    if (binaries.get("dmidecode") and not simulate_no_root) or sys_dmi:
        registered.append("get_system_board_info")
    else:
        degraded["get_system_board_info"] = "Neither dmidecode nor /sys/class/dmi/id available."

    return SystemCapabilities(
        os_name=os.name,
        running_as_root=is_running_as_root(),
        fixture_mode=fixture_dir is not None,
        available_binaries=binaries,
        proc_meminfo_readable=proc_mem,
        proc_cpuinfo_readable=proc_cpu,
        sys_dmi_readable=sys_dmi,
        registered_tools=registered,
        missing_or_degraded=degraded,
    )


def get_registered_tool_specs(capabilities: SystemCapabilities) -> list[AllowListedToolSpec]:
    """Return only the AllowListedToolSpec entries discovered on this system."""
    return [
        ALLOW_LISTED_TOOLS[name]
        for name in capabilities.registered_tools
        if name in ALLOW_LISTED_TOOLS
    ]
