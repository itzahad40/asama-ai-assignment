"""Privilege escalation helpers and non-root fallback interfaces (/proc, /sys)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from hw_assistant.parsers import parse_proc_meminfo


SUDOERS_TEMPLATE = """# Scoped passwordless read-only hardware inspection for hw-assistant
# Install with: sudo visudo -f /etc/sudoers.d/hw-assistant
# Never run the LLM assistant process itself as root.
<USER> ALL=(ALL) NOPASSWD: /usr/sbin/dmidecode -t memory, /usr/sbin/dmidecode -t baseboard
"""


def render_sudoers_rule(username: str = "$USER") -> str:
    """Return minimal scoped sudoers snippet granting only read-only dmidecode calls."""
    return SUDOERS_TEMPLATE.replace("<USER>", username)


def read_sys_dmi_fields(sys_dmi_root: Path = Path("/sys/class/dmi/id")) -> dict[str, Optional[str]]:
    """Read unprivileged DMI board/system metadata from sysfs."""
    fields = {
        "board_vendor": "board_vendor",
        "board_name": "board_name",
        "board_version": "board_version",
        "bios_version": "bios_version",
        "sys_vendor": "sys_vendor",
        "product_name": "product_name",
    }
    out: dict[str, Optional[str]] = {}
    for key, filename in fields.items():
        path = sys_dmi_root / filename
        try:
            if path.exists() and path.is_file():
                out[key] = path.read_text(encoding="utf-8", errors="ignore").strip() or None
            else:
                out[key] = None
        except PermissionError:
            out[key] = None
    return out


def build_unprivileged_memory_fallback(
    *,
    proc_meminfo_path: Path = Path("/proc/meminfo"),
    free_output: Optional[dict[str, Any]] = None,
    reason: str = "dmidecode requires root or scoped sudo NOPASSWD privileges.",
) -> dict[str, Any]:
    """Build non-root memory response explicitly marking unknown DIMM slot/board limits."""
    mem: dict[str, Any] = {}
    if free_output:
        mem = dict(free_output)
    elif proc_meminfo_path.exists():
        text = proc_meminfo_path.read_text(encoding="utf-8", errors="ignore")
        mem = parse_proc_meminfo(text)

    return {
        "dmi_available": False,
        "total_installed_gb": mem.get("total_gib"),
        "available_gb": mem.get("available_gib"),
        "maximum_capacity_gb": None,
        "total_slots": None,
        "used_slots": None,
        "free_slots": None,
        "max_per_slot_gb": None,
        "upgrade_headroom_gb": None,
        "slots": [],
        "source": mem.get("source", "/proc/meminfo"),
        "limitation_reason": (
            f"{reason} Installed RAM total is verified, but physical DIMM slot count, "
            "free slots, and maximum motherboard RAM capacity cannot be determined without dmidecode."
        ),
    }
