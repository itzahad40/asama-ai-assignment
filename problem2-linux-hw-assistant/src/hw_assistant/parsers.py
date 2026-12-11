"""Deterministic parsers normalizing Linux CLI/proc/sys outputs into structured schemas."""

from __future__ import annotations

import json
import re
from typing import Any, Optional


def _parse_size_to_gb(size_str: str) -> Optional[float]:
    """Convert strings like '16 GB', '16384 MB', '64 GiB' to float GB."""
    match = re.match(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(TB|TiB|GB|GiB|MB|MiB|KB|KiB|B)?\s*$", size_str, re.I)
    if not match:
        return None
    val = float(match.group(1))
    unit = (match.group(2) or "GB").upper()
    if unit in ("TB", "TIB"):
        return round(val * 1024.0, 2)
    if unit in ("GB", "GIB"):
        return round(val, 2)
    if unit in ("MB", "MIB"):
        return round(val / 1024.0, 2)
    if unit in ("KB", "KIB"):
        return round(val / (1024.0 * 1024.0), 4)
    return round(val / (1024.0 ** 3), 4)


def parse_lscpu(stdout: str) -> dict[str, Any]:
    """Normalize `lscpu` colon-delimited output into structured CPU JSON."""
    raw: dict[str, str] = {}
    for line in stdout.splitlines():
        if ":" in line:
            key, val = line.split(":", 1)
            raw[key.strip()] = val.strip()

    def _to_int(key: str) -> Optional[int]:
        val = raw.get(key)
        if not val:
            return None
        m = re.search(r"\d+", val)
        return int(m.group(0)) if m else None

    cores_per_socket = _to_int("Core(s) per socket")
    sockets = _to_int("Socket(s)") or 1
    physical_cores = (cores_per_socket * sockets) if cores_per_socket else None

    return {
        "architecture": raw.get("Architecture"),
        "model_name": raw.get("Model name"),
        "vendor_id": raw.get("Vendor ID"),
        "logical_cpus": _to_int("CPU(s)"),
        "physical_cores": physical_cores,
        "cores_per_socket": cores_per_socket,
        "threads_per_core": _to_int("Thread(s) per core"),
        "sockets": sockets,
        "cpu_max_mhz": raw.get("CPU max MHz"),
        "l1d_cache": raw.get("L1d cache"),
        "l2_cache": raw.get("L2 cache"),
        "l3_cache": raw.get("L3 cache"),
        "virtualization": raw.get("Virtualization"),
        "source": "lscpu",
    }


def parse_proc_cpuinfo(text: str) -> dict[str, Any]:
    """Fallback parser for `/proc/cpuinfo` when `lscpu` is missing."""
    models: list[str] = []
    processors = 0
    core_ids: set[tuple[str, str]] = set()
    phys_id = "0"

    for line in text.splitlines():
        if ":" not in line:
            continue
        key, val = [p.strip() for p in line.split(":", 1)]
        if key == "processor":
            processors += 1
        elif key == "model name" and val:
            models.append(val)
        elif key == "physical id":
            phys_id = val
        elif key == "core id":
            core_ids.add((phys_id, val))

    return {
        "architecture": None,
        "model_name": models[0] if models else None,
        "logical_cpus": processors or None,
        "physical_cores": len(core_ids) if core_ids else None,
        "source": "/proc/cpuinfo",
    }


def parse_free_bytes(stdout: str) -> dict[str, Any]:
    """Normalize `free -b` output into memory & swap totals in bytes and GiB."""
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    mem_data: dict[str, Any] = {"source": "free -b"}

    for line in lines:
        parts = line.split()
        if not parts:
            continue
        label = parts[0].rstrip(":").lower()
        if label == "mem" and len(parts) >= 4:
            total = int(parts[1])
            used = int(parts[2])
            free = int(parts[3])
            available = int(parts[6]) if len(parts) >= 7 else free
            mem_data.update(
                {
                    "total_bytes": total,
                    "used_bytes": used,
                    "free_bytes": free,
                    "available_bytes": available,
                    "total_gib": round(total / (1024 ** 3), 2),
                    "used_gib": round(used / (1024 ** 3), 2),
                    "available_gib": round(available / (1024 ** 3), 2),
                }
            )
        elif label == "swap" and len(parts) >= 4:
            swap_total = int(parts[1])
            swap_used = int(parts[2])
            mem_data.update(
                {
                    "swap_total_gib": round(swap_total / (1024 ** 3), 2),
                    "swap_used_gib": round(swap_used / (1024 ** 3), 2),
                }
            )
    return mem_data


def parse_proc_meminfo(text: str) -> dict[str, Any]:
    """Fallback parser for `/proc/meminfo` (unprivileged interface)."""
    kv_kb: dict[str, int] = {}
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9_()]+):\s+(\d+)\s*kB", line.strip())
        if m:
            kv_kb[m.group(1)] = int(m.group(2))

    total_kb = kv_kb.get("MemTotal")
    avail_kb = kv_kb.get("MemAvailable", kv_kb.get("MemFree"))
    swap_total_kb = kv_kb.get("SwapTotal", 0)
    swap_free_kb = kv_kb.get("SwapFree", 0)

    total_gib = round(total_kb / (1024 * 1024), 2) if total_kb is not None else None
    avail_gib = round(avail_kb / (1024 * 1024), 2) if avail_kb is not None else None
    used_gib = (
        round((total_kb - avail_kb) / (1024 * 1024), 2)
        if (total_kb is not None and avail_kb is not None)
        else None
    )

    return {
        "total_bytes": total_kb * 1024 if total_kb is not None else None,
        "available_bytes": avail_kb * 1024 if avail_kb is not None else None,
        "total_gib": total_gib,
        "used_gib": used_gib,
        "available_gib": avail_gib,
        "swap_total_gib": round(swap_total_kb / (1024 * 1024), 2),
        "swap_used_gib": round((swap_total_kb - swap_free_kb) / (1024 * 1024), 2),
        "source": "/proc/meminfo",
    }


def parse_dmidecode_memory(stdout: str, include_empty_slots: bool = True) -> dict[str, Any]:
    """Parse `dmidecode -t memory` sections for physical DIMM slots & max board capacity."""
    max_capacity_gb: Optional[float] = None
    number_of_devices: Optional[int] = None
    slots: list[dict[str, Any]] = []

    blocks = re.split(r"\nHandle\s+0x[0-9A-Fa-f]+", stdout)
    for block in blocks:
        if "Physical Memory Array" in block:
            cap_match = re.search(r"Maximum Capacity:\s*(.+)", block)
            if cap_match:
                max_capacity_gb = _parse_size_to_gb(cap_match.group(1))
            num_match = re.search(r"Number Of Devices:\s*(\d+)", block)
            if num_match:
                number_of_devices = int(num_match.group(1))

        elif "Memory Device" in block:
            def _field(name: str) -> Optional[str]:
                m = re.search(rf"^\s*{re.escape(name)}:\s*(.+)$", block, re.MULTILINE)
                return m.group(1).strip() if m else None

            size_raw = _field("Size") or "Unknown"
            locator = _field("Locator") or "Unknown"
            mem_type = _field("Type")
            speed = _field("Configured Memory Speed") or _field("Speed")
            manufacturer = _field("Manufacturer")
            form_factor = _field("Form Factor")

            is_empty = "no module installed" in size_raw.lower()
            size_gb = 0.0 if is_empty else _parse_size_to_gb(size_raw)
            slot_entry = {
                "locator": locator,
                "installed": not is_empty,
                "size": size_raw,
                "size_gb": size_gb,
                "type": None if is_empty else mem_type,
                "speed": None if is_empty else speed,
                "form_factor": form_factor,
                "manufacturer": None if is_empty else manufacturer,
            }
            slots.append(slot_entry)

    total_slots = len(slots) if slots else number_of_devices
    installed_slots = [s for s in slots if s["installed"]]
    used_slots = len(installed_slots)
    free_slots = (total_slots - used_slots) if total_slots is not None else None
    total_installed_gb = round(sum(s["size_gb"] or 0.0 for s in installed_slots), 2)

    max_per_slot_gb = (
        round(max_capacity_gb / total_slots, 2)
        if (max_capacity_gb is not None and total_slots and total_slots > 0)
        else None
    )
    upgrade_headroom_gb = (
        round(max(0.0, max_capacity_gb - total_installed_gb), 2)
        if max_capacity_gb is not None
        else None
    )

    visible_slots = slots if include_empty_slots else installed_slots
    return {
        "dmi_available": True,
        "total_installed_gb": total_installed_gb,
        "maximum_capacity_gb": max_capacity_gb,
        "total_slots": total_slots,
        "used_slots": used_slots,
        "free_slots": free_slots,
        "max_per_slot_gb": max_per_slot_gb,
        "upgrade_headroom_gb": upgrade_headroom_gb,
        "slots": visible_slots,
        "source": "dmidecode -t memory",
        "limitation_reason": None,
    }


def parse_lsblk_json(stdout: str, device_name: Optional[str] = None) -> dict[str, Any]:
    """Normalize `lsblk -J` output and annotate NVMe/SSD flags."""
    parsed = json.loads(stdout)
    raw_devices = parsed.get("blockdevices", [])

    def _normalize(dev: dict[str, Any]) -> dict[str, Any]:
        name = str(dev.get("name", ""))
        tran = (dev.get("tran") or "").lower() or None
        rota = dev.get("rota")
        # lsblk rota can be bool or "0"/"1" depending on util-linux version
        is_rotational = None if rota is None else (str(rota).lower() in ("1", "true"))
        is_nvme = tran == "nvme" or name.startswith("nvme")
        is_ssd = is_nvme or (is_rotational is False)

        children = [_normalize(c) for c in (dev.get("children") or [])]
        return {
            "name": name,
            "size": dev.get("size"),
            "type": dev.get("type"),
            "mountpoint": dev.get("mountpoint"),
            "model": (dev.get("model") or "").strip() or None,
            "transport": tran,
            "is_rotational": is_rotational,
            "is_nvme": is_nvme,
            "is_ssd": is_ssd,
            "children": children,
        }

    normalized = [_normalize(d) for d in raw_devices]
    if device_name:
        filtered = [d for d in normalized if d["name"] == device_name]
        normalized = filtered

    disks_only = [d for d in normalized if d.get("type") == "disk" or not d.get("type")]
    has_nvme = any(d["is_nvme"] for d in normalized)

    return {
        "devices": normalized,
        "disk_count": len(disks_only),
        "has_nvme_ssd": has_nvme,
        "source": "lsblk -J",
    }


def parse_lspci_vmm(stdout: str, nvidia_smi_stdout: Optional[str] = None) -> dict[str, Any]:
    """Parse `lspci -vmm` blocks to extract GPUs / display controllers."""
    gpus: list[dict[str, Any]] = []
    blocks = [b.strip() for b in stdout.strip().split("\n\n") if b.strip()]

    for block in blocks:
        kv: dict[str, str] = {}
        for line in block.splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                kv[k.strip()] = v.strip()

        dev_class = kv.get("Class", "")
        if any(k in dev_class.lower() for k in ("vga", "3d", "display")):
            vendor = kv.get("Vendor", "")
            device = kv.get("Device", "")
            combined = f"{vendor} {device}".strip()
            is_discrete = any(
                tag in combined.lower() for tag in ("nvidia", "geforce", "rtx", "gtx", "quadro", "radeon rx")
            )
            gpus.append(
                {
                    "pci_slot": kv.get("Slot"),
                    "class": dev_class,
                    "vendor": vendor,
                    "device": device,
                    "subvendor": kv.get("SVendor"),
                    "driver": kv.get("Driver"),
                    "is_discrete": is_discrete,
                    "vram_mb": None,
                }
            )

    if nvidia_smi_stdout:
        smi_lines = [l.strip() for l in nvidia_smi_stdout.splitlines() if l.strip()]
        for line in smi_lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                name, vram_str, driver_ver = parts[0], parts[1], parts[2]
                vram_mb = int(vram_str) if vram_str.isdigit() else None
                matched = False
                for g in gpus:
                    if "nvidia" in (g.get("vendor") or "").lower():
                        g["nvidia_model"] = name
                        g["vram_mb"] = vram_mb
                        g["nvidia_driver_version"] = driver_ver
                        matched = True
                if not matched:
                    gpus.append(
                        {
                            "pci_slot": None,
                            "class": "3D controller",
                            "vendor": "NVIDIA Corporation",
                            "device": name,
                            "driver": f"nvidia ({driver_ver})",
                            "is_discrete": True,
                            "vram_mb": vram_mb,
                        }
                    )

    return {
        "gpus": gpus,
        "gpu_count": len(gpus),
        "source": "lspci -vmm + nvidia-smi" if nvidia_smi_stdout else "lspci -vmm",
    }


def parse_dmidecode_baseboard(stdout: str) -> dict[str, Any]:
    """Parse `dmidecode -t baseboard` for board vendor/product/version."""
    def _field(name: str) -> Optional[str]:
        m = re.search(rf"^\s*{re.escape(name)}:\s*(.+)$", stdout, re.MULTILINE)
        return m.group(1).strip() if m else None

    return {
        "manufacturer": _field("Manufacturer"),
        "product_name": _field("Product Name"),
        "version": _field("Version"),
        "serial_unavailable_reason": None,
        "source": "dmidecode -t baseboard",
    }
