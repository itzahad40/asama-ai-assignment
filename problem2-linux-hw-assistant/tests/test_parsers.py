"""Tests for deterministic Linux hardware CLI and /proc output parsers."""

from __future__ import annotations

from pathlib import Path

from hw_assistant.parsers import (
    parse_dmidecode_memory,
    parse_free_bytes,
    parse_lscpu,
    parse_lsblk_json,
    parse_lspci_vmm,
    parse_proc_meminfo,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "sample_laptop"


def test_parse_dmidecode_memory_calculates_upgrade_headroom() -> None:
    raw = (FIXTURES / "dmidecode_memory.txt").read_text(encoding="utf-8")
    parsed = parse_dmidecode_memory(raw)
    assert parsed["dmi_available"] is True
    assert parsed["total_installed_gb"] == 16.0
    assert parsed["total_slots"] == 2
    assert parsed["used_slots"] == 1
    assert parsed["free_slots"] == 1
    assert parsed["maximum_capacity_gb"] == 64.0
    assert parsed["max_per_slot_gb"] == 32.0
    assert parsed["upgrade_headroom_gb"] == 48.0


def test_parse_lsblk_identifies_nvme_ssd() -> None:
    raw = (FIXTURES / "lsblk.json").read_text(encoding="utf-8")
    parsed = parse_lsblk_json(raw)
    assert parsed["has_nvme_ssd"] is True
    assert parsed["disk_count"] == 1
    assert parsed["devices"][0]["name"] == "nvme0n1"
    assert parsed["devices"][0]["is_nvme"] is True
    assert parsed["devices"][0]["model"] == "Samsung SSD 990 PRO 1TB"


def test_parse_lscpu_and_free_and_lspci_and_proc_meminfo() -> None:
    cpu = parse_lscpu((FIXTURES / "lscpu.txt").read_text(encoding="utf-8"))
    assert cpu["model_name"] == "13th Gen Intel(R) Core(TM) i7-13620H"
    assert cpu["physical_cores"] == 8
    assert cpu["logical_cpus"] == 16

    free = parse_free_bytes((FIXTURES / "free_b.txt").read_text(encoding="utf-8"))
    assert free["total_gib"] == 16.0

    proc_mem = parse_proc_meminfo((FIXTURES / "proc_meminfo.txt").read_text(encoding="utf-8"))
    assert proc_mem["total_gib"] == 16.0

    gpus = parse_lspci_vmm(
        (FIXTURES / "lspci_vmm.txt").read_text(encoding="utf-8"),
        nvidia_smi_stdout=(FIXTURES / "nvidia_smi.txt").read_text(encoding="utf-8"),
    )
    assert gpus["gpu_count"] == 2
    discrete = [g for g in gpus["gpus"] if g["is_discrete"]]
    assert len(discrete) == 1
    assert discrete[0]["vram_mb"] == 8188
