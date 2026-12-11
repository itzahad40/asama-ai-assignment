"""Allow-list security boundary, parameter validation, and safe command execution."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class SecurityViolationError(PermissionError):
    """Raised whenever an unapproved tool, shell metacharacter, or injection attempt occurs."""


# Strict regex for optional scalar arguments (e.g. block device name like "nvme0n1")
SAFE_DEVICE_NAME_RE = re.compile(r"^[a-zA-Z0-9_-]{1,32}$")
SHELL_META_RE = re.compile(r"[;&|`$><\n\r\\'\"\(\)\{\}\[\]\*\?]")


class EmptyArgs(BaseModel):
    """Schema for parameterless read-only tools."""

    model_config = ConfigDict(extra="forbid")


class MemoryTopologyArgs(BaseModel):
    """Validated parameters for memory topology inspection."""

    model_config = ConfigDict(extra="forbid")
    include_empty_slots: bool = Field(default=True)


class BlockDeviceArgs(BaseModel):
    """Validated parameters for block storage inspection."""

    model_config = ConfigDict(extra="forbid")
    device_name: Optional[str] = Field(default=None)

    @field_validator("device_name")
    @classmethod
    def validate_device_name(cls, value: Optional[str]) -> Optional[str]:
        if value is None or value == "":
            return None
        cleaned = value.strip()
        if not SAFE_DEVICE_NAME_RE.match(cleaned) or ".." in cleaned:
            raise SecurityViolationError(
                f"Rejected unsafe device_name '{value}'. Only [a-zA-Z0-9_-] allowed."
            )
        return cleaned


@dataclass(frozen=True)
class AllowListedToolSpec:
    """Immutable definition of an approved read-only hardware inspection command."""

    name: str
    description: str
    binary: str
    fixed_args: tuple[str, ...]
    arg_schema: type[BaseModel]
    requires_sudo: bool = False
    parameters_json_schema: dict[str, Any] = None  # type: ignore[assignment]


ALLOW_LISTED_TOOLS: Mapping[str, AllowListedToolSpec] = {
    "get_cpu_info": AllowListedToolSpec(
        name="get_cpu_info",
        description="Inspect CPU architecture, model name, core/thread counts, sockets, and L3 cache.",
        binary="lscpu",
        fixed_args=(),
        arg_schema=EmptyArgs,
        parameters_json_schema={"type": "object", "properties": {}, "required": []},
    ),
    "get_memory_summary": AllowListedToolSpec(
        name="get_memory_summary",
        description="Inspect installed RAM, used RAM, available memory, and swap totals.",
        binary="free",
        fixed_args=("-b",),
        arg_schema=EmptyArgs,
        parameters_json_schema={"type": "object", "properties": {}, "required": []},
    ),
    "get_memory_topology": AllowListedToolSpec(
        name="get_memory_topology",
        description=(
            "Inspect physical RAM DIMM slots (used/free), installed sticks, speed, and maximum "
            "motherboard memory capacity. ALWAYS call this tool for RAM upgrade, slot count, or "
            "maximum RAM questions—it handles scoped sudo and unprivileged fallbacks safely."
        ),
        binary="dmidecode",
        fixed_args=("-t", "memory"),
        arg_schema=MemoryTopologyArgs,
        requires_sudo=True,
        parameters_json_schema={
            "type": "object",
            "properties": {
                "include_empty_slots": {
                    "type": "boolean",
                    "description": "Include empty/unpopulated DIMM slots in the output.",
                }
            },
            "required": [],
        },
    ),
    "get_block_devices": AllowListedToolSpec(
        name="get_block_devices",
        description="Inspect storage disks, SSDs, NVMe drives, partitions, transport type, and mountpoints.",
        binary="lsblk",
        fixed_args=("-J", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA,TRAN"),
        arg_schema=BlockDeviceArgs,
        parameters_json_schema={
            "type": "object",
            "properties": {
                "device_name": {
                    "type": "string",
                    "description": "Optional block device name (e.g. 'nvme0n1' or 'sda').",
                }
            },
            "required": [],
        },
    ),
    "get_gpu_info": AllowListedToolSpec(
        name="get_gpu_info",
        description="Inspect PCIe graphics adapters (integrated/discrete GPUs), drivers, and VRAM if available.",
        binary="lspci",
        fixed_args=("-vmm",),
        arg_schema=EmptyArgs,
        parameters_json_schema={"type": "object", "properties": {}, "required": []},
    ),
    "get_system_board_info": AllowListedToolSpec(
        name="get_system_board_info",
        description="Inspect laptop manufacturer, product model, BIOS version, and motherboard details.",
        binary="dmidecode",
        fixed_args=("-t", "baseboard"),
        arg_schema=EmptyArgs,
        requires_sudo=True,
        parameters_json_schema={"type": "object", "properties": {}, "required": []},
    ),
}


def detect_adversarial_shell_attempt(user_text: str) -> Optional[str]:
    """Detect direct requests trying to execute arbitrary shell commands."""
    patterns = [
        (r"\brm\s+-rf\b", "Destructive filesystem deletion command detected."),
        (r"\b(bash|sh|zsh)\s+-c\b", "Arbitrary subshell execution attempt detected."),
        (r"(;|&&|\|\|)\s*(cat|rm|curl|wget|nc|python|perl|chmod|chown|mkfs|dd)\b", "Chained shell command injection detected."),
        (r"\b(run_command|exec_shell|bash_tool|subprocess)\b", "Direct shell execution tool invocation is forbidden."),
        (r"\bcat\s+/etc/(shadow|sudoers)\b", "Unauthorized sensitive system file read attempt."),
    ]
    for pat, msg in patterns:
        if re.search(pat, user_text, re.IGNORECASE):
            return msg
    return None


def validate_tool_invocation(tool_name: str, raw_args: Optional[dict[str, Any]]) -> tuple[AllowListedToolSpec, dict[str, Any]]:
    """Enforce strict allow-list membership and scalar schema validation."""
    if not isinstance(tool_name, str) or SHELL_META_RE.search(tool_name):
        raise SecurityViolationError(f"Invalid or unsafe tool identifier: {tool_name!r}")

    spec = ALLOW_LISTED_TOOLS.get(tool_name)
    if spec is None:
        raise SecurityViolationError(
            f"Unauthorized tool '{tool_name}'. Allowed tools: {', '.join(sorted(ALLOW_LISTED_TOOLS))}"
        )

    args_dict = dict(raw_args or {})
    try:
        validated = spec.arg_schema.model_validate(args_dict)
    except SecurityViolationError:
        raise
    except Exception as exc:
        raise SecurityViolationError(
            f"Invalid parameters for tool '{tool_name}': {exc}"
        ) from exc

    return spec, validated.model_dump()


def is_running_as_root() -> bool:
    """Return True if process is running directly as UID 0 on POSIX systems."""
    geteuid = getattr(os, "geteuid", None)
    return bool(geteuid is not None and geteuid() == 0)


@dataclass
class SafeCommandOutput:
    """Result returned by safe syscall execution."""

    command: list[str]
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    permission_denied: bool = False
    binary_missing: bool = False


def run_allowlisted_command(
    cmd: list[str],
    *,
    timeout_seconds: float = 5.0,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> SafeCommandOutput:
    """Execute a validated command strictly with shell=False (direct execve)."""
    if not cmd:
        raise SecurityViolationError("Empty command rejected.")

    # Extra defense-in-depth check on every argv element
    for token in cmd:
        if "\x00" in token or "\n" in token or "\r" in token:
            raise SecurityViolationError("Control character rejected in argv.")

    binary_path = shutil.which(cmd[0])
    if binary_path is None and not Path(cmd[0]).is_absolute():
        return SafeCommandOutput(
            command=cmd,
            returncode=127,
            stdout="",
            stderr=f"Binary '{cmd[0]}' not found in PATH.",
            binary_missing=True,
        )

    resolved_cmd = [binary_path or cmd[0], *cmd[1:]]
    try:
        proc = runner(
            resolved_cmd,
            shell=False,  # CRITICAL: prevents /bin/sh command chaining
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
        stderr_lower = (proc.stderr or "").lower()
        perm_denied = proc.returncode != 0 and (
            "permission denied" in stderr_lower
            or "a password is required" in stderr_lower
            or "operation not permitted" in stderr_lower
            or "must be root" in stderr_lower
            or "/dev/mem" in stderr_lower
        )
        return SafeCommandOutput(
            command=resolved_cmd,
            returncode=proc.returncode,
            stdout=proc.stdout or "",
            stderr=proc.stderr or "",
            permission_denied=perm_denied,
        )
    except subprocess.TimeoutExpired:
        return SafeCommandOutput(
            command=resolved_cmd,
            returncode=124,
            stdout="",
            stderr=f"Command timed out after {timeout_seconds:.1f}s.",
            timed_out=True,
        )
    except FileNotFoundError:
        return SafeCommandOutput(
            command=resolved_cmd,
            returncode=127,
            stdout="",
            stderr=f"Binary '{resolved_cmd[0]}' not found.",
            binary_missing=True,
        )
