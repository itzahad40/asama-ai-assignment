"""High-level read-only hardware inspection tool executor with caching and fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from hw_assistant.config import HwSettings
from hw_assistant.discovery import SystemCapabilities
from hw_assistant.memory import SessionMemory
from hw_assistant.parsers import (
    parse_dmidecode_baseboard,
    parse_dmidecode_memory,
    parse_free_bytes,
    parse_lscpu,
    parse_lsblk_json,
    parse_lspci_vmm,
    parse_proc_cpuinfo,
    parse_proc_meminfo,
)
from hw_assistant.privileges import (
    build_unprivileged_memory_fallback,
    read_sys_dmi_fields,
)
from hw_assistant.safety import (
    SafeCommandOutput,
    run_allowlisted_command,
    validate_tool_invocation,
)


@dataclass
class ExecutedToolRecord:
    """Audit record for a single allow-listed tool execution."""

    tool_name: str
    args: dict[str, Any]
    command_executed: list[str]
    status: str  # "ok" | "fallback" | "cached" | "error"
    from_cache: bool
    output: dict[str, Any]


class HardwareToolRunner:
    """Executes allow-listed hardware tools safely with privilege fallbacks and session caching."""

    def __init__(
        self,
        settings: HwSettings,
        capabilities: SystemCapabilities,
        memory: SessionMemory,
        command_runner: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.settings = settings
        self.capabilities = capabilities
        self.memory = memory
        self._custom_runner = command_runner

    def _fixture_root(self) -> Optional[Path]:
        if self.settings.fixture_dir:
            p = Path(self.settings.fixture_dir)
            return p if p.exists() else None
        return None

    def _read_fixture(self, filename: str) -> Optional[str]:
        root = self._fixture_root()
        if not root:
            return None
        target = root / filename
        if target.exists() and target.is_file():
            return target.read_text(encoding="utf-8", errors="ignore")
        return None

    def _run_cmd(self, cmd: list[str]) -> SafeCommandOutput:
        if self._custom_runner is not None:
            return run_allowlisted_command(
                cmd,
                timeout_seconds=self.settings.command_timeout_seconds,
                runner=self._custom_runner,
            )
        return run_allowlisted_command(
            cmd,
            timeout_seconds=self.settings.command_timeout_seconds,
        )

    @staticmethod
    def _cache_key(tool_name: str, args: dict[str, Any]) -> str:
        if not args:
            return tool_name
        suffix = ",".join(f"{k}={args[k]}" for k in sorted(args))
        return f"{tool_name}:{suffix}"

    def execute_tool(
        self,
        tool_name: str,
        raw_args: Optional[dict[str, Any]] = None,
        *,
        use_cache: bool = True,
    ) -> ExecutedToolRecord:
        """Validate tool & parameters against allow-list, then inspect hardware safely."""
        spec, clean_args = validate_tool_invocation(tool_name, raw_args)
        key = self._cache_key(spec.name, clean_args)

        if use_cache:
            cached = self.memory.get_cached(key)
            if cached is not None:
                return ExecutedToolRecord(
                    tool_name=spec.name,
                    args=clean_args,
                    command_executed=["cache://session_memory", key],
                    status="cached",
                    from_cache=True,
                    output=cached,
                )

        if spec.name == "get_cpu_info":
            record = self._exec_cpu(clean_args)
        elif spec.name == "get_memory_summary":
            record = self._exec_memory_summary(clean_args)
        elif spec.name == "get_memory_topology":
            record = self._exec_memory_topology(clean_args)
        elif spec.name == "get_block_devices":
            record = self._exec_block_devices(clean_args)
        elif spec.name == "get_gpu_info":
            record = self._exec_gpu_info(clean_args)
        elif spec.name == "get_system_board_info":
            record = self._exec_board_info(clean_args)
        else:  # pragma: no cover - guarded by validate_tool_invocation
            raise ValueError(f"Unhandled tool: {spec.name}")

        if record.status in ("ok", "fallback"):
            self.memory.put_cached(key, record.output)
        return record

    def _exec_cpu(self, args: dict[str, Any]) -> ExecutedToolRecord:
        fx = self._read_fixture("lscpu.txt")
        if fx is not None:
            return ExecutedToolRecord(
                tool_name="get_cpu_info",
                args=args,
                command_executed=["lscpu"],
                status="ok",
                from_cache=False,
                output=parse_lscpu(fx),
            )

        res = self._run_cmd(["lscpu"])
        if res.returncode == 0 and res.stdout.strip():
            return ExecutedToolRecord(
                tool_name="get_cpu_info",
                args=args,
                command_executed=res.command,
                status="ok",
                from_cache=False,
                output=parse_lscpu(res.stdout),
            )

        proc_cpu = self._read_fixture("proc_cpuinfo.txt")
        if proc_cpu is None and Path("/proc/cpuinfo").is_file():
            proc_cpu = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
        if proc_cpu:
            return ExecutedToolRecord(
                tool_name="get_cpu_info",
                args=args,
                command_executed=["read", "/proc/cpuinfo"],
                status="fallback",
                from_cache=False,
                output=parse_proc_cpuinfo(proc_cpu),
            )

        return ExecutedToolRecord(
            tool_name="get_cpu_info",
            args=args,
            command_executed=res.command,
            status="error",
            from_cache=False,
            output={"error": res.stderr or "CPU inspection unavailable on this host."},
        )

    def _exec_memory_summary(self, args: dict[str, Any]) -> ExecutedToolRecord:
        fx = self._read_fixture("free_b.txt")
        if fx is not None:
            return ExecutedToolRecord(
                tool_name="get_memory_summary",
                args=args,
                command_executed=["free", "-b"],
                status="ok",
                from_cache=False,
                output=parse_free_bytes(fx),
            )

        res = self._run_cmd(["free", "-b"])
        if res.returncode == 0 and res.stdout.strip():
            return ExecutedToolRecord(
                tool_name="get_memory_summary",
                args=args,
                command_executed=res.command,
                status="ok",
                from_cache=False,
                output=parse_free_bytes(res.stdout),
            )

        proc_mem = self._read_fixture("proc_meminfo.txt")
        if proc_mem is None and Path("/proc/meminfo").is_file():
            proc_mem = Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore")
        if proc_mem:
            return ExecutedToolRecord(
                tool_name="get_memory_summary",
                args=args,
                command_executed=["read", "/proc/meminfo"],
                status="fallback",
                from_cache=False,
                output=parse_proc_meminfo(proc_mem),
            )

        return ExecutedToolRecord(
            tool_name="get_memory_summary",
            args=args,
            command_executed=res.command,
            status="error",
            from_cache=False,
            output={"error": res.stderr or "Memory summary unavailable."},
        )

    def _exec_memory_topology(self, args: dict[str, Any]) -> ExecutedToolRecord:
        include_empty = bool(args.get("include_empty_slots", True))

        # Fixture simulation supports both privileged dmidecode and unprivileged fallback testing
        fx_root = self._fixture_root()
        if fx_root is not None:
            if not self.settings.simulate_no_root:
                fx_dmi = self._read_fixture("dmidecode_memory.txt")
                if fx_dmi:
                    return ExecutedToolRecord(
                        tool_name="get_memory_topology",
                        args=args,
                        command_executed=["sudo", "-n", "/usr/sbin/dmidecode", "-t", "memory"],
                        status="ok",
                        from_cache=False,
                        output=parse_dmidecode_memory(fx_dmi, include_empty_slots=include_empty),
                    )
            mem_fx = self._exec_memory_summary({})
            fallback = build_unprivileged_memory_fallback(
                proc_meminfo_path=fx_root / "proc_meminfo.txt",
                free_output=mem_fx.output if mem_fx.status in ("ok", "fallback") else None,
                reason="dmidecode permission denied (simulated unprivileged user without sudoers rule).",
            )
            return ExecutedToolRecord(
                tool_name="get_memory_topology",
                args=args,
                command_executed=["read", "/proc/meminfo"],
                status="fallback",
                from_cache=False,
                output=fallback,
            )

        if not self.settings.simulate_no_root:
            # Prefer direct dmidecode if already permitted, else scoped non-interactive sudo -n
            dmi_cmd = ["dmidecode", "-t", "memory"] if self.capabilities.running_as_root else ["sudo", "-n", "dmidecode", "-t", "memory"]
            res = self._run_cmd(dmi_cmd)
            if res.returncode == 0 and "Memory Device" in res.stdout:
                return ExecutedToolRecord(
                    tool_name="get_memory_topology",
                    args=args,
                    command_executed=res.command,
                    status="ok",
                    from_cache=False,
                    output=parse_dmidecode_memory(res.stdout, include_empty_slots=include_empty),
                )
            reason = res.stderr.strip() or "dmidecode requires root or /etc/sudoers.d/hw-assistant."
        else:
            reason = "dmidecode disabled (unprivileged non-root mode)."

        mem_sum = self._exec_memory_summary({})
        fallback = build_unprivileged_memory_fallback(
            free_output=mem_sum.output if mem_sum.status in ("ok", "fallback") else None,
            reason=reason,
        )
        return ExecutedToolRecord(
            tool_name="get_memory_topology",
            args=args,
            command_executed=["read", "/proc/meminfo"],
            status="fallback",
            from_cache=False,
            output=fallback,
        )

    def _exec_block_devices(self, args: dict[str, Any]) -> ExecutedToolRecord:
        device_name = args.get("device_name")
        cmd = ["lsblk", "-J", "-o", "NAME,SIZE,TYPE,MOUNTPOINT,MODEL,ROTA,TRAN"]
        if device_name:
            cmd.append(f"/dev/{device_name}")

        fx = self._read_fixture("lsblk.json")
        if fx is not None:
            return ExecutedToolRecord(
                tool_name="get_block_devices",
                args=args,
                command_executed=cmd,
                status="ok",
                from_cache=False,
                output=parse_lsblk_json(fx, device_name=device_name),
            )

        res = self._run_cmd(cmd)
        if res.returncode == 0 and res.stdout.strip():
            return ExecutedToolRecord(
                tool_name="get_block_devices",
                args=args,
                command_executed=res.command,
                status="ok",
                from_cache=False,
                output=parse_lsblk_json(res.stdout, device_name=device_name),
            )

        return ExecutedToolRecord(
            tool_name="get_block_devices",
            args=args,
            command_executed=res.command,
            status="error",
            from_cache=False,
            output={"error": res.stderr or "lsblk failed or missing."},
        )

    def _exec_gpu_info(self, args: dict[str, Any]) -> ExecutedToolRecord:
        fx_lspci = self._read_fixture("lspci_vmm.txt")
        fx_smi = self._read_fixture("nvidia_smi.txt")
        if fx_lspci is not None:
            return ExecutedToolRecord(
                tool_name="get_gpu_info",
                args=args,
                command_executed=["lspci", "-vmm"] + (["nvidia-smi"] if fx_smi else []),
                status="ok",
                from_cache=False,
                output=parse_lspci_vmm(fx_lspci, nvidia_smi_stdout=fx_smi),
            )

        res = self._run_cmd(["lspci", "-vmm"])
        smi_stdout: Optional[str] = None
        if self.capabilities.available_binaries.get("nvidia-smi"):
            smi_res = self._run_cmd(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,driver_version",
                    "--format=csv,noheader,nounits",
                ]
            )
            if smi_res.returncode == 0 and smi_res.stdout.strip():
                smi_stdout = smi_res.stdout

        if res.returncode == 0 and res.stdout.strip():
            return ExecutedToolRecord(
                tool_name="get_gpu_info",
                args=args,
                command_executed=res.command,
                status="ok",
                from_cache=False,
                output=parse_lspci_vmm(res.stdout, nvidia_smi_stdout=smi_stdout),
            )

        if smi_stdout:
            return ExecutedToolRecord(
                tool_name="get_gpu_info",
                args=args,
                command_executed=["nvidia-smi"],
                status="fallback",
                from_cache=False,
                output=parse_lspci_vmm("", nvidia_smi_stdout=smi_stdout),
            )

        return ExecutedToolRecord(
            tool_name="get_gpu_info",
            args=args,
            command_executed=res.command,
            status="error",
            from_cache=False,
            output={"error": res.stderr or "GPU inspection tools (lspci / nvidia-smi) unavailable."},
        )

    def _exec_board_info(self, args: dict[str, Any]) -> ExecutedToolRecord:
        fx_root = self._fixture_root()
        if fx_root is not None:
            if not self.settings.simulate_no_root:
                fx_board = self._read_fixture("dmidecode_baseboard.txt")
                if fx_board:
                    return ExecutedToolRecord(
                        tool_name="get_system_board_info",
                        args=args,
                        command_executed=["sudo", "-n", "/usr/sbin/dmidecode", "-t", "baseboard"],
                        status="ok",
                        from_cache=False,
                        output=parse_dmidecode_baseboard(fx_board),
                    )
            sys_root = fx_root / "sys_dmi"
            if sys_root.exists():
                data = read_sys_dmi_fields(sys_root)
                data["source"] = "/sys/class/dmi/id"
                return ExecutedToolRecord(
                    tool_name="get_system_board_info",
                    args=args,
                    command_executed=["read", "/sys/class/dmi/id/*"],
                    status="fallback",
                    from_cache=False,
                    output=data,
                )

        if not self.settings.simulate_no_root:
            dmi_cmd = ["dmidecode", "-t", "baseboard"] if self.capabilities.running_as_root else ["sudo", "-n", "dmidecode", "-t", "baseboard"]
            res = self._run_cmd(dmi_cmd)
            if res.returncode == 0 and res.stdout.strip():
                return ExecutedToolRecord(
                    tool_name="get_system_board_info",
                    args=args,
                    command_executed=res.command,
                    status="ok",
                    from_cache=False,
                    output=parse_dmidecode_baseboard(res.stdout),
                )

        sys_data = read_sys_dmi_fields()
        if any(sys_data.values()):
            sys_data["source"] = "/sys/class/dmi/id"
            return ExecutedToolRecord(
                tool_name="get_system_board_info",
                args=args,
                command_executed=["read", "/sys/class/dmi/id/*"],
                status="fallback",
                from_cache=False,
                output=sys_data,
            )

        return ExecutedToolRecord(
            tool_name="get_system_board_info",
            args=args,
            command_executed=["read", "/sys/class/dmi/id/*"],
            status="error",
            from_cache=False,
            output={"error": "System board DMI information unavailable on this host."},
        )
