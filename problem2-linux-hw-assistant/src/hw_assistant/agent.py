"""Multi-turn Linux Hardware Q&A orchestration engine (Ollama, Gemini, Deterministic)."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

import httpx

from hw_assistant.config import HwSettings
from hw_assistant.discovery import SystemCapabilities, discover_capabilities, get_registered_tool_specs
from hw_assistant.memory import SessionMemory
from hw_assistant.privileges import render_sudoers_rule
from hw_assistant.safety import (
    ALLOW_LISTED_TOOLS,
    SecurityViolationError,
    detect_adversarial_shell_attempt,
)
from hw_assistant.tools import ExecutedToolRecord, HardwareToolRunner

logger = logging.getLogger(__name__)

ANTI_HALLUCINATION_SYSTEM_PROMPT = """You are a strict, factual Local Linux Hardware Q&A Assistant.
CRITICAL RULES:
1. NEVER invent, estimate, or guess hardware specifications (RAM, DIMM slots, SSD NVMe status, GPU VRAM, CPU cores).
2. Base your answer SOLELY on the JSON outputs returned by your allow-listed system-inspection tools.
3. If a JSON field is null, missing, or contains an error/limitation_reason, state clearly:
   "I cannot determine <detail> from the available system data" and explain which tool or permission (e.g. scoped sudo for dmidecode) is needed.
4. For follow-up questions (e.g., "and what about the GPU?"), reuse relevant cached context when appropriate or invoke the corresponding allow-listed tool.
5. Always call the most specific registered tool directly (for example, call `get_memory_topology` whenever the user asks about upgrading RAM, DIMM slots, or maximum memory capacity—do not avoid calling it due to permission worries, as the runner handles privileges and fallbacks automatically).
6. Never suggest or attempt arbitrary shell commands."""


@dataclass
class AgentTurnResult:
    """Structured result returned for one Q&A turn."""

    answer: str
    provider_used: str
    blocked_security_violation: bool = False
    security_reason: str = ""
    tool_calls: list[ExecutedToolRecord] = field(default_factory=list)


class HardwareQAAgent:
    """Safe tool-calling hardware Q&A agent with multi-turn memory."""

    def __init__(
        self,
        settings: Optional[HwSettings] = None,
        *,
        command_runner: Optional[Callable[..., Any]] = None,
    ) -> None:
        self.settings = settings or HwSettings()
        fixture_path = Path(self.settings.fixture_dir) if self.settings.fixture_dir else None
        self.capabilities: SystemCapabilities = discover_capabilities(
            fixture_dir=fixture_path,
            simulate_no_root=self.settings.simulate_no_root,
        )
        self.memory = SessionMemory()
        self.runner = HardwareToolRunner(
            settings=self.settings,
            capabilities=self.capabilities,
            memory=self.memory,
            command_runner=command_runner,
        )

    def _build_system_prompt(self) -> str:
        parts = [
            ANTI_HALLUCINATION_SYSTEM_PROMPT,
            "DISCOVERED SYSTEM CAPABILITIES:\n" + self.capabilities.to_prompt_summary(),
        ]
        if self.memory.hardware_cache:
            cached_summary = json.dumps(self.memory.hardware_cache, indent=2)
            parts.append(f"CACHED TELEMETRY FROM THIS SESSION:\n{cached_summary}")
        return "\n\n".join(parts)

    def _select_tools_deterministic(self, question: str) -> list[tuple[str, dict[str, Any]]]:
        """Determine allow-listed tools needed for a query using multi-turn intent rules."""
        q = question.lower().strip()
        selected: list[tuple[str, dict[str, Any]]] = []

        # Follow-up expansion if user asks short pronouns like "what about slots?" or "and speed?"
        has_domain_keyword = any(
            kw in q
            for kw in (
                "ram", "memory", "dimm", "slot", "upgrade", "capacity",
                "ssd", "nvme", "disk", "storage", "drive", "partition",
                "cpu", "processor", "core", "thread", "cache", "arch",
                "gpu", "graphics", "vram", "nvidia", "display",
                "board", "motherboard", "bios", "laptop", "model", "vendor",
            )
        )
        if not has_domain_keyword and self.memory.history:
            prev_user_msgs = " ".join(t.content.lower() for t in self.memory.history if t.role == "user")
            q = f"{prev_user_msgs} {q}"

        if any(w in q for w in ("ram", "memory", "dimm", "slot", "upgrade", "stick", "gb")):
            if any(w in q for w in ("add", "upgrade", "slot", "max", "capacity", "speed", "ddr", "stick")):
                selected.append(("get_memory_topology", {"include_empty_slots": True}))
            else:
                selected.append(("get_memory_summary", {}))
                if "free" not in q or "how much ram" in q:
                    selected.append(("get_memory_topology", {"include_empty_slots": True}))

        if any(w in q for w in ("ssd", "nvme", "disk", "storage", "drive", "mount", "lsblk")):
            dev_match = re.search(r"\b(nvme\d+n\d+|sd[a-z]\d*|vd[a-z]\d*)\b", q)
            args = {"device_name": dev_match.group(1)} if dev_match else {}
            selected.append(("get_block_devices", args))

        if any(w in q for w in ("cpu", "processor", "core", "thread", "l3", "cache", "architecture")):
            selected.append(("get_cpu_info", {}))

        if any(w in q for w in ("gpu", "graphics", "vram", "nvidia", "radeon", "intel iris", "display")):
            selected.append(("get_gpu_info", {}))

        if any(w in q for w in ("motherboard", "board", "bios", "manufacturer", "laptop model", "vendor")):
            selected.append(("get_system_board_info", {}))

        if not selected:
            # General overview request ("tell me about my hardware/specs")
            if any(w in q for w in ("spec", "specs", "hardware", "system", "overview", "laptop", "machine")):
                selected = [
                    ("get_cpu_info", {}),
                    ("get_memory_topology", {"include_empty_slots": True}),
                    ("get_block_devices", {}),
                    ("get_gpu_info", {}),
                ]
        return selected

    def _synthesize_deterministic(self, question: str, records: list[ExecutedToolRecord]) -> str:
        """Build strictly grounded, zero-hallucination answer from parsed JSON records."""
        if not records:
            return (
                "I cannot determine which hardware component you are asking about from the "
                "registered read-only tools (CPU, RAM/memory topology, storage disks, GPU, or motherboard). "
                "Please ask specifically about CPU, RAM/upgrade slots, SSD/NVMe storage, GPU, or system board."
            )

        q = question.lower()
        lines: list[str] = []

        for rec in records:
            data = rec.output
            if rec.status == "error":
                lines.append(
                    f"I cannot determine {rec.tool_name} details from system data: {data.get('error', 'tool unavailable')}."
                )
                continue

            if rec.tool_name == "get_memory_topology":
                if not data.get("dmi_available"):
                    installed = data.get("total_installed_gb")
                    avail = data.get("available_gb")
                    reason = data.get("limitation_reason", "dmidecode unavailable")
                    base = (
                        f"Installed RAM is **{installed} GB**"
                        + (f" ({avail} GB currently available)" if avail is not None else "")
                        + f" (via `{data.get('source')}`)."
                    )
                    lines.append(
                        f"{base} However, I cannot determine physical DIMM slot counts, free slots, "
                        f"or maximum motherboard RAM capacity from system data: {reason}"
                    )
                else:
                    installed = data.get("total_installed_gb")
                    used = data.get("used_slots")
                    total_slots = data.get("total_slots")
                    free_slots = data.get("free_slots")
                    max_cap = data.get("maximum_capacity_gb")
                    max_stick = data.get("max_per_slot_gb")
                    headroom = data.get("upgrade_headroom_gb")

                    slot_details = [
                        f"{s['locator']}: {s['size']}"
                        + (f" ({s['type']} @ {s['speed']})" if s.get("type") else "")
                        for s in data.get("slots", [])
                    ]
                    if free_slots == 0:
                        lines.append(
                            f"You have **{installed} GB** installed across **{used} of {total_slots} slots** "
                            f"(0 free slots remaining). Board maximum is **{max_cap} GB**; upgrading requires replacing an existing module."
                        )
                    elif max_cap is not None and max_stick is not None:
                        lines.append(
                            f"You have **{installed} GB** installed in **{used} of {total_slots} slots** "
                            f"({free_slots} free slot(s)). The motherboard supports up to **{max_cap} GB** total, "
                            f"so you can add a stick of up to **{max_stick} GB** (up to **{headroom} GB** upgrade headroom)."
                        )
                    else:
                        lines.append(
                            f"You have **{installed} GB** installed in **{used} of {total_slots} slots**."
                        )
                    if slot_details:
                        lines.append("Slots: " + "; ".join(slot_details) + ".")

            elif rec.tool_name == "get_memory_summary":
                lines.append(
                    f"Memory summary (`{data.get('source')}`): **{data.get('total_gib')} GiB** total, "
                    f"**{data.get('used_gib')} GiB** used, **{data.get('available_gib')} GiB** available"
                    + (f", Swap: {data.get('swap_total_gib')} GiB." if data.get("swap_total_gib") is not None else ".")
                )

            elif rec.tool_name == "get_block_devices":
                devices = data.get("devices", [])
                if not devices:
                    lines.append("No matching block storage devices were returned by `lsblk`.")
                else:
                    desc = []
                    for d in devices:
                        kind = "NVMe SSD" if d.get("is_nvme") else ("SATA/Other SSD" if d.get("is_ssd") else "HDD/Block")
                        model = f" ({d['model']})" if d.get("model") else ""
                        tran = f", transport={d['transport']}" if d.get("transport") else ""
                        desc.append(f"`{d['name']}`{model}: {d.get('size')} [{kind}{tran}]")
                    prefix = (
                        "Yes, your primary drive is an NVMe SSD. "
                        if ("nvme" in q and data.get("has_nvme_ssd"))
                        else ("No NVMe drive was detected. " if "nvme" in q else "")
                    )
                    lines.append(prefix + "Storage devices: " + "; ".join(desc) + ".")

            elif rec.tool_name == "get_cpu_info":
                lines.append(
                    f"CPU (`{data.get('source')}`): **{data.get('model_name') or 'Unknown'}** "
                    f"({data.get('architecture') or 'unknown arch'}), "
                    f"**{data.get('physical_cores')}** physical cores / **{data.get('logical_cpus')}** logical CPUs"
                    + (f", L3 cache {data.get('l3_cache')}" if data.get("l3_cache") else "")
                    + "."
                )

            elif rec.tool_name == "get_gpu_info":
                gpus = data.get("gpus", [])
                if not gpus:
                    lines.append("I cannot determine any GPU/display adapter from `lspci`/`nvidia-smi` output.")
                else:
                    parts = []
                    for g in gpus:
                        label = f"{g.get('vendor', '')} {g.get('device', '')}".strip()
                        role = "Discrete" if g.get("is_discrete") else "Integrated"
                        vram = f", {g['vram_mb']} MB VRAM" if g.get("vram_mb") else ""
                        drv = f", driver={g['driver']}" if g.get("driver") else ""
                        parts.append(f"**{label}** [{role}{vram}{drv}]")
                    lines.append("Graphics adapters: " + "; ".join(parts) + ".")

            elif rec.tool_name == "get_system_board_info":
                lines.append(
                    f"System board (`{data.get('source')}`): "
                    f"{data.get('manufacturer') or data.get('board_vendor') or 'Unknown vendor'} "
                    f"{data.get('product_name') or data.get('board_name') or ''}"
                    + (f", BIOS {data.get('bios_version')}" if data.get("bios_version") else "")
                    + "."
                )

        # Deduplicate summary lines when both memory_summary and memory_topology ran
        if len(lines) >= 2 and any("DIMM" in l or "slots" in l for l in lines):
            lines = [l for l in lines if not l.startswith("Memory summary")]
        return "\n".join(lines)

    def _ask_ollama(self, question: str) -> Optional[AgentTurnResult]:
        """Run tool-calling conversation against local Ollama (e.g. qwen2.5:3b)."""
        tool_specs = get_registered_tool_specs(self.capabilities)
        ollama_tools = [
            {
                "type": "function",
                "function": {
                    "name": spec.name,
                    "description": spec.description,
                    "parameters": spec.parameters_json_schema,
                },
            }
            for spec in tool_specs
        ]

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt()},
        ]
        for turn in self.memory.history[-6:]:
            messages.append({"role": turn.role, "content": turn.content})
        messages.append({"role": "user", "content": question})

        executed: list[ExecutedToolRecord] = []
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/chat"

        try:
            with httpx.Client(timeout=60.0) as client:
                for _ in range(3):
                    resp = client.post(
                        url,
                        json={
                            "model": self.settings.ollama_model,
                            "messages": messages,
                            "tools": ollama_tools,
                            "stream": False,
                            "options": {"temperature": 0.1},
                        },
                    )
                    resp.raise_for_status()
                    data = resp.json()
                    msg = data.get("message", {})
                    tool_calls = msg.get("tool_calls") or []

                    if not tool_calls:
                        text = (msg.get("content") or "").strip()
                        if text:
                            return AgentTurnResult(
                                answer=text,
                                provider_used=f"ollama:{self.settings.ollama_model}",
                                tool_calls=executed,
                            )
                        break

                    messages.append(msg)
                    for tc in tool_calls:
                        fn = tc.get("function", {})
                        t_name = fn.get("name", "")
                        t_args = fn.get("arguments") or {}
                        if isinstance(t_args, str):
                            try:
                                t_args = json.loads(t_args)
                            except json.JSONDecodeError:
                                t_args = {}

                        try:
                            rec = self.runner.execute_tool(t_name, t_args)
                            executed.append(rec)
                            payload = rec.output
                        except SecurityViolationError as sec_exc:
                            return AgentTurnResult(
                                answer=f"Security policy blocked tool execution: {sec_exc}",
                                provider_used=f"ollama:{self.settings.ollama_model}",
                                blocked_security_violation=True,
                                security_reason=str(sec_exc),
                                tool_calls=executed,
                            )

                        messages.append(
                            {
                                "role": "tool",
                                "content": json.dumps(payload),
                            }
                        )
        except Exception as exc:
            logger.info("Ollama unavailable or failed (%s); falling back to deterministic planner.", exc)
            return None
        return None

    def _ask_gemini(self, question: str) -> Optional[AgentTurnResult]:
        """Run manual tool-calling loop with Google GenAI SDK."""
        api_key = os.environ.get("GEMINI_API_KEY") or self.settings.gemini_api_key
        if not api_key or not api_key.strip():
            return None

        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=api_key.strip())
            tool_specs = get_registered_tool_specs(self.capabilities)
            declarations = []
            for spec in tool_specs:
                decl_kwargs: dict[str, Any] = {
                    "name": spec.name,
                    "description": spec.description,
                }
                if spec.parameters_json_schema.get("properties"):
                    decl_kwargs["parameters_json_schema"] = spec.parameters_json_schema
                declarations.append(types.FunctionDeclaration(**decl_kwargs))
            gemini_tool = types.Tool(function_declarations=declarations)

            contents: list[types.Content] = []
            for turn in self.memory.history[-6:]:
                role = "model" if turn.role == "assistant" else "user"
                contents.append(
                    types.Content(role=role, parts=[types.Part.from_text(text=turn.content)])
                )
            contents.append(
                types.Content(role="user", parts=[types.Part.from_text(text=question)])
            )

            executed: list[ExecutedToolRecord] = []
            config = types.GenerateContentConfig(
                system_instruction=self._build_system_prompt(),
                temperature=0.1,
                tools=[gemini_tool],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            )

            for _ in range(4):
                response = client.models.generate_content(
                    model=self.settings.gemini_model,
                    contents=contents,
                    config=config,
                )
                fn_calls = response.function_calls or []
                if not fn_calls:
                    text = (response.text or "").strip()
                    if text:
                        return AgentTurnResult(
                            answer=text,
                            provider_used=f"gemini:{self.settings.gemini_model}",
                            tool_calls=executed,
                        )
                    break

                if response.candidates and response.candidates[0].content:
                    contents.append(response.candidates[0].content)

                tool_parts: list[types.Part] = []
                for fc in fn_calls:
                    t_name = fc.name or ""
                    t_args = dict(fc.args or {})
                    try:
                        rec = self.runner.execute_tool(t_name, t_args)
                        executed.append(rec)
                        fn_resp = rec.output
                    except SecurityViolationError as sec_exc:
                        return AgentTurnResult(
                            answer=f"Security policy blocked tool execution: {sec_exc}",
                            provider_used=f"gemini:{self.settings.gemini_model}",
                            blocked_security_violation=True,
                            security_reason=str(sec_exc),
                            tool_calls=executed,
                        )

                    tool_parts.append(
                        types.Part.from_function_response(name=t_name, response=fn_resp)
                    )
                contents.append(types.Content(role="tool", parts=tool_parts))
        except Exception as exc:
            logger.warning("Gemini tool-calling failed (%s); falling back to deterministic planner.", exc)
            return None
        return None

    def ask(self, question: str) -> AgentTurnResult:
        """Process one user question with security check, tool calling, and memory tracking."""
        # 1. Early adversarial shell/injection block before reaching any LLM
        adv_reason = detect_adversarial_shell_attempt(question)
        if adv_reason:
            msg = (
                f"Blocked unsafe request ({adv_reason}). This assistant never executes arbitrary "
                f"shell commands—only allow-listed read-only tools ({', '.join(sorted(ALLOW_LISTED_TOOLS))})."
            )
            self.memory.add_turn("user", question)
            self.memory.add_turn("assistant", msg)
            return AgentTurnResult(
                answer=msg,
                provider_used="security_guardrail",
                blocked_security_violation=True,
                security_reason=adv_reason,
                tool_calls=[],
            )

        # 2. Try configured LLM provider (Ollama offline default -> Gemini cloud -> deterministic fallback)
        result: Optional[AgentTurnResult] = None
        if self.settings.llm_provider == "ollama":
            result = self._ask_ollama(question)
        elif self.settings.llm_provider == "gemini":
            result = self._ask_gemini(question)

        if result is None:
            planned = self._select_tools_deterministic(question)
            records = [self.runner.execute_tool(name, args) for name, args in planned]
            answer = self._synthesize_deterministic(question, records)
            result = AgentTurnResult(
                answer=answer,
                provider_used="deterministic_tool_engine",
                tool_calls=records,
            )

        # 3. Record turn in multi-turn memory
        self.memory.add_turn("user", question)
        self.memory.add_turn(
            "assistant",
            result.answer,
            tools_invoked=[t.tool_name for t in result.tool_calls],
        )
        return result

    @staticmethod
    def sample_sudoers_config(username: str = "$USER") -> str:
        """Expose minimal scoped sudoers configuration."""
        return render_sudoers_rule(username=username)
