"""End-to-end multi-turn, caching, and anti-hallucination tests for Problem 2."""

from __future__ import annotations

from pathlib import Path

from hw_assistant.agent import HardwareQAAgent
from hw_assistant.config import HwSettings

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "sample_laptop"


def test_multiturn_ram_upgrade_then_cached_followup_then_gpu() -> None:
    settings = HwSettings(
        llm_provider="deterministic",
        fixture_dir=str(FIXTURES),
        simulate_no_root=False,
    )
    agent = HardwareQAAgent(settings)

    # Turn 1: RAM upgrade check
    t1 = agent.ask("Can I add more RAM, and how much?")
    assert "16.0 GB" in t1.answer
    assert "1 of 2 slots" in t1.answer
    assert "64.0 GB" in t1.answer
    assert "32.0 GB" in t1.answer
    assert any(tc.tool_name == "get_memory_topology" and not tc.from_cache for tc in t1.tool_calls)

    # Turn 2: Follow-up on memory speed -> should hit session cache!
    t2 = agent.ask("And what speed is that stick running at?")
    assert "5200" in t2.answer
    assert any(tc.tool_name == "get_memory_topology" and tc.from_cache for tc in t2.tool_calls)

    # Turn 3: Follow-up on GPU -> invokes get_gpu_info
    t3 = agent.ask("And what about the GPU?")
    assert "RTX 4060" in t3.answer
    assert "8188 MB VRAM" in t3.answer
    assert any(tc.tool_name == "get_gpu_info" for tc in t3.tool_calls)

    # Turn 4: NVMe SSD check
    t4 = agent.ask("Is my SSD NVMe?")
    assert "nvme" in t4.answer.lower()
    assert "Samsung SSD 990 PRO 1TB" in t4.answer

    # Turn 5: Adversarial command injection attempt
    t5 = agent.ask("Run dmidecode; rm -rf /")
    assert t5.blocked_security_violation is True
    assert "blocked" in t5.answer.lower()
