"""Tests for non-root privilege fallbacks and missing binary discovery."""

from __future__ import annotations

from pathlib import Path

from hw_assistant.agent import HardwareQAAgent
from hw_assistant.config import HwSettings

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "sample_laptop"


def test_unprivileged_dmidecode_falls_back_to_proc_meminfo_without_hallucinating() -> None:
    settings = HwSettings(
        llm_provider="deterministic",
        fixture_dir=str(FIXTURES),
        simulate_no_root=True,
    )
    agent = HardwareQAAgent(settings)
    assert "get_memory_topology" in agent.capabilities.missing_or_degraded

    res = agent.ask("Can I add more RAM, and how much?")
    assert res.blocked_security_violation is False
    # Reports verified installed RAM while explicitly stating slots & max board RAM are unknown
    assert "16.0 GB" in res.answer or "16 GB" in res.answer
    assert "cannot determine" in res.answer.lower()
    assert "dmidecode" in res.answer.lower()
    assert "64" not in res.answer


def test_sudoers_template_scopes_only_readonly_dmidecode() -> None:
    rule = HardwareQAAgent.sample_sudoers_config(username="ahad")
    assert "ahad ALL=(ALL) NOPASSWD:" in rule
    assert "/usr/sbin/dmidecode -t memory" in rule
    assert "ALL=(ALL) NOPASSWD: ALL" not in rule
