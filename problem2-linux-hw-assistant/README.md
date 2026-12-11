# Problem 2: Local Linux Hardware Q&A Assistant (`hw-qa`)

Privacy-first local Linux CLI assistant that inspects real hardware telemetry via **strictly allow-listed, read-only system tools** (`shell=False`) and answers natural-language hardware questions without hallucinating.

## Security & Design Highlights
- **Allow-Listed Execution (`src/hw_assistant/safety.py`)**: LLM never generates bash commands. Every tool maps to an immutable binary/flag spec, validates scalar parameters against strict regex/Pydantic schemas, enforces `shell=False` (`execve`) and a 5s timeout, and rejects metacharacters (`;`, `&&`, `|`, `..`).
- **Least-Privilege Permissions (`src/hw_assistant/privileges.py`)**: Refuses to require running the agent as root; supports scoped `/etc/sudoers.d/hw-assistant` rules (`NOPASSWD: /usr/sbin/dmidecode -t memory`) and falls back gracefully to `/proc/meminfo`, `/proc/cpuinfo`, and `/sys/class/dmi/id/*` while explicitly stating missing fields (`"I cannot determine..."`).
- **Deterministic Normalization (`src/hw_assistant/parsers.py`)**: Parses `lscpu`, `lsblk -J`, `free -b`, `dmidecode`, `lspci -vmm`, and `nvidia-smi` into typed JSON.
- **Dynamic Tool Discovery & Multi-Turn Cache (`discovery.py`, `memory.py`)**: Probes `shutil.which()` at startup, registers only available tools, and caches hardware telemetry for instant follow-up resolution (*"and what about the GPU?"*).
- **Local Offline Privacy**: Runs on local **Ollama (`qwen2.5:3b`)** by default, with optional `--provider gemini` cloud mode and `--provider deterministic` zero-LLM mode.

## Quick Usage
```bash
cd problem2-linux-hw-assistant
pip install -r requirements.txt && pip install -e .

# Live Linux host (with local Ollama qwen2.5:3b)
hw-qa capabilities
hw-qa chat --provider ollama

# Fixture mode (testable on any OS, including non-root simulation)
hw-qa chat --provider deterministic --fixture-dir fixtures/sample_laptop
hw-qa ask "Can I add more RAM, and how much?" --fixture-dir fixtures/sample_laptop --simulate-no-root
```

## Run in Real Linux Docker Container
```bash
docker build -t hw-assistant-linux .
docker run -it --rm hw-assistant-linux chat --provider deterministic
```

## Tests
```bash
pytest -v
```
