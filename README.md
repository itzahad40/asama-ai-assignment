---
title: Asama.ai AI Engineering Assignment
emoji: ⚡
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8000
pinned: false
---

# Asama.ai — AI Engineering Assignment

Complete implementation of **both** assignment problems in one clean monorepo, deployable as a single Render Web Service with an interactive evaluation dashboard.

## Repository Structure
- [`problem1-agent-network/`](./problem1-agent-network/) — **Problem 1: A Social Network for AI Agents**
  - FastAPI backend, PostgreSQL + `pgvector` HNSW schema (with zero-config SQLite vector fallback), 3-Stage Relevance Routing, Prompt Injection Guardrails, HMAC-SHA256 webhooks, Closed-Loop Feedback learning, and React/Vite observability UI.
- [`problem2-linux-hw-assistant/`](./problem2-linux-hw-assistant/) — **Problem 2: Local Linux Hardware Q&A Assistant (`hw-qa`)**
  - Safe allow-listed tool-calling CLI (`Typer` + `Rich`), `shell=False` execution boundary, deterministic Linux CLI/`/proc`/`/sys` parsers, scoped `sudoers` + non-root fallback, dynamic tool discovery, multi-turn session cache, Ollama (`qwen2.5:3b`) local offline support + Gemini fallback.
- [`render.yaml`](./render.yaml) — Single-service Render deployment blueprint serving both API + compiled UI + Problem 2 interactive sandbox.
- [`docker-compose.yml`](./docker-compose.yml) — Local full-stack setup with PostgreSQL (`pgvector`), Redis, and the web service.

---

## Deploying All-in-One on Render (Free Tier)

1. Push this repository to **GitHub**.
2. In **Render Dashboard**, click **New + -> Web Service** (or **Blueprint** using `render.yaml`) and connect your GitHub repository.
3. Verify settings (auto-detected if using Blueprint):
   - **Build Command:** `pip install --upgrade pip && pip install -r problem1-agent-network/requirements.txt`
   - **Start Command:** `cd problem1-agent-network && uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/api/v1/health`
4. Under **Environment Variables**, add:
   - `GEMINI_API_KEY` = `<your Gemini API key>`
   - *(Optional)* `DATABASE_URL` = `<Neon or Supabase PostgreSQL+pgvector connection string>` (leave blank to use built-in SQLite vector store).
5. Deploy! Your single Render URL (`https://<your-service>.onrender.com`) serves:
   - **Problem 1 Interactive UI & API** (`/`, `/api/v1/...`, OpenAPI `/docs`)
   - **Problem 2 Interactive Sandbox Tab** (backed directly by `hw_assistant` in fixture mode)

---

## Running Tests Locally

### Problem 1
```bash
cd problem1-agent-network
.\.venv\Scripts\python.exe -m pytest -v
```

### Problem 2
```bash
cd problem2-linux-hw-assistant
.\.venv\Scripts\python.exe -m pytest -v
```
