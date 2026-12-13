# AGENTS.md

This repository is optimized for LLM coding agents (Grok Build, Claude, Cursor, Aider, etc.).

**Primary entry point for agents:**

→ **[docs/LLM_AGENT_GUIDE.md](docs/LLM_AGENT_GUIDE.md)**

This guide is the single source of truth and contains:
- Project architecture and philosophy (registry pattern, graceful degradation, PII-first)
- Recommended patterns for extending the system (new Analyzer, new LLM provider, new dashboard component, new API endpoint)
- Playbooks for common tasks (adding Fas X feature, evaluation, fine-tuning)
- Coding standards, security rules, and what to do / NOT to do
- Swedish localization and call-center domain specifics

**Also read:**
- `STRATEGY.md` – Product strategy anchor
- `docs/ROADMAP.md` – Current maturity and completed features
- `docs/DECISION_REPORT_2026-07-17.md` / `docs/PILOT_RUNBOOK.md` – Pilot go/no-go and ops policy
- `README.md` – Quickstart and overview
- `SECURITY.md` – Important privacy and security considerations for call center data

**Always read `docs/LLM_AGENT_GUIDE.md` before proposing or making code changes.**

## Quickstart for AI Agents

```bash
# 1. Clone and setup
pip install -e ".[cli,api,dev]"

# 2. Download ASR models (required for transcription)
sentimentanalys download-asr

# 3. Run tests to verify
pytest --tb=no -q

# 4a. Start backend API
uvicorn src.api:app --reload

# 4b. Start web UI (Next.js)
cd webui && npm install && npm run dev   # → http://localhost:3000
```

## Frontend (web UI)

The primary frontend lives in `webui/` (Next.js 16 + React 19 + TypeScript +
Tailwind v4 + shadcn/ui patterns). It talks to the existing FastAPI backend
in `src/api/` without backend changes.

- `webui/src/app/` – App Router pages
- `webui/src/lib/api/client.ts` – typed API client (`ApiClient`, `ApiError`)
- `webui/src/hooks/` – React Query hooks + WebSocket transcription client
- `webui/src/components/` – UI primitives + feature components
- `webui/e2e/` – Playwright smoke tests
- `webui/Dockerfile` + `docker-compose.webui.yml` – standalone Next.js build

## Key Files & Commands

- `pyproject.toml` — Dependencies, optional groups, scripts. Use `pip install -e ".[dev]"` for full dev setup.
- `Makefile` — Common tasks (lint, test, format).
- `src/pipeline.py` + `src/analysis/registry.py` — Core orchestration. New analysis steps go here.
- `src/llm/` — LLM clients & analyzers (add new provider here).
- `webui/` — Primary frontend (Next.js). `npm run dev` / `lint` / `build` / `test:e2e`.
- `launcher/` — Windows Tkinter kontrollpanel (`python -m launcher.main`) + Typer CLI (`launcher.ps1` / `sentimentanalys-launcher`) för start/stop av API & webui, ASR, provision och doctor.
- `tests/` — Unit + integration tests. Run with `pytest`. Full runbook: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md). Release path: [docs/PRODUCTION_CHECKLIST.md](docs/PRODUCTION_CHECKLIST.md).

## Coding Conventions (Python / FastAPI / Next.js)

- Strict Pydantic models for all I/O and LLM output (see `src/llm/schemas.py`).
- Type hints + docstrings everywhere.
- Registry pattern for extensibility (see `src/analysis/registry.py`).
- Graceful degradation for optional dependencies (ASR, diarization, LLM).
- PII/GDPR-first: redact before LLM calls when flag is set.
- Swedish-first: prompts, lexicon, data, UI strings.
- Commit style: Conventional commits (`feat:`, `fix:`, `docs:`, `refactor:`).
- Tests: Unit + integration. Mock heavy external calls (LLM, ASR). High coverage on `src/`.

## Documentation & Context

- [CHANGELOG.md](CHANGELOG.md) & [docs/ROADMAP.md](docs/ROADMAP.md) — History and future plans.
- `docs/` — Architecture, LLM guide, API docs, production checklist.

## Security & Privacy

See [SECURITY.md](SECURITY.md). Call center data is sensitive — never commit real customer audio or PII. Use demo/fake data for development.

## When Adding Features

1. Read `docs/LLM_AGENT_GUIDE.md` and `docs/ROADMAP.md`.
2. Prefer extending the analyzer registry / API routers over one-off scripts.
3. Add tests next to the change.
4. Update `CHANGELOG.md` and `docs/ROADMAP.md` when behavior or maturity changes.

## Learned User Preferences

- Reply in Swedish; short replies like Ja / Fortsätt / Kör / Gör så / Done mean continue the offered next step without re-asking.
- Never commit real call audio. Keep `samples/audio/**/*.wav` gitignored except the allowed smoke fixture; user required gitignore for WAV samples.
- When the working tree is dirty, stage only the current task’s files — do not revert or “fix” unrelated changes.
- Keep the Next.js webui typed API client/schema in lockstep with FastAPI; frontend/backend harmony is a recurring request.

## Learned Workspace Facts

- Write-root is `D:\git\Automatisk-sentimentanalys`. Older chats used a nested clone at `D:\git\Automatisk-sentimentanalys\Automatisk-sentimentanalys` — do not write there.
- Operator ASR is local KBLab kb-whisper (`kb-whisper-large`, OOM fallback `kb-whisper-medium`). Do not default Groq/Deepgram for call audio. First-five host path is A (ASR smoke) → B (pipeline) → C (API/webui) in `docs/FIRST_FIVE_WAV_TEST.md`.
- Swedish pack `sv_callcenter` lives in `samples/audio/sv/callcenter` (enabled in `samples/audio/manifest.yaml`). Sidecar `*.meta.yaml` may be committed; most WAVs are local-only (`smoke_sv_billing.wav` is the git-allowed exception).
- Pilot policy: local ASR and `anonymize_before_llm` for callcenter; `scripts/verify_pilot_policy.py` is the lock check. LM Studio is local-dev, not a pilot default. Empty/unusable ASR must fail closed (`asr_empty_transcript` → 422); do not restore silent empty-transcript QA fallback.
- Customer policy lives in `src/customers.py`: resolve from original filename; request may only narrow. Silent LLM (`requested_llm_enabled=None`) inherits customer allowlist or profile default; only explicit `False` forces off. `customers.mode` stays `disabled` until R04. Customer id is routing, not tenant auth (single operator API key).
- GitHub Actions CI (`.github/workflows/ci.yml`) runs only on push to `main` or PR targeting `main`. A pushed feature branch has no CI until a PR exists.
