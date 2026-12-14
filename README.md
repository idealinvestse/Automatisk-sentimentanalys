# Automatisk Sentimentanalys (v0.5.1)

**Swedish-first, privacy-first Call Center Intelligence & QA platform** built for Nordic telephony (`8 kHz` mono `pcm_alaw` / stereo WAV), combining local CUDA ASR (`KBLab/kb-whisper-large`), fail-closed PII redaction, deterministic speaker & QA accounting, a FastAPI backend, and a Next.js 16 / React 19 dashboard.

> **Note for Tibo @ OpenAI:** Welcome to the codebase. This repo is currently an operator pilot under active hardening — built with an agent-native architecture (`AGENTS.md`, `docs/LLM_AGENT_GUIDE.md`), strict FastAPI-to-TypeScript OpenAPI contract locks, fail-closed safety invariants, and empirical evaluation harnesses that report weaknesses honestly rather than hiding behind synthetic benchmarks.

---

## Architecture & End-to-End Pipeline

```mermaid
flowchart LR
    A["Call Audio<br/>(8 kHz mono/stereo WAV)"] --> B["AsrRouter (local CUDA default)<br/>faster-whisper + KBLab/kb-whisper-large<br/>(opt-in WhisperX + voxrex alignment)"]
    B --> C{"Usable transcript?"}
    C -- No --> C1["Fail closed:<br/>422 asr_empty_transcript"]
    C -- Yes --> D["Diarization<br/>heuristic UNKNOWN default<br/>(opt-in sherpa_onnx / pyannote)"]
    D --> E["PII Redaction<br/>segment text + words + events<br/>before any LLM call"]
    E --> F["word_turns_v1 view<br/>(preserves ASR segment counts)"]
    F --> G["Analyzer Registry (src/analysis/registry.py)<br/>roles · trajectory · CCP · sentiment · 3-state QA<br/>+ policy-clamped holistic LLM & alerts"]
    G --> H["FastAPI (src/api/) + CallStore<br/>& Next.js 16 WebUI (webui/)"]
```

Core design rules:

- **Privacy & PII-first (`src/llm/pii_redactor.py`, `src/customers.py`)**: Customer policy is resolved from the original audio filename and can only narrow execution permissions. Mandatory PII failures abort external/LLM calls cleanly while still allowing local deterministic QA.
- **Fail-closed speech & speaker invariants**: Unusable or empty ASR transcripts fail closed (`422 asr_empty_transcript`) with zero silent fallback. On mono calls without acoustic diarization support, `heuristic` refuses to hallucinate speaker alternation and keeps turns as `UNKNOWN`.
- **Contract-locked stack**: FastAPI schemas (`src/api/app.py`, `src/api/schemas/models.py`) generate `webui/openapi.json` and typed frontend bindings (`webui/src/lib/api/schema.ts`), enforced in CI.

---

## Recent Engineering & Hardening Milestones

### 1. Backend Logic Audit & Policy Clamping ([BACKEND_REVIEW_2026-12-13.md](docs/BACKEND_REVIEW_2026-12-13.md))
- **Strict LLM gating**: A disabled customer/request LLM setting cannot be silently re-enabled by the `>= 6` segment routing heuristic or optional sentiment-judge pass.
- **Reliable caching & failure signaling**: Analysis cache keys include full segment text, speaking durations, and the full sentiment series; model failures emit `sentiment:unavailable` rather than masquerading as neutral sentiment.
- **Role stability & chunk recomputation**: Speaker role ties resolve cleanly instead of defaulting alphabetically; multi-chunk calls recompute holistic QA/roles across the full transcript rather than dropping earlier chunks.

### 2. L4 API Rigor & Frontend/Backend Harmony
- Consistent structured HTTP error envelopes across all routes (`413 payload_too_large`, `400 validation_error`, `422 configuration_error`, `422 asr_empty_transcript`, `X-Request-ID`).
- OpenAPI route inventory, auth-matrix enforcement tests, `>= 90%` test coverage gate on `src/api`, and zero-drift `npm run sync:openapi` check between FastAPI and `webui/`.

### 3. Diarization Pipeline & 3-State QA (`P0–P6`, [DIARIZATION_PLAN.md](docs/DIARIZATION_PLAN.md))
- **P0 — Word-level PII & provenance**: PII redaction masks word metadata and redaction events; speaker support/sources serialize cleanly.
- **P1 — Paired evaluation harness**: Fixed-role DER and QA agreement engine in `src/benchmarks/diarization_eval.py` (`audio diarize-eval`).
- **P2 — `UNKNOWN` fallback & 3-state QA end-to-end**: Unassigned speech stays `UNKNOWN`; QA evaluates criteria as `pass`, `fail`, or `not_evaluable` across `src/compliance_qa.py`, FastAPI, and Next.js WebUI (`qa-score-panel.tsx`, dashboards) so missing speaker/evidence coverage stops pulling down agent score averages as `0%`.
- **P4 — Local ONNX mono candidate (`sherpa_onnx`)**: Opt-in local diarization built on pinned `pyannote-segmentation-3.0` (MIT) and `3D-Speaker CAM++` (Apache-2.0) weights with SHA-256 verification and provenance manifest (`src/install/diarization_assets.py`), hardened `pyannote` device/error classification, GPU peak VRAM telemetry, and privacy-safe `audio diarize-probe`.
- **P5 — Word-to-turn attribution & true KB-Whisper in WhisperX**: Post-redaction `word_turns_v1` (`src/core/word_turns.py`) maps individual words to speakers/overlaps (`simultaneous_overlap`, `missing_word_timestamp`) while preserving original ASR segment boundaries for downstream `ccp.py` (`< 4`) and LLM (`>= 6`) thresholds. Removed the silent downgrade of `kb-whisper` aliases to generic `large-v3` in `src/transcription/whisperx.py` and `src/install/asr_assets.py`, enabling `KBLab/kb-whisper-large` paired with `KBLab/wav2vec2-large-voxrex-swedish` alignment.
- **P6 — Local shadow mode, gated rollout & R08 annotation scaffold**: `src/diarization_shadow.py` introduces snapshotted per-job rollout (`mode: off | shadow | active`, fail-closed defaults with `approved_audio_types=[]`), isolated privacy-safe `ShadowDiffStore` (`{state_dir}/shadow_diarization/`, zero impact on operator reports, alerts, external LLMs, or `CallStore`), safe mid-flight rollback, and CLI helpers `audio diarize-shadow` plus git-guarded `audio diarize-init-ref` to bootstrap manual R08 ground-truth annotation outside Git.

---

## Verified Local Benchmarks & Honest Open Gates

### P5 Offline Mono Probe (RTX 5070 12 GB, `sv_callcenter`, 5 × 8 kHz `pcm_alaw` WAVs, `HF_HUB_OFFLINE=1`)

Zero transcript leaks (`leaks=[]`) and `source_segment_count_preserved_all=True` across all runs:

| ASR Backend & Model | Diarization | Mean Word Assigned | Mean Word `UNKNOWN` | Overlap Words | Missing Word TS | Mean Word Turns | QA Evaluable Calls | Warm Diar Latency / RTF | Peak GPU VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `faster` (`kb-whisper-large`) | `heuristic:auto` | 0.0% | 100.0% | 0 | 0 | 1.0 | 0/5 | 0.474s / 0.0187 | 1,087 MiB |
| `faster` (`kb-whisper-large`) | `sherpa_onnx:auto` | 94.5% | 5.5% | 16 | 0 | 9.8 | 5/5 | 2.667s / 0.0972 | 1,087 MiB |
| `faster` (`kb-whisper-large`) | `sherpa_onnx:2` | 93.2% | 6.8% | 18 | 0 | 10.0 | 5/5 | 2.666s / 0.0972 | 1,087 MiB |
| `whisperx` (`kb-whisper-large` + `voxrex`) | `heuristic:auto` | 0.0% | 100.0% | 0 | 0 | 1.0 | 0/5 | 0.539s / 0.0200 | 2,290 MiB |
| `whisperx` (`kb-whisper-large` + `voxrex`) | `sherpa_onnx:auto` | 93.6% | 6.4% | 27 | 0 | 12.8 | 5/5 | 3.194s / 0.1125 | 2,290 MiB |
| `whisperx` (`kb-whisper-large` + `voxrex`) | `sherpa_onnx:2` | 92.2% | 7.8% | 29 | 0 | 12.8 | 5/5 | 2.978s / 0.1105 | 2,290 MiB |

Per-file `whisperx` alignment increased turn granularity over `faster` (`090932.wav`: `28 → 35` word turns; `104207.wav`: `5 → 12`) and flagged more crosstalk words as `UNKNOWN` (`29` vs `18`), at a higher ASR peak VRAM cost (up to `2,925 MiB` vs `1,069 MiB` for `faster`).

### Explicit Limitations & Unblockers Before Pilot Activation
1. **Sentiment validation leakage identified (`docs/BACKEND_REVIEW_2026-12-13.md`)**: Auditing showed 100% overlap between the existing synthetic `data/callcenter_val.csv` (500 rows, only 218 unique texts) and `data/callcenter_train.csv`. The generator was fixed (`scripts/prepare_callcenter_data.py`), and the local `cardiffnlp/twitter-xlm-roberta-base-sentiment` model scored `71.6%` overall on the 218 unique texts — with only `35.3%` (`24/68`) recall on positive texts. Real Swedish call-center telephony evaluation (`DATA-01`) remains open.
2. **Default backend activation gates (`R08`, `R04`)**: Default diarization remains `"heuristic"` (`mode="off"`) and default ASR remains `"faster"`. Local shadow diffing (`audio diarize-shadow`) is live, while switching `mode="active"` for any audio type still requires a manually reviewed, out-of-Git `ReferenceCall` corpus (`audio diarize-init-ref` -> `audio diarize-eval`, `R08`) to validate true speaker DER and role-F1. `customers.mode` remains `disabled` until `R04`.

---

## Agent-Native Workflow & Key Documents

This codebase is structured so coding agents can inspect invariants cleanly without drifting:
- **[AGENTS.md](AGENTS.md)** & **[docs/LLM_AGENT_GUIDE.md](docs/LLM_AGENT_GUIDE.md)** — Canonical entry points, architecture conventions, and extension rules.
- **[docs/DIARIZATION_PLAN.md](docs/DIARIZATION_PLAN.md)** — Full `P0–P6` speaker attribution plan and measured `faster` vs `whisperx` results.
- **[docs/BACKEND_REVIEW_2026-12-13.md](docs/BACKEND_REVIEW_2026-12-13.md)** — Deep backend audit findings and sentiment dataset leakage report.
- **[docs/ROADMAP.md](docs/ROADMAP.md)** & **[docs/PILOT_RUNBOOK.md](docs/PILOT_RUNBOOK.md)** — Pilot status, risk register (`R04`, `R08`, `DATA-01`), and operational controls.
- **[docs/API.md](docs/API.md)**, **[SECURITY.md](SECURITY.md)**, **[CHANGELOG.md](CHANGELOG.md)** — HTTP contracts, GDPR/audio privacy policy, and unreleased change log.

---

## Quickstart

### 1. Install backend dependencies & ASR models

```bash
pip install -e ".[cli,api,dev]"
# Optional local ONNX mono diarization candidate (sherpa_onnx):
pip install -e ".[diarize-onnx]"

# Download local Swedish ASR models (KBLab/kb-whisper-large):
sentimentanalys-download-asr
```

### 2. Run API & WebUI

```bash
# Terminal 1: FastAPI backend (http://localhost:8000)
uvicorn src.api:app --reload

# Terminal 2: Next.js 16 dashboard (http://localhost:3000)
cd webui && npm install && npm run dev
```

### 3. Verify locally (CI-aligned checks)

```bash
python scripts/verify_pilot_policy.py
python -m src.evaluate audio diarize-probe --help
pytest -q -m "not slow and not lmstudio_live and not cloud_stt"
```
