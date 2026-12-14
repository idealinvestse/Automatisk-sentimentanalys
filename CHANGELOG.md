# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- **WebUI · Coachningsvy och visuell samtalsgranskning (Etapp 1–4)** – byggde ut Next.js-gränssnittet ovanpå PR 07–10 utan backendändringar:
  - Synkade TS-typer och svenska domänetiketter (`webui/src/lib/api/client.ts`, `webui/src/lib/coaching-labels.ts`), utökade `CoachingPlanProgress.status` med `"comparison_stale"` och `"waiting_for_session"`, byggde extraktorer för `conversation_control`, `call_closure` och QA v2-fält i `webui/src/lib/real-data.ts`, uppdaterade roll-/fasmarkering i `webui/src/components/transcript-view.tsx`, korrigerade `0..1`-sentimentskala samt lade till `< 5 samtal`-spärr mot rangordning på `/executive` (`webui/src/app/executive/page.tsx`), och exponerade `byCallType` + `includedCallIds` i `webui/src/hooks/use-agent-performance.ts`.
  - Lade till `Dialog`-primitiv (`webui/src/components/ui/dialog.tsx`), kombinerad Recharts-samtalstidslinje med fasband och klickbara händelsemarkörer (`webui/src/components/charts/call-coaching-timeline.tsx`), paneler för samtalsstyrning (`webui/src/components/coaching/conversation-control-panel.tsx`), avslut/ägarskap/överlämning (`webui/src/components/coaching/call-closure-panel.tsx`) samt QA v2-bedömning och separat coachgranskningsdialog utan `localStorage`-skrivning (`webui/src/components/coaching/assessment-review-panel.tsx`). Omstrukturerade `/calls/[id]` (`webui/src/app/calls/[id]/page.tsx`) med KPI-rad, filtrerbara analysflikar och förankrad högerspalt, samt kompletterade `/analysis` och `TalkBalanceBar`/svenska etiketter i `webui/src/components/analyzer-cards.tsx`.
  - Skapade dedikerad coacharbetsyta `/coaching` (`webui/src/app/coaching/page.tsx`) och navigering (`webui/src/lib/nav.ts`, `webui/src/components/app-sidebar.tsx`) med prioriterad coachkö, `AgentTrendChart`/`AgentCallTypeChart` (`webui/src/components/charts/agent-coaching-charts.tsx`) samt uppgraderad `CoachingPlansPanel` (`webui/src/components/coaching-plans-panel.tsx`) med Recharts före/efter-diagram mot mållinje, stickprovsmätare, ärlig döljning vid inaktuell/väntande plan och interaktiva dialoger för att skapa plan, logga session och registrera avstämningsbeslut med `Idempotency-Key` och `expected_revision`.
  - Utökade E2E-täckningen med `webui/e2e/coaching-workspace.spec.ts` samt stubs/smoke-kontroll i `webui/e2e/helpers/mock-api.ts` och `webui/e2e/smoke.spec.ts`.
- **Fas 2 · PR 10 (oberoende utvärdering, kalibrering och säker återställning)** – införde skriftlig kalibreringsrubrik och styrningsregler (`docs/COACHING_CALIBRATION_RUBRIC.md`) samt integritetssäker utvärderingsmotor (`src/benchmarks/coaching_eval.py`, CLI `scripts/evaluate_coaching_v2.py`) med oberoende tvåcoach-kalibrering (Cohens $\kappa$, expertbeslut, `"not_evaluable"` och hård separation från agenthistorik), grupp-/fingeravtryckshygien som uttryckligen spärrar `synthetic`, överlappande sentimentdata och R08-utkast på låst test, stratifierad tvåstegsutvärdering (`frozen_transcript` + separat `audio_end_to_end`), blind slumpad rådsjämförelse (`candidate`/`baseline`/`tie`), stickprovsberäkning från baslinjen samt åtskild teknisk säkerhetsgrind kontra statistiskt bevisad kvalitetsvinst. Införde fristående `UserConfig.coaching_v2`-flaggor (`src/install/config_schema.py`, `src/install/user_config.py`, `scripts/verify_pilot_policy.py`) helt skilda från `diarization`, lokalt deterministiskt skuggläge utan LLM-anrop eller larm (`src/coaching_rollout.py`, `src/pipeline.py`), oföränderlig `AssessmentInvalidationEvent`-återställning (`src/core/assessment_review.py`, `src/api/call_store.py`, `src/api/routers/coaching.py`), mitt-i-jobb-spärr i `/analysis/jobs` (`src/api/routers/pipeline.py`) samt testsvit `tests/test_coaching_eval_and_rollback.py`.
- **Fas 2 · PR 09 (utvecklingsplan och uppföljning)** – lade till lagrings-ADR (`docs/ADR_001_COACHING_STORAGE.md`) och transaktionell WAL-SQLite-lagring bakom `CoachingStorage`-gränssnitt (`SQLiteCoachingStore` i `src/core/coaching_store.py`) utan att migrera befintlig `CallStore`. Införde deterministisk före/efter-motor (`src/core/coaching_plans.py`) med urvalsregler, dubblettdeduplicering, explicita undantagsorsaker, kronologispärr (`422`), baseline-låsning vid första coachsession, status `"För tidigt att bedöma"` under minimiantal samt exempel-länkar utan råcitat eller `localStorage`-skrivning. Lade till auth-skyddad API-yta (`src/api/routers/coaching.py`: `GET /calls/{call_id}/assessment`, `POST /assessments/{id}/reviews`, `GET/POST /coaching/plans`, `POST /coaching/plans/{id}/sessions`, `GET /coaching/plans/{id}/progress`, `POST /coaching/plans/{id}/reviews`) med obligatorisk `Idempotency-Key`, optimistisk `expected_revision`-spärr (`409`), kaskadradering i `DELETE /calls/{call_id}` via tombstones (`src/api/routers/calls.py`, `src/api/app.py`), strikt BFF-allowlist + `Idempotency-Key`-vidarebefordran (`webui/src/app/api/backend/[...path]/route.ts`), OpenAPI/TS-synk (`webui/openapi.json`, `schema.ts`, `paths.ts`, `client.ts`) samt coachvyn `CoachingPlansPanel` i `/agents` (`webui/src/components/coaching-plans-panel.tsx`, `webui/src/app/agents/page.tsx`) och testsvit `tests/test_coaching_plans_api.py`.
- **Fas 2 · PR 08 (bedömningskort och coachgranskning)** – lade till parallellt opt-in-bedömningskort `configs/qa_scorecards/coaching_support_v2.yaml` (opåverkad `standard_support_v1.yaml` för `callcenter`/`support`) med 9 kalibrerade kriterier (summa 100: öppning 5, behov 15, lyssnande 10, styrning 15, empati 10, tydlighet 10, lösningsarbete 15, ägarskap 10, avslut 10) och tydlig ansvarsfördelning utan dubbla avdrag vid upprepad frågeloop. Utökade `src/compliance_qa.py` med separata `CriticalObligationResult` (`recording_disclosure`, `id_verification_account_change`, `no_prohibited_guarantee` med `rule_version` och evidensankare), täckningsspärr (`min_coverage_threshold=0.80`, nollnämnare → `coverage=None`, delresultat i `partial_qa_score` utan slutbetyg), spärr av okänd tillämplighet, spärr mot dolda kritiska fel och uteblivet obligatoriskt underlag samt explicita markörer (`crm_documentation_verified=False`, `promises_kept_verified=False`, `actual_fcr_verified=False`). Lade till oföränderliga `AssessmentRevision` och separat `CoachReviewEvent`-overlay i `src/core/assessment_review.py` och `src/api/call_store.py` (`record_coach_review`, `get_assessment_state`, revisionsspärr mot tyst återanvändning efter omanalys), kopplade profilstyrning i `src/{profiles,pipeline,customers}.py`, uppdaterade `webui/src/lib/api/client.ts` + `webui/src/components/qa-score-panel.tsx` och lade till testsvit `tests/test_coaching_scorecard_v2.py`.
- **Fas 2 · PR 07 (analys av samtalsstyrning och avslut)** – lade till `src/core/conversation_control.py` samt registeranalysatorerna `conversation_control` (`src/analysis/conversation_control.py`) och `call_closure` (`src/analysis/call_closure.py`) med strikta scheman i `src/analysis/schemas.py` bakom den valfria profilen `coaching_support_v2` (`src/profiles.py`, `configs/analyzer_profiles.yaml`, med `anonymize_before_llm=True` och korttidssamtalsskydd i `src/analysis/ccp.py`; oförändrat standardval på `callcenter`/`support`). Spårar kundbehov med lokala ID:n (`need_1`..`need_k`, öppnande/berörda turer, åtgärd, kvarstående hinder och verifierade belägg), ordnad `phase_timeline` med kontrollerad återgång (`returned_to_earlier_phase`), upprepad frågeloop med undantag för nödvändig ID-kontroll, samtliga 7 coachdimensioner med motkontroller, samt flerbehovsinvariant och separat överlämningsbedömning (`handover_assessment`) inklusive skydd för saknad inledning, delhistorik och okänd talare (`K19`–`K22`). Integrerade citatfri lokal kontext och frivilliga fördjupningsuppgifter i befintlig holistisk LLM-väg (`src/llm/schemas.py`, `src/llm/prompts.py`, `src/llm/mistral_analyzer.py`, `src/llm/groq_analyzer.py`, `src/pipeline_steps.py`) med deterministisk kontroll (`reconcile_control_and_closure_with_llm`) före QA och typat API-/WebUI-kontrakt (`ConversationControlResult`, `CallClosureResult` i `src/api/schemas/models.py`, `webui/openapi.json`, `webui/src/lib/api/schema.ts`, `webui/src/lib/api/client.ts`). Samtliga 22 baslinjefall (`K01`–`K22`) passerar integritetssäkert utan råtextläckage.
- **Stabilisering AUD-24 / PR 06 (coachningsvy för verifierade råd)** – lade till deterministisk `coaching_v2`-sammanställare (`src/coaching_v2.py`, kopplad i `src/pipeline_steps.py`) och typat API-kontrakt (`CoachingV2Result` m.fl. i `src/api/schemas/models.py` och `build_analyzer_results`) som separerar verifierade LLM-rekommendationer (med verifierade citatankare eller `reviewed_range`), regelbaserade `local_observations` (inklusive `pending_missing_timeframe` m.fl.), styrkor enbart med verifierat agentbelägg, motstridiga signaler (`conflicting_signals`) och explicita begränsningar (`local_coaching_unavailable`, `rejected_llm_recommendations`, `legacy_unverified_recommendations`, `llm_disabled_or_not_used`, `qa_not_evaluable`). Synkade `webui/openapi.json`, `schema.ts`, `client.ts` och byggde `extractCoachingV2` (`webui/src/lib/real-data.ts`), klickbara/markerande turankare i `TranscriptView` (`webui/src/components/transcript-view.tsx`) samt uppgraderad `CoachingCard` (`webui/src/components/analyzer-cards.tsx`) i `/calls/[id]`, `/analysis`, `/agents` och Översikt. Utökade `scripts/neon_coaching_baseline.py`, `tests/test_coaching_v2.py` och `webui/e2e/coaching-v2.spec.ts` (samtliga 18 fas-1-fall `K01`–`K18` passerar; Phase 2-korten `K19`–`K22` aktiveras ej som standard).
- **Stabilisering AUD-20–AUD-21, AUD-25 / PR 05 (telefonistkoppling & kronologisk uppföljning)** – införde strikt serverkontrollerad agentidentitet, UTC-tidsstämplar med obligatoriskt tidszonsoffset och flertalsintervall (`src/core/call_identity.py`). `CallStore` och `call_persistence` lagrar nu `agent_id`, `assignment_status`, `assignment_source`, `agent_intervals`, `occurred_at`, `call_type` och `revision`, skyddar verifierade tilldelningar mot att skrivas över av generiska `PUT/POST /calls`, omanalys eller bakgrundsjobb, erbjuder `PATCH /calls/{call_id}/assignment` med optimistisk revisionsspärr (`409 Conflict`), skannar alla sparade samtal utan 50-listgräns via `iter_all()`, och invaliderar berörda agentcache-poster vid ändring eller radering. Lade till `GET /agents/{agent_id}/performance` med halvöppet UTC-intervall `[from, to)`, sommartids-/årsövergångssäker kronologisk trendberäkning (`not_evaluable` vid saknad tid i stället för falsk `"stable"`), segmentnivå-uppslag på verifierade flertalsintervall samt `by_call_type`-uppdelning med noll LLM-anrop; markerade `POST /agent_performance/{agent_id}` explicit som `verified_history=false`. Synkade OpenAPI, Next.js BFF-allowlist, typed client, `useCallsStore`-hydrering utan `"Okänd"`/`Date.now()` och `/transcription`, `/agents` och `/calls/[id]` i WebUI.
- **Stabilisering AUD-22–AUD-23 / PR 04 (verifierade LLM-belägg & strikta coachningsråd)** – ersatte fria rekommendationsdictar med strikta `CoachingRecommendationV2` och `CoachingEvidenceRef` (`src/llm/schemas.py`), med läsadapter (`adapt_historical_coaching_recommendation` / `adapt_historical_call_llm_output`) för historiska rapporter utan att märka dem som verifierade. Lade till enhetlig belägg- och rollvalidering (`validate_coaching_recommendations`, `validate_qa_llm_judgment`, uppdaterad `validate_call_llm_response` i `src/llm/response_validation.py`) mot `build_verified_turn_view` med avtalad normalisering (NFC/blanksteg/skiftläge), serverhärledd talarroll/källa/tid, krav på agentbelägg (eller verifierat `reviewed_range` vid frånvaro), individuell filtrering av partiellt ogiltiga svar och loggning med enbart orsakskoder. Införde identisk validering vid både färsk och cachad läsning över Mistral (`src/llm/mistral_analyzer.py`), Groq (`src/llm/groq_analyzer.py`) och QA-domaren (`src/compliance_qa.py`, utan JSON-citat-fallback eller extraförsök), versionshöjde tur-ankrade prompter/cache (`holistic_evidence_v2`, `qa_judge_evidence_v2`, `llm_evidence_v2`) i `src/llm/{prompts,transcript_utils,openrouter_client,groq_client}.py` och exponerade samtalsnivå-telemetri i `results["llm_telemetry"]` (`src/pipeline_steps.py`).
- **Stabilisering AUD-14–AUD-15 / PR 03 (sekvensberoende avslut, lösningsstatus & negationssäker QA)** – ny gemensam, deterministisk modul (`src/core/closure_resolution.py`) ovanpå verifierade ordturer som skiljer `closure_status` (`passed | failed | not_applicable | not_evaluable`), `resolution_status` (`confirmed_resolved | agent_reported | partially_resolved | pending | unresolved | not_evaluable`) och `ending_type` (`normal | recording_cut | dropped_call | handover | missing_ending`). Kräver avslutskontroll efter sista aktiva behov/invändning, matchar längsta fras först med satsvis svensk V2-negation (negerad dokumentation eller enstaka `"tack"` ger aldrig poäng; muntlig dokumentationsuppgift märks som ej verifierad i ärendesystem), skiljer väntande återkoppling med ansvarig och konkret tidsram, begränsar LLM-dom/holistiska överskrivningar deterministiskt, bygger kundtrend och `resolution_probability` enbart på giltiga kundobservationer samt tar bort okalibrerade `%`-värden ur coachvyn (`ResolutionProbabilityResult.resolution_probability = None`, explicit `experimental_method_version`, WebUI `Lösning & avslut`). Synkade QA (`src/compliance_qa.py`, `configs/qa_scorecards/standard_support_v1.yaml`), `CustomerMetrics` (`src/llm/schemas.py`, `src/agent_performance.py`), skuggläge, `report:v4`-cache, OpenAPI (`call_ending` på `/analyze_pipeline` & `/qa/score`) och WebUI (`Ej tillämpligt` vs `Ej bedömbart`).
- **Stabilisering AUD-16–AUD-19 / PR 02 (gemensamma ordturer, enhetligt mätkontrakt utan reservpoäng)** – ny delad vy (`build_verified_turn_view` i `src/core/word_turns.py`) som isolerar omstridda/överlappande ord och spärrar att sentiment från blandade segment smittar till agent eller kund, använd av QA (`src/compliance_qa.py`), lokal agentanalys (`src/agent_performance.py`), aktivt lyssnande (`src/analysis/active_listening.py`) och skuggkörning (`src/diarization_shadow.py`). Införde `MeasuredMetric` (`measured | not_applicable | not_evaluable` i `metrics_v2`, `src/llm/schemas.py`) och ersatte fabricerade reservvärden (`0.4`, `0.5`, `1.0`, `3.0`) med `None`, med exakta nämnare per mätvärde i aggregat (`agent_agg_v2`). Åtgärdade ordgräns- och agentfiltrerade lyssnarsvar, avgränsad frågeräkning per frågehandling, intervallunion för taltid/okänd talartid samt separering av positiv paus, bekräftande överlapp (`"Mm"`), granskningskrävande överlapp och störande avbrott. Synkade larm (`src/alerting.py`), CLI, OpenAPI/TS-typer och WebUI (`ActiveListeningCard`/`RoleCard` visar `Ej bedömbart`).
- **Stabilisering AUD-20 / PR 01 (innehållsaddresserad aggregatcache & baslinje)** – `precompute_agent_aggregates` och `precompute_hot_topics` (`src/caching.py`) använder nu versionsmärkta `v2`-nycklar med kanonisk SHA-256-hash över rapportinnehåll, identiteter, kundkontext, tidsfönster, metodversion och config-fingeravtryck (utan råtext/PII i nyckeln) i stället för enbart antal rapporter. `reanalyze=True` på `/agent_performance/{agent_id}` och `/insights/hot_topics` förnyar nu även aggregatcachen, och legitima nollvärden (`0`/`0.0`) bevaras. WebUI-klienten (`webui/src/lib/selection-key.ts`, `use-agent-performance.ts`, `use-hot-topics.ts`, `calls.ts`, `query-provider.tsx`) använder stabilt urvalsfingeravtryck + store-revisionsinvalidering. Lade till parametriserad testsvit och integritetssäker baslinjekörning (`tests/test_neon_coaching_cases.py`, `scripts/neon_coaching_baseline.py`) för `docs/NEON_COACHING_CASES.json`, samt åtgärdade `app.state`-återställningen i `tests/test_analysis_jobs_api.py`.
- Mask sensitive data in word metadata and redaction events. Preserve speaker support across serialization.
- Unassigned speech stays UNKNOWN. QA now reports coverage and excludes unevaluable criteria from scoring and dashboard averages.
- Add local paired diarization evaluation with fixed roles and explicit backend failure reporting.
- Add opt-in local ONNX mono diarization candidate (`sherpa_onnx` with pinned pyannote-segmentation-3.0 MIT + 3D-Speaker CAM++ Apache-2.0 weights, SHA-256 verification and provenance manifest via `src/install/diarization_assets.py`), harden `pyannote` device normalization and error classification, and add GPU VRAM peak telemetry plus privacy-safe `audio diarize-probe` benchmark CLI (`heuristic` remains default until annotated ground-truth evaluation passes).
- Add post-redaction `word_turns` (`word_turns_v1`) with word-level speaker/overlap attribution in `src/core/word_turns.py`, preserve original ASR segment boundaries for downstream routing thresholds, enable true `KBLab/kb-whisper-large` + `KBLab/wav2vec2-large-voxrex-swedish` alignment in `whisperx`, and extend `audio diarize-probe` with word-turn metrics.
- Add P6 local shadow diarization (`src/diarization_shadow.py`) with fail-closed `UserConfig.diarization` rollout gating (`mode="off"`, `approved_audio_types=[]`), snapshotted per-job rollback isolation, privacy-safe `ShadowDiffStore`, `audio diarize-shadow`, and git-guarded `audio diarize-init-ref` scaffold for R08 annotation.
- Generate local R08 reference draft for the `sv_callcenter` pack (gitignored `data/import/`, candidate-derived word turns) and validate `audio diarize-eval` plumbing end-to-end against it. The draft is not manual ground truth: activation stays blocked until a human annotates speakers/roles/overlaps (see `docs/DIARIZATION_PLAN.md` P6/R08 notes on the DER artifact from `UNKNOWN`-speaker turns).

### Fixed
- **Coachning fas 04 ur red-teamplanen (COACH-03/07/08)** – aktörsidentitet för coachgranskningar, planer, sessioner och tilldelningar är nu server-härledd när `SENTIMENT_OPERATOR_ID` är konfigurerad (`actor_source=server_configured` på `CoachReviewEvent`); klientdeklarerat `reviewer_id` kan inte längre imitera operatören, och självgranskning/självplan blockeras (422). Ändrad agenttilldelning stämplar planjämförelser för BÅDA agenterna inaktuella (`agent_reassigned`, `mark_agent_plans_stale`). Radering skriver nu den beständiga tombstonen FÖRE jobb- och samtalsradering: ett avbrott mellan skrivningar lämnar samtalet osynligt (bedömningsendpoint 404) och upprepad radering slutför kaskaden idempotent utan återuppståndelse.
- **Coachning fas 01–03 ur red-teamplanen (A1–A7)** – utvärderingsgrinden i `coaching_eval` avvisar nu dubbla `(call_id, stage)`-svar, svar för okända samtal, främmande/upprepade blindröster per coach, samt alla fall utanför test-splitten vid låst utvärdering (`non_test_cases_in_locked_eval`, `no_test_cases`, `unpaired_audio_calls`); CLI kräver blindpreferenser vid `--require-locked-test`. Explicit profilval `coaching_support_v2` följer samma grind som ordinarie väg (off → av, skugga → skuggning, active kräver godkänd profil + beslutsreferens) i stället för att aktivera v2 i off-läge. Planuppföljning kräver en giltig genomförd session (`waiting_for_session` annars, ingen efter-rate/delta), efter-fönstret låses till `[session, follow_up_date]`, jämförelsen orundade kvoter mot mål, och `comparison_stale` har företräde med dold förändring.
- **Stabilisering AUD-06–AUD-13 (review 2, API/jobb/dataintegritet)** – innehållsfingeravtryck (`input_fingerprint`) gör att samma filnamn med nytt transkript skapar ett nytt samtal i stället för att blandas med en gammal rapport, och återanvänd `Idempotency-Key` med ändrat payload ger 409. Ett stabilt server-`call_id` följer jobbet från `transcribed` till `completed` (ingen dubblett för anonyma jobb, ingen nedgradering till `transcribed`). Avbrutna jobb publicerar aldrig sent resultat i `CallStore` (dubbel-cancel ändrar inte längre status under körning), och `DELETE /calls/{id}` raderar även jobbstatus/indata/resultat så samtalet inte kan återuppstå. `use_mistral_llm=false`/`deep_analysis=false` respekteras nu i jobbflödet. Köreservation sker före samtalspersistens (429 lämnar ingen orphan-post, `cancel_requested` räknas mot kön), misslyckad jobbregistrering rullas tillbaka transaktionellt, och omstart städar indata för `interrupted`/övergivna jobb. Korrigerade även dokumentationen: jobblagringen är JSON-filer, inte SQLite.
- **Stabilisering AUD-01–AUD-05 (review 2026-12-14)** – QA poängsätter nu mot verifierade ordturer (`word_turns_v1`) i stället för segmentets dominanta talare, så kundens ord i ett delat segment inte kan ge agenten empati-/dokumentations-/avslutspoäng (även LLM-transkriptet märks per ordtur). QA-auditen i diariseringsutvärderingen kräver att förväntad roll och alla förväntade textbelägg finns i *samma* `evidence_span`. PII-maskering över segmentgränser prövar nu kompakt sammanfogning vid varje tecken och körs som förpass före segmentmaskering, så t.ex. `demo@exam`+`ple.org` och personnummer som delas mitt i inte överlever. Utvärderingsgrinden underkänner uttryckligen för litet underlag (`<5` parade samtal eller `<15` bedömbara turer), ogiltig/0-latens eller WER, samt — med `production=True`/`require_test_split` — utkast som inte är `human_verified`, låsta och i test-split (`ReferenceCall.annotation_status`/`locked`).
- **CI-grindar på main** – annotera `effective_modes` i `probe_diarization_audio` så mypy (färskare resolver) accepterar `list[int | None]`; lägg `httpx` och `pyyaml` som explicita `api`-beroenden eftersom `src/alerting.py` importerar dem ovillkorligt (tidigare maskerat av transitiva beroenden, staging-smoke föll på `ModuleNotFoundError: httpx`); regenerera `webui/openapi.json` + `schema.ts` för FastAPI 0.168 (`format: binary` på uppladdningsfilen); synka `webui/package-lock.json` (`@emnapi/*`) så `npm ci` passerar.
- **Talarroller och samtalsförlopp** – oavgjorda talarroller markeras som okända. Neutrala omdömen ger noll polaritet och reservvärden räknas bort. Standardkortets lokala agentregler använder agentens repliker. Slutlig delanalys räknar om hela samtalet.
- Kundens LLM-spärr gäller även för längre samtal och valfri sentimentgranskning. Vid fel i obligatorisk PII-maskering fortsätter lokal QA.
- Samtalsmått använder full text, taltid och hela sentimentserien som cacheunderlag. Modellfel markeras med `sentiment:unavailable`. Slutrapporten uppdaterar LLM-status efter analysen.
- Nya syntetiska sentimentdata delas per text före upprepning. Mätningen redovisar unika texter och överlapp med träning. Befintliga testdata är oförändrade.

### Added
- **L4 API-rigor** — OpenAPI-inventering av alla HTTP-paths, auth-inventering (varje dokumenterad route är publik eller 401), analysis-jobs GET/result/cancel + 409/413/429, felkontrakt för 502/`asr_empty_transcript`/dev-mode, LM Studio `/llm/providers`-status. `make test-api` matchar CI (`test_customer_profiles` + webui OpenAPI-snapshot).

### Changed
- **Agentguide efter Etapp 2/3** — `docs/LLM_AGENT_GUIDE.md` dokumenterar fail-closed ASR, kundkläm och CallStore så agenter inte återinför tyst tom-ASR-fallback. `docs/WINDOWS_INSTALL.md` pekar på `customers.mode: disabled` tills R04.
- **Batch/scan-persistens** — `/batch_transcribe`, `/batch_analyze_conversation`, `/scan_process` och light `/analyze_conversation` skriver CallStore-artefakter (ok + fail-orsak) med samma idempotens som enkeluppladdningen.
- **`analyze_audio` fail-closed default** — `strict_asr=True` är nu default; tom QA-rapport kräver explicit `strict_asr=False`.
- **Kund-422 är inte längre `validation_error`** — `missing_customer_id`, `unknown_customer`, `ambiguous_customer_id`, `disabled_customer`, `invalid_customer_registry`, `customer_policy_violation`.
- **Fas4 + compare kundkläm** — `/agent_performance`, insights/QA/alerts/search och `/analyze_pipeline/compare` resolvar `original_filename` (även när fältet saknas) och kläms mot kundpolicy.

### Fixed
- **Analysis-job 413-envelope** — payload över 2 MiB får `error_code=payload_too_large` och `X-Request-ID`, samma felkontrakt som övriga HTTP-fel.
- **HTTP 400 var `internal_error`** — Idempotency-Key och ogiltig upload-format klassas nu som `validation_error`.
- **Upload utan `API_MEDIA_ROOT`** — 422 `configuration_error` i stället för 500/`internal_error`.
- **CI unit Fas4/sklearn/auth-isolation** — Fas4-KPI-tester matchar `score_agreement` och `heuristic: evidence_or_rationale`. `LearnedBlender.fit_sklearn` skickar inte borttaget `LogisticRegression(multi_class=...)`. API-settings-cache nollställer auth/media-env så `/status`-tester inte får 401. `evaluate llm-quality` typas som `dict` för mypy.
- **CI docker/mypy/fail-closed-mocks** — Dockerfile kopierar inte längre saknad rot-`ROADMAP.md` (filen ligger i `docs/`). Staging-compose tillåter saknad `.env`. Preference-gate skippar utan pydantic. Mypy pin 1.16.1. Dev-extra får pydantic; training-extra får pandas/typer. ASR-hjälpartester skickar användbart tal. `/analyze_pipeline` behandlar `llm_enabled=None` som arv. API-lagertester kör `test_customer_profiles.py` så täckningen når 90 %.
- **Tyst LLM-request ärver kund/profil** — `clamp_execution_policy(requested_llm_enabled=None)` stänger inte längre av holistisk LLM. `/analyze_conversation` med `use_full_pipeline` följer `customer.llm.enabled` (första allowlist-provider) eller callcenter-profilens default. Explicit `False` tvingar fortfarande av.
- **CallStore-idempotens bortom 500 poster** — `find_by_idempotency` skannar hela lagret, inte `list(limit=500)`.
- **Lyckade batch/scan-jobb kräver store-skrivning** — `persist_intake_file` höjer vid persistfel för completed/transcribed; fail-provenance är fortfarande best-effort.

### Added
- **Fail-closed ASR + Etapp 2-wiring + Etapp 3 persistens** — API-vägar (`analyze_audio`, `/transcribe`, conversation) misslyckas vid ASR-fel eller noll användbara segment (`asr_empty_transcript` → 422); ingen tom QA-rapport. Fryst `CustomerContext` styr `analyzer_profile`, QA-scorecard och klämd ASR/LLM-policy (request får bara smalna). Rapportcache `report:v3` inkluderar kund+fingerprint. Serverutfärdat `call_id`, transkript persisteras före LLM, idempotens `customer+källa+fingerprint`. Webui visar resolverad kund och använder server-id + kundprofil i `analyzePipeline`.
- **Kundkonfiguration och filidentitet (Etapp 2)** — nytt `src/customers.py` med versionerat `CustomerRegistry` i `user_config.yaml` (`customers:`-sektion, validerad via Pydantic). Kund-ID extraheras ur originalfilnamnet via konfigurerbara regex (`id_patterns` med namngiven grupp `customer_id`, skiftlägesokänsligt, basnamn only) och mappas till kundprofil (analyzer_profile, qa_scorecard, ASR-/LLM-policy med strikt provider-allowlist). Tre lägen: `disabled` (bakåtkompatibelt), `optional`, `required`. I kontrollerade lägen ger saknade/tvetydiga/okända/inaktiverade ID:n hårdfel — aldrig tyst fallback till `default`. Resolvern körs på alla ljudintagsvägar (`/upload` före lagring, `/transcribe`, `/batch_transcribe` per fil, `/analyze_conversation`, `/batch_analyze_conversation` per fil, `/scan_process` per fil); fryst `CustomerContext` (registry_version + config_fingerprint) fästs på transkriptionsjobb-meta, batch-items och analys-responsens `meta.customer`. `TranscribeRequest`/`AnalyzeConversationRequest` har nytt `original_filename`-fält (webui skickar det), `UploadResponse.customer` returnerar resolverad kundref. Konfigurationsmall i `configs/install_defaults.yaml` (`mode: disabled` tills R04). Kontrakttester i `tests/test_customer_profiles.py`. Etapp 3 persistens och kundbadge i webui är landade; Etapp 4 (klassificerad fallback + delad budget) återstår.
- **Operatörspilot — beslutsbaslinje (Etapp 1)** — STRATEGY.md: aktuell pilotinriktning (QA/coaching-primärnytta, Windows 11/RTX 5070, kundstyrd bearbetning per kundorganisation). PILOT_RUNBOOK.md: beslutsregister R01–R09 med Oscar Delerud som beslutsägare, två driftlägen (A: operatörspilot, B: kundpilot) samt spårbarhetsmatris för 18 granskningsytor. ARCHITECTURE.md: as-is/to-be-tabell för kundidentifiering, persistens, routing, GPU-resurser och cache. SECURITY.md/MULTI_PROVIDER_LLM.md/LM_STUDIO_LOCAL.md: policy för Läge A/B inklusive per-kundprofil tillåten extern behandling (text/råljud) med lokal lagring. DECISION_REPORT_2026-07-17.md markerad som historisk. Filnamnsformat, faktiska kundmappningar, leverantörsval, budget och retention är registrerade som öppna beslut som blockerar skarp aktivering.
- **LM Studio lokal LLM-integration** — första klassens provider `lmstudio` för lokalt hostad Qwen 3.5 9B The Defiant Fable (Q4_K_S) med 70k total kontextpolicy. Ny `LMStudioClient` (`src/llm/lmstudio_client.py`) med OpenAI-kompatibla anrop, native modellstatus, tokenizer-baserad tokenräkning, loopback-validering och reasoning-kompatibilitetshantering. Delad `client_factory` (`src/llm/client_factory.py`) kopplar holistisk analys, QA, LLM-judge och insights-aggregation till vald provider utan automatisk cloud fallback. Strikt svars-/evidensvalidering (`src/llm/response_validation.py`). Beständiga bakgrundsjobb (`POST /analysis/jobs`, `GET /analysis/jobs/{id}`, `GET /analysis/jobs/{id}/result`, `POST /analysis/jobs/{id}/cancel`) med SQLite-backad lagring, idempotens, restart-återhämtning och 2 MiB-payloadgräns. WebUI: `AnalysisJobPanel` + `useAnalysisJob`-hook med pollning och återanslutning. CLI `--provider lmstudio` och CPU-ASR-alternativ. Launcher/preflight validerar LM Studio-konfiguration utan att ändra modellinställningar. Live-prov bekräftar strukturerad `CallLLMOutput` validerar vid 70k kontext, men **reasoning av kan inte garanteras** via OpenAI-kompatibelt API (se `docs/LM_STUDIO_LOCAL.md`).
- **Refactor hygiene (0.5.1 follow-up)** — single package version helper, BFF-default webui, OpenAPI drift gate, WS reconnect hardening, schema/CLI splits.

### Fixed
- **Våg 2 (QA-router / labb-yta / PII-synlighet)** — QA använder samma client-upplösning som holistic (`RouterBackedClient` för `sv_optimal`/`free_sequential`/`auto`); transkriptionssidan döljer LM Studio utan `DIRECT_API`; Testlabb visar `PipelineResponse.segments` efter PII; CLI-etikett ljuger inte “Mistral” för router-providers; `FE_BE_HARMONY` §5.1 pekar på BFF.
- **Våg 1 (pilot / BFF / kontrakt)** — `verify_pilot_policy` kräver anonymize på alla LLM-profiler och failar strict+prod på `lmstudio`/cloud-ASR/client-LLM-key; launcher speglar inte `NEXT_PUBLIC_API_KEY` (BFF default); LM Studio-jobbpanelen är labb-only (`USE_DIRECT_API`); `PipelineResponse.segments` efter redaction; Groq-grind respekterar profil-anonymize; LM Studio fail-fast innan 900 s; CI `ruff format --check` + webui-jobb installerar Python för OpenAPI-export.
- **Våg 0 (PII / QA-retry / CI)** — holistic LLM-exception sätter `meta.llm_fallback_reason=llm_error` så QA inte gör ett andra provider-anrop; `complaint`/`support` har `anonymize_before_llm`; analysis jobs tvingar redaction (`force=True`) och raderar `*.input.json` efter slutstatus; PR-CI kör `not slow/lmstudio_live/cloud_stt` och live-tester provar inte `:1234` vid import.
- **LM Studio reasoning hard-fail blockerade all användning** — `_preflight` raiseade `LLMError` när `reasoning_default != off`, vilket gjorde LM Studio helt oanvändbar i aktuell konfiguration. Ändrat till varning + metadata; validering av `content` hanterar reasoning-on säkert.
- **Bakgrundsjobb queue limit off-by-one** — `AnalysisJobManager.submit` tillät `max_queued + 1` jobb istället för `max_queued`. Fixat gränskontroll.
- **Död OpenRouterClient-fallback i QA-LLM-väg** — `compliance_qa.py` hade `or OpenRouterClient()` fallback inuti en redan truthy-guardad block, vilket var död kod men kunde läcka cloud-fallback vid framtida refaktorering. Borttagen.
- **QA/insights/holistic bypassade client_factory** — för openrouter/mistral/nvidia/cerebras skapades ingen klient via factoryn, utan `ConversationMistralAnalyzer` föll tillbaka till sin egen `OpenRouterClient`. Alla LLM-vägar routas nu genom `resolve_llm_client` för konsekvent provider-policy.
- **Preflight visade fel meddelande** — rapporterade "loaded with context=None" även när modellen inte var laddad. Konditionellt meddelande lagt till.
- **Cache-nyckel saknade lokal/reasoning-identitet** — cache-nyckel version höjd till v3 med `local`-flagga för att separera LM Studio- och cloud-cacheposter.
- **LLM-status API blockerade reasoning-on** — `/llm/providers` rapporterade `ready: False` när reasoning var på, trots att strukturerad utda fungerar. `ready` kräver nu endast `context_ready`; `reasoning_ready` är informativt.
- **WebUI saknade lokal profil i fallback-menyn** — `FALLBACK_ANALYSIS_MENU` hade ingen "Lokal LLM"-ingång. Ny `local_lmstudio`-profil tillagd separerad från molnprofiler.

## [0.5.1] - 2026-08-27

### Added
- **Ops hardening for pilot/slutprodukt-gap** — `scripts/run_pilot_gates.py` + `.env.pilot.example`; L7 smoke WAV under `samples/audio/sv/callcenter/`; synthetic DATA-01 bundle via `scripts/generate_pilot_corpus.py`; server-side `GET/POST/DELETE /calls` + webui sync; Next.js BFF proxy (`NEXT_PUBLIC_USE_API_PROXY` / `webui/src/app/api/backend/[...path]`); `/ready` readiness + degraded `/status/health/detail`; pipeline `degraded`/`mode` + UI banner; startup upload cleanup; `scripts/run_quality_gates.py` + `train_intent_smoke.py` (sklearn intent artifact); Redis WS hub test; staging compose requires auth/media-root/Redis.
- **Multi-provider LLM + cost-aware analysis perspectives** — OpenAI-compatible clients for Mistral/NVIDIA/Cerebras/OpenRouter/Groq; `free_sequential` and `sv_optimal` router profiles with rate-limit cooldowns; multi-provider model catalog scanner (`data/model_catalogs/`); paid-model advisor with 12 analysis perspectives (cost/quality scoring); API `GET /llm/analysis-profiles` (+ detail); pipeline field `analysis_perspective`; Testlabb perspective picker UI; docs `docs/MULTI_PROVIDER_LLM.md`. OpenRouter default slug fixed to `mistralai/mistral-medium-3-5` (legacy `3.5` aliased).

### Added
- **Intent/DATA-01 sprint hardening** — fixed-val intent training configuration and provenance metadata, train/validation leakage validation, opt-in `auto` intent backend with heuristic fallback, and config-driven preference-gate thresholds.
- **Webui↔API harmony H1–H9 (2026-07-17)** — API key + auth badge; OpenAPI types; smoke e2e stubs; alerts via `/alerts`; WS `partial_analysis`; Insights panels for `/search/semantic` + `/qa/score`; transcription jobs list/cancel; Docker bake API key at webui build.
- **Pilot decision pack (2026-07-17)** — `STRATEGY.md`, `docs/DECISION_REPORT_2026-07-17.md`, `docs/PILOT_RUNBOOK.md`, `docs/DATA_01_CORPUS_SPEC.md`, `docs/PILOT_ONE_PAGER.md`; `scripts/verify_pilot_policy.py`; `import_domain_corpus.py --pilot-gate` (500/200 row minima); Parallel research under `reports/parallel-research/`.
- **FE/BE harmony analysis** — `docs/FE_BE_HARMONY_2026-07-17.md`.
- **ASR dual-engine hardening** — `AsrRouter` with local-default provider policy; stable transcript error codes and provider metadata; Whisper hallucination post-filter; decode hardening (disabled prev-text conditioning) and per-chunk retry; opt-in Deepgram `CloudSttEngine` (no silent cloud fallback); `evaluate audio compare` for local vs cloud A/B; SQLite/Redis persistent transcription jobs across API restarts; Prometheus transcription latency and cloud egress metrics; pyannote diarization when `HF_TOKEN` / `HUGGINGFACE_HUB_TOKEN` is set (heuristic fallback otherwise); SECURITY/API/architecture docs and launcher/webui cloud-STT opt-in copy.

### Removed
- **Leftover shims and process artifacts** — unused Streamlit demo module (`app/services/demo_data.py`), `app/dashboard_launcher` compat shim, empty `src/fine_tuning` stub, unused webui `ComingSoon`, completed `docs/plans/` + `docs/superpowers/` notes, and research dumps at repo root (`asr-pipeline-robustness-2026.*`, `.git_commit_msg.txt`).
- **NiceGUI legacy dashboard** — `app/archive/nicegui_dashboard/`, `dashboard-nicegui` extra, NiceGUI-only tests, and `docker-compose.nicegui.yml`. Primary UI is `webui/` only; launcher starts Next.js.
- **Documentation debt** — historical FAS/audit/plan docs, `docs/archive/`, agent IDE folders (`.grok/`, `.windsurf/`, `.devin/`), notebooks, and non-CI report artifacts. Canonical docs remain under `docs/` + root README/AGENTS/SECURITY/CHANGELOG/CONTRIBUTING.

### Fixed
- Living routing now **applies** analyzer selection (two-pass) instead of audit-only metadata
- WebUI treats honest-degradation `unavailable` markers as null for empathy/root_cause/coaching (not only trajectory)

### Added
- **Gap-plan kodutfyllnad (2026-07-10)** — WebUI trust surface (CCP, degradation, routing, provenance); strengthened CCP (`min_segments=6`, sentiment required); `EvidenceSpan` on emotion/negation; `filter_honest_degradation` wired in sync+async registry; Redis pub/sub `TranscriptionEventHub`; Testlabb partial path UI; `data/quality/` slots + CI preference-gate hook; edge negation+aspect; transcription `run_partial_analysis` hook; removed fake `llm_suggested_coaching` alert action.
- **Analysfunktioner (7 ranked ideas, 2026-07-10)** — Shared `EvidenceSpan` contract; honest degradation (`unavailable` for superseded fields); `override_provenance` on LLM merge; aspect-evidence platform (`aspect_claims`, `derived_call_sentiment`); CCP gate + living routing; Quality OS scaffolding (`src/quality/`, `scripts/evaluate_preference_gate.py`); partial analysis `POST /analyze_pipeline/partial`.

### Fixed
- **Återställ trunkerade filer efter felaktiga remote-commits (2026-07-10)** — Commits `779d7be`–`6ea2d81` ersatte `src/analysis/registry.py` och `src/edge/local_inference.py` med stubs och lade till icke-fungerande v0.6.1-scaffolds (`src/gamification/`, `src/predictive/churn_risk.py`, `src/topic_modeling/root_cause.py`, m.fl.). Registry och local_inference återställda; scaffolds borttagna. Version förblir **0.5.0**.

### Changed
- **callcenter profile** — slimmed `default_selected` to core local + deterministic sensors (aspect, CES, active_listening); superseded analyzers optional + unavailable without deep path.

## [0.5.0] - 2026-07-09

### Added
- **DATA-01 import workflow** — `scripts/import_domain_corpus.py`, `data/import/` gitignored slot, full runbook in `docs/DEVELOPMENT.md` (PII scan, validation, copy to `*_real` files).
- **Docker staging stack** — `docker-compose.staging.yml` (api + webui + redis + prometheus) with production-like env (`API_PRODUCTION`, Redis cache, JSON logs, OTEL).
- **Staging observability smoke** — `scripts/staging_observability_smoke.py` for `/health`, `/metrics`, `/status/*`, synthetic `/analyze_pipeline` load.
- **Model A/B compare API** — `POST /analyze_pipeline/compare` (max 3 models, budget guard, sequential runs with shared cache).
- **Model compare panel (Testlabb)** — `webui/src/components/model-compare-panel.tsx` side-by-side FAST/BALANCED/DEEP comparison.
- **INSIGHT-02 tests** — `tests/test_insight02_deep_path.py` verifies `skip_llm_superseded` when LLM deep path is active.
- **CI hardening** — `mypy` job + `docker compose -f docker-compose.staging.yml config` validation in `.github/workflows/ci.yml`.
- **GPU verify script** — `scripts/verify_gpu_docker.ps1` for CUDA smoke on GPU hosts.

### Changed
- **Baseline reports refreshed** — `reports/domain_baseline.json` and `reports/intent_baseline.json` updated from `evaluate_real_corpus.py` smoke (synthetic val until real corpus lands).
- **Intent backend comparison** — `scripts/compare_intent_backends.py` documents heuristic vs model gate (`configs/analyzer_eval.yaml`).
- **Intent heuristic** — phrase boosts, disambiguation rules; ~76% macro F1 on honest `intent_val.jsonl`.

### Fixed
- **Återställ trunkerade filer efter felaktig merge (2026-07-09)** — Commits `90ea865`–`118a368` ersatte `src/pipeline.py`, `README.md`, `PROJECT_STATUS.md` och `CHANGELOG.md` med placeholders och bröt `CallAnalysisPipeline`. Återställda från senaste fungerande version; dokumentation synkad mot kodbasen.

### Added (v0.5 prep, included in release)
- **Next.js webui — primär dashboard** — `webui/` (Next.js 16 + React 19 + TS + Tailwind v4 + TanStack Query). Fas 1–4 migrerade med riktig pipeline-data.
- **Virtualiserad transkriptvy** — `TranscriptView`-komponent med `@tanstack/react-virtual` (`useVirtualizer`) i `/calls/[id]`. Renderar endast synliga rader (+overscan) med dynamic row measurement — klarar transkript med hundratals/tusentals segment utan prestandaförlust.
- **Model routing-väljare i Testlabb** — `ModelRoutingCard`-komponent med FAST/BALANCED/DEEP-tier-knappar som mappar till `llm_model` i pipeline-requesten. Visar kostnad/M tokens, latency-band och kvalitetsbetyg. `resolveEffectiveTier()` speglar `select_model()`-override-logiken (deep_analysis/segment-antal). Speglar `src/llm/routing.py`.
- **Edge AI REST API + webui-sida** — Ny FastAPI-router `src/api/routers/edge.py` med `POST /edge/analyze-text` och `POST /edge/analyze-segments` som exponerar `src/edge/local_inference.py` (offline sentiment + heuristic intent + PII-redaction) över REST. Ny `/edge`-sida i webui med text/segments-input, resultatvy med sentiment + intent per segment, begränsnings-lista och offline-badge. 5 nya API-tester.
- **Produktionschecklista verifierad (D.3)** — `docs/PRODUCTION_CHECKLIST.md` uppdaterad med verifierade statusar (18 PASS, 1 FAIL) och fil:line-referenser för varje item. Ny `.env.example` med alla 25+ env vars. Ny `docs/examples/prometheus.yml` scrape-config-exempel. Ny `scripts/backup.py` automatiserad backup med rotation + cron-exempel. PII-default ändrad: `anonymize_before_llm=True` för callcenter-profil. `docker-compose.webui.yml` uppdaterad med `env_file: .env`. GPU-verifieringssteg (6 steg) dokumenterade. Enda kvarstående gap: GPU-verifiering på riktig GPU-host.
- **Unified observability (PROD-01)** — `StatusReporter` (`src/core/status.py`), context-aware logging (`get_logger`, `log_context`), `GET /status/processes`, `GET /status/health/detail`, script bootstrap (`scripts/_bootstrap.py`), launcher/API/CLI/dashboard integration.
- **Observability next-level (Fas A+B)** — lazy `get_logger` context, `RotatingFileHandler` JSONL sink, `phase_timer`/`degrading_phase`/`job_scope`, `error_code`/`exception_type` on status events, `sentiment_status_events_total` metric, DEBUG sampling/dedup, `GET /status/jobs/{id}` and filterable `/status/processes`.
- **Intent corpus** — deduplicated balanced train/val JSONL; honest macro F1 metrics in `reports/intent_baseline.json`.
- **Golden pipeline tests** — 6 callcenter scenarios + `@pytest.mark.slow` unmocked billing test.
- **API production guards** — `API_PRODUCTION`, `API_REQUIRE_AUTH`, `API_REQUIRE_MEDIA_ROOT` env vars.
- **Structured JSON logging** (`src/core/logging_config.py`) — `SENTIMENT_JSON_LOGS=1`.
- **Extended Prometheus metrics** — pipeline, analyzer, LLM, cache counters/histograms.
- **Edge AI MVP** — `sentimentanalys edge-analyze`, `src/edge/local_inference.py`, `docs/EDGE_AI.md`.
- **Model routing** (`src/llm/routing.py`) — FAST/BALANCED/DEEP tiers via `model_catalog`.
- **Fine-tuning CI** — `configs/finetune.ci.yaml`, smoke job, baseline eval gate.
- **GPU Docker** — `Dockerfile.gpu` (CUDA 12.1).
- **Domain corpus tools** — `scripts/validate_domain_corpus.py`, expanded `prepare_callcenter_data.py`.

### Deprecated
- **NiceGUI dashboard** — ersatt av `webui/` (Next.js); removed in later cleanup.
- **Emotion analyzer** — removed broad `hur`/`vad` förvirring markers.
- **callcenter profile** — `dialect_sensitivity` disabled by default.
- **LLM quality eval** — schema pass rate + deep-path eligibility in `evaluate llm-quality`.
- **Deep path skip** — LLM-superseded analyzers skipped when `should_use_any_llm()` is true.
- **callcenter profile** — empathy/insights/trajectory moved to optional defaults.
- **Documentation v0.5 sync** — ROADMAP priorities, root plan archive, PROPOSED_ANALYZERS → ANALYZER_STRATEGY.
- **PRODUCTION_CHECKLIST** — checked implemented items; added prod env vars.

### Added (prior)
- **Production checklist** (`docs/PRODUCTION_CHECKLIST.md`) — observability, secrets, GPU Docker, metrics (DOC-02).
- **Prometheus `/metrics`** endpoint with alerting circuit-breaker gauges (OBS-01).

### Changed
- **DEPS-01**: Removed all `requirements*.txt`; install via `pip install -e ".[...]"` and `pyproject.toml` optional-deps only.
- **PIPE-01**: Extracted Fas-4 enrichment and LLM routing to `src/pipeline_steps.py`; `pipeline.py` under 550 LOC.
- **Documentation cleanup** (2026-06-28): `docs/CLEANUP_PLAN.md`, archive consolidation (`docs/archive/`), canonical `docs/ROADMAP.md`, stub root pointers, removed OpenClaw duplicates and agent build artifacts (`plan.md`, `memory/grok-plans/`).
- **Streamlit removed**: `app/setup_hub.py` deleted; launcher/config only supports NiceGUI dashboard.
- **Pipeline refactor**: shared `_run_local_analysis`, `_run_fas4_enrichment`, `_build_report` helpers (~720 lines in `pipeline.py`).
- **`predictive` analyzer** now delegates to `RiskAnalyzer` (numeric 0–1 scores).
- **`llm_judge`**: fixed `meta` cost/latency bookkeeping bug.

### Documentation
- **Doc reconciliation** (commit `54bb46d`):
  - `docs/LLM_AGENT_GUIDE.md`: test file count updated from "31+" to actual 57 / 581 test functions
  - `docs/ROADMAP.md`: qualified "509 tests" claim as Fas 4 gate snapshot, added "Known Stubs / Deferred Items" section listing `llm_judge` stub, alerting webhook TODO, and YouTube ingest rollback
  - Findings from code review session 2026-06-24 (glm-5.2 plan + grok-4.3 review)

### Security
- **PII-redaction hardening** (PR #17):
  - Luhn validation for credit cards (prevents false positives on invoice/case numbers)
  - Swedish first names list expanded from 10 → ~60 entries (SCB top)
  - Swedish address pattern expansion (suffix-based + Python validation for compound words)
  - Phone regex requires +46/0 prefix with `(?<!\d)` lookbehind (avoids matching 13-16 digit IDs)
  - CC checked before phone (priority order)
  - New `app/archive/nicegui_dashboard/components/pii_audit.py` for PII event visibility
- **Alerting webhook production-grade** (PR #17):
  - `httpx.AsyncClient` with 10s timeout + 3 retries + exponential backoff
  - Circuit breaker: webhook disabled after 5 consecutive failures
  - Externalized config: `configs/alerting_config.yaml`
  - Env override priority: env vars > YAML > hardcoded defaults

## [0.4.1] - 2026-06-24

### Added
- **Groq Cloud LLM integration** (commit `e91edf1`, PR #16): New provider alongside Mistral/OpenRouter
  - `src/llm/groq_client.py` — `GroqClient` with OpenAI-compatible API, caching, cost tracking
  - `src/llm/groq_analyzer.py` — `GroqAnalyzer` with strict Pydantic schemas
  - `src/llm/schemas.py` — `GROQ_MODELS` registry (17 models) with pricing, capabilities, tiers
  - GDPR gate: `groq_eu_residency` config flag + pipeline enforcement + per-call anonymize check
  - CLI: `--provider groq --groq-eu-residency` (also available via API + NiceGUI dropdown)
  - Tests: `tests/test_groq_client.py` + Groq tests in `tests/test_llm_analyzer.py` (all mocked)
  - Docs: `docs/LLM_PROVIDERS.md` (full comparison matrix), updated `ROADMAP.md`, `LLM_AGENT_GUIDE.md`
  - Fallback chain: 8B → 70B → gpt-oss-20b (config-driven)
  - See `docs/LLM_PROVIDERS.md` for full pricing matrix and GDPR guidance.
- **Fas 3 – NiceGUI Dashboard (Fas 4-visualisering)**:
  - Nya flikar: **Agent Performance**, **Fas 4 Insikter**
  - Komponenter: `agent_performance.py`, `qa_scorecard.py`, `insights_hot_topics.py`, `alerts_panel.py`
  - `fas4_data.py` – lokal extraktion + API-fallback för alla 5 Fas 4-endpoints
  - `NiceGUIAPIClient` utökad med `get_agent_performance`, `semantic_search`, `get_hot_topics`, `score_qa`, `get_alerts`
  - Alerts-badge i header, drill-down till Samtalsdetalj, markera alert som hanterad (stub)
  - Tester: `tests/test_fas4_dashboard_data.py`
- **Review-fixar (Fas 3)**:
  - Async API-laddning utanför `@ui.refreshable` (undviker stale timers)
  - Korrigerad empati-aggregering i `local_agent_metrics`
  - Alerts-badge uppdaterar färg vid refresh

## [0.5-prep] - 2026-06-19 (Fas 4 Backend, never tagged as v0.4.1)

> Note: this entry originally documented work intended for v0.4.1 but
> never formally tagged. Renamed to [0.5-prep] to avoid duplicate version
> headers. The Fas 4 backend code is still present in main and will be
> released as v0.5.0 after LLM-judge + dashboard viz work lands.

### Added
- **Fas 4 – Call Center Backend (komplett)**:
  - `src/agent_performance.py` – per-call agent/customer metrics, coaching hints, aggregation
  - `src/compliance_qa.py` – YAML scorecards, hybrid rule/LLM QA scoring med evidence spans
  - `src/insights_aggregator.py` – hot topics, root cause clusters, trender
  - `src/semantic_search.py` – hybrid vektor + keyword-sökning över samtal
  - `src/alerting.py` – regelbaserade alerts med severity och recommended actions
  - `src/caching.py` – `AggregateCache` (fil/Redis), pre-computation för dashboard-frågor
- **5 nya REST API-endpoints** (Fas 4.5.2):
  - `POST /agent_performance/{agent_id}`
  - `POST /search/semantic`
  - `POST /insights/hot_topics`
  - `POST /qa/score`
  - `POST /alerts`
- **Utvärdering & validering**:
  - `python -m src.evaluate fas4-validation` – genererar `reports/evaluate_fas4_validation.md`
  - Fas 4 KPI-stubs i `evaluate.py` (QA consistency, coaching precision, hot topic recall, PII coverage, alert rate, cache hit rate)
- **Tester**: 509+ pytest-tester, 86 %+ coverage på in-scope `src/`-moduler (Fas 1 gate)
- **Dokumentation**: `docs/FAS4_COMPLETION.md`, utökad `docs/API.md`, `docs/archive/GROK_BUILD_PLAN_FAS1-3.md`

### Changed
- `CallAnalysisPipeline` mergar nu `agent_performance`, `qa`/`compliance_qa`, `pii_redaction`, `alerts` i `report.results`
- API `cached`-flagga på `/agent_performance/{agent_id}` speglar verklig cache hit (inte alltid `true`)
- `semantic_search.py`: fix för tuple/list-konkatenering i index metadata-filter

### Fixed
- Cache-test assertion (`cache_hit` metadata skiljer sig avsiktligt mellan första och andra anrop)
- Audio benchmark smoke-test mockar ML-deps-kontroll korrekt
- Keyword-boost i semantic search hanterar icke-sträng `topics`

### Documentation
- README: ny sektion "Funktioner (v0.4+)" med Fas 4 CLI/API-exempel
- ROADMAP & UTVECKLINGSPLAN: Fas 4 markerad som **Slutförd**
- Nästa steg: data/finetuning, NiceGUI dashboard-visualisering (Fas 3 i GROK-plan), produktion

## [0.4.0] - 2026-06-12

### Added
- `diarize` optional dependency group in `pyproject.toml` (`pyannote.audio>=3.1.0` + `torchaudio>=2.2.0`) to properly support Speaker Diarization feature.
- `CHANGELOG.md` for tracking releases and changes.
- Improved cross-platform Quickstart and Installation instructions in README (unified `pip install -e "[cli,api,diarize]"` recommendation + Docker example + Hardware Requirements).
- Hardware Requirements section in README (GPU/VRAM guidance for ASR and diarization).

### Changed
- Bumped version from 0.3.0 → **0.4.0** to better reflect the advanced Call Center Intelligence features (Fas 1–3, Mistral LLM integration, full `CallAnalysisPipeline`, API v0.4.0 capabilities).
- Updated project description and keywords in `pyproject.toml` to include "call-center" and "diarization".
- Clarified that `pyannote.audio` now has an official installation path (previously missing from dependency declarations).

### Fixed
- Missing dependency declaration for the Speaker Diarization feature (critical bug fix).
- Inconsistent installation experience between Windows-focused scripts and modern Python packaging (`pyproject.toml` optional deps).

### Documentation
- Added prominent Quickstart section with tiered installation (basic CLI → full call center + diarization → API).
- Added note about `ffmpeg` requirement for `--preprocess`.
- Better guidance on when to use `--use-mistral-llm` and privacy implications.

## [0.3.0] - Previous

- Initial public structure with core sentiment, ASR (faster-whisper), CLI, basic pipeline and evaluation framework.
- Introduction of `CallAnalysisPipeline`, analysis registry, profiles and Streamlit dashboard.
- Mistral / OpenRouter LLM integration (Fas 3) with structured output and caching.

See git history for earlier development details.
