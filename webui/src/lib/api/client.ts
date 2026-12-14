/**
 * Typed fetch client for the FastAPI backend.
 *
 * Talks to the same REST endpoints as the Python API without backend changes.
 * Path inventory is checked against generated OpenAPI types in `./paths.ts`
 * (`npm run generate:types`). Hand-written response shapes below remain the
 * runtime contract until callers migrate onto `schema.ts` components.
 */

import "./paths";
import type { OpenApiPipelineResponse } from "./paths";

const DEFAULT_BASE_URL = "http://localhost:8000";

function truthyEnv(value: string | undefined): boolean {
  const flag = value?.trim().toLowerCase();
  return flag === "1" || flag === "true" || flag === "yes";
}

function falsyEnv(value: string | undefined): boolean {
  const flag = value?.trim().toLowerCase();
  return flag === "0" || flag === "false" || flag === "no";
}

/** When true, browser REST talks to FastAPI directly (legacy trusted-LAN / lab). */
export function isDirectApiEnabled(): boolean {
  return truthyEnv(process.env.NEXT_PUBLIC_USE_DIRECT_API);
}

/** BFF proxy is the default so the API key stays server-side. */
function isApiProxyEnabled(): boolean {
  if (isDirectApiEnabled()) return false;
  if (falsyEnv(process.env.NEXT_PUBLIC_USE_API_PROXY)) return false;
  return true;
}

function getBaseUrl(): string {
  if (isApiProxyEnabled()) {
    return "/api/backend";
  }
  return process.env.NEXT_PUBLIC_API_BASE_URL ?? DEFAULT_BASE_URL;
}

/** Direct FastAPI origin for WebSocket (BFF does not proxy WS). */
function getDirectApiBaseUrl(): string {
  const explicit =
    process.env.NEXT_PUBLIC_WS_API_BASE_URL?.trim() ||
    process.env.NEXT_PUBLIC_API_BASE_URL?.trim();
  if (isApiProxyEnabled() && !explicit) {
    throw new ApiError(
      "WebSocket kräver NEXT_PUBLIC_WS_API_BASE_URL eller NEXT_PUBLIC_API_BASE_URL när BFF-proxy är på",
    );
  }
  return (explicit || DEFAULT_BASE_URL).replace(/\/$/, "");
}

/** Browser-visible API key (legacy trusted-LAN). Unused when BFF proxy is enabled. */
function getApiKeyFromEnv(): string | undefined {
  if (isApiProxyEnabled()) {
    return undefined;
  }
  const key =
    process.env.NEXT_PUBLIC_API_KEY?.trim() ||
    process.env.NEXT_PUBLIC_SENTIMENT_API_KEY?.trim();
  return key || undefined;
}

/** Connection + auth probe result for the header badge. */
export type ApiConnectionStatus = {
  reachable: boolean;
  /** null = auth not required or not probed */
  authenticated: boolean | null;
  status: "ok" | "offline" | "unauthorized" | "auth_required" | "degraded";
  detail?: string;
};

/**
 * Runtime-friendly view of the generated PipelineResponse contract.
 *
 * `results` remains open for backward-compatible analyzers, while all
 * unchanged envelope fields stay coupled to `schema.ts`.
 */
export type PipelineReport = Omit<
  OpenApiPipelineResponse,
  "sentiment_results" | "results" | "llm" | "risks" | "insights" | "analyzer_results" | "degraded" | "mode"
> & {
  sentiment_results?: { label?: string; score?: number }[];
  results?: {
    qa?: QaAssessment;
    alerts?: Record<string, unknown>[];
    llm_judge?: Record<string, unknown>;
    [key: string]: unknown;
  };
  llm?: {
    actionable_summary?: { problem?: string; [key: string]: unknown };
    judge_verdicts?: unknown;
    [key: string]: unknown;
  };
  llm_judge?: Record<string, unknown>;
  risks?: Record<string, unknown>;
  insights?: Record<string, unknown>;
  call_id?: string | null;
  customer?: CustomerRef | null;
  agent_id?: string | null;
  assignment_status?: string | null;
  assignment_source?: string | null;
  occurred_at?: string | null;
  call_type?: string | null;
  revision?: number | null;
  /** Typed view of `results` (Fas 5). Null when no analyzers ran. */
  analyzer_results?: AnalyzerResults | null;
  /** Graceful-degradation reasons from the API. */
  degraded?: string[];
  /** 'full' | 'degraded' */
  mode?: string;
  [key: string]: unknown;
};

export interface ModelCompareResult {
  model: string;
  processing_time_s: number;
  llm_cost_usd?: number | null;
  qa_score?: number | null;
  sentiment_label?: string | null;
  llm_trajectory?: string | null;
  response: PipelineReport;
}

export interface PipelineCompareResponse {
  models: string[];
  results: Record<string, ModelCompareResult>;
  total_cost_usd?: number | null;
  total_processing_time_s: number;
  budget_usd?: number | null;
  budget_exceeded: boolean;
  timestamp: string;
}

// ---------------------------------------------------------------------------
// Typed analyzer output interfaces (Fas 5 — mirrors src/api/schemas.py)
// ---------------------------------------------------------------------------

export interface EmotionSegmentResult {
  primary: string;
  scores: Record<string, number>;
  speaker?: string | null;
}

export interface AspectItem {
  aspect: string;
  sentiment: string;
  score: number;
  evidence?: string | null;
  evidence_spans?: Array<{
    text: string;
    speaker_role?: string | null;
    turn_index?: number | null;
    segment_id?: number | null;
    start?: number | null;
    end?: number | null;
  }> | null;
  start?: number | null;
  end?: number | null;
  speaker?: string | null;
  source?: string | null;
  related_to?: string[] | null;
}

export interface DerivedCallSentiment {
  label: string;
  score: number;
  aspect_count: number;
  by_aspect: Record<string, number>;
  source: string;
}

export interface TrajectoryResult {
  customer_sentiment_slope: number;
  escalation_events: number;
  escalation_event_details: Array<Record<string, unknown>>;
  peak_frustration_turn: number | null;
  sentiment_trend: number[];
}

export interface RootCauseItem {
  cause: string;
  count: number;
  recommendation?: string | null;
}

export interface RootCauseResult {
  root_causes: RootCauseItem[];
  top_root_cause?: string | null;
  evidence_examples: Array<Record<string, unknown>>;
  overall_risk: "low" | "medium" | "high";
  message?: string | null;
}

export interface CoachingInsightItem {
  rule_id: string;
  priority: "high" | "medium" | "low";
  recommendation: string;
  evidence?: unknown;
}

export interface CoachingResult {
  coaching_insights: CoachingInsightItem[];
  top_recommendation?: string | null;
  insight_count: number;
}

export interface CoachingEvidenceRefPayload {
  turn_id: string;
  role: "agent" | "customer" | "unknown";
  quote: string;
  speaker_source?: string | null;
  start?: number | null;
  end?: number | null;
  timing_source: "word_timestamps" | "segment_fallback" | "missing";
  segment_indices?: number[];
}

export interface CoachingV2Recommendation {
  id: string;
  category: string;
  priority: "high" | "medium" | "low";
  observation: string;
  evidence_refs: CoachingEvidenceRefPayload[];
  reviewed_range: string[];
  alternative?: string | null;
  potential_impact?: string | null;
  exercise: string;
  follow_up_metric: string;
  source: "llm" | "rule" | "human";
  review_status: "pending" | "accepted" | "modified" | "rejected";
  verified: boolean;
  verification_note?: string | null;
}

export interface CoachingV2LocalObservation {
  id: string;
  rule_id: string;
  category: string;
  priority: "high" | "medium" | "low";
  observation: string;
  evidence_refs: CoachingEvidenceRefPayload[];
  source: "rule";
  review_status: "pending" | "accepted" | "modified" | "rejected";
}

export interface CoachingV2Strength {
  id: string;
  description: string;
  source: "llm" | "rule" | "human";
  review_status: "pending" | "accepted" | "modified" | "rejected";
  evidence_refs: CoachingEvidenceRefPayload[];
}

export interface CoachingV2Conflict {
  code: string;
  summary: string;
  signals: string[];
  requires_coach_review: boolean;
}

export interface CoachingV2Limitation {
  code: string;
  message: string;
  source: "system" | "llm" | "rule";
}

export interface CoachingV2Result {
  method_version: string;
  max_primary_recommendations: number;
  llm_used: boolean;
  llm_status: "verified" | "legacy_unverified" | "disabled" | "unavailable" | "no_verified_recs";
  local_coaching_status: "available" | "unavailable" | "empty";
  rejected_llm_count: number;
  rejected_llm_reasons: string[];
  legacy_unverified_count: number;
  verification_disclaimer: string;
  verified_llm_recommendations: CoachingV2Recommendation[];
  local_observations: CoachingV2LocalObservation[];
  strengths: CoachingV2Strength[];
  conflicting_signals: CoachingV2Conflict[];
  limitations: CoachingV2Limitation[];
}

export interface CustomerEffortSegment {
  speaker?: string | null;
  start: number;
  end: number;
  effort_score: number;
}

export interface CustomerEffortResult {
  overall_ces: number;
  scale: string;
  per_segment: CustomerEffortSegment[];
  coaching_tips: string[];
}

export interface ActiveListeningResult {
  listening_score: number | null;
  backchannel_count: number;
  status?: string | null;
  reason?: string | null;
  speaker_balance: Record<string, number>;
  events: Array<Record<string, unknown>>;
  tips: string[];
  overlap_seconds?: number | null;
  review_overlap?: boolean | null;
  automatic_penalty?: boolean | null;
  positive_pause_count?: number | null;
  interventions?: number | null;
  timing_status?: string | null;
  unknown_role_time_ratio?: number | null;
  method_version?: string | null;
}

export interface EmpathySegment {
  speaker?: string | null;
  start?: number | null;
  empathy_score: number;
  evidence: string[];
}

export interface EmpathyResult {
  overall_empathy: number;
  scale: string;
  per_segment: EmpathySegment[];
  coaching_tips: string[];
}

export interface ResolutionProbabilityResult {
  resolution_probability: number | null;
  experimental_probability?: number | null;
  experimental_method_version?: string;
  calibrated?: boolean;
  is_verified_fcr?: boolean;
  resolution_status?: string;
  closure_status?: string;
  ending_type?: string;
  customer_recovery?: boolean | null;
  customer_observations?: number;
  confidence?: number | null;
  recommended_action: string;
  factors: Record<string, unknown>;
}

export interface TrackedNeedPayload {
  need_id: string;
  topic_key: string;
  summary?: string | null;
  label?: string | null;
  opening_turn: string;
  affected_turns: string[];
  status: string;
  action_taken?: string | null;
  action_turns: string[];
  owner?: boolean | null;
  contact_channel?: string | null;
  timeframe?: boolean | null;
  remaining_obstacle?: string | null;
  evidence_refs: CoachingEvidenceRefPayload[];
}

export interface PhaseTransitionPayload {
  turn_id: string;
  role: "agent" | "customer" | "unknown";
  phase: string;
  previous_phase?: string | null;
  returned_to_earlier_phase: boolean;
  need_ids: string[];
  event: string;
}

export interface ControlDimensionPayload {
  status: "passed" | "failed" | "not_applicable" | "not_evaluable";
  reason: string;
  countercheck_applied?: string | null;
  turn_ids: string[];
  evidence_refs: CoachingEvidenceRefPayload[];
}

export interface ConversationControlResult {
  method_version: string;
  status: "evaluated" | "partial" | "not_evaluable";
  transcript_completeness: "complete" | "missing_opening" | "partial_history";
  ending_type: string;
  has_verified_agent: boolean;
  needs: TrackedNeedPayload[];
  needs_count: number;
  open_needs_count: number;
  returned_to_earlier_phase: boolean;
  phase_timeline: PhaseTransitionPayload[];
  repeated_question_review: boolean;
  progression_evidence: string[];
  dimensions: Record<string, ControlDimensionPayload>;
  what_is_missing: string[];
  llm_enrichment?: Record<string, unknown> | null;
}

export interface HandoverAssessmentPayload {
  applicable: boolean;
  status: "passed" | "failed" | "not_applicable" | "not_evaluable";
  warm_handover: boolean;
  context_transferred: boolean;
  customer_informed: boolean;
  evidence_refs: CoachingEvidenceRefPayload[];
}

export interface CallClosureResult {
  method_version: string;
  status: "evaluated" | "partial" | "not_evaluable";
  transcript_completeness: "complete" | "missing_opening" | "partial_history";
  ending_type: string;
  normal_closing_status: "passed" | "failed" | "not_applicable" | "not_evaluable";
  closure_status: string;
  closure_reason: string;
  closing_penalty: boolean;
  resolution_status:
    | "confirmed_resolved"
    | "agent_reported"
    | "partially_resolved"
    | "pending"
    | "unresolved"
    | "not_evaluable";
  confirmed_resolved: boolean;
  needs_total: number;
  open_needs_count: number;
  open_need_ids: string[];
  needs_summary: Array<Record<string, unknown>>;
  ownership: Record<string, unknown>;
  handover_assessment: HandoverAssessmentPayload;
  evidence_refs: CoachingEvidenceRefPayload[];
  what_is_missing: string[];
  llm_enrichment?: Record<string, unknown> | null;
}

export interface JourneyStage {
  stage: string;
  start: number;
  speaker?: string | null;
  text_snippet: string;
  intent?: string | null;
  sentiment?: string | null;
}

export interface MultiTurnJourneyResult {
  journey_stages: JourneyStage[];
  resolved: boolean;
  unresolved_count: number;
  key_turning_points: Array<Record<string, unknown>>;
  recommendation?: string | null;
  message?: string | null;
}

export interface UpsellOpportunity {
  speaker?: string | null;
  start: number;
  end: number;
  confidence: number;
  signals: string[];
  suggested_action: string;
  evidence: string;
}

export interface UpsellResult {
  opportunities: UpsellOpportunity[];
  count: number;
  recommendation?: string | null;
}

export interface DialectSensitivityResult {
  dialect_risk_level: "low" | "medium" | "high";
  flagged_segments: Array<Record<string, unknown>>;
  total_dialect_hits: number;
  slang_count: number;
  recommendation?: string | null;
}

export interface ComplianceRiskResult {
  overall_risk_level: "low" | "medium" | "high";
  flagged_segments: Array<Record<string, unknown>>;
  recommendation?: string | null;
}

export interface RoleClassifierResult {
  roles: Record<string, string>;
  role_support?: Record<string, number>;
  role_sources?: Record<string, string>;
  talk_ratios: Record<string, number | null>;
  question_density: Record<string, number | null>;
  lexical_formality: number | null;
  intervention_count: number | null;
  sentiment_variance: number | null;
  num_agent_turns: number;
  num_customer_turns: number;
}

export interface PredictiveResult {
  churn_risk: number;
  escalation_risk: number;
  satisfaction_score: number;
  risk_factors: string[];
  risk_level: "low" | "medium" | "high" | "critical";
  recommended_action?: string | null;
}

/** Typed view of `PipelineResponse.results` (Fas 5). */
export interface AnalyzerResults {
  emotion?: EmotionSegmentResult[] | null;
  aspect?: AspectItem[] | null;
  trajectory?: TrajectoryResult | null;
  root_cause?: RootCauseResult | null;
  actionable_coaching?: CoachingResult | null;
  coaching_v2?: CoachingV2Result | null;
  customer_effort?: CustomerEffortResult | null;
  active_listening?: ActiveListeningResult | null;
  empathy?: EmpathyResult | null;
  resolution_probability?: ResolutionProbabilityResult | null;
  conversation_control?: ConversationControlResult | null;
  call_closure?: CallClosureResult | null;
  multi_turn_journey?: MultiTurnJourneyResult | null;
  upsell_opportunity?: UpsellResult | null;
  dialect_sensitivity?: DialectSensitivityResult | null;
  compliance_risk?: ComplianceRiskResult | null;
  role?: RoleClassifierResult | null;
  predictive?: PredictiveResult | null;
  agent_performance?: Record<string, unknown> | null;
  qa?: QaAssessment | null;
  agent_assessment?: Record<string, unknown> | null;
  agent_assessment_local?: Record<string, unknown> | null;
  customer_metrics?: Record<string, unknown> | null;
  pii_redaction?: Record<string, unknown> | null;
  alerts?: Array<Record<string, unknown>> | null;
  llm_judge?: Record<string, unknown> | null;
  override_provenance?: OverrideProvenanceEntry[] | null;
  deep_path_ccp?: DeepPathCCP | null;
  degradation?: DegradationInfo | null;
  partial?: PartialAnalysisMeta | null;
  analyzer_routing?: AnalyzerRouting | null;
}

export interface CCPCheck {
  name: string;
  passed: boolean;
  detail: string;
  corrective_action?: string | null;
}

export interface DeepPathCCP {
  passed: boolean;
  checks: CCPCheck[];
  failed?: string[];
}

export interface DegradationInfo {
  mode: string;
  deep_path_active: boolean;
  llm_used: boolean;
}

export interface AnalyzerRouting {
  profile_prior?: string[];
  pre_selected?: string[];
  runtime_selected?: string[];
  extras_run?: string[];
  segment_count?: number;
  applied?: boolean;
}

export interface OverrideProvenanceEntry {
  field: string;
  source?: string | null;
  evidence_spans?: Array<{ text: string; speaker_role?: string | null }>;
}

export interface PartialAnalysisMeta {
  incremental?: boolean;
  reconciled?: boolean;
  [key: string]: unknown;
}

/** Response shape of POST /agent_performance/{agent_id} (Fas 4). */
export interface AgentPerformanceResponse {
  agent_id: string;
  metrics: {
    call_count?: number;
    averages?: Record<string, number | null>;
    observations?: Record<string, number>;
    trend_empathy?: string;
    trend_reason?: string | null;
    method_version?: string;
    /** Count of compliance flags across the agent's calls (aggregate endpoint does not return the flag text itself). */
    total_compliance_flags?: number;
    avg_flags_per_call?: number;
    [key: string]: unknown;
  };
  cached?: boolean;
  selection_source?: "submitted_selection";
  verified_history?: boolean;
  selection_warning?: string | null;
  timestamp: string;
}

export interface AgentIntervalInput {
  agent_id: string;
  start_s?: number | null;
  end_s?: number | null;
  assignment_status?: "verified" | "unverified";
  assignment_source?:
    | "none"
    | "operator_manual"
    | "metadata_import"
    | "cti_import"
    | "filename_rule"
    | "unverified_hint";
  boundaries_reliable?: boolean;
}

export interface CallAssignmentPayload {
  agent_id?: string | null;
  assignment_status?: "verified" | "unverified" | "unknown" | "multi_agent_ambiguous";
  assignment_source?:
    | "none"
    | "operator_manual"
    | "metadata_import"
    | "cti_import"
    | "filename_rule"
    | "unverified_hint";
  agent_intervals?: AgentIntervalInput[] | null;
  occurred_at?: string | null;
  call_type?: string | null;
  assigned_by?: string;
  expected_revision?: number | null;
}

export interface AgentHistoryPerformanceResponse {
  agent_id: string;
  selection_source: "server_history";
  verified_history: true;
  customer_id?: string | null;
  call_type?: string | null;
  time_range: {
    from?: string | null;
    to?: string | null;
    interval?: string;
  };
  call_count: number;
  included_count: number;
  included_call_ids: string[];
  excluded_count: number;
  excluded_by_reason: Record<string, number>;
  excluded_individual_call_ids: string[];
  averages: Record<string, number | null>;
  observations: Record<string, number>;
  denominators: Record<string, number>;
  total_compliance_flags: number;
  avg_flags_per_call?: number | null;
  trend_empathy: string;
  trend_reason?: string | null;
  by_call_type: Record<
    string,
    {
      call_count: number;
      averages: Record<string, number | null>;
      observations: Record<string, number>;
      denominators: Record<string, number>;
      total_compliance_flags: number;
      avg_flags_per_call?: number | null;
      trend_empathy: string;
      trend_reason?: string | null;
    }
  >;
  method_version: string;
  cached?: boolean;
  timestamp: string;
}

/** Response shape of POST /insights/hot_topics (Fas 4). */
export interface HotTopicItem {
  topic: string;
  volume: number;
  avg_sentiment: number;
  trend: "up" | "down" | "stable";
  evidence_spans?: unknown[];
  sample_quotes?: string[];
  llm_summary?: string | null;
}

export interface HotTopicsResponse {
  hot_topics: HotTopicItem[];
  meta: Record<string, unknown>;
  timestamp: string;
}

/** Response shape of GET /alerting/status (webhook + circuit breaker health). */
export interface AlertingStatusResponse {
  ok?: boolean;
  webhook?: {
    circuit_breaker_open?: boolean;
    consecutive_failures?: number;
    circuit_breaker_threshold?: number;
    [key: string]: unknown;
  };
  note?: string;
  [key: string]: unknown;
}

/** Response shape of POST /alerts (Fas 4.4.2 + 4.5.2). */
export interface AlertsResponse {
  alerts: Record<string, unknown>[];
  timestamp: string;
}

/** Response shape of POST /search/semantic. */
export interface SemanticSearchResponse {
  query: string;
  hits: Array<{
    text?: string;
    score?: number;
    call_index?: number;
    segment_index?: number;
    speaker?: string;
    [key: string]: unknown;
  }>;
  meta: Record<string, unknown>;
  timestamp: string;
}

export interface CriticalObligationResult {
  id: string;
  description: string;
  rule_version: string;
  applicability: "applicable" | "not_applicable" | "unknown";
  status: "passed" | "failed" | "not_applicable" | "not_evaluable";
  blocks_pass: boolean;
  reason?: string | null;
  evidence: string[];
  evidence_spans: Array<Record<string, unknown>>;
}

export interface QaAssessment {
  scorecard_name?: string;
  scorecard_version?: string;
  overall_qa_score?: number | null;
  partial_qa_score?: number | null;
  min_coverage_threshold?: number | null;
  final_grade_available?: boolean;
  passed?: boolean | null;
  status?: "passed" | "failed" | "not_evaluable";
  coverage?: number | null;
  not_evaluable_reason?: string | null;
  not_applicable_criteria?: string[];
  not_evaluable_criteria?: string[];
  critical_obligations?: CriticalObligationResult[];
  critical_status?: "passed" | "failed" | "not_applicable" | "not_evaluable";
  approval_blocked?: boolean;
  approval_block_reasons?: string[];
  crm_documentation_verified?: boolean;
  promises_kept_verified?: boolean;
  actual_fcr_verified?: boolean;
  closure_status?: string;
  closure_reason?: string | null;
  closing_penalty?: boolean;
  resolution_status?: string;
  resolution_confirmed?: boolean;
  ending_type?: string;
  documentation_claim_type?: string;
  documentation_crm_verified?: boolean;
  assessment_method_version?: string;
  criteria_results?: unknown[];
  compliance_flags?: unknown[];
  [key: string]: unknown;
}

/** Response shape of POST /qa/score. */
export interface QAScoreResponse {
  qa: QaAssessment;
  timestamp: string;
}

/** Response shape of GET /transcription/jobs. */
export interface TranscriptionJobStatus {
  job_id: string;
  kind: string;
  status: string;
  created_at: string;
  [key: string]: unknown;
}

export interface TranscriptionJobListResponse {
  jobs: TranscriptionJobStatus[];
  [key: string]: unknown;
}

export interface AnalysisJobStatus {
  job_id: string;
  status: string;
  created_at: string;
  updated_at: string;
  phase: string;
  error_code?: string | null;
  result_available: boolean;
  cancel_requested: boolean;
  meta: Record<string, unknown>;
}

/** Edge AI: single segment result from offline analysis. */
export interface EdgeSegmentResult {
  text: string;
  sentiment_label: string | null;
  sentiment_score: number | null;
  intent: string | null;
}

/** Edge AI: full offline analysis result (POST /edge/analyze-*). */
export interface EdgeAnalysisResult {
  profile: string;
  offline: boolean;
  llm_used: boolean;
  segments: EdgeSegmentResult[];
  summary: string;
  limitations: string[];
}

/** Customer routing context resolved from the original filename. */
export interface CustomerRef {
  customer_id: string;
  display_name: string;
  analyzer_profile: string;
  registry_version: number;
  config_fingerprint: string;
}

/** Response shape of POST /transcribe. */
export interface TranscribeResponse {
  transcript: Record<string, unknown>;
  timestamp: string;
  customer?: CustomerRef | null;
  call_id?: string | null;
  agent_id?: string | null;
  assignment_status?: string | null;
  assignment_source?: string | null;
  occurred_at?: string | null;
  call_type?: string | null;
  revision?: number | null;
}

/** Request shape of POST /transcribe (subset of backend AsrParamsMixin). */
export interface TranscribeRequest {
  audio_path: string;
  original_filename?: string;
  backend?: string;
  model?: string;
  device?: string;
  language?: string;
  word_timestamps?: boolean;
  preprocess?: boolean;
  preprocess_mode?: string;
  vad?: boolean;
  diarize?: boolean;
  num_speakers?: number | null;
  agent_id?: string | null;
  assignment_status?: "verified" | "unverified" | "unknown" | "multi_agent_ambiguous" | null;
  assignment_source?:
    | "none"
    | "operator_manual"
    | "metadata_import"
    | "cti_import"
    | "filename_rule"
    | "unverified_hint"
    | null;
  occurred_at?: string | null;
  call_type?: string | null;
}

/** Response shape of POST /batch_transcribe. */
export interface BatchTranscribeResponse {
  items: Array<{
    file: string;
    transcript?: Record<string, unknown>;
    error?: string;
  }>;
  ok: number;
  failed: number;
  total: number;
  timestamp: string;
}

/** Response shape of POST /upload. */
export interface UploadResponse {
  audio_path: string;
  filename: string;
  size_bytes: number;
  customer?: CustomerRef | null;
  timestamp: string;
}

/** Request shape of POST /batch_transcribe. */
export interface BatchTranscribeRequest {
  audio_paths?: string[];
  directory?: string | null;
  glob?: string | null;
  recursive?: boolean;
  limit?: number | null;
  workers?: number;
  worker_timeout?: number;
  backend?: string;
  model?: string;
  device?: string;
  language?: string;
  word_timestamps?: boolean;
  vad?: boolean;
  diarize?: boolean;
  num_speakers?: number | null;
}

export class ApiError extends Error {
  status?: number;
  detail?: unknown;

  constructor(message: string, status?: number, detail?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

export interface ApiClientOptions {
  baseUrl?: string;
  apiKey?: string;
  timeoutMs?: number;
}

export class ApiClient {
  readonly baseUrl: string;
  private readonly apiKey?: string;
  private readonly timeoutMs: number;
  private wsTicket: string | null = null;
  private wsTicketExpiry: number = 0;

  constructor(options: ApiClientOptions = {}) {
    this.baseUrl = (options.baseUrl ?? getBaseUrl()).replace(/\/$/, "");
    this.apiKey = options.apiKey ?? getApiKeyFromEnv();
    this.timeoutMs = options.timeoutMs ?? 30_000;
  }

  /** True when a browser API key is configured, or when BFF proxy handles auth. */
  get hasApiKey(): boolean {
    return Boolean(this.apiKey) || isApiProxyEnabled();
  }

  get usesProxy(): boolean {
    return isApiProxyEnabled();
  }

  private headers(opts: { json?: boolean } = {}): HeadersInit {
    const headers: Record<string, string> = {};
    if (opts.json !== false) {
      headers["Content-Type"] = "application/json";
    }
    if (this.apiKey) headers["X-API-Key"] = this.apiKey;
    return headers;
  }

  private async request<T>(path: string, init: RequestInit = {}, timeoutMs?: number): Promise<T> {
    const effectiveTimeout = timeoutMs ?? this.timeoutMs;
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), effectiveTimeout);
    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}${path}`, {
        ...init,
        headers: { ...this.headers(), ...(init.headers ?? {}) },
        signal: controller.signal,
      });
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        throw new ApiError(`Timeout mot ${path} (${effectiveTimeout}ms)`);
      }
      throw new ApiError(`Kan inte ansluta till backend (${this.baseUrl}): ${String(err)}`);
    } finally {
      clearTimeout(timeout);
    }

    if (!response.ok) {
      let detail: unknown;
      try {
        detail = await response.json();
      } catch {
        detail = await response.text();
      }
      throw new ApiError(`API-fel ${response.status} på ${path}`, response.status, detail);
    }
    return (await response.json()) as T;
  }

  /** Fetch a WebSocket authentication ticket (for browsers that cannot send custom headers). */
  private async fetchWsTicket(): Promise<string> {
    const now = Date.now();
    // Reuse existing ticket if it's still valid (with 30s buffer)
    if (this.wsTicket && this.wsTicketExpiry > now + 30_000) {
      return this.wsTicket;
    }

    try {
      const response = await this.get<{ ticket: string; expires_in: number }>("/ws/transcription/ticket");
      this.wsTicket = response.ticket;
      this.wsTicketExpiry = now + response.expires_in * 1000;
      return this.wsTicket;
    } catch (err) {
      this.wsTicket = null;
      this.wsTicketExpiry = 0;
      // Never silently open an unauthenticated socket after the authenticated
      // ticket request failed. The caller can then render/retry the actual
      // failure rather than masking it as a WS connection problem.
      throw err;
    }
  }

  get<T>(path: string, params?: Record<string, string | number | boolean | undefined>) {
    const search = params
      ? "?" +
        new URLSearchParams(
          Object.entries(params)
            .filter(([, v]) => v !== undefined)
            .map(([k, v]) => [k, String(v)]),
        ).toString()
      : "";
    return this.request<T>(`${path}${search}`, { method: "GET" });
  }

  post<T>(path: string, body: unknown, timeoutMs?: number) {
    return this.request<T>(path, { method: "POST", body: JSON.stringify(body) }, timeoutMs);
  }

  patch<T>(path: string, body: unknown, timeoutMs?: number) {
    return this.request<T>(path, { method: "PATCH", body: JSON.stringify(body) }, timeoutMs);
  }

  async health(): Promise<boolean> {
    const status = await this.connectionStatus();
    return status.status === "ok";
  }

  /**
   * Probe /health (public) then a protected ticket endpoint to surface 401s.
   * When auth is disabled, ticket returns 200 and status is "ok".
   */
  async connectionStatus(): Promise<ApiConnectionStatus> {
    try {
      const healthRes = await fetch(`${this.baseUrl}/ready`, {
        signal: AbortSignal.timeout(10_000),
      });
      if (healthRes.status >= 500) {
        return {
          reachable: true,
          authenticated: null,
          status: "degraded",
          detail: `Backend /ready ${healthRes.status}`,
        };
      }
      if (!healthRes.ok && healthRes.status !== 503) {
        const fallback = await fetch(`${this.baseUrl}/health`, {
          signal: AbortSignal.timeout(10_000),
        });
        if (!fallback.ok) {
          return { reachable: false, authenticated: null, status: "offline" };
        }
      }
    } catch {
      return { reachable: false, authenticated: null, status: "offline" };
    }

    try {
      await this.get<{ ticket: string }>("/ws/transcription/ticket");
      return {
        reachable: true,
        authenticated: this.hasApiKey ? true : null,
        status: "ok",
      };
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) {
        if (!this.hasApiKey) {
          return {
            reachable: true,
            authenticated: false,
            status: "auth_required",
            detail: isApiProxyEnabled()
              ? "Backend kräver auth — sätt SENTIMENT_API_KEY på Next.js-servern (BFF)"
              : "Backend kräver X-API-Key — sätt SENTIMENT_API_KEY på BFF eller NEXT_PUBLIC_USE_DIRECT_API=1 + NEXT_PUBLIC_API_KEY",
          };
        }
        return {
          reachable: true,
          authenticated: false,
          status: "unauthorized",
          detail: "API-nyckel avvisad (401)",
        };
      }
      if (err instanceof ApiError && err.status != null && err.status >= 500) {
        return {
          reachable: true,
          authenticated: null,
          status: "degraded",
          detail: err.message,
        };
      }
      return {
        reachable: true,
        authenticated: null,
        status: "degraded",
        detail: err instanceof Error ? err.message : String(err),
      };
    }
  }

  /** Cost-aware analysis perspectives with recommended paid models. */
  getAnalysisProfiles(options: { top_k?: number; refresh?: boolean } = {}) {
    const q = new URLSearchParams();
    if (options.top_k != null) q.set("top_k", String(options.top_k));
    if (options.refresh != null) q.set("refresh", String(options.refresh));
    const qs = q.toString();
    return this.get<import("@/lib/analysis-profiles").AnalysisProfilesResponse>(
      `/llm/analysis-profiles${qs ? `?${qs}` : ""}`,
    );
  }

  getAnalysisProfileDetail(perspectiveId: string, top_k = 5) {
    return this.get<Record<string, unknown>>(
      `/llm/analysis-profiles/${encodeURIComponent(perspectiveId)}?top_k=${top_k}`,
    );
  }

  analyzePipeline<T = PipelineReport>(
    segments: unknown[],
    options: Record<string, unknown> = {},
  ) {
    // The full CallAnalysisPipeline (sentiment + QA + insights + Fas 4
    // analyzers) can take 30–60s per call on CPU. Use a generous timeout so
    // the demo transcripts don't get aborted mid-analysis.
    return this.post<T>("/analyze_pipeline", { segments, profile: "callcenter", ...options }, 180_000);
  }

  createAnalysisJob(
    segments: unknown[],
    options: Record<string, unknown> = {},
    idempotencyKey?: string,
  ) {
    const headers = idempotencyKey ? { "Idempotency-Key": idempotencyKey } : undefined;
    return this.request<AnalysisJobStatus>(
      "/analysis/jobs",
      {
        method: "POST",
        body: JSON.stringify({ segments, profile: "callcenter", provider: "lmstudio", ...options }),
        headers,
      },
      30_000,
    );
  }

  getAnalysisJob(jobId: string) {
    return this.get<AnalysisJobStatus>(`/analysis/jobs/${encodeURIComponent(jobId)}`);
  }

  getAnalysisJobResult(jobId: string) {
    return this.get<PipelineReport>(`/analysis/jobs/${encodeURIComponent(jobId)}/result`);
  }

  cancelAnalysisJob(jobId: string) {
    return this.post<{ job_id: string; status: string }>(
      `/analysis/jobs/${encodeURIComponent(jobId)}/cancel`,
      {},
    );
  }

  analyzePipelinePartial<T = PipelineReport>(
    segments: unknown[],
    options: {
      previous_results?: Record<string, unknown> | null;
      reconcile?: boolean;
      profile?: string;
      deep_analysis?: boolean;
      use_mistral_llm?: boolean;
      [key: string]: unknown;
    } = {},
  ) {
    const { previous_results, reconcile = false, profile = "callcenter", ...rest } = options;
    return this.post<T>(
      "/analyze_pipeline/partial",
      {
        segments,
        profile,
        previous_results: previous_results ?? null,
        reconcile,
        ...rest,
      },
      180_000,
    );
  }

  /** Compare up to 3 LLM models on the same segments (v0.5 model A/B). */
  comparePipeline(
    segments: unknown[],
    models: string[],
    options: Record<string, unknown> = {},
  ) {
    return this.post<PipelineCompareResponse>(
      "/analyze_pipeline/compare",
      {
        segments,
        models,
        profile: "callcenter",
        deep_analysis: true,
        ...options,
      },
      540_000,
    );
  }

  /** Aggregate agent metrics for one agent over submitted calls (non-verified history). */
  getAgentPerformance<T = AgentPerformanceResponse>(
    agentId: string,
    segmentsList: unknown[][],
    options: Record<string, unknown> = {},
  ) {
    return this.post<T>(
      `/agent_performance/${encodeURIComponent(agentId)}`,
      {
        segments_list: segmentsList,
        agent_id: agentId,
        profile: "callcenter",
        window: "7d",
        ...options,
      },
      180_000,
    );
  }

  /** Verified, chronologically ordered server history for a single agent. */
  getAgentHistoryPerformance<T = AgentHistoryPerformanceResponse>(
    agentId: string,
    params?: { from?: string; to?: string; call_type?: string; customer_id?: string },
  ) {
    return this.get<T>(`/agents/${encodeURIComponent(agentId)}/performance`, params);
  }

  /** Hot topics aggregated across the given calls (Fas 4). */
  getHotTopics<T = HotTopicsResponse>(segmentsList: unknown[][], options: Record<string, unknown> = {}) {
    return this.post<T>(
      "/insights/hot_topics",
      {
        segments_list: segmentsList,
        profile: "callcenter",
        window: "7d",
        ...options,
      },
      180_000,
    );
  }

  semanticSearch<T = SemanticSearchResponse>(
    query: string,
    segmentsList: unknown[][],
    options: { top_k?: number; filters?: Record<string, unknown> } & Record<string, unknown> = {},
  ) {
    const { top_k = 5, filters, ...rest } = options;
    return this.post<T>(
      "/search/semantic",
      {
        query,
        segments_list: segmentsList,
        top_k,
        filters: filters ?? null,
        profile: "callcenter",
        ...rest,
      },
      180_000,
    );
  }

  getQaScore<T = QAScoreResponse>(segments: unknown[], options: Record<string, unknown> = {}) {
    return this.post<T>(
      "/qa/score",
      {
        segments,
        profile: "callcenter",
        ...options,
      },
      180_000,
    );
  }

  getAlertingStatus<T = AlertingStatusResponse>() {
    return this.get<T>("/alerting/status");
  }

  /** Manually reset the webhook circuit breaker (POST /alerting/reset-circuit-breaker). */
  resetCircuitBreaker<T = AlertingStatusResponse>() {
    return this.post<T>("/alerting/reset-circuit-breaker", {});
  }

  /** Get alerts from per-call results or aggregate trends (POST /alerts, Fas 4). */
  getAlerts<T = AlertsResponse>(
    segmentsList: unknown[][] | null = null,
    aggregate: Record<string, unknown> | null = null,
    options: Record<string, unknown> = {},
  ) {
    return this.post<T>(
      "/alerts",
      {
        segments_list: segmentsList,
        aggregate,
        profile: "callcenter",
        ...options,
      },
      180_000,
    );
  }

  getProcessEvents<T = unknown>(params: { limit?: number; job_id?: string; component?: string; level?: string } = {}) {
    return this.get<T>("/status/processes", { limit: params.limit ?? 100, ...params });
  }

  getJobStatus<T = unknown>(jobId: string) {
    return this.get<T>(`/status/jobs/${jobId}`);
  }

  listTranscriptionJobs<T = TranscriptionJobListResponse>(limit = 20) {
    return this.get<T>("/transcription/jobs", { limit });
  }

  getTranscriptionJob<T = TranscriptionJobStatus>(jobId: string) {
    return this.get<T>(`/transcription/jobs/${jobId}`);
  }

  cancelTranscriptionJob<T = { job_id: string; cancelled: boolean; status?: string }>(jobId: string) {
    return this.post<T>(`/transcription/jobs/${jobId}/cancel`, {});
  }

  /** Transcribe a single audio file (POST /transcribe). */
  transcribe<T = TranscribeResponse>(req: TranscribeRequest) {
    return this.post<T>("/transcribe", req, 600_000); // 10 minute timeout for large files
  }

  /** Transcribe multiple audio files (POST /batch_transcribe). */
  batchTranscribe<T = BatchTranscribeResponse>(req: BatchTranscribeRequest) {
    return this.post<T>("/batch_transcribe", req, 600_000); // 10 minute timeout for batches
  }

  /** Upload an audio file (POST /upload). */
  async upload<T = UploadResponse>(file: File, options: { timeoutMs?: number } = {}): Promise<T> {
    const formData = new FormData();
    formData.append("file", file);
    const timeoutMs = options.timeoutMs ?? 300_000; // 5 minute default for audio uploads up to 200MB
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), timeoutMs);
    let response: Response;
    try {
      response = await fetch(`${this.baseUrl}/upload`, {
        method: "POST",
        headers: this.headers({ json: false }),
        body: formData,
        signal: controller.signal,
      });
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        throw new ApiError(`Timeout mot /upload (${timeoutMs}ms)`);
      }
      throw new ApiError(`Kan inte ansluta till backend (${this.baseUrl}): ${String(err)}`);
    } finally {
      clearTimeout(timeout);
    }

    if (!response.ok) {
      let detail: unknown;
      try {
        detail = await response.json();
      } catch {
        detail = await response.text();
      }
      throw new ApiError(`Upload failed: ${response.status}`, response.status, detail);
    }

    return (await response.json()) as T;
  }

  /** ws:// or wss:// URL for the live transcription event stream. */
  async wsUrl(path = "/ws/transcription"): Promise<string> {
    // WebSocket cannot go through the REST BFF — always use the direct API origin.
    const origin = isApiProxyEnabled() ? getDirectApiBaseUrl() : this.baseUrl;
    const url = new URL(origin.startsWith("http") ? origin : DEFAULT_BASE_URL);
    url.protocol = url.protocol === "https:" ? "wss:" : "ws:";
    url.pathname = path;

    // Fetch and append WebSocket ticket for auth (browsers cannot send custom headers)
    const ticket = await this.fetchWsTicket();
    if (ticket) {
      url.searchParams.set("token", ticket);
    } else {
      url.search = "";
    }
    return url.toString();
  }

  /** List server-persisted analyzed calls. */
  listCalls<T = { calls: unknown[]; count: number }>(limit = 50) {
    return this.get<T>("/calls", { limit });
  }

  /** Fetch one persisted call for a reload-safe call-detail deep link. */
  getCall<T = Record<string, unknown>>(id: string) {
    return this.get<T>(`/calls/${encodeURIComponent(id)}`);
  }

  /** Persist an analyzed call on the server (localStorage remains a cache). */
  saveCall<T = Record<string, unknown>>(
    id: string,
    body: {
      transcript?: Record<string, unknown>;
      report?: Record<string, unknown>;
      meta?: Record<string, unknown>;
      created_at?: string;
      customer_id?: string;
      occurred_at?: string;
      call_type?: string;
      agent_id?: string;
    },
  ) {
    return this.post<T>("/calls", { id, ...body });
  }

  /** Update server-controlled agent assignment, occurrence timestamp, or call type. */
  updateCallAssignment<T = Record<string, unknown>>(id: string, body: CallAssignmentPayload) {
    return this.patch<T>(`/calls/${encodeURIComponent(id)}/assignment`, body);
  }

  deleteCall<T = { id: string; deleted: boolean }>(id: string) {
    return this.request<T>(`/calls/${encodeURIComponent(id)}`, { method: "DELETE" });
  }

  /** Edge AI: analyze a single text offline (POST /edge/analyze-text). */
  edgeAnalyzeText<T = EdgeAnalysisResult>(text: string, profile = "callcenter") {
    return this.post<T>("/edge/analyze-text", { text, profile }, 60_000);
  }

  /** Edge AI: analyze pre-transcribed segments offline (POST /edge/analyze-segments). */
  edgeAnalyzeSegments<T = EdgeAnalysisResult>(
    segments: { text: string; speaker?: string }[],
    profile = "callcenter",
  ) {
    return this.post<T>("/edge/analyze-segments", { segments, profile }, 60_000);
  }

  /** PR 09: Fetch versioned call assessment + separate coach review overlay. */
  getCallAssessment(callId: string) {
    return this.get<CallAssessmentPayload>(`/calls/${encodeURIComponent(callId)}/assessment`);
  }

  /** PR 09: Submit a human coach review overlay with Idempotency-Key + expected_revision. */
  postAssessmentReview(
    assessmentId: string,
    body: AssessmentReviewBody,
    idempotencyKey: string,
  ) {
    return this.request<AssessmentReviewResponsePayload>(
      `/assessments/${encodeURIComponent(assessmentId)}/reviews`,
      {
        method: "POST",
        body: JSON.stringify(body),
        headers: { "Idempotency-Key": idempotencyKey },
      },
    );
  }

  /** PR 09: List longitudinal coaching development plans. */
  listCoachingPlans(agentId?: string) {
    return this.get<{ plans: CoachingPlanRecord[]; count: number }>(
      "/coaching/plans",
      agentId ? { agent_id: agentId } : undefined,
    );
  }

  /** PR 09: Create a coaching development plan with explicit selection rules. */
  createCoachingPlan(
    body: CreateCoachingPlanBody,
    idempotencyKey: string,
  ) {
    return this.request<CoachingPlanMutationResponse>("/coaching/plans", {
      method: "POST",
      body: JSON.stringify(body),
      headers: { "Idempotency-Key": idempotencyKey },
    });
  }

  /** PR 09: Record a completed coaching session and lock baseline_snapshot. */
  recordCoachingSession(
    planId: string,
    body: CreateCoachingSessionBody,
    idempotencyKey: string,
  ) {
    return this.request<CoachingPlanMutationResponse>(
      `/coaching/plans/${encodeURIComponent(planId)}/sessions`,
      {
        method: "POST",
        body: JSON.stringify(body),
        headers: { "Idempotency-Key": idempotencyKey },
      },
    );
  }

  /** PR 09: Fetch before/after progress, exclusions, staleness, and example links. */
  getCoachingPlanProgress(planId: string) {
    return this.get<CoachingPlanProgressResponsePayload>(
      `/coaching/plans/${encodeURIComponent(planId)}/progress`,
    );
  }

  /** PR 09: Review a coaching plan (`continue`, `modify`, `close`). */
  reviewCoachingPlan(
    planId: string,
    body: CreateCoachingPlanReviewBody,
    idempotencyKey: string,
  ) {
    return this.request<CoachingPlanMutationResponse>(
      `/coaching/plans/${encodeURIComponent(planId)}/reviews`,
      {
        method: "POST",
        body: JSON.stringify(body),
        headers: { "Idempotency-Key": idempotencyKey },
      },
    );
  }
}

export interface PlanSelectionRulesPayload {
  call_type?: string | null;
  min_calls?: number;
  policy_requires_timeframe?: boolean;
  exclude_abrupt_endings?: boolean;
  exclude_unknown_role?: boolean;
  deduplicate?: boolean;
}

export interface CreateCoachingPlanBody {
  agent_id: string;
  behavior: "pending_owner_and_timeframe";
  selection_rules: PlanSelectionRulesPayload;
  baseline_start: string;
  baseline_end: string;
  metric_version: string;
  target_rate: number;
  exercise: string;
  follow_up_date: string;
  created_by?: string;
}

export interface CreateCoachingSessionBody {
  expected_revision: number;
  held_at: string;
  agreement: string;
  next_step: string;
  next_check_in: string;
  coach_id?: string;
}

export interface CreateCoachingPlanReviewBody {
  expected_revision: number;
  decision: "continue" | "modify" | "close";
  rationale: string;
  reviewer_id?: string;
  new_target_rate?: number;
  new_follow_up_date?: string;
  new_exercise?: string;
}

export interface AssessmentReviewBody {
  expected_revision: number;
  target_type: "criterion" | "critical_obligation" | "overall";
  target_id: string;
  action: "accept" | "modify" | "reject";
  new_decision: string;
  reason: string;
  reviewer_id?: string;
  evidence_refs?: Array<Record<string, unknown>>;
}

export interface AssessmentReviewResponsePayload {
  call_id: string;
  call_revision: number;
  review: Record<string, unknown>;
  assessment_state: Record<string, unknown>;
  idempotent_replay: boolean;
}

export interface CallAssessmentPayload {
  call_id: string;
  call_revision: number;
  source: Record<string, unknown>;
  coverage?: number | null;
  status: string;
  critical_status: string;
  approval_blocked: boolean;
  approval_block_reasons: string[];
  evidence_refs: Array<Record<string, unknown>>;
  current_revision: Record<string, unknown>;
  revisions: Array<Record<string, unknown>>;
  active_reviews: Array<Record<string, unknown>>;
  stale_reviews: Array<Record<string, unknown>>;
  has_stale_reviews: boolean;
  effective_decisions: Record<string, Record<string, unknown>>;
  current_revision_invalidated?: boolean;
  invalidations?: Array<Record<string, unknown>>;
  fallback_revision?: Record<string, unknown> | null;
  readable_revision?: Record<string, unknown> | null;
}

export interface CoachingPlanExampleRef {
  call_id: string;
  occurred_at: string;
  turn_id?: string | null;
  passed: boolean;
  label: string;
}

export interface CoachingPlanProgress {
  plan_id: string;
  agent_id: string;
  behavior: string;
  metric_version: string;
  target_rate: number;
  min_calls: number;
  before_start: string;
  before_end: string;
  after_start: string;
  before_numerator: number;
  before_denominator: number;
  before_rate: number | null;
  after_numerator: number;
  after_denominator: number;
  after_rate: number | null;
  delta_pp: number | null;
  status:
    | "too_early_to_assess"
    | "in_progress"
    | "target_reached"
    | "comparison_stale"
    | "waiting_for_session";
  status_label: string;
  has_session?: boolean;
  baseline_locked: boolean;
  comparison_stale: boolean;
  stale_reasons: string[];
  calculation_revision: number;
  cohort_digest: string;
  before_call_ids: string[];
  after_call_ids: string[];
  exclusions: Array<{ call_id: string; reason: string }>;
  positive_examples: CoachingPlanExampleRef[];
  development_examples: CoachingPlanExampleRef[];
  causation_disclaimer: string;
}

export interface CoachingPlanRecord {
  plan_id: string;
  revision: number;
  agent_id: string;
  behavior: string;
  status: string;
  target_rate: number;
  metric_version: string;
  baseline_start: string;
  baseline_end: string;
  follow_up_date: string;
  exercise: string;
  selection_rules: Record<string, unknown>;
  baseline_snapshot?: Record<string, unknown> | null;
  comparison_stale?: boolean;
  stale_reasons?: string[];
  sessions: Array<Record<string, unknown>>;
  reviews: Array<Record<string, unknown>>;
}

export interface CoachingPlanMutationResponse {
  plan: CoachingPlanRecord;
  idempotent_replay: boolean;
}

export interface CoachingPlanProgressResponsePayload {
  plan: CoachingPlanRecord;
  progress: CoachingPlanProgress;
}

export const apiClient = new ApiClient({
  apiKey: getApiKeyFromEnv(),
});
