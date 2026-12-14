/**
 * Maps real `/analyze_pipeline` responses (run against the canned
 * `DEMO_TRANSCRIPTS`) into the same `CallRow` shape the UI already renders
 * for mock data (`src/lib/mock-data.ts`). Conversations are still synthetic
 * demo data, but every number shown (sentiment, QA score, risk, alerts) is
 * computed by the real backend pipeline instead of being hardcoded.
 */

import type {
  ActiveListeningResult,
  AnalyzerRouting,
  AspectItem,
  CoachingResult,
  ComplianceRiskResult,
  CustomerEffortResult,
  DeepPathCCP,
  DegradationInfo,
  DialectSensitivityResult,
  EmotionSegmentResult,
  EmpathyResult,
  MultiTurnJourneyResult,
  OverrideProvenanceEntry,
  PipelineReport,
  PredictiveResult,
  ResolutionProbabilityResult,
  RoleClassifierResult,
  RootCauseResult,
  TrajectoryResult,
  UpsellResult,
} from "@/lib/api/client";
import type {
  DemoTranscript,
} from "@/lib/demo-transcripts";
import { averageQa } from "@/lib/mock-data";
import type { CallRow, RiskLevel, SentimentLabel } from "@/lib/mock-data";

const SENTIMENT_SCORE_MAP: Record<string, number> = {
  positiv: 0.8,
  positive: 0.8,
  neutral: 0.0,
  negativ: -0.7,
  negative: -0.7,
};

const SENTIMENT_LABEL_MAP: Record<string, SentimentLabel> = {
  positiv: "positive",
  positive: "positive",
  neutral: "neutral",
  negativ: "negative",
  negative: "negative",
};

export interface OverallSentiment {
  label: SentimentLabel;
  /** Normalized 0..1 score (0 = fully negative, 1 = fully positive) for display. */
  score: number;
}

/** Majority-vote sentiment across a call's segments, normalized to 0..1. */
export function getOverallSentiment(report: PipelineReport): OverallSentiment {
  const results = report.sentiment_results ?? [];
  const labels = results
    .map((s) => String(s?.label ?? "neutral").toLowerCase())
    .filter((label) => label.length > 0);

  if (labels.length === 0) {
    return { label: "neutral", score: 0.5 };
  }

  const counts = new Map<string, number>();
  for (const label of labels) counts.set(label, (counts.get(label) ?? 0) + 1);
  const majority = [...counts.entries()].sort((a, b) => b[1] - a[1])[0][0];

  const avgRaw = labels.reduce((sum, l) => sum + (SENTIMENT_SCORE_MAP[l] ?? 0), 0) / labels.length;
  // Raw average is roughly -0.7..0.8; normalize to 0..1 for KPI/chart display.
  const normalized = Math.min(1, Math.max(0, (avgRaw + 1) / 2));

  return { label: SENTIMENT_LABEL_MAP[majority] ?? "neutral", score: normalized };
}

function riskLevelFromQa(report: PipelineReport): RiskLevel {
  const qa = report.results?.qa as Record<string, unknown> | undefined;
  const risks = report.risks as Record<string, unknown> | undefined;
  const level = (qa?.risk_level as string | undefined) ?? (risks?.risk_level as string | undefined);
  if (level === "low" || level === "medium" || level === "high" || level === "critical") {
    return level;
  }
  return "medium";
}

export interface RealCall {
  transcript: DemoTranscript;
  report: PipelineReport;
}

// ---------------------------------------------------------------------------
// Alert extraction (mirrors src/llm/schemas.py::Alert)
// ---------------------------------------------------------------------------

export type AlertSeverity = "critical" | "high" | "medium" | "low" | "info";

export interface EvidenceSpan {
  text?: string;
  speaker?: string;
  start?: number;
  end?: number;
  turn_index?: number;
  [key: string]: unknown;
}

export interface AlertItem {
  rule_id: string;
  severity: AlertSeverity;
  message: string;
  evidence_spans?: EvidenceSpan[];
  recommended_actions?: string[];
  triggered_values?: Record<string, unknown>;
  source?: string;
  /** Added by collectAllAlerts for display context. */
  callId?: string;
  callTitle?: string;
  agent?: string;
}

const SEVERITY_ORDER: Record<AlertSeverity, number> = {
  critical: 0,
  high: 1,
  medium: 2,
  low: 3,
  info: 4,
};

function normalizeSeverity(s: unknown): AlertSeverity {
  const v = String(s ?? "info").toLowerCase();
  if (v === "critical" || v === "high" || v === "medium" || v === "low") return v;
  return "info";
}

/** Extract structured alerts from a single pipeline report. */
export function extractAlerts(report: PipelineReport): AlertItem[] {
  const raw = report.results?.alerts;
  if (!Array.isArray(raw)) return [];
  return raw.map((a) => ({
    rule_id: String(a?.rule_id ?? "unknown"),
    severity: normalizeSeverity(a?.severity),
    message: String(a?.message ?? ""),
    evidence_spans: Array.isArray(a?.evidence_spans) ? a.evidence_spans : [],
    recommended_actions: Array.isArray(a?.recommended_actions) ? a.recommended_actions : [],
    triggered_values: (a?.triggered_values as Record<string, unknown>) ?? {},
    source: a?.source ? String(a.source) : undefined,
  }));
}

/** Flatten alerts across all reports, with call context attached. */
export function collectAllAlerts(calls: RealCall[]): AlertItem[] {
  const all: AlertItem[] = [];
  for (const { transcript, report } of calls) {
    for (const alert of extractAlerts(report)) {
      all.push({
        ...alert,
        callId: transcript.id,
        callTitle: transcript.title,
        agent: transcript.meta.agent,
      });
    }
  }
  return all.sort((a, b) => SEVERITY_ORDER[a.severity] - SEVERITY_ORDER[b.severity]);
}

// ---------------------------------------------------------------------------
// LLM Judge extraction (mirrors src/llm/schemas.py::LLMJudgeResult)
// ---------------------------------------------------------------------------

export interface LlmJudgeVerdict {
  segment_index: number;
  original_sentiment: string;
  original_confidence: number;
  judge_label: string;
  judge_confidence: number;
  reasoning: string;
  model: string;
  cost_usd: number;
  latency_ms: number;
}

export interface LlmJudgeResult {
  verdicts: LlmJudgeVerdict[];
  triggered_segments: number;
  skipped_segments: number;
  total_cost_usd: number;
  budget_exceeded: boolean;
  fallback_used: boolean;
}

/** Extract LLM judge result from a pipeline report. Returns null if not run. */
export function extractLlmJudge(report: PipelineReport): LlmJudgeResult | null {
  const raw = report.results?.llm_judge ?? report.llm_judge ?? (report.llm as Record<string, unknown>)?.judge_verdicts;
  if (!raw || typeof raw !== "object") return null;

  const verdictsRaw = (raw as Record<string, unknown>)?.verdicts ?? (raw as Record<string, unknown>)?.results;
  if (!Array.isArray(verdictsRaw)) return null;

  const verdicts: LlmJudgeVerdict[] = verdictsRaw.map((v) => ({
    segment_index: Number(v?.segment_index ?? 0),
    original_sentiment: String(v?.original_sentiment ?? v?.original_label ?? "neutral"),
    original_confidence: Number(v?.original_confidence ?? v?.original_score ?? 0),
    judge_label: String(v?.judge_label ?? v?.label ?? "neutral"),
    judge_confidence: Number(v?.judge_confidence ?? v?.score ?? 0),
    reasoning: String(v?.reasoning ?? v?.explanation ?? ""),
    model: String(v?.model ?? ""),
    cost_usd: Number(v?.cost_usd ?? 0),
    latency_ms: Number(v?.latency_ms ?? 0),
  }));

  return {
    verdicts,
    triggered_segments: Number((raw as Record<string, unknown>)?.triggered_segments ?? verdicts.length),
    skipped_segments: Number((raw as Record<string, unknown>)?.skipped_segments ?? 0),
    total_cost_usd: Number((raw as Record<string, unknown>)?.total_cost_usd ?? 0),
    budget_exceeded: Boolean((raw as Record<string, unknown>)?.budget_exceeded ?? false),
    fallback_used: Boolean((raw as Record<string, unknown>)?.fallback_used ?? false),
  };
}

// ---------------------------------------------------------------------------
// Emotion timeline extraction (for /calls/[id] detail page)
// ---------------------------------------------------------------------------

export interface EmotionPoint {
  t: number;
  score: number;
}

/** Build an emotion timeline from sentiment_results + segment timestamps. */
export function extractEmotionTimeline(
  report: PipelineReport,
  segments: { start?: number; end?: number }[] = [],
): EmotionPoint[] {
  const sentiments = report.sentiment_results ?? [];
  const points: EmotionPoint[] = [];
  for (let i = 0; i < sentiments.length; i++) {
    const s = sentiments[i];
    const seg = segments[i] ?? {};
    const label = String(s?.label ?? "neutral").toLowerCase();
    const rawScore = SENTIMENT_SCORE_MAP[label] ?? 0;
    const normalized = Math.min(1, Math.max(0, (rawScore + 1) / 2));
    points.push({ t: Number(seg.start ?? i * 10), score: normalized });
  }
  return points;
}

// ---------------------------------------------------------------------------
// QA scorecard extraction (for /calls/[id] detail page)
// ---------------------------------------------------------------------------

export interface QaCriterion {
  criterion: string;
  passed: boolean | null;
  status?: "passed" | "failed" | "not_applicable" | "not_evaluable";
  score: number | null;
  evidence: string;
}

export interface CallQa {
  score: number | null;
  passed: boolean | null;
  riskLevel: RiskLevel;
  complianceFlags: string[];
  criteria: QaCriterion[];
}

/** Extract a QA scorecard from a pipeline report. */
export function extractQa(report: PipelineReport): CallQa | null {
  const qa = report.results?.qa as Record<string, unknown> | undefined;
  if (!qa) return null;

  const criteriaRaw = Array.isArray(qa.criteria_results) ? qa.criteria_results : [];
  const criteria: QaCriterion[] = criteriaRaw.map((c) => {
    const rawStatus =
      c?.status === "not_applicable" || c?.status === "not_evaluable" || c?.status === "passed" || c?.status === "failed"
        ? c.status
        : undefined;
    const unmeasured = rawStatus === "not_applicable" || rawStatus === "not_evaluable";
    return {
      criterion: String(c?.description ?? c?.id ?? ""),
      status: rawStatus,
      passed: unmeasured ? null : (c?.passed ?? null),
      score: c?.score == null || unmeasured ? null : Number(c.score) * 100,
      evidence: Array.isArray(c?.evidence) ? c.evidence.join("; ") : String(c?.evidence ?? ""),
    };
  });

  const complianceFlags = Array.isArray(qa.compliance_flags) ? qa.compliance_flags.map(String) : [];

  return {
    score: typeof qa.overall_qa_score === "number" ? qa.overall_qa_score : null,
    passed: typeof qa.passed === "boolean" ? qa.passed : null,
    riskLevel: riskLevelFromQa(report),
    complianceFlags,
    criteria,
  };
}

// ---------------------------------------------------------------------------
// Fas 5: Typed analyzer extraction (uses analyzer_results when available,
// falls back to raw results dict for backward compatibility)
// ---------------------------------------------------------------------------

/** Extract emotion labels per segment. Returns [] if analyzer didn't run. */
export function extractEmotion(report: PipelineReport): EmotionSegmentResult[] {
  const typed = report.analyzer_results?.emotion;
  if (typed) return typed;
  const raw = report.results?.emotion;
  if (!Array.isArray(raw)) return [];
  return raw as EmotionSegmentResult[];
}

/** Prefer aspect_claims (claim charts); fall back to local ABSA aspect list. */
export function extractAspects(report: PipelineReport): AspectItem[] {
  const claims = (report.analyzer_results as { aspect_claims?: AspectItem[] } | undefined)
    ?.aspect_claims;
  if (claims && claims.length > 0) return claims;
  const rawClaims = report.results?.aspect_claims;
  if (Array.isArray(rawClaims) && rawClaims.length > 0) return rawClaims as AspectItem[];
  const typed = report.analyzer_results?.aspect;
  if (typed) return typed;
  const raw = report.results?.aspect;
  if (!Array.isArray(raw)) return [];
  return raw as AspectItem[];
}

export function extractDerivedCallSentiment(
  report: PipelineReport,
): { label: string; score: number; aspect_count: number; by_aspect: Record<string, number>; source: string } | null {
  const typed = (report.analyzer_results as { derived_call_sentiment?: unknown } | undefined)
    ?.derived_call_sentiment;
  if (typed && typeof typed === "object") {
    return typed as {
      label: string;
      score: number;
      aspect_count: number;
      by_aspect: Record<string, number>;
      source: string;
    };
  }
  const raw = report.results?.derived_call_sentiment;
  if (!raw || typeof raw !== "object") return null;
  return raw as {
    label: string;
    score: number;
    aspect_count: number;
    by_aspect: Record<string, number>;
    source: string;
  };
}

/** True when analyzer returned honest-degradation unavailable marker. */
function isUnavailableResult(value: unknown): boolean {
  return (
    typeof value === "object" &&
    value !== null &&
    "status" in value &&
    (value as { status?: string }).status === "unavailable"
  );
}

/** Names of analyzers that explicitly reported honest-degradation unavailability. */
export function extractUnavailableAnalyzers(report: PipelineReport): string[] {
  const source = report.analyzer_results ?? report.results;
  if (!source || typeof source !== "object") return [];
  return Object.entries(source)
    .filter(([, value]) => isUnavailableResult(value))
    .map(([name]) => name);
}

/** Extract trajectory result. Returns null if analyzer didn't run or unavailable. */
export function extractTrajectory(report: PipelineReport): TrajectoryResult | null {
  const typed = report.analyzer_results?.trajectory;
  if (isUnavailableResult(typed)) return null;
  if (typed && typeof typed === "object") {
    if ("customer_sentiment_slope" in (typed as object) || "sentiment_trend" in (typed as object)) {
      return typed as TrajectoryResult;
    }
  }
  const raw = report.results?.trajectory;
  if (!raw || typeof raw !== "object" || isUnavailableResult(raw)) return null;
  return raw as unknown as TrajectoryResult;
}

/** Extract root cause result. Returns null if analyzer didn't run or unavailable. */
export function extractRootCause(report: PipelineReport): RootCauseResult | null {
  const typed = report.analyzer_results?.root_cause;
  if (isUnavailableResult(typed)) return null;
  if (typed) return typed;
  const raw = report.results?.root_cause;
  if (!raw || typeof raw !== "object" || isUnavailableResult(raw)) return null;
  return raw as unknown as RootCauseResult;
}

/** Extract actionable coaching result. Returns null if analyzer didn't run or unavailable. */
export function extractCoaching(report: PipelineReport): CoachingResult | null {
  const typed = report.analyzer_results?.actionable_coaching;
  if (isUnavailableResult(typed)) return null;
  if (typed) return typed;
  const raw = report.results?.actionable_coaching;
  if (!raw || typeof raw !== "object" || isUnavailableResult(raw)) return null;
  return raw as unknown as CoachingResult;
}

/** Extract customer effort score. Returns null if analyzer didn't run. */
export function extractCustomerEffort(report: PipelineReport): CustomerEffortResult | null {
  const typed = report.analyzer_results?.customer_effort;
  if (typed) return typed;
  const raw = report.results?.customer_effort;
  if (!raw || typeof raw !== "object") return null;
  return raw as unknown as CustomerEffortResult;
}

/** Extract active listening result. Returns null if analyzer didn't run. */
export function extractActiveListening(report: PipelineReport): ActiveListeningResult | null {
  const typed = report.analyzer_results?.active_listening;
  if (typed) return typed;
  const raw = report.results?.active_listening;
  if (!raw || typeof raw !== "object") return null;
  return raw as unknown as ActiveListeningResult;
}

/** Extract empathy result (per-segment + overall). Returns null if not run or unavailable. */
export function extractEmpathy(report: PipelineReport): EmpathyResult | null {
  const typed = report.analyzer_results?.empathy;
  if (isUnavailableResult(typed)) return null;
  if (typed) return typed;
  const raw = report.results?.empathy;
  if (!raw || typeof raw !== "object" || isUnavailableResult(raw)) return null;
  return raw as unknown as EmpathyResult;
}

/** Extract resolution probability. Returns null if analyzer didn't run. */
export function extractResolutionProbability(
  report: PipelineReport,
): ResolutionProbabilityResult | null {
  const typed = report.analyzer_results?.resolution_probability;
  if (typed) return typed;
  const raw = report.results?.resolution_probability;
  if (!raw || typeof raw !== "object") return null;
  return raw as unknown as ResolutionProbabilityResult;
}

/** Extract multi-turn journey. Returns null if analyzer didn't run. */
export function extractJourney(report: PipelineReport): MultiTurnJourneyResult | null {
  const typed = report.analyzer_results?.multi_turn_journey;
  if (typed) return typed;
  const raw = report.results?.multi_turn_journey;
  if (!raw || typeof raw !== "object") return null;
  return raw as unknown as MultiTurnJourneyResult;
}

/** Extract upsell opportunities. Returns null if analyzer didn't run. */
export function extractUpsell(report: PipelineReport): UpsellResult | null {
  const typed = report.analyzer_results?.upsell_opportunity;
  if (typed) return typed;
  const raw = report.results?.upsell_opportunity;
  if (!raw || typeof raw !== "object") return null;
  return raw as unknown as UpsellResult;
}

/** Extract dialect sensitivity. Returns null if analyzer didn't run. */
export function extractDialect(report: PipelineReport): DialectSensitivityResult | null {
  const typed = report.analyzer_results?.dialect_sensitivity;
  if (typed) return typed;
  const raw = report.results?.dialect_sensitivity;
  if (!raw || typeof raw !== "object") return null;
  return raw as unknown as DialectSensitivityResult;
}

/** Extract detailed compliance risk. Returns null if analyzer didn't run. */
export function extractComplianceRisk(report: PipelineReport): ComplianceRiskResult | null {
  const typed = report.analyzer_results?.compliance_risk;
  if (typed) return typed;
  const raw = report.results?.compliance_risk;
  if (!raw || typeof raw !== "object") return null;
  return raw as unknown as ComplianceRiskResult;
}

/** Extract role classifier extended metrics. Returns null if not run. */
export function extractRoleMetrics(report: PipelineReport): RoleClassifierResult | null {
  const typed = report.analyzer_results?.role;
  if (typed) return typed;
  const raw = report.results?.role;
  if (!raw || typeof raw !== "object") return null;
  return raw as unknown as RoleClassifierResult;
}

/** Extract predictive risk details. Returns null if analyzer didn't run. */
export function extractPredictive(report: PipelineReport): PredictiveResult | null {
  const typed = report.analyzer_results?.predictive;
  if (typed) return typed;
  const risks = report.risks;
  if (!risks || typeof risks !== "object") return null;
  return risks as unknown as PredictiveResult;
}

function trustFromResults(results: Record<string, unknown> | undefined): {
  degradation: DegradationInfo | null;
  deepPathCCP: DeepPathCCP | null;
  analyzerRouting: AnalyzerRouting | null;
  overrideProvenance: OverrideProvenanceEntry[];
} {
  const r = results ?? {};
  return {
    degradation: (r.degradation as DegradationInfo | undefined) ?? null,
    deepPathCCP: (r.deep_path_ccp as DeepPathCCP | undefined) ?? null,
    analyzerRouting: (r.analyzer_routing as AnalyzerRouting | undefined) ?? null,
    overrideProvenance: (r.override_provenance as OverrideProvenanceEntry[] | undefined) ?? [],
  };
}

/** Extract honest-degradation metadata from pipeline results. */
export function extractDegradation(report: PipelineReport): DegradationInfo | null {
  const typed = report.analyzer_results?.degradation;
  if (typed) return typed;
  const raw = report.results?.degradation;
  if (!raw || typeof raw !== "object") return null;
  return raw as DegradationInfo;
}

/** Extract deep-path CCP gate result. */
export function extractDeepPathCCP(report: PipelineReport): DeepPathCCP | null {
  const typed = report.analyzer_results?.deep_path_ccp;
  if (typed) return typed;
  const raw = report.results?.deep_path_ccp;
  if (!raw || typeof raw !== "object") return null;
  return raw as DeepPathCCP;
}

/** Extract living analyzer routing audit. */
export function extractAnalyzerRouting(report: PipelineReport): AnalyzerRouting | null {
  const typed = report.analyzer_results?.analyzer_routing;
  if (typed) return typed;
  const raw = report.results?.analyzer_routing;
  if (!raw || typeof raw !== "object") return null;
  return raw as AnalyzerRouting;
}

/** Extract LLM override provenance entries. */
export function extractOverrideProvenance(report: PipelineReport): OverrideProvenanceEntry[] {
  const typed = report.analyzer_results?.override_provenance;
  if (typed && Array.isArray(typed)) return typed;
  const raw = report.results?.override_provenance;
  if (!Array.isArray(raw)) return [];
  return raw as OverrideProvenanceEntry[];
}

/** Combined trust-surface payload for Call Detail / Testlabb. */
export function extractTrustSurface(report: PipelineReport): {
  degradation: DegradationInfo | null;
  deepPathCCP: DeepPathCCP | null;
  analyzerRouting: AnalyzerRouting | null;
  overrideProvenance: OverrideProvenanceEntry[];
} {
  const fromTyped = report.analyzer_results
    ? {
        degradation: report.analyzer_results.degradation ?? null,
        deepPathCCP: report.analyzer_results.deep_path_ccp ?? null,
        analyzerRouting: report.analyzer_results.analyzer_routing ?? null,
        overrideProvenance: report.analyzer_results.override_provenance ?? [],
      }
    : null;
  if (
    fromTyped &&
    (fromTyped.degradation ||
      fromTyped.deepPathCCP ||
      fromTyped.analyzerRouting ||
      fromTyped.overrideProvenance.length > 0)
  ) {
    return fromTyped;
  }
  return trustFromResults(report.results);
}

// ---------------------------------------------------------------------------
// Call detail extraction (combines all above for /calls/[id])
// ---------------------------------------------------------------------------

export interface RealCallDetail {
  callId: string;
  transcript: { speaker: string; text: string; start: number }[];
  qa: CallQa | null;
  alerts: AlertItem[];
  llmJudge: LlmJudgeResult | null;
  emotionTimeline: EmotionPoint[];
  evidenceQuotes: string[];
  // Fas 5: typed analyzer outputs
  emotion: EmotionSegmentResult[];
  aspects: AspectItem[];
  derivedCallSentiment: {
    label: string;
    score: number;
    aspect_count: number;
    by_aspect: Record<string, number>;
    source: string;
  } | null;
  trajectory: TrajectoryResult | null;
  rootCause: RootCauseResult | null;
  coaching: CoachingResult | null;
  customerEffort: CustomerEffortResult | null;
  activeListening: ActiveListeningResult | null;
  empathy: EmpathyResult | null;
  resolutionProbability: ResolutionProbabilityResult | null;
  journey: MultiTurnJourneyResult | null;
  upsell: UpsellResult | null;
  dialect: DialectSensitivityResult | null;
  complianceRisk: ComplianceRiskResult | null;
  roleMetrics: RoleClassifierResult | null;
  predictive: PredictiveResult | null;
  unavailableAnalyzers: string[];
  trust: {
    degradation: DegradationInfo | null;
    deepPathCCP: DeepPathCCP | null;
    analyzerRouting: AnalyzerRouting | null;
    overrideProvenance: OverrideProvenanceEntry[];
  };
}

/** Build a full call detail object from a RealCall (transcript + report). */
export function buildCallDetail({ transcript, report }: RealCall): RealCallDetail {
  const qa = extractQa(report);
  const alerts = extractAlerts(report);
  const llmJudge = extractLlmJudge(report);
  const emotionTimeline = extractEmotionTimeline(report, transcript.segments);

  // Evidence quotes from QA criteria + alert evidence
  const evidenceQuotes: string[] = [];
  if (qa) {
    for (const c of qa.criteria) {
      if (c.passed !== null && c.evidence && c.evidence.length > 0) evidenceQuotes.push(c.evidence);
    }
  }
  for (const a of alerts) {
    for (const e of a.evidence_spans ?? []) {
      if (e.text) evidenceQuotes.push(String(e.text));
    }
  }

  return {
    callId: transcript.id,
    transcript: transcript.segments.map((s) => ({
      speaker: s.speaker,
      text: s.text,
      start: s.start,
    })),
    qa,
    alerts,
    llmJudge,
    emotionTimeline,
    evidenceQuotes: evidenceQuotes.slice(0, 10),
    // Fas 5: typed analyzer outputs
    emotion: extractEmotion(report),
    aspects: extractAspects(report),
    derivedCallSentiment: extractDerivedCallSentiment(report),
    trajectory: extractTrajectory(report),
    rootCause: extractRootCause(report),
    coaching: extractCoaching(report),
    customerEffort: extractCustomerEffort(report),
    activeListening: extractActiveListening(report),
    empathy: extractEmpathy(report),
    resolutionProbability: extractResolutionProbability(report),
    journey: extractJourney(report),
    upsell: extractUpsell(report),
    dialect: extractDialect(report),
    complianceRisk: extractComplianceRisk(report),
    roleMetrics: extractRoleMetrics(report),
    predictive: extractPredictive(report),
    unavailableAnalyzers: extractUnavailableAnalyzers(report),
    trust: extractTrustSurface(report),
  };
}

/** Map one real pipeline report (+ its source transcript metadata) to a CallRow. */
export function reportToCallRow({ transcript, report }: RealCall): CallRow {
  const overall = getOverallSentiment(report);
  const qa = extractQa(report);
  const alerts = report.results?.alerts;
  const alertCount = Array.isArray(alerts) ? alerts.length : 0;

  const agentId =
    (typeof transcript.meta.agent_id === "string" && transcript.meta.agent_id.trim()
      ? transcript.meta.agent_id.trim()
      : null) ??
    (typeof report.agent_id === "string" && report.agent_id.trim() ? report.agent_id.trim() : null);
  const assignmentStatus =
    (typeof transcript.meta.assignment_status === "string"
      ? transcript.meta.assignment_status
      : null) ??
    (typeof report.assignment_status === "string" ? report.assignment_status : null);
  const callType =
    (typeof transcript.meta.call_type === "string" ? transcript.meta.call_type : null) ??
    (typeof report.call_type === "string" ? report.call_type : null);
  const occurredAt =
    (typeof transcript.meta.occurred_at === "string" && transcript.meta.occurred_at.trim()
      ? transcript.meta.occurred_at.trim()
      : null) ??
    (typeof report.occurred_at === "string" && report.occurred_at.trim()
      ? report.occurred_at.trim()
      : null);
  const agentDisplay =
    agentId ??
    (transcript.meta.agent && transcript.meta.agent !== "Okänd"
      ? transcript.meta.agent
      : "Ej tilldelad");

  return {
    callId: transcript.id,
    title: transcript.title,
    agent: agentDisplay,
    agentId,
    assignmentStatus,
    callType,
    category: callType ?? transcript.meta.category,
    sentiment: overall.label,
    sentimentScore: overall.score,
    riskLevel: riskLevelFromQa(report),
    alertCount,
    qaPassed: qa?.passed ?? null,
    qaScore: qa?.score ?? null,
    durationS: transcript.meta.duration_s,
    timestamp: occurredAt,
  };
}

export function reportsToCallRows(calls: RealCall[]): CallRow[] {
  return calls.map(reportToCallRow);
}

// ---------------------------------------------------------------------------
// Executive Insights aggregation (cross-call KPIs for management overview)
// ---------------------------------------------------------------------------

export interface RiskMetrics {
  churnRisk: number;
  escalationRisk: number;
  satisfactionScore: number;
  riskLevel: string;
}

export interface ExecutiveKpis {
  totalCalls: number;
  avgQaScore: number | null;
  avgSentiment: number;
  totalAlerts: number;
  qaPassRate: number | null;
  avgChurnRisk: number;
  avgEscalationRisk: number;
  avgSatisfaction: number;
  criticalCalls: number;
  totalLlmCostUsd: number;
}

export interface AgentBenchmark {
  agent: string;
  calls: number;
  avgQaScore: number | null;
  avgSentiment: number;
  avgEmpathy: number | null;
  alertCount: number;
  avgChurnRisk: number;
}

export interface ExecutiveSummary {
  kpis: ExecutiveKpis;
  agentBenchmarks: AgentBenchmark[];
  riskDistribution: Record<string, number>;
  topAlertRules: { ruleId: string; count: number }[];
  categoryBreakdown: { category: string; calls: number; avgSentiment: number; avgQa: number | null }[];
}

/** Extract risk metrics from a pipeline report. */
export function extractRiskMetrics(report: PipelineReport): RiskMetrics {
  const risks = report.risks as Record<string, unknown> | undefined;
  return {
    churnRisk: Number(risks?.churn_risk ?? 0),
    escalationRisk: Number(risks?.escalation_risk ?? 0),
    satisfactionScore: Number(risks?.satisfaction_score ?? 0.5),
    riskLevel: String(risks?.risk_level ?? "medium"),
  };
}

/** Aggregate executive-level KPIs across all demo reports. */
export function aggregateExecutiveSummary(calls: RealCall[]): ExecutiveSummary {
  if (calls.length === 0) {
    return {
      kpis: {
        totalCalls: 0,
        avgQaScore: null,
        avgSentiment: 0,
        totalAlerts: 0,
        qaPassRate: null,
        avgChurnRisk: 0,
        avgEscalationRisk: 0,
        avgSatisfaction: 0,
        criticalCalls: 0,
        totalLlmCostUsd: 0,
      },
      agentBenchmarks: [],
      riskDistribution: {},
      topAlertRules: [],
      categoryBreakdown: [],
    };
  }

  const rows = reportsToCallRows(calls);
  const assessed = rows.filter((r) => r.qaPassed !== null);
  const sentiments = rows.map((r) => r.sentimentScore);
  const allAlerts = collectAllAlerts(calls);

  const riskMetrics = calls.map((c) => extractRiskMetrics(c.report));
  const avgChurnRisk = riskMetrics.reduce((s, r) => s + r.churnRisk, 0) / calls.length;
  const avgEscalationRisk = riskMetrics.reduce((s, r) => s + r.escalationRisk, 0) / calls.length;
  const avgSatisfaction = riskMetrics.reduce((s, r) => s + r.satisfactionScore, 0) / calls.length;
  const criticalCalls = riskMetrics.filter((r) => r.riskLevel === "critical").length;

  // LLM cost from llm_judge results
  let totalLlmCostUsd = 0;
  for (const c of calls) {
    const judge = extractLlmJudge(c.report);
    if (judge) totalLlmCostUsd += judge.total_cost_usd;
  }

  // Risk distribution
  const riskDistribution: Record<string, number> = {};
  for (const r of riskMetrics) {
    riskDistribution[r.riskLevel] = (riskDistribution[r.riskLevel] ?? 0) + 1;
  }

  // Top alert rules
  const ruleCounts = new Map<string, number>();
  for (const a of allAlerts) {
    ruleCounts.set(a.rule_id, (ruleCounts.get(a.rule_id) ?? 0) + 1);
  }
  const topAlertRules = [...ruleCounts.entries()]
    .map(([ruleId, count]) => ({ ruleId, count }))
    .sort((a, b) => b.count - a.count)
    .slice(0, 5);

  // Agent benchmarks
  const byAgent = new Map<string, RealCall[]>();
  for (const call of calls) {
    const rawAgent =
      call.transcript.meta.agent_id ??
      (call.transcript.meta.agent && call.transcript.meta.agent !== "Okänd"
        ? call.transcript.meta.agent
        : "Ej tilldelad");
    const list = byAgent.get(rawAgent) ?? [];
    list.push(call);
    byAgent.set(rawAgent, list);
  }

  const agentBenchmarks: AgentBenchmark[] = [];
  for (const [agent, agentCalls] of byAgent) {
    const agentRows = reportsToCallRows(agentCalls);
    const agentRisks = agentCalls.map((c) => extractRiskMetrics(c.report));
    const empathyScores = agentCalls
      .map((c) => {
        const ap = c.report.results?.agent_performance as Record<string, Record<string, unknown>> | undefined;
        const agentPerf = ap?.agent;
        return typeof agentPerf?.empathy_score === "number" ? agentPerf.empathy_score : null;
      })
      .filter((v): v is number => v !== null);

    agentBenchmarks.push({
      agent,
      calls: agentCalls.length,
      avgQaScore: averageQa(agentRows),
      avgSentiment: agentRows.reduce((s, r) => s + r.sentimentScore, 0) / agentRows.length,
      avgEmpathy: empathyScores.length > 0 ? empathyScores.reduce((s, v) => s + v, 0) / empathyScores.length : null,
      alertCount: agentRows.reduce((s, r) => s + r.alertCount, 0),
      avgChurnRisk: agentRisks.reduce((s, r) => s + r.churnRisk, 0) / agentRisks.length,
    });
  }
  agentBenchmarks.sort((a, b) => (b.avgQaScore ?? -1) - (a.avgQaScore ?? -1));

  // Category breakdown
  const byCategory = new Map<string, RealCall[]>();
  for (const call of calls) {
    const cat = call.transcript.meta.category;
    const list = byCategory.get(cat) ?? [];
    list.push(call);
    byCategory.set(cat, list);
  }
  const categoryBreakdown = [...byCategory.entries()].map(([category, catCalls]) => {
    const catRows = reportsToCallRows(catCalls);
    return {
      category,
      calls: catCalls.length,
      avgSentiment: catRows.reduce((s, r) => s + r.sentimentScore, 0) / catRows.length,
      avgQa: averageQa(catRows),
    };
  });

  const qaPassRate = assessed.length ? assessed.filter((r) => r.qaPassed).length / assessed.length : null;

  return {
    kpis: {
      totalCalls: calls.length,
      avgQaScore: averageQa(rows),
      avgSentiment: sentiments.reduce((s, v) => s + v, 0) / sentiments.length,
      totalAlerts: allAlerts.length,
      qaPassRate,
      avgChurnRisk,
      avgEscalationRisk,
      avgSatisfaction,
      criticalCalls,
      totalLlmCostUsd,
    },
    agentBenchmarks,
    riskDistribution,
    topAlertRules,
    categoryBreakdown,
  };
}
