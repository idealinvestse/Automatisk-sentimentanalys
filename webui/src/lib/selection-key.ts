import type { RealCall } from "@/lib/real-data";

export interface SelectionKeyResult {
  key: string;
  stable: boolean;
}

function fnv1a32(input: string, seed: number): string {
  let hash = seed >>> 0;
  for (let i = 0; i < input.length; i += 1) {
    hash ^= input.charCodeAt(i);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash.toString(16).padStart(8, "0");
}

function hashCanonical(value: unknown): string {
  const raw = JSON.stringify(value) ?? "";
  return [
    fnv1a32(raw, 0x811c9dc5),
    fnv1a32(raw, 0x9e3779b1),
    fnv1a32(raw, 0x85ebca6b),
    fnv1a32(raw, 0xc2b2ae35),
  ].join("");
}

function optionalField(obj: unknown, key: string): string | number | boolean | null {
  if (!obj || typeof obj !== "object") return null;
  const val = (obj as Record<string, unknown>)[key];
  if (typeof val === "string" || typeof val === "number" || typeof val === "boolean") {
    return val;
  }
  return null;
}

function extractEmpathyScore(report: RealCall["report"] | undefined): number | null {
  const ap = report?.results?.agent_performance;
  if (!ap || typeof ap !== "object") return null;
  const agent = (ap as Record<string, unknown>).agent;
  if (!agent || typeof agent !== "object") return null;
  const empathy = (agent as Record<string, unknown>).empathy_score;
  return typeof empathy === "number" && Number.isFinite(empathy) ? empathy : null;
}

/**
 * Builds a deterministic, PII-free selection key from call identities, metadata,
 * revisions, and segment timing/speaker structure (never raw transcript text).
 */
export function buildCallSelectionKey(
  reports: RealCall[],
  context: Record<string, string | number | boolean | null | undefined> = {},
): SelectionKeyResult {
  if (reports.length === 0) {
    return {
      key: `empty:${hashCanonical({ version: "v2", context })}`,
      stable: false,
    };
  }

  let allStable = true;
  const entries = reports.map((call, idx) => {
    const transcript = call.transcript;
    const report = call.report;
    const transcriptId = typeof transcript?.id === "string" ? transcript.id.trim() : "";
    const reportCallId = typeof report?.call_id === "string" ? report.call_id.trim() : "";
    const resolvedId = transcriptId || reportCallId;
    if (!resolvedId) {
      allStable = false;
    }

    const segments = Array.isArray(transcript?.segments) ? transcript.segments : [];
    const sentiments = Array.isArray(report?.sentiment_results) ? report.sentiment_results : [];
    const qaScore = report?.results?.qa?.overall_qa_score;

    return {
      idx,
      id: resolvedId || null,
      call_id: reportCallId || null,
      agent: transcript?.meta?.agent ?? null,
      agent_id: transcript?.meta?.agent_id ?? null,
      assignment_status: transcript?.meta?.assignment_status ?? null,
      call_type: transcript?.meta?.call_type ?? null,
      customer_id: transcript?.meta?.customer_id ?? report?.customer?.customer_id ?? null,
      duration_s: transcript?.meta?.duration_s ?? null,
      category: transcript?.meta?.category ?? null,
      occurred_at: optionalField(transcript?.meta, "occurred_at") ?? optionalField(report, "occurred_at"),
      revision: optionalField(report, "revision") ?? optionalField(transcript?.meta, "revision"),
      method_version: optionalField(report, "method_version"),
      report_timestamp: typeof report?.timestamp === "string" ? report.timestamp : null,
      mode: report?.mode ?? null,
      qa_score: typeof qaScore === "number" && Number.isFinite(qaScore) ? qaScore : null,
      empathy_score: extractEmpathyScore(report),
      seg_count: segments.length,
      seg_spans: segments.map((seg) => [seg.start ?? null, seg.end ?? null, seg.speaker ?? null]),
      sentiments: sentiments.map((s) => [
        s?.label ?? null,
        typeof s?.score === "number" && Number.isFinite(s.score) ? s.score : null,
      ]),
    };
  });

  const digest = hashCanonical({
    version: "v2",
    context,
    entries,
  });

  return {
    key: `${allStable ? "v2" : "unstable"}:${digest}`,
    stable: allStable,
  };
}
