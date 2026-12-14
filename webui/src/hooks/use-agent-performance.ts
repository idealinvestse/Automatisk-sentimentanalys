"use client";

import { useQueries } from "@tanstack/react-query";

import {
  apiClient,
  type AgentHistoryPerformanceResponse,
  type AgentPerformanceResponse,
} from "@/lib/api/client";
import type { RealCall } from "@/lib/real-data";
import { buildCallSelectionKey } from "@/lib/selection-key";
import { useCallsStore } from "@/lib/store/calls";
import { averageQa, summarizeAgents, type CallRow } from "@/lib/mock-data";

export interface AgentPerformanceRow {
  agent: string;
  calls: number;
  /** 0..1, derived from this agent's CallRows (always available). */
  avgSentiment: number;
  /** 0..100, derived from this agent's CallRows or server history. */
  avgQaScore: number | null;
  alertCount: number;
  /** 0..1 empathy score from server history or Fas 4 /agent_performance aggregate. */
  empathyScore: number | null;
  /** Count of compliance flags across the agent's calls. */
  complianceFlagCount: number;
  /** Chronological trend status (never defaulted to "stable" without occurred_at). */
  trend: string;
  trendReason?: string | null;
  /** Number of calls excluded by server attribution/range checks. */
  excludedCount: number;
  excludedByReason: Record<string, number>;
  includedCallIds: string[];
  byCallType: AgentHistoryPerformanceResponse["by_call_type"];
  /** True only when computed via GET /agents/{agent_id}/performance on verified calls. */
  verifiedHistory: boolean;
  selectionWarning?: string | null;
  /** Whether metrics came from the API or fell back locally. */
  source: "api" | "local";
}

function isVerifiedForAgent(call: RealCall, agentId: string): boolean {
  const metaAgent =
    typeof call.transcript.meta.agent_id === "string"
      ? call.transcript.meta.agent_id.trim()
      : null;
  const reportAgent =
    typeof call.report.agent_id === "string" ? call.report.agent_id.trim() : null;
  const resolved = metaAgent ?? reportAgent;
  if (resolved !== agentId) return false;
  const status = call.transcript.meta.assignment_status ?? call.report.assignment_status;
  return status === "verified";
}

/**
 * Fetch agent performance from `GET /agents/{agent_id}/performance` when live
 * server-attributed calls exist, or `POST /agent_performance/{agent_id}` for
 * unverified demo selections.
 */
export function useAgentPerformance(
  calls: CallRow[],
  reports: RealCall[],
  options: { usingLiveData?: boolean } = {},
) {
  const usingLiveData = Boolean(options.usingLiveData);
  const callsRevision = useCallsStore((state) => state.revision);

  const verifiedAgentsMap = new Map<string, RealCall[]>();
  let unassignedOrUnverifiedCount = 0;

  if (usingLiveData) {
    for (const report of reports) {
      const metaAgent =
        typeof report.transcript.meta.agent_id === "string"
          ? report.transcript.meta.agent_id.trim()
          : null;
      const reportAgent =
        typeof report.report.agent_id === "string" ? report.report.agent_id.trim() : null;
      const candidateId = metaAgent ?? reportAgent;
      const status = report.transcript.meta.assignment_status ?? report.report.assignment_status;
      if (candidateId && status === "verified") {
        const list = verifiedAgentsMap.get(candidateId) ?? [];
        list.push(report);
        verifiedAgentsMap.set(candidateId, list);
      } else {
        unassignedOrUnverifiedCount += 1;
      }
    }
  }

  const verifiedAgentIds = Array.from(verifiedAgentsMap.keys()).sort();
  const localSummaries = summarizeAgents(calls);
  const demoAgentIds = localSummaries.map((s) => s.agent);

  const historyQueries = useQueries({
    queries: usingLiveData
      ? verifiedAgentIds.map((agentId) => {
          const agentReports = verifiedAgentsMap.get(agentId) ?? [];
          const selection = buildCallSelectionKey(agentReports, { agentId, history: true });
          return {
            queryKey: ["agent_history_performance", "v3", agentId, selection.key, callsRevision],
            queryFn: () => apiClient.getAgentHistoryPerformance<AgentHistoryPerformanceResponse>(agentId),
            enabled: agentId.length > 0,
            staleTime: selection.stable ? 5 * 60_000 : 0,
            gcTime: selection.stable ? 5 * 60_000 : 0,
            retry: 1,
          };
        })
      : [],
  });

  const selectionQueries = useQueries({
    queries: !usingLiveData
      ? demoAgentIds.map((agentId) => {
          const agentReports = reports.filter((r) => r.transcript.meta.agent === agentId);
          const segmentsList = agentReports.map((r) => r.transcript.segments);
          const selection = buildCallSelectionKey(agentReports, { agentId, window: "7d" });
          return {
            queryKey: ["agent_performance", "v3", agentId, selection.key, callsRevision],
            queryFn: () =>
              apiClient.getAgentPerformance<AgentPerformanceResponse>(agentId, segmentsList),
            enabled: segmentsList.length > 0,
            staleTime: selection.stable ? 5 * 60_000 : 0,
            gcTime: selection.stable ? 5 * 60_000 : 0,
            retry: 1,
          };
        })
      : [],
  });

  if (usingLiveData) {
    const isLoading = historyQueries.some((q) => q.isLoading);
    const rows: AgentPerformanceRow[] = verifiedAgentIds.map((agentId, i) => {
      const api = historyQueries[i]?.data;
      const matchingRows = calls.filter((row) =>
        reports.some((rep) => rep.transcript.id === row.callId && isVerifiedForAgent(rep, agentId)),
      );
      const localAvgSentiment =
        matchingRows.length > 0
          ? matchingRows.reduce((s, r) => s + r.sentimentScore, 0) / matchingRows.length
          : 0;
      const localAlerts = matchingRows.reduce((s, r) => s + r.alertCount, 0);
      const localQa = averageQa(matchingRows);
      const apiEmp = api?.averages?.empathy_score;
      const apiQa = api?.averages?.qa_score;

      return {
        agent: agentId,
        calls: api?.included_count ?? matchingRows.length,
        avgSentiment: localAvgSentiment,
        avgQaScore: typeof apiQa === "number" ? apiQa : localQa,
        alertCount: localAlerts,
        empathyScore: typeof apiEmp === "number" ? apiEmp : null,
        complianceFlagCount: api?.total_compliance_flags ?? 0,
        trend: api?.trend_empathy ?? "not_evaluable",
        trendReason: api?.trend_reason ?? null,
        excludedCount: api?.excluded_count ?? 0,
        excludedByReason: api?.excluded_by_reason ?? {},
        includedCallIds: api?.included_call_ids ?? [],
        byCallType: api?.by_call_type ?? {},
        verifiedHistory: true,
        source: api ? "api" : "local",
      };
    });

    return { rows, isLoading, unassignedOrUnverifiedCount, usingVerifiedHistory: true };
  }

  const isLoading = selectionQueries.some((q) => q.isLoading);
  const rows: AgentPerformanceRow[] = localSummaries.map((local, i) => {
    const resp = selectionQueries[i]?.data;
    const api = resp?.metrics;
    const empathyScore = api?.averages?.empathy_score;
    return {
      agent: local.agent,
      calls: local.calls,
      avgSentiment: local.avgSentiment,
      avgQaScore: local.avgQaScore,
      alertCount: local.alertCount,
      empathyScore: typeof empathyScore === "number" ? empathyScore : null,
      complianceFlagCount: api?.total_compliance_flags ?? 0,
      trend: typeof api?.trend_empathy === "string" ? api.trend_empathy : "not_evaluable",
      trendReason:
        typeof api?.trend_reason === "string" ? api.trend_reason : "missing_occurred_at",
      excludedCount: 0,
      excludedByReason: {},
      includedCallIds: [],
      byCallType: {},
      verifiedHistory: Boolean(resp?.verified_history),
      selectionWarning:
        resp?.selection_warning ?? "submitted_selection_not_verified_history",
      source: api ? "api" : "local",
    };
  });

  return { rows, isLoading, unassignedOrUnverifiedCount: 0, usingVerifiedHistory: false };
}
