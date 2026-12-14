"use client";

import Link from "next/link";
import { Users, AlertTriangle, WifiOff, Info } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { EmptyState } from "@/components/empty-state";
import { CoachingPlansPanel } from "@/components/coaching-plans-panel";
import { AgentCallTypeChart } from "@/components/charts/agent-coaching-charts";
import { useDemoReports } from "@/hooks/use-demo-reports";
import { useAgentPerformance } from "@/hooks/use-agent-performance";
import type { CoachingV2Recommendation } from "@/lib/api/client";
import { getExclusionReasonLabel } from "@/lib/coaching-labels";
import { extractCoachingV2, type RealCall } from "@/lib/real-data";

const TREND_LABEL: Record<string, string> = {
  improving: "Förbättring",
  declining: "Försämring",
  stable: "Stabil",
  insufficient_data: "Otillräckligt underlag",
  not_evaluable: "Ej bedömbart",
};

const TREND_REASON_LABEL: Record<string, string> = {
  missing_occurred_at: "Saknar samtalstidpunkt",
  insufficient_observations: "Färre än 4 empatimätningar",
};

const PRIORITY_RANK: Record<string, number> = { high: 0, medium: 1, low: 2 };
const PRIORITY_LABEL: Record<string, string> = { high: "Hög", medium: "Medel", low: "Låg" };

function eligibleAgentReports(
  agentName: string,
  reports: RealCall[],
  usingLiveData: boolean,
): RealCall[] {
  if (!usingLiveData) {
    return reports.filter((r) => r.transcript.meta.agent === agentName);
  }
  return reports.filter((r) => {
    const id =
      (typeof r.transcript.meta.agent_id === "string" ? r.transcript.meta.agent_id.trim() : "") ||
      (typeof r.report.agent_id === "string" ? r.report.agent_id.trim() : "");
    const status = r.transcript.meta.assignment_status ?? r.report.assignment_status;
    return id === agentName && status === "verified";
  });
}

function collectAgentCoachingFocus(
  agentName: string,
  reports: RealCall[],
  usingLiveData: boolean,
): Array<{ callId: string; rec: CoachingV2Recommendation }> {
  const items: Array<{ callId: string; rec: CoachingV2Recommendation }> = [];
  for (const call of eligibleAgentReports(agentName, reports, usingLiveData)) {
    const v2 = extractCoachingV2(call.report);
    if (!v2) continue;
    for (const rec of v2.verified_llm_recommendations) {
      items.push({ callId: call.transcript.id, rec });
    }
  }
  return items
    .sort((a, b) => (PRIORITY_RANK[a.rec.priority] ?? 9) - (PRIORITY_RANK[b.rec.priority] ?? 9))
    .slice(0, 2);
}

export default function AgentsPage() {
  const { calls, reports, isLoading: reportsLoading, isError, usingLiveData } = useDemoReports();
  const {
    rows: agents,
    isLoading: agentsLoading,
    unassignedOrUnverifiedCount,
    usingVerifiedHistory,
  } = useAgentPerformance(calls, reports, { usingLiveData });
  const isLoading = reportsLoading || (calls.length > 0 && agentsLoading && agents.length === 0);

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Agentprestanda</h1>
          <p className="text-sm text-muted-foreground">
            {usingVerifiedHistory ? (
              <>
                Verifierad och kronologiskt ordnad agenthistorik via{" "}
                <code>GET /agents/&#123;agent_id&#125;/performance</code>.
              </>
            ) : (
              <>
                Sentiment, QA-poäng och larm per agent över demosamtalen via{" "}
                <code>POST /agent_performance/&#123;agent_id&#125;</code> (urval, ej verifierad
                serverhistorik).
              </>
            )}
          </p>
        </div>
        <Button variant="outline" size="sm" asChild>
          <Link href="/coaching">Öppna coacharbetsyta</Link>
        </Button>
      </div>

      {usingLiveData && unassignedOrUnverifiedCount > 0 ? (
        <div className="flex items-center gap-2 rounded-md border border-border bg-muted/40 px-3 py-2 text-xs text-muted-foreground">
          <Info className="size-4 shrink-0 text-primary" />
          <span>
            {unassignedOrUnverifiedCount} samtal saknar verifierad telefonistkoppling och
            undantas från individuell uppföljning (fortsatt öppna för anonym fallgranskning).
          </span>
        </div>
      ) : null}

      {isLoading ? (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {Array.from({ length: 3 }).map((_, i) => (
            <Skeleton key={i} className="h-36 w-full" />
          ))}
        </div>
      ) : isError ? (
        <EmptyState
          icon={WifiOff}
          title="Kunde inte hämta agentdata"
          hint="Kontrollera att backend-API:et körs och är nåbart från webui."
        />
      ) : agents.length === 0 ? (
        <EmptyState
          icon={Users}
          title="Inga verifierade telefonistsamtal att aggregera"
          hint="Verifiera telefonistkopplingen på enskilda samtal under Översikt för att följa individuell historik."
        />
      ) : (
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {agents.map((agent) => (
            <Card key={agent.agent}>
              <CardHeader className="flex-row items-center justify-between gap-2 space-y-0">
                <div className="flex items-center gap-2">
                  <div className="flex size-9 items-center justify-center rounded-full bg-primary/10 text-primary">
                    <Users className="size-4" />
                  </div>
                  <div className="flex flex-col">
                    <CardTitle className="text-sm font-semibold text-foreground">
                      {agent.agent}
                    </CardTitle>
                    <CardDescription>{agent.calls} samtal</CardDescription>
                  </div>
                </div>
                <div className="flex flex-wrap items-center justify-end gap-1.5">
                  <Badge
                    variant={
                      agent.source !== "api"
                        ? "warning"
                        : agent.verifiedHistory
                          ? "success"
                          : "outline"
                    }
                  >
                    {agent.source !== "api"
                      ? "Lokal fallback"
                      : agent.verifiedHistory
                        ? "Verifierad historik"
                        : "Urval (ej verifierad)"}
                  </Badge>
                  {agent.alertCount > 0 ? (
                    <Badge variant="warning" className="gap-1">
                      <AlertTriangle className="size-3" />
                      {agent.alertCount}
                    </Badge>
                  ) : null}
                </div>
              </CardHeader>
              <CardContent className="grid grid-cols-2 gap-3">
                <div className="flex flex-col gap-0.5">
                  <span className="text-xs text-muted-foreground">Snitt-sentiment</span>
                  <span className="text-lg font-semibold">
                    {Math.round(agent.avgSentiment * 100)}%
                  </span>
                </div>
                <div className="flex flex-col gap-0.5">
                  <span className="text-xs text-muted-foreground">QA-poäng</span>
                  <span
                    className={`text-lg font-semibold ${
                      agent.avgQaScore === null ? "" : agent.avgQaScore >= 75 ? "text-success" : "text-warning-text"
                    }`}
                  >
                    {agent.avgQaScore === null ? "-" : Math.round(agent.avgQaScore) + "/100"}
                  </span>
                </div>
                {agent.empathyScore !== null ? (
                  <div className="col-span-2 flex flex-col gap-0.5 border-t border-border pt-2">
                    <span className="text-xs text-muted-foreground">
                      Empati ({agent.verifiedHistory ? "verifierad historik" : "urvalsaggregat"})
                    </span>
                    <span className="text-sm font-medium">
                      {Math.round(agent.empathyScore * 100)}%
                    </span>
                  </div>
                ) : null}
                <div className="col-span-2 flex flex-wrap items-center justify-between gap-2 border-t border-border pt-2 text-xs">
                  <span className="text-muted-foreground">
                    Empatitrend:{" "}
                    <span className="font-medium text-foreground">
                      {TREND_LABEL[agent.trend] ?? agent.trend}
                    </span>
                  </span>
                  {agent.trendReason ? (
                    <span className="text-muted-foreground">
                      {TREND_REASON_LABEL[agent.trendReason] ?? agent.trendReason}
                    </span>
                  ) : null}
                </div>
                {agent.excludedCount > 0 ? (
                  <div className="col-span-2 text-xs text-muted-foreground">
                    Exkluderade samtal: {agent.excludedCount}
                    {Object.keys(agent.excludedByReason).length > 0
                      ? ` (${Object.entries(agent.excludedByReason)
                          .map(([r, n]) => `${getExclusionReasonLabel(r)}: ${n}`)
                          .join(", ")})`
                      : ""}
                  </div>
                ) : null}
                {agent.complianceFlagCount > 0 ? (
                  <div className="col-span-2 flex items-center gap-1.5 border-t border-border pt-2">
                    <Badge variant="destructive" className="text-[10px]">
                      {agent.complianceFlagCount} compliance-flagg
                      {agent.complianceFlagCount === 1 ? "" : "or"}
                    </Badge>
                  </div>
                ) : null}

                {(() => {
                  const focusItems = collectAgentCoachingFocus(
                    agent.agent,
                    reports,
                    usingLiveData,
                  );
                  return (
                    <div
                      className="col-span-2 flex flex-col gap-2 border-t border-border pt-2"
                      data-testid={`agent-coaching-focus-${agent.agent}`}
                    >
                      <span className="text-xs font-medium text-muted-foreground">
                        Coachningsfokus ({agent.verifiedHistory ? "verifierade samtal" : "urval"})
                      </span>
                      {focusItems.length === 0 ? (
                        <span className="text-xs text-muted-foreground">
                          Inga verifierade modellråd för denna telefonist ännu.
                        </span>
                      ) : (
                        focusItems.map(({ callId, rec }) => {
                          const anchorTurn =
                            rec.evidence_refs[0]?.turn_id ?? rec.reviewed_range[0] ?? null;
                          return (
                            <div
                              key={`${callId}-${rec.id}`}
                              className="flex flex-col gap-1 rounded border p-2 text-xs"
                            >
                              <div className="flex flex-wrap items-center justify-between gap-1">
                                <div className="flex flex-wrap items-center gap-1">
                                  <Badge variant="outline" className="text-[10px]">
                                    {PRIORITY_LABEL[rec.priority] ?? rec.priority}
                                  </Badge>
                                  <Badge variant="secondary" className="text-[10px]">
                                    {rec.source === "llm" ? "LLM" : rec.source === "rule" ? "Regel" : "Granskad"}
                                  </Badge>
                                </div>
                                {anchorTurn ? (
                                  <Link
                                    href={`/calls/${callId}?turn=${encodeURIComponent(anchorTurn)}`}
                                    data-testid={`agent-coaching-link-${callId}-${anchorTurn}`}
                                    className="font-mono text-[11px] font-medium text-primary hover:underline"
                                  >
                                    Öppna {callId} · {anchorTurn}
                                  </Link>
                                ) : null}
                              </div>
                              <p className="text-foreground">{rec.observation}</p>
                            </div>
                          );
                        })
                      )}
                    </div>
                  );
                })()}
              </CardContent>
            </Card>
          ))}
        </div>
      )}

      {agents.some((a) => Object.keys(a.byCallType).length > 0) ? (
        <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
          {agents
            .filter((a) => Object.keys(a.byCallType).length > 0)
            .slice(0, 4)
            .map((a) => (
              <AgentCallTypeChart
                key={`chart-${a.agent}`}
                agentId={a.agent}
                byCallType={a.byCallType}
              />
            ))}
        </div>
      ) : null}

      <CoachingPlansPanel suggestedAgents={agents.map((a) => a.agent)} />
    </div>
  );
}
