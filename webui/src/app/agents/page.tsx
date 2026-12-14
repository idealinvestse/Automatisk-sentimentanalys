"use client";

import { Users, AlertTriangle, WifiOff, Info } from "lucide-react";

import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";
import { EmptyState } from "@/components/empty-state";
import { useDemoReports } from "@/hooks/use-demo-reports";
import { useAgentPerformance } from "@/hooks/use-agent-performance";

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
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
