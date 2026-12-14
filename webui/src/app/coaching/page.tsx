"use client";

import * as React from "react";
import Link from "next/link";
import { useQuery } from "@tanstack/react-query";
import {
  AlertTriangle,
  ArrowUpRight,
  CheckCircle2,
  ClipboardList,
  GraduationCap,
  Info,
  PhoneOff,
  ShieldAlert,
  Users,
  WifiOff,
} from "lucide-react";

import { AgentCallTypeChart, AgentTrendChart } from "@/components/charts/agent-coaching-charts";
import { CoachingPlansPanel } from "@/components/coaching-plans-panel";
import { EmptyState } from "@/components/empty-state";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Skeleton } from "@/components/ui/skeleton";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { useAgentPerformance } from "@/hooks/use-agent-performance";
import { useDemoReports } from "@/hooks/use-demo-reports";
import { apiClient } from "@/lib/api/client";
import {
  getEndingTypeLabel,
  getExclusionReasonLabel,
  getResolutionStatusMeta,
} from "@/lib/coaching-labels";
import {
  extractCallClosure,
  extractCoachingV2,
  extractConversationControl,
  extractQa,
  type RealCall,
} from "@/lib/real-data";

interface QueueEntry {
  call: RealCall;
  callId: string;
  title: string;
  agentDisplay: string;
  agentId: string | null;
  verified: boolean;
  occurredAt: string | null;
  approvalBlocked: boolean;
  abruptEnding: string | null;
  conflictCount: number;
  verifiedRecCount: number;
  openNeedsCount: number;
  topRecObservation: string | null;
  topRecTurnId: string | null;
  priorityScore: number;
}

function buildCoachingQueue(reports: RealCall[]): QueueEntry[] {
  const entries: QueueEntry[] = [];
  for (const call of reports) {
    const qa = extractQa(call.report);
    const v2 = extractCoachingV2(call.report);
    const closure = extractCallClosure(call.report);
    const control = extractConversationControl(call.report);

    const agentId =
      (typeof call.transcript.meta.agent_id === "string" && call.transcript.meta.agent_id.trim()
        ? call.transcript.meta.agent_id.trim()
        : null) ??
      (typeof call.report.agent_id === "string" && call.report.agent_id.trim()
        ? call.report.agent_id.trim()
        : null);
    const status = call.transcript.meta.assignment_status ?? call.report.assignment_status;
    const verified = status === "verified" && Boolean(agentId);
    const approvalBlocked = Boolean(qa?.approvalBlocked);
    const ending = closure?.ending_type ?? qa?.endingType ?? null;
    const abruptEnding = ending && ending !== "normal" ? ending : null;
    const conflictCount = v2?.conflicting_signals.length ?? 0;
    const verifiedRecs = v2?.verified_llm_recommendations ?? [];
    const openNeedsCount = closure?.open_needs_count ?? control?.open_needs_count ?? 0;

    const topRec = verifiedRecs[0] ?? null;
    const topRecTurnId = topRec?.evidence_refs[0]?.turn_id ?? topRec?.reviewed_range[0] ?? null;

    const priorityScore =
      (approvalBlocked ? 100 : 0) +
      (conflictCount > 0 ? 40 : 0) +
      (abruptEnding ? 30 : 0) +
      (openNeedsCount > 0 ? 20 : 0) +
      (verifiedRecs.length > 0 ? 10 : 0);

    entries.push({
      call,
      callId: call.transcript.id,
      title: call.transcript.title,
      agentDisplay: agentId ?? (call.transcript.meta.agent || "Ej tilldelad"),
      agentId,
      verified,
      occurredAt:
        (typeof call.transcript.meta.occurred_at === "string"
          ? call.transcript.meta.occurred_at
          : null) ??
        (typeof call.report.occurred_at === "string" ? call.report.occurred_at : null),
      approvalBlocked,
      abruptEnding,
      conflictCount,
      verifiedRecCount: verifiedRecs.length,
      openNeedsCount,
      topRecObservation: topRec?.observation ?? v2?.local_observations[0]?.observation ?? null,
      topRecTurnId,
      priorityScore,
    });
  }

  return entries.sort((a, b) => b.priorityScore - a.priorityScore);
}

export default function CoachingWorkspacePage() {
  const { calls, reports, isLoading: reportsLoading, isError, usingLiveData } = useDemoReports();
  const { rows: agents, usingVerifiedHistory } = useAgentPerformance(calls, reports, {
    usingLiveData,
  });

  const plansQuery = useQuery({
    queryKey: ["coaching-plans"],
    queryFn: () => apiClient.listCoachingPlans(),
    retry: false,
  });

  const [queueFilter, setQueueFilter] = React.useState<"all" | "attention" | "verified">("all");
  const [selectedAgentId, setSelectedAgentId] = React.useState<string>("");

  const queue = React.useMemo(() => buildCoachingQueue(reports), [reports]);
  const visibleQueue = React.useMemo(() => {
    if (queueFilter === "attention") {
      return queue.filter(
        (q) => q.approvalBlocked || q.conflictCount > 0 || Boolean(q.abruptEnding) || q.openNeedsCount > 0,
      );
    }
    if (queueFilter === "verified") {
      return queue.filter((q) => q.verified);
    }
    return queue;
  }, [queue, queueFilter]);

  const plans = plansQuery.data?.plans ?? [];
  const waitingPlansCount = plans.filter((p) => (p.sessions?.length ?? 0) === 0).length;
  const attentionCount = queue.filter(
    (q) => q.approvalBlocked || q.conflictCount > 0 || Boolean(q.abruptEnding),
  ).length;
  const verifiedAgents = React.useMemo(() => agents.map((a) => a.agent), [agents]);

  const activeAgentId = selectedAgentId || verifiedAgents[0] || "";
  const activeAgentRow = agents.find((a) => a.agent === activeAgentId) ?? null;
  const activeAgentReports = React.useMemo(
    () =>
      reports.filter((r) => {
        const id =
          (typeof r.transcript.meta.agent_id === "string"
            ? r.transcript.meta.agent_id.trim()
            : "") ||
          (typeof r.report.agent_id === "string" ? r.report.agent_id.trim() : "") ||
          r.transcript.meta.agent;
        if (!usingVerifiedHistory) return id === activeAgentId;
        const st = r.transcript.meta.assignment_status ?? r.report.assignment_status;
        return id === activeAgentId && st === "verified";
      }),
    [activeAgentId, reports, usingVerifiedHistory],
  );

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="flex items-center gap-2 text-xl font-semibold tracking-tight">
            <GraduationCap className="size-5" />
            Coachning
          </h1>
          <p className="text-sm text-muted-foreground">
            Evidensdriven coachkö, samtalsstyrning, verifierad telefonistuppföljning och utvecklingsplaner.
          </p>
        </div>
        <Button variant="outline" size="sm" asChild>
          <Link href="/agents">Till Agentprestanda</Link>
        </Button>
      </div>

      {/* KPI overview strip */}
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        <Card>
          <CardContent className="flex flex-col gap-1 p-4">
            <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <ShieldAlert className="size-3.5" />
              Samtal att granska
            </span>
            <span className="text-2xl font-semibold tabular-nums">{attentionCount}</span>
            <span className="text-[11px] text-muted-foreground">
              Blockeringar, konflikter eller brustna avslut
            </span>
          </CardContent>
        </Card>
        <Card>
          <CardContent className="flex flex-col gap-1 p-4">
            <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <ClipboardList className="size-3.5" />
              Utvecklingsplaner
            </span>
            <span className="text-2xl font-semibold tabular-nums">{plans.length}</span>
            <span className="text-[11px] text-muted-foreground">
              {waitingPlansCount} inväntar första session
            </span>
          </CardContent>
        </Card>
        <Card>
          <CardContent className="flex flex-col gap-1 p-4">
            <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <Users className="size-3.5" />
              Telefonister i uppföljning
            </span>
            <span className="text-2xl font-semibold tabular-nums">{agents.length}</span>
            <span className="text-[11px] text-muted-foreground">
              {usingVerifiedHistory ? "Endast verifierad historik" : "Demosamtal (urval)"}
            </span>
          </CardContent>
        </Card>
        <Card>
          <CardContent className="flex flex-col gap-1 p-4">
            <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
              <CheckCircle2 className="size-3.5" />
              Totalt i kö
            </span>
            <span className="text-2xl font-semibold tabular-nums">{queue.length}</span>
            <span className="text-[11px] text-muted-foreground">
              Analyserade samtal redo för granskning
            </span>
          </CardContent>
        </Card>
      </div>

      <Tabs defaultValue="queue">
        <TabsList className="w-fit flex-wrap">
          <TabsTrigger value="queue">Coachkö &amp; samtal</TabsTrigger>
          <TabsTrigger value="plans">Utvecklingsplaner</TabsTrigger>
          <TabsTrigger value="agents">Telefonister</TabsTrigger>
        </TabsList>

        {/* Tab 1: Coaching Queue */}
        <TabsContent value="queue" className="flex flex-col gap-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <p className="text-xs text-muted-foreground">
              Sorterad med kritiska QA-blockeringar, signaldivergenser och öppna kundbehov överst.
            </p>
            <div className="flex flex-wrap gap-1.5">
              <Button
                type="button"
                size="sm"
                variant={queueFilter === "all" ? "default" : "outline"}
                onClick={() => setQueueFilter("all")}
              >
                Alla ({queue.length})
              </Button>
              <Button
                type="button"
                size="sm"
                variant={queueFilter === "attention" ? "default" : "outline"}
                onClick={() => setQueueFilter("attention")}
              >
                Kräver fokus ({attentionCount})
              </Button>
              <Button
                type="button"
                size="sm"
                variant={queueFilter === "verified" ? "default" : "outline"}
                onClick={() => setQueueFilter("verified")}
              >
                Verifierad telefonist ({queue.filter((q) => q.verified).length})
              </Button>
            </div>
          </div>

          {reportsLoading ? (
            <div className="flex flex-col gap-3">
              {Array.from({ length: 3 }).map((_, i) => (
                <Skeleton key={i} className="h-24 w-full" />
              ))}
            </div>
          ) : isError ? (
            <EmptyState
              icon={WifiOff}
              title="Kunde inte hämta samtalskön"
              hint="Kontrollera att backend-API:et körs."
            />
          ) : visibleQueue.length === 0 ? (
            <EmptyState
              icon={GraduationCap}
              title="Inga samtal matchar valt filter"
              hint="Byt filter eller analysera fler samtal i Transkribering."
            />
          ) : (
            <div className="flex flex-col gap-3">
              {visibleQueue.map((item) => (
                <Card key={item.callId} data-testid={`coaching-queue-item-${item.callId}`}>
                  <CardContent className="flex flex-col gap-2.5 p-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="font-semibold text-foreground">{item.title}</span>
                        <Badge variant={item.verified ? "success" : "outline"}>
                          {item.verified ? `Verifierad: ${item.agentDisplay}` : item.agentDisplay}
                        </Badge>
                        {item.occurredAt ? (
                          <span className="text-xs text-muted-foreground">
                            {item.occurredAt.slice(0, 10)}
                          </span>
                        ) : null}
                      </div>
                      <div className="flex items-center gap-1.5">
                        {item.topRecTurnId ? (
                          <Button variant="outline" size="sm" asChild className="h-7 px-2 text-xs">
                            <Link
                              href={`/calls/${item.callId}?turn=${encodeURIComponent(item.topRecTurnId)}`}
                            >
                              Till evidens ({item.topRecTurnId})
                            </Link>
                          </Button>
                        ) : null}
                        <Button size="sm" asChild className="h-7 gap-1 px-2.5 text-xs">
                          <Link href={`/calls/${item.callId}`}>
                            Öppna samtal
                            <ArrowUpRight className="size-3.5" />
                          </Link>
                        </Button>
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-1.5 text-xs">
                      {item.approvalBlocked ? (
                        <Badge variant="destructive" className="gap-1">
                          <ShieldAlert className="size-3" />
                          Kritiskt krav blockerat
                        </Badge>
                      ) : null}
                      {item.conflictCount > 0 ? (
                        <Badge variant="warning" className="gap-1">
                          <AlertTriangle className="size-3" />
                          {item.conflictCount} motstridig(a) signal(er)
                        </Badge>
                      ) : null}
                      {item.abruptEnding ? (
                        <Badge variant="warning" className="gap-1">
                          <PhoneOff className="size-3" />
                          {getEndingTypeLabel(item.abruptEnding)}
                        </Badge>
                      ) : null}
                      {item.openNeedsCount > 0 ? (
                        <Badge variant="outline">
                          {item.openNeedsCount} öppet behov (
                          {
                            getResolutionStatusMeta(
                              extractCallClosure(item.call.report)?.resolution_status ?? "pending",
                            ).label
                          }
                          )
                        </Badge>
                      ) : null}
                      {item.verifiedRecCount > 0 ? (
                        <Badge variant="success">
                          {item.verifiedRecCount} verifierat modellråd
                        </Badge>
                      ) : null}
                    </div>

                    {item.topRecObservation ? (
                      <p className="text-xs text-muted-foreground">{item.topRecObservation}</p>
                    ) : null}
                  </CardContent>
                </Card>
              ))}
            </div>
          )}
        </TabsContent>

        {/* Tab 2: Development Plans */}
        <TabsContent value="plans">
          <CoachingPlansPanel suggestedAgents={verifiedAgents} />
        </TabsContent>

        {/* Tab 3: Agent Coaching View (non-ranking) */}
        <TabsContent value="agents" className="flex flex-col gap-4">
          {agents.length === 0 ? (
            <EmptyState
              icon={Users}
              title="Inga telefonister tillgängliga ännu"
              hint="Verifiera telefonistkopplingen på enskilda samtal för att följa individuell historik."
            />
          ) : (
            <>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center gap-2 text-xs text-muted-foreground">
                  <Info className="size-4 shrink-0 text-primary" />
                  <span>
                    Enskild telefonistöversikt utan rangordning. Endast verifierade samtal räknas i live-läge.
                  </span>
                </div>
                <select
                  aria-label="Välj telefonist"
                  className="h-8 rounded-md border border-input bg-background px-2.5 text-xs"
                  value={activeAgentId}
                  onChange={(e) => setSelectedAgentId(e.target.value)}
                >
                  {agents.map((a) => (
                    <option key={a.agent} value={a.agent}>
                      {a.agent} ({a.calls} samtal)
                    </option>
                  ))}
                </select>
              </div>

              {activeAgentRow ? (
                <>
                  <Card>
                    <CardHeader>
                      <CardTitle className="flex items-center justify-between text-base">
                        <span>{activeAgentRow.agent}</span>
                        <Badge variant={activeAgentRow.verifiedHistory ? "success" : "outline"}>
                          {activeAgentRow.verifiedHistory ? "Verifierad historik" : "Urval"}
                        </Badge>
                      </CardTitle>
                      <CardDescription>
                        {activeAgentRow.calls} inkluderade samtal · Snitt QA:{" "}
                        {activeAgentRow.avgQaScore !== null
                          ? `${Math.round(activeAgentRow.avgQaScore)}/100`
                          : "Ej bedömt"}
                        {" · "}Empati:{" "}
                        {activeAgentRow.empathyScore !== null
                          ? `${Math.round(activeAgentRow.empathyScore * 100)} %`
                          : "Ej bedömt"}
                      </CardDescription>
                    </CardHeader>
                    {activeAgentRow.excludedCount > 0 ? (
                      <CardContent className="text-xs text-muted-foreground">
                        Exkluderade samtal: {activeAgentRow.excludedCount} (
                        {Object.entries(activeAgentRow.excludedByReason)
                          .map(([r, n]) => `${getExclusionReasonLabel(r)}: ${n}`)
                          .join(", ")}
                        )
                      </CardContent>
                    ) : null}
                  </Card>

                  <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
                    <AgentTrendChart agentId={activeAgentRow.agent} reports={activeAgentReports} />
                    <AgentCallTypeChart
                      agentId={activeAgentRow.agent}
                      byCallType={activeAgentRow.byCallType}
                    />
                  </div>
                </>
              ) : null}
            </>
          )}
        </TabsContent>
      </Tabs>
    </div>
  );
}
