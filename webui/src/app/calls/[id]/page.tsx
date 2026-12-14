"use client";

import Link from "next/link";
import { notFound, useParams, useSearchParams } from "next/navigation";
import { useQuery } from "@tanstack/react-query";
import {
  ArrowLeft,
  Quote,
  FileSearch,
  ShieldAlert,
  PhoneOff,
  Gauge,
  Heart,
  CheckCircle2,
  TrendingUp,
} from "lucide-react";
import * as React from "react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { EmptyState } from "@/components/empty-state";
import { DegradedBanner } from "@/components/degraded-banner";
import { CallCoachingTimeline } from "@/components/charts/call-coaching-timeline";
import { AssessmentReviewPanel } from "@/components/coaching/assessment-review-panel";
import { CallClosurePanel } from "@/components/coaching/call-closure-panel";
import { ConversationControlPanel } from "@/components/coaching/conversation-control-panel";
import { RiskBadge, SentimentBadge } from "@/components/status-badges";
import { CallAlertsSection } from "@/components/call-alerts-section";
import { LlmJudgePanel } from "@/components/llm-judge-panel";
import { TranscriptView } from "@/components/transcript-view";
import {
  EmotionCard,
  AspectCard,
  TrajectoryCard,
  RootCauseCard,
  CoachingCard,
  CustomerEffortCard,
  ActiveListeningCard,
  EmpathyCard,
  ResolutionProbabilityCard,
  JourneyCard,
  UpsellCard,
  RoleMetricsCard,
  PredictiveCard,
  ComplianceRiskCard,
  DialectSensitivityCard,
  SummaryCard,
  TrustSurfaceCard,
  UnavailableAnalyzersCard,
} from "@/components/analyzer-cards";
import { useDemoReports } from "@/hooks/use-demo-reports";
import { apiClient, ApiError } from "@/lib/api/client";
import { buildCallDetail, getOverallSentiment } from "@/lib/real-data";
import {
  getApprovalBlockReasonLabel,
  getClosureStatusMeta,
  getEndingTypeLabel,
  getResolutionStatusMeta,
} from "@/lib/coaching-labels";
import { hydrateServerCall, useCallsStore, type ServerCallDoc } from "@/lib/store/calls";
import { Input } from "@/components/ui/input";
import { Checkbox } from "@/components/ui/checkbox";
import { notifyApiError, notifySuccess } from "@/lib/notify";

function CallDetailContent() {
  const params = useParams<{ id: string }>();
  const searchParams = useSearchParams();
  const urlTurn = searchParams.get("turn");
  const { reports, isLoading, isError } = useDemoReports();
  const applyServerCallUpdate = useCallsStore((state) => state.applyServerCallUpdate);
  const persistedCall = useQuery({
    queryKey: ["call", params.id],
    queryFn: () => apiClient.getCall<ServerCallDoc>(params.id),
    retry: false,
    staleTime: 60_000,
    // Canonical demo IDs resolve from the already-loaded reports; do not
    // generate a needless server 404 for a known synthetic call.
    enabled: !params.id.startsWith("CALL-"),
  });

  const remoteCall =
    persistedCall.data && persistedCall.data.id === params.id
      ? hydrateServerCall(persistedCall.data)
      : null;
  const realCall = remoteCall ?? reports.find((r) => r.transcript.id === params.id);

  const [draftAgentId, setDraftAgentId] = React.useState<string | null>(null);
  const [draftVerified, setDraftVerified] = React.useState<boolean | null>(null);
  const [assignOccurredAt, setAssignOccurredAt] = React.useState("");
  const [draftCallType, setDraftCallType] = React.useState<string | null>(null);
  const [savingAssignment, setSavingAssignment] = React.useState(false);
  const [clickedTurn, setClickedTurn] = React.useState<{ callId: string; turnId: string } | null>(null);
  const transcriptCardRef = React.useRef<HTMLDivElement>(null);

  const activeTurnId =
    clickedTurn && clickedTurn.callId === params.id ? clickedTurn.turnId : urlTurn;

  const serverAgentId = realCall?.transcript.meta.agent_id ?? "";
  const serverVerified =
    (realCall?.transcript.meta.assignment_status ?? realCall?.report.assignment_status) !==
    "unverified";
  const serverCallType = realCall?.transcript.meta.call_type ?? realCall?.report.call_type ?? "";

  const assignAgentId = draftAgentId ?? serverAgentId;
  const assignVerified = draftVerified ?? serverVerified;
  const assignCallType = draftCallType ?? serverCallType;

  if (!isLoading && !persistedCall.isLoading && !realCall && !isError) {
    notFound();
  }

  const detail = realCall ? buildCallDetail(realCall) : null;
  const overallSentiment = realCall ? getOverallSentiment(realCall.report) : null;
  const selectTurn = React.useCallback(
    (turnId: string) => {
      setClickedTurn({ callId: params.id, turnId });
      transcriptCardRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "nearest",
      });
    },
    [params.id],
  );
  const displayAgent = realCall
    ? realCall.transcript.meta.agent_id ??
      (realCall.transcript.meta.agent && realCall.transcript.meta.agent !== "Okänd"
        ? realCall.transcript.meta.agent
        : "Ej tilldelad")
    : "";
  const assignmentStatus = realCall
    ? realCall.transcript.meta.assignment_status ?? realCall.report.assignment_status ?? "unknown"
    : "unknown";
  const callRow = realCall
    ? {
        title: realCall.transcript.title,
        agent: displayAgent,
        durationS: realCall.transcript.meta.duration_s,
        category: realCall.transcript.meta.call_type ?? realCall.transcript.meta.category,
        occurredAt: realCall.transcript.meta.occurred_at ?? realCall.report.occurred_at ?? null,
        revision: realCall.transcript.meta.revision ?? realCall.report.revision ?? null,
      }
    : null;

  async function handleSaveAssignment(e: React.FormEvent) {
    e.preventDefault();
    if (!realCall || params.id.startsWith("CALL-")) return;
    setSavingAssignment(true);
    try {
      const cleanedAgent = assignAgentId.trim();
      let occIso: string | undefined;
      if (assignOccurredAt.trim()) {
        const parsed = new Date(assignOccurredAt.trim());
        if (Number.isNaN(parsed.getTime())) {
          throw new ApiError("Ogiltig samtalstidpunkt.");
        }
        occIso = parsed.toISOString();
      }
      const updated = await apiClient.updateCallAssignment<ServerCallDoc>(realCall.transcript.id, {
        agent_id: cleanedAgent || null,
        assignment_status: cleanedAgent ? (assignVerified ? "verified" : "unverified") : "unknown",
        assignment_source: cleanedAgent
          ? assignVerified
            ? "operator_manual"
            : "unverified_hint"
          : "none",
        ...(occIso ? { occurred_at: occIso } : {}),
        ...(assignCallType.trim() ? { call_type: assignCallType.trim().toLowerCase() } : {}),
        ...(callRow?.revision != null ? { expected_revision: callRow.revision } : {}),
      });
      applyServerCallUpdate(updated);
      setDraftAgentId(null);
      setDraftVerified(null);
      setDraftCallType(null);
      setAssignOccurredAt("");
      await persistedCall.refetch();
      notifySuccess("Tilldelning sparad på servern");
    } catch (err) {
      notifyApiError(err, "Kunde inte uppdatera tilldelning: ");
    } finally {
      setSavingAssignment(false);
    }
  }

  return (
    <div className="flex flex-col gap-6">
      <div className="flex items-center gap-3">
        <Button variant="ghost" size="icon" asChild aria-label="Tillbaka">
          <Link href="/">
            <ArrowLeft className="size-4" />
          </Link>
        </Button>
        <div className="min-w-0">
          <h1 className="truncate text-xl font-semibold tracking-tight">
            {callRow?.title ?? "Laddar…"}
          </h1>
          <p className="text-sm text-muted-foreground">
            {params.id} · {callRow?.agent ?? ""} · {callRow ? Math.round(callRow.durationS / 60) : 0} min
          </p>
        </div>
      </div>

      {realCall ? (
        <DegradedBanner
          mode={realCall.report.mode}
          degraded={realCall.report.degraded}
        />
      ) : null}

      {isLoading ? (
        <Card>
          <CardContent className="pt-5">
            <EmptyState
              icon={FileSearch}
              title="Laddar samtalsdata…"
              hint="Hämtar pipeline-resultat från backend. Detta kan ta några sekunder."
            />
          </CardContent>
        </Card>
      ) : isError || !detail ? (
        <Card>
          <CardContent className="pt-5">
            <EmptyState
              icon={FileSearch}
              title="Kunde inte hämta samtalsdata"
              hint="Kontrollera att backend-API:et körs och är nåbart från webui."
            />
          </CardContent>
        </Card>
      ) : (
        <>
          <div className="flex flex-wrap items-center gap-2">
            <SentimentBadge value={detail.qa?.score != null ? (detail.qa.score >= 60 ? "positive" : detail.qa.score >= 40 ? "neutral" : "negative") : "neutral"} />
            <RiskBadge value={detail.qa?.riskLevel ?? "medium"} />
            <Badge variant="outline" className="capitalize">
              {callRow?.category}
            </Badge>
            <Badge variant={assignmentStatus === "verified" ? "success" : "secondary"}>
              {assignmentStatus === "verified"
                ? `Verifierad: ${callRow?.agent}`
                : assignmentStatus === "unverified"
                  ? `Ej verifierad: ${callRow?.agent}`
                  : "Ej tilldelad (anonym fallgranskning)"}
            </Badge>
            {callRow?.occurredAt ? (
              <Badge variant="outline">Samtalstid: {callRow.occurredAt}</Badge>
            ) : null}
          </div>

          {(() => {
            const ending = detail.callClosure?.ending_type ?? detail.qa?.endingType ?? null;
            const approvalBlocked = Boolean(detail.qa?.approvalBlocked);
            const blockReasons = detail.qa?.approvalBlockReasons ?? [];
            const abruptEnding = Boolean(ending && ending !== "normal");
            if (!approvalBlocked && !abruptEnding) return null;
            return (
              <div className="flex flex-col gap-2">
                {approvalBlocked ? (
                  <div className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 px-3 py-2 text-xs">
                    <ShieldAlert className="mt-0.5 size-4 shrink-0 text-destructive" />
                    <div>
                      <span className="font-semibold text-destructive">
                        QA-godkännande blockerat:
                      </span>{" "}
                      <span>
                        {blockReasons.length > 0
                          ? blockReasons.map(getApprovalBlockReasonLabel).join(" · ")
                          : "Kritiskt krav eller täckningskrav ej uppfyllt"}
                      </span>
                    </div>
                  </div>
                ) : null}
                {abruptEnding && ending ? (
                  <div className="flex items-center gap-2 rounded-md border border-warning/40 bg-warning/10 px-3 py-2 text-xs">
                    <PhoneOff className="size-4 shrink-0 text-warning" />
                    <span className="font-medium">
                      Avvikande avslut: {getEndingTypeLabel(ending)}
                    </span>
                  </div>
                ) : null}
              </div>
            );
          })()}

          {/* Compact 4-KPI coaching summary strip */}
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Card>
              <CardContent className="flex flex-col gap-1 p-3.5">
                <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <Gauge className="size-3.5" />
                  QA &amp; Täckning
                </span>
                <span className="text-lg font-semibold tabular-nums">
                  {detail.qa?.score !== null && detail.qa?.score !== undefined
                    ? `${Math.round(detail.qa.score)}/100`
                    : detail.qa?.partialScore !== null && detail.qa?.partialScore !== undefined
                      ? `${Math.round(detail.qa.partialScore)}/100 (del)`
                      : "Ej bedömbart"}
                </span>
                <span className="text-[11px] text-muted-foreground">
                  {detail.qa?.coverage !== null && detail.qa?.coverage !== undefined
                    ? `Täckning ${Math.round(detail.qa.coverage * 100)} %`
                    : "Standardutvärdering"}
                </span>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="flex flex-col gap-1 p-3.5">
                <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <Heart className="size-3.5" />
                  Empati &amp; Lyssnande
                </span>
                <span className="text-lg font-semibold tabular-nums">
                  {detail.empathy
                    ? `${Math.round(detail.empathy.overall_empathy)}/100`
                    : "Ej mätt"}
                </span>
                <span className="text-[11px] text-muted-foreground">
                  {typeof detail.activeListening?.listening_score === "number"
                    ? `Lyssnande ${Math.round(detail.activeListening.listening_score)}/100`
                    : "Lyssnande ej bedömt"}
                </span>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="flex flex-col gap-1 p-3.5">
                <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <CheckCircle2 className="size-3.5" />
                  Avslut &amp; Lösning
                </span>
                <span className="text-sm font-semibold">
                  {detail.callClosure
                    ? getResolutionStatusMeta(detail.callClosure.resolution_status).label
                    : detail.qa?.resolutionStatus
                      ? getResolutionStatusMeta(detail.qa.resolutionStatus).label
                      : detail.resolutionProbability?.resolution_status
                        ? getResolutionStatusMeta(
                            detail.resolutionProbability.resolution_status,
                          ).label
                        : "Ej bedömt"}
                </span>
                <span className="text-[11px] text-muted-foreground">
                  {detail.callClosure
                    ? getClosureStatusMeta(detail.callClosure.closure_status).label
                    : detail.customerEffort
                      ? `Kundinsats ${Math.round(detail.customerEffort.overall_ces)}/100`
                      : "—"}
                </span>
              </CardContent>
            </Card>
            <Card>
              <CardContent className="flex flex-col gap-1 p-3.5">
                <span className="flex items-center gap-1.5 text-xs text-muted-foreground">
                  <TrendingUp className="size-3.5" />
                  Sentiment &amp; Signaler
                </span>
                <span className="text-lg font-semibold tabular-nums">
                  {overallSentiment ? `${Math.round(overallSentiment.score * 100)} %` : "—"}
                </span>
                <span className="text-[11px] text-muted-foreground">
                  {detail.coachingV2
                    ? `${detail.coachingV2.verified_llm_recommendations.length} verifierade råd · ${detail.coachingV2.conflicting_signals.length} konflikt`
                    : `${detail.alerts.length} larm`}
                </span>
              </CardContent>
            </Card>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            {/* Left primary coaching workspace */}
            <div className="flex flex-col gap-4 lg:col-span-7">
              <CallCoachingTimeline
                emotionTimeline={detail.emotionTimeline}
                transcript={detail.transcript}
                conversationControl={detail.conversationControl}
                trajectory={detail.trajectory}
                endingType={detail.callClosure?.ending_type ?? detail.qa?.endingType ?? null}
                onSelectTurn={selectTurn}
              />

              <CoachingCard
                key={detail.callId}
                coachingV2={detail.coachingV2}
                coaching={detail.coaching}
                callId={detail.callId}
                onSelectTurn={(turnId) => selectTurn(turnId)}
              />

              <ConversationControlPanel
                control={detail.conversationControl}
                callId={detail.callId}
                onSelectTurn={selectTurn}
              />

              <CallClosurePanel
                closure={detail.callClosure}
                callId={detail.callId}
                onSelectTurn={selectTurn}
              />

              <LlmJudgePanel result={detail.llmJudge} />

              {/* Fas 5: Analyzer cards — grouped with filter tabs; "Alla" default preserves direct E2E visibility */}
              <div className="flex flex-col gap-4">
                <h2 className="text-sm font-semibold tracking-tight text-muted-foreground">
                  Analysdetaljer
                </h2>
                <Tabs defaultValue="all">
                  <TabsList className="w-fit flex-wrap">
                    <TabsTrigger value="all">Alla</TabsTrigger>
                    <TabsTrigger value="emotions">Känslor &amp; Aspekter</TabsTrigger>
                    <TabsTrigger value="agent">Telefonist &amp; Lyssnande</TabsTrigger>
                    <TabsTrigger value="risk">Risk &amp; Efterlevnad</TabsTrigger>
                  </TabsList>

                  <TabsContent value="all">
                    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                      <EmotionCard emotion={detail.emotion} />
                      <AspectCard
                        aspects={detail.aspects}
                        derivedSentiment={detail.derivedCallSentiment}
                      />
                      <TrajectoryCard trajectory={detail.trajectory} />
                      <RootCauseCard rootCause={detail.rootCause} />
                      <CustomerEffortCard effort={detail.customerEffort} />
                      <ActiveListeningCard listening={detail.activeListening} />
                      <EmpathyCard empathy={detail.empathy} />
                      <ResolutionProbabilityCard resolution={detail.resolutionProbability} />
                      <JourneyCard journey={detail.journey} />
                      <UpsellCard upsell={detail.upsell} />
                      <RoleMetricsCard role={detail.roleMetrics} />
                      <PredictiveCard predictive={detail.predictive} />
                      <ComplianceRiskCard compliance={detail.complianceRisk} />
                      <DialectSensitivityCard dialect={detail.dialect} />
                      <SummaryCard
                        summary={(realCall?.report.summary as Record<string, unknown> | null) ?? null}
                      />
                    </div>
                  </TabsContent>

                  <TabsContent value="emotions">
                    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                      <EmotionCard emotion={detail.emotion} />
                      <AspectCard
                        aspects={detail.aspects}
                        derivedSentiment={detail.derivedCallSentiment}
                      />
                      <TrajectoryCard trajectory={detail.trajectory} />
                      <RootCauseCard rootCause={detail.rootCause} />
                    </div>
                  </TabsContent>

                  <TabsContent value="agent">
                    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                      <CustomerEffortCard effort={detail.customerEffort} />
                      <ActiveListeningCard listening={detail.activeListening} />
                      <EmpathyCard empathy={detail.empathy} />
                      <ResolutionProbabilityCard resolution={detail.resolutionProbability} />
                      <JourneyCard journey={detail.journey} />
                      <RoleMetricsCard role={detail.roleMetrics} />
                    </div>
                  </TabsContent>

                  <TabsContent value="risk">
                    <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
                      <UpsellCard upsell={detail.upsell} />
                      <PredictiveCard predictive={detail.predictive} />
                      <ComplianceRiskCard compliance={detail.complianceRisk} />
                      <DialectSensitivityCard dialect={detail.dialect} />
                      <SummaryCard
                        summary={(realCall?.report.summary as Record<string, unknown> | null) ?? null}
                      />
                    </div>
                  </TabsContent>
                </Tabs>
              </div>
            </div>

            {/* Right anchored column: Transcript + QA v2 & Assessment Review + Attribution */}
            <div className="flex flex-col gap-4 lg:col-span-5">
              <Card ref={transcriptCardRef}>
                <CardHeader>
                  <CardTitle>Transkript</CardTitle>
                  <CardDescription>
                    Roll- och fasmarkerade turer{detail.transcript.length > 50 ? ` · virtualiserad (${detail.transcript.length})` : ""}
                  </CardDescription>
                </CardHeader>
                <CardContent>
                  <TranscriptView
                    key={detail.callId}
                    turns={detail.transcript}
                    callId={detail.callId}
                    activeTurnId={activeTurnId}
                  />
                </CardContent>
              </Card>

              <AssessmentReviewPanel
                callId={detail.callId}
                qa={detail.qa}
                isServerCall={Boolean(remoteCall)}
                onSelectTurn={selectTurn}
              />

              {!params.id.startsWith("CALL-") ? (
                <Card>
                  <CardHeader>
                    <CardTitle>Telefonistkoppling</CardTitle>
                    <CardDescription>
                      Serverkontrollerad tilldelning och samtalstid (revision {callRow?.revision ?? "-"}).
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    <form onSubmit={handleSaveAssignment} className="flex flex-col gap-3">
                      <div className="flex flex-col gap-1">
                        <label htmlFor="call-assign-agent" className="text-xs font-medium text-muted-foreground">
                          Telefonist-ID
                        </label>
                        <Input
                          id="call-assign-agent"
                          placeholder="t.ex. Agent-101 (tomt för okänd)"
                          value={assignAgentId}
                          onChange={(e) => setDraftAgentId(e.target.value)}
                          disabled={savingAssignment}
                        />
                      </div>
                      {assignAgentId.trim() ? (
                        <label className="flex items-center gap-2 text-xs">
                          <Checkbox
                            checked={assignVerified}
                            onCheckedChange={(checked) => setDraftVerified(checked === true)}
                          />
                          Verifierad koppling
                        </label>
                      ) : null}
                      <div className="flex flex-col gap-1">
                        <label htmlFor="call-assign-time" className="text-xs font-medium text-muted-foreground">
                          Ny samtalstidpunkt (valfritt)
                        </label>
                        <Input
                          id="call-assign-time"
                          type="datetime-local"
                          value={assignOccurredAt}
                          onChange={(e) => setAssignOccurredAt(e.target.value)}
                          disabled={savingAssignment}
                        />
                      </div>
                      <div className="flex flex-col gap-1">
                        <label htmlFor="call-assign-type" className="text-xs font-medium text-muted-foreground">
                          Ärendetyp
                        </label>
                        <Input
                          id="call-assign-type"
                          placeholder="t.ex. billing, support"
                          value={assignCallType}
                          onChange={(e) => setDraftCallType(e.target.value)}
                          disabled={savingAssignment}
                        />
                      </div>
                      <Button type="submit" size="sm" disabled={savingAssignment}>
                        {savingAssignment ? "Sparar…" : "Spara tilldelning"}
                      </Button>
                    </form>
                  </CardContent>
                </Card>
              ) : null}
              <TrustSurfaceCard trust={detail.trust} />
              <UnavailableAnalyzersCard analyzers={detail.unavailableAnalyzers} />
              <CallAlertsSection alerts={detail.alerts} />

              {detail.evidenceQuotes.length > 0 && (
                <Card>
                  <CardHeader>
                    <CardTitle>Beviscitat</CardTitle>
                  </CardHeader>
                  <CardContent className="flex flex-col gap-2">
                    {detail.evidenceQuotes.map((quote, i) => (
                      <div key={i} className="flex items-start gap-2 rounded-md bg-muted/50 p-2.5 text-sm">
                        <Quote className="mt-0.5 size-3.5 shrink-0 text-muted-foreground" />
                        <span>{quote}</span>
                      </div>
                    ))}
                  </CardContent>
                </Card>
              )}
            </div>
          </div>
        </>
      )}
    </div>
  );
}

export default function CallDetailPage() {
  return (
    <React.Suspense
      fallback={<p className="text-sm text-muted-foreground">Laddar samtalsdata…</p>}
    >
      <CallDetailContent />
    </React.Suspense>
  );
}
