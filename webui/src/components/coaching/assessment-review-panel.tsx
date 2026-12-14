"use client";

import * as React from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  CheckCircle2,
  ClipboardCheck,
  History,
  ShieldAlert,
  ShieldCheck,
  XCircle,
} from "lucide-react";
import {
  Bar,
  BarChart,
  Cell,
  Pie,
  PieChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
  DialogTrigger,
} from "@/components/ui/dialog";
import { Input } from "@/components/ui/input";
import {
  apiClient,
  type AssessmentReviewBody,
  type CallAssessmentPayload,
} from "@/lib/api/client";
import {
  generateIdempotencyKey,
  getApprovalBlockReasonLabel,
  getDecisionStatusMeta,
  getObligationLabel,
  getReviewActionLabel,
} from "@/lib/coaching-labels";
import { notifyApiError, notifySuccess } from "@/lib/notify";
import type { CallQa } from "@/lib/real-data";

function truncateLabel(text: string, maxLen = 28): string {
  return text.length > maxLen ? `${text.slice(0, maxLen - 1)}…` : text;
}

export function AssessmentReviewPanel({
  callId,
  qa,
  isServerCall,
  onSelectTurn,
}: {
  callId: string;
  qa: CallQa | null;
  isServerCall: boolean;
  onSelectTurn?: (turnId: string) => void;
}) {
  const queryClient = useQueryClient();

  const assessmentQuery = useQuery({
    queryKey: ["call-assessment", callId],
    queryFn: () => apiClient.getCallAssessment(callId),
    enabled: isServerCall && !callId.startsWith("CALL-"),
    retry: false,
    staleTime: 30_000,
  });

  const assessment: CallAssessmentPayload | null = assessmentQuery.data ?? null;

  const [reviewOpen, setReviewOpen] = React.useState(false);
  const [targetType, setTargetType] = React.useState<"overall" | "criterion" | "critical_obligation">("overall");
  const [targetId, setTargetId] = React.useState("overall");
  const [action, setAction] = React.useState<"accept" | "modify" | "reject">("accept");
  const [newDecision, setNewDecision] = React.useState("passed");
  const [reason, setReason] = React.useState("");
  const [reviewerId, setReviewerId] = React.useState("coach");
  const [showStaleReviews, setShowStaleReviews] = React.useState(false);

  const currentRev = assessment?.current_revision ?? null;
  const activeAssessmentId =
    currentRev && typeof currentRev.assessment_id === "string"
      ? currentRev.assessment_id
      : null;
  const isInvalidated = Boolean(assessment?.current_revision_invalidated);

  const reviewMutation = useMutation({
    mutationFn: async (body: AssessmentReviewBody) => {
      if (!activeAssessmentId) {
        throw new Error("Saknar versions-ID för bedömning.");
      }
      if (isInvalidated) {
        throw new Error("Senaste revisionen är återkallad — ny analys krävs före ny granskning.");
      }
      return apiClient.postAssessmentReview(activeAssessmentId, body, generateIdempotencyKey());
    },
    onSuccess: async () => {
      setReason("");
      setReviewOpen(false);
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["call-assessment", callId] }),
        queryClient.invalidateQueries({ queryKey: ["call", callId] }),
      ]);
      notifySuccess("Coachgranskning sparad");
    },
    onError: (err) => {
      notifyApiError(err, "Kunde inte spara granskning: ");
    },
  });

  if (!qa && !assessment) return null;

  const coveragePct =
    qa?.coverage !== null && qa?.coverage !== undefined
      ? Math.round(qa.coverage * 100)
      : assessment?.coverage !== null && assessment?.coverage !== undefined
        ? Math.round(assessment.coverage * 100)
        : null;
  const minCovPct =
    qa?.minCoverageThreshold !== null && qa?.minCoverageThreshold !== undefined
      ? Math.round(qa.minCoverageThreshold * 100)
      : 80;

  const evaluableCriteria = (qa?.criteria ?? [])
    .filter((c) => c.score !== null && c.status !== "not_applicable" && c.status !== "not_evaluable")
    .map((c) => ({
      id: c.id ?? c.criterion,
      name: truncateLabel(c.criterion),
      fullName: c.criterion,
      score: Math.round(c.score ?? 0),
      passed: c.passed !== false,
    }))
    .sort((a, b) => a.score - b.score);

  const unmeasuredCriteria = (qa?.criteria ?? []).filter(
    (c) => c.score === null || c.status === "not_applicable" || c.status === "not_evaluable",
  );

  const approvalBlocked = Boolean(qa?.approvalBlocked || assessment?.approval_blocked);
  const blockReasons =
    qa?.approvalBlockReasons && qa.approvalBlockReasons.length > 0
      ? qa.approvalBlockReasons
      : (assessment?.approval_block_reasons ?? []);

  const overallDecisionStatus =
    qa?.status ??
    assessment?.status ??
    (qa?.passed === true ? "passed" : qa?.passed === false ? "failed" : "not_evaluable");
  const overallStatusMeta = getDecisionStatusMeta(overallDecisionStatus);

  const coverageChartData =
    coveragePct !== null
      ? [
          { name: "Täckning", value: coveragePct },
          { name: "Återstående", value: Math.max(0, 100 - coveragePct) },
        ]
      : [];

  const targetOptions: Array<{ value: string; type: "overall" | "criterion" | "critical_obligation"; label: string }> = [
    { value: "overall", type: "overall", label: "Övergripande QA-bedömning" },
    ...(qa?.criticalObligations ?? []).map((co) => ({
      value: co.id,
      type: "critical_obligation" as const,
      label: `Kritiskt krav: ${getObligationLabel(co.id, co.description)}`,
    })),
    ...(qa?.criteria ?? [])
      .filter((c) => Boolean(c.id || c.criterion))
      .map((c) => ({
        value: c.id ?? c.criterion,
        type: "criterion" as const,
        label: `Kriterium: ${c.criterion}`,
      })),
  ];

  function handleSubmitReview(e: React.FormEvent) {
    e.preventDefault();
    if (!assessment) return;
    reviewMutation.mutate({
      expected_revision: assessment.call_revision,
      target_type: targetType,
      target_id: targetId,
      action,
      new_decision: newDecision,
      reason: reason.trim(),
      reviewer_id: reviewerId.trim() || "coach",
    });
  }

  return (
    <Card data-testid="assessment-review-panel">
      <CardHeader className="flex-row flex-wrap items-center justify-between gap-2 space-y-0">
        <div>
          <CardTitle className="flex items-center gap-2">
            <ClipboardCheck className="size-4" />
            QA &amp; Compliance
          </CardTitle>
          <CardDescription>
            {qa?.scorecardName ? `${qa.scorecardName}` : "Kvalitetsgranskning"}
            {qa?.scorecardVersion ? ` · v${qa.scorecardVersion}` : ""}
            {qa?.assessmentMethodVersion ? ` · ${qa.assessmentMethodVersion}` : ""}
          </CardDescription>
        </div>
        {assessment && activeAssessmentId ? (
          <Dialog open={reviewOpen && !isInvalidated} onOpenChange={setReviewOpen}>
            <DialogTrigger asChild>
              <Button
                size="sm"
                variant="outline"
                disabled={isInvalidated}
                title={
                  isInvalidated
                    ? "Senaste revisionen är återkallad — ny analys krävs före ny granskning"
                    : undefined
                }
                data-testid="open-assessment-review-btn"
              >
                Granska beslut
              </Button>
            </DialogTrigger>
            <DialogContent>
              <DialogHeader>
                <DialogTitle>Granska QA-bedömning</DialogTitle>
                <DialogDescription>
                  Loggas separat ovanpå bedömningsrevision{" "}
                  <code className="font-mono">{activeAssessmentId}</code> (samtalsrev{" "}
                  {assessment.call_revision}).
                </DialogDescription>
              </DialogHeader>
              <form onSubmit={handleSubmitReview} className="flex flex-col gap-3 text-xs">
                <div className="flex flex-col gap-1">
                  <label htmlFor="rev-target" className="font-medium">
                    Mål för granskning
                  </label>
                  <select
                    id="rev-target"
                    className="h-9 rounded-md border border-input bg-background px-2.5 text-xs"
                    value={`${targetType}:${targetId}`}
                    onChange={(e) => {
                      const [t, ...rest] = e.target.value.split(":");
                      setTargetType(t as "overall" | "criterion" | "critical_obligation");
                      setTargetId(rest.join(":"));
                    }}
                  >
                    {targetOptions.map((opt) => (
                      <option key={`${opt.type}:${opt.value}`} value={`${opt.type}:${opt.value}`}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="grid grid-cols-2 gap-3">
                  <div className="flex flex-col gap-1">
                    <label htmlFor="rev-action" className="font-medium">
                      Åtgärd
                    </label>
                    <select
                      id="rev-action"
                      className="h-9 rounded-md border border-input bg-background px-2.5 text-xs"
                      value={action}
                      onChange={(e) =>
                        setAction(e.target.value as "accept" | "modify" | "reject")
                      }
                    >
                      <option value="accept">Godkänn automatisk bedömning</option>
                      <option value="modify">Justera beslut</option>
                      <option value="reject">Avvisa bedömning</option>
                    </select>
                  </div>
                  <div className="flex flex-col gap-1">
                    <label htmlFor="rev-decision" className="font-medium">
                      Beslut
                    </label>
                    <select
                      id="rev-decision"
                      className="h-9 rounded-md border border-input bg-background px-2.5 text-xs"
                      value={newDecision}
                      onChange={(e) => setNewDecision(e.target.value)}
                    >
                      <option value="passed">Godkänd</option>
                      <option value="failed">Brist</option>
                      <option value="not_applicable">Ej tillämpligt</option>
                      <option value="not_evaluable">Ej bedömbart</option>
                    </select>
                  </div>
                </div>
                <div className="flex flex-col gap-1">
                  <label htmlFor="rev-reason" className="font-medium">
                    Motivering (sparas endast på servern)
                  </label>
                  <textarea
                    id="rev-reason"
                    required
                    rows={3}
                    value={reason}
                    onChange={(e) => setReason(e.target.value)}
                    placeholder="Beskriv evidens eller skäl till bedömningen…"
                    className="w-full rounded-md border border-input bg-background p-2 text-xs outline-none focus-visible:ring-2 focus-visible:ring-ring"
                  />
                </div>
                <div className="flex flex-col gap-1">
                  <label htmlFor="rev-reviewer" className="font-medium">
                    Granskare
                  </label>
                  <Input
                    id="rev-reviewer"
                    value={reviewerId}
                    onChange={(e) => setReviewerId(e.target.value)}
                    required
                  />
                </div>
                <DialogFooter>
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    onClick={() => setReviewOpen(false)}
                  >
                    Avbryt
                  </Button>
                  <Button
                    type="submit"
                    size="sm"
                    disabled={reviewMutation.isPending || !reason.trim()}
                  >
                    {reviewMutation.isPending ? "Sparar…" : "Spara granskning"}
                  </Button>
                </DialogFooter>
              </form>
            </DialogContent>
          </Dialog>
        ) : null}
      </CardHeader>

      <CardContent className="flex flex-col gap-4">
        {/* Invalidation / Rollback banner */}
        {assessment?.current_revision_invalidated ? (
          <div
            data-testid="assessment-invalidated-banner"
            className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 p-3 text-xs"
          >
            <History className="mt-0.5 size-4 shrink-0 text-warning" />
            <div className="flex flex-col gap-0.5">
              <span className="font-semibold">
                Senaste bedömningsrevision återkallad — läser godkänd reservrevision
              </span>
              <span className="text-muted-foreground">
                Senaste revisionen är återkallad — ny analys krävs före ny granskning.
              </span>
              {assessment.fallback_revision ? (
                <span className="font-mono text-[11px] text-muted-foreground">
                  Aktiv reservrevision: {String(assessment.fallback_revision.assessment_id ?? "—")}
                </span>
              ) : null}
            </div>
          </div>
        ) : null}

        {/* Approval blocked banner */}
        {approvalBlocked ? (
          <div
            data-testid="approval-blocked-banner"
            className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs"
          >
            <ShieldAlert className="mt-0.5 size-4 shrink-0 text-destructive" />
            <div className="flex flex-col gap-1">
              <span className="font-semibold text-destructive">
                Godkännande blockerat
              </span>
              {blockReasons.length > 0 ? (
                <ul className="list-disc pl-4 text-foreground">
                  {blockReasons.map((r, i) => (
                    <li key={i}>{getApprovalBlockReasonLabel(r)}</li>
                  ))}
                </ul>
              ) : null}
            </div>
          </div>
        ) : null}

        {/* Score + Coverage Donut */}
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
          <div className="flex flex-col justify-between gap-2 rounded-md border p-3">
            <div className="flex items-center justify-between gap-2">
              <span className="text-xs text-muted-foreground">
                {qa && !qa.finalGradeAvailable && qa.partialScore !== null
                  ? "Delpoäng (ej slutbetyg)"
                  : "QA-poäng"}
              </span>
              <Badge variant={overallStatusMeta.variant}>{overallStatusMeta.label}</Badge>
            </div>
            <span className="text-2xl font-semibold tabular-nums">
              {qa?.score !== null && qa?.score !== undefined
                ? `${Math.round(qa.score)}/100`
                : qa?.partialScore !== null && qa?.partialScore !== undefined
                  ? `${Math.round(qa.partialScore)}/100 (delpoäng)`
                  : "Ej bedömbart"}
            </span>
            {qa?.notEvaluableReason ? (
              <span className="text-[11px] text-muted-foreground">{qa.notEvaluableReason}</span>
            ) : null}
          </div>

          <div className="flex items-center gap-3 rounded-md border p-3">
            {coveragePct !== null ? (
              <>
                <div className="h-16 w-16 shrink-0">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Pie
                        data={coverageChartData}
                        dataKey="value"
                        innerRadius={20}
                        outerRadius={30}
                        startAngle={90}
                        endAngle={-270}
                        strokeWidth={0}
                      >
                        <Cell
                          fill={coveragePct >= minCovPct ? "var(--success)" : "var(--warning)"}
                        />
                        <Cell fill="var(--muted)" />
                      </Pie>
                    </PieChart>
                  </ResponsiveContainer>
                </div>
                <div className="flex flex-col gap-0.5 text-xs">
                  <span className="text-muted-foreground">Täckningsgrad</span>
                  <span className="text-lg font-semibold tabular-nums">{coveragePct} %</span>
                  <span className="text-[11px] text-muted-foreground">
                    Krav för slutbetyg: {minCovPct} %
                  </span>
                </div>
              </>
            ) : (
              <div className="flex flex-col gap-0.5 text-xs">
                <span className="text-muted-foreground">Täckningsgrad</span>
                <span className="text-sm font-medium text-muted-foreground">Ej beräknad</span>
              </div>
            )}
          </div>
        </div>

        {/* Verification chips */}
        {qa &&
        (qa.crmDocumentationVerified !== undefined ||
          qa.promisesKeptVerified !== undefined ||
          qa.actualFcrVerified !== undefined) ? (
          <div className="flex flex-wrap gap-1.5 text-xs">
            <Badge variant={qa.crmDocumentationVerified ? "success" : "outline"}>
              CRM-dokumentation: {qa.crmDocumentationVerified ? "Verifierad" : "Ej verifierat"}
            </Badge>
            <Badge variant={qa.promisesKeptVerified ? "success" : "outline"}>
              Hållna löften: {qa.promisesKeptVerified ? "Verifierat" : "Ej verifierat"}
            </Badge>
            <Badge variant={qa.actualFcrVerified ? "success" : "outline"}>
              Faktisk FCR: {qa.actualFcrVerified ? "Verifierat" : "Ej verifierat"}
            </Badge>
          </div>
        ) : null}

        {/* Critical obligations */}
        {qa && qa.criticalObligations.length > 0 ? (
          <div className="flex flex-col gap-2" data-testid="critical-obligations-section">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Kritiska krav (oberoende av poäng)
            </span>
            <div className="flex flex-col gap-2">
              {qa.criticalObligations.map((co) => {
                const coMeta = getDecisionStatusMeta(co.status);
                return (
                  <div key={co.id} className="flex flex-col gap-1 rounded-md border p-2.5 text-xs">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="flex items-center gap-1.5 font-medium">
                        {co.status === "passed" ? (
                          <ShieldCheck className="size-3.5 text-success" />
                        ) : co.status === "failed" ? (
                          <ShieldAlert className="size-3.5 text-destructive" />
                        ) : (
                          <AlertTriangle className="size-3.5 text-muted-foreground" />
                        )}
                        {getObligationLabel(co.id, co.description)}
                      </span>
                      <Badge variant={coMeta.variant}>{coMeta.label}</Badge>
                    </div>
                    {co.evidence.length > 0 ? (
                      <span className="text-muted-foreground">{co.evidence[0]}</span>
                    ) : null}
                  </div>
                );
              })}
            </div>
          </div>
        ) : null}

        {/* Evaluable criteria Recharts horizontal bar chart */}
        {evaluableCriteria.length > 0 ? (
          <div className="flex flex-col gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Bedömda QA-kriterier (%)
            </span>
            <div
              className="w-full"
              style={{ height: Math.max(120, evaluableCriteria.length * 32 + 24) }}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={evaluableCriteria}
                  layout="vertical"
                  margin={{ top: 4, right: 16, left: 8, bottom: 4 }}
                >
                  <XAxis
                    type="number"
                    domain={[0, 100]}
                    tick={{ fill: "var(--muted-foreground)", fontSize: 11 }}
                    tickFormatter={(v: number) => `${v}%`}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={145}
                    tick={{ fill: "var(--muted-foreground)", fontSize: 11 }}
                    tickLine={false}
                    axisLine={false}
                  />
                  <ReferenceLine x={70} stroke="var(--border)" strokeDasharray="3 3" />
                  <Tooltip
                    contentStyle={{
                      background: "var(--popover)",
                      border: "1px solid var(--border)",
                      borderRadius: "var(--radius-md)",
                      color: "var(--popover-foreground)",
                      fontSize: 12,
                    }}
                    labelFormatter={(_, payload) =>
                      String((payload?.[0]?.payload as { fullName?: string } | undefined)?.fullName ?? "")
                    }
                    formatter={(val) => [`${val} %`, "Resultat"]}
                  />
                  <Bar dataKey="score" radius={[0, 4, 4, 0]}>
                    {evaluableCriteria.map((entry) => (
                      <Cell
                        key={entry.id}
                        fill={entry.passed ? "var(--success)" : "var(--destructive)"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        ) : null}

        {/* Compliance flags */}
        {qa && qa.complianceFlags.length > 0 ? (
          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-medium text-muted-foreground">Compliance-flaggor</span>
            <div className="flex flex-wrap gap-1.5">
              {qa.complianceFlags.map((flag) => (
                <Badge key={flag} variant="warning">
                  {flag}
                </Badge>
              ))}
            </div>
          </div>
        ) : null}

        {/* Detailed criteria list including honest unmeasured ones */}
        {qa && qa.criteria.length > 0 ? (
          <div className="flex flex-col gap-2">
            <span className="text-xs font-medium text-muted-foreground">Kriteriedetaljer</span>
            {qa.criteria.map((c, i) => {
              const effectiveDecision = c.id
                ? assessment?.effective_decisions?.[c.id]
                : undefined;
              const statusStr =
                c.status ?? (c.passed === true ? "passed" : c.passed === false ? "failed" : "not_evaluable");
              const statusMeta = getDecisionStatusMeta(statusStr);
              const firstSpanTurn =
                typeof c.evidenceSpans?.[0]?.turn_id === "string"
                  ? c.evidenceSpans[0].turn_id
                  : null;
              return (
                <div key={c.id ?? i} className="flex flex-col gap-1 rounded border p-2 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="flex items-center gap-1.5 font-medium">
                      {c.passed === true ? (
                        <CheckCircle2 className="size-3.5 shrink-0 text-success" />
                      ) : c.passed === false ? (
                        <XCircle className="size-3.5 shrink-0 text-destructive" />
                      ) : (
                        <AlertTriangle className="size-3.5 shrink-0 text-muted-foreground" />
                      )}
                      {c.criterion}
                    </span>
                    <div className="flex items-center gap-1.5">
                      {c.score !== null && !unmeasuredCriteria.includes(c) ? (
                        <span className="tabular-nums text-muted-foreground">
                          {Math.round(c.score)} %
                        </span>
                      ) : null}
                      <Badge variant={statusMeta.variant}>{statusMeta.label}</Badge>
                    </div>
                  </div>
                  {c.evidence ? <span className="text-muted-foreground">{c.evidence}</span> : null}
                  {effectiveDecision && typeof effectiveDecision.decision === "string" ? (
                    <span className="text-[11px] text-primary">
                      Coachjusterat beslut: {getDecisionStatusMeta(effectiveDecision.decision).label}
                    </span>
                  ) : null}
                  {firstSpanTurn && onSelectTurn ? (
                    <Button
                      type="button"
                      variant="ghost"
                      size="sm"
                      className="h-5 w-fit px-1.5 font-mono text-[11px]"
                      onClick={() => onSelectTurn(firstSpanTurn)}
                    >
                      Visa tur {firstSpanTurn}
                    </Button>
                  ) : null}
                </div>
              );
            })}
          </div>
        ) : null}

        {/* Active vs stale coach reviews from backend */}
        {assessment ? (
          <div className="flex flex-col gap-2 border-t pt-3 text-xs">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-semibold uppercase tracking-wide text-muted-foreground">
                Coachgranskningar ({assessment.active_reviews.length})
              </span>
              {assessment.has_stale_reviews ? (
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className="h-6 px-2 text-[11px] text-warning-text"
                  onClick={() => setShowStaleReviews((prev) => !prev)}
                >
                  {assessment.stale_reviews.length} inaktuell(a) från äldre revision
                </Button>
              ) : null}
            </div>

            {assessment.active_reviews.length === 0 ? (
              <p className="text-muted-foreground">
                Ingen manuell coachgranskning sparad på denna bedömningsrevision ännu.
              </p>
            ) : (
              assessment.active_reviews.map((rev, idx) => (
                <div
                  key={String(rev.review_id ?? idx)}
                  data-testid={`active-assessment-review-${idx}`}
                  className="flex flex-col gap-1 rounded border p-2"
                >
                  <div className="flex flex-wrap items-center justify-between gap-1.5">
                    <span className="font-medium">
                      {String(rev.target_id ?? rev.target_type ?? "")} ·{" "}
                      {getReviewActionLabel(String(rev.action ?? ""))} →{" "}
                      {getDecisionStatusMeta(String(rev.new_decision ?? "")).label}
                    </span>
                    <span className="text-muted-foreground">{String(rev.reviewer_id ?? "coach")}</span>
                  </div>
                  <p className="text-muted-foreground">{String(rev.reason ?? "")}</p>
                </div>
              ))
            )}

            {showStaleReviews && assessment.stale_reviews.length > 0 ? (
              <div className="flex flex-col gap-1.5 rounded border border-dashed border-warning/40 bg-warning/5 p-2">
                <span className="font-medium text-warning-text">
                  Inaktuella granskningar (äldre analysrevision — återanvänds aldrig tyst)
                </span>
                {assessment.stale_reviews.map((rev, idx) => (
                  <div key={String(rev.review_id ?? idx)} className="text-muted-foreground">
                    [{String(rev.assessment_id ?? "")}] {String(rev.target_id ?? "")}:{" "}
                    {String(rev.reason ?? "")}
                  </div>
                ))}
              </div>
            ) : null}
          </div>
        ) : null}
      </CardContent>
    </Card>
  );
}
