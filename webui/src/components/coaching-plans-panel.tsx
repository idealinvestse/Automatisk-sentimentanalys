"use client";

import * as React from "react";
import Link from "next/link";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  AlertTriangle,
  CalendarCheck2,
  CheckCircle2,
  ClipboardList,
  ExternalLink,
  Gavel,
  Info,
  Lock,
  MessageSquarePlus,
  Plus,
} from "lucide-react";
import {
  Bar,
  BarChart,
  Cell,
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
import { Progress } from "@/components/ui/progress";
import {
  apiClient,
  type CoachingPlanProgress,
  type CoachingPlanRecord,
  type CreateCoachingPlanBody,
  type CreateCoachingPlanReviewBody,
  type CreateCoachingSessionBody,
} from "@/lib/api/client";
import {
  generateIdempotencyKey,
  getBehaviorLabel,
  getExclusionReasonLabel,
  getPlanReviewDecisionMeta,
  getPlanStatusMeta,
  getStaleReasonLabel,
  toIsoUtc,
} from "@/lib/coaching-labels";
import { notifyApiError, notifySuccess } from "@/lib/notify";

function formatPct(rate: number | null | undefined): string {
  if (rate === null || rate === undefined || !Number.isFinite(rate)) return "–";
  return `${Math.round(rate * 100)} %`;
}

function defaultDateTimeLocal(offsetDays = 0): string {
  const dt = new Date(Date.now() + offsetDays * 86_400_000);
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${dt.getFullYear()}-${pad(dt.getMonth() + 1)}-${pad(dt.getDate())}T${pad(dt.getHours())}:${pad(dt.getMinutes())}`;
}

function LogSessionDialog({ plan }: { plan: CoachingPlanRecord }) {
  const queryClient = useQueryClient();
  const [open, setOpen] = React.useState(false);
  const [heldAt, setHeldAt] = React.useState(() => defaultDateTimeLocal(0));
  const [agreement, setAgreement] = React.useState("");
  const [nextStep, setNextStep] = React.useState("");
  const [nextCheckIn, setNextCheckIn] = React.useState(() => defaultDateTimeLocal(14));
  const [coachId, setCoachId] = React.useState("coach");
  const [validationError, setValidationError] = React.useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: (body: CreateCoachingSessionBody) =>
      apiClient.recordCoachingSession(plan.plan_id, body, generateIdempotencyKey()),
    onSuccess: async () => {
      setOpen(false);
      setAgreement("");
      setNextStep("");
      setValidationError(null);
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["coaching-plans"] }),
        queryClient.invalidateQueries({ queryKey: ["coaching-plan-progress"] }),
      ]);
      notifySuccess("Coachsession loggad");
    },
    onError: (err) => {
      notifyApiError(err, "Kunde inte logga session: ");
    },
  });

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const heldIso = toIsoUtc(heldAt);
    const checkIso = toIsoUtc(nextCheckIn);
    if (!heldIso || !checkIso) {
      setValidationError("Ange giltiga tidpunkter för genomförd session och nästa avstämning.");
      return;
    }
    if (new Date(checkIso).getTime() < new Date(heldIso).getTime()) {
      setValidationError("Nästa avstämning får inte ligga före genomförd session.");
      return;
    }
    setValidationError(null);
    mutation.mutate({
      expected_revision: plan.revision,
      held_at: heldIso,
      agreement: agreement.trim(),
      next_step: nextStep.trim(),
      next_check_in: checkIso,
      coach_id: coachId.trim() || "coach",
    });
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="h-7 gap-1 px-2.5 text-xs"
          data-testid={`open-session-dialog-${plan.plan_id}`}
        >
          <MessageSquarePlus className="size-3.5" />
          Logga coachsession
        </Button>
      </DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Logga coachsession — {plan.agent_id}</DialogTitle>
          <DialogDescription>
            {plan.sessions.length === 0
              ? "Första loggade sessionen låser baslinjens ögonblicksbild för efterföljande mätning."
              : `Session sparas mot planrevision ${plan.revision}.`}
          </DialogDescription>
        </DialogHeader>
        <form onSubmit={handleSubmit} className="flex flex-col gap-3 text-xs">
          {validationError ? (
            <p className="rounded border border-destructive/40 bg-destructive/10 p-2 text-destructive">
              {validationError}
            </p>
          ) : null}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1">
              <label htmlFor={`sess-held-${plan.plan_id}`} className="font-medium">
                Genomförd tidpunkt
              </label>
              <Input
                id={`sess-held-${plan.plan_id}`}
                type="datetime-local"
                value={heldAt}
                onChange={(e) => setHeldAt(e.target.value)}
                required
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor={`sess-check-${plan.plan_id}`} className="font-medium">
                Nästa avstämning
              </label>
              <Input
                id={`sess-check-${plan.plan_id}`}
                type="datetime-local"
                value={nextCheckIn}
                onChange={(e) => setNextCheckIn(e.target.value)}
                required
              />
            </div>
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor={`sess-agree-${plan.plan_id}`} className="font-medium">
              Överenskommelse (sparas endast på servern)
            </label>
            <textarea
              id={`sess-agree-${plan.plan_id}`}
              rows={2}
              required
              value={agreement}
              onChange={(e) => setAgreement(e.target.value)}
              placeholder="Vad enades coach och telefonist om?"
              className="w-full rounded-md border border-input bg-background p-2 text-xs outline-none focus-visible:ring-2 focus-visible:ring-ring"
            />
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor={`sess-next-${plan.plan_id}`} className="font-medium">
              Nästa konkreta steg i vardagen
            </label>
            <Input
              id={`sess-next-${plan.plan_id}`}
              required
              value={nextStep}
              onChange={(e) => setNextStep(e.target.value)}
              placeholder="t.ex. Ange alltid ansvarig och klockslag i öppna supportärenden"
            />
          </div>
          <div className="flex flex-col gap-1">
            <label htmlFor={`sess-coach-${plan.plan_id}`} className="font-medium">
              Coach-ID
            </label>
            <Input
              id={`sess-coach-${plan.plan_id}`}
              required
              value={coachId}
              onChange={(e) => setCoachId(e.target.value)}
            />
          </div>
          <DialogFooter>
            <Button type="button" variant="ghost" size="sm" onClick={() => setOpen(false)}>
              Avbryt
            </Button>
            <Button type="submit" size="sm" disabled={mutation.isPending}>
              {mutation.isPending ? "Sparar…" : "Spara session"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function PlanReviewDialog({ plan }: { plan: CoachingPlanRecord }) {
  const queryClient = useQueryClient();
  const [open, setOpen] = React.useState(false);
  const [decision, setDecision] = React.useState<"continue" | "modify" | "close">("continue");
  const [rationale, setRationale] = React.useState("");
  const [reviewerId, setReviewerId] = React.useState("coach");
  const [newTargetPct, setNewTargetPct] = React.useState(
    String(Math.round(plan.target_rate * 100)),
  );
  const [newFollowUp, setNewFollowUp] = React.useState("");
  const [newExercise, setNewExercise] = React.useState("");
  const [validationError, setValidationError] = React.useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: (body: CreateCoachingPlanReviewBody) =>
      apiClient.reviewCoachingPlan(plan.plan_id, body, generateIdempotencyKey()),
    onSuccess: async () => {
      setOpen(false);
      setRationale("");
      setValidationError(null);
      await Promise.all([
        queryClient.invalidateQueries({ queryKey: ["coaching-plans"] }),
        queryClient.invalidateQueries({ queryKey: ["coaching-plan-progress"] }),
      ]);
      notifySuccess("Avstämningsbeslut sparat");
    },
    onError: (err) => {
      notifyApiError(err, "Kunde inte spara beslut: ");
    },
  });

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const payload: CreateCoachingPlanReviewBody = {
      expected_revision: plan.revision,
      decision,
      rationale: rationale.trim(),
      reviewer_id: reviewerId.trim() || "coach",
    };

    if (decision === "modify") {
      const pctNum = Number(newTargetPct);
      if (newTargetPct.trim() && (!Number.isFinite(pctNum) || pctNum <= 0 || pctNum > 100)) {
        setValidationError("Målnivå måste ligga mellan 1 och 100 %.");
        return;
      }
      if (newTargetPct.trim()) {
        payload.new_target_rate = pctNum / 100;
      }
      if (newFollowUp.trim()) {
        const iso = toIsoUtc(newFollowUp);
        if (!iso) {
          setValidationError("Ogiltigt nytt uppföljningsdatum.");
          return;
        }
        payload.new_follow_up_date = iso;
      }
      if (newExercise.trim()) {
        payload.new_exercise = newExercise.trim();
      }
    }

    setValidationError(null);
    mutation.mutate(payload);
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button
          type="button"
          variant="outline"
          size="sm"
          className="h-7 gap-1 px-2.5 text-xs"
          data-testid={`open-plan-review-dialog-${plan.plan_id}`}
        >
          <Gavel className="size-3.5" />
          Avstämningsbeslut
        </Button>
      </DialogTrigger>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>Avstämningsbeslut — {plan.agent_id}</DialogTitle>
          <DialogDescription>
            Sparas mot planrevision {plan.revision}. Beslutet loggas i planhistoriken.
          </DialogDescription>
        </DialogHeader>
        <form onSubmit={handleSubmit} className="flex flex-col gap-3 text-xs">
          {validationError ? (
            <p className="rounded border border-destructive/40 bg-destructive/10 p-2 text-destructive">
              {validationError}
            </p>
          ) : null}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1">
              <label htmlFor={`rev-dec-${plan.plan_id}`} className="font-medium">
                Beslut
              </label>
              <select
                id={`rev-dec-${plan.plan_id}`}
                className="h-9 rounded-md border border-input bg-background px-2.5 text-xs"
                value={decision}
                onChange={(e) =>
                  setDecision(e.target.value as "continue" | "modify" | "close")
                }
              >
                <option value="continue">Fortsätt plan oförändrad</option>
                <option value="modify">Justera mål / datum / övning</option>
                <option value="close">Avsluta utvecklingsplan</option>
              </select>
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor={`rev-by-${plan.plan_id}`} className="font-medium">
                Granskare
              </label>
              <Input
                id={`rev-by-${plan.plan_id}`}
                required
                value={reviewerId}
                onChange={(e) => setReviewerId(e.target.value)}
              />
            </div>
          </div>

          {decision === "modify" ? (
            <div className="flex flex-col gap-2 rounded-md border border-border bg-muted/30 p-3">
              <span className="font-medium text-muted-foreground">Justeringar (valfritt)</span>
              <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                <div className="flex flex-col gap-1">
                  <label htmlFor={`rev-target-${plan.plan_id}`}>Ny målnivå (%)</label>
                  <Input
                    id={`rev-target-${plan.plan_id}`}
                    type="number"
                    min={1}
                    max={100}
                    value={newTargetPct}
                    onChange={(e) => setNewTargetPct(e.target.value)}
                  />
                </div>
                <div className="flex flex-col gap-1">
                  <label htmlFor={`rev-follow-${plan.plan_id}`}>Nytt uppföljningsdatum</label>
                  <Input
                    id={`rev-follow-${plan.plan_id}`}
                    type="datetime-local"
                    value={newFollowUp}
                    onChange={(e) => setNewFollowUp(e.target.value)}
                  />
                </div>
              </div>
              <div className="flex flex-col gap-1">
                <label htmlFor={`rev-ex-${plan.plan_id}`}>Ny övning</label>
                <Input
                  id={`rev-ex-${plan.plan_id}`}
                  value={newExercise}
                  onChange={(e) => setNewExercise(e.target.value)}
                  placeholder={plan.exercise}
                />
              </div>
            </div>
          ) : null}

          <div className="flex flex-col gap-1">
            <label htmlFor={`rev-rat-${plan.plan_id}`} className="font-medium">
              Motivering
            </label>
            <textarea
              id={`rev-rat-${plan.plan_id}`}
              rows={3}
              required
              value={rationale}
              onChange={(e) => setRationale(e.target.value)}
              placeholder="Sammanfatta observationer från jämförbara samtal och coachsamtal…"
              className="w-full rounded-md border border-input bg-background p-2 text-xs outline-none focus-visible:ring-2 focus-visible:ring-ring"
            />
          </div>
          <DialogFooter>
            <Button type="button" variant="ghost" size="sm" onClick={() => setOpen(false)}>
              Avbryt
            </Button>
            <Button type="submit" size="sm" disabled={mutation.isPending}>
              {mutation.isPending ? "Sparar…" : "Spara beslut"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function CreatePlanDialog({ suggestedAgents }: { suggestedAgents: string[] }) {
  const queryClient = useQueryClient();
  const [open, setOpen] = React.useState(false);
  const [draftAgentId, setDraftAgentId] = React.useState<string | null>(null);
  const effectiveAgentId = draftAgentId ?? suggestedAgents[0] ?? "";
  const [callType, setCallType] = React.useState("support");
  const [targetPct, setTargetPct] = React.useState("80");
  const [minCalls, setMinCalls] = React.useState("10");
  const [baselineStart, setBaselineStart] = React.useState(() => defaultDateTimeLocal(-14));
  const [baselineEnd, setBaselineEnd] = React.useState(() => defaultDateTimeLocal(0));
  const [followUpDate, setFollowUpDate] = React.useState(() => defaultDateTimeLocal(21));
  const [exercise, setExercise] = React.useState(
    "Ange alltid ansvarig, kontaktväg och klockslag vid öppet ärende i avslutet.",
  );
  const [createdBy, setCreatedBy] = React.useState("coach");
  const [validationError, setValidationError] = React.useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: (body: CreateCoachingPlanBody) =>
      apiClient.createCoachingPlan(body, generateIdempotencyKey()),
    onSuccess: async () => {
      setOpen(false);
      setDraftAgentId(null);
      setValidationError(null);
      await queryClient.invalidateQueries({ queryKey: ["coaching-plans"] });
      notifySuccess("Utvecklingsplan skapad");
    },
    onError: (err) => {
      notifyApiError(err, "Kunde inte skapa plan: ");
    },
  });

  function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    const cleanedAgent = effectiveAgentId.trim();
    if (!cleanedAgent) {
      setValidationError("Ange ett verifierat telefonist-ID.");
      return;
    }
    const startIso = toIsoUtc(baselineStart);
    const endIso = toIsoUtc(baselineEnd);
    const followIso = toIsoUtc(followUpDate);
    if (!startIso || !endIso || !followIso) {
      setValidationError("Alla tre datumfält måste vara giltiga.");
      return;
    }
    const startMs = new Date(startIso).getTime();
    const endMs = new Date(endIso).getTime();
    const followMs = new Date(followIso).getTime();
    if (!(startMs < endMs && endMs <= followMs)) {
      setValidationError(
        "Kronologin måste uppfylla: Baslinje start < Baslinje slut <= Uppföljningsdatum.",
      );
      return;
    }
    const pctNum = Number(targetPct);
    const minCallsNum = Number(minCalls);
    if (!Number.isFinite(pctNum) || pctNum <= 0 || pctNum > 100) {
      setValidationError("Målnivå måste ligga mellan 1 och 100 %.");
      return;
    }
    if (!Number.isFinite(minCallsNum) || minCallsNum < 1 || minCallsNum > 500) {
      setValidationError("Minsta antal samtal måste vara mellan 1 och 500.");
      return;
    }

    setValidationError(null);
    mutation.mutate({
      agent_id: cleanedAgent,
      behavior: "pending_owner_and_timeframe",
      selection_rules: {
        call_type: callType.trim() ? callType.trim().toLowerCase() : null,
        min_calls: Math.round(minCallsNum),
        policy_requires_timeframe: true,
        exclude_abrupt_endings: true,
        exclude_unknown_role: true,
        deduplicate: true,
      },
      baseline_start: startIso,
      baseline_end: endIso,
      metric_version: "coaching_support_v2",
      target_rate: pctNum / 100,
      exercise: exercise.trim(),
      follow_up_date: followIso,
      created_by: createdBy.trim() || "coach",
    });
  }

  return (
    <Dialog open={open} onOpenChange={setOpen}>
      <DialogTrigger asChild>
        <Button size="sm" className="gap-1.5" data-testid="create-coaching-plan-btn">
          <Plus className="size-4" />
          Skapa utvecklingsplan
        </Button>
      </DialogTrigger>
      <DialogContent className="max-w-xl">
        <DialogHeader>
          <DialogTitle>Skapa utvecklingsplan</DialogTitle>
          <DialogDescription>
            Definiera tydligt beteendemål, jämförbart samtalsurval och uppföljningsfönster.
          </DialogDescription>
        </DialogHeader>
        <form onSubmit={handleSubmit} className="flex flex-col gap-3 text-xs">
          {validationError ? (
            <p className="rounded border border-destructive/40 bg-destructive/10 p-2 text-destructive">
              {validationError}
            </p>
          ) : null}

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="flex flex-col gap-1">
              <label htmlFor="plan-agent-id" className="font-medium">
                Telefonist-ID (verifierad)
              </label>
              <Input
                id="plan-agent-id"
                list="coaching-suggested-agents"
                value={effectiveAgentId}
                onChange={(e) => setDraftAgentId(e.target.value)}
                placeholder="t.ex. Agent-Anna"
                required
              />
              {suggestedAgents.length > 0 ? (
                <datalist id="coaching-suggested-agents">
                  {suggestedAgents.map((a) => (
                    <option key={a} value={a} />
                  ))}
                </datalist>
              ) : null}
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="plan-behavior" className="font-medium">
                Fokusbeteende
              </label>
              <Input
                id="plan-behavior"
                value={getBehaviorLabel("pending_owner_and_timeframe")}
                readOnly
                className="bg-muted/40 text-muted-foreground"
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div className="flex flex-col gap-1">
              <label htmlFor="plan-call-type" className="font-medium">
                Ärendetyp (valfri)
              </label>
              <Input
                id="plan-call-type"
                value={callType}
                onChange={(e) => setCallType(e.target.value)}
                placeholder="support, billing eller tom"
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="plan-target-pct" className="font-medium">
                Målnivå (%)
              </label>
              <Input
                id="plan-target-pct"
                type="number"
                min={1}
                max={100}
                value={targetPct}
                onChange={(e) => setTargetPct(e.target.value)}
                required
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="plan-min-calls" className="font-medium">
                Minsta antal samtal
              </label>
              <Input
                id="plan-min-calls"
                type="number"
                min={1}
                max={500}
                value={minCalls}
                onChange={(e) => setMinCalls(e.target.value)}
                required
              />
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div className="flex flex-col gap-1">
              <label htmlFor="plan-base-start" className="font-medium">
                Baslinje start
              </label>
              <Input
                id="plan-base-start"
                type="datetime-local"
                value={baselineStart}
                onChange={(e) => setBaselineStart(e.target.value)}
                required
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="plan-base-end" className="font-medium">
                Baslinje slut
              </label>
              <Input
                id="plan-base-end"
                type="datetime-local"
                value={baselineEnd}
                onChange={(e) => setBaselineEnd(e.target.value)}
                required
              />
            </div>
            <div className="flex flex-col gap-1">
              <label htmlFor="plan-follow-up" className="font-medium">
                Uppföljningsdatum
              </label>
              <Input
                id="plan-follow-up"
                type="datetime-local"
                value={followUpDate}
                onChange={(e) => setFollowUpDate(e.target.value)}
                required
              />
            </div>
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="plan-exercise" className="font-medium">
              Konkret övning / träningsfokus
            </label>
            <textarea
              id="plan-exercise"
              rows={2}
              required
              value={exercise}
              onChange={(e) => setExercise(e.target.value)}
              className="w-full rounded-md border border-input bg-background p-2 text-xs outline-none focus-visible:ring-2 focus-visible:ring-ring"
            />
          </div>

          <div className="flex flex-col gap-1">
            <label htmlFor="plan-created-by" className="font-medium">
              Skapad av
            </label>
            <Input
              id="plan-created-by"
              value={createdBy}
              onChange={(e) => setCreatedBy(e.target.value)}
              required
            />
          </div>

          <DialogFooter>
            <Button type="button" variant="ghost" size="sm" onClick={() => setOpen(false)}>
              Avbryt
            </Button>
            <Button type="submit" size="sm" disabled={mutation.isPending}>
              {mutation.isPending ? "Skapar…" : "Skapa utvecklingsplan"}
            </Button>
          </DialogFooter>
        </form>
      </DialogContent>
    </Dialog>
  );
}

function PlanProgressDetails({ plan }: { plan: CoachingPlanRecord }) {
  const { data, isLoading, isError } = useQuery({
    queryKey: ["coaching-plan-progress", plan.plan_id, plan.revision],
    queryFn: () => apiClient.getCoachingPlanProgress(plan.plan_id),
    retry: false,
  });

  const progress: CoachingPlanProgress | null = data?.progress ?? null;
  const posEx = progress?.positive_examples[0] ?? null;
  const devEx = progress?.development_examples[0] ?? null;
  const latestSession = plan.sessions.length > 0 ? plan.sessions[plan.sessions.length - 1] : null;
  const latestReview = plan.reviews.length > 0 ? plan.reviews[plan.reviews.length - 1] : null;

  const statusMeta = progress
    ? getPlanStatusMeta(progress.status, progress.status_label)
    : null;

  const isStaleOrWaiting =
    progress?.comparison_stale ||
    progress?.status === "comparison_stale" ||
    progress?.status === "waiting_for_session";

  const beforePct =
    progress?.before_rate !== null && progress?.before_rate !== undefined
      ? Math.round(progress.before_rate * 100)
      : null;
  const afterPct =
    !isStaleOrWaiting &&
    progress?.after_rate !== null &&
    progress?.after_rate !== undefined
      ? Math.round(progress.after_rate * 100)
      : null;
  const targetPct = Math.round(plan.target_rate * 100);

  const chartBars: Array<{ name: string; value: number; fill: string }> = [];
  if (beforePct !== null) {
    chartBars.push({ name: "Före", value: beforePct, fill: "var(--muted-foreground)" });
  }
  if (afterPct !== null) {
    chartBars.push({
      name: "Efter",
      value: afterPct,
      fill: afterPct >= targetPct ? "var(--success)" : "var(--primary)",
    });
  }

  const samplePct = progress
    ? Math.min(100, Math.round((progress.after_denominator / Math.max(1, progress.min_calls)) * 100))
    : 0;

  return (
    <div
      data-testid={`coaching-plan-card-${plan.plan_id}`}
      className="flex flex-col gap-3 rounded-lg border border-border p-3.5 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-semibold text-foreground">{plan.agent_id}</span>
          <Badge variant="outline">{plan.metric_version}</Badge>
          {statusMeta ? <Badge variant={statusMeta.variant}>{statusMeta.label}</Badge> : null}
          {progress?.baseline_locked ? (
            <Badge variant="secondary" className="gap-1">
              <Lock className="size-3" />
              Baslinje låst
            </Badge>
          ) : null}
          {progress?.comparison_stale ? (
            <Badge variant="warning">Omräknad rev {progress.calculation_revision}</Badge>
          ) : null}
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <LogSessionDialog plan={plan} />
          <PlanReviewDialog plan={plan} />
          <span className="ml-1 text-muted-foreground">Rev {plan.revision}</span>
        </div>
      </div>

      {progress?.comparison_stale ? (
        <div
          data-testid={`plan-stale-banner-${plan.plan_id}`}
          className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 p-2.5 text-xs"
        >
          <AlertTriangle className="mt-0.5 size-4 shrink-0 text-warning" />
          <div className="flex flex-col gap-0.5">
            <span className="font-semibold">
              Jämförelsen är inaktuell — efter-resultat och förändring visas inte
            </span>
            {progress.stale_reasons.length > 0 ? (
              <span className="text-muted-foreground">
                Orsak: {progress.stale_reasons.map(getStaleReasonLabel).join("; ")}
              </span>
            ) : null}
          </div>
        </div>
      ) : null}

      {progress && progress.status === "waiting_for_session" && !progress.comparison_stale ? (
        <div
          data-testid={`plan-waiting-banner-${plan.plan_id}`}
          className="flex items-center gap-2 rounded-md border border-border bg-muted/40 p-2.5 text-xs text-muted-foreground"
        >
          <Info className="size-4 shrink-0 text-primary" />
          <span>{statusMeta?.description}</span>
        </div>
      ) : null}

      {/* Visual Before/After Chart + Sample gauge + 5-step Coaching Flow */}
      <div className="grid gap-3 lg:grid-cols-12">
        <div className="flex flex-col justify-between gap-2 rounded border border-border/70 p-2.5 lg:col-span-4">
          <div className="flex items-center justify-between gap-2">
            <span className="font-medium text-muted-foreground">Före / Efter vs mål ({targetPct} %)</span>
            {progress && !isStaleOrWaiting && progress.delta_pp !== null ? (
              <Badge
                variant={progress.delta_pp >= 0 ? "success" : "destructive"}
                className="tabular-nums"
              >
                {progress.delta_pp >= 0 ? "+" : ""}
                {progress.delta_pp} %-enh.
              </Badge>
            ) : null}
          </div>

          {isLoading ? (
            <p className="py-6 text-center text-muted-foreground">Beräknar uppföljning…</p>
          ) : isError || !progress ? (
            <p className="py-6 text-center text-muted-foreground">Kunde inte hämta uppföljning</p>
          ) : chartBars.length > 0 ? (
            <div className="h-32 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartBars} margin={{ top: 8, right: 12, left: -24, bottom: 0 }}>
                  <XAxis
                    dataKey="name"
                    tick={{ fill: "var(--muted-foreground)", fontSize: 11 }}
                    tickLine={false}
                    axisLine={{ stroke: "var(--border)" }}
                  />
                  <YAxis
                    domain={[0, 100]}
                    tick={{ fill: "var(--muted-foreground)", fontSize: 10 }}
                    tickFormatter={(v: number) => `${v}%`}
                    tickLine={false}
                    axisLine={false}
                  />
                  <ReferenceLine
                    y={targetPct}
                    stroke="var(--success)"
                    strokeDasharray="4 3"
                  />
                  <Tooltip
                    contentStyle={{
                      background: "var(--popover)",
                      border: "1px solid var(--border)",
                      borderRadius: "var(--radius-md)",
                      color: "var(--popover-foreground)",
                      fontSize: 12,
                    }}
                    formatter={(val) => [`${val} %`, "Uppfyllelse"]}
                  />
                  <Bar dataKey="value" radius={[4, 4, 0, 0]} maxBarSize={44}>
                    {chartBars.map((b) => (
                      <Cell key={b.name} fill={b.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="py-6 text-center text-muted-foreground">
              Inga jämförbara samtal i fönstret ännu.
            </p>
          )}

          {progress ? (
            <div className="flex flex-col gap-1 border-t border-border/60 pt-2">
              <div className="flex items-center justify-between text-[11px] text-muted-foreground">
                <span>Stickprov efter session</span>
                <span className="tabular-nums font-medium text-foreground">
                  {progress.after_denominator} / {progress.min_calls} samtal
                </span>
              </div>
              <Progress value={samplePct} />
            </div>
          ) : null}
        </div>

        {/* Evidens -> Före/Efter-siffror -> Valt mål -> Genomförd övning -> Nästa avstämning */}
        <div className="grid gap-2 sm:grid-cols-2 lg:col-span-8 lg:grid-cols-4">
          <div className="rounded border border-border/70 p-2">
            <p className="font-medium text-muted-foreground">1. Evidens</p>
            <div className="mt-1 flex flex-col gap-1.5">
              {posEx ? (
                <Link
                  href={
                    posEx.turn_id
                      ? `/calls/${posEx.call_id}?turn=${encodeURIComponent(posEx.turn_id)}`
                      : `/calls/${posEx.call_id}`
                  }
                  className="inline-flex items-center gap-1 text-primary hover:underline"
                >
                  <CheckCircle2 className="size-3 shrink-0" />
                  <span className="truncate">Positivt ({posEx.call_id})</span>
                  <ExternalLink className="size-3 shrink-0" />
                </Link>
              ) : (
                <span className="text-muted-foreground">Inget positivt exempel ännu</span>
              )}
              {devEx ? (
                <Link
                  href={
                    devEx.turn_id
                      ? `/calls/${devEx.call_id}?turn=${encodeURIComponent(devEx.turn_id)}`
                      : `/calls/${devEx.call_id}`
                  }
                  className="inline-flex items-center gap-1 text-primary hover:underline"
                >
                  <Info className="size-3 shrink-0" />
                  <span className="truncate">Utveckling ({devEx.call_id})</span>
                  <ExternalLink className="size-3 shrink-0" />
                </Link>
              ) : (
                <span className="text-muted-foreground">Inget utvecklingsexempel</span>
              )}
            </div>
            {progress ? (
              <div className="mt-2 space-y-0.5 border-t border-border/60 pt-1.5 tabular-nums text-[11px]">
                <p>
                  Före: {progress.before_numerator}/{progress.before_denominator} (
                  {formatPct(progress.before_rate)})
                </p>
                <p>
                  Efter: {progress.after_numerator}/{progress.after_denominator} (
                  {isStaleOrWaiting ? "dold" : formatPct(progress.after_rate)})
                </p>
              </div>
            ) : null}
          </div>

          <div className="rounded border border-border/70 p-2">
            <p className="font-medium text-muted-foreground">2. Valt mål</p>
            <p className="mt-1 font-medium text-foreground">{getBehaviorLabel(plan.behavior)}</p>
            <p className="mt-1 text-muted-foreground tabular-nums">Målnivå: {formatPct(plan.target_rate)}</p>
            {typeof plan.selection_rules?.call_type === "string" && plan.selection_rules.call_type ? (
              <p className="text-muted-foreground">Ärendetyp: {plan.selection_rules.call_type}</p>
            ) : null}
          </div>

          <div className="rounded border border-border/70 p-2">
            <p className="font-medium text-muted-foreground">3. Övning &amp; session</p>
            <p className="mt-1 text-foreground">{plan.exercise}</p>
            {latestSession ? (
              <div className="mt-1.5 border-t border-border/60 pt-1 text-muted-foreground">
                <span className="font-medium text-foreground">
                  Senaste session ({plan.sessions.length}):
                </span>{" "}
                {String(latestSession.agreement ?? "")}
              </div>
            ) : (
              <p className="mt-1.5 text-muted-foreground">Ingen session loggad ännu</p>
            )}
          </div>

          <div className="rounded border border-border/70 p-2">
            <p className="font-medium text-muted-foreground">4. Nästa avstämning</p>
            <p className="mt-1 flex items-center gap-1 font-medium text-foreground">
              <CalendarCheck2 className="size-3 shrink-0" />
              {plan.follow_up_date.slice(0, 10)}
            </p>
            {latestReview ? (
              <div className="mt-1.5 flex flex-wrap items-center gap-1 border-t border-border/60 pt-1">
                <Badge
                  variant={
                    getPlanReviewDecisionMeta(String(latestReview.decision ?? "")).variant
                  }
                  className="text-[10px]"
                >
                  {getPlanReviewDecisionMeta(String(latestReview.decision ?? "")).label}
                </Badge>
              </div>
            ) : null}
            {progress && progress.exclusions.length > 0 ? (
              <p className="mt-1.5 text-muted-foreground">
                Undantagna: {progress.exclusions.length} (
                {Array.from(
                  new Set(progress.exclusions.map((e) => getExclusionReasonLabel(e.reason))),
                )
                  .slice(0, 3)
                  .join(", ")}
                )
              </p>
            ) : null}
          </div>
        </div>
      </div>

      {progress?.causation_disclaimer ? (
        <p className="text-[11px] text-muted-foreground">{progress.causation_disclaimer}</p>
      ) : null}
    </div>
  );
}

export function CoachingPlansPanel({
  suggestedAgents = [],
  defaultAgentFilter = "",
}: {
  suggestedAgents?: string[];
  defaultAgentFilter?: string;
} = {}) {
  const [selectedAgent, setSelectedAgent] = React.useState<string>(defaultAgentFilter);
  const { data, isLoading, isError } = useQuery({
    queryKey: ["coaching-plans"],
    queryFn: () => apiClient.listCoachingPlans(),
    retry: false,
  });

  const plans = data?.plans ?? [];
  const agents = Array.from(new Set(plans.map((p) => p.agent_id))).sort();
  const visiblePlans = selectedAgent ? plans.filter((p) => p.agent_id === selectedAgent) : plans;

  return (
    <Card data-testid="coaching-plans-panel">
      <CardHeader className="flex-row flex-wrap items-center justify-between gap-2 space-y-0">
        <div>
          <CardTitle className="flex items-center gap-2 text-base">
            <ClipboardList className="size-4" />
            Utvecklingsplaner &amp; uppföljning
          </CardTitle>
          <CardDescription>
            Spårbar före/efter-uppföljning per verifierad telefonist (evidens → bedömning → mål →
            övning → avstämning).
          </CardDescription>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {agents.length > 1 ? (
            <select
              aria-label="Filtrera på telefonist"
              className="h-8 rounded-md border border-input bg-background px-2 text-xs"
              value={selectedAgent}
              onChange={(e) => setSelectedAgent(e.target.value)}
            >
              <option value="">Alla telefonister</option>
              {agents.map((a) => (
                <option key={a} value={a}>
                  {a}
                </option>
              ))}
            </select>
          ) : null}
          <CreatePlanDialog suggestedAgents={suggestedAgents} />
        </div>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        {isLoading ? (
          <p className="text-xs text-muted-foreground">Hämtar utvecklingsplaner…</p>
        ) : isError ? (
          <p className="text-xs text-muted-foreground">
            Utvecklingsplaner laddas endast när API-servern är ansluten.
          </p>
        ) : visiblePlans.length === 0 ? (
          <p className="text-xs text-muted-foreground">
            Inga aktiva utvecklingsplaner registrerade ännu.
          </p>
        ) : (
          visiblePlans.map((plan) => <PlanProgressDetails key={plan.plan_id} plan={plan} />)
        )}
      </CardContent>
    </Card>
  );
}
