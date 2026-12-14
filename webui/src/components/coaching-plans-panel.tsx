"use client";

import Link from "next/link";
import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { CalendarCheck2, CheckCircle2, ClipboardList, ExternalLink, Info } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { apiClient, type CoachingPlanProgress, type CoachingPlanRecord } from "@/lib/api/client";

const EXCLUSION_LABEL: Record<string, string> = {
  wrong_call_type: "Fel ärendetyp",
  unknown_speaker_role: "Okänd talarroll",
  unverified_agent_assignment: "Ej verifierad telefonistkoppling",
  duplicate_call: "Dubblettsamtal",
  call_deleted: "Raderat samtal",
  partial_history: "Endast delhistorik",
};

function formatPct(rate: number | null): string {
  if (rate === null || !Number.isFinite(rate)) return "–";
  return `${Math.round(rate * 100)} %`;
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

  return (
    <div className="flex flex-col gap-3 rounded-lg border border-border p-3 text-xs">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <span className="font-semibold text-foreground">{plan.agent_id}</span>
          <Badge variant="outline">{plan.metric_version}</Badge>
          {progress ? (
            <Badge
              variant={
                progress.status === "target_reached"
                  ? "success"
                  : progress.status === "too_early_to_assess"
                    ? "outline"
                    : "secondary"
              }
            >
              {progress.status_label}
            </Badge>
          ) : null}
          {progress?.comparison_stale ? (
            <Badge variant="warning">Omräknad rev {progress.calculation_revision}</Badge>
          ) : null}
        </div>
        <span className="text-muted-foreground">Rev {plan.revision}</span>
      </div>

      {/* Evidens -> Egen bedömning -> Valt mål -> Genomförd övning -> Nästa avstämning */}
      <div className="grid gap-2 sm:grid-cols-5">
        <div className="rounded border border-border/70 p-2">
          <p className="font-medium text-muted-foreground">1. Evidens</p>
          <div className="mt-1 flex flex-col gap-1">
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
                Positivt exempel ({posEx.call_id})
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
                Utvecklingsexempel ({devEx.call_id})
                <ExternalLink className="size-3 shrink-0" />
              </Link>
            ) : (
              <span className="text-muted-foreground">Inget utvecklingsexempel</span>
            )}
          </div>
        </div>

        <div className="rounded border border-border/70 p-2">
          <p className="font-medium text-muted-foreground">2. Före / Efter</p>
          {isLoading ? (
            <p className="mt-1 text-muted-foreground">Beräknar…</p>
          ) : isError || !progress ? (
            <p className="mt-1 text-muted-foreground">Kunde inte hämta uppföljning</p>
          ) : (
            <div className="mt-1 space-y-0.5 tabular-nums">
              <p>
                Före: {progress.before_numerator}/{progress.before_denominator} (
                {formatPct(progress.before_rate)})
              </p>
              <p>
                Efter: {progress.after_numerator}/{progress.after_denominator} (
                {formatPct(progress.after_rate)})
              </p>
              {progress.delta_pp !== null ? (
                <p className="font-medium text-foreground">
                  Skillnad: {progress.delta_pp >= 0 ? "+" : ""}
                  {progress.delta_pp} %-enh.
                </p>
              ) : null}
            </div>
          )}
        </div>

        <div className="rounded border border-border/70 p-2">
          <p className="font-medium text-muted-foreground">3. Valt mål</p>
          <p className="mt-1 text-foreground">{plan.behavior}</p>
          <p className="text-muted-foreground tabular-nums">Mål: {formatPct(plan.target_rate)}</p>
        </div>

        <div className="rounded border border-border/70 p-2">
          <p className="font-medium text-muted-foreground">4. Genomförd övning</p>
          <p className="mt-1 text-foreground">{plan.exercise}</p>
          {latestSession ? (
            <p className="mt-1 text-muted-foreground">
              Session: {String(latestSession.agreement ?? "")}
            </p>
          ) : (
            <p className="mt-1 text-muted-foreground">Ingen session loggad ännu</p>
          )}
        </div>

        <div className="rounded border border-border/70 p-2">
          <p className="font-medium text-muted-foreground">5. Nästa avstämning</p>
          <p className="mt-1 flex items-center gap-1 text-foreground">
            <CalendarCheck2 className="size-3 shrink-0" />
            {plan.follow_up_date.slice(0, 10)}
          </p>
          {progress && progress.exclusions.length > 0 ? (
            <p className="mt-1 text-muted-foreground">
              Undantagna: {progress.exclusions.length} (
              {Array.from(
                new Set(
                  progress.exclusions.map((e) => EXCLUSION_LABEL[e.reason] ?? e.reason),
                ),
              )
                .slice(0, 3)
                .join(", ")}
              )
            </p>
          ) : null}
        </div>
      </div>

      {progress?.causation_disclaimer ? (
        <p className="text-[11px] text-muted-foreground">{progress.causation_disclaimer}</p>
      ) : null}
    </div>
  );
}

export function CoachingPlansPanel() {
  const [selectedAgent, setSelectedAgent] = useState<string>("");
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
