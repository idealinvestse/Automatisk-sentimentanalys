"use client";

import Link from "next/link";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  Compass,
  Info,
  Repeat,
  RotateCcw,
} from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { ConversationControlResult } from "@/lib/api/client";
import {
  getControlDimensionLabel,
  getCountercheckLabel,
  getDecisionStatusMeta,
  getPhaseMeta,
  getResolutionStatusMeta,
} from "@/lib/coaching-labels";

function TurnButton({
  turnId,
  label,
  callId,
  onSelectTurn,
}: {
  turnId: string;
  label?: string;
  callId?: string;
  onSelectTurn?: (turnId: string) => void;
}) {
  if (onSelectTurn) {
    return (
      <Button
        type="button"
        variant="outline"
        size="sm"
        className="h-6 px-2 font-mono text-[11px]"
        onClick={() => onSelectTurn(turnId)}
      >
        {label ?? turnId}
      </Button>
    );
  }
  if (callId) {
    return (
      <Button variant="outline" size="sm" asChild className="h-6 px-2 font-mono text-[11px]">
        <Link href={`/calls/${callId}?turn=${encodeURIComponent(turnId)}`}>{label ?? turnId}</Link>
      </Button>
    );
  }
  return (
    <Badge variant="outline" className="font-mono text-[11px]">
      {label ?? turnId}
    </Badge>
  );
}

export function ConversationControlPanel({
  control,
  callId,
  onSelectTurn,
}: {
  control: ConversationControlResult | null;
  callId?: string;
  onSelectTurn?: (turnId: string) => void;
}) {
  if (!control) return null;

  // Collapse consecutive transitions in the same phase into a clean visual phase stepper
  const phaseSteps: Array<{
    phase: string;
    turnId: string;
    returned: boolean;
    needIds: string[];
  }> = [];
  for (const step of control.phase_timeline ?? []) {
    const prev = phaseSteps[phaseSteps.length - 1];
    if (!prev || prev.phase !== step.phase || step.returned_to_earlier_phase) {
      phaseSteps.push({
        phase: step.phase,
        turnId: step.turn_id,
        returned: step.returned_to_earlier_phase,
        needIds: step.need_ids ?? [],
      });
    }
  }

  const completenessWarning =
    control.transcript_completeness !== "complete" || !control.has_verified_agent;

  const dimensionEntries = Object.entries(control.dimensions ?? {});

  return (
    <Card data-testid="conversation-control-panel">
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <CardTitle className="flex items-center gap-2">
            <Compass className="size-4" />
            Samtalsstyrning &amp; kundbehov
          </CardTitle>
          <div className="flex flex-wrap items-center gap-1.5">
            <Badge
              variant={
                control.status === "evaluated"
                  ? "success"
                  : control.status === "partial"
                    ? "warning"
                    : "outline"
              }
            >
              {control.status === "evaluated"
                ? "Utvärderad"
                : control.status === "partial"
                  ? "Delvis utvärderad"
                  : "Ej bedömbar"}
            </Badge>
            {control.returned_to_earlier_phase ? (
              <Badge variant="warning" className="gap-1">
                <RotateCcw className="size-3" />
                Fasåtergång
              </Badge>
            ) : null}
            {control.repeated_question_review ? (
              <Badge variant="warning" className="gap-1">
                <Repeat className="size-3" />
                Upprepad fråga
              </Badge>
            ) : null}
          </div>
        </div>
        <CardDescription>
          7 kontrollpunkter med motkontroller och spårning av varje kundbehov (
          {control.needs_count} identifierade, {control.open_needs_count} öppna).
        </CardDescription>
      </CardHeader>

      <CardContent className="flex flex-col gap-5">
        {completenessWarning ? (
          <div className="flex items-start gap-2 rounded-md border border-warning/40 bg-warning/10 p-2.5 text-xs">
            <Info className="mt-0.5 size-4 shrink-0 text-warning" />
            <div className="flex flex-col gap-0.5">
              {!control.has_verified_agent ? (
                <span>Telefonistroll saknar verifiering — dimensioner markeras ärligt som ej bedömbara.</span>
              ) : null}
              {control.transcript_completeness !== "complete" ? (
                <span>
                  Ofullständigt transkript (
                  {control.transcript_completeness === "missing_opening"
                    ? "inledning saknas"
                    : "endast delhistorik"}
                  ).
                </span>
              ) : null}
            </div>
          </div>
        ) : null}

        {/* Phase stepper */}
        {phaseSteps.length > 0 ? (
          <div className="flex flex-col gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Samtalsfaser
            </span>
            <div className="flex flex-wrap items-center gap-1.5">
              {phaseSteps.map((step, i) => {
                const meta = getPhaseMeta(step.phase);
                return (
                  <div key={`${step.phase}-${step.turnId}-${i}`} className="flex items-center gap-1.5">
                    {i > 0 ? <ArrowRight className="size-3 text-muted-foreground" /> : null}
                    <button
                      type="button"
                      onClick={() => onSelectTurn?.(step.turnId)}
                      disabled={!onSelectTurn}
                      className="inline-flex items-center gap-1 rounded-md border border-border px-2 py-1 text-xs transition-colors hover:bg-accent disabled:cursor-default disabled:hover:bg-transparent"
                      style={{ backgroundColor: meta.bandColor }}
                      title={`Hoppa till ${step.turnId}`}
                    >
                      <span className="font-medium">{meta.label}</span>
                      <span className="font-mono text-[10px] text-muted-foreground">
                        {step.turnId}
                      </span>
                      {step.returned ? (
                        <RotateCcw className="size-3 text-warning" aria-label="Återgång" />
                      ) : null}
                    </button>
                  </div>
                );
              })}
            </div>
          </div>
        ) : null}

        {/* Tracked customer needs */}
        {control.needs.length > 0 ? (
          <div className="flex flex-col gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Spårade kundbehov
            </span>
            <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
              {control.needs.map((need) => {
                const resMeta = getResolutionStatusMeta(need.status);
                return (
                  <div
                    key={need.need_id}
                    data-testid={`tracked-need-${need.need_id}`}
                    className="flex flex-col gap-2 rounded-md border p-2.5 text-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <div className="flex items-center gap-1.5">
                        <Badge variant="outline" className="font-mono text-[10px]">
                          {need.need_id}
                        </Badge>
                        <span className="font-semibold capitalize">
                          {need.label || need.topic_key}
                        </span>
                      </div>
                      <Badge variant={resMeta.variant}>{resMeta.label}</Badge>
                    </div>
                    {need.summary ? <p className="text-foreground">{need.summary}</p> : null}
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px] text-muted-foreground">
                      {need.owner === true ? (
                        <Badge variant="success" className="text-[10px]">Ansvarig angiven</Badge>
                      ) : need.owner === false ? (
                        <Badge variant="destructive" className="text-[10px]">Ansvarig saknas</Badge>
                      ) : null}
                      {need.timeframe === true ? (
                        <Badge variant="success" className="text-[10px]">Tidsram angiven</Badge>
                      ) : need.timeframe === false ? (
                        <Badge variant="warning" className="text-[10px]">Tidsram saknas</Badge>
                      ) : null}
                      {need.contact_channel ? (
                        <Badge variant="outline" className="text-[10px]">
                          Kanal: {need.contact_channel}
                        </Badge>
                      ) : null}
                    </div>
                    {need.remaining_obstacle ? (
                      <p className="text-warning-text">Hinder: {need.remaining_obstacle}</p>
                    ) : null}
                    <div className="flex flex-wrap items-center gap-1 pt-0.5">
                      <span className="text-[11px] text-muted-foreground">Turer:</span>
                      <TurnButton
                        turnId={need.opening_turn}
                        label={`Öppning ${need.opening_turn}`}
                        callId={callId}
                        onSelectTurn={onSelectTurn}
                      />
                      {need.action_turns.slice(0, 3).map((tid) => (
                        <TurnButton
                          key={tid}
                          turnId={tid}
                          label={`Åtgärd ${tid}`}
                          callId={callId}
                          onSelectTurn={onSelectTurn}
                        />
                      ))}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        ) : null}

        {/* 7 control dimensions */}
        {dimensionEntries.length > 0 ? (
          <div className="flex flex-col gap-2">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Styrdimensioner (7 punkter)
            </span>
            <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
              {dimensionEntries.map(([key, dim]) => {
                const statusMeta = getDecisionStatusMeta(dim.status);
                return (
                  <div
                    key={key}
                    data-testid={`control-dimension-${key}`}
                    className="flex flex-col gap-1.5 rounded-md border p-2.5 text-xs"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-1.5">
                      <span className="font-semibold">{getControlDimensionLabel(key)}</span>
                      <Badge variant={statusMeta.variant}>{statusMeta.label}</Badge>
                    </div>
                    <p className="text-muted-foreground">{dim.reason}</p>
                    {dim.countercheck_applied ? (
                      <div className="flex items-center gap-1 text-[11px] text-primary">
                        <CheckCircle2 className="size-3 shrink-0" />
                        <span>{getCountercheckLabel(dim.countercheck_applied)}</span>
                      </div>
                    ) : null}
                    {dim.turn_ids && dim.turn_ids.length > 0 ? (
                      <div className="flex flex-wrap items-center gap-1 pt-0.5">
                        {dim.turn_ids.slice(0, 4).map((tid) => (
                          <TurnButton
                            key={tid}
                            turnId={tid}
                            callId={callId}
                            onSelectTurn={onSelectTurn}
                          />
                        ))}
                      </div>
                    ) : null}
                  </div>
                );
              })}
            </div>
          </div>
        ) : null}

        {/* What is missing */}
        {control.what_is_missing && control.what_is_missing.length > 0 ? (
          <div className="flex flex-col gap-1.5 rounded-md border border-dashed p-2.5 text-xs">
            <span className="flex items-center gap-1.5 font-medium text-muted-foreground">
              <AlertTriangle className="size-3.5 text-warning" />
              Vad som saknas i samtalsstyrningen
            </span>
            <ul className="list-disc pl-4 text-muted-foreground">
              {control.what_is_missing.map((item, idx) => (
                <li key={idx}>{item}</li>
              ))}
            </ul>
          </div>
        ) : null}
      </CardContent>
    </Card>
  );
}
