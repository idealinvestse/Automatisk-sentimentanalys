"use client";

import Link from "next/link";
import { AlertTriangle, ArrowLeftRight, CheckCircle2, PhoneOff, XCircle } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { CallClosureResult } from "@/lib/api/client";
import {
  getClosureStatusMeta,
  getDecisionStatusMeta,
  getEndingTypeLabel,
  getResolutionStatusMeta,
  getRoleLabel,
} from "@/lib/coaching-labels";

function BooleanCheckChip({ label, value }: { label: string; value: boolean | null | undefined }) {
  if (value === true) {
    return (
      <span className="inline-flex items-center gap-1 rounded border border-success/30 bg-success/10 px-2 py-0.5 text-xs text-success">
        <CheckCircle2 className="size-3" /> {label}: Ja
      </span>
    );
  }
  if (value === false) {
    return (
      <span className="inline-flex items-center gap-1 rounded border border-destructive/30 bg-destructive/10 px-2 py-0.5 text-xs text-destructive">
        <XCircle className="size-3" /> {label}: Nej
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded border border-border bg-muted/40 px-2 py-0.5 text-xs text-muted-foreground">
      {label}: Ej bedömt
    </span>
  );
}

export function CallClosurePanel({
  closure,
  callId,
  onSelectTurn,
}: {
  closure: CallClosureResult | null;
  callId?: string;
  onSelectTurn?: (turnId: string) => void;
}) {
  if (!closure) return null;

  const closureMeta = getClosureStatusMeta(closure.closure_status);
  const resMeta = getResolutionStatusMeta(closure.resolution_status);
  const normalClosingMeta = getDecisionStatusMeta(closure.normal_closing_status);
  const abruptOrPenalty = closure.ending_type !== "normal" || closure.closing_penalty;
  const ownership = closure.ownership ?? {};
  const hasOwnershipData = Object.keys(ownership).length > 0;
  const handover = closure.handover_assessment;

  return (
    <Card data-testid="call-closure-panel">
      <CardHeader>
        <div className="flex flex-wrap items-center justify-between gap-2">
          <CardTitle className="flex items-center gap-2">
            <PhoneOff className="size-4" />
            Samtalsavslut, ägarskap &amp; överlämning
          </CardTitle>
          <Badge variant={closureMeta.variant}>{closureMeta.label}</Badge>
        </div>
        <CardDescription>
          Bedömning av samtalsavslut, kundbekräftad lösning, återkoppling och eventuell vidarekoppling.
        </CardDescription>
      </CardHeader>

      <CardContent className="flex flex-col gap-4">
        {abruptOrPenalty ? (
          <div
            data-testid="abrupt-ending-banner"
            className="flex items-start gap-2 rounded-md border border-destructive/40 bg-destructive/10 p-3 text-xs"
          >
            <AlertTriangle className="mt-0.5 size-4 shrink-0 text-destructive" />
            <div className="flex flex-col gap-0.5">
              <span className="font-semibold text-destructive">
                Avvikande avslut: {getEndingTypeLabel(closure.ending_type)}
              </span>
              {closure.closure_reason ? (
                <span className="text-foreground">{closure.closure_reason}</span>
              ) : null}
            </div>
          </div>
        ) : null}

        <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
          <div className="flex flex-col gap-1 rounded-md border p-2.5">
            <span className="text-[11px] text-muted-foreground">Avslutsstatus</span>
            <Badge variant={closureMeta.variant} className="w-fit">
              {closureMeta.label}
            </Badge>
          </div>
          <div className="flex flex-col gap-1 rounded-md border p-2.5">
            <span className="text-[11px] text-muted-foreground">Lösningsstatus</span>
            <Badge variant={resMeta.variant} className="w-fit">
              {resMeta.label}
            </Badge>
          </div>
          <div className="flex flex-col gap-1 rounded-md border p-2.5">
            <span className="text-[11px] text-muted-foreground">Normalt avslut</span>
            <Badge variant={normalClosingMeta.variant} className="w-fit">
              {normalClosingMeta.label}
            </Badge>
          </div>
          <div className="flex flex-col gap-1 rounded-md border p-2.5">
            <span className="text-[11px] text-muted-foreground">Öppna kundbehov</span>
            <span className="text-sm font-semibold tabular-nums">
              {closure.open_needs_count} / {closure.needs_total}
            </span>
          </div>
        </div>

        {!abruptOrPenalty && closure.closure_reason ? (
          <p className="text-xs text-muted-foreground">Orsak: {closure.closure_reason}</p>
        ) : null}

        {hasOwnershipData ? (
          <div className="flex flex-col gap-2 rounded-md border p-3">
            <span className="text-xs font-semibold uppercase tracking-wide text-muted-foreground">
              Ägarskap &amp; återkoppling
            </span>
            <div className="flex flex-wrap gap-2">
              <BooleanCheckChip
                label="Ansvarig"
                value={
                  typeof ownership.owner === "boolean"
                    ? ownership.owner
                    : typeof ownership.has_owner === "boolean"
                      ? ownership.has_owner
                      : undefined
                }
              />
              <BooleanCheckChip
                label="Tidsram"
                value={
                  typeof ownership.timeframe === "boolean"
                    ? ownership.timeframe
                    : typeof ownership.has_timeframe === "boolean"
                      ? ownership.has_timeframe
                      : undefined
                }
              />
              <BooleanCheckChip
                label="CRM-notering verifierad"
                value={
                  typeof ownership.crm_verified === "boolean"
                    ? ownership.crm_verified
                    : typeof ownership.crm_documentation_verified === "boolean"
                      ? ownership.crm_documentation_verified
                      : false
                }
              />
              {typeof ownership.contact_channel === "string" && ownership.contact_channel ? (
                <Badge variant="outline">Kontaktväg: {ownership.contact_channel}</Badge>
              ) : null}
            </div>
          </div>
        ) : null}

        {handover?.applicable ? (
          <div
            data-testid="handover-assessment-box"
            className="flex flex-col gap-2 rounded-md border p-3 text-xs"
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="flex items-center gap-1.5 font-semibold">
                <ArrowLeftRight className="size-3.5" />
                Överlämningskontroll
              </span>
              <Badge variant={getDecisionStatusMeta(handover.status).variant}>
                {getDecisionStatusMeta(handover.status).label}
              </Badge>
            </div>
            <div className="flex flex-wrap gap-2">
              <BooleanCheckChip label="Varm överlämning" value={handover.warm_handover} />
              <BooleanCheckChip label="Kontext överförd" value={handover.context_transferred} />
              <BooleanCheckChip label="Kund informerad" value={handover.customer_informed} />
            </div>
          </div>
        ) : null}

        {closure.what_is_missing && closure.what_is_missing.length > 0 ? (
          <div className="flex flex-col gap-1 rounded-md border border-dashed p-2.5 text-xs">
            <span className="font-medium text-muted-foreground">Saknade avslutsdelar</span>
            <ul className="list-disc pl-4 text-muted-foreground">
              {closure.what_is_missing.map((item, i) => (
                <li key={i}>{item}</li>
              ))}
            </ul>
          </div>
        ) : null}

        {closure.evidence_refs && closure.evidence_refs.length > 0 ? (
          <div className="flex flex-col gap-1.5">
            <span className="text-xs font-medium text-muted-foreground">Avslutsevidens</span>
            {closure.evidence_refs.slice(0, 4).map((ref, idx) => (
              <div
                key={`${ref.turn_id}-${idx}`}
                className="flex flex-wrap items-center justify-between gap-2 rounded bg-muted/50 px-2.5 py-1.5 text-xs"
              >
                <span className="min-w-0 break-words">
                  <span className="font-medium">{getRoleLabel(ref.role)}:</span> “{ref.quote}”
                </span>
                {onSelectTurn ? (
                  <Button
                    type="button"
                    variant="outline"
                    size="sm"
                    className="h-6 px-2 font-mono text-[11px]"
                    onClick={() => onSelectTurn(ref.turn_id)}
                  >
                    Tur {ref.turn_id}
                  </Button>
                ) : callId ? (
                  <Button variant="outline" size="sm" asChild className="h-6 px-2 font-mono text-[11px]">
                    <Link href={`/calls/${callId}?turn=${encodeURIComponent(ref.turn_id)}`}>
                      Tur {ref.turn_id}
                    </Link>
                  </Button>
                ) : (
                  <Badge variant="outline" className="font-mono text-[11px]">
                    {ref.turn_id}
                  </Badge>
                )}
              </div>
            ))}
          </div>
        ) : null}
      </CardContent>
    </Card>
  );
}
