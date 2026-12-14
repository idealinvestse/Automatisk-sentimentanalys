"use client";

import * as React from "react";
import {
  Area,
  ComposedChart,
  Line,
  ReferenceArea,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { AlertTriangle, RotateCcw } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { ConversationControlResult, TrajectoryResult } from "@/lib/api/client";
import { getEndingTypeLabel, getPhaseMeta } from "@/lib/coaching-labels";
import type { EmotionPoint, RealCallDetail } from "@/lib/real-data";

interface TimelineDatum {
  idx: number;
  xValue: number;
  xLabel: string;
  turnId: string;
  sentimentPct: number;
  speaker: string;
  phase: string | null;
  phaseLabel: string | null;
  escalation: boolean;
  isPeak: boolean;
  isReturn: boolean;
}

interface PhaseSpan {
  x1: number;
  x2: number;
  phase: string;
  label: string;
  color: string;
}

function buildPhaseSpans(points: TimelineDatum[]): PhaseSpan[] {
  const spans: PhaseSpan[] = [];
  for (const pt of points) {
    if (!pt.phase) continue;
    const prev = spans[spans.length - 1];
    if (prev && prev.phase === pt.phase) {
      prev.x2 = pt.xValue;
    } else {
      const meta = getPhaseMeta(pt.phase);
      spans.push({
        x1: pt.xValue,
        x2: pt.xValue,
        phase: pt.phase,
        label: meta.label,
        color: meta.bandColor,
      });
    }
  }
  return spans;
}

export function CallCoachingTimeline({
  emotionTimeline,
  transcript,
  conversationControl,
  trajectory,
  endingType,
  onSelectTurn,
}: {
  emotionTimeline: EmotionPoint[];
  transcript: RealCallDetail["transcript"];
  conversationControl?: ConversationControlResult | null;
  trajectory?: TrajectoryResult | null;
  endingType?: string | null;
  onSelectTurn?: (turnId: string) => void;
}) {
  const { points, useSecondsAxis, phaseSpans, eventButtons } = React.useMemo(() => {
    const escalationTurns = new Set<number>();
    for (const ev of trajectory?.escalation_event_details ?? []) {
      const n = Number(ev.turn);
      if (Number.isFinite(n)) escalationTurns.add(n);
    }
    const peakTurn = trajectory?.peak_frustration_turn ?? null;

    const returnedTurnIds = new Set<string>(
      (conversationControl?.phase_timeline ?? [])
        .filter((s) => s.returned_to_earlier_phase)
        .map((s) => s.turn_id),
    );

    const hasNumericStarts =
      transcript.length > 0 && transcript.some((t) => t.start !== null && Number.isFinite(t.start));
    const count = Math.max(emotionTimeline.length, transcript.length);

    const built: TimelineDatum[] = [];
    for (let i = 0; i < count; i++) {
      const turn = transcript[i];
      const emo = emotionTimeline[i];
      const turnId = turn?.turnId ?? `t${i + 1}`;
      const xVal = hasNumericStarts ? Number(turn?.start ?? emo?.t ?? i * 5) : i + 1;
      const trendScore =
        trajectory?.sentiment_trend && typeof trajectory.sentiment_trend[i] === "number"
          ? Math.min(1, Math.max(0, (trajectory.sentiment_trend[i] + 1) / 2))
          : null;
      const rawScore = emo?.score ?? trendScore ?? 0.5;
      const phase = turn?.phase ?? null;
      const phaseMeta = phase ? getPhaseMeta(phase) : null;

      built.push({
        idx: i,
        xValue: xVal,
        xLabel: hasNumericStarts ? `${Math.round(xVal)}s` : `Tur ${i + 1}`,
        turnId,
        sentimentPct: Math.round(rawScore * 100),
        speaker: turn?.speaker ?? "Okänd",
        phase,
        phaseLabel: phaseMeta?.label ?? null,
        escalation: escalationTurns.has(i),
        isPeak: peakTurn === i,
        isReturn: returnedTurnIds.has(turnId),
      });
    }

    const spans = buildPhaseSpans(built);

    const events: Array<{ turnId: string; label: string; kind: "escalation" | "return" | "peak" }> = [];
    for (const pt of built) {
      if (pt.isPeak) {
        events.push({ turnId: pt.turnId, label: `Frustrationstopp (${pt.turnId})`, kind: "peak" });
      } else if (pt.escalation) {
        events.push({ turnId: pt.turnId, label: `Eskalation (${pt.turnId})`, kind: "escalation" });
      }
      if (pt.isReturn) {
        events.push({ turnId: pt.turnId, label: `Fasåtergång (${pt.turnId})`, kind: "return" });
      }
    }

    return {
      points: built,
      useSecondsAxis: hasNumericStarts,
      phaseSpans: spans,
      eventButtons: events,
    };
  }, [conversationControl, emotionTimeline, trajectory, transcript]);

  const seenPhases = React.useMemo(() => {
    const out: Array<{ phase: string; label: string; color: string }> = [];
    const seen = new Set<string>();
    for (const span of phaseSpans) {
      if (!seen.has(span.phase)) {
        seen.add(span.phase);
        out.push({ phase: span.phase, label: span.label, color: span.color });
      }
    }
    return out;
  }, [phaseSpans]);

  return (
    <Card data-testid="call-coaching-timeline">
      <CardHeader className="flex-row flex-wrap items-center justify-between gap-2 space-y-0">
        <div>
          <CardTitle>Samtalstidslinje (sentiment &amp; faser)</CardTitle>
          <CardDescription>
            Sentimentförlopp över samtalets faser med markörer för eskalation och fasåtergång.
          </CardDescription>
        </div>
        {endingType && endingType !== "normal" ? (
          <Badge variant="warning" className="gap-1">
            <AlertTriangle className="size-3" />
            {getEndingTypeLabel(endingType)}
          </Badge>
        ) : null}
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        {points.length === 0 ? (
          <p className="text-sm text-muted-foreground">Ingen sentiment- eller tidslinjedata att visa.</p>
        ) : (
          <>
            <div className="h-56 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart
                  data={points}
                  margin={{ top: 10, right: 12, left: -16, bottom: 0 }}
                  onClick={(state) => {
                    const activeIdx =
                      typeof state?.activeTooltipIndex === "number"
                        ? state.activeTooltipIndex
                        : -1;
                    const hit = activeIdx >= 0 ? points[activeIdx] : undefined;
                    if (hit && onSelectTurn) {
                      onSelectTurn(hit.turnId);
                    }
                  }}
                >
                  {phaseSpans.map((span, idx) => (
                    <ReferenceArea
                      key={`${span.phase}-${idx}`}
                      x1={span.x1}
                      x2={span.x2}
                      fill={span.color}
                      strokeOpacity={0}
                    />
                  ))}
                  <ReferenceLine
                    y={50}
                    stroke="var(--border)"
                    strokeDasharray="4 4"
                  />
                  <XAxis
                    dataKey="xValue"
                    type="number"
                    domain={["dataMin", "dataMax"]}
                    tickFormatter={(v: number) =>
                      useSecondsAxis ? `${Math.round(v)}s` : `#${Math.round(v)}`
                    }
                    tick={{ fill: "var(--muted-foreground)", fontSize: 11 }}
                    tickLine={false}
                    axisLine={{ stroke: "var(--border)" }}
                  />
                  <YAxis
                    domain={[0, 100]}
                    tickFormatter={(v: number) => `${v}%`}
                    tick={{ fill: "var(--muted-foreground)", fontSize: 11 }}
                    tickLine={false}
                    axisLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      background: "var(--popover)",
                      border: "1px solid var(--border)",
                      borderRadius: "var(--radius-md)",
                      color: "var(--popover-foreground)",
                      fontSize: 12,
                    }}
                    labelFormatter={(_, payload) => {
                      const row = payload?.[0]?.payload as TimelineDatum | undefined;
                      if (!row) return "";
                      return `${row.turnId} (${row.xLabel}) · ${row.speaker}${row.phaseLabel ? ` · ${row.phaseLabel}` : ""}`;
                    }}
                    formatter={(val) => [`${val}%`, "Sentiment"]}
                  />
                  <Area
                    type="monotone"
                    dataKey="sentimentPct"
                    fill="var(--primary)"
                    fillOpacity={0.12}
                    stroke="none"
                  />
                  <Line
                    type="monotone"
                    dataKey="sentimentPct"
                    stroke="var(--primary)"
                    strokeWidth={2}
                    dot={{ r: 3, fill: "var(--primary)" }}
                    activeDot={{ r: 5 }}
                  />
                  {points
                    .filter((pt) => pt.escalation || pt.isPeak || pt.isReturn)
                    .map((pt) => (
                      <ReferenceDot
                        key={`mark-${pt.turnId}`}
                        x={pt.xValue}
                        y={pt.sentimentPct}
                        r={5}
                        fill={pt.isPeak || pt.escalation ? "var(--destructive)" : "var(--warning)"}
                        stroke="var(--card)"
                        strokeWidth={1.5}
                      />
                    ))}
                </ComposedChart>
              </ResponsiveContainer>
            </div>

            {seenPhases.length > 0 ? (
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <span className="text-muted-foreground">Faser:</span>
                {seenPhases.map((p) => (
                  <span
                    key={p.phase}
                    className="inline-flex items-center gap-1.5 rounded border border-border px-2 py-0.5"
                    style={{ backgroundColor: p.color }}
                  >
                    {p.label}
                  </span>
                ))}
              </div>
            ) : null}

            {eventButtons.length > 0 && onSelectTurn ? (
              <div className="flex flex-wrap items-center gap-1.5 text-xs">
                <span className="text-muted-foreground">Hoppa till händelse:</span>
                {eventButtons.slice(0, 6).map((ev, i) => (
                  <Button
                    key={`${ev.turnId}-${ev.kind}-${i}`}
                    type="button"
                    variant="outline"
                    size="sm"
                    className="h-6 gap-1 px-2 text-xs"
                    onClick={() => onSelectTurn(ev.turnId)}
                  >
                    {ev.kind === "return" ? (
                      <RotateCcw className="size-3 text-warning" />
                    ) : (
                      <AlertTriangle className="size-3 text-destructive" />
                    )}
                    {ev.label}
                  </Button>
                ))}
              </div>
            ) : null}
          </>
        )}
      </CardContent>
    </Card>
  );
}
