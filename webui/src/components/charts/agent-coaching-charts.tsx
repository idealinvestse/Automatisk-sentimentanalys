"use client";

import * as React from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import type { AgentHistoryPerformanceResponse } from "@/lib/api/client";
import { extractEmpathy, extractQa, type RealCall } from "@/lib/real-data";

export function AgentTrendChart({
  agentId,
  reports,
}: {
  agentId: string;
  reports: RealCall[];
}) {
  const points = React.useMemo(() => {
    const dated = reports
      .map((call) => {
        const occ =
          (typeof call.transcript.meta.occurred_at === "string"
            ? call.transcript.meta.occurred_at
            : null) ??
          (typeof call.report.occurred_at === "string" ? call.report.occurred_at : null);
        if (!occ) return null;
        const ts = Date.parse(occ);
        if (Number.isNaN(ts)) return null;
        const qa = extractQa(call.report);
        const emp = extractEmpathy(call.report);
        const ap = call.report.results?.agent_performance as
          | Record<string, Record<string, unknown>>
          | undefined;
        const apEmp =
          typeof ap?.agent?.empathy_score === "number"
            ? Math.round(ap.agent.empathy_score * 100)
            : null;
        return {
          ts,
          dateLabel: occ.slice(0, 10),
          callId: call.transcript.id,
          qaScore: qa?.score !== null && qa?.score !== undefined ? Math.round(qa.score) : null,
          empathyScore:
            emp && Number.isFinite(emp.overall_empathy)
              ? Math.round(emp.overall_empathy)
              : apEmp,
        };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null)
      .sort((a, b) => a.ts - b.ts);

    return dated;
  }, [reports]);

  return (
    <Card data-testid="agent-trend-chart">
      <CardHeader>
        <CardTitle className="text-sm">Kronologisk utveckling — {agentId}</CardTitle>
        <CardDescription>
          QA-poäng och empati över tid för verifierade samtal med tidsstämpel.
        </CardDescription>
      </CardHeader>
      <CardContent>
        {points.length < 2 ? (
          <p className="text-xs text-muted-foreground">
            Minst 2 verifierade samtal med giltig samtalstidpunkt krävs för att visa trendlinje.
          </p>
        ) : (
          <div className="h-56 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={points} margin={{ top: 8, right: 16, left: -16, bottom: 0 }}>
                <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" vertical={false} />
                <XAxis
                  dataKey="dateLabel"
                  tick={{ fill: "var(--muted-foreground)", fontSize: 11 }}
                  tickLine={false}
                  axisLine={{ stroke: "var(--border)" }}
                />
                <YAxis
                  domain={[0, 100]}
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
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line
                  type="monotone"
                  dataKey="qaScore"
                  name="QA-poäng"
                  stroke="var(--primary)"
                  strokeWidth={2}
                  connectNulls
                  dot={{ r: 3 }}
                />
                <Line
                  type="monotone"
                  dataKey="empathyScore"
                  name="Empati (%)"
                  stroke="var(--success)"
                  strokeWidth={2}
                  connectNulls
                  dot={{ r: 3 }}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </CardContent>
    </Card>
  );
}

export function AgentCallTypeChart({
  agentId,
  byCallType,
}: {
  agentId: string;
  byCallType: AgentHistoryPerformanceResponse["by_call_type"];
}) {
  const rows = Object.entries(byCallType ?? {}).map(([callType, metrics]) => {
    const emp = metrics?.averages?.empathy_score;
    const qa = metrics?.averages?.qa_score;
    return {
      callType,
      calls: metrics.call_count ?? 0,
      empathyPct: typeof emp === "number" ? Math.round(emp * 100) : null,
      qaScore: typeof qa === "number" ? Math.round(qa) : null,
    };
  });

  if (rows.length === 0) return null;

  return (
    <Card data-testid="agent-call-type-chart">
      <CardHeader>
        <CardTitle className="text-sm">Uppföljning per ärendetyp — {agentId}</CardTitle>
        <CardDescription>
          Jämförelse mellan ärendetyper i verifierad serverhistorik.
        </CardDescription>
      </CardHeader>
      <CardContent>
        <div className="h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={rows} margin={{ top: 8, right: 16, left: -16, bottom: 0 }}>
              <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" vertical={false} />
              <XAxis
                dataKey="callType"
                tick={{ fill: "var(--muted-foreground)", fontSize: 11 }}
                tickLine={false}
                axisLine={{ stroke: "var(--border)" }}
              />
              <YAxis
                domain={[0, 100]}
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
                formatter={(val, name) => [`${val}`, String(name)]}
              />
              <Legend wrapperStyle={{ fontSize: 11 }} />
              <Bar dataKey="qaScore" name="Snitt QA" fill="var(--primary)" radius={[4, 4, 0, 0]} />
              <Bar
                dataKey="empathyPct"
                name="Empati (%)"
                fill="var(--success)"
                radius={[4, 4, 0, 0]}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </CardContent>
    </Card>
  );
}
