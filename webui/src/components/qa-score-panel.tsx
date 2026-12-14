"use client";

import { useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";
import { ClipboardCheck, WifiOff } from "lucide-react";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { EmptyState } from "@/components/empty-state";
import { apiClient, ApiError, type QaAssessment } from "@/lib/api/client";
import { notifyApiError } from "@/lib/notify";
import type { RealCall } from "@/lib/real-data";

export function QaResult({ qa }: { qa?: QaAssessment | null }) {
  if (!qa) return <p className="text-sm text-muted-foreground">Ingen bedömning ännu</p>;
  const hasCriticalFailure = qa.critical_status === "failed";
  if (qa.status === "not_evaluable" || qa.overall_qa_score == null) {
    const reason =
      qa.not_evaluable_reason === "no_agent_turns"
        ? "Ingen agent kunde identifieras."
        : qa.not_evaluable_reason === "insufficient_coverage"
          ? "För låg täckning för slutbetyg."
          : qa.not_evaluable_reason === "missing_mandatory_critical_evidence"
            ? "Obligatoriskt underlag saknas för kritisk skyldighet."
            : qa.not_evaluable_reason === "qa_error"
              ? "Analysen misslyckades."
              : "Tillräckligt underlag saknas.";
    return (
      <div className="space-y-1">
        <p className="text-sm">
          <strong>{hasCriticalFailure ? "Underkänd (kritiskt fel)" : "Ej bedömbart"}</strong> ·{" "}
          {reason}
        </p>
        {qa.partial_qa_score != null && (
          <p className="text-xs text-muted-foreground tabular-nums">
            Delresultat utan slutbetyg: {qa.partial_qa_score}/100
          </p>
        )}
        {qa.coverage != null && (
          <p className="text-xs text-muted-foreground">
            Bedömd andel av kriteriernas vikt {Math.round(100 * qa.coverage)} %
          </p>
        )}
        {qa.approval_blocked && (
          <Badge variant="warning">Godkänt spärrat</Badge>
        )}
      </div>
    );
  }
  return (
    <div className="space-y-1">
      <p className="text-lg font-semibold tabular-nums">QA-poäng {qa.overall_qa_score}/100</p>
      <div className="flex flex-wrap items-center gap-1.5">
        {qa.passed != null && (
          <Badge variant={qa.passed ? "success" : "warning"}>
            {qa.passed ? "Godkänd" : "Underkänd"}
          </Badge>
        )}
        {qa.approval_blocked && (
          <Badge variant="warning">Kritisk spärr</Badge>
        )}
      </div>
      {qa.coverage != null && (
        <p className="text-xs text-muted-foreground">
          Bedömd andel av kriteriernas vikt {Math.round(100 * qa.coverage)} %
        </p>
      )}
    </div>
  );
}

export function QaScorePanel({ reports }: { reports: RealCall[] }) {
  const [selectedId, setSelectedId] = useState<string>("");

  const effectiveId = selectedId || reports[0]?.transcript.id || "";
  const selected = useMemo(
    () => reports.find((r) => r.transcript.id === effectiveId) ?? null,
    [reports, effectiveId],
  );


  const mutation = useMutation({
    mutationFn: async () => {
      if (!selected) throw new ApiError("Välj ett samtal");
      return { id: effectiveId, result: await apiClient.getQaScore(selected.transcript.segments) };
    },
    onError: (err) => notifyApiError(err, "QA-score: "),
  });

  const apiResult = mutation.data?.id === effectiveId ? mutation.data.result : null;

  return (
    <Card>
      <CardHeader>
        <CardTitle className="flex items-center gap-2">
          <ClipboardCheck className="size-4" />
          QA-scorecard
        </CardTitle>
        <CardDescription>
          Jämför pipeline-inbäddad QA med <code>POST /qa/score</code> för ett valt samtal.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-4">
        {reports.length === 0 ? (
          <EmptyState
            icon={WifiOff}
            title="Inga samtal"
            hint="Kör demo-pipeline eller ladda upp ett samtal först."
          />
        ) : (
          <>
            <div className="flex flex-wrap items-end gap-2">
              <div className="flex min-w-48 flex-1 flex-col gap-1.5">
                <label htmlFor="qa-call" className="text-xs font-medium text-muted-foreground">
                  Samtal
                </label>
                <select
                  id="qa-call"
                  className="h-9 rounded-md border border-input bg-background px-3 text-sm"
                  value={effectiveId}
                  onChange={(e) => {
                    setSelectedId(e.target.value);
                    mutation.reset();
                  }}
                >
                  {reports.map((r) => (
                    <option key={r.transcript.id} value={r.transcript.id}>
                      {r.transcript.title} ({r.transcript.id})
                    </option>
                  ))}
                </select>
              </div>
              <Button
                onClick={() => mutation.mutate()}
                disabled={mutation.isPending || !selected}
                className="gap-1.5"
              >
                <ClipboardCheck className="size-4" />
                {mutation.isPending ? "Scorar…" : "Kör /qa/score"}
              </Button>
            </div>

            <div className="grid gap-3 sm:grid-cols-2">
              <div className="rounded-lg border border-border p-3">
                <div className="mb-1 flex items-center gap-2 text-xs text-muted-foreground">
                  Pipeline <Badge variant="outline">analyze_pipeline</Badge>
                </div>
                <QaResult qa={selected?.report.results?.qa} />
              </div>
              <div className="rounded-lg border border-border p-3">
                <div className="mb-1 flex items-center gap-2 text-xs text-muted-foreground">
                  API <Badge variant="outline">/qa/score</Badge>
                </div>
                <QaResult qa={apiResult?.qa} />
              </div>
            </div>
          </>
        )}
      </CardContent>
    </Card>
  );
}
