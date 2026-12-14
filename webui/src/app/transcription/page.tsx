"use client";

import * as React from "react";
import { Radio, Play, Square, Trash2, Upload, FileAudio } from "lucide-react";
import { useMutation } from "@tanstack/react-query";

import { AnalysisJobPanel } from "@/components/analysis-job-panel";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Checkbox } from "@/components/ui/checkbox";
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Progress } from "@/components/ui/progress";
import { EmptyState } from "@/components/empty-state";
import { TranscriptionJobsPanel } from "@/components/transcription-jobs-panel";
import { useTranscriptionSocket } from "@/hooks/use-transcription-socket";
import { useCallsStore } from "@/lib/store/calls";
import {
  apiClient,
  ApiError,
  isDirectApiEnabled,
  type TranscribeRequest,
  type PipelineReport,
  type CustomerRef,
} from "@/lib/api/client";
import { notifyApiError, notifySuccess } from "@/lib/notify";
import { cn } from "@/lib/utils";
import type { WsConnectionStatus } from "@/lib/transcription-events";

const STATUS_LABEL: Record<WsConnectionStatus, string> = {
  connected: "Ansluten",
  reconnecting: "Återansluter…",
  disconnected: "Frånkopplad",
  unauthorized: "Ej auktoriserad",
};

const STATUS_VARIANT: Record<WsConnectionStatus, "success" | "warning" | "secondary" | "destructive"> = {
  connected: "success",
  reconnecting: "warning",
  disconnected: "secondary",
  unauthorized: "destructive",
};

const LEVEL_CLASS: Record<string, string> = {
  info: "text-success",
  warning: "text-warning-text",
  error: "text-destructive",
};

function requireServerCallId(...ids: Array<string | null | undefined>): string {
  const id = ids.find((value) => typeof value === "string" && value.trim().length > 0);
  if (!id) {
    throw new ApiError(
      "Analysen saknar serverutfärdat samtals-ID och sparades inte i dashboard.",
    );
  }
  return id;
}

function parseOptionalOccurredAtIso(raw: string): string | undefined {
  const trimmed = raw.trim();
  if (!trimmed) return undefined;
  const dt = new Date(trimmed);
  if (Number.isNaN(dt.getTime())) {
    throw new ApiError("Ogiltig samtalstidpunkt – ange datum och tid eller lämna tomt.");
  }
  return dt.toISOString();
}

export default function TranscriptionPage() {
  const labEnabled = isDirectApiEnabled();
  const { status, logs, progress, done, partialAnalysis, connect, disconnect, clearLogs } =
    useTranscriptionSocket();
  const [jobIdInput, setJobIdInput] = React.useState("");
  const [selectedFile, setSelectedFile] = React.useState<File | null>(null);
  const [useLocalLlm, setUseLocalLlm] = React.useState(false);
  const [agentIdInput, setAgentIdInput] = React.useState("");
  const [verifyManualAssignment, setVerifyManualAssignment] = React.useState(false);
  const [occurredAtInput, setOccurredAtInput] = React.useState("");
  const [callTypeInput, setCallTypeInput] = React.useState("");
  const [resolvedCustomer, setResolvedCustomer] = React.useState<CustomerRef | null>(null);
  const [analysisSegments, setAnalysisSegments] = React.useState<unknown[]>([]);
  const [pendingCall, setPendingCall] = React.useState<{
    title: string;
    durationS: number;
    segments: Array<{ speaker: string; text: string; start: number; end: number }>;
    customer: CustomerRef | null;
    callId: string | null;
    profile: string;
    agentId?: string;
    assignmentStatus?: "verified" | "unverified";
    assignmentSource?: "operator_manual" | "unverified_hint";
    occurredAt?: string;
    callType?: string;
  } | null>(null);
  const logEndRef = React.useRef<HTMLDivElement>(null);
  const addRealCall = useCallsStore((state) => state.addRealCall);

  const transcribeMutation = useMutation({
    mutationFn: async () => {
      if (!selectedFile) throw new ApiError("Välj en ljudfil att ladda upp");
      const trimmedAgent = agentIdInput.trim() || undefined;
      const occurredAtIso = parseOptionalOccurredAtIso(occurredAtInput);
      const callTypeSlug = callTypeInput.trim().toLowerCase() || undefined;
      const assignmentStatus: "verified" | "unverified" | undefined = trimmedAgent
        ? verifyManualAssignment
          ? "verified"
          : "unverified"
        : undefined;
      const assignmentSource: "operator_manual" | "unverified_hint" | undefined = trimmedAgent
        ? verifyManualAssignment
          ? "operator_manual"
          : "unverified_hint"
        : undefined;

      // Upload file first
      const uploadResult = await apiClient.upload(selectedFile);
      const uploadedCustomer = uploadResult.customer ?? null;
      if (uploadedCustomer) {
        setResolvedCustomer(uploadedCustomer);
      }
      // Then transcribe using the returned path
      const req: TranscribeRequest = {
        audio_path: uploadResult.audio_path,
        original_filename: uploadResult.filename,
        backend: "faster",
        model: "kb-whisper-large",
        language: "sv",
        device: labEnabled && useLocalLlm ? "cpu" : "auto",
        word_timestamps: true,
        vad: true,
        ...(trimmedAgent ? { agent_id: trimmedAgent } : {}),
        ...(assignmentStatus ? { assignment_status: assignmentStatus } : {}),
        ...(assignmentSource ? { assignment_source: assignmentSource } : {}),
        ...(occurredAtIso ? { occurred_at: occurredAtIso } : {}),
        ...(callTypeSlug ? { call_type: callTypeSlug } : {}),
      };
      const transcribeResult = await apiClient.transcribe(req);

      // Convert transcript to segments format for analyzePipeline
      const transcript = transcribeResult.transcript as Record<string, unknown>;
      const rawSegments = transcript.segments as
        | Array<{ speaker: string; text: string; start: number; end?: number }>
        | undefined;
      const segments = (rawSegments || []).map((s) => ({
        speaker: s.speaker || "UNKNOWN",
        text: s.text,
        start: s.start,
        end: s.end ?? s.start + 1,
      }));

      if (segments.length === 0) {
        throw new ApiError(
          "Transkriberingen innehöll inget tal som kan analyseras. Kontrollera ljudfilen och försök igen.",
        );
      }

      const customer = uploadResult.customer ?? transcribeResult.customer ?? null;
      setResolvedCustomer(customer);
      const profile = customer?.analyzer_profile ?? "callcenter";
      const callId = transcribeResult.call_id ?? null;
      const customerLabel = customer?.display_name || customer?.customer_id || "Ej angiven";

      // Calculate duration from segments
      const durationS = segments.length > 0 ? segments[segments.length - 1].end : 0;

      if (labEnabled && useLocalLlm) {
        setAnalysisSegments(segments);
        setPendingCall({
          title: selectedFile.name,
          durationS,
          segments,
          customer,
          callId,
          profile,
          agentId: transcribeResult.agent_id ?? trimmedAgent,
          assignmentStatus,
          assignmentSource,
          occurredAt: transcribeResult.occurred_at ?? occurredAtIso,
          callType: transcribeResult.call_type ?? callTypeSlug,
        });
        return transcribeResult;
      }

      // Run pipeline analysis
      const report = await apiClient.analyzePipeline<PipelineReport>(segments, {
        profile,
        original_filename: uploadResult.filename,
        call_id: callId,
        ...(trimmedAgent ? { agent_id: trimmedAgent } : {}),
        ...(assignmentStatus ? { assignment_status: assignmentStatus } : {}),
        ...(assignmentSource ? { assignment_source: assignmentSource } : {}),
        ...(occurredAtIso ? { occurred_at: occurredAtIso } : {}),
        ...(callTypeSlug ? { call_type: callTypeSlug } : {}),
      });

      const resolvedAgentId = report.agent_id ?? transcribeResult.agent_id ?? trimmedAgent ?? null;
      const resolvedStatus = report.assignment_status ?? transcribeResult.assignment_status ?? "unknown";
      const resolvedSource = report.assignment_source ?? transcribeResult.assignment_source ?? "none";
      const resolvedOccurredAt = report.occurred_at ?? transcribeResult.occurred_at ?? occurredAtIso ?? null;
      const resolvedCallType = report.call_type ?? transcribeResult.call_type ?? callTypeSlug ?? null;
      const resolvedRevision = report.revision ?? transcribeResult.revision ?? null;

      // Server-issued call id is the only identity; never invent `real-${Date.now()}`.
      const call = {
        transcript: {
          id: requireServerCallId(report.call_id, callId),
          title: selectedFile.name,
          meta: {
            agent: resolvedAgentId ?? "Ej tilldelad",
            agent_id: resolvedAgentId,
            assignment_status: resolvedStatus,
            assignment_source: resolvedSource,
            occurred_at: resolvedOccurredAt,
            call_type: resolvedCallType,
            revision: resolvedRevision,
            customer: customerLabel,
            customer_id: customer?.customer_id,
            duration_s: durationS,
            category: resolvedCallType ?? "uppladdad",
          },
          segments,
        },
        report,
      };
      addRealCall(call, { syncToServer: report.persisted !== true });

      return transcribeResult;
    },
    onSuccess: () => {
      notifySuccess(
        labEnabled && useLocalLlm
          ? "Transkribering klar - starta den lokala analysen nedan"
          : "Transkribering och analys klar - samtal sparat i dashboard",
      );
      setSelectedFile(null);
    },
    onError: (err) => notifyApiError(err, "Transkriberingsfel: "),
  });

  const completeLocalAnalysis = React.useCallback(
    async (jobId: string) => {
      if (!pendingCall) return;
      try {
        const report = await apiClient.getAnalysisJobResult(jobId);
        const customerLabel =
          pendingCall.customer?.display_name || pendingCall.customer?.customer_id || "Ej angiven";
        const resolvedAgentId = report.agent_id ?? pendingCall.agentId ?? null;
        const resolvedStatus =
          report.assignment_status ?? pendingCall.assignmentStatus ?? "unknown";
        const resolvedSource = report.assignment_source ?? pendingCall.assignmentSource ?? "none";
        const resolvedOccurredAt = report.occurred_at ?? pendingCall.occurredAt ?? null;
        const resolvedCallType = report.call_type ?? pendingCall.callType ?? null;
        addRealCall(
          {
            transcript: {
              id: requireServerCallId(report.call_id, pendingCall.callId),
              title: pendingCall.title,
              meta: {
                agent: resolvedAgentId ?? "Ej tilldelad",
                agent_id: resolvedAgentId,
                assignment_status: resolvedStatus,
                assignment_source: resolvedSource,
                occurred_at: resolvedOccurredAt,
                call_type: resolvedCallType,
                revision: report.revision ?? null,
                customer: customerLabel,
                customer_id: pendingCall.customer?.customer_id,
                duration_s: pendingCall.durationS,
                category: resolvedCallType ?? "uppladdad",
              },
              segments: pendingCall.segments,
            },
            report,
          },
          { syncToServer: report.persisted !== true },
        );
        setPendingCall(null);
        setAnalysisSegments([]);
        notifySuccess("Lokal LM Studio-analys klar - samtal sparat i dashboard");
      } catch (err) {
        notifyApiError(err, "Kunde inte hämta lokal analys: ");
      }
    },
    [addRealCall, pendingCall],
  );

  React.useEffect(() => {
    logEndRef.current?.scrollIntoView({ block: "end" });
  }, [logs]);

  const isConnected = status !== "disconnected";

  return (
    <div className="flex flex-col gap-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h1 className="text-xl font-semibold tracking-tight">Transkribering</h1>
          <p className="text-sm text-muted-foreground">
            Live-loggar och jobbstatus från backendens WebSocket (<code>/ws/transcription</code>).
            Lokal ASR är standard. Moln-STT (Deepgram) kräver explicit{" "}
            <code>provider: &quot;cloud&quot;</code> och <code>DEEPGRAM_API_KEY</code> i API/config
            — råljud lämnar då maskinen. För callcenter-ljud, använd{" "}
            <code>preprocess_mode: &quot;callcenter&quot;</code> i backend-konfigurationen.
          </p>
        </div>
        <Badge variant={STATUS_VARIANT[status]} className="gap-1.5">
          <Radio className="size-3" />
          {STATUS_LABEL[status]}
        </Badge>
      </div>

      <Card>
        <CardHeader>
          <CardTitle>Anslutning</CardTitle>
          <CardDescription>
            Prenumerera på ett specifikt jobb-id, eller lämna tomt för alla händelser.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-wrap items-end gap-3">
          <div className="flex min-w-48 flex-1 flex-col gap-1.5">
            <label htmlFor="job-id" className="text-xs font-medium text-muted-foreground">
              Jobb-id (valfritt)
            </label>
            <Input
              id="job-id"
              placeholder="t.ex. 3f1c2b..."
              value={jobIdInput}
              onChange={(e) => setJobIdInput(e.target.value)}
              disabled={isConnected}
            />
          </div>
          {isConnected ? (
            <Button variant="outline" onClick={disconnect} className="gap-1.5">
              <Square className="size-4" />
              Koppla från
            </Button>
          ) : (
            <Button onClick={() => connect(jobIdInput.trim() || undefined)} className="gap-1.5">
              <Play className="size-4" />
              Anslut
            </Button>
          )}
          <Button variant="ghost" onClick={clearLogs} className="gap-1.5">
            <Trash2 className="size-4" />
            Rensa loggar
          </Button>
        </CardContent>
      </Card>

      <TranscriptionJobsPanel />

      {labEnabled ? (
        <AnalysisJobPanel segments={analysisSegments} onCompleted={completeLocalAnalysis} />
      ) : null}

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <FileAudio className="size-4" />
            Starta transkribering
          </CardTitle>
          <CardDescription>
            Ladda upp en ljudfil (wav, mp3, m4a, flac, ogg, webm) för transkribering.
          </CardDescription>
        </CardHeader>
        <CardContent className="flex flex-col gap-4">
          {labEnabled ? (
            <label className="flex items-center gap-2 text-sm">
              <Checkbox
                checked={useLocalLlm}
                onCheckedChange={(checked) => setUseLocalLlm(checked === true)}
              />
              Kör efteranalys lokalt med LM Studio (CPU-ASR, 70k-profil)
            </label>
          ) : null}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
            <div className="flex flex-col gap-1.5">
              <label htmlFor="agent-id" className="text-xs font-medium text-muted-foreground">
                Telefonist-ID (valfritt)
              </label>
              <Input
                id="agent-id"
                placeholder="t.ex. Agent-101 (lämna tomt om ej tilldelad)"
                value={agentIdInput}
                onChange={(e) => {
                  setAgentIdInput(e.target.value);
                  if (!e.target.value.trim()) setVerifyManualAssignment(false);
                }}
                disabled={transcribeMutation.isPending}
              />
            </div>
            <div className="flex flex-col gap-1.5">
              <label htmlFor="occurred-at" className="text-xs font-medium text-muted-foreground">
                Samtalstidpunkt (valfritt)
              </label>
              <Input
                id="occurred-at"
                type="datetime-local"
                value={occurredAtInput}
                onChange={(e) => setOccurredAtInput(e.target.value)}
                disabled={transcribeMutation.isPending}
              />
            </div>
            <div className="flex flex-col gap-1.5">
              <label htmlFor="call-type" className="text-xs font-medium text-muted-foreground">
                Ärendetyp (valfritt)
              </label>
              <Input
                id="call-type"
                placeholder="t.ex. billing, support"
                value={callTypeInput}
                onChange={(e) => setCallTypeInput(e.target.value)}
                disabled={transcribeMutation.isPending}
              />
            </div>
          </div>
          {agentIdInput.trim() ? (
            <label className="flex items-center gap-2 text-sm">
              <Checkbox
                checked={verifyManualAssignment}
                onCheckedChange={(checked) => setVerifyManualAssignment(checked === true)}
              />
              Verifierad manuell koppling (krävs för individuell uppföljning)
            </label>
          ) : null}
          <div className="flex flex-col gap-1.5">
            <label htmlFor="audio-file" className="text-xs font-medium text-muted-foreground">
              Välj ljudfil
            </label>
            <Input
              id="audio-file"
              type="file"
              accept=".wav,.mp3,.m4a,.flac,.ogg,.webm,.opus"
              onChange={(e) => {
                setSelectedFile(e.target.files?.[0] ?? null);
                setResolvedCustomer(null);
              }}
              disabled={transcribeMutation.isPending}
            />
            {selectedFile && (
              <p className="text-xs text-muted-foreground">
                Vald fil: {selectedFile.name} ({(selectedFile.size / 1024 / 1024).toFixed(2)} MB)
              </p>
            )}
            {resolvedCustomer ? (
              <p className="text-xs text-muted-foreground">
                Kund: <span className="font-medium text-foreground">{resolvedCustomer.display_name}</span>
                {" "}
                <span className="font-mono">({resolvedCustomer.customer_id})</span>
                {" · "}
                profil {resolvedCustomer.analyzer_profile}
              </p>
            ) : null}
          </div>
          <Button
            onClick={() => transcribeMutation.mutate()}
            disabled={transcribeMutation.isPending || !selectedFile}
            className="w-fit gap-1.5"
          >
            <Upload className="size-4" />
            {transcribeMutation.isPending ? "Startar..." : "Ladda upp och transkribera"}
          </Button>
        </CardContent>
      </Card>

      {progress ? (
        <Card>
          <CardHeader>
            <CardTitle>Förlopp</CardTitle>
            {progress.current_file ? (
              <CardDescription className="truncate">{progress.current_file}</CardDescription>
            ) : null}
          </CardHeader>
          <CardContent className="flex flex-col gap-2">
            <Progress
              value={
                progress.progress !== undefined
                  ? progress.progress * 100
                  : (progress.processed / Math.max(progress.total, 1)) * 100
              }
            />
            <span className="text-xs text-muted-foreground">
              {progress.processed} / {progress.total} filer
            </span>
          </CardContent>
        </Card>
      ) : null}

      {done ? (
        <Card>
          <CardContent className="flex items-center gap-3 pt-5 text-sm">
            <Badge variant={done.failed > 0 ? "warning" : "success"}>Klart</Badge>
            <span>
              {done.ok} lyckades{done.failed > 0 ? `, ${done.failed} misslyckades` : ""}.
            </span>
          </CardContent>
        </Card>
      ) : null}

      {partialAnalysis ? (
        <Card>
          <CardContent className="flex flex-wrap items-center gap-3 pt-5 text-sm">
            <Badge variant="secondary">Delanalys</Badge>
            <span>
              {partialAnalysis.segment_count} segment · {partialAnalysis.sentiment_count} sentiment
              {partialAnalysis.job_id ? (
                <span className="text-muted-foreground">
                  {" "}
                  · jobb {partialAnalysis.job_id.slice(0, 8)}…
                </span>
              ) : null}
            </span>
          </CardContent>
        </Card>
      ) : null}

      <Card>
        <CardHeader>
          <CardTitle>Live-loggar</CardTitle>
        </CardHeader>
        <CardContent>
          {logs.length === 0 ? (
            <EmptyState
              icon={Radio}
              title="Inga loggar ännu"
              hint={
                isConnected
                  ? "Väntar på händelser från backend."
                  : "Klicka på Anslut för att börja lyssna på live-transkriberingsloggar."
              }
            />
          ) : (
            <div className="max-h-96 overflow-y-auto rounded-md bg-muted/30 p-3 font-mono text-xs leading-relaxed">
              {logs.map((log, i) => (
                <div key={i} className="flex gap-2">
                  <span className="shrink-0 text-muted-foreground">
                    {log.ts ? log.ts.slice(11, 19) : "--:--:--"}
                  </span>
                  <span className={cn("shrink-0 font-semibold uppercase", LEVEL_CLASS[log.level] ?? "")}>
                    {log.level}
                  </span>
                  <span className="min-w-0 break-words">{log.msg}</span>
                </div>
              ))}
              <div ref={logEndRef} />
            </div>
          )}
        </CardContent>
      </Card>

      <p className="text-xs text-muted-foreground">
        Auth: REST går via BFF med server-side <code>SENTIMENT_API_KEY</code>. WebSocket
        hämtar ticket via <code>GET /ws/transcription/ticket</code> och ansluter med{" "}
        <code>?token=</code> mot <code>NEXT_PUBLIC_API_BASE_URL</code>.
      </p>
    </div>
  );
}
