import { create } from "zustand";
import { persist } from "zustand/middleware";

import { apiClient } from "@/lib/api/client";
import { notifyApiError } from "@/lib/notify";
import type { RealCall } from "@/lib/real-data";

export interface ServerCallDoc {
  id: string;
  revision?: number | null;
  occurred_at?: string | null;
  call_type?: string | null;
  customer_id?: string | null;
  agent_id?: string | null;
  assignment_status?: string | null;
  assignment_source?: string | null;
  provenance?: { original_filename?: string | null; [key: string]: unknown } | null;
  transcript?: RealCall["transcript"];
  report?: RealCall["report"];
}

export function hydrateServerCall(doc: ServerCallDoc): RealCall | null {
  if (!doc?.transcript || !doc?.report) return null;
  const t = doc.transcript;
  const r = doc.report;
  const prevMeta = (t.meta ?? {}) as Partial<RealCall["transcript"]["meta"]>;
  const agentId =
    (typeof doc.agent_id === "string" && doc.agent_id.trim() ? doc.agent_id.trim() : null) ??
    (typeof prevMeta.agent_id === "string" && prevMeta.agent_id.trim()
      ? prevMeta.agent_id.trim()
      : null);
  const assignmentStatus = doc.assignment_status ?? prevMeta.assignment_status ?? "unknown";
  const assignmentSource = doc.assignment_source ?? prevMeta.assignment_source ?? "none";
  const occurredAt = doc.occurred_at ?? prevMeta.occurred_at ?? null;
  const callType = doc.call_type ?? prevMeta.call_type ?? null;
  const revision = doc.revision ?? prevMeta.revision ?? null;
  const agentDisplay =
    agentId ??
    (prevMeta.agent && prevMeta.agent !== "Okänd" ? prevMeta.agent : "Ej tilldelad");
  const title =
    t.title ||
    (typeof doc.provenance?.original_filename === "string" && doc.provenance.original_filename
      ? doc.provenance.original_filename
      : doc.id);

  const hydratedTranscript: RealCall["transcript"] = {
    ...t,
    id: t.id || doc.id,
    title,
    meta: {
      ...prevMeta,
      agent: agentDisplay,
      agent_id: agentId,
      assignment_status: assignmentStatus,
      assignment_source: assignmentSource,
      occurred_at: occurredAt,
      call_type: callType,
      revision,
      customer_id: doc.customer_id ?? prevMeta.customer_id,
      duration_s: prevMeta.duration_s ?? 0,
      category: callType ?? prevMeta.category ?? "uppladdad",
    },
  };
  return {
    transcript: hydratedTranscript,
    report: {
      ...r,
      call_id: r.call_id ?? doc.id,
      agent_id: agentId,
      assignment_status: assignmentStatus,
      assignment_source: assignmentSource,
      occurred_at: occurredAt,
      call_type: callType,
      revision,
    },
  };
}

interface CallsState {
  /** Real transcribed calls (local cache; synced to server when API is reachable) */
  realCalls: RealCall[];
  /** Monotonic local mutation revision used to invalidate selection/aggregate caches. */
  revision: number;
  /** Add or replace a real call in the registry */
  addRealCall: (call: RealCall, options?: { syncToServer?: boolean }) => void;
  /** Apply an authoritative server call update (e.g. assignment PATCH) */
  applyServerCallUpdate: (doc: ServerCallDoc) => void;
  /** Remove a call from the registry */
  removeRealCall: (id: string) => void;
  /** Clear all real calls */
  clearRealCalls: () => void;
  /** Pull server-side call history into the local cache (best-effort). */
  syncFromServer: () => Promise<void>;
}

function persistToServer(call: RealCall): void {
  const id = call.transcript.id;
  const agentId =
    typeof call.transcript.meta?.agent_id === "string" && call.transcript.meta.agent_id.trim()
      ? call.transcript.meta.agent_id.trim()
      : undefined;
  const occurredAt =
    typeof call.transcript.meta?.occurred_at === "string" && call.transcript.meta.occurred_at.trim()
      ? call.transcript.meta.occurred_at.trim()
      : undefined;
  const callType =
    typeof call.transcript.meta?.call_type === "string" && call.transcript.meta.call_type.trim()
      ? call.transcript.meta.call_type.trim()
      : undefined;
  void apiClient
    .saveCall(id, {
      transcript: call.transcript as unknown as Record<string, unknown>,
      report: call.report as unknown as Record<string, unknown>,
      meta: { source: "webui" },
      customer_id:
        typeof call.transcript.meta?.customer_id === "string"
          ? call.transcript.meta.customer_id
          : undefined,
      agent_id: agentId,
      occurred_at: occurredAt,
      call_type: callType,
    })
    .catch((err) => {
      notifyApiError(err, "Kunde inte spara samtalet på servern");
    });
}

export const useCallsStore = create<CallsState>()(
  persist(
    (set, get) => ({
      realCalls: [],
      revision: 0,
      addRealCall: (call, options) => {
        set((state) => {
          const remaining = state.realCalls.filter((c) => c.transcript.id !== call.transcript.id);
          return {
            realCalls: [call, ...remaining],
            revision: state.revision + 1,
          };
        });
        if (options?.syncToServer !== false && call.report?.persisted !== true) {
          persistToServer(call);
        }
      },
      applyServerCallUpdate: (doc) => {
        const hydrated = hydrateServerCall(doc);
        if (!hydrated) return;
        set((state) => {
          const existingIdx = state.realCalls.findIndex((c) => c.transcript.id === hydrated.transcript.id);
          const next =
            existingIdx >= 0
              ? state.realCalls.map((c, i) => (i === existingIdx ? hydrated : c))
              : [hydrated, ...state.realCalls];
          return {
            realCalls: next,
            revision: state.revision + 1,
          };
        });
      },
      removeRealCall: (id) => {
        set((state) => ({
          realCalls: state.realCalls.filter((c) => c.transcript.id !== id),
          revision: state.revision + 1,
        }));
        void apiClient.deleteCall(id).catch((err) => {
          notifyApiError(err, "Kunde inte ta bort samtalet på servern");
        });
      },
      clearRealCalls: () =>
        set((state) => ({
          realCalls: [],
          revision: state.revision + 1,
        })),
      syncFromServer: async () => {
        try {
          const res = await apiClient.listCalls<{
            calls: ServerCallDoc[];
          }>(100);
          const remote: RealCall[] = (res.calls ?? [])
            .map((c) => hydrateServerCall(c))
            .filter((c): c is RealCall => c !== null);
          if (remote.length === 0) {
            // A successful empty response means the server history is empty;
            // do not keep deleted calls alive solely in localStorage.
            set((state) => ({
              realCalls: [],
              revision: state.revision + 1,
            }));
            return;
          }
          const local = get().realCalls;
          const byId = new Map<string, RealCall>();
          // Server is authoritative; localStorage is an offline cache only.
          for (const call of [...local, ...remote]) {
            byId.set(call.transcript.id, call);
          }
          set((state) => ({
            realCalls: [...byId.values()],
            revision: state.revision + 1,
          }));
        } catch {
          /* ignore — keep local cache */
        }
      },
    }),
    {
      name: "sentiment-calls-storage",
      version: 2,
      partialize: (state) => ({ realCalls: state.realCalls }),
    },
  ),
);
