import { create } from "zustand";
import { persist } from "zustand/middleware";

import { apiClient } from "@/lib/api/client";
import { notifyApiError } from "@/lib/notify";
import type { RealCall } from "@/lib/real-data";

interface CallsState {
  /** Real transcribed calls (local cache; synced to server when API is reachable) */
  realCalls: RealCall[];
  /** Monotonic local mutation revision used to invalidate selection/aggregate caches. */
  revision: number;
  /** Add or replace a real call in the registry */
  addRealCall: (call: RealCall) => void;
  /** Remove a call from the registry */
  removeRealCall: (id: string) => void;
  /** Clear all real calls */
  clearRealCalls: () => void;
  /** Pull server-side call history into the local cache (best-effort). */
  syncFromServer: () => Promise<void>;
}

function persistToServer(call: RealCall): void {
  const id = call.transcript.id;
  void apiClient
    .saveCall(id, {
      transcript: call.transcript as unknown as Record<string, unknown>,
      report: call.report as unknown as Record<string, unknown>,
      meta: { source: "webui" },
      customer_id:
        typeof call.transcript.meta?.customer_id === "string"
          ? call.transcript.meta.customer_id
          : undefined,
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
      addRealCall: (call) => {
        set((state) => {
          const remaining = state.realCalls.filter((c) => c.transcript.id !== call.transcript.id);
          return {
            realCalls: [call, ...remaining],
            revision: state.revision + 1,
          };
        });
        persistToServer(call);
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
            calls: Array<{
              id: string;
              transcript?: RealCall["transcript"];
              report?: RealCall["report"];
            }>;
          }>(100);
          const remote: RealCall[] = (res.calls ?? [])
            .filter((c) => c.transcript && c.report)
            .map((c) => ({
              transcript: c.transcript as RealCall["transcript"],
              report: c.report as RealCall["report"],
            }));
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
