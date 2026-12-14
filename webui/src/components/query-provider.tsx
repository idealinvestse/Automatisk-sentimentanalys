"use client";

import * as React from "react";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";

import { useCallsStore } from "@/lib/store/calls";

export function QueryProvider({ children }: { children: React.ReactNode }) {
  const [client] = React.useState(
    () =>
      new QueryClient({
        defaultOptions: {
          queries: {
            staleTime: 30_000,
            refetchOnWindowFocus: false,
            retry: 1,
          },
        },
      }),
  );

  const callsRevision = useCallsStore((state) => state.revision);
  React.useEffect(() => {
    if (callsRevision === 0) return;
    void client.invalidateQueries({ queryKey: ["agent_performance"] });
    void client.invalidateQueries({ queryKey: ["agent_history_performance"] });
    void client.invalidateQueries({ queryKey: ["hot_topics"] });
  }, [callsRevision, client]);

  return <QueryClientProvider client={client}>{children}</QueryClientProvider>;
}
