"use client";

import * as React from "react";
import { Fragment, useRef } from "react";
import { useVirtualizer } from "@tanstack/react-virtual";

export interface TranscriptTurn {
  turnId?: string;
  speaker: string;
  text: string;
  start: number | null;
  end?: number | null;
}

/**
 * Virtualized transcript list using @tanstack/react-virtual.
 *
 * Renders only the visible rows (+overscan) regardless of transcript length,
 * so calls with hundreds/thousands of turns stay smooth. Supports turn
 * anchoring and visual highlighting for coaching evidence links.
 */
export function TranscriptView({
  turns,
  className,
  activeTurnId,
  callId,
}: {
  turns: TranscriptTurn[];
  className?: string;
  activeTurnId?: string | null;
  callId?: string;
}) {
  const parentRef = useRef<HTMLDivElement>(null);

  const virtualizer = useVirtualizer({
    count: turns.length,
    getScrollElement: () => parentRef.current,
    estimateSize: () => 64, // approx row height; measured rows override this
    overscan: 8,
  });

  const activeIndex = React.useMemo(
    () =>
      activeTurnId
        ? turns.findIndex((t, idx) => (t.turnId ?? `t${idx + 1}`) === activeTurnId)
        : -1,
    [turns, activeTurnId],
  );

  React.useEffect(() => {
    if (activeIndex >= 0) {
      virtualizer.scrollToIndex(activeIndex, { align: "center" });
    }
  }, [activeIndex, virtualizer]);

  if (turns.length === 0) {
    return <p className="text-sm text-muted-foreground">Inget transkript.</p>;
  }

  const items = virtualizer.getVirtualItems();

  return (
    <div
      ref={parentRef}
      data-call-id={callId}
      className={`max-h-96 overflow-y-auto ${className ?? ""}`}
      aria-label="Transkript"
    >
      <div
        style={{
          height: `${virtualizer.getTotalSize()}px`,
          width: "100%",
          position: "relative",
        }}
      >
        {items.map((virtualItem) => {
          const turn = turns[virtualItem.index];
          if (!turn) return null;
          const turnId = turn.turnId ?? `t${virtualItem.index + 1}`;
          const isActive = Boolean(activeTurnId && activeTurnId === turnId);
          return (
            <div
              key={virtualItem.key}
              data-index={virtualItem.index}
              data-call-id={callId}
              data-turn-id={turnId}
              data-testid={`transcript-turn-${turnId}`}
              data-highlighted={isActive ? "true" : "false"}
              aria-current={isActive ? "true" : undefined}
              ref={virtualizer.measureElement}
              style={{
                position: "absolute",
                top: 0,
                left: 0,
                width: "100%",
                transform: `translateY(${virtualItem.start}px)`,
              }}
              className={`flex gap-3 py-1.5 ${
                isActive ? "rounded-md bg-primary/10 px-2 ring-2 ring-primary" : ""
              }`}
            >
              <div className="flex w-16 shrink-0 flex-col items-start gap-0.5 tabular-nums">
                <span className="font-mono text-[11px] font-medium text-muted-foreground">
                  {turnId}
                </span>
                <span className="text-xs text-muted-foreground">
                  {turn.start !== null && Number.isFinite(turn.start)
                    ? `${Math.round(turn.start)}s`
                    : "—"}
                </span>
              </div>
              <div className="flex min-w-0 flex-col">
                <span
                  className={
                    turn.speaker === "Agent" || turn.speaker === "Telefonist"
                      ? "text-xs font-medium text-primary"
                      : "text-xs font-medium text-muted-foreground"
                  }
                >
                  {turn.speaker}
                </span>
                <span className="text-sm">{turn.text}</span>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}

/** Non-virtualized fallback for very short transcripts (kept for parity). */
export function TranscriptList({
  turns,
  className,
  activeTurnId,
  callId,
}: {
  turns: TranscriptTurn[];
  className?: string;
  activeTurnId?: string | null;
  callId?: string;
}) {
  if (turns.length === 0) {
    return <p className="text-sm text-muted-foreground">Inget transkript.</p>;
  }
  return (
    <div
      data-call-id={callId}
      className={`flex max-h-96 flex-col gap-3 overflow-y-auto ${className ?? ""}`}
    >
      {turns.map((turn, i) => {
        const turnId = turn.turnId ?? `t${i + 1}`;
        const isActive = Boolean(activeTurnId && activeTurnId === turnId);
        return (
          <Fragment key={turnId}>
            <div
              data-call-id={callId}
              data-turn-id={turnId}
              data-testid={`transcript-turn-${turnId}`}
              data-highlighted={isActive ? "true" : "false"}
              aria-current={isActive ? "true" : undefined}
              className={`flex gap-3 ${
                isActive ? "rounded-md bg-primary/10 p-2 ring-2 ring-primary" : ""
              }`}
            >
              <div className="flex w-16 shrink-0 flex-col items-start gap-0.5 tabular-nums">
                <span className="font-mono text-[11px] font-medium text-muted-foreground">
                  {turnId}
                </span>
                <span className="text-xs text-muted-foreground">
                  {turn.start !== null && Number.isFinite(turn.start)
                    ? `${Math.round(turn.start)}s`
                    : "—"}
                </span>
              </div>
              <div className="flex min-w-0 flex-col">
                <span
                  className={
                    turn.speaker === "Agent" || turn.speaker === "Telefonist"
                      ? "text-xs font-medium text-primary"
                      : "text-xs font-medium text-muted-foreground"
                  }
                >
                  {turn.speaker}
                </span>
                <span className="text-sm">{turn.text}</span>
              </div>
            </div>
          </Fragment>
        );
      })}
    </div>
  );
}
