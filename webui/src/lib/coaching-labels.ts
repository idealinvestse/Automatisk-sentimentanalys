/**
 * Swedish domain labels, status metadata, and safe formatting helpers for
 * coaching_v2, conversation_control, call_closure, QA v2, and coaching plans.
 */

export type BadgeVariant =
  | "default"
  | "secondary"
  | "success"
  | "warning"
  | "destructive"
  | "outline";

const BEHAVIOR_LABELS: Record<string, string> = {
  pending_owner_and_timeframe: "Ansvarig & tidsram vid öppet ärende",
};

export function getBehaviorLabel(behavior: string): string {
  return BEHAVIOR_LABELS[behavior] ?? behavior.replace(/_/g, " ");
}

const PLAN_STATUS_META: Record<
  string,
  { label: string; variant: BadgeVariant; description: string }
> = {
  waiting_for_session: {
    label: "Väntar på coachningssession",
    variant: "outline",
    description:
      "Ingen genomförd coachsession har loggats ännu. Baslinjen är preliminär tills första sessionen låser den.",
  },
  too_early_to_assess: {
    label: "För tidigt att bedöma",
    variant: "outline",
    description:
      "Antalet jämförbara samtal efter sessionen understiger minsta stickprovskravet.",
  },
  in_progress: {
    label: "Pågående uppföljning",
    variant: "secondary",
    description:
      "Tillräckligt underlag finns; beteendet följs mot uppsatt målnivå.",
  },
  target_reached: {
    label: "Mål uppnått",
    variant: "success",
    description:
      "Observerad måluppfyllelse i jämförbara samtal efter sessionen når eller överstiger målnivån.",
  },
  comparison_stale: {
    label: "Jämförelse inaktuell",
    variant: "warning",
    description:
      "Underliggande samtal eller bedömningsmetod har ändrats sedan baslinjen låstes; resultat och delta döljs.",
  },
};

export function getPlanStatusMeta(
  status: string,
  fallbackLabel?: string | null,
): { label: string; variant: BadgeVariant; description: string } {
  const hit = PLAN_STATUS_META[status];
  if (hit) {
    return fallbackLabel ? { ...hit, label: fallbackLabel } : hit;
  }
  return {
    label: fallbackLabel || status.replace(/_/g, " "),
    variant: "outline",
    description: "Status beräknad av servern.",
  };
}

const EXCLUSION_LABELS: Record<string, string> = {
  wrong_call_type: "Fel ärendetyp",
  unknown_speaker_role: "Okänd talarroll",
  unverified_agent_assignment: "Ej verifierad telefonistkoppling",
  duplicate_call: "Dubblettsamtal",
  call_deleted: "Raderat samtal",
  partial_history: "Endast delhistorik",
  abrupt_ending: "Avbrutet samtalsavslut",
  recording_cut: "Inspelning avbruten",
  dropped_call: "Bruten linje",
  missing_ending: "Saknad slutdel",
  missing_timestamp: "Saknar samtalstidpunkt",
  not_evaluable: "Ej bedömbart",
  not_applicable: "Ej tillämpligt",
  after_follow_up_window: "Efter uppföljningsfönstret",
  outside_plan_windows: "Utanför planens tidsfönster",
};

export function getExclusionReasonLabel(reason: string): string {
  return EXCLUSION_LABELS[reason] ?? reason.replace(/_/g, " ");
}

const STALE_REASON_LABELS: Record<string, string> = {
  underlying_call_deleted: "Ett samtal i baslinjen har raderats",
  baseline_cohort_changed_after_lock:
    "Samtalsurval eller revision i baslinjen ändrades efter låsning",
  baseline_calls_changed: "Baslinjesamtal har ändrats",
  assessment_reanalyzed: "Samtalsbedömningen har räknats om",
  plan_rules_changed: "Urvalsreglerna har ändrats",
  metric_version_changed: "Mätmetodversionen har ändrats",
};

export function getStaleReasonLabel(reason: string): string {
  return STALE_REASON_LABELS[reason] ?? reason.replace(/_/g, " ");
}

const PHASE_META: Record<
  string,
  { label: string; badgeVariant: BadgeVariant; bandColor: string }
> = {
  opening: { label: "Inledning", badgeVariant: "secondary", bandColor: "rgba(59, 130, 246, 0.08)" },
  needs_discovery: {
    label: "Behovsanalys",
    badgeVariant: "outline",
    bandColor: "rgba(168, 85, 247, 0.08)",
  },
  working: { label: "Utredning", badgeVariant: "secondary", bandColor: "rgba(20, 184, 166, 0.08)" },
  escalation: {
    label: "Eskalation",
    badgeVariant: "destructive",
    bandColor: "rgba(239, 68, 68, 0.10)",
  },
  resolution: { label: "Lösning", badgeVariant: "success", bandColor: "rgba(34, 197, 94, 0.09)" },
  handover: {
    label: "Överlämning",
    badgeVariant: "warning",
    bandColor: "rgba(245, 158, 11, 0.09)",
  },
  closing: { label: "Avslut", badgeVariant: "default", bandColor: "rgba(100, 116, 139, 0.08)" },
};

export function getPhaseMeta(phase: string): {
  label: string;
  badgeVariant: BadgeVariant;
  bandColor: string;
} {
  return (
    PHASE_META[phase] ?? {
      label: phase.replace(/_/g, " "),
      badgeVariant: "outline",
      bandColor: "rgba(148, 163, 184, 0.06)",
    }
  );
}

const CONTROL_DIMENSION_LABELS: Record<string, string> = {
  structure: "1. Samtalsstruktur & agenda",
  needs_discovery: "2. Behovsanalys & frågeteknik",
  progression: "3. Framåtrörelse & beslut",
  listening: "4. Lyssnande & återkoppling",
  objection_handling: "5. Invändningshantering",
  ownership: "6. Ägarskap & nästa steg",
  closing: "7. Samtalsavslut",
};

export function getControlDimensionLabel(key: string): string {
  return CONTROL_DIMENSION_LABELS[key] ?? key.replace(/_/g, " ");
}

const COUNTERCHECK_LABELS: Record<string, string> = {
  simple_single_need_no_agenda_required: "Motkontroll: Enkelt ärende kräver ej agenda",
  id_verification_exempt: "Motkontroll: ID-verifiering undantagen från upprepning",
  talk_time_alone_not_penalized: "Motkontroll: Taltid ensam straffas ej",
  confirming_overlap_not_penalized: "Motkontroll: Bekräftande överlapp straffas ej",
  no_unsupported_promise_required: "Motkontroll: Direkt löst ärende kräver ej tidsram",
};

export function getCountercheckLabel(code: string): string {
  return COUNTERCHECK_LABELS[code] ?? code.replace(/_/g, " ");
}

export function getDecisionStatusMeta(status: string): {
  label: string;
  variant: BadgeVariant;
} {
  switch (status) {
    case "passed":
      return { label: "Godkänd", variant: "success" };
    case "failed":
      return { label: "Brist", variant: "destructive" };
    case "not_applicable":
      return { label: "Ej tillämpligt", variant: "outline" };
    case "not_evaluable":
      return { label: "Ej bedömbart", variant: "secondary" };
    default:
      return { label: status.replace(/_/g, " "), variant: "outline" };
  }
}

const RESOLUTION_STATUS_LABELS: Record<
  string,
  { label: string; variant: BadgeVariant }
> = {
  confirmed_resolved: { label: "Bekräftat löst", variant: "success" },
  agent_reported: { label: "Lösning meddelad av telefonist", variant: "secondary" },
  partially_resolved: { label: "Delvis löst", variant: "warning" },
  pending: { label: "Väntar på återkoppling", variant: "warning" },
  unresolved: { label: "Olöst", variant: "destructive" },
  not_evaluable: { label: "Ej bedömbart", variant: "outline" },
};

export function getResolutionStatusMeta(status: string): {
  label: string;
  variant: BadgeVariant;
} {
  return RESOLUTION_STATUS_LABELS[status] ?? {
    label: status.replace(/_/g, " "),
    variant: "outline",
  };
}

const CLOSURE_STATUS_LABELS: Record<
  string,
  { label: string; variant: BadgeVariant }
> = {
  passed: { label: "Godkänt avslut", variant: "success" },
  failed: { label: "Underkänt avslut", variant: "destructive" },
  not_applicable: { label: "Ej tillämpligt", variant: "outline" },
  not_evaluable: { label: "Ej bedömbart", variant: "outline" },
  evaluated: { label: "Utvärderat", variant: "secondary" },
  partial: { label: "Delvis utvärderat", variant: "warning" },
};

export function getClosureStatusMeta(status: string): {
  label: string;
  variant: BadgeVariant;
} {
  return CLOSURE_STATUS_LABELS[status] ?? {
    label: status.replace(/_/g, " "),
    variant: "outline",
  };
}

const ENDING_TYPE_LABELS: Record<string, string> = {
  normal: "Normalt samtalsavslut",
  recording_cut: "Inspelning avbruten före avslut",
  dropped_call: "Samtalet bröts",
  handover: "Vidarekoppling / överlämning",
  missing_ending: "Slutdel saknas i transkript",
};

export function getEndingTypeLabel(endingType: string): string {
  return ENDING_TYPE_LABELS[endingType] ?? endingType.replace(/_/g, " ");
}

const OBLIGATION_LABELS: Record<string, string> = {
  recording_disclosure: "Inspelningsupplysning",
  id_verification_account_change: "ID-verifiering vid konto-/adressändring",
  no_prohibited_guarantee: "Inga otillåtna garantier eller löften",
};

export function getObligationLabel(id: string, description?: string): string {
  return OBLIGATION_LABELS[id] ?? description ?? id.replace(/_/g, " ");
}

export function getApprovalBlockReasonLabel(reason: string): string {
  if (reason === "insufficient_coverage") {
    return "Täckningsgraden understiger minimikravet för slutbetyg";
  }
  if (reason === "no_evaluable_criteria") {
    return "Inga bedömbara QA-kriterier kunde utvärderas";
  }
  if (reason.startsWith("critical_failed:")) {
    const id = reason.slice("critical_failed:".length);
    return `Kritiskt krav brast: ${getObligationLabel(id)}`;
  }
  if (reason.startsWith("critical_not_evaluable:")) {
    const id = reason.slice("critical_not_evaluable:".length);
    return `Kritiskt krav kunde ej bedömas: ${getObligationLabel(id)}`;
  }
  return reason.replace(/_/g, " ");
}

const COACHING_RULE_LABELS: Record<string, string> = {
  pending_missing_timeframe: "Öppet ärende saknar tidsram för återkoppling",
  low_empathy: "Låg empatinivå i kundmötet",
  high_customer_effort: "Hög kundinsats / friktion i samtalet",
  high_talk_ratio: "Obalans i taltid — telefonist dominerar",
  missing_closing_confirmation: "Avstämning av nästa steg saknas i avslutet",
  unanswered_question: "Kundfråga lämnades obesvarad",
};

export function getCoachingRuleLabel(ruleId: string): string {
  return COACHING_RULE_LABELS[ruleId] ?? ruleId.replace(/_/g, " ");
}

const FOLLOW_UP_METRIC_LABELS: Record<string, string> = {
  pending_with_verified_timeframe: "Öppet ärende med verifierad tidsram",
  customer_clarity_score: "Tydlighet i besked till kund",
  closing_passed: "Godkänt samtalsavslut",
  empathy_score: "Empatipoäng i kundsvar",
};

export function getFollowUpMetricLabel(metric: string): string {
  return FOLLOW_UP_METRIC_LABELS[metric] ?? metric.replace(/_/g, " ");
}

const ROLE_LABELS: Record<string, string> = {
  agent: "Telefonist",
  customer: "Kund",
  unknown: "Okänd talare",
};

export function getRoleLabel(role: string): string {
  return ROLE_LABELS[role] ?? role;
}

const REVIEW_ACTION_LABELS: Record<string, string> = {
  accept: "Godkänd",
  modify: "Justerad",
  reject: "Avvisad",
};

export function getReviewActionLabel(action: string): string {
  return REVIEW_ACTION_LABELS[action] ?? action;
}

const PLAN_REVIEW_DECISION_LABELS: Record<string, { label: string; variant: BadgeVariant }> = {
  continue: { label: "Fortsätt plan", variant: "secondary" },
  modify: { label: "Justera plan", variant: "warning" },
  close: { label: "Avsluta plan", variant: "success" },
};

export function getPlanReviewDecisionMeta(decision: string): {
  label: string;
  variant: BadgeVariant;
} {
  return PLAN_REVIEW_DECISION_LABELS[decision] ?? {
    label: decision,
    variant: "outline",
  };
}

/** Generate a non-empty idempotency key for mutating backend requests. */
export function generateIdempotencyKey(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `idem-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

/** Convert `<input type="datetime-local">` or date string to ISO-8601 UTC string with `Z` offset. */
export function toIsoUtc(input: string): string | null {
  const trimmed = input.trim();
  if (!trimmed) return null;
  const parsed = new Date(trimmed);
  if (Number.isNaN(parsed.getTime())) return null;
  return parsed.toISOString();
}
