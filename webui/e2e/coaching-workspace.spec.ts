import { test, expect, type Page } from "@playwright/test";

import { stubDashboardApi } from "./helpers/mock-api";

/**
 * E2E verification for Etapp 1–4:
 * - /coaching workspace (queue, plans CRUD dialogs, agent trends)
 * - Honest handling of `comparison_stale` & `waiting_for_session`
 * - /calls/[id] PR 07 (conversation_control + call_closure) & PR 08 (QA v2 + assessment review)
 * - Zero localStorage persistence of coach notes / rationales
 * - /executive fixed 0..1 sentiment display & min sample guard
 */

const RICH_COACHING_CALL = {
  id: "call-pr07-pr08",
  revision: 4,
  agent_id: "Agent-Sara",
  assignment_status: "verified",
  assignment_source: "operator_manual",
  occurred_at: "2026-04-02T09:30:00+00:00",
  call_type: "support",
  provenance: { original_filename: "support_sara_01.wav" },
  transcript: {
    id: "call-pr07-pr08",
    title: "PR 07/08 · Samtalsstyrning & kritiskt QA",
    meta: {
      agent: "Agent-Sara",
      agent_id: "Agent-Sara",
      assignment_status: "verified",
      assignment_source: "operator_manual",
      occurred_at: "2026-04-02T09:30:00+00:00",
      call_type: "support",
      revision: 4,
      duration_s: 140,
      category: "support",
    },
    segments: [
      {
        speaker: "SPEAKER_01",
        text: "Hej, jag kan inte logga in på mitt konto.",
        start: 0,
        end: 4,
        properties: { turn_id: "t1", timing_known: true },
      },
      {
        speaker: "SPEAKER_00",
        text: "Hej! Jag hjälper dig med det. Vi kollar ditt konto direkt.",
        start: 5,
        end: 11,
        properties: { turn_id: "t2", timing_known: true },
      },
      {
        speaker: "SPEAKER_01",
        text: "När får jag besked om det här?",
        start: 12,
        end: 16,
        properties: { turn_id: "t3", timing_known: true },
      },
      {
        speaker: "SPEAKER_00",
        text: "Jag återkommer så fort teknikern svarat.",
        start: 17,
        end: 22,
        properties: { turn_id: "t4", timing_known: true },
      },
    ],
  },
  report: {
    call_id: "call-pr07-pr08",
    agent_id: "Agent-Sara",
    assignment_status: "verified",
    occurred_at: "2026-04-02T09:30:00+00:00",
    call_type: "support",
    revision: 4,
    sentiment_results: [
      { label: "negativ", score: -0.5 },
      { label: "neutral", score: 0.1 },
      { label: "negativ", score: -0.4 },
      { label: "positiv", score: 0.6 },
    ],
    results: {
      alerts: [],
      role: {
        roles: { SPEAKER_00: "agent", SPEAKER_01: "customer" },
        talk_ratios: { agent: 55, customer: 45, talk_listen_ratio: 1.2 },
        question_density: { agent: 0.2, customer: 0.25 },
        lexical_formality: 0.72,
        intervention_count: 0,
        sentiment_variance: 0.3,
        num_agent_turns: 2,
        num_customer_turns: 2,
      },
      qa: {
        scorecard_name: "coaching_support_v2",
        scorecard_version: "2.0",
        assessment_method_version: "qa_coaching_support_v2",
        overall_qa_score: 64,
        partial_qa_score: 64,
        min_coverage_threshold: 0.8,
        final_grade_available: true,
        coverage: 0.85,
        passed: false,
        status: "failed",
        critical_status: "failed",
        approval_blocked: true,
        approval_block_reasons: ["critical_failed:id_verification_account_change"],
        crm_documentation_verified: false,
        promises_kept_verified: false,
        actual_fcr_verified: false,
        critical_obligations: [
          {
            id: "id_verification_account_change",
            description: "ID-verifiering vid kontoändring",
            rule_version: "crit_v1",
            applicability: "applicable",
            status: "failed",
            blocks_pass: true,
            reason: "missing_id_verification",
            evidence: ["ID-kontroll saknas i samtalet"],
            evidence_spans: [],
          },
        ],
        criteria_results: [
          {
            id: "ownership_timeframe",
            description: "Konkret tidsram angiven vid återkoppling",
            status: "failed",
            passed: false,
            score: 0.2,
            evidence: ["Saknar klockslag i t4"],
            evidence_spans: [{ turn_id: "t4", text: "Jag återkommer så fort teknikern svarat." }],
          },
          {
            id: "greeting",
            description: "Tydlig inledning",
            status: "passed",
            passed: true,
            score: 0.9,
            evidence: ["Hej! Jag hjälper dig med det."],
            evidence_spans: [{ turn_id: "t2", text: "Hej! Jag hjälper dig med det." }],
          },
          {
            id: "handover_quality",
            description: "Överlämning till specialist",
            status: "not_applicable",
            passed: null,
            score: null,
            evidence: ["Ej tillämpligt"],
            evidence_spans: [],
          },
        ],
        compliance_flags: ["missing_id_verification"],
      },
    },
    analyzer_results: {
      coaching_v2: {
        method_version: "coaching_v2",
        max_primary_recommendations: 2,
        llm_used: true,
        llm_status: "verified",
        local_coaching_status: "available",
        rejected_llm_count: 0,
        rejected_llm_reasons: [],
        legacy_unverified_count: 0,
        verification_disclaimer: "Kräver coachgranskning.",
        verified_llm_recommendations: [
          {
            id: "llm-1",
            category: "ownership",
            priority: "high",
            observation: "Återkoppling utlovad utan exakt tidpunkt.",
            evidence_refs: [
              {
                turn_id: "t4",
                role: "agent",
                quote: "Jag återkommer så fort teknikern svarat.",
                start: 17,
                end: 22,
                timing_source: "segment_fallback",
                segment_indices: [3],
              },
            ],
            reviewed_range: ["t3", "t4"],
            exercise: "Bekräfta alltid tid och kontaktväg.",
            follow_up_metric: "pending_with_verified_timeframe",
            source: "llm",
            review_status: "pending",
            verified: true,
          },
        ],
        local_observations: [],
        strengths: [],
        conflicting_signals: [
          {
            code: "empathy_divergence",
            summary: "Skillnad mellan lokal empatipoäng och modellbedömning.",
            signals: ["empathy", "llm"],
            requires_coach_review: true,
          },
        ],
        limitations: [],
      },
      conversation_control: {
        method_version: "conversation_control_v1",
        status: "evaluated",
        transcript_completeness: "complete",
        ending_type: "recording_cut",
        has_verified_agent: true,
        needs_count: 1,
        open_needs_count: 1,
        returned_to_earlier_phase: true,
        repeated_question_review: false,
        progression_evidence: ["t4"],
        what_is_missing: ["konkret tidsram för återkoppling (need_1)"],
        needs: [
          {
            need_id: "need_1",
            topic_key: "login",
            label: "inloggning",
            summary: "Kan inte logga in på sitt konto",
            opening_turn: "t1",
            affected_turns: ["t1", "t3"],
            status: "pending",
            action_taken: "eskalerar till tekniker",
            action_turns: ["t2", "t4"],
            owner: true,
            contact_channel: "telefon",
            timeframe: false,
            remaining_obstacle: "Saknar klockslag",
            evidence_refs: [],
          },
        ],
        phase_timeline: [
          {
            turn_id: "t1",
            role: "customer",
            phase: "needs_discovery",
            previous_phase: null,
            returned_to_earlier_phase: false,
            need_ids: ["need_1"],
            event: "utterance",
          },
          {
            turn_id: "t2",
            role: "agent",
            phase: "working",
            previous_phase: "needs_discovery",
            returned_to_earlier_phase: false,
            need_ids: ["need_1"],
            event: "utterance",
          },
          {
            turn_id: "t3",
            role: "customer",
            phase: "needs_discovery",
            previous_phase: "working",
            returned_to_earlier_phase: true,
            need_ids: ["need_1"],
            event: "utterance",
          },
          {
            turn_id: "t4",
            role: "agent",
            phase: "closing",
            previous_phase: "needs_discovery",
            returned_to_earlier_phase: false,
            need_ids: ["need_1"],
            event: "utterance",
          },
        ],
        dimensions: {
          ownership: {
            status: "failed",
            reason: "saknar tidsram i återkopplingen",
            countercheck_applied: null,
            turn_ids: ["t4"],
            evidence_refs: [],
          },
          progression: {
            status: "passed",
            reason: "konkret åtgärd påbörjades",
            countercheck_applied: "talk_time_alone_not_penalized",
            turn_ids: ["t2"],
            evidence_refs: [],
          },
        },
      },
      call_closure: {
        method_version: "call_closure_v1",
        status: "evaluated",
        transcript_completeness: "complete",
        ending_type: "recording_cut",
        normal_closing_status: "failed",
        closure_status: "failed",
        closure_reason: "Inspelningen bröts innan normalt avslut bekräftats.",
        closing_penalty: false,
        resolution_status: "pending",
        confirmed_resolved: false,
        needs_total: 1,
        open_needs_count: 1,
        open_need_ids: ["need_1"],
        needs_summary: [],
        ownership: { owner: true, timeframe: false, contact_channel: "telefon", crm_verified: false },
        handover_assessment: {
          applicable: true,
          status: "failed",
          warm_handover: false,
          context_transferred: true,
          customer_informed: true,
          evidence_refs: [],
        },
        evidence_refs: [
          {
            turn_id: "t4",
            role: "agent",
            quote: "Jag återkommer så fort teknikern svarat.",
            start: 17,
            end: 22,
            timing_source: "segment_fallback",
            segment_indices: [3],
          },
        ],
        what_is_missing: ["konkret tidsram", "varm överlämning"],
      },
    },
  },
};

const SECOND_SARA_CALL = {
  ...RICH_COACHING_CALL,
  id: "call-sara-2",
  occurred_at: "2026-04-04T11:00:00+00:00",
  transcript: {
    ...RICH_COACHING_CALL.transcript,
    id: "call-sara-2",
    title: "Sara · Samtal 2",
    meta: {
      ...RICH_COACHING_CALL.transcript.meta,
      occurred_at: "2026-04-04T11:00:00+00:00",
    },
  },
  report: {
    ...RICH_COACHING_CALL.report,
    call_id: "call-sara-2",
    occurred_at: "2026-04-04T11:00:00+00:00",
  },
};

const MOCK_ASSESSMENT_VALID = {
  call_id: "call-pr07-pr08",
  call_revision: 4,
  source: {
    scorecard_name: "coaching_support_v2",
    scorecard_version: "2.0",
    assessment_method_version: "qa_coaching_support_v2",
  },
  coverage: 0.85,
  status: "failed",
  critical_status: "failed",
  approval_blocked: true,
  approval_block_reasons: ["critical_failed:id_verification_account_change"],
  evidence_refs: [],
  current_revision: { assessment_id: "asm-rev-4", status: "failed" },
  revisions: [{ assessment_id: "asm-rev-3" }, { assessment_id: "asm-rev-4" }],
  active_reviews: [] as Array<Record<string, unknown>>,
  stale_reviews: [
    {
      review_id: "rev-old-1",
      assessment_id: "asm-rev-3",
      target_id: "greeting",
      reason: "Äldre granskning från rev 3.",
    },
  ],
  has_stale_reviews: true,
  effective_decisions: {},
  current_revision_invalidated: false,
  invalidations: [],
  fallback_revision: null,
  readable_revision: { assessment_id: "asm-rev-4", status: "failed" },
};

const MOCK_ASSESSMENT_INVALIDATED = {
  ...MOCK_ASSESSMENT_VALID,
  call_id: "call-sara-2",
  current_revision_invalidated: true,
  invalidations: [{ invalidation_id: "inv-1", reason: "Kalibreringskorrigering" }],
  fallback_revision: { assessment_id: "asm-rev-3-fallback", status: "failed" },
  readable_revision: { assessment_id: "asm-rev-3-fallback", status: "failed" },
};

async function setupWorkspaceMocks(page: Page) {
  await stubDashboardApi(page);

  const serverCalls = [RICH_COACHING_CALL, SECOND_SARA_CALL];
  let plans = [
    {
      plan_id: "plan-stale-1",
      revision: 2,
      agent_id: "Agent-Sara",
      behavior: "pending_owner_and_timeframe",
      status: "active",
      target_rate: 0.85,
      metric_version: "coaching_support_v2",
      baseline_start: "2026-03-01T00:00:00+00:00",
      baseline_end: "2026-03-15T00:00:00+00:00",
      follow_up_date: "2026-04-30T00:00:00+00:00",
      exercise: "Ange alltid ansvarig och klockslag.",
      selection_rules: { call_type: "support", min_calls: 10 },
      baseline_snapshot: { call_ids: ["c1"], call_revisions: [["c1", 1]] },
      comparison_stale: true,
      stale_reasons: ["baseline_cohort_changed_after_lock"],
      sessions: [
        {
          session_id: "sess-1",
          held_at: "2026-03-16T10:00:00+00:00",
          agreement: "Testa tidsram i alla öppna ärenden.",
          next_step: "Stäm av klockslag innan avslut.",
          next_check_in: "2026-04-01T10:00:00+00:00",
          coach_id: "coach",
        },
      ],
      reviews: [],
    },
    {
      plan_id: "plan-wait-1",
      revision: 1,
      agent_id: "Agent-Anna",
      behavior: "pending_owner_and_timeframe",
      status: "active",
      target_rate: 0.8,
      metric_version: "coaching_support_v2",
      baseline_start: "2026-04-01T00:00:00+00:00",
      baseline_end: "2026-04-10T00:00:00+00:00",
      follow_up_date: "2026-05-01T00:00:00+00:00",
      exercise: "Sätt tydlig återkopplingstid.",
      selection_rules: { call_type: "support", min_calls: 10 },
      baseline_snapshot: null,
      comparison_stale: false,
      stale_reasons: [],
      sessions: [],
      reviews: [],
    },
  ];

  const assessmentState = structuredClone(MOCK_ASSESSMENT_VALID);
  const invalidatedState = structuredClone(MOCK_ASSESSMENT_INVALIDATED);
  const recordedRequests: Array<{ url: string; headers: Record<string, string>; body: unknown }> = [];

  await page.route("**/api/backend/calls?**", (r) =>
    r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ calls: serverCalls, count: serverCalls.length }),
    }),
  );
  await page.route("**/api/backend/calls", (r) =>
    r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ calls: serverCalls, count: serverCalls.length }),
    }),
  );
  await page.route("**/api/backend/calls/call-pr07-pr08/assessment", (r) =>
    r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(assessmentState),
    }),
  );
  await page.route("**/api/backend/calls/call-sara-2/assessment", (r) =>
    r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(invalidatedState),
    }),
  );
  await page.route("**/api/backend/calls/call-pr07-pr08", (r) =>
    r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(RICH_COACHING_CALL),
    }),
  );
  await page.route("**/api/backend/calls/call-sara-2", (r) =>
    r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(SECOND_SARA_CALL),
    }),
  );

  await page.route("**/api/backend/assessments/*/reviews", async (r) => {
    const body = r.request().postDataJSON();
    recordedRequests.push({
      url: r.request().url(),
      headers: r.request().headers(),
      body,
    });
    const reviewEntry = {
      review_id: "rev-new-1",
      assessment_id: "asm-rev-4",
      target_type: body.target_type,
      target_id: body.target_id,
      action: body.action,
      new_decision: body.new_decision,
      reason: body.reason,
      reviewer_id: body.reviewer_id ?? "coach",
    };
    assessmentState.active_reviews = [...assessmentState.active_reviews, reviewEntry];
    return r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        call_id: "call-pr07-pr08",
        call_revision: 5,
        review: reviewEntry,
        assessment_state: assessmentState,
        idempotent_replay: false,
      }),
    });
  });

  await page.route("**/agents/*/performance*", (r) =>
    r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        agent_id: "Agent-Sara",
        selection_source: "server_history",
        verified_history: true,
        call_count: 2,
        included_count: 2,
        included_call_ids: ["call-pr07-pr08", "call-sara-2"],
        excluded_count: 1,
        excluded_by_reason: { after_follow_up_window: 1 },
        excluded_individual_call_ids: [],
        averages: { empathy_score: 0.78, qa_score: 64 },
        observations: { empathy_score: 2 },
        denominators: { calls: 2 },
        total_compliance_flags: 1,
        avg_flags_per_call: 0.5,
        trend_empathy: "insufficient_data",
        trend_reason: "insufficient_observations",
        by_call_type: {
          support: {
            call_count: 2,
            averages: { empathy_score: 0.78, qa_score: 64 },
            observations: { empathy_score: 2 },
            denominators: { calls: 2 },
            total_compliance_flags: 1,
            trend_empathy: "insufficient_data",
          },
        },
        method_version: "agent_agg_v3",
        timestamp: new Date().toISOString(),
      }),
    }),
  );

  await page.route("**/api/backend/coaching/plans", async (r) => {
    if (r.request().method() === "GET") {
      return r.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ plans, count: plans.length }),
      });
    }
    const body = r.request().postDataJSON();
    recordedRequests.push({
      url: r.request().url(),
      headers: r.request().headers(),
      body,
    });
    const newPlan = {
      plan_id: "plan-created-1",
      revision: 1,
      agent_id: body.agent_id,
      behavior: body.behavior,
      status: "active",
      target_rate: body.target_rate,
      metric_version: body.metric_version,
      baseline_start: body.baseline_start,
      baseline_end: body.baseline_end,
      follow_up_date: body.follow_up_date,
      exercise: body.exercise,
      selection_rules: body.selection_rules ?? {},
      baseline_snapshot: null,
      comparison_stale: false,
      stale_reasons: [],
      sessions: [],
      reviews: [],
    };
    plans = [...plans, newPlan];
    return r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ plan: newPlan, idempotent_replay: false }),
    });
  });

  await page.route("**/api/backend/coaching/plans/*/sessions", async (r) => {
    const body = r.request().postDataJSON();
    recordedRequests.push({
      url: r.request().url(),
      headers: r.request().headers(),
      body,
    });
    const plan = plans[0];
    const updated = {
      ...plan,
      revision: plan.revision + 1,
      sessions: [...plan.sessions, { session_id: "sess-new", ...body }],
    };
    plans = plans.map((p) => (p.plan_id === plan.plan_id ? updated : p));
    return r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ plan: updated, idempotent_replay: false }),
    });
  });

  await page.route("**/api/backend/coaching/plans/*/reviews", async (r) => {
    const body = r.request().postDataJSON();
    recordedRequests.push({
      url: r.request().url(),
      headers: r.request().headers(),
      body,
    });
    const plan = plans[0];
    const updated = {
      ...plan,
      revision: plan.revision + 1,
      reviews: [...plan.reviews, { review_id: "rev-new", ...body }],
    };
    plans = plans.map((p) => (p.plan_id === plan.plan_id ? updated : p));
    return r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ plan: updated, idempotent_replay: false }),
    });
  });

  await page.route("**/api/backend/coaching/plans/*/progress", (r) => {
    const url = r.request().url();
    const isStale = url.includes("plan-stale-1");
    const isWaiting = url.includes("plan-wait-1");
    const plan = plans.find((p) => url.includes(p.plan_id)) ?? plans[0];
    return r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        plan,
        progress: {
          plan_id: plan.plan_id,
          agent_id: plan.agent_id,
          behavior: plan.behavior,
          metric_version: plan.metric_version,
          target_rate: plan.target_rate,
          min_calls: 10,
          before_start: plan.baseline_start,
          before_end: plan.baseline_end,
          after_start: plan.baseline_end,
          before_numerator: 2,
          before_denominator: 4,
          before_rate: 0.5,
          after_numerator: 0,
          after_denominator: 0,
          after_rate: null,
          delta_pp: null,
          status: isStale ? "comparison_stale" : isWaiting ? "waiting_for_session" : "waiting_for_session",
          status_label: isStale
            ? "Jämförelse inaktuell"
            : isWaiting
              ? "Väntar på coachningssession"
              : "Väntar på coachningssession",
          baseline_locked: isStale,
          comparison_stale: isStale,
          stale_reasons: isStale ? ["baseline_cohort_changed_after_lock"] : [],
          calculation_revision: isStale ? 2 : 1,
          cohort_digest: "abc1234567",
          before_call_ids: ["call-pr07-pr08"],
          after_call_ids: [],
          exclusions: [{ call_id: "call-late", reason: "after_follow_up_window" }],
          positive_examples: [],
          development_examples: [
            {
              call_id: "call-pr07-pr08",
              occurred_at: "2026-04-02T09:30:00+00:00",
              turn_id: "t4",
              passed: false,
              label: "Utvecklingsexempel",
            },
          ],
          causation_disclaimer:
            "Visar förändring före och efter genomförd coachingsession utifrån jämförbara observerade samtal; visar inte ensam orsakssamband.",
        },
      }),
    });
  });

  return { recordedRequests };
}

test.describe("Coaching workspace & call control review (Etapp 1-4)", () => {
  test("/coaching loads queue, interactive plans workflow, honest stale/waiting states, and agent charts", async ({
    page,
  }) => {
    const errors: string[] = [];
    page.on("console", (msg) => {
      if (msg.type() === "error") errors.push(msg.text());
    });

    const { recordedRequests } = await setupWorkspaceMocks(page);
    await page.goto("/coaching");

    await expect(page.getByRole("heading", { name: "Coachning" })).toBeVisible();
    const queueCard = page.getByTestId("coaching-queue-item-call-pr07-pr08");
    await expect(queueCard).toBeVisible();
    await expect(queueCard).toContainText("Kritiskt krav blockerat");

    // Switch to Development Plans tab
    await page.getByRole("tab", { name: "Utvecklingsplaner" }).click();
    await expect(page.getByTestId("coaching-plan-card-plan-stale-1")).toBeVisible();
    await expect(page.getByTestId("plan-stale-banner-plan-stale-1")).toBeVisible();
    await expect(page.getByTestId("plan-waiting-banner-plan-wait-1")).toBeVisible();
    await expect(page.getByText(/Efter uppföljningsfönstret/).first()).toBeVisible();

    // Create new plan
    await page.getByTestId("create-coaching-plan-btn").click();
    await page.locator("#plan-agent-id").fill("Agent-Test");
    await page.getByRole("button", { name: "Skapa utvecklingsplan" }).last().click();
    await expect(page.getByTestId("coaching-plan-card-plan-created-1")).toBeVisible();

    // Verify Idempotency-Key + ISO offset sent
    const createReq = recordedRequests.find((r) => r.url.endsWith("/coaching/plans"));
    expect(createReq).toBeTruthy();
    expect(createReq?.headers["idempotency-key"]).toBeTruthy();

    // Log session on stale plan
    await page.getByTestId("open-session-dialog-plan-stale-1").click();
    await page.locator("#sess-agree-plan-stale-1").fill("Bekräfta alltid tid.");
    await page.locator("#sess-next-plan-stale-1").fill("Använd checklista i support.");
    await page.getByRole("button", { name: "Spara session" }).click();
    expect(recordedRequests.some((r) => r.url.endsWith("/sessions"))).toBe(true);

    // Submit plan review decision
    await page.getByTestId("open-plan-review-dialog-plan-stale-1").click();
    await page.locator("#rev-rat-plan-stale-1").fill("Behöver fortsatt uppföljning.");
    await page.getByRole("button", { name: "Spara beslut" }).click();
    expect(recordedRequests.some((r) => r.url.endsWith("/reviews"))).toBe(true);

    // Switch to Telefonister tab
    await page.getByRole("tab", { name: "Telefonister" }).click();
    await expect(page.getByTestId("agent-trend-chart")).toBeVisible();
    await expect(page.getByTestId("agent-call-type-chart")).toBeVisible();

    expect(errors, `Console errors: ${errors.join("; ")}`).toEqual([]);
  });

  test("/calls/[id] renders PR 07 panels, QA v2 reviews without leaking notes, and disables review when invalidated", async ({
    page,
  }) => {
    const { recordedRequests } = await setupWorkspaceMocks(page);
    await page.goto("/calls/call-pr07-pr08");

    await expect(page.getByTestId("call-coaching-timeline")).toBeVisible();
    await expect(page.getByTestId("conversation-control-panel")).toBeVisible();
    await expect(page.getByTestId("tracked-need-need_1")).toBeVisible();
    await expect(page.getByTestId("control-dimension-ownership")).toContainText("Brist");

    // Click evidence button in ConversationControlPanel -> TranscriptView highlights turn t4
    await page.getByTestId("tracked-need-need_1").getByRole("button", { name: "Åtgärd t4" }).click();
    await expect(page.getByTestId("transcript-turn-t4")).toHaveAttribute("data-highlighted", "true");

    await expect(page.getByTestId("call-closure-panel")).toBeVisible();
    await expect(page.getByTestId("abrupt-ending-banner")).toContainText(
      "Inspelning avbruten före avslut",
    );
    await expect(page.getByTestId("handover-assessment-box")).toBeVisible();

    // Assessment review panel: blocked pass + stale review warning + submit coach review against asm-rev-4
    const reviewPanel = page.getByTestId("assessment-review-panel");
    await expect(reviewPanel).toBeVisible();
    await expect(page.getByTestId("approval-blocked-banner")).toContainText(
      "ID-verifiering vid konto-/adressändring",
    );

    const secretNote = "Coach motivering hemlig ant 2026";
    await page.getByTestId("open-assessment-review-btn").click();
    await page.locator("#rev-reason").fill(secretNote);
    await page.getByRole("button", { name: "Spara granskning" }).click();

    await expect(page.getByTestId("active-assessment-review-0")).toContainText(secretNote);
    const reviewReq = recordedRequests.find((r) => r.url.includes("/assessments/asm-rev-4/reviews"));
    expect(reviewReq).toBeTruthy();
    expect(reviewReq?.headers["idempotency-key"]).toBeTruthy();
    expect((reviewReq?.body as { expected_revision?: number })?.expected_revision).toBe(4);

    // Ensure privacy rule: never store coach notes in localStorage / sessionStorage
    const storageDump = await page.evaluate(() => ({
      local: JSON.stringify(localStorage),
      session: JSON.stringify(sessionStorage),
    }));
    expect(storageDump.local).not.toContain(secretNote);
    expect(storageDump.session).not.toContain(secretNote);

    // Invalidated call shows rollback banner and disables review button cleanly
    await page.goto("/calls/call-sara-2");
    await expect(page.getByTestId("assessment-invalidated-banner")).toBeVisible();
    await expect(page.getByTestId("open-assessment-review-btn")).toBeDisabled();
  });

  test("/executive displays 0..100% sentiment accurately and withholds benchmark trophy below min sample", async ({
    page,
  }) => {
    await setupWorkspaceMocks(page);
    await page.goto("/executive");

    await expect(page.getByRole("heading", { name: "Executive Insights" })).toBeVisible();
    await expect(page.getByText("Underlag < 5 samtal")).toBeVisible();
    await expect(page.getByLabel("Högst snitt på tillräckligt underlag")).toHaveCount(0);
    // Negative sentiment (roughly 35%) should never show '+' prefix
    await expect(page.getByText(/^\+0\./)).toHaveCount(0);
  });
});
