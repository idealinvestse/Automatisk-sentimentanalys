import { test, expect, type Page } from "@playwright/test";

import { stubDashboardApi } from "./helpers/mock-api";

/**
 * E2E verification for PR 06 · Verified Coaching View (`coaching_v2`, AUD-24).
 * Covers K14, K17, K11, two distinct calls, rapid page switches, legacy reports,
 * invalid evidence, LLM disabled, and offline handling in Swedish UI.
 */

const CALL_K14 = {
  id: "call-k14",
  revision: 3,
  agent_id: "Agent-Anna",
  assignment_status: "verified",
  assignment_source: "operator_manual",
  occurred_at: "2026-03-02T10:00:00+00:00",
  call_type: "billing",
  provenance: { original_filename: "k14_billing.wav" },
  transcript: {
    id: "call-k14",
    title: "K14 · Återkoppling utan klockslag",
    meta: {
      agent: "Agent-Anna",
      agent_id: "Agent-Anna",
      assignment_status: "verified",
      assignment_source: "operator_manual",
      occurred_at: "2026-03-02T10:00:00+00:00",
      call_type: "billing",
      revision: 3,
      duration_s: 95,
      category: "billing",
    },
    segments: [
      {
        speaker: "Kund",
        text: "När får jag besked om fakturan?",
        start: 0,
        end: 5,
        properties: { turn_id: "t1", timing_known: true },
      },
      {
        speaker: "Agent",
        text: "Jag återkommer.",
        start: 6,
        end: 10,
        properties: { turn_id: "t2", timing_known: true },
      },
      {
        speaker: "Kund",
        text: "Men när då?",
        start: 11,
        end: 14,
        properties: { turn_id: "t3", timing_known: true },
      },
    ],
  },
  report: {
    call_id: "call-k14",
    agent_id: "Agent-Anna",
    assignment_status: "verified",
    occurred_at: "2026-03-02T10:00:00+00:00",
    call_type: "billing",
    revision: 3,
    sentiment_results: [
      { label: "negativ", score: -0.4 },
      { label: "neutral", score: 0.1 },
      { label: "negativ", score: -0.3 },
    ],
    results: {
      qa: {
        overall_qa_score: 52,
        passed: false,
        resolution_status: "pending",
        resolution_owner: true,
        resolution_timeframe: false,
        risk_level: "medium",
        criteria_results: [],
        compliance_flags: [],
      },
      alerts: [],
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
        verification_disclaimer:
          "Verifierat citat bevisar textstöd i transkriptet, inte att modellens tolkning är riktig. Kräver coachgranskning.",
        verified_llm_recommendations: [
          {
            id: "llm-1",
            category: "ownership",
            priority: "high",
            observation: "Telefonisten tar ansvar utan konkret tidsram i k14.",
            evidence_refs: [
              {
                turn_id: "t2",
                role: "agent",
                quote: "Jag återkommer.",
                start: 6,
                end: 10,
                timing_source: "segment_fallback",
                segment_indices: [1],
              },
            ],
            reviewed_range: ["t1", "t3"],
            alternative: "Jag återkommer senast kl 15 i morgon.",
            potential_impact: "Minskar återanrop.",
            exercise: "Ange alltid klockslag vid utlovad återkoppling.",
            follow_up_metric: "pending_with_verified_timeframe",
            source: "llm",
            review_status: "pending",
            verified: true,
          },
          {
            id: "llm-2",
            category: "clarity",
            priority: "medium",
            observation: "Kortfattat svar skapar följdfråga om tid.",
            evidence_refs: [
              {
                turn_id: "t2",
                role: "agent",
                quote: "Jag återkommer.",
                start: 6,
                end: 10,
                timing_source: "segment_fallback",
                segment_indices: [1],
              },
            ],
            reviewed_range: [],
            exercise: "Kombinera besked med kontaktväg.",
            follow_up_metric: "customer_clarity_score",
            source: "llm",
            review_status: "accepted",
            verified: true,
          },
          {
            id: "llm-3",
            category: "closing",
            priority: "low",
            observation: "Tredje prioriterad punkt dold som standard.",
            evidence_refs: [
              {
                turn_id: "t2",
                role: "agent",
                quote: "Jag återkommer.",
                start: 6,
                end: 10,
                timing_source: "segment_fallback",
                segment_indices: [1],
              },
            ],
            reviewed_range: [],
            exercise: "Stäm av nästa steg innan avslut.",
            follow_up_metric: "closing_passed",
            source: "llm",
            review_status: "pending",
            verified: true,
          },
        ],
        local_observations: [
          {
            id: "rule-qa-pending-timeframe",
            rule_id: "pending_missing_timeframe",
            category: "ownership",
            priority: "high",
            observation: "Öppet ärende har ansvarig men saknar konkret tidsram i avslutet.",
            evidence_refs: [],
            source: "rule",
            review_status: "pending",
          },
        ],
        strengths: [
          {
            id: "strength-llm-1",
            description: "Telefonisten tar tydligt personligt ägarskap.",
            source: "llm",
            review_status: "pending",
            evidence_refs: [
              {
                turn_id: "t2",
                role: "agent",
                quote: "Jag återkommer.",
                start: 6,
                end: 10,
                timing_source: "segment_fallback",
                segment_indices: [1],
              },
            ],
          },
        ],
        conflicting_signals: [
          {
            code: "empathy_local_vs_llm_divergence",
            summary: "Stor skillnad mellan lokal empatisignal och modellbedömning.",
            signals: ["agent_performance.empathy_score", "llm.agent_assessment.empathy_score"],
            requires_coach_review: true,
          },
        ],
        limitations: [],
      },
    },
  },
};

const CALL_K17 = {
  id: "call-k17",
  revision: 2,
  agent_id: "Agent-Eva",
  assignment_status: "verified",
  assignment_source: "operator_manual",
  occurred_at: "2026-03-02T11:00:00+00:00",
  call_type: "support",
  provenance: { original_filename: "k17_support.wav" },
  transcript: {
    id: "call-k17",
    title: "K17 · Delvis verifierad rekommendation utan lokal coaching",
    meta: {
      agent: "Agent-Eva",
      agent_id: "Agent-Eva",
      assignment_status: "verified",
      assignment_source: "operator_manual",
      occurred_at: "2026-03-02T11:00:00+00:00",
      call_type: "support",
      revision: 2,
      duration_s: 60,
      category: "support",
    },
    segments: [
      {
        speaker: "Kund",
        text: "Vem hör av sig?",
        start: 0,
        end: 3,
        properties: { turn_id: "t1", timing_known: true },
      },
      {
        speaker: "Agent",
        text: "Jag ringer dig i morgon.",
        start: 4,
        end: 8,
        properties: { turn_id: "t2", timing_known: true },
      },
    ],
  },
  report: {
    call_id: "call-k17",
    agent_id: "Agent-Eva",
    assignment_status: "verified",
    occurred_at: "2026-03-02T11:00:00+00:00",
    call_type: "support",
    revision: 2,
    sentiment_results: [
      { label: "neutral", score: 0.0 },
      { label: "positiv", score: 0.5 },
    ],
    results: {
      qa: { overall_qa_score: 70, passed: true, risk_level: "low", criteria_results: [] },
      alerts: [],
      actionable_coaching: {
        status: "unavailable",
        reason: "requires_deep_path",
        analyzer: "actionable_coaching",
        message: "Kräver deep path (LLM).",
        value: null,
      },
    },
    analyzer_results: {
      actionable_coaching: {
        status: "unavailable",
        reason: "requires_deep_path",
        analyzer: "actionable_coaching",
        message: "Kräver deep path (LLM).",
        value: null,
      },
      coaching_v2: {
        method_version: "coaching_v2",
        max_primary_recommendations: 2,
        llm_used: true,
        llm_status: "verified",
        local_coaching_status: "unavailable",
        rejected_llm_count: 1,
        rejected_llm_reasons: ["wrong_speaker_role"],
        legacy_unverified_count: 0,
        verification_disclaimer:
          "Verifierat citat bevisar textstöd i transkriptet, inte att modellens tolkning är riktig. Kräver coachgranskning.",
        verified_llm_recommendations: [
          {
            id: "llm-1",
            category: "followup",
            priority: "medium",
            observation: "K17 tidsram saknar exakt klockslag.",
            evidence_refs: [
              {
                turn_id: "t2",
                role: "agent",
                quote: "Jag ringer dig i morgon.",
                start: 4,
                end: 8,
                timing_source: "segment_fallback",
                segment_indices: [1],
              },
            ],
            reviewed_range: [],
            exercise: "Lägg till exakt klockslag.",
            follow_up_metric: "pending_with_verified_timeframe",
            source: "llm",
            review_status: "pending",
            verified: true,
          },
        ],
        local_observations: [],
        strengths: [],
        conflicting_signals: [],
        limitations: [
          {
            code: "local_coaching_unavailable",
            message:
              "Lokal coaching-analys är otillgänglig eller hoppades över (ärlig degradering). Verifierade modellråd visas separat.",
            source: "rule",
          },
          {
            code: "rejected_llm_recommendations",
            message: "1 modellförslag avvisades av evidenskontrollen (wrong_speaker_role).",
            source: "llm",
          },
        ],
      },
    },
  },
};

const CALL_K11 = {
  id: "call-k11",
  revision: 1,
  agent_id: "Agent-Bo",
  assignment_status: "verified",
  occurred_at: "2026-03-02T12:00:00+00:00",
  call_type: "support",
  transcript: {
    id: "call-k11",
    title: "K11 · Avvisad ogiltig evidens",
    meta: {
      agent: "Agent-Bo",
      agent_id: "Agent-Bo",
      assignment_status: "verified",
      occurred_at: "2026-03-02T12:00:00+00:00",
      duration_s: 30,
      category: "support",
    },
    segments: [
      { speaker: "Kund", text: "Hej.", start: 0, end: 1, properties: { turn_id: "t1" } },
      { speaker: "Agent", text: "Vad gäller det?", start: 2, end: 4, properties: { turn_id: "t2" } },
    ],
  },
  report: {
    call_id: "call-k11",
    agent_id: "Agent-Bo",
    assignment_status: "verified",
    sentiment_results: [{ label: "neutral", score: 0.0 }],
    results: { qa: { overall_qa_score: null, passed: null, criteria_results: [] }, alerts: [] },
    analyzer_results: {
      coaching_v2: {
        method_version: "coaching_v2",
        max_primary_recommendations: 2,
        llm_used: true,
        llm_status: "no_verified_recs",
        local_coaching_status: "empty",
        rejected_llm_count: 2,
        rejected_llm_reasons: ["quote_not_found_in_turn", "schema_validation_failed"],
        legacy_unverified_count: 0,
        verification_disclaimer: "Kräver coachgranskning.",
        verified_llm_recommendations: [],
        local_observations: [],
        strengths: [],
        conflicting_signals: [],
        limitations: [
          {
            code: "rejected_llm_recommendations",
            message:
              "2 modellförslag avvisades av evidenskontrollen (quote_not_found_in_turn, schema_validation_failed).",
            source: "llm",
          },
        ],
      },
    },
  },
};

const CALL_LEGACY = {
  id: "call-legacy",
  revision: 1,
  agent_id: "Agent-Anna",
  assignment_status: "verified",
  occurred_at: "2026-02-01T09:00:00+00:00",
  call_type: "billing",
  transcript: {
    id: "call-legacy",
    title: "Äldre rapport före PR 04",
    meta: {
      agent: "Agent-Anna",
      agent_id: "Agent-Anna",
      assignment_status: "verified",
      occurred_at: "2026-02-01T09:00:00+00:00",
      duration_s: 120,
      category: "billing",
    },
    segments: [
      { speaker: "Agent", text: "Hej hur kan jag hjälpa till?", start: 0, end: 4 },
      { speaker: "Kund", text: "Jag har fått dubbel faktura.", start: 5, end: 10 },
    ],
  },
  report: {
    call_id: "call-legacy",
    sentiment_results: [{ label: "negativ", score: -0.5 }],
    results: {
      qa: { overall_qa_score: 65, passed: true, criteria_results: [] },
      alerts: [],
      actionable_coaching: {
        coaching_insights: [
          {
            rule_id: "low_empathy",
            priority: "medium",
            recommendation: "Lokal regelobservation från äldre rapport.",
          },
        ],
        top_recommendation: "Lokal regelobservation från äldre rapport.",
        insight_count: 1,
      },
      agent_assessment: {
        empathy_score: 0.6,
        specific_coaching_recommendations: [
          {
            recommendation: "Overifierat äldre LLM-förslag som inte får visas som verifierat.",
            priority: "high",
            legacy_unverified: true,
            verified: false,
          },
        ],
      },
    },
  },
};

const CALL_LLM_DISABLED = {
  id: "call-llm-off",
  revision: 1,
  agent_id: "Agent-Eva",
  assignment_status: "verified",
  occurred_at: "2026-03-03T09:00:00+00:00",
  call_type: "support",
  transcript: {
    id: "call-llm-off",
    title: "Samtal med avstängd LLM",
    meta: {
      agent: "Agent-Eva",
      agent_id: "Agent-Eva",
      assignment_status: "verified",
      occurred_at: "2026-03-03T09:00:00+00:00",
      duration_s: 80,
      category: "support",
    },
    segments: [
      { speaker: "Kund", text: "Fakturan är konstig.", start: 0, end: 3 },
      { speaker: "Agent", text: "Jag kontrollerar det direkt.", start: 4, end: 8 },
    ],
  },
  report: {
    call_id: "call-llm-off",
    sentiment_results: [{ label: "neutral", score: 0.0 }],
    results: {
      qa: { overall_qa_score: 75, passed: true, criteria_results: [] },
      alerts: [],
      coaching_v2: {
        method_version: "coaching_v2",
        max_primary_recommendations: 2,
        llm_used: false,
        llm_status: "disabled",
        local_coaching_status: "empty",
        rejected_llm_count: 0,
        rejected_llm_reasons: [],
        legacy_unverified_count: 0,
        verification_disclaimer: "Kräver coachgranskning.",
        verified_llm_recommendations: [],
        local_observations: [],
        strengths: [],
        conflicting_signals: [],
        limitations: [
          {
            code: "llm_disabled_or_not_used",
            message: "LLM-analys är avstängd eller blockerad; endast lokala observationer visas.",
            source: "system",
          },
        ],
      },
    },
  },
};

const SERVER_DOCS = [CALL_K14, CALL_K17, CALL_K11, CALL_LEGACY, CALL_LLM_DISABLED];

async function mockCoachingBackend(page: Page): Promise<void> {
  await stubDashboardApi(page);

  await page.route("**/api/backend/calls?**", (r) =>
    r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ calls: SERVER_DOCS, count: SERVER_DOCS.length }),
    }),
  );
  await page.route("**/api/backend/calls", (r) => {
    if (r.request().method() === "GET") {
      return r.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ calls: SERVER_DOCS, count: SERVER_DOCS.length }),
      });
    }
    return r.fulfill({ status: 200, contentType: "application/json", body: "{}" });
  });
  await page.route("**/api/backend/calls/**", (r) => {
    const url = r.request().url();
    const matched = SERVER_DOCS.find((doc) => url.endsWith(`/calls/${doc.id}`));
    if (matched) {
      return r.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify(matched),
      });
    }
    return r.fulfill({
      status: 404,
      contentType: "application/json",
      body: JSON.stringify({ detail: "Call not found", error_code: "not_found" }),
    });
  });

  await page.route("**/agents/*/performance*", (r) => {
    const url = r.request().url();
    const match = url.match(/\/agents\/([^/?]+)/);
    const agentId = match ? decodeURIComponent(match[1]) : "Agent-Anna";
    return r.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        agent_id: agentId,
        selection_source: "server_history",
        verified_history: true,
        customer_id: null,
        call_type: null,
        time_range: { from: null, to: null, interval: "half_open_utc" },
        call_count: 1,
        included_count: 1,
        included_call_ids: [],
        excluded_count: 0,
        excluded_by_reason: {},
        excluded_individual_call_ids: [],
        averages: { empathy_score: 0.72 },
        observations: { empathy_score: 1 },
        denominators: { calls: 1 },
        total_compliance_flags: 0,
        avg_flags_per_call: 0,
        trend_empathy: "insufficient_data",
        trend_reason: "insufficient_observations",
        by_call_type: {},
        method_version: "agent_agg_v3",
        cached: false,
        timestamp: new Date().toISOString(),
      }),
    });
  });
}

test.describe("PR 06 Verified Coaching View (coaching_v2)", () => {
  test("K14 renders max 2 primary recs first, strengths, conflicts, rules, and highlights turn t2 on click", async ({
    page,
  }) => {
    await mockCoachingBackend(page);
    await page.goto("/calls/call-k14");

    await expect(page.getByRole("heading", { name: "Coaching-rekommendationer" })).toBeVisible();
    await expect(page.getByText("Telefonisten tar ansvar utan konkret tidsram i k14.")).toBeVisible();
    await expect(page.getByText("Kortfattat svar skapar följdfråga om tid.")).toBeVisible();
    // 3rd recommendation hidden until user expands
    await expect(page.getByText("Tredje prioriterad punkt dold som standard.")).not.toBeVisible();
    await expect(page.getByRole("button", { name: /Visa fler träningspunkter \(\+1\)/ })).toBeVisible();

    await expect(page.getByTestId("coaching-strengths-section")).toContainText(
      "Telefonisten tar tydligt personligt ägarskap.",
    );
    await expect(page.getByTestId("coaching-conflicts-section")).toContainText(
      "Stor skillnad mellan lokal empatisignal",
    );
    await expect(page.getByTestId("coaching-local-section")).toContainText(
      "pending_missing_timeframe",
    );

    // Clicking evidence anchor highlights turn t2 inside call-k14
    await page.getByTestId("coaching-evidence-link-call-k14-t2").first().click();
    const turn2 = page.getByTestId("transcript-turn-t2");
    await expect(turn2).toHaveAttribute("data-call-id", "call-k14");
    await expect(turn2).toHaveAttribute("data-highlighted", "true");
    await expect(turn2).toContainText("Jag återkommer.");
  });

  test("K17 shows verified LLM rec even when actionable_coaching is unavailable, and never fabricates strength", async ({
    page,
  }) => {
    await mockCoachingBackend(page);
    await page.goto("/calls/call-k17");

    await expect(page.getByText("K17 tidsram saknar exakt klockslag.")).toBeVisible();
    await expect(page.getByTestId("coaching-limitations-section")).toContainText(
      "local_coaching_unavailable",
    );
    await expect(page.getByTestId("coaching-limitations-section")).toContainText(
      "rejected_llm_recommendations",
    );
    await expect(page.getByTestId("coaching-strengths-section")).toHaveCount(0);

    await page.getByTestId("coaching-evidence-link-call-k17-t2").click();
    const turn2 = page.getByTestId("transcript-turn-t2");
    await expect(turn2).toHaveAttribute("data-call-id", "call-k17");
    await expect(turn2).toHaveAttribute("data-highlighted", "true");
    await expect(turn2).toContainText("Jag ringer dig i morgon.");
  });

  test("clicking evidence links from /analysis and /agents opens the exact turn in the exact call across two calls and rapid switches", async ({
    page,
  }) => {
    await mockCoachingBackend(page);

    // From /agents -> click K17 anchor
    await page.goto("/agents");
    await expect(page.getByTestId("agent-coaching-focus-Agent-Eva")).toContainText(
      "K17 tidsram saknar exakt klockslag.",
    );
    await page.getByTestId("agent-coaching-link-call-k17-t2").click();
    await expect(page).toHaveURL(/\/calls\/call-k17\?turn=t2/);
    await expect(page.getByTestId("transcript-turn-t2")).toHaveAttribute("data-call-id", "call-k17");
    await expect(page.getByTestId("transcript-turn-t2")).toHaveAttribute("data-highlighted", "true");
    await expect(page.getByTestId("transcript-turn-t2")).toContainText("Jag ringer dig i morgon.");

    // Rapid switch to K14 via /analysis -> verify zero stale quotes/highlights
    await page.goto("/analysis");
    await expect(page.getByTestId("coaching-evidence-link-call-k14-t2").first()).toBeVisible();
    await page.getByTestId("coaching-evidence-link-call-k14-t2").first().click();
    await expect(page).toHaveURL(/\/calls\/call-k14\?turn=t2/);
    await expect(page.getByTestId("transcript-turn-t2")).toHaveAttribute("data-call-id", "call-k14");
    await expect(page.getByTestId("transcript-turn-t2")).toHaveAttribute("data-highlighted", "true");
    await expect(page.getByTestId("transcript-turn-t2")).toContainText("Jag återkommer.");
    await expect(page.getByText("K17 tidsram saknar exakt klockslag.")).not.toBeVisible();

    // Direct rapid transition back to K17 without highlight leak
    await page.goto("/calls/call-k17?turn=t1");
    await expect(page.getByTestId("transcript-turn-t1")).toHaveAttribute("data-highlighted", "true");
    await expect(page.getByTestId("transcript-turn-t2")).toHaveAttribute("data-highlighted", "false");
    await expect(page.getByText("Telefonisten tar ansvar utan konkret tidsram i k14.")).not.toBeVisible();
  });

  test("K11 invalid evidence, legacy unverified report, and disabled LLM never display fabricated coaching", async ({
    page,
  }) => {
    await mockCoachingBackend(page);

    // K11: invalid evidence rejected
    await page.goto("/calls/call-k11");
    await expect(page.getByTestId("coaching-no-verified")).toContainText(
      "Inga verifierade modellråd för detta samtal.",
    );
    await expect(page.getByTestId("coaching-limitations-section")).toContainText(
      "rejected_llm_recommendations",
    );
    await expect(page.getByTestId("coaching-strengths-section")).toHaveCount(0);

    // Legacy report before PR 04: unverified LLM recs never shown as verified, rule still shown
    await page.goto("/calls/call-legacy");
    await expect(page.getByTestId("coaching-no-verified")).toBeVisible();
    await expect(
      page.getByText("Overifierat äldre LLM-förslag som inte får visas som verifierat."),
    ).not.toBeVisible();
    await expect(page.getByTestId("coaching-limitations-section")).toContainText(
      "legacy_unverified_recommendations",
    );
    await expect(page.getByTestId("coaching-local-section")).toContainText(
      "Lokal regelobservation från äldre rapport.",
    );

    // LLM disabled: clear Swedish limitation, zero verified recs, zero invented strengths
    await page.goto("/calls/call-llm-off");
    await expect(page.getByTestId("coaching-no-verified")).toBeVisible();
    await expect(page.getByTestId("coaching-limitations-section")).toContainText(
      "LLM-analys är avstängd eller blockerad",
    );
    await expect(page.getByTestId("coaching-strengths-section")).toHaveCount(0);
  });

  test("offline backend renders Swedish fallback cleanly without runtime errors or invented coaching", async ({
    page,
  }) => {
    const pageErrors: string[] = [];
    page.on("pageerror", (err) => pageErrors.push(err.message));

    await page.route("**/ready", (r) => r.fulfill({ status: 404, body: "{}" }));
    await page.route("**/health", (r) => r.fulfill({ status: 503, body: '{"status":"offline"}' }));
    await page.route("**/api/backend/**", (r) =>
      r.fulfill({ status: 503, contentType: "application/json", body: '{"detail":"offline"}' }),
    );
    await page.route("**/analyze_pipeline*", (r) =>
      r.fulfill({ status: 503, contentType: "application/json", body: '{"detail":"offline"}' }),
    );

    await page.goto("/calls/call-offline");
    await expect(page.getByText("Kunde inte hämta samtalsdata")).toBeVisible({ timeout: 15000 });
    await expect(page.getByTestId("coaching-verified-section")).toHaveCount(0);
    expect(pageErrors).toEqual([]);
  });
});
