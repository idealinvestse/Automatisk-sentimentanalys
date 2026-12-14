"""Tests for PII redaction hardening (Luhn, expanded Swedish names, addresses)."""

import pytest

from src.llm.pii_redactor import (
    _ADDRESS_RE,
    _COMMON_SWEDISH_FIRST_NAMES,
    _is_valid_luhn,
    redact_pii,
    redact_segments,
)


class TestLuhnValidation:
    """Luhn checksum validation for credit cards."""

    def test_valid_luhn_visa(self):
        """Valid Visa test card passes Luhn."""
        assert _is_valid_luhn("4111111111111111") is True

    def test_valid_luhn_mastercard(self):
        """Valid Mastercard test card passes Luhn."""
        assert _is_valid_luhn("5555555555554444") is True

    def test_invalid_luhn_invoice_number(self):
        """13-digit invoice number without Luhn should fail (no false positive)."""
        assert _is_valid_luhn("1234567890123") is False

    def test_invalid_luhn_case_id(self):
        """16-digit case number without Luhn should fail."""
        assert _is_valid_luhn("9876543210987654") is False

    def test_luhn_with_spaces(self):
        """Luhn ignores spaces (cleaned before validation)."""
        digits = "4111 1111 1111 1111".replace(" ", "")
        assert _is_valid_luhn(digits) is True

    def test_luhn_empty_or_non_digit(self):
        """Non-digit input returns False."""
        assert _is_valid_luhn("") is False
        assert _is_valid_luhn("not-a-number") is False


class TestCreditCardRedaction:
    """Credit card redaction only on valid Luhn."""

    def test_redacts_valid_cc_only(self):
        """Should redact 4111111111111111 but not invoice numbers."""
        text = "Kort: 4111111111111111, faktura 1234567890123"
        redacted, events = redact_pii(text)
        assert "[REDACTED_CC]" in redacted
        assert "1234567890123" in redacted  # invoice not redacted
        cc_events = [e for e in events if e["type"] == "credit_card"]
        assert len(cc_events) == 1

    def test_no_false_positive_on_fakturanummer(self):
        """Fakturanummer with 13-16 digits must NOT trigger redaction."""
        text = "Fakturanummer 1234567890123456, kundnummer 9876543210987654"
        redacted, events = redact_pii(text)
        assert "[REDACTED_CC]" not in redacted
        assert "1234567890123456" in redacted
        cc_events = [e for e in events if e["type"] == "credit_card"]
        assert len(cc_events) == 0


class TestSwedishNameExpansion:
    """Expanded name list (SCB top ~50) with title heuristic."""

    @pytest.mark.parametrize("name", ["Anna", "Erik", "Lars", "Karl", "Maria", "Anders"])
    def test_common_swedish_names_in_set(self, name):
        """Top Swedish first names are present in the heuristic set."""
        assert name.lower() in _COMMON_SWEDISH_FIRST_NAMES

    def test_title_prefix_triggers_name_redaction(self):
        """'Herr Anna' or 'Dr Erik' triggers name heuristic."""
        text = "Tala med herr Erik om ärendet."
        redacted, events = redact_pii(text)
        name_events = [e for e in events if e["type"] == "name"]
        assert len(name_events) >= 1
        assert "[REDACTED_NAME]" in redacted


class TestSwedishAddressExpansion:
    """Swedish street suffix expansion (gatan, vägen, torget, etc.)."""

    @pytest.mark.parametrize(
        "address",
        [
            "Storgatan 5",
            "Drottningvägen 12",
            "Brunkebergstorg 3",
            "Kungsgatan 42",
            "Vasaplatsen 8",
        ],
    )
    def test_swedish_street_addresses_match(self, address):
        """Swedish addresses with expanded suffixes are matched."""
        # Extract the street part that _ADDRESS_RE should catch
        match = _ADDRESS_RE.search(address)
        assert match is not None, f"Address '{address}' should match _ADDRESS_RE"


class TestIdempotency:
    """Redaction is idempotent (running twice yields same result)."""

    def test_redact_twice_is_noop(self):
        """Redacting already-redacted text produces identical output."""
        original = "Ring 070-123 45 67 eller maila test@example.com"
        once, _ = redact_pii(original)
        twice, _ = redact_pii(once)
        assert once == twice
        assert "[REDACTED_PHONE]" in twice
        assert "[REDACTED_EMAIL]" in twice


class TestPersonnummer:
    """Personnummer (Swedish SSN) patterns with/without delimiter."""

    def test_personnummer_with_dash(self):
        """19850101-1234 matches."""
        text = "Personnummer: 19850101-1234"
        redacted, events = redact_pii(text)
        pnr_events = [e for e in events if e["type"] == "personnummer"]
        assert len(pnr_events) == 1
        assert "[REDACTED_PNR]" in redacted

    def test_personnummer_without_dash(self):
        """198501011234 matches."""
        text = "Personnummer 198501011234"
        redacted, events = redact_pii(text)
        pnr_events = [e for e in events if e["type"] == "personnummer"]
        assert len(pnr_events) == 1
        assert "[REDACTED_PNR]" in redacted


@pytest.fixture
def sample_segments():
    return [
        {"text": "Kund 4111111111111111 ringde, faktura 1234567890123"},
        {"text": "Storgatan 5, herr Erik"},
    ]


def test_redact_segments_with_profile(sample_segments, monkeypatch):
    """redact_segments honors profile llm.anonymize_before_llm flag."""
    # Patch resolve_profile in src.profiles (where it's defined) — redact_segments imports it lazily
    import src.profiles as prof_mod

    def fake_resolve(*args, **kwargs):
        return None, {"llm": {"anonymize_before_llm": True}}

    monkeypatch.setattr(prof_mod, "resolve_profile", fake_resolve)
    redacted, log = redact_segments(sample_segments, profile_name="callcenter", return_log=True)
    assert log.total_redacted > 0
    assert any("4111111111111111" not in seg["text"] for seg in redacted)


def test_redact_segments_skips_without_anonymize_flag(sample_segments, monkeypatch):
    import src.profiles as prof_mod

    monkeypatch.setattr(
        prof_mod,
        "resolve_profile",
        lambda *args, **kwargs: (None, {"llm": {"anonymize_before_llm": False}}),
    )
    redacted, log = redact_segments(sample_segments, profile_name="sales", return_log=True)
    assert log.total_redacted == 0
    assert log.applied_to_local is False
    assert "4111111111111111" in redacted[0]["text"]


def test_redact_segments_force_ignores_profile_flag(sample_segments, monkeypatch):
    import src.profiles as prof_mod

    monkeypatch.setattr(
        prof_mod,
        "resolve_profile",
        lambda *args, **kwargs: (None, {"llm": {"anonymize_before_llm": False}}),
    )
    redacted, log = redact_segments(
        sample_segments, profile_name="sales", return_log=True, force=True
    )
    assert log.total_redacted > 0
    assert "4111111111111111" not in redacted[0]["text"]


def test_complaint_and_support_profiles_anonymize_by_default() -> None:
    from src.profiles import PROFILE_SPECS

    for name in ("complaint", "support", "callcenter"):
        assert PROFILE_SPECS[name]["llm"]["anonymize_before_llm"] is True


class TestPiiHardeningP0:
    """P0 regression tests: no raw PII in words, properties, logs, API, or LLM payloads."""

    def test_canary_removed_from_words_properties_logs_and_events(self, caplog) -> None:
        import logging
        from unittest.mock import patch

        from src.core.models import Segment, Word
        from src.pipeline_steps import apply_early_pii_redaction

        canaries = ("canary@example.org", "19850101-1234", "Storgatan 5")
        seg = Segment(
            start=0.0,
            end=4.0,
            text="Maila canary@example.org om 19850101-1234 på Storgatan 5",
            speaker="Kund",
            words=[
                Word(0.0, 0.5, "Maila", 0.9),
                Word(0.5, 1.2, "canary@example.org", 0.95),
                Word(1.2, 1.5, "om", 0.9),
                Word(1.5, 2.3, "19850101-1234", 0.92),
                Word(2.3, 2.6, "på", 0.9),
                Word(2.6, 3.2, "Storgatan", 0.88),
                Word(3.2, 3.8, "5", 0.91),
            ],
            properties={
                "note": "canary@example.org",
                "nested": {"addr": "Storgatan 5", "pnr": "19850101-1234"},
                "count": 3,
            },
        )

        with (
            caplog.at_level(logging.DEBUG),
            patch("transformers.pipeline", return_value=None),
        ):
            redacted_segs, pii_log = apply_early_pii_redaction([seg], profile_name="callcenter")

        assert pii_log is not None
        assert pii_log.total_redacted >= 3
        seg_dict = redacted_segs[0].to_dict()
        log_dump = pii_log.model_dump()
        serialized = f"{seg_dict!r}\n{log_dump!r}\n{caplog.text}"

        for canary in canaries:
            assert canary not in seg_dict["text"]
            assert canary not in str(seg_dict.get("words", []))
            assert canary not in str(seg_dict.get("properties", {}))
            assert canary not in str(log_dump)
            assert canary not in serialized

        assert "Storgatan" not in str(seg_dict.get("words", []))
        assert seg_dict["properties"]["count"] == 3

    def test_split_words_within_segment_masked_preserving_timestamps(self) -> None:
        from unittest.mock import patch

        from src.core.models import Segment, Word

        seg = Segment(
            start=0.0,
            end=3.0,
            text="Storgatan 5 och 19850101 1234 samt canary @example.org",
            words=[
                Word(0.0, 0.5, "Storgatan", 0.91),
                Word(0.5, 0.8, "5", 0.87),
                Word(0.8, 1.0, "och", 0.99),
                Word(1.0, 1.5, "19850101", 0.93),
                Word(1.5, 1.8, "1234", 0.94),
                Word(1.8, 2.0, "samt", 0.98),
                Word(2.0, 2.4, "canary", 0.89),
                Word(2.4, 3.0, "@example.org", 0.92),
            ],
        )
        with patch("transformers.pipeline", return_value=None):
            redacted, log = redact_segments(
                [seg.to_dict()], profile_name="callcenter", return_log=True
            )

        assert log.total_redacted >= 3
        words = redacted[0]["words"]
        assert len(words) == 8
        assert words[0]["start"] == 0.0 and words[0]["end"] == 0.5 and words[0]["prob"] == 0.91
        assert words[7]["start"] == 2.4 and words[7]["end"] == 3.0 and words[7]["prob"] == 0.92
        joined_words = " ".join(w["word"] for w in words)
        for forbidden in ("Storgatan", "19850101", "1234", "canary", "@example.org"):
            assert forbidden not in redacted[0]["text"]
            assert forbidden not in joined_words

    def test_cross_segment_split_pii_redacted(self) -> None:
        from unittest.mock import patch

        turns = [
            {
                "start": 0.0,
                "end": 1.0,
                "text": "Personnummer 19850101",
                "speaker": "Kund",
                "words": [
                    {"start": 0.0, "end": 0.5, "word": "Personnummer", "prob": 0.9},
                    {"start": 0.5, "end": 1.0, "word": "19850101", "prob": 0.9},
                ],
            },
            {
                "start": 1.0,
                "end": 2.0,
                "text": "1234 på Adress Storgatan",
                "speaker": "Kund",
                "words": [
                    {"start": 1.0, "end": 1.3, "word": "1234", "prob": 0.9},
                    {"start": 1.3, "end": 1.5, "word": "på", "prob": 0.9},
                    {"start": 1.5, "end": 1.7, "word": "Adress", "prob": 0.9},
                    {"start": 1.7, "end": 2.0, "word": "Storgatan", "prob": 0.9},
                ],
            },
            {
                "start": 2.0,
                "end": 3.0,
                "text": "5. Maila canary",
                "speaker": "Kund",
                "words": [
                    {"start": 2.0, "end": 2.2, "word": "5.", "prob": 0.9},
                    {"start": 2.2, "end": 2.6, "word": "Maila", "prob": 0.9},
                    {"start": 2.6, "end": 3.0, "word": "canary", "prob": 0.9},
                ],
            },
            {
                "start": 3.0,
                "end": 4.0,
                "text": "@example.org",
                "speaker": "Kund",
                "words": [{"start": 3.0, "end": 4.0, "word": "@example.org", "prob": 0.9}],
            },
        ]
        with patch("transformers.pipeline", return_value=None):
            redacted, log = redact_segments(turns, profile_name="callcenter", return_log=True)

        full_text = " ".join(r["text"] for r in redacted)
        full_words = " ".join(w["word"] for r in redacted for w in r.get("words", []))
        for forbidden in ("19850101", "1234", "Storgatan", "canary", "@example.org"):
            assert forbidden not in full_text
            assert forbidden not in full_words
            assert forbidden not in str(log.model_dump())

    def test_cross_segment_split_at_any_character_masked(self) -> None:
        """AUD-03: PII split at an arbitrary character must not survive."""
        from unittest.mock import patch

        for value, token in [
            ("demo@example.org", "[REDACTED_EMAIL]"),
            ("19850101-1234", "[REDACTED_PNR]"),
        ]:
            for split in range(1, len(value)):
                turns = [
                    {"start": 0.0, "end": 1.0, "text": value[:split], "speaker": "Kund"},
                    {"start": 1.0, "end": 2.0, "text": value[split:], "speaker": "Kund"},
                ]
                with patch("transformers.pipeline", return_value=None):
                    redacted, _log = redact_segments(
                        turns, profile_name="callcenter", return_log=True
                    )
                joined = "".join(str(r["text"]) for r in redacted)
                assert value not in joined, f"split={split} value={value}"
                assert token in joined, f"split={split} value={value} joined={joined!r}"
                # Neither fragment may reassemble the value across the boundary.
                assert value not in joined.replace(token, "")

    def test_pipeline_partial_and_api_and_llm_requests_omit_canary(self, tmp_path) -> None:
        from unittest.mock import patch

        from fastapi.testclient import TestClient

        from src.api.app import create_app
        from src.api.settings import get_api_settings
        from src.pipeline import CallAnalysisPipeline

        canary = "canary@example.org"
        segs = [
            {
                "start": 0.0,
                "end": 1.0,
                "speaker": "Handläggare",
                "text": "Välkommen!",
                "words": [{"start": 0.0, "end": 1.0, "word": "Välkommen!", "prob": 0.9}],
            },
            {
                "start": 1.0,
                "end": 2.0,
                "speaker": "Kund",
                "text": f"Min e-post är {canary}",
                "words": [
                    {"start": 1.0, "end": 1.2, "word": "Min", "prob": 0.9},
                    {"start": 1.2, "end": 1.4, "word": "e-post", "prob": 0.9},
                    {"start": 1.4, "end": 1.5, "word": "är", "prob": 0.9},
                    {"start": 1.5, "end": 2.0, "word": canary, "prob": 0.95},
                ],
                "properties": {"raw": canary},
            },
        ]

        captured_llm_payloads: list[str] = []

        class _CapturingClient:
            def structured_chat(self, *, messages, **kwargs):
                captured_llm_payloads.append(str(messages))
                return {
                    "verdicts": [
                        {
                            "segment_index": 0,
                            "judge_label": "neutral",
                            "judge_confidence": 0.8,
                            "reasoning": "ok",
                        }
                    ]
                }, {"cost_usd": 0.0}

        def _fake_sent(ctx):
            return [{"label": "neutral", "score": 0.4} for _ in ctx.segments]

        pipe = CallAnalysisPipeline(
            profile="callcenter",
            use_mistral_llm=True,
            provider="openrouter",
            llm_api_key="test-key",
        )
        with (
            patch("transformers.pipeline", return_value=None),
            patch("src.analysis.sentiment.SentimentAnalyzer.analyze", side_effect=_fake_sent),
            patch(
                "src.llm.openrouter_client.OpenRouterClient",
                return_value=_CapturingClient(),
            ),
            patch(
                "src.pipeline_steps._resolve_mistral_compat_client",
                return_value=(_CapturingClient(), "test-model"),
            ),
        ):
            report = pipe.analyze_segments(segs)
            partial = pipe.analyze_segments_partial(segs, selected_analyzers=["sentiment", "role"])

        assert canary not in str(report.to_dict())
        assert canary not in str(partial.to_dict())
        assert canary not in str(partial.results.get("partial_segments", ""))
        assert canary not in "\n".join(captured_llm_payloads)

        # Verify API /analyze_pipeline response hides canary
        client = TestClient(create_app())
        get_api_settings.cache_clear()
        with (
            patch("transformers.pipeline", return_value=None),
            patch("src.analysis.sentiment.SentimentAnalyzer.analyze", side_effect=_fake_sent),
            patch("src.api.routers.pipeline.persist_call_artifact", return_value={"id": "c1"}),
        ):
            resp = client.post(
                "/analyze_pipeline",
                json={"segments": segs, "profile": "callcenter"},
            )
        assert resp.status_code == 200
        assert canary not in resp.text

    def test_redaction_failure_blocks_all_llm_calls(self) -> None:
        from unittest.mock import patch

        from src.pipeline import CallAnalysisPipeline

        called: list[str] = []

        class _SpyClient:
            def structured_chat(self, **kwargs):
                called.append(kwargs.get("task_name", "unknown"))
                return {}, {}

            def chat_completion(self, **kwargs):
                called.append("chat_completion")
                return "{}", {}

        def _fake_sent(ctx):
            return [{"label": "neutral", "score": 0.3} for _ in ctx.segments]

        segs = [
            {
                "start": float(i),
                "end": float(i + 1),
                "speaker": "Kund",
                "text": f"Tur {i} canary@example.org",
            }
            for i in range(6)
        ]

        pipe = CallAnalysisPipeline(
            profile="callcenter",
            use_mistral_llm=True,
            deep_analysis=True,
            provider="openrouter",
            llm_api_key="test-key",
        )
        with (
            patch(
                "src.llm.pii_redactor.redact_segments", side_effect=RuntimeError("redact failed")
            ),
            patch("src.analysis.sentiment.SentimentAnalyzer.analyze", side_effect=_fake_sent),
            patch("src.llm.openrouter_client.OpenRouterClient", return_value=_SpyClient()),
            patch(
                "src.pipeline_steps._resolve_mistral_compat_client",
                return_value=(_SpyClient(), "test-model"),
            ),
        ):
            report = pipe.analyze_segments(segs)

        assert called == []
        assert report.results.get("pii_redaction", {}).get("error") == "redact failed"

    def test_legacy_pii_redaction_event_deserializes_and_omits_original(self) -> None:
        from src.llm.schemas import PiiRedactionEvent

        ev = PiiRedactionEvent.model_validate(
            {
                "type": "email",
                "original": "legacy@example.org",
                "replacement": "[REDACTED_EMAIL]",
                "segment_index": 0,
                "char_start": 0,
                "char_end": 18,
            }
        )
        dumped = ev.model_dump()
        assert "original" not in dumped
        assert dumped["replacement"] == "[REDACTED_EMAIL]"

    def test_segment_metadata_roundtrip_preserves_zero_and_false_distinct_from_asr(self) -> None:
        from src.core.models import Segment

        raw = {
            "start": 0.0,
            "end": 2.0,
            "text": "Hej",
            "confidence": 0.91,
            "avg_confidence": 0.91,
            "speaker": "SPEAKER_0",
            "speaker_confidence": 0.0,
            "speaker_source": "heuristic",
            "speaker_reason": "equal_overlap",
            "overlap": False,
            "overlap_speakers": ["SPEAKER_0", "SPEAKER_1"],
            "role_confidence": 0.0,
            "role_source": "unknown",
        }
        seg = Segment.from_dict(raw)
        roundtripped = seg.to_dict()
        assert roundtripped["confidence"] == 0.91
        assert roundtripped["speaker_confidence"] == 0.0
        assert roundtripped["speaker_source"] == "heuristic"
        assert roundtripped["speaker_reason"] == "equal_overlap"
        assert roundtripped["overlap"] is False
        assert roundtripped["overlap_speakers"] == ["SPEAKER_0", "SPEAKER_1"]
        assert roundtripped["role_confidence"] == 0.0
        assert roundtripped["role_source"] == "unknown"
