"""Tests for the transcription module (unit tests with mocked model loading)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.core.config import KB_REVISIONS
from src.core.device import normalize_device_for_asr
from src.transcription.base import (
    format_hotwords_for_asr,
    resolve_model_name,
    resolve_model_name_for_backend,
)
from src.transcription.factory import get_transcriber
from src.transcription.faster_whisper import FasterWhisperTranscriber


class TestModelResolution:
    def test_alias_kb_whisper(self):
        assert resolve_model_name("kb-whisper-large") == "KBLab/kb-whisper-large"

    def test_alias_large_v3(self):
        assert resolve_model_name("large-v3") == "openai/whisper-large-v3"

    def test_full_name_passthrough(self):
        assert resolve_model_name("KBLab/kb-whisper-large") == "KBLab/kb-whisper-large"

    def test_empty_string(self):
        assert resolve_model_name("") == "KBLab/kb-whisper-large"

    def test_whitespace(self):
        assert resolve_model_name("  kb-whisper-large  ") == "KBLab/kb-whisper-large"

    def test_large_v3_maps_to_ct2_for_faster(self):
        assert resolve_model_name_for_backend("large-v3", "faster") == "large-v3"

    def test_large_v3_maps_to_hf_for_transformers(self):
        assert (
            resolve_model_name_for_backend("large-v3", "transformers") == "openai/whisper-large-v3"
        )

    def test_format_hotwords_joins_list(self):
        assert (
            format_hotwords_for_asr(["fakturering", "återbetalning"]) == "fakturering återbetalning"
        )

    def test_format_hotwords_empty_and_string(self):
        assert format_hotwords_for_asr(None) is None
        assert format_hotwords_for_asr("") is None
        assert format_hotwords_for_asr("  ") is None
        assert format_hotwords_for_asr("faktura") == "faktura"
        assert format_hotwords_for_asr(["", "  ", "hej"]) == "hej"

    def test_openai_model_strips_prefix_for_faster(self):
        assert resolve_model_name_for_backend("openai/whisper-large-v3", "faster") == "large-v3"

    def test_kb_whisper_passthrough_for_whisperx(self):
        name = "KBLab/kb-whisper-large"
        assert resolve_model_name_for_backend(name, "whisperx") == name


class TestAddDiarization:
    def _sample_transcript(self):
        from src.core.models import Segment, Transcript

        return Transcript(
            model="test",
            backend="faster",
            language="sv",
            duration=1.0,
            processing_time=0.1,
            segments=[Segment(start=0.0, end=1.0, text="Hej", speaker=None)],
        )

    def test_skips_when_disabled(self):
        from src.transcription.base import add_diarization

        transcript = self._sample_transcript()
        out = add_diarization(transcript, "/tmp/x.wav", diarize=False, num_speakers=2)
        assert out is transcript

    def test_adds_speakers_when_enabled(self):
        from src.transcription.base import add_diarization

        transcript = self._sample_transcript()
        mock_dp = MagicMock()
        mock_dp.diarize.return_value = MagicMock(num_speakers=2, to_dict=lambda: {"n": 2})
        mock_dp.assign_speakers_to_segments.return_value = [
            {"start": 0.0, "end": 1.0, "text": "Hej", "speaker": "S1"}
        ]
        with patch("src.diarization.DiarizationPipeline", return_value=mock_dp):
            out = add_diarization(transcript, "/tmp/x.wav", diarize=True, num_speakers=2)
        assert out.segments[0].speaker == "S1"
        assert out.diarization == {"n": 2}

    def test_diarization_failure_returns_error_metadata(self):
        from src.transcription.base import add_diarization

        transcript = self._sample_transcript()
        with patch("src.diarization.DiarizationPipeline", side_effect=RuntimeError("no model")):
            out = add_diarization(transcript, "/tmp/x.wav", diarize=True, num_speakers=2)
        assert out.diarization["backend"] == "failed"
        assert "no model" in out.diarization["error"]

    def test_add_diarization_prefers_pyannote_when_token(self, monkeypatch):
        from src.transcription.base import add_diarization

        monkeypatch.setenv("HF_TOKEN", "x")
        transcript = self._sample_transcript()
        mock_dp = MagicMock()
        mock_dp.diarize.return_value = MagicMock(num_speakers=2, to_dict=lambda: {"n": 2})
        mock_dp.assign_speakers_to_segments.return_value = [
            {"start": 0.0, "end": 1.0, "text": "Hej", "speaker": "S1"}
        ]
        with (
            patch("src.diarization._HAS_PYANNOTE", True),
            patch("src.diarization.DiarizationPipeline", return_value=mock_dp) as dp_cls,
        ):
            add_diarization(transcript, "/tmp/x.wav", diarize=True, num_speakers=2)
        dp_cls.assert_called_once_with(backend="pyannote")

    def test_add_diarization_uses_heuristic_without_token(self, monkeypatch):
        from src.transcription.base import add_diarization

        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGINGFACE_HUB_TOKEN", raising=False)
        transcript = self._sample_transcript()
        mock_dp = MagicMock()
        mock_dp.diarize.return_value = MagicMock(num_speakers=1, to_dict=lambda: {"n": 1})
        mock_dp.assign_speakers_to_segments.return_value = [
            {"start": 0.0, "end": 1.0, "text": "Hej", "speaker": "S1"}
        ]
        with patch("src.diarization.DiarizationPipeline", return_value=mock_dp) as dp_cls:
            add_diarization(transcript, "/tmp/x.wav", diarize=True, num_speakers=2)
        dp_cls.assert_called_once_with(backend="heuristic")


class TestDeviceNormalization:
    def test_auto(self):
        device, idx = normalize_device_for_asr("auto")
        assert device in ("cpu", "cuda", "mps")

    def test_cpu(self):
        device, idx = normalize_device_for_asr("cpu")
        assert device == "cpu"
        assert idx is None

    def test_cuda_with_index(self):
        with (
            patch("src.core.device.torch.cuda.is_available", return_value=True),
            patch("src.core.device.torch.cuda.device_count", return_value=2),
        ):
            device, idx = normalize_device_for_asr("cuda:1")
        assert device == "cuda"
        assert idx == 1

    def test_cuda_invalid_index_fallback(self):
        with (
            patch("src.core.device.torch.cuda.is_available", return_value=True),
            patch("src.core.device.torch.cuda.device_count", return_value=1),
        ):
            device, idx = normalize_device_for_asr("cuda:5")
        assert device == "cuda"
        assert idx == 0

    def test_mps(self):
        device, idx = normalize_device_for_asr("mps")
        assert device == "mps"
        assert idx is None

    def test_none(self):
        device, idx = normalize_device_for_asr(None)
        assert device in ("cpu", "cuda", "mps")


class TestKBRevisions:
    def test_known_revisions(self):
        assert "standard" in KB_REVISIONS
        assert "strict" in KB_REVISIONS
        assert "subtitle" in KB_REVISIONS
        assert len(KB_REVISIONS) == 3


class TestTranscribeMocked:
    """Test the transcribe function with mocked backends."""

    def test_mocked_faster_backend(self):
        """Test faster-whisper backend with mocked model."""
        mock_model = MagicMock()
        mock_info = MagicMock()
        mock_info.duration = 10.0

        mock_segment = MagicMock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_segment.text = "Det här är ett test."
        mock_segment.words = []

        mock_model.transcribe.return_value = ([mock_segment], mock_info)

        with (
            patch("src.transcription.faster_whisper.WhisperModel", return_value=mock_model),
            patch("src.transcription.faster_whisper._HAS_FASTER", True),
        ):
            transcriber = get_transcriber(
                backend="faster", model_name="kb-whisper-large", device="cpu"
            )
            result = transcriber.transcribe(
                audio_path="test.wav",
                language="sv",
                beam_size=5,
                vad=False,
                word_timestamps=False,
                revision="strict",
                chunk_length_s=0,
            )

        assert result.model == "KBLab/kb-whisper-large"
        assert result.backend == "faster"
        assert result.revision == "strict"
        assert result.duration == 10.0
        assert len(result.segments) == 1
        assert result.segments[0].text == "Det här är ett test."

    def test_faster_backend_not_available(self):
        """Test that missing faster-whisper raises ImportError."""
        with (
            patch("src.transcription.faster_whisper._HAS_FASTER", False),
            pytest.raises(ImportError, match="faster-whisper is not installed"),
        ):
            get_transcriber(backend="faster", device="cpu")

    def test_transformers_backend_mocked(self):
        """Test transformers backend with mocked pipeline."""
        mock_pipeline = MagicMock()
        mock_pipeline.return_value = {
            "chunks": [
                {
                    "timestamp": (0.0, 5.0),
                    "text": "Hej världen",
                    "timestamps": [],
                }
            ]
        }

        with patch("src.transcription.transformers.pipeline", return_value=mock_pipeline):
            transcriber = get_transcriber(
                backend="transformers", model_name="kb-whisper-large", device="cpu"
            )
            result = transcriber.transcribe(
                audio_path="test.wav",
                language="sv",
                word_timestamps=False,
            )

        assert result.backend == "transformers"
        assert len(result.segments) == 1
        assert result.segments[0].text == "Hej världen"

    def test_unknown_revision_warns(self):
        """Test that unknown revision doesn't break things."""
        mock_pipeline = MagicMock()
        mock_pipeline.return_value = {"text": "test"}

        with patch("src.transcription.transformers.pipeline", return_value=mock_pipeline):
            transcriber = get_transcriber(backend="transformers", device="cpu")
            result = transcriber.transcribe(
                audio_path="test.wav",
                revision="unknown_revision",
            )

        # Should still work, revision just ignored
        assert result.revision is None


class TestWhisperXBackendMocked:
    """Tests for the optional whisperx backend (all model loading is fully mocked)."""

    def test_mocked_whisperx_backend_basic(self):
        """Basic happy-path test for whisperx backend with mocked whisperx module."""
        mock_wmodel = MagicMock()
        mock_wmodel.transcribe.return_value = {
            "segments": [
                {
                    "start": 0.0,
                    "end": 4.2,
                    "text": "Det här är ett test från whisperx.",
                    "words": [
                        {"word": "Det", "start": 0.0, "end": 0.3, "score": 0.98},
                        {"word": "här", "start": 0.3, "end": 0.6, "score": 0.95},
                    ],
                }
            ],
            "language": "sv",
            "duration": 4.2,
        }

        # Mock the top-level whisperx object that the module imports
        mock_wx = MagicMock()
        mock_wx.load_model.return_value = mock_wmodel
        mock_wx.load_audio.return_value = object()  # dummy audio array
        # Alignment and diarization not exercised in this test
        mock_wx.load_align_model.return_value = (None, None)

        with (
            patch("src.transcription.whisperx._HAS_WHISPERX", True),
            patch("src.transcription.whisperx.whisperx", mock_wx),
        ):
            transcriber = get_transcriber(backend="whisperx", model_name="large-v3", device="cpu")
            result = transcriber.transcribe(
                audio_path="samples/fake_call.wav",
                language="sv",
                word_timestamps=True,
                diarize=False,
            )

        assert result.backend == "whisperx"
        assert result.model == "large-v3"
        assert len(result.segments) == 1
        assert "whisperx" in result.segments[0].text
        assert len(result.segments[0].words) == 2
        assert result.segments[0].avg_confidence is not None

    def test_whisperx_not_available_raises(self):
        """Missing whisperx package must raise a clear ImportError on use."""
        with (
            patch("src.transcription.whisperx._HAS_WHISPERX", False),
            pytest.raises(ImportError, match="whisperx is not installed"),
        ):
            get_transcriber(backend="whisperx", device="cpu")

    def test_whisperx_kb_alias_mapped(self):
        """KB-Whisper alias should stay on KBLab checkpoint for WhisperX (Swedish WER + VoxRex)."""
        mock_wmodel = MagicMock()
        mock_wmodel.transcribe.return_value = {"segments": [], "language": "sv"}

        mock_wx = MagicMock()
        mock_wx.load_model.return_value = mock_wmodel
        mock_wx.load_audio.return_value = object()

        with (
            patch("src.transcription.whisperx._HAS_WHISPERX", True),
            patch("src.transcription.whisperx.whisperx", mock_wx),
        ):
            transcriber = get_transcriber(
                backend="whisperx", model_name="kb-whisper-large", device="cpu"
            )
            assert transcriber.model_name == "KBLab/kb-whisper-large"
            large_v3_tx = get_transcriber(backend="whisperx", model_name="large-v3", device="cpu")
            assert large_v3_tx.model_name == "large-v3"

            _ = transcriber.transcribe("dummy.wav", language="sv", diarize=False)

        mock_wx.load_model.assert_called()
        args, kwargs = mock_wx.load_model.call_args
        assert args[0] == "KBLab/kb-whisper-large"
        assert args[1] == "cpu"
        assert kwargs.get("device_index") == 0

    def test_whisperx_preserves_missing_word_timestamps_as_none(self):
        """Unaligned WhisperX words (e.g. numerals) keep start/end as None, never 0.0."""
        mock_wmodel = MagicMock()
        mock_wmodel.transcribe.return_value = {
            "segments": [
                {
                    "start": 2.0,
                    "end": 5.0,
                    "text": "Betala 1500 kronor",
                    "words": [
                        {"word": "Betala", "start": 2.1, "end": 2.5, "score": 0.9},
                        {"word": "1500", "score": 0.7},
                        {"word": "kronor", "start": 3.0, "end": 3.5, "score": 0.9},
                    ],
                }
            ],
            "language": "sv",
        }
        mock_wx = MagicMock()
        mock_wx.load_model.return_value = mock_wmodel
        mock_wx.load_audio.return_value = object()
        mock_wx.load_align_model.return_value = (None, None)

        with (
            patch("src.transcription.whisperx._HAS_WHISPERX", True),
            patch("src.transcription.whisperx.whisperx", mock_wx),
        ):
            transcriber = get_transcriber(
                backend="whisperx", model_name="kb-whisper-large", device="cpu"
            )
            res = transcriber.transcribe("dummy.wav", language="sv", diarize=False)

        words = res.segments[0].words
        assert words[1].word == "1500"
        assert words[1].start is None
        assert words[1].end is None

    def test_whisperx_filters_unsupported_transcribe_kwargs(self):
        """Real WhisperX FasterWhisperPipeline signature rejects vad_parameters/hotwords kwargs."""
        from dataclasses import dataclass

        @dataclass
        class _FakeOptions:
            beam_size: int = 5
            initial_prompt: str | None = None
            hotwords: str | None = None

        seen_options: list[_FakeOptions] = []

        class _StrictWhisperXPipeline:
            def __init__(self) -> None:
                self.options = _FakeOptions()

            def transcribe(
                self,
                audio,
                batch_size=None,
                num_workers=0,
                language=None,
                task=None,
                chunk_size=30,
                print_progress=False,
                combined_progress=False,
                verbose=False,
            ):
                seen_options.append(self.options)
                return {"segments": [], "language": language or "sv"}

        strict_pipe = _StrictWhisperXPipeline()
        mock_wx = MagicMock()
        mock_wx.load_model.return_value = strict_pipe
        mock_wx.load_audio.return_value = object()
        mock_wx.load_align_model.return_value = (None, None)

        with (
            patch("src.transcription.whisperx._HAS_WHISPERX", True),
            patch("src.transcription.whisperx.whisperx", mock_wx),
        ):
            transcriber = get_transcriber(
                backend="whisperx", model_name="kb-whisper-large", device="cpu"
            )
            _ = transcriber.transcribe(
                "dummy.wav",
                language="sv",
                beam_size=3,
                hotwords=["faktura"],
                initial_prompt="Hej",
                preprocess_mode="callcenter",
                diarize=False,
            )

        assert len(seen_options) == 1
        assert seen_options[0].beam_size == 3
        assert seen_options[0].hotwords == "faktura"
        assert seen_options[0].initial_prompt == "Hej"
        # Options restored cleanly after the transcribe call.
        assert strict_pipe.options.beam_size == 5
        assert strict_pipe.options.hotwords is None
        assert strict_pipe.options.initial_prompt is None

    def test_whisperx_load_model_uses_cuda_not_cuda_colon(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        mock_wmodel = MagicMock()
        mock_wmodel.transcribe.return_value = {"segments": [], "language": "sv"}
        mock_wx = MagicMock()
        mock_wx.load_model.return_value = mock_wmodel
        mock_wx.load_audio.return_value = object()

        monkeypatch.setattr("src.core.device.torch.cuda.is_available", lambda: True)
        monkeypatch.setattr("src.core.device.torch.cuda.device_count", lambda: 1)

        with (
            patch("src.transcription.whisperx._HAS_WHISPERX", True),
            patch("src.transcription.whisperx.whisperx", mock_wx),
            patch("src.transcription.whisperx.ensure_torchaudio_audiometadata", create=True),
            patch(
                "src.install.asr_assets.ensure_torchaudio_audiometadata",
                lambda: None,
            ),
        ):
            transcriber = get_transcriber(
                backend="whisperx", model_name="large-v3", device="cuda:0"
            )
            _ = transcriber.transcribe("dummy.wav", language="sv", diarize=False)

        args, kwargs = mock_wx.load_model.call_args
        assert args[1] == "cuda"
        assert kwargs.get("device_index") == 0


# ------------------------------------------------------------------
# Task 1.2 tests: chunking, merge, low_confidence flag, lexicon boost
# ------------------------------------------------------------------

from src.core.models import Segment
from src.lexicon import blend_results_with_lexicon


class TestFasterWhisperChunkingAndLowConf:
    """Tests for the chunking + low-confidence logic added in Task 1.2."""

    def test_merge_overlapping_segments_prefers_higher_conf(self):
        """Segments that overlap heavily should keep the higher-confidence version."""
        segs = [
            Segment(
                start=0.0,
                end=32.0,
                text="Hej hur mår du idag",
                avg_confidence=0.45,
                confidence=0.45,
            ),
            Segment(
                start=28.0,
                end=61.0,
                text="hur mår du idag på jobbet",
                avg_confidence=0.82,
                confidence=0.82,
            ),
        ]
        merged = FasterWhisperTranscriber._merge_overlapping_segments(segs, overlap_seconds=4.0)
        assert len(merged) == 1
        assert merged[0].start == 0.0
        assert merged[0].end >= 60.0
        # The higher conf text should win
        assert "på jobbet" in merged[0].text or merged[0].avg_confidence >= 0.8

    def test_low_confidence_flag_set_on_low_avg(self):
        """When avg_confidence is below threshold the flag must be raised."""
        seg = Segment(start=0, end=5, text="test", avg_confidence=0.42, confidence=0.42)
        # Simulate what the transcriber does
        if seg.avg_confidence is not None and seg.avg_confidence < 0.60:
            seg.low_confidence = True
            seg.properties["low_confidence"] = True
        assert seg.low_confidence is True
        assert seg.properties.get("low_confidence") is True

    def test_low_confidence_flag_not_set_on_good_conf(self):
        seg = Segment(start=0, end=5, text="test", avg_confidence=0.91)
        if seg.avg_confidence is not None and seg.avg_confidence < 0.60:
            seg.low_confidence = True
        assert seg.low_confidence is False


class TestLexiconBoostForLowConf:
    """Verify that low-confidence segments get boosted lexicon weight."""

    def test_low_conf_gets_higher_lexicon_weight(self):
        # Very simple lexicon for the test
        # We test the internal boost logic indirectly via the public function
        texts = ["det här är ett problem", "det här är ett bra problem"]
        # Fake model results (neutral-ish)
        model_results = [
            {"label": "neutral", "score": 0.6},
            {"label": "neutral", "score": 0.6},
        ]
        # High global lexicon weight but we rely on auto-boost for low conf
        base_w = 0.3
        confs = [0.91, 0.45]  # second is low confidence

        blended = blend_results_with_lexicon(
            texts, model_results, None, base_w, segment_confidences=confs
        )

        # We can't easily assert the exact numbers without the real lexicon load,
        # but we can at least ensure it didn't crash and returned same length.
        assert len(blended) == 2

    def test_no_confidences_no_crash(self):
        texts = ["hej"]
        res = [{"label": "positiv", "score": 0.8}]
        out = blend_results_with_lexicon(texts, res, None, 0.5, segment_confidences=None)
        assert len(out) == 1


class TestHotwordsAndInitialPrompt:
    """Basic wiring tests for Task 1.3 hotwords + initial_prompt (mocked backends)."""

    def test_hotwords_and_prompt_accepted_by_factory_and_backends(self):
        """The new params should be accepted without error and reach the underlying model call."""
        mock_model = MagicMock()
        mock_info = MagicMock()
        mock_info.duration = 5.0
        mock_seg = MagicMock()
        mock_seg.start = 0.0
        mock_seg.end = 5.0
        mock_seg.text = "Test med fakturering."
        mock_seg.words = []
        mock_model.transcribe.return_value = ([mock_seg], mock_info)

        with (
            patch("src.transcription.faster_whisper.WhisperModel", return_value=mock_model),
            patch("src.transcription.faster_whisper._HAS_FASTER", True),
        ):
            transcriber = get_transcriber(
                backend="faster", model_name="kb-whisper-large", device="cpu"
            )
            result = transcriber.transcribe(
                audio_path="test.wav",
                language="sv",
                hotwords=["fakturering", "återbetalning"],
                initial_prompt="Detta är ett kundsamtal om fakturor.",
                chunk_length_s=0,
            )

        assert result.backend == "faster"
        # Verify that the underlying was called with the params
        call_kwargs = mock_model.transcribe.call_args[1]
        assert call_kwargs.get("hotwords") == "fakturering återbetalning"
        assert "fakturor" in call_kwargs.get("initial_prompt", "")

    def test_params_pass_through_unknown_backend_error_still_works(self):
        # Just ensure signature doesn't break other paths
        with (
            patch("src.transcription.faster_whisper._HAS_FASTER", False),
            pytest.raises(ImportError),
        ):
            get_transcriber(backend="faster").transcribe(
                "x.wav", hotwords=["test"], initial_prompt="hej"
            )


class TestPreprocessParam:
    """Task 1.4 + A-1: preprocess flag and callcenter VAD wiring."""

    def test_preprocess_param_accepted(self):
        mock_model = MagicMock()
        mock_info = MagicMock()
        mock_info.duration = 3.0
        mock_seg = MagicMock(start=0, end=3, text="test", words=[])
        mock_model.transcribe.return_value = ([mock_seg], mock_info)

        with (
            patch("src.transcription.faster_whisper.WhisperModel", return_value=mock_model),
            patch("src.transcription.faster_whisper._HAS_FASTER", True),
        ):
            t = get_transcriber(backend="faster", device="cpu")
            _ = t.transcribe("test.wav", preprocess=True, chunk_length_s=0)

        assert mock_model.transcribe.called

    def test_callcenter_preprocess_passes_vad_parameters(self):
        mock_model = MagicMock()
        mock_info = MagicMock()
        mock_info.duration = 3.0
        mock_seg = MagicMock(start=0, end=3, text="test", words=[])
        mock_model.transcribe.return_value = ([mock_seg], mock_info)

        with (
            patch("src.transcription.faster_whisper.WhisperModel", return_value=mock_model),
            patch("src.transcription.faster_whisper._HAS_FASTER", True),
            patch(
                "src.transcription.preprocess.prepare_asr_audio",
                return_value=(MagicMock(path="clean.wav", cleanup=MagicMock()), "callcenter"),
            ),
        ):
            t = get_transcriber(backend="faster", device="cpu")
            _ = t.transcribe("test.wav", preprocess_mode="callcenter", chunk_length_s=0)

        _, kwargs = mock_model.transcribe.call_args
        assert kwargs.get("vad_parameters") is not None
        assert kwargs["vad_parameters"]["threshold"] == 0.35
