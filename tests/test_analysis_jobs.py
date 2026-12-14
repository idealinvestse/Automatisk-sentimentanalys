from __future__ import annotations

import time
from pathlib import Path
from unittest.mock import patch

from src.api.services.analysis_jobs import AnalysisJobManager


def _wait(manager: AnalysisJobManager, job_id: str, timeout: float = 2.0) -> str:
    deadline = time.time() + timeout
    while time.time() < deadline:
        job = manager.get(job_id)
        if job and job.status not in {"queued", "running", "cancel_requested"}:
            return job.status
        time.sleep(0.01)
    raise AssertionError("analysis job did not finish")


def test_analysis_job_persists_status_and_result(tmp_path: Path) -> None:
    manager = AnalysisJobManager(tmp_path)
    job = manager.submit(
        {"segments": [{"text": "redigerad"}]},
        lambda payload: {"ok": True, "degraded": [], "count": len(payload["segments"])},
    )
    assert _wait(manager, job.job_id) == "completed"
    assert manager.result(job.job_id) == {"ok": True, "degraded": [], "count": 1}
    assert not (tmp_path / "analysis_jobs" / f"{job.job_id}.input.json").exists()
    manager.shutdown()


def test_analysis_job_idempotency_returns_existing_job(tmp_path: Path) -> None:
    manager = AnalysisJobManager(tmp_path)
    payload = {"segments": [{"text": "redigerad"}]}
    first = manager.submit(
        payload,
        lambda payload: {"degraded": []},
        idempotency_key="same-request",
    )
    second = manager.submit(
        payload,
        lambda payload: {"degraded": []},
        idempotency_key="same-request",
    )
    assert second.job_id == first.job_id
    _wait(manager, first.job_id)
    manager.shutdown()


def test_analysis_job_idempotency_conflict_on_different_payload(tmp_path: Path) -> None:
    """AUD-06: same key with different content is a conflict, not reuse."""
    import pytest

    manager = AnalysisJobManager(tmp_path)
    manager.submit(
        {"segments": [{"text": "one"}]},
        lambda payload: {"degraded": []},
        idempotency_key="same-request",
    )
    with pytest.raises(ValueError, match="different payload"):
        manager.submit(
            {"segments": [{"text": "two"}]},
            lambda payload: {"degraded": []},
            idempotency_key="same-request",
        )
    manager.shutdown()


def test_cancel_twice_keeps_cancel_requested_while_running(tmp_path: Path) -> None:
    """AUD-07: second cancel must not flip a running job to cancelled."""
    import threading

    started = threading.Event()
    release = threading.Event()

    def slow(_payload: dict[str, object]) -> dict[str, list[object]]:
        started.set()
        release.wait(timeout=2.0)
        return {"degraded": []}

    manager = AnalysisJobManager(tmp_path)
    job = manager.submit({"segments": [{"text": "a"}]}, slow)
    assert started.wait(timeout=2.0)
    assert manager.cancel(job.job_id) == "cancel_requested"
    assert manager.cancel(job.job_id) == "cancel_requested"
    release.set()
    assert _wait(manager, job.job_id) == "cancelled"
    assert manager.result(job.job_id) is None
    manager.shutdown()


def test_write_failure_rolls_back_queue_reservation(tmp_path: Path) -> None:
    """AUD-12: a failed write must not consume a queue slot."""
    import pytest

    manager = AnalysisJobManager(tmp_path, max_queued=1)
    with (
        patch.object(manager, "_atomic_write", side_effect=OSError("disk full")),
        pytest.raises(OSError),
    ):
        manager.submit({"segments": [{"text": "a"}]}, lambda p: {"degraded": []})
    # Queue is usable again after the rolled-back admission.
    job = manager.submit({"segments": [{"text": "b"}]}, lambda p: {"degraded": []})
    assert _wait(manager, job.job_id) == "completed"
    manager.shutdown()


def test_restart_cleans_interrupted_input(tmp_path: Path) -> None:
    """AUD-13: interrupted jobs leave no input file after restart."""
    root = tmp_path / "analysis_jobs"
    root.mkdir()
    (root / "abc.status.json").write_text(
        '{"job_id":"abc","status":"running","created_at":"2026-01-01T00:00:00+00:00",'
        '"updated_at":"2026-01-01T00:00:00+00:00","phase":"llm_holistic",'
        '"error_code":null,"result_available":false,"cancel_requested":false,"meta":{}}',
        encoding="utf-8",
    )
    (root / "abc.input.json").write_text('{"segments":[{"text":"hemlig"}]}', encoding="utf-8")
    (root / "orphan.input.json").write_text('{"segments":[]}', encoding="utf-8")
    (root / "leftover.status.json.tmp").write_text("partial", encoding="utf-8")
    manager = AnalysisJobManager(tmp_path)
    assert manager.get("abc") is not None
    assert manager.get("abc").status == "interrupted"  # type: ignore[union-attr]
    assert not (root / "abc.input.json").exists()
    assert not (root / "orphan.input.json").exists()
    assert not (root / "leftover.status.json.tmp").exists()
    manager.shutdown()


def test_delete_by_call_id_erases_result_and_input(tmp_path: Path) -> None:
    """AUD-08: deleting a call erases its job artifacts."""
    manager = AnalysisJobManager(tmp_path)
    job = manager.submit(
        {"segments": [{"text": "a"}], "call_id": "call-1"},
        lambda payload: {"degraded": [], "call_id": "call-1"},
    )
    assert _wait(manager, job.job_id) == "completed"
    assert manager.result(job.job_id) is not None
    assert manager.delete_by_call_id("call-1") == 1
    assert manager.get(job.job_id) is None
    assert manager.result(job.job_id) is None
    assert not list((tmp_path / "analysis_jobs").glob(f"{job.job_id}.*"))
    manager.shutdown()


def test_running_job_becomes_interrupted_after_restart(tmp_path: Path) -> None:
    root = tmp_path / "analysis_jobs"
    root.mkdir()
    (root / "abc.status.json").write_text(
        '{"job_id":"abc","status":"running","created_at":"2026-01-01T00:00:00+00:00",'
        '"updated_at":"2026-01-01T00:00:00+00:00","phase":"llm_holistic",'
        '"error_code":null,"result_available":false,"cancel_requested":false,"meta":{}}',
        encoding="utf-8",
    )
    manager = AnalysisJobManager(tmp_path)
    job = manager.get("abc")
    assert job is not None
    assert job.status == "interrupted"
    assert job.error_code == "backend_restarted"
    manager.shutdown()


def test_analysis_job_queue_limit_rejects_overflow(tmp_path: Path) -> None:
    import threading

    import pytest

    release = threading.Event()

    def slow_runner(_payload: dict[str, object]) -> dict[str, list[object]]:
        release.wait(timeout=2.0)
        return {"degraded": []}

    manager = AnalysisJobManager(tmp_path, max_queued=2)
    manager.submit({"segments": [{"text": "a"}]}, slow_runner)
    manager.submit({"segments": [{"text": "b"}]}, slow_runner)
    try:
        with pytest.raises(OverflowError):
            manager.submit({"segments": [{"text": "c"}]}, slow_runner)
    finally:
        release.set()
        manager.shutdown()


def test_analysis_job_cancel_and_result_edge_cases(tmp_path: Path) -> None:
    manager = AnalysisJobManager(tmp_path)
    assert manager.cancel("missing") == "not_found"
    assert manager.result("missing") is None

    job = manager.submit({"segments": [{"text": "a"}]}, lambda payload: {"degraded": []})
    _wait(manager, job.job_id)
    assert manager.cancel(job.job_id) == "already_finished"

    corrupt = manager._result_path(job.job_id)
    corrupt.write_text("not-json", encoding="utf-8")
    assert manager.result(job.job_id) is None
    manager.shutdown()
